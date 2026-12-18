"""Separate chunk: moves a group of faces into a mesh prim of its own, or each piece into its own.

Model everything on one mesh (a hull and its planks, a table and its legs), shape it once,
then take a group out as its own prim at the end: one chain instead of running the shaping
twice. The new mesh keeps the faces' UVs, primvars, groups and normals, and copies the
source's other properties (its transform, material binding, display settings), so it sits
where the faces were.

- **Destination**: the new prim. Empty: beside the source, named after it and the group
  (`/Ship/hull` and group `planks` give `/Ship/hull_planks`).
- **Each Piece**: every connected piece of the group (faces that share a point) becomes its
  own mesh under Destination, numbered (`planks_00`, `planks_01`, ...), so each plank or
  leg can be moved, bound or scattered on alone.
- **Keep in Mesh**: copy the faces out instead of moving them; the source keeps them too.
- **Split Along**: an edge group (Knife Cut's `cut_edges`, a Select of edges) the mesh is cut
  along. Group then only has to touch the side to take: every face it reaches without crossing
  those edges comes too, so a rough Box pick over the roof takes the roof up to a clean knife
  line. With Each Piece, every part between the edges is its own mesh (Group `*`: all of them,
  a mesh split in two along a line).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]


def pieces(topo, mask):
    """A piece number (0, 1, ... in face order) for each face in `mask`; -1 for the rest."""
    mask = np.asarray(mask, dtype=bool)
    out = np.full(topo.n_faces, -1, dtype=np.int64)
    if not mask.any():
        return out
    corners = np.flatnonzero(mask[topo.corner_face])
    label = mesh_edit._regions(topo.n_points, topo.indices[corners], topo.corner_face[corners])
    faces = np.flatnonzero(mask)
    first_corner = topo.start[faces]
    by_point = label[topo.indices[first_corner]]
    _labels, first, number = np.unique(by_point, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))  # numbered by each piece's first face
    out[faces] = order[number]
    return out


def regions(topo, edge_pairs):
    """A region number per face: faces joined across every edge but those in `edge_pairs`.

    Faces that share only a point, or only an edge in `edge_pairs`, are in different regions.
    """
    edge_cut = np.zeros(len(topo.edges), dtype=bool)
    ids = topo.edge_keys(edge_pairs)
    edge_cut[ids[ids >= 0]] = True
    # A split edge is a separate item for each face on it, so it never joins them.
    item = np.where(edge_cut[topo.corner_edge], len(topo.edges) + np.arange(topo.n_corners), topo.corner_edge)
    label = mesh_edit._regions(len(topo.edges) + topo.n_corners, item, topo.corner_face)
    _labels, number = np.unique(label[item[topo.start]], return_inverse=True)
    return number.reshape(-1)


def split_mask(topo, mask, edge_pairs):
    """The faces in `mask`, grown to the whole of each region (between `edge_pairs`) they touch;
    and each face's region number, in face order (-1 outside the result)."""
    region = regions(topo, edge_pairs)
    grown = np.isin(region, np.unique(region[np.asarray(mask, dtype=bool)]))
    _labels, first, number = np.unique(region[grown], return_index=True, return_inverse=True)
    out = np.full(topo.n_faces, -1, dtype=np.int64)
    out[np.flatnonzero(grown)] = np.argsort(np.argsort(first))[number]
    return grown, out


def _define_parents(stage, path):
    """Missing ancestors of `path` as Xforms, so a transform on one moves what is under it."""
    for parent in path.GetParentPath().GetPrefixes():  # from the top down
        if not stage.GetPrimAtPath(parent).IsValid():
            stage.DefinePrim(parent, "Xform")


def copy_properties(stage, src, path):
    """Define `path` as a copy of `src`'s own properties: everything but its primvars and groups.

    Those come across mapped onto the kept faces by mesh_edit.author_edit, which writes the
    topology and points over this.
    """
    path = Sdf.Path(str(path))
    _define_parents(stage, path)
    dest = stage.DefinePrim(path, src.GetTypeName())
    for key in ("kind", "apiSchemas"):
        if src.HasAuthoredMetadata(key):
            dest.SetMetadata(key, src.GetMetadata(key))
    for attr in src.GetAuthoredAttributes():
        name = attr.GetName()
        if name.startswith("primvars:") or name.startswith(mesh_edit.EDGE_GROUP_PREFIX):
            continue
        out = dest.CreateAttribute(name, attr.GetTypeName(), custom=attr.IsCustom(), variability=attr.GetVariability())
        value = attr.Get(Usd.TimeCode.Default())
        if value is not None:
            out.Set(value)
        for time in attr.GetTimeSamples():
            out.Set(attr.Get(time), time)
        for key in ("interpolation", "elementSize"):
            if attr.HasAuthoredMetadata(key):
                out.SetMetadata(key, attr.GetMetadata(key))
    for rel in src.GetAuthoredRelationships():
        dest.CreateRelationship(rel.GetName(), custom=rel.IsCustom()).SetTargets(rel.GetTargets())
    return dest


def separate(stage, mesh, mask, dest, each_piece=False, keep=False, piece_name="piece", number=None):
    """Write the faces in `mask` to `dest` (or one mesh per piece under it); returns the paths made.

    `number` gives each face's piece (-1: none); by default, its connected piece.
    """
    dest = Sdf.Path(str(dest))
    made = []
    if each_piece:
        number = pieces(mesh.topo, mask) if number is None else number
        _define_parents(stage, dest.AppendChild("_"))
        stage.DefinePrim(dest, "Xform")
        for i in range(int(number.max()) + 1):
            path = dest.AppendChild(f"{piece_name}_{i:02d}")
            copy_properties(stage, mesh.prim, path)
            mesh_edit.author_edit(stage, mesh, mesh_edit.keep_faces(mesh, number == i), path=path)
            made.append(path)
    else:
        copy_properties(stage, mesh.prim, dest)
        mesh_edit.author_edit(stage, mesh, mesh_edit.keep_faces(mesh, mask), path=dest)
        made.append(dest)
    if not keep:
        mesh_edit.author_edit(stage, mesh, mesh_edit.keep_faces(mesh, ~mask))
    return made


def _destination(node, mesh, group_text):
    text = (node.get_param("dest_path").value or "").strip()
    if text:
        return Sdf.Path(text)
    name = mesh_edit.valid_group_name(group_text.split()[-1].lstrip("^") if group_text.split() else "") or "part"
    return mesh.path.GetParentPath().AppendChild(f"{mesh.path.name}_{name}")


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    group_text = node.get_param("group").value or ""
    each = bool(node.get_param("each_piece").value)
    keep = bool(node.get_param("keep").value)
    split_name = (node.get_param("split_along").value or "").strip()
    notes = []
    for mesh in meshes:
        try:
            mask = mesh_edit.resolve(group_text, mesh, mesh_edit.FACE, empty_is_all=False)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not mask.any():
            notes.append(mesh_edit.warn(node, mesh, "no faces to separate"))
            continue
        number = None
        if split_name:
            split = mesh.groups.get(split_name)
            if split is None or split.element != mesh_edit.EDGE:
                notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()} has no edge group '{split_name}' to "
                                                        f"split along (Knife Cut writes 'cut_edges')"))
                continue
            mask, number = split_mask(mesh.topo, mask, split.indices)
        dest = _destination(node, mesh, group_text)
        if not Sdf.Path.IsValidPathString(str(dest)) or not dest.IsAbsolutePath() or dest == mesh.path \
                or dest.HasPrefix(mesh.path):
            notes.append(mesh_edit.warn(node, mesh, f"'{dest}' can't be the new prim: give a path beside the mesh"))
            continue
        made = separate(stage, mesh, mask, dest, each, keep, piece_name=dest.name, number=number)
        verb = "copied" if keep else "moved"
        where = f"{len(made)} pieces under {dest}" if each else str(dest)
        notes.append(f"{verb} {mesh_edit.describe(mask, mesh_edit.FACE)} to {where}")
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Separate")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", default_value="selected", flags=_LABELED,
                       tooltip="The faces to take out: a group name, or selection text such as 'faces 0-3'."),
        chunk.LineEdit("dest_path", "Destination", flags=_LABELED,
                       tooltip="The new prim. Empty: beside the mesh, named after it and the group\n"
                               "(/Ship/hull and 'planks' give /Ship/hull_planks)."),
        chunk.Checkbox("each_piece", "Each Piece", default_value=False,
                       tooltip="Every connected piece of the group (faces sharing a point) becomes its\n"
                               "own mesh under Destination: planks_00, planks_01, ..."),
        chunk.Checkbox("keep", "Keep in Mesh", default_value=False,
                       tooltip="Copy the faces out instead of moving them; the mesh keeps them too."),
        chunk.LineEdit("split_along", "Split Along", flags=_LABELED,
                       tooltip="An edge group to split the mesh along (Knife Cut's 'cut_edges'). Group then\n"
                               "picks sides: every face it touches brings its whole side, up to those edges.\n"
                               "With Each Piece, each part between the edges is its own mesh. Empty: off."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="layers",
        requirements=["numpy>=2,<3"],
        description="""
        Splits a group of faces off into its own mesh prim, or each connected piece into one.

        Model on one mesh (a hull and its planks), shape it once, then take a group out at
        the end instead of running the shaping twice. Group takes a group name or selection
        text. Destination is the new prim (empty: beside the mesh, named after it and the
        group). Each Piece makes one mesh per connected piece under Destination. Keep in
        Mesh copies instead of moving. UVs, primvars, groups, the transform and the
        material binding come along. Split Along (an edge group such as Knife Cut's
        'cut_edges') splits along a line: Group only has to touch a side to take all of it,
        and Each Piece makes one mesh per part between the edges.
        """,
    )
