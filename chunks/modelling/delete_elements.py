"""Delete chunk: removes a group of faces from a mesh, or keeps only that group.

Remove takes the faces out for real, with the points no face uses any more, so the mesh
gets smaller and a cut can stay open or be closed later. Hide only marks them as holes
(holeIndices): nothing is renumbered, so the picks below keep pointing at the same faces.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import UsdGeom, Vt

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]


def faces_to_delete(node, mesh):
    """The faces this chunk takes away (a bool mask)."""
    picked = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.FACE, empty_is_all=False)
    return ~picked if node.get_param("keep").value else picked


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    hide = node.get_param("how").value == "Hide"
    notes = []
    for mesh in meshes:
        try:
            gone = faces_to_delete(node, mesh)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not gone.any():
            notes.append(mesh_edit.warn(node, mesh, "nothing to delete"))
            continue
        if hide:
            holes = np.union1d(mesh.holes(), np.flatnonzero(gone))
            target = UsdGeom.Mesh(stage.OverridePrim(mesh.path))
            target.GetHoleIndicesAttr().Set(Vt.IntArray.FromNumpy(holes.astype(np.int32)))
            mesh_edit.clear_highlight(stage, mesh)
            notes.append(f"hid {mesh_edit.describe(gone, mesh_edit.FACE)}")
        else:
            mesh_edit.author_edit(stage, mesh, mesh_edit.keep_faces(mesh, ~gone))
            notes.append(f"deleted {mesh_edit.describe(gone, mesh_edit.FACE)}")
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Delete")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", default_value="selected", flags=_LABELED,
                       tooltip="The faces to delete: a group name, or selection text such as\n"
                               "'faces 0-3'. A point or edge group deletes the faces made only of it."),
        chunk.Checkbox("keep", "Keep Only", default_value=False,
                       tooltip="Delete everything except the group instead."),
        chunk.Menu("how", "How", menu_items=["Remove", "Hide"], default_value="Remove",
                   tooltip="Remove: take the faces out, and the points only they used.\n"
                           "Hide: mark them as holes; nothing is renumbered."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="warning",
        requirements=["numpy>=2,<3"],
        description="""
        Deletes a group of faces from a mesh, keeps only that group, or hides it as holes.

        Group takes a group name (from Select, Extrude, Boolean, ...) or selection text
        such as 'faces 0-3'. Keep Only deletes everything else instead.

        How:
          - Remove: the faces go, with the points no other face uses. UVs, primvars
            and the other groups follow the faces that stay.
          - Hide: the faces are marked as holes (holeIndices); nothing is renumbered.
        """,
    )
