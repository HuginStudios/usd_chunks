"""Inset chunk: shrinks a group of faces inward and fills the gap with a border of new faces.

The same cut as Extrude with no distance: each picked face (or region) gets a smaller copy
of itself inside, Amount in from its edge, and a ring of faces round it. Use it to start a
window, a panel or a lip before an Extrude.

Writes two groups: the inner faces ('inset') and the border ring ('inset_border').
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    inner = mesh_edit.valid_group_name(node.get_param("inner_group").value) or "inset"
    border = mesh_edit.valid_group_name(node.get_param("border_group").value) or "inset_border"
    notes = []
    for mesh in meshes:
        try:
            mask = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.FACE, empty_is_all=False)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not mask.any():
            notes.append(mesh_edit.warn(node, mesh, "no faces to inset"))
            continue
        edit = mesh_edit.extrude_faces(
            mesh.topo, mesh.points, mask,
            distance=float(node.get_param("depth").value),
            inset=float(node.get_param("amount").value),
            individual=node.get_param("mode").value == "Each Face",
            top_name=inner, side_name=border,
        )
        mesh_edit.author_edit(stage, mesh, edit)
        notes.append(f"inset {mesh_edit.describe(mask, mesh_edit.FACE)}")
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Inset")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", default_value="selected", flags=_LABELED,
                       tooltip="The faces to inset: a group name, or selection text such as 'faces 0-3'."),
        chunk.Slider("amount", "Amount", default_value=0.1, min_value=0.0, max_value=5.0, flags=_LABELED,
                     tooltip="How far in from the edge the inner faces start."),
        chunk.Slider("depth", "Depth", default_value=0.0, min_value=-5.0, max_value=5.0, flags=_LABELED,
                     tooltip="Also move the inner faces out (or in, negative) along their normals."),
        chunk.Menu("mode", "Mode", menu_items=["Region", "Each Face"], default_value="Each Face",
                   tooltip="Each Face: a border round every face.\nRegion: one border round faces that share edges."),
        chunk.LineEdit("inner_group", "Inner Group", default_value="inset", flags=_LABELED,
                       tooltip="The group the inner faces are written to."),
        chunk.LineEdit("border_group", "Border Group", default_value="inset_border", flags=_LABELED,
                       tooltip="The group the border ring is written to."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="box_select",
        requirements=["numpy>=2,<3"],
        description="""
        Insets faces: shrinks them inward and adds a border ring, to start windows or panels.

        Group takes a group name or selection text. Each picked face (or each region of
        faces that share edges) gets a smaller copy Amount in from its edge, joined to
        the old edge by a ring of new faces. Depth also moves the inner faces along
        their normals.

        Writes the inner faces to Inner Group ('inset') and the ring to Border Group
        ('inset_border'), for the chunks below. UVs, primvars and other groups follow.
        """,
    )
