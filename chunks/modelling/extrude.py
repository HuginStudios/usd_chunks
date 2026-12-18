"""Extrude chunk: pushes a group of faces out along their normals and joins them with side walls.

The picked faces move out by Distance (negative goes in), their border can shrink inward by
Inset, and walls Divisions rows high join them to where they were. As a Region, faces that
share an edge stay joined, like one lid lifting; Each Face sends every face its own way.

Spacing, Follow Rows: the walls get a row at every height where the rest of the mesh has a
row of points round the faces (three or more at one height, going round them), so a lining
extruded down inside planking has a row at each of the planking's rows and a bend later
bends both alike. Divisions then splits each gap between rows. Rings off to one side (a post
standing beside) are not rows to follow.

Writes two groups for the chunks below: the moved faces ('extruded') and the walls
('extrude_sides'). UVs, primvars and the other groups follow along.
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
    top = mesh_edit.valid_group_name(node.get_param("top_group").value) or "extruded"
    sides = mesh_edit.valid_group_name(node.get_param("side_group").value) or "extrude_sides"
    notes = []
    follow = node.get_param("spacing").value == "Follow Rows"
    for mesh in meshes:
        try:
            mask = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.FACE, empty_is_all=False)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not mask.any():
            notes.append(mesh_edit.warn(node, mesh, "no faces to extrude"))
            continue
        edit = mesh_edit.extrude_faces(
            mesh.topo, mesh.points, mask,
            distance=float(node.get_param("distance").value),
            inset=float(node.get_param("inset").value),
            divisions=int(node.get_param("divisions").value),
            individual=node.get_param("mode").value == "Each Face",
            top_name=top, side_name=sides,
            scale=float(node.get_param("end_scale").value),
            follow_rows=follow, report=(report := {}),
        )
        mesh_edit.author_edit(stage, mesh, edit)
        notes.append(f"extruded {mesh_edit.describe(mask, mesh_edit.FACE)}" + _rows_text(node, mesh, report))
    readout.value = "; ".join(notes)


def _rows_text(node, mesh, report):
    """What following rows did, for the readout; a fallback to even spacing is logged too."""
    note = ""
    if report.get("skipped"):
        note = "too many faces to follow rows for each: walls spaced evenly"
    elif report.get("uneven"):
        n = report["uneven"]
        note = (f"{n} region{'' if n == 1 else 's'} had more than {mesh_edit.MAX_ROWS} rows round "
                f"{'it' if n == 1 else 'them'} to follow: walls spaced evenly")
    if note:
        mesh_edit.logger.warning("%s on %s: %s", node.name, mesh.path, note)
    rows = report.get("rows")
    text = ""
    if rows:
        lo, hi = min(rows), max(rows)
        text = f", walls {lo} row{'' if lo == 1 else 's'} high" if lo == hi else f", walls {lo}-{hi} rows high"
    return text + (f"; {note}" if note else "")


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Extrude")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", default_value="selected", flags=_LABELED,
                       tooltip="The faces to extrude: a group name, or selection text such as 'faces 0-3'."),
        chunk.Slider("distance", "Distance", default_value=0.25, min_value=-10.0, max_value=10.0, flags=_LABELED,
                     tooltip="How far the faces move along their normals. Negative pushes them in."),
        chunk.Slider("inset", "Inset", default_value=0.0, min_value=-5.0, max_value=5.0, flags=_LABELED,
                     tooltip="How far the border of the moved faces shrinks inward, for a taper."),
        chunk.Slider("end_scale", "End Scale", default_value=1.0, min_value=0.0, max_value=5.0, flags=_LABELED,
                     tooltip="Sizes the moved faces about their own middle (each region, or each face).\n"
                             "The rows up the walls follow in a straight line: an even taper."),
        chunk.Slider("divisions", "Divisions", default_value=1, min_value=1, max_value=32, is_int=True,
                     flags=_LABELED, tooltip="Rows of faces up each side wall.\n"
                                             "With Follow Rows: rows between each two rows of the mesh."),
        chunk.Menu("spacing", "Spacing", menu_items=["Even", "Follow Rows"], default_value="Even",
                   tooltip="Even: the wall rows evenly spaced.\n"
                           "Follow Rows: a wall row at every row of the mesh round the faces (points\n"
                           "at one height along the faces' normal, going round them), so a lining\n"
                           "inside planking lines up with the planking's rows and bends with it."),
        chunk.Menu("mode", "Mode", menu_items=["Region", "Each Face"], default_value="Region",
                   tooltip="Region: faces that share an edge stay joined.\nEach Face: every face goes its own way."),
        chunk.LineEdit("top_group", "Top Group", default_value="extruded", flags=_LABELED,
                       tooltip="The group the moved faces are written to."),
        chunk.LineEdit("side_group", "Side Group", default_value="extrude_sides", flags=_LABELED,
                       tooltip="The group the side walls are written to."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="output",
        requirements=["numpy>=2,<3"],
        description="""
        Extrudes faces along their normals: distance, inset, divisions, as a region or each.

        Group takes a group name (from Select, ...) or selection text. The faces move out
        by Distance (negative goes in), their border shrinks by Inset, End Scale sizes them
        about their middle, and side walls Divisions rows high join them to where they
        were, tapering evenly. Spacing, Follow Rows, puts a wall row at every row of the
        mesh round them instead (a lining inside planking). Region keeps faces that share
        an edge joined; Each Face moves every face on its own.

        Writes the moved faces to Top Group ('extruded') and the walls to Side Group
        ('extrude_sides'), for the chunks below. UVs, primvars and other groups follow.
        """,
    )
