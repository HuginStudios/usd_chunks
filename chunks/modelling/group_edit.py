"""Group Edit chunk: makes a new group from others: add, subtract, intersect, invert, grow, shrink.

Reads groups the chunks above wrote (Select, Extrude's 'extruded', Boolean's 'cut_faces',
...) and writes one more, so a pick can be refined without picking again. Groups can be
named in either box as selection text too: 'top sides', 'faces 0-3', '* ^top'.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

_ELEMENTS = {"Faces": mesh_edit.FACE, "Points": mesh_edit.POINT, "Edges": mesh_edit.EDGE}
_OPERATIONS = ["Add", "Subtract", "Intersect", "Invert", "Grow", "Shrink"]
_NEEDS_B = ("Add", "Subtract", "Intersect")


def grow(topo, mask, element, steps=1):
    """Add every neighbour of the group, `steps` times: faces across an edge, points along one."""
    mask = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(int(steps), 0)):
        if element == mesh_edit.FACE:
            twin = topo.twin
            corners = np.flatnonzero(mask[topo.corner_face] & (twin >= 0))
            mask[topo.corner_face[twin[corners]]] = True
        elif element == mesh_edit.POINT:
            rows, cols = topo.point_neighbours()
            mask[cols[mask[rows]]] = True
        else:
            points = mesh_edit.convert(topo, mask, mesh_edit.EDGE, mesh_edit.POINT)
            mask |= points[topo.edges[:, 0]] | points[topo.edges[:, 1]]
    return mask


def _on_border(topo, element):
    """Elements that touch an open border of the mesh."""
    border_edges = topo.edge_face_count == 1
    if element == mesh_edit.EDGE:
        points = mesh_edit.convert(topo, border_edges, mesh_edit.EDGE, mesh_edit.POINT)
        return points[topo.edges[:, 0]] | points[topo.edges[:, 1]]
    if element == mesh_edit.POINT:
        return mesh_edit.convert(topo, border_edges, mesh_edit.EDGE, mesh_edit.POINT)
    return np.bincount(topo.corner_face, weights=(topo.twin < 0).astype(float), minlength=topo.n_faces) > 0


def shrink(topo, mask, element, steps=1):
    """Take away every element on the edge of the group, `steps` times.

    The edge of the group is where it meets the rest of the mesh or an open border, so a
    whole open grid shrinks too.
    """
    mask = np.asarray(mask, dtype=bool).copy()
    border = _on_border(topo, element)
    for _ in range(max(int(steps), 0)):
        mask &= ~grow(topo, ~mask, element, 1) & ~border
        border = grow(topo, border, element, 1)
    return mask


def combine(node, mesh):
    element = _ELEMENTS.get(node.get_param("element").value, mesh_edit.FACE)
    operation = node.get_param("operation").value
    a = mesh_edit.resolve(node.get_param("group_a").value, mesh, element, empty_is_all=False)
    steps = int(node.get_param("steps").value)
    if operation in _NEEDS_B:
        b = mesh_edit.resolve(node.get_param("group_b").value, mesh, element, empty_is_all=False)
        return {"Add": a | b, "Subtract": a & ~b, "Intersect": a & b}[operation], element
    if operation == "Invert":
        return ~a, element
    if operation == "Grow":
        return grow(mesh.topo, a, element, steps), element
    return shrink(mesh.topo, a, element, steps), element


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    name = mesh_edit.valid_group_name(node.get_param("group").value) or "group"
    stage = node.get_stage()
    notes = []
    for mesh in meshes:
        try:
            mask, element = combine(node, mesh)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        group = mesh_edit.Group(element, mesh_edit.mask_to_indices(mesh.topo, mask, element))
        mesh_edit.write_groups(stage, mesh.path, {name: group}, mesh.topo)
        if node.get_param("show").value:
            mesh_edit.author_highlight(stage, mesh, mask, element)
        else:
            mesh_edit.clear_highlight(stage, mesh)
        notes.append(f"'{name}': {mesh_edit.describe(mask, element)}")
    readout.value = "; ".join(notes)


def _operation_changed(owner, notice, sender):
    operation = owner.get_param("operation").value
    hidden = chunk.ChunkFlags.State.HIDDEN
    for name, show in (("group_b", operation in _NEEDS_B), ("steps", operation in ("Grow", "Shrink"))):
        param = owner.get_param(name)
        param.unset_state(hidden) if show else param.set_state(hidden)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Group Edit")
    operation = chunk.Menu("operation", "Operation", menu_items=_OPERATIONS, default_value="Add",
                           tooltip="Add, Subtract, Intersect: A with B. Invert: everything not in A.\n"
                                   "Grow, Shrink: A with a ring of neighbours added or taken away.")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group_a", "A", default_value="selected", flags=_LABELED,
                       tooltip="A group name, or selection text such as 'faces 0-3'."),
        operation,
        chunk.LineEdit("group_b", "B", flags=_LABELED, tooltip="A group name, or selection text."),
        chunk.Slider("steps", "Steps", default_value=1, min_value=1, max_value=20, is_int=True, flags=_LABELED,
                     tooltip="How many rings to grow or shrink by."),
        chunk.Menu("element", "Element", menu_items=list(_ELEMENTS), default_value="Faces",
                   tooltip="What the new group holds. Points become faces when all of a face's\n"
                           "points are in; faces become every point and edge they use."),
        chunk.LineEdit("group", "New Group", default_value="group", flags=_LABELED,
                       tooltip="The name of the group this writes."),
        chunk.Checkbox("show", "Show", default_value=True, tooltip="Colour the new group orange on the mesh, until a chunk below changes it."),
        chunk.Label("readout", "", default_value=""),
    ])
    chunk_api.get_param("steps").set_state(chunk.ChunkFlags.State.HIDDEN)
    chunk_api.add_callback(_operation_changed, sender=operation)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="layers",
        requirements=["numpy>=2,<3"],
        description="""
        Makes a mesh group from others: add, subtract, intersect, invert, grow or shrink.

        Reads groups (GeomSubsets) the chunks above wrote, such as Select's pick or
        Extrude's 'extruded', and writes a new one under New Group.

          - Add, Subtract, Intersect: A with B.
          - Invert: everything not in A.
          - Grow, Shrink: add or take away a ring of neighbours, Steps times. Faces
            grow across edges, points along edges.

        A and B take group names or selection text ('faces 0-3', '* ^top').
        """,
    )
