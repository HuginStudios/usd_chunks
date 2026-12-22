"""Normals chunk: writes a mesh's normals, smooth across soft edges and split at hard ones.

The modelling chunks drop a mesh's authored normals when they change it (moved points no
longer fit them), and a renderer then smooths every point: V-Ray averages a 2 cm bevel or a
plank's lap into the faces round it, and the edge no longer reads. Put Normals at the end of
the chain.

An edge is hard where its two faces meet at more than Angle, where it is in Hard Edges (an
edge group, or selection text such as 'edges 3/7'), or where only one face has it. Each face
corner gets the normal of the faces round its point that it reaches without crossing a hard
edge, weighted by their area, so a big flat face next to a thin bevel stays flat. Written
face-varying into `normals`; an animated mesh gets them on every frame.

- **Angle**: split where faces meet at more than this (0 makes every face flat).
- **Smooth**: 180 joins everything except Hard Edges and borders.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, Vt

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]


def hard_edges(topo, points, angle, forced=None):
    """A bool per edge: hard where its faces meet at more than `angle` degrees, in `forced`, or open."""
    unit = topo.face_normals(points)
    twin = topo.twin
    corners = np.arange(topo.n_corners)
    across = np.where(twin >= 0, topo.corner_face[np.maximum(twin, 0)], -1)
    cos = np.einsum("ij,ij->i", unit[topo.corner_face[corners]], unit[np.maximum(across, 0)])
    sharp = (twin < 0) | (cos < np.cos(np.radians(float(angle))) - 1e-9)
    hard = np.zeros(len(topo.edges), dtype=bool)
    np.logical_or.at(hard, topo.corner_edge, sharp)
    if forced is not None:
        hard |= np.asarray(forced, dtype=bool)
    return hard


def corner_normals(topo, points, hard):
    """One normal per face corner: the area-weighted faces round its point, up to the hard edges.

    A corner joins the corner across each soft edge at its point (the twin's corner there), and
    the joined corners share the sum of their faces' area normals.
    """
    twin = topo.twin
    soft = (twin >= 0) & ~np.asarray(hard, dtype=bool)[topo.corner_edge]
    c = np.flatnonzero(soft)
    t = twin[c]
    # Half-edge c runs a -> b in its face; its twin t runs b -> a. At a the corners are c and
    # next(t); at b they are next(c) and t.
    pairs_a = np.stack([c, topo.next_corner[t]], axis=1)
    pairs_b = np.stack([topo.next_corner[c], t], axis=1)
    pairs = np.concatenate([pairs_a, pairs_b])
    label = np.arange(topo.n_corners)
    while len(pairs):
        lo = np.minimum(label[pairs[:, 0]], label[pairs[:, 1]])
        new = label.copy()
        np.minimum.at(new, pairs[:, 0], lo)
        np.minimum.at(new, pairs[:, 1], lo)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    area = topo.face_normals(points, normalise=False)[topo.corner_face]
    sums = np.zeros((topo.n_corners, 3))
    np.add.at(sums, label, area)
    return mesh_edit.unit(sums[label])


def _write(stage, mesh, normals_by_time):
    prim = stage.OverridePrim(mesh.path)
    target = UsdGeom.Mesh(prim)
    attr = target.GetNormalsAttr()
    for time, normals in normals_by_time.items():
        attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)), time)
    target.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    if UsdGeom.PrimvarsAPI(mesh.prim).GetPrimvar("normals").HasAuthoredValue():
        # primvars:normals wins over normals; left in place it would hide these.
        prim.CreateAttribute("primvars:normals", Sdf.ValueTypeNames.Normal3fArray).Block()


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    angle = float(node.get_param("angle").value)
    text = (node.get_param("hard_group").value or "").strip()
    notes = []
    for mesh in meshes:
        try:
            forced = mesh_edit.resolve(text, mesh, mesh_edit.EDGE, empty_is_all=False) if text else None
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        topo = mesh.topo
        hard = hard_edges(topo, mesh.points, angle, forced)
        by_time = {mesh_edit.reference_time(UsdGeom.Mesh(mesh.prim).GetPointsAttr()): mesh.points}
        for time in mesh.times:
            by_time[time] = mesh.points_at(time)
        # Which edges are hard is decided once, on the reference shape, so a bending mesh
        # doesn't flicker between smooth and split from frame to frame.
        _write(stage, mesh, {t: corner_normals(topo, p, hard) for t, p in by_time.items()})
        mesh_edit.clear_highlight(stage, mesh)
        notes.append(f"normals on {topo.n_faces} faces, {int(np.count_nonzero(hard))} hard edges")
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Normals")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.Slider("angle", "Angle", default_value=30.0, min_value=0.0, max_value=180.0, flags=_LABELED,
                     tooltip="Faces that meet at more than this many degrees get a hard edge.\n"
                             "0: every face flat. 180: smooth everywhere but Hard Edges and borders."),
        chunk.LineEdit("hard_group", "Hard Edges", flags=_LABELED,
                       tooltip="Edges that are always hard, whatever the angle: an edge group, or\n"
                               "selection text such as 'edges 3/7'. A face group means its edges."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        waits_for_wiring=True,
        category=chunk.StandardCategory.MODELLING,
        icon="sun",
        requirements=["numpy>=2,<3"],
        description="""
        Writes a mesh's normals: smooth across soft edges, split at hard ones, by angle or group.

        The modelling chunks drop authored normals when they change a mesh, and a renderer
        then smooths every point, so a bevel or a lap no longer reads. Put Normals at the
        end of the chain. An edge is hard where its faces meet at more than Angle, where it
        is in Hard Edges (an edge group or selection text), or on a border. Normals are
        area-weighted, so a flat face beside a thin bevel stays flat; written face-varying.
        """,
    )
