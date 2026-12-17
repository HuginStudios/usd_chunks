"""Solidify chunk: gives a surface thickness, closing its open borders with a rim.

A grid, a bent sheet, a leaf or a panel cut out of something becomes a solid plate: the
surface is copied Thickness along its normals, the copy faces the other way, and every open
border is joined to its copy by a rim of quads. On a closed mesh there is no border, so it
becomes a hollow shell (a sphere's wall, a cup that holds water).

The copy is pushed so each face stays Thickness from its twin, also where the surface bends
(as Extrude pushes its top). A positive Thickness grows out along the normals, a negative
one in, behind the surface.

Writes the copy and the rim as groups ('solidify_back', 'solidify_rim'). UVs and primvars
follow: the copy has the UVs of the face it copies, the rim those of the border it closes.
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
Map = mesh_edit.Map


def solidify(topo, points, thickness):
    """The Edit that gives the whole mesh `thickness`, or None when it has no faces."""
    if not topo.n_faces or not thickness:
        return None
    n = topo.n_points
    idx, nxt = topo.indices, topo.next_corner
    used = np.zeros(n, dtype=bool)
    used[idx] = True

    def place(pts):
        pts = np.asarray(pts, dtype=np.float64)
        normals = topo.face_normals(pts)
        corner_n = normals[topo.corner_face]
        # Push each point so every face round it moves Thickness along its own normal.
        avg = mesh_edit.sum_by(idx, corner_n, n) / np.maximum(np.bincount(idx, minlength=n), 1)[:, None]
        sq = np.maximum(np.einsum("ij,ij->i", avg, avg), 0.1)
        return np.concatenate([pts, pts + avg / sq[:, None] * thickness])

    # Faces: the surface, its copy, and a rim along every open border, wound so the solid
    # faces out: growing out, the surface turns round; growing in, the copy does.
    corners = np.arange(topo.n_corners)
    local = corners - topo.start[topo.corner_face]
    size = topo.counts[topo.corner_face]
    backwards = topo.start[topo.corner_face] + (size - local) % size
    out = thickness > 0
    surface = backwards if out else corners
    copy = corners if out else backwards
    border = np.flatnonzero(topo.twin < 0)
    a, b = idx[border], idx[nxt[border]]
    if out:
        rim = np.stack([a, b, n + b, n + a], axis=1)
        rim_corners = np.stack([border, nxt[border], nxt[border], border], axis=1)
    else:
        rim = np.stack([b, a, n + a, n + b], axis=1)
        rim_corners = np.stack([nxt[border], border, border, nxt[border]], axis=1)
    n_faces, n_rim = topo.n_faces, len(border)
    edit = mesh_edit.Edit(
        counts=np.concatenate([topo.counts, topo.counts, np.full(n_rim, 4, dtype=np.int64)]),
        indices=np.concatenate([idx[surface], n + idx[copy], rim.reshape(-1)]),
        points=place(points),
        point_map=Map.take(np.concatenate([np.arange(n), np.arange(n)])),
        corner_map=Map.take(np.concatenate([surface, copy, rim_corners.reshape(-1)])),
        face_src=np.concatenate([np.arange(n_faces), np.arange(n_faces), topo.corner_face[border]]),
        groups={"solidify_back": mesh_edit.Group(mesh_edit.FACE, n_faces + np.arange(n_faces)),
                "solidify_rim": mesh_edit.Group(mesh_edit.FACE, 2 * n_faces + np.arange(n_rim))},
        place=place,
        born=np.concatenate([np.zeros(n_faces, dtype=bool), np.ones(n_faces + n_rim, dtype=bool)]),
    )
    return mesh_edit.drop_unused_points(edit)


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    back = mesh_edit.valid_group_name(node.get_param("back_group").value) or "solidify_back"
    rim = mesh_edit.valid_group_name(node.get_param("rim_group").value) or "solidify_rim"
    thickness = float(node.get_param("thickness").value)
    notes = []
    for mesh in meshes:
        edit = solidify(mesh.topo, mesh.points, thickness)
        if edit is None:
            notes.append("set a Thickness" if not thickness else "no faces")
            continue
        edit.groups = {back: edit.groups["solidify_back"], rim: edit.groups["solidify_rim"]}
        mesh_edit.author_edit(stage, mesh, edit)  # puts any colour under a pick highlight back, carried
        n_rim = len(edit.groups[rim].indices)
        notes.append(f"{mesh.topo.n_faces} -> {len(edit.counts)} faces" + (f", a rim of {n_rim}" if n_rim else
                                                                             ", closed: a hollow shell"))
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Solidify")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.Slider("thickness", "Thickness", default_value=0.05, min_value=-1.0, max_value=1.0, flags=_LABELED,
                     tooltip="How thick: positive grows out along the normals, negative in behind them."),
        chunk.LineEdit("back_group", "Back Group", default_value="solidify_back", flags=_LABELED,
                       tooltip="The group the copied surface is written to."),
        chunk.LineEdit("rim_group", "Rim Group", default_value="solidify_rim", flags=_LABELED,
                       tooltip="The group the faces round the open borders are written to."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="layers",
        requirements=["numpy>=2,<3"],
        description="""
        Gives a surface thickness: a sheet becomes a plate, a closed mesh a hollow shell.

        The surface is copied Thickness along its normals (positive out, negative in),
        the copy faces the other way, and each open border is joined to its copy by a rim
        of quads, so the result is closed. Each face stays Thickness from its twin where
        the surface bends. Writes the copy to Back Group ('solidify_back') and the rim to
        Rim Group ('solidify_rim'); UVs and primvars follow.
        """,
    )
