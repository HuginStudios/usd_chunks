"""Lattice chunk: deforms a mesh by a lattice cage, as far as each control point has moved.

Make the cage with Lattice Cage, move its points with Select, Move Points (a soft falloff
works well), Nudge or Deform, and wire it into Cage. Each point of the mesh inside the cage
moves by a blend of how far the control points round it moved from the grid they were made as
(the cage's primvars:rest), so an untouched cage leaves the mesh as it was.

- **Smooth** (Bernstein weights, a free-form deformation): every control point pulls on the
  whole mesh inside, most on the part nearest it; the shape stays smooth across the cage.
- **Linear**: each point follows the eight control points of its cell; the shape bends at the
  cage's planes, as a box built of cells would.
- **Amount** scales the deformation (0 leaves the mesh, 1 follows the cage).

Points outside the cage don't move. The mesh and cage may sit under different transforms. An
animated mesh is deformed on every frame.
"""

from __future__ import annotations

import importlib.util
import sys
from math import comb
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom

from usd_chunks import chunk, chunk_utils

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

LATTICE_KEY = "modellingLattice"  # as written by Lattice Cage
SMOOTH, LINEAR = "Smooth", "Linear"
INTERPOLATIONS = [SMOOTH, LINEAR]
# A point this far outside the cage (as a share of its size) still counts as inside: float noise.
_EDGE = 1e-6


class CageError(ValueError):
    """The Cage isn't a lattice made by Lattice Cage, or has lost points since."""


def read_cage(prim):
    """(dims, rest grid (nx, ny, nz, 3), moved grid) of a cage, in its own space."""
    if not prim or not prim.IsValid():
        raise CageError("there is no cage there")
    dims = prim.GetCustomDataByKey(LATTICE_KEY)
    mesh = mesh_edit.read_mesh(prim)
    if dims is None or mesh is None:
        raise CageError(f"{prim.GetName()} isn't a lattice cage: make one with Lattice Cage")
    dims = tuple(int(d) for d in dims)
    n = dims[0] * dims[1] * dims[2]
    rest = mesh.rest
    if len(mesh.points) != n or len(rest) != n:
        raise CageError(f"{prim.GetName()} has {len(mesh.points)} points, not the {n} of a "
                        f"{dims[0]} x {dims[1]} x {dims[2]} lattice")
    return dims, rest.reshape(*dims, 3), mesh.points.reshape(*dims, 3)


def _basis(t, count, kind):
    """(n, count) weights of `count` control points along one axis, at t in 0..1."""
    t = np.clip(t, 0.0, 1.0)[:, None]
    i = np.arange(count)[None, :]
    if kind == LINEAR:
        return np.maximum(0.0, 1.0 - np.abs(t * (count - 1) - i))
    n = count - 1
    coeff = np.array([comb(n, k) for k in range(count)], dtype=np.float64)[None, :]
    return coeff * t ** i * (1.0 - t) ** (n - i)


def lattice_coordinates(points, rest):
    """(uvw (n, 3), inside mask): each point's place in the cage's rest grid, 0..1 along each side."""
    origin = rest[0, 0, 0]
    sides = np.stack([rest[-1, 0, 0] - origin, rest[0, -1, 0] - origin, rest[0, 0, -1] - origin])
    uvw = (np.asarray(points, dtype=np.float64) - origin) @ np.linalg.inv(sides)
    inside = np.all((uvw >= -_EDGE) & (uvw <= 1.0 + _EDGE), axis=1)
    return uvw, inside


def displacement(uvw, rest, moved, kind=SMOOTH):
    """(n, 3): how far each point at `uvw` moves, as the cage went from `rest` to `moved`."""
    dims = rest.shape[:3]
    bx, by, bz = (_basis(uvw[:, a], dims[a], kind) for a in range(3))
    offset = moved - rest
    # One axis at a time: n x ny x nz x 3 at most, not n x nx x ny x nz.
    step = np.einsum("pi,ijkc->pjkc", bx, offset, optimize=True)
    step = np.einsum("pj,pjkc->pkc", by, step, optimize=True)
    return np.einsum("pk,pkc->pc", bz, step, optimize=True)


def deform(points, mask, rest, moved, kind=SMOOTH, amount=1.0, to_cage=None):
    """The points moved by the lattice (in their own space); (new points, how many moved).

    `to_cage` is the 4 x 4 (row-vector) matrix from the points' space into the cage's.
    """
    points = np.asarray(points, dtype=np.float64)
    out = points.copy()
    m = np.eye(4) if to_cage is None else np.asarray(to_cage, dtype=np.float64)
    local = points[mask] @ m[:3, :3] + m[3, :3]
    uvw, inside = lattice_coordinates(local, rest)
    if not inside.any():
        return out, 0
    moved_local = local[inside] + float(amount) * displacement(uvw[inside], rest, moved, kind)
    back = np.linalg.inv(m)
    ids = np.flatnonzero(mask)[inside]
    out[ids] = moved_local @ back[:3, :3] + back[3, :3]
    return out, int(inside.sum())


def _space(cache, prim):
    return np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)


def execute(node: chunk.Chunk) -> None:
    upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    param = node.get_param("cage")
    paths = chunk_utils.target_paths(param) if param.value else []
    if not paths:
        readout.value = "pick a cage (from Lattice Cage)"
        return
    cage_prim = upstream.GetPrimAtPath(paths[0])
    try:
        dims, rest, moved = read_cage(cage_prim)
    except CageError as exc:
        readout.value = str(exc)
        mesh_edit.logger.warning("%s: %s", node.name, exc)
        return
    kind = node.get_param("interpolation").value
    amount = float(node.get_param("amount").value)
    stage = node.get_stage()
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    cage_space = _space(cache, cage_prim)
    notes = []
    for mesh in meshes:
        if mesh.path == Sdf.Path(paths[0]):
            notes.append(mesh_edit.warn(node, mesh, "a cage can't deform itself"))
            continue
        try:
            mask = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.POINT, empty_is_all=True)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        to_cage = _space(cache, mesh.prim) @ np.linalg.inv(cage_space)
        by_time = {mesh_edit.reference_time(UsdGeom.Mesh(mesh.prim).GetPointsAttr()): mesh.points}
        for time in mesh.times:
            by_time[time] = mesh.points_at(time)
        out, count = {}, 0
        for time, pts in by_time.items():
            out[time], n = deform(pts, mask, rest, moved, kind, amount, to_cage)
            count = max(count, n)
        if not count:
            notes.append(mesh_edit.warn(node, mesh, f"no points of {mesh.prim.GetName()} are inside the cage"))
            continue
        mesh_edit.author_points(stage, mesh, out)
        notes.append(f"{count} point{'' if count == 1 else 's'} moved by a {dims[0]} x {dims[1]} x {dims[2]} lattice")
    readout.value = "; ".join(notes)


_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED


def main():
    chunk_api = chunk.Chunk("Lattice")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="The mesh to deform."),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="Only these points: a group or selection text. Empty: all of it."),
        chunk.LineEdit("cage", "Cage", flags=_LABELED | _PF.PRIM_PATHS,
                       tooltip="The cage, from a Lattice Cage chunk (wire its Cage output here),\n"
                               "with its points moved by the chunks between."),
        chunk.Menu("interpolation", "Interpolation", menu_items=INTERPOLATIONS, default_value=SMOOTH,
                   tooltip="Smooth: every control point pulls on the whole mesh inside, most on the\n"
                           "part nearest it.\nLinear: each point follows the eight control points of its cell."),
        chunk.Slider("amount", "Amount", default_value=1.0, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="How much of the cage's moves the mesh takes: 0 none, 1 all."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="move",
        requirements=["numpy>=2,<3"],
        description="""
        Deforms a mesh by a lattice cage: move the cage's points, the mesh follows smoothly.

        Make the cage with Lattice Cage, move its points with Select and Move Points
        (or Nudge, Deform), and wire it into Cage. Smooth (a free-form deformation) blends
        every control point over the whole mesh inside; Linear follows each cell's eight
        corners. Amount scales it. Points outside the cage stay put; an animated mesh is
        deformed on every frame.
        """,
    )
