"""Lattice Cage chunk: a box of control points round a mesh, for the Lattice chunk to deform it by.

The cage is a grid of Points X by Y by Z control points, inside ones too, fitted round the mesh
(or a group of its points) along the mesh's own axes, with Padding round it. Give several meshes
(walls, roof, chimney) and it fits round them all, along the first one's axes. It is a mesh of
its own: move its points with the chunks you already use (Select, Move Points with a soft
falloff, Nudge, Deform), then a Lattice chunk below moves the mesh as the cage moved. The cage
keeps the grid it was made as in primvars:rest, so it stays live: change the mesh above and
the cage is fitted again, with your moves on top.

Its six sides are point groups for the chunks below: min_x, max_x, min_y, max_y, min_z, max_z
(in the mesh's own axes). It draws see-through, both sides.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

#: customData key on the cage: its grid size, for the Lattice chunk.
LATTICE_KEY = "modellingLattice"
SIDES = ("min_x", "max_x", "min_y", "max_y", "min_z", "max_z")


def grid(lo, hi, dims):
    """(n, 3) grid points from `lo` to `hi`, `dims` per axis; point (i, j, k) is (i * ny + j) * nz + k."""
    axes = [np.linspace(lo[a], hi[a], int(dims[a])) for a in range(3)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    return np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)


def grid_faces(dims):
    """The quads of every cell side, inside ones too: (counts, indices)."""
    nx, ny, nz = (int(d) for d in dims)
    ids = np.arange(nx * ny * nz).reshape(nx, ny, nz)

    def step(array, axis, upper):
        cut = [slice(None)] * 3
        cut[axis] = slice(1, None) if upper else slice(0, -1)
        return array[tuple(cut)]

    quads = []
    for a, b in ((0, 1), (1, 2), (0, 2)):  # the two axes each quad spans
        p00 = step(step(ids, a, False), b, False)
        p10 = step(step(ids, a, True), b, False)
        p11 = step(step(ids, a, True), b, True)
        p01 = step(step(ids, a, False), b, True)
        quads.append(np.stack([p00, p10, p11, p01], axis=-1).reshape(-1, 4))
    quads = np.concatenate(quads)
    return np.full(len(quads), 4), quads.reshape(-1)


def side_groups(dims):
    """{side name: point ids} for the six sides of the grid."""
    nx, ny, nz = (int(d) for d in dims)
    ids = np.arange(nx * ny * nz).reshape(nx, ny, nz)
    return {"min_x": ids[0].ravel(), "max_x": ids[-1].ravel(), "min_y": ids[:, 0].ravel(),
            "max_y": ids[:, -1].ravel(), "min_z": ids[:, :, 0].ravel(), "max_z": ids[:, :, -1].ravel()}


def fit(points, padding):
    """(lo, hi) of the points, grown by `padding` times the largest size on every side.

    A flat side (a grid, a single point) gets a twentieth of the largest size, or 1e-3, so the
    cage always has room inside it.
    """
    lo, hi = points.min(axis=0), points.max(axis=0)
    size = float((hi - lo).max())
    pad = max(float(padding), 0.0) * size
    lo, hi = lo - pad, hi + pad
    flat = (hi - lo) < 1e-9 * max(size, 1.0)
    grow = max(0.05 * size, 1e-3) / 2.0
    return np.where(flat, lo - grow, lo), np.where(flat, hi + grow, hi)


def _to_parent(stage, mesh_prim, dest):
    """The matrix from the mesh's own space into the space of the cage's parent."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    world = cache.GetLocalToWorldTransform(mesh_prim)
    parent = stage.GetPrimAtPath(dest.GetParentPath())
    if parent and parent.IsValid() and not parent.IsPseudoRoot():
        world = world * cache.GetLocalToWorldTransform(parent).GetInverse()
    return np.asarray(world, dtype=np.float64)


def _define_parents(stage, path):
    for parent in path.GetParentPath().GetPrefixes():
        if not stage.GetPrimAtPath(parent).IsValid():
            stage.DefinePrim(parent, "Xform")


def author(stage, dest, points, dims):
    """The cage mesh at `dest`: points, faces, rest, side groups, a see-through look."""
    _define_parents(stage, dest)
    mesh = UsdGeom.Mesh.Define(stage, dest)
    counts, indices = grid_faces(dims)
    pts = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))
    mesh.GetPointsAttr().Set(pts)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts.astype(np.int32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetDoubleSidedAttr().Set(True)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(pts))
    api = UsdGeom.PrimvarsAPI(mesh)
    api.CreatePrimvar("rest", Sdf.ValueTypeNames.Point3fArray, UsdGeom.Tokens.vertex).Set(pts)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(0.2, 0.55, 1.0)]))
    mesh.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set(Vt.FloatArray([0.15]))
    mesh.GetPrim().SetCustomDataByKey(LATTICE_KEY, Gf.Vec3i(*(int(d) for d in dims)))
    groups = {name: mesh_edit.Group(mesh_edit.POINT, ids) for name, ids in side_groups(dims).items()}
    mesh_edit.write_groups(stage, dest, groups, None)
    return mesh


def _publish(node, name, value):
    param = node.get_param(name)
    if param is not None and param.value != value:
        param.value = value


def execute(node: chunk.Chunk) -> None:
    upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    mesh = meshes[0]
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    into_first = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(mesh.prim), dtype=np.float64))
    picked = []  # every mesh's points in the group, in the first mesh's space
    for each in meshes:
        try:
            mask = mesh_edit.resolve(node.get_param("group").value, each, mesh_edit.POINT, empty_is_all=True)
        except mesh_edit.SelectionError as exc:
            readout.value = mesh_edit.warn(node, each, f"{each.prim.GetName()}: {exc}")
            return
        m = np.asarray(cache.GetLocalToWorldTransform(each.prim), dtype=np.float64) @ into_first
        picked.append(each.points[mask] @ m[:3, :3] + m[3, :3])
    picked = np.concatenate(picked)
    if not len(picked):
        readout.value = mesh_edit.warn(node, mesh, f"'{node.get_param('group').value}' has no points")
        return
    dest_text = (node.get_param("dest_path").value or "").strip()
    dest = Sdf.Path(dest_text) if dest_text else mesh.path.GetParentPath().AppendChild(f"{mesh.path.name}_lattice")
    if not dest.IsAbsolutePath() or not dest.IsPrimPath() or dest.HasPrefix(mesh.path):
        readout.value = mesh_edit.warn(node, mesh, f"'{dest}' can't hold the cage: give a path beside the mesh")
        return
    dims = tuple(max(int(node.get_param(n).value), 2) for n in ("points_x", "points_y", "points_z"))
    lo, hi = fit(picked, float(node.get_param("padding").value))
    to_parent = _to_parent(upstream, mesh.prim, dest)
    points = grid(lo, hi, dims) @ to_parent[:3, :3] + to_parent[3, :3]
    author(node.get_stage(), dest, points, dims)
    _publish(node, "out_cage", str(dest))
    of = f" of {len(meshes)} meshes" if len(meshes) > 1 else ""
    n = len(picked)
    readout.value = f"{dims[0]} x {dims[1]} x {dims[2]} cage round {n} point{'' if n == 1 else 's'}{of} at {dest}"


_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED


def main():
    chunk_api = chunk.Chunk("Lattice Cage")
    params = [
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="The mesh to fit the cage round; several fit it round them all, along\n"
                               "the first one's axes."),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="Fit it round these points only: a group or selection text. Empty: all of it."),
    ]
    for axis in "xyz":
        params.append(chunk.Slider(f"points_{axis}", f"Points {axis.upper()}", default_value=3, min_value=2,
                                   max_value=10, is_int=True, flags=_LABELED,
                                   tooltip=f"Control points along the mesh's own {axis.upper()} axis."))
    params += [
        chunk.Slider("padding", "Padding", default_value=0.05, min_value=0.0, max_value=1.0, flags=_LABELED,
                     tooltip="Room round the mesh, as a share of its largest size, on every side."),
        chunk.LineEdit("dest_path", "Destination", flags=_LABELED,
                       tooltip="Where the cage goes. Empty: beside the mesh, named after it\n"
                               "(/World/hull gives /World/hull_lattice)."),
        chunk.LineEdit("out_cage", "Cage", flags=_PF.OUTPUT | _LABELED,
                       tooltip="The cage. Wire it into a Lattice chunk's Cage."),
        chunk.Label("readout", "", default_value=""),
    ]
    chunk_api.add_params(params)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="grid",
        requirements=["numpy>=2,<3"],
        description="""
        Makes a lattice cage of control points round a mesh, to deform it by with Lattice.

        A grid of Points X by Y by Z control points, inside ones too, fitted round the
        mesh (or a Group of its points) along its own axes, with Padding. Move the cage's
        points with Select, Move Points, Nudge or Deform, then a Lattice chunk moves the
        mesh as the cage moved. Its sides are point groups (min_x ... max_z). It keeps
        its grid in primvars:rest, so it stays live as the mesh above changes.
        """,
    )
