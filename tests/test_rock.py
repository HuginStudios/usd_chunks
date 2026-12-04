"""Rock pushes a closed mesh's surface by any 0..1 field, through a signed distance field, so
the result is one closed surface whatever the push does."""
from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Sdf, UsdGeom, Vt

from usd_chunks import Scene

pytest.importorskip("skimage")


def _sphere(stage, path="/rock", radius=5.0, rows=24, cols=48, field=None, name="shape", up="Z"):
    """A closed UV sphere at the origin; *field* (of world x, y, z) painted per point as *name*."""
    UsdGeom.SetStageUpAxis(stage, up)
    theta = np.linspace(0.0, np.pi, rows + 1)[1:-1]
    phi = np.linspace(0.0, 2.0 * np.pi, cols, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    ring = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3)
    pts = np.concatenate([[[0, 0, 1]], ring, [[0, 0, -1]]]) * radius
    counts, idx = [], []
    top, bottom = 0, len(pts) - 1
    at = lambda r, c: 1 + r * cols + c % cols  # noqa: E731
    for c in range(cols):
        counts.append(3)
        idx += [top, at(0, c), at(0, c + 1)]
        counts.append(3)
        idx += [bottom, at(rows - 2, c + 1), at(rows - 2, c)]
        for r in range(rows - 2):
            counts.append(4)
            idx += [at(r, c), at(r + 1, c), at(r + 1, c + 1), at(r, c + 1)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(idx)
    if field is not None:
        pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray,
                                                               UsdGeom.Tokens.vertex)
        pv.Set(Vt.FloatArray.FromNumpy(field(*pts.T).astype(np.float32)))
    return mesh


def _points(stage, path="/rock"):
    return np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(), dtype=np.float64)


def _closed(stage, path="/rock"):
    """Every edge is shared by exactly two faces, once each way: one closed, consistent surface."""
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    forward = {tuple(e) for e in edges}
    return len(forward) == len(edges) and all((b, a) in forward for a, b in forward)


def test_a_full_field_pushes_the_whole_surface_out_by_height():
    with Scene() as scene:
        stage = scene.get_stage()
        _sphere(stage, field=lambda x, y, z: np.ones_like(x))
        scene.create.rock(prim_path="/rock", height=2.0, midpoint=0.0, resolution=96)

        r = np.linalg.norm(_points(stage), axis=1)
        voxel = 14.0 / 96
        assert r.mean() == pytest.approx(7.0, abs=2 * voxel)
        assert r.max() - r.min() < 4 * voxel, "still round"
        assert _closed(stage)


def test_the_field_pushes_out_above_midpoint_and_in_below_it():
    with Scene() as scene:
        stage = scene.get_stage()
        _sphere(stage, field=lambda x, y, z: (x > 0).astype(float))
        scene.create.rock(prim_path="/rock", height=1.5, midpoint=0.5, resolution=96)

        pts = _points(stage)
        r = np.linalg.norm(pts, axis=1)
        assert r[pts[:, 0] > 2.0].mean() > 6.0
        assert r[pts[:, 0] < -2.0].mean() < 4.0


def test_without_a_field_the_mesh_is_only_rebuilt_as_a_solid():
    with Scene() as scene:
        stage = scene.get_stage()
        _sphere(stage)
        made = scene.create.rock(prim_path="/rock", field="", height=3.0, resolution=64)

        r = np.linalg.norm(_points(stage), axis=1)
        assert r.mean() == pytest.approx(5.0, abs=2 * 10.0 / 64)
        assert _closed(stage)
        assert "1 mesh" in made.get_param("readout").value


def test_a_missing_field_pushes_nothing_and_says_why():
    with Scene() as scene:
        stage = scene.get_stage()
        _sphere(stage)
        made = scene.create.rock(prim_path="/rock", field="missing", height=3.0, resolution=64)

        assert np.linalg.norm(_points(stage), axis=1).mean() == pytest.approx(5.0, abs=0.35)
        assert "no primvars:missing" in made.get_param("readout").value


def test_two_bulges_that_meet_merge_into_one_closed_surface():
    """A push along the normals would cross where the two lobes meet; the solid just merges."""
    with Scene() as scene:
        stage = scene.get_stage()
        _sphere(stage, field=lambda x, y, z: (np.abs(z) < 2.0).astype(float))
        scene.create.rock(prim_path="/rock", height=4.0, midpoint=0.0, resolution=96)

        assert _closed(stage)
        assert np.abs(_points(stage)[:, 0]).max() > 8.0, "the band round the middle pushed out"


def test_a_push_in_past_the_middle_leaves_nothing():
    with Scene() as scene:
        stage = scene.get_stage()
        _sphere(stage, field=lambda x, y, z: np.zeros_like(x))
        made = scene.create.rock(prim_path="/rock", height=8.0, midpoint=1.0, resolution=48)

        assert "nothing left" in made.get_param("readout").value


def test_points_are_written_in_the_mesh_own_space_and_y_up_works():
    with Scene() as scene:
        stage = scene.get_stage()
        mesh = _sphere(stage, up="Y", field=lambda x, y, z: np.ones_like(x))
        UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(100, 50, 0))
        scene.create.rock(prim_path="/rock", height=1.0, midpoint=0.0, resolution=64)

        r = np.linalg.norm(_points(stage), axis=1)
        assert r.mean() == pytest.approx(6.0, abs=2 * 12.0 / 64), "around the local origin, not the world"


def test_the_field_comes_along_and_uvs_are_blocked():
    with Scene() as scene:
        stage = scene.get_stage()
        mesh = _sphere(stage, field=lambda x, y, z: (x > 0).astype(float))
        n_corners = len(mesh.GetFaceVertexIndicesAttr().Get())
        UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
            Vt.Vec2fArray(n_corners))
        scene.create.rock(prim_path="/rock", height=1.0, resolution=64)

        out = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/rock"))
        shape = np.asarray(out.GetPrimvar("shape").Get())
        pts = _points(stage)
        assert len(shape) == len(pts)
        assert shape[pts[:, 0] > 2.0].min() > 0.9 and shape[pts[:, 0] < -2.0].max() < 0.1
        assert not out.GetPrimvar("st").HasValue(), "per-corner UVs of faces that are gone"
