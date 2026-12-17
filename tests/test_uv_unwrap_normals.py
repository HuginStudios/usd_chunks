"""UV Unwrap carries a mesh's normals onto the triangles it makes.

UV Unwrap fan-triangulates a polygon mesh and renumbers what is stored per face corner or
per face. `normals` is not a primvar, so the primvar loop skipped it: Mesh cube -> UV Unwrap
ended with 24 faceVarying normals for 36 face corners, and a tube with 80 for 120. A
renderer reads that as an invalid mesh, or shades it with the wrong normals.

The packing itself is replaced by flat UVs here: where the normals go doesn't depend on it,
and xatlas isn't in the dev install, so a test that needed it would never run in CI.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from pxr import Usd, UsdGeom, Vt

from usd_chunks import Scene, chunk_registry, cook_cache

uv = importlib.import_module("chunks.modelling.uv_unwrap")


def _flat_uvs(meshes, resolution, padding):
    return [np.zeros((len(triangles), 3, 2), dtype=np.float32) for _points, triangles in meshes]


@pytest.fixture
def scene(tmp_path, monkeypatch):
    # A private cook cache: the user's could answer the cook from an earlier run.
    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cook_cache"))
    with Scene(host_name="pytest") as scene:
        yield scene


def _corner_normals(mesh) -> list:
    """(its face's points, its point, its normal) for every face corner, whatever the interpolation."""
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    normals = np.asarray(mesh.GetNormalsAttr().Get())
    interp = mesh.GetNormalsInterpolation()
    face = np.repeat(np.arange(len(counts)), counts)
    per_corner = {
        UsdGeom.Tokens.faceVarying: lambda: normals,
        UsdGeom.Tokens.vertex: lambda: normals[idx],
        UsdGeom.Tokens.uniform: lambda: normals[face],
    }[interp]()
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    faces = [frozenset(idx[s : s + n].tolist()) for s, n in zip(starts, counts)]
    return [(faces[f], int(p), n) for f, p, n in zip(face, idx, per_corner)]


def _expected_count(mesh) -> int:
    return {
        UsdGeom.Tokens.faceVarying: len(mesh.GetFaceVertexIndicesAttr().Get()),
        UsdGeom.Tokens.vertex: len(mesh.GetPointsAttr().Get()),
        UsdGeom.Tokens.uniform: len(mesh.GetFaceVertexCountsAttr().Get()),
    }[mesh.GetNormalsInterpolation()]


def _keeps_its_source_normals(before, after) -> None:
    """Each triangle corner has the normal its polygon had at the same point."""
    for tri, point, normal in after:
        (want,) = {tuple(n) for face, p, n in before if p == point and tri <= face}
        assert tuple(normal) == pytest.approx(want), f"corner at point {point}"


@pytest.mark.parametrize(
    ("mesh_type", "interpolation"),
    [("cube", "faceVarying"), ("tube", "faceVarying"), ("sphere", "vertex")],
)
def test_mesh_then_uv_unwrap_keeps_one_normal_per_corner(scene, monkeypatch, mesh_type, interpolation):
    shape = scene.create.mesh(prim_path="/World/shape", mesh_type=mesh_type)
    unwrap = scene.create.uv_unwrap(shape)
    live = chunk_registry.ChunkRegistry().get_chunk_module("uv_unwrap").module
    monkeypatch.setattr(live, "_HAS_XATLAS", True)
    monkeypatch.setattr(live, "unwrap", _flat_uvs)

    mesh = UsdGeom.Mesh(unwrap.get_stage().GetPrimAtPath("/World/shape"))
    assert mesh.GetNormalsInterpolation() == interpolation
    assert set(mesh.GetFaceVertexCountsAttr().Get()) != {3}, "a polygon mesh, so it is triangulated"
    before = _corner_normals(mesh)

    unwrap.get_param("prim_path").value = "/World/shape"

    assert unwrap.get_param("readout").value.startswith("unwrapped")
    assert set(mesh.GetFaceVertexCountsAttr().Get()) == {3}
    assert mesh.GetNormalsInterpolation() == interpolation
    assert len(mesh.GetNormalsAttr().Get()) == _expected_count(mesh)
    _keeps_its_source_normals(before, _corner_normals(mesh))


def test_uniform_normals_follow_their_face_onto_its_triangles():
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/fold")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1)])
    mesh.CreateFaceVertexCountsAttr([4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 5, 2])
    mesh.CreateNormalsAttr(Vt.Vec3fArray([(0, 0, 1), (-1, 0, 0)]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    before = _corner_normals(mesh)

    plan = uv._plan(mesh.GetPrim())
    uv._author(stage, plan._replace(st=np.zeros((len(plan.triangles), 3, 2), dtype=np.float32)), "st")

    assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.uniform
    assert len(mesh.GetNormalsAttr().Get()) == len(mesh.GetFaceVertexCountsAttr().Get()) == 4
    _keeps_its_source_normals(before, _corner_normals(mesh))
