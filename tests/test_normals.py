"""Normals writes face-varying normals: smooth across soft edges, split at hard ones."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _normals(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying
    normals = np.asarray(mesh.GetNormalsAttr().Get(), dtype=float)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    assert len(normals) == len(indices)
    return normals, points, counts, indices


def _face_normals(points, counts, indices):
    out, start = [], 0
    for n in counts:
        p = points[indices[start : start + n]]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        out.append(normal / np.linalg.norm(normal))
        start += n
    return np.repeat(out, counts, axis=0)


def test_a_cube_under_the_angle_is_flat(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    node = scene.add("normals", cube, prim_path="/cube", angle=30.0)
    normals, points, counts, indices = _normals(scene.get_stage(), "/cube")
    assert np.allclose(normals, _face_normals(points, counts, indices), atol=1e-6)
    assert node.get_param("readout").value == "normals on 6 faces, 12 hard edges"


def test_a_cube_over_the_angle_is_smooth_at_its_corners(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    scene.add("normals", cube, prim_path="/cube", angle=100.0)
    normals, points, _counts, indices = _normals(scene.get_stage(), "/cube")
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    diagonal = points[indices] - centre
    assert np.allclose(normals, diagonal / np.linalg.norm(diagonal, axis=1)[:, None], atol=1e-6)


def test_hard_edges_split_whatever_the_angle(scene):
    """The top's four edges kept hard on a cube otherwise smoothed: the top stays flat."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    top = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)
    scene.add("normals", top, prim_path="/cube", angle=180.0, hard_group="top")
    normals, points, counts, indices = _normals(scene.get_stage(), "/cube")
    up = np.repeat(_face_normals(points, counts, indices)[np.cumsum(counts) - 1][:, 1] > 0.9, counts)
    assert np.allclose(normals[up], (0.0, 1.0, 0.0), atol=1e-6)
    assert not np.allclose(normals[~up], _face_normals(points, counts, indices)[~up], atol=1e-3)  # sides blend


def test_a_sphere_comes_out_smooth(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=1.0, dimx2=24, dimy2=12)
    scene.add("normals", ball, prim_path="/ball", angle=40.0)
    normals, points, _counts, indices = _normals(scene.get_stage(), "/ball")
    radial = points[indices] / np.linalg.norm(points[indices], axis=1)[:, None]
    assert np.min(np.einsum("ij,ij->i", normals, radial)) > np.cos(np.radians(5))


def test_a_big_face_beside_a_thin_bevel_stays_nearly_flat(scene):
    """Area-weighted: the 1 m top outweighs the 2 cm bevel strips it shares corners with."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    bevel = scene.add("bevel", cube, prim_path="/cube", group="*", width=0.02, segments=1, angle=30.0)
    scene.add("normals", bevel, prim_path="/cube", angle=50.0)
    normals, points, counts, indices = _normals(scene.get_stage(), "/cube")
    faces = _face_normals(points, counts, indices)
    top = faces[:, 1] > 0.999
    assert np.min(normals[top][:, 1]) > np.cos(np.radians(2.0))


def test_an_edit_below_drops_the_normals_again(scene):
    """Normals belong at the end: an edit after them leaves the renderer to smooth again."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    normals = scene.add("normals", cube, prim_path="/cube")
    scene.add("move_points", normals, prim_path="/cube", group="", ty=1.0)
    attr = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/cube")).GetNormalsAttr()
    assert attr.Get() is None
