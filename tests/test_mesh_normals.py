"""Every shape Mesh builds carries authored normals, facing out.

Storm shades a mesh with no normals using its own, but those never reach a MaterialX
material: one that reads the normal (triplanarprojection) fails to compile with "undefined
variable HdGet_normals" and draws grey. The torus and cone had normals; the cube, grid,
tube and sphere did not, so a triplanar-textured cube rendered grey in usdview.
"""
from __future__ import annotations

import numpy as np
import pytest
from pxr import UsdGeom

from usd_chunks import Scene


@pytest.fixture
def scene():
    with Scene(host_name="pytest") as scene:
        yield scene


def _mesh(node, path):
    return UsdGeom.Mesh(node.get_stage().GetPrimAtPath(path))


def _corners(mesh):
    """Each face corner's point, its face's centre, and its normal, whatever the interpolation."""
    pts = np.array(mesh.GetPointsAttr().Get())
    idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    normals = np.array(mesh.GetNormalsAttr().Get())
    interp = mesh.GetNormalsInterpolation()
    if interp == UsdGeom.Tokens.vertex:
        normals = normals[idx]
    assert interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.faceVarying)
    assert len(normals) == len(idx)
    face = np.repeat(np.arange(len(counts)), counts)
    centre = np.zeros((len(counts), 3))
    np.add.at(centre, face, pts[idx])
    centre /= counts[:, None]
    return pts[idx], centre[face], normals


@pytest.mark.parametrize("mesh_type", ["cube", "grid", "tube", "sphere", "torus", "cone"])
def test_every_shape_has_unit_normals(scene, mesh_type):
    node = scene.create.mesh(prim_path="/World/shape", mesh_type=mesh_type)
    mesh = _mesh(node, "/World/shape")
    assert mesh.GetNormalsAttr().HasAuthoredValue()
    _, _, normals = _corners(mesh)
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1.0, abs=1e-5)


def test_the_cube_shades_flat_and_faces_out(scene):
    node = scene.create.mesh(prim_path="/World/box", mesh_type="cube", width=2.0, height=3.0, depth=4.0)
    mesh = _mesh(node, "/World/box")
    assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying
    _, centre, normals = _corners(mesh)
    middle = np.array((0.0, 1.5, 0.0))
    assert (np.einsum("ij,ij->i", normals, centre - middle) > 0).all()
    # flat: every normal is along one axis
    assert np.sort(np.abs(normals), axis=1)[:, -1] == pytest.approx(1.0)


def test_the_grid_faces_up(scene):
    node = scene.create.mesh(prim_path="/World/ground", mesh_type="grid")
    up = UsdGeom.GetStageUpAxis(node.get_stage())
    _, _, normals = _corners(_mesh(node, "/World/ground"))
    axis = {"X": 0, "Y": 1, "Z": 2}[up]
    assert normals[:, axis] == pytest.approx(1.0)


def test_the_sphere_is_smooth_and_faces_out(scene):
    node = scene.create.mesh(prim_path="/World/ball", mesh_type="sphere", radius1=2.0)
    mesh = _mesh(node, "/World/ball")
    pts = np.array(mesh.GetPointsAttr().Get())
    assert np.array(mesh.GetNormalsAttr().Get()) == pytest.approx(pts / 2.0, abs=1e-5)


def test_the_tube_is_round_on_its_side_and_flat_on_its_caps(scene):
    node = scene.create.mesh(prim_path="/World/tube", mesh_type="tube", caps=True)
    corner, centre, normals = _corners(_mesh(node, "/World/tube"))
    top, bottom = corner[:, 1].max(), corner[:, 1].min()
    cap = np.isclose(centre[:, 1], top) | np.isclose(centre[:, 1], bottom)
    assert cap.any() and (~cap).any()
    # caps point along the axis, away from the tube
    assert normals[cap & np.isclose(centre[:, 1], top), 1] == pytest.approx(1.0)
    assert normals[cap & np.isclose(centre[:, 1], bottom), 1] == pytest.approx(-1.0)
    # the side points straight out from the axis, at the corner, not the face
    side = normals[~cap]
    out = corner[~cap] * (1.0, 0.0, 1.0)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    assert side == pytest.approx(out, abs=1e-5)
