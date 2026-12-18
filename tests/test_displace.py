"""Displace pushes points by seeded noise along their normals, or by a wave along an axis."""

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


def _mesh(stage, path):
    m = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return (np.asarray(m.GetPointsAttr().Get(), dtype=float), list(m.GetFaceVertexCountsAttr().Get()),
            list(m.GetFaceVertexIndicesAttr().Get()))


def test_displace_noise_moves_points_along_normals_the_same_each_time(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/Rock", radius1=0.5, dimx2=48, dimy2=24)
    scene.add("displace", ball, prim_path="/Rock", amplitude=0.05, frequency=3.0, seed=7)
    points, _, _ = _mesh(scene.get_stage(), "/Rock")
    r = np.linalg.norm(points, axis=1)
    assert r.min() < 0.5 - 0.005 and r.max() > 0.5 + 0.005 and r.max() < 0.5 + 0.06
    again = Scene(Usd.Stage.CreateInMemory(), "pytest2")
    b = again.add("mesh", mesh_type="sphere", prim_path="/Rock", radius1=0.5, dimx2=48, dimy2=24)
    again.add("displace", b, prim_path="/Rock", amplitude=0.05, frequency=3.0, seed=7)
    assert np.allclose(_mesh(again.get_stage(), "/Rock")[0], points)
    again.close()


def test_displace_wave_pleats_a_sheet(scene):
    sheet = scene.add("mesh", mesh_type="grid", prim_path="/Curtain", dimx1=40, dimy1=2, width1=1.0, height2=1.0)
    scene.add("displace", sheet, prim_path="/Curtain", mode="Wave", direction="Y", amplitude=0.02,
              wave_axis="X", wavelength=0.1)
    points, _, _ = _mesh(scene.get_stage(), "/Curtain")
    assert points[:, 1].max() == pytest.approx(0.02, abs=2e-3) and points[:, 1].min() == pytest.approx(-0.02, abs=2e-3)
