"""Rounded Box is a closed box with evenly rounded edges, and Pillow bulges its faces."""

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


def _closed_volume(points, counts, indices):
    edges, at, v = {}, 0, 0.0
    for c in counts:
        f = indices[at:at + c]
        q = points[f]
        for t in range(1, c - 1):
            v += float(np.dot(q[0], np.cross(q[t], q[t + 1])))
        for t in range(c):
            e = tuple(sorted((f[t], f[(t + 1) % c])))
            edges[e] = edges.get(e, 0) + 1
        at += c
    return all(n == 2 for n in edges.values()), v / 6


def test_rounded_box_is_closed_with_round_edges_and_flat_sides(scene):
    scene.add("rounded_box", prim_path="/Phone", width=0.07, height=0.008, depth=0.15, radius=0.004, segments=8)
    points, counts, indices = _mesh(scene.get_stage(), "/Phone")
    closed, volume = _closed_volume(points, counts, indices)
    assert closed and volume > 0
    lo, hi = points.min(axis=0), points.max(axis=0)
    assert np.allclose(lo, (-0.035, 0.0, -0.075), atol=1e-6) and np.allclose(hi, (0.035, 0.008, 0.075), atol=1e-6)
    # Rounded: a box minus what the rounding takes off, to within the segments' facets.
    r = 0.004
    exact = (0.07 * 0.008 * 0.15 - (4 - np.pi) * r * r * (0.07 + 0.008 + 0.15 - 6 * r)
             - (8 - 4 / 3 * np.pi) * r ** 3)
    assert volume == pytest.approx(exact, rel=2e-3)
    groups = {s.GetPrim().GetName() for s in UsdGeom.Subset.GetAllGeomSubsets(
        UsdGeom.Imageable(scene.get_stage().GetPrimAtPath("/Phone")))}
    assert {"top", "bottom", "front", "back", "left", "right"} <= groups


def test_pillow_bulges_the_faces_middle_not_its_edges(scene):
    scene.add("rounded_box", prim_path="/Cushion", width=0.5, height=0.1, depth=0.5, radius=0.03,
              divisions=8, pillow=0.03)
    points, _, _ = _mesh(scene.get_stage(), "/Cushion")
    assert points[:, 1].max() == pytest.approx(0.1 + 0.03, abs=2e-3)
    assert points[:, 0].max() == pytest.approx(0.25 + 0.03, abs=2e-3)
