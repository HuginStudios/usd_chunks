"""Superellipsoid: one mesh that is a sphere, a cube, a cylinder, an octahedron or a star."""
from __future__ import annotations

import importlib.util
import logging
import math
from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from usd_chunks.chunk_script import Scene

_spec = importlib.util.spec_from_file_location(
    "superellipsoid", Path(__file__).resolve().parents[1] / "chunks" / "modelling" / "superellipsoid.py")
se = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(se)


def _volume(points, counts, indices):
    at, v = 0, 0.0
    idx = np.asarray(indices)
    for c in counts:
        f = points[idx[at:at + c]]
        for t in range(1, c - 1):
            v += float(np.dot(f[0], np.cross(f[t], f[t + 1])))
        at += c
    return v / 6


def _closed(counts, indices):
    edges, at = {}, 0
    for c in counts:
        f = indices[at:at + c]
        for t in range(c):
            e = tuple(sorted((f[t], f[(t + 1) % c])))
            edges[e] = edges.get(e, 0) + 1
        at += c
    return all(n == 2 for n in edges.values())


@pytest.mark.parametrize("preset", [p for p, e in se.PRESETS.items() if e])
def test_every_preset_is_closed_outward_and_fills_its_size(preset):
    ew, ns = se.PRESETS[preset]
    pts, counts, indices, uv = se.build((0.5, 0.4, 0.3), ew, ns, 24, 48)
    assert _closed(counts, indices)
    assert _volume(pts, counts, indices) > 0                       # faces wind outward
    vn = se.vertex_normals(pts, counts, indices)
    assert np.isfinite(vn).all() and (np.sum(vn * pts, axis=1) > 0).all()
    assert np.allclose(pts.max(axis=0), (0.5, 0.4, 0.3)) and np.allclose(pts.min(axis=0), (-0.5, -0.4, -0.3))
    assert len(uv) == len(indices) and uv.min() >= 0 and uv.max() <= 1


@pytest.mark.parametrize("segments", [4, 5, 7, 24, 127])
@pytest.mark.parametrize("preset", ["Sphere", "Cylinder", "Spiky Star"])
def test_the_mesh_reaches_its_size_at_odd_and_even_segments(preset, segments):
    # An odd Segments used to leave out the ring round the middle and the columns on two axes:
    # at 5 a sphere fell 5% short of its Size and the Spiky Star's tips 22%.
    size = (0.5, 0.4, 0.3)
    pts, *_ = se.build(size, *se.PRESETS[preset], segments, 2 * segments)
    assert np.allclose(pts.max(axis=0), size) and np.allclose(pts.min(axis=0), np.negative(size))


def test_the_cylinder_stands_up_on_y():
    # Poles on Y, like Mesh's sphere and Revolve's axis: on a Y-up stage the Cylinder stands, its
    # caps flat at the top and bottom and every point within its radius of the Y axis.
    pts, *_ = se.build((0.5, 1.0, 0.5), *se.PRESETS["Cylinder"], 24, 48)
    assert np.hypot(pts[:, 0], pts[:, 2]).max() == pytest.approx(0.5)
    assert (pts[:, 1].min(), pts[:, 1].max()) == pytest.approx((-1.0, 1.0))
    cap = pts[pts[:, 1] > 0.99]
    assert np.hypot(cap[:, 0], cap[:, 2]).max() > 0.4                     # a flat top, not a point


@pytest.mark.parametrize("exponent", [0.01, 0.1])
def test_a_small_exponent_keeps_the_mesh_symmetric(exponent):
    # cos(pi/2) is 6e-17, not 0: raised to 0.01 it was 0.69, so the point in the middle of each
    # flat side sat 69% of the way to one edge.
    pts, *_ = se.build((1, 1, 1), exponent, exponent, 24, 48)
    for axis in range(3):
        coords = np.sort(pts[:, axis])
        assert np.allclose(coords, -coords[::-1], atol=1e-9)


@pytest.mark.parametrize("ew, ns, volume", [
    (1.0, 1.0, 4 / 3 * math.pi),   # sphere
    (2.0, 2.0, 4 / 3),             # octahedron
    (1.0, 0.02, 2 * math.pi),      # cylinder, height 2
    (0.02, 0.02, 8.0),             # cube
])
def test_the_exponents_make_the_shapes_they_name(ew, ns, volume):
    pts, counts, indices, _ = se.build((1, 1, 1), ew, ns, 96, 192)
    assert _volume(pts, counts, indices) == pytest.approx(volume, rel=0.02)


def test_the_chunk_writes_the_mesh_where_it_is_told():
    stage = Usd.Stage.CreateInMemory()
    scene = Scene(stage, "pytest")
    try:
        node = scene.add("superellipsoid", prim_path="/shapes/star", preset="Star", size=(1.0, 2.0, 1.0),
                         segments=8, translate=(0.0, 3.0, 0.0))
        scene.set_output(node)
        scene.execute()
        mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/shapes/star"))
        assert mesh and len(mesh.GetFaceVertexCountsAttr().Get()) == 8 * 16
        lo, hi = mesh.GetExtentAttr().Get()
        assert (lo[1], hi[1]) == pytest.approx((1.0, 5.0))                # poles on Y, moved up 3
        assert mesh.GetPrim().GetAttribute("primvars:st").IsValid()
        assert "Star: 128 faces at /shapes/star" == node.get_param("readout").value

        node.get_param("preset").value = "Sphere"                  # a new preset re-cooks
        scene.execute()
        lo, hi = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/shapes/star")).GetExtentAttr().Get()
        assert (lo[0], hi[0]) == pytest.approx((-1.0, 1.0))
        assert node.get_param("readout").value.startswith("Sphere: ")

        node.get_param("prim_path").value = ""                     # nothing to make: no mesh, and it says why
        scene.execute()
        assert not scene.get_stage().GetPrimAtPath("/shapes/star")
        assert "valid prim path" in node.get_param("readout").value
    finally:
        scene.close()


def test_a_zero_size_writes_nothing_and_warns_the_script(caplog):
    scene = Scene(Usd.Stage.CreateInMemory(), "pytest")
    try:
        with caplog.at_level(logging.WARNING, logger="usd_chunks"):
            node = scene.add("superellipsoid", prim_path="/s", size=(0.0, 1.0, 1.0))
            scene.set_output(node)
            scene.execute()
        assert not scene.get_stage().GetPrimAtPath("/s")
        # Under usd_chunks, whose handler prints, so a script running the chunk sees why.
        assert any(r.name.startswith("usd_chunks.") and "Size must be more than 0" in r.getMessage()
                   for r in caplog.records)
    finally:
        scene.close()
