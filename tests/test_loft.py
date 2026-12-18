"""Loft: Match keeps the sections' points or corners in step instead of spreading them by length."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from usd_chunks.chunk_script import Scene

_spec = importlib.util.spec_from_file_location(
    "loft", Path(__file__).resolve().parents[1] / "chunks" / "modelling" / "loft.py")
loft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loft)


def _cabin(k):
    """A body's section with a cabin on top, standing k of its height (0: squashed onto the bonnet)."""
    right = [(0.0, 0.0), (0.6, 0.0), (0.65, 0.1), (0.65, 0.5), (0.6, 0.52)]
    right += [(z, 0.52 + h * max(k, 0.004)) for z, h in ((0.55, 0.05), (0.5, 0.4), (0.4, 0.5), (0.0, 0.52))]
    return right + [(-z, y) for z, y in reversed(right[1:-1])]


def _text(sections):
    return "; ".join(f"{d}: points(\"{', '.join(f'{u} {v}' for u, v in pts)}\")" for d, pts in sections)


def _miss(loop, ring):
    """How far the furthest point of the loop lies from the closed polyline ring."""
    a, b = ring, np.roll(ring, -1, axis=0)
    ab = b - a
    worst = 0.0
    for p in loop:
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
        worst = max(worst, float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1))))
    return worst


CABIN = [(0.0, _cabin(0.0)), (0.3, _cabin(0.1)), (0.6, _cabin(0.6)), (0.9, _cabin(1.0))]


def test_match_length_spreads_points_by_length_and_cuts_a_rising_cabins_corners():
    """The old way, still the default: the rings miss the sections' corners as the cabin grows."""
    pytest.importorskip("manifold3d")
    sections = loft.parse_sections(_text(CABIN))
    _, rings = loft.interpolate(sections, 48, 1, False)
    _, same = loft.interpolate(sections, 48, 1, False, "Length")
    assert np.array_equal(rings, same)
    assert max(_miss(loop, ring) for (_, loop), ring in zip(sections, rings)) > 0.005


def test_match_points_joins_point_to_point_and_keeps_every_section_point():
    sections = loft.parse_sections(_text(CABIN), keep_start=True)
    _, rings = loft.interpolate(sections, 48, 1, False, "Points")
    for (_, loop), ring in zip(sections, rings):
        assert _miss(loop, ring) < 1e-12
    # Point k of every section is the same ring index: the belt corner (0.65, 0.5) stays one line along it.
    belt = [int(np.argmin(np.linalg.norm(ring - (0.65, 0.5), axis=1))) for ring in rings]
    assert len(set(belt)) == 1 and np.allclose(rings[:, belt[0]], (0.65, 0.5))


def test_match_points_keeps_each_sections_first_point_first_whichever_way_it_is_drawn():
    pts = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    sections = loft.parse_sections(f"0: points(\"{', '.join(f'{u} {v}' for u, v in pts)}\"); "
                                   f"1: points(\"{', '.join(f'{u} {v}' for u, v in pts[::-1])}\")", keep_start=True)
    _, rings = loft.interpolate(sections, 8, 1, False, "Points")
    # The second is drawn clockwise: it is turned to run anticlockwise, still from its first point (0 -1).
    assert np.allclose(rings[0, 0], (1, 0)) and np.allclose(rings[1, 0], (0, -1))
    assert np.allclose(rings[1, 2], (1, 0))


def test_match_points_needs_the_same_count_and_says_so():
    pytest.importorskip("manifold3d")
    with pytest.raises(loft.LoftError, match="same number of points"):
        loft.interpolate(loft.parse_sections("0: rect(0.1, 0.1); 1: circle(0.05)", keep_start=True), 32, 2, True,
                         "Points")


def test_match_corners_joins_a_chined_hulls_chines_with_unequal_points():
    """Two hull sections, a V bottom with chines at the same corners, one with extra points along its sides:
    Corners puts a ring point on every chine of both, which Length does not."""
    pytest.importorskip("manifold3d")
    a = [(0.0, -0.3), (0.4, -0.1), (0.5, 0.2), (-0.5, 0.2), (-0.4, -0.1)]
    b = [(0.0, -0.2), (0.15, -0.15), (0.35, -0.05), (0.4, 0.1), (0.42, 0.3), (-0.42, 0.3), (-0.4, 0.1),
         (-0.35, -0.05), (-0.15, -0.15)]
    sections = loft.parse_sections(_text([(0.0, a), (1.0, b)]))
    _, rings = loft.interpolate(sections, 40, 1, False, "Corners", 20.0)
    for (_, loop), ring in zip(sections, rings):
        for c in loft.corners(loop, 20.0):
            assert np.min(np.linalg.norm(ring - loop[c], axis=1)) < 1e-12
    # Corner k sits at the same ring index on both: the chines run straight along the hull.
    idx = [[int(np.argmin(np.linalg.norm(ring - loop[c], axis=1))) for c in loft.corners(loop, 20.0)]
           for (_, loop), ring in zip(sections, rings)]
    assert sorted(idx[0]) == sorted(idx[1])


def test_match_corners_square_to_smaller_rect_keeps_its_corners():
    pytest.importorskip("manifold3d")
    sections = loft.parse_sections("0: rect(0.2, 0.2); 1: rect(0.1, 0.05)")
    _, rings = loft.interpolate(sections, 32, 4, True, "Corners")
    assert len(rings[0]) == 32
    for (_, loop), ring in zip(sections, (rings[0], rings[-1])):
        for p in loop:
            assert np.min(np.linalg.norm(ring - p, axis=1)) < 1e-12


def test_match_corners_needs_the_same_corners_and_says_so():
    pytest.importorskip("manifold3d")
    with pytest.raises(loft.LoftError, match="same number of corners"):
        loft.interpolate(loft.parse_sections("0: rect(0.1, 0.1); 1: points(\"0 0, 1 0, 0 1\")"), 32, 2, True,
                         "Corners")
    with pytest.raises(loft.LoftError, match="no corner"):
        loft.interpolate(loft.parse_sections("0: circle(0.1); 1: circle(0.2)"), 32, 2, True, "Corners")


def test_a_tip_still_closes_a_matched_loft():
    pytest.importorskip("manifold3d")
    pts, counts, indices, _ = loft.build(loft.parse_sections("0: rect(0.1, 0.1); 0.2: rect(0.05, 0.05); 0.3: tip"),
                                         16, 4, True, None, match="Corners")
    pts, counts, indices = loft.weld_tips(pts, counts, indices)
    edges = {}
    at = 0
    for c in counts:
        f = indices[at:at + c]
        for t in range(c):
            e = tuple(sorted((f[t], f[(t + 1) % c])))
            edges[e] = edges.get(e, 0) + 1
        at += c
    assert all(n == 2 for n in edges.values())


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def test_the_chunk_lofts_with_match_points_and_reports_a_count_mismatch(scene):
    pytest.importorskip("manifold3d")
    node = scene.add("loft", prim_path="/Car/body", sections=_text(CABIN), axis="X", resolution=48, samples=1,
                     smooth=False, match="Points")
    mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/Car/body"))
    assert mesh and len(mesh.GetPointsAttr().Get()) == 4 * 48
    assert "4 sections" in node.get_param("readout").value
    bad = scene.add("loft", node, prim_path="/Car/bad", sections="0: rect(0.1, 0.1); 1: circle(0.05)", match="Points")
    assert "same number of points" in bad.get_param("readout").value


def test_match_points_starts_a_shape_made_section_at_its_first_point_from_u():
    """rect() has its own start: both rects start at their +u +v corner, so corners join corners."""
    pytest.importorskip("manifold3d")
    sections = loft.parse_sections("0: rect(0.2, 0.1); 1: rect(0.1, 0.4); 2: 0.3 0.3, -0.3 0.3, -0.3 -0.3, 0.3 -0.3",
                                   keep_start=True)
    _, rings = loft.interpolate(sections, 8, 1, False, "Points")
    assert np.allclose(rings[0, 0], (0.1, 0.05)) and np.allclose(rings[1, 0], (0.05, 0.2))
    assert np.allclose(rings[2, 0], (0.3, 0.3))   # plain pairs: as written
