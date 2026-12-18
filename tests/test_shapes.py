"""The outline language: shapes, cuts and holes, for Profile Solid and Sweep."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parents[1] / "chunks" / "modelling"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


shapes = _load("shapes")
profile_solid = _load("profile_solid")
sweep = _load("sweep")


def _area(loops):
    return sum(shapes.signed_area(lp) for lp in loops)


def _volume(points, counts, indices):
    at, v = 0, 0.0
    for c in counts:
        f = points[indices[at:at + c]]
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


def test_plain_numbers_are_a_corner_list():
    assert shapes.is_plain("0 0, 1 0, 1 1") and not shapes.is_plain("rect(1, 1)")
    assert len(shapes.parse("0 0, 1 0, 1 1")[0]) == 3


def test_a_ring_is_a_circle_minus_a_circle_with_a_hole():
    pytest.importorskip("manifold3d")
    loops = shapes.parse("circle(0.05, n=256) - circle(0.04, n=256)")
    assert len(loops) == 2
    assert sorted(np.sign([shapes.signed_area(lp) for lp in loops])) == [-1, 1]   # outer and hole
    assert _area(loops) == pytest.approx(math.pi * (0.05 ** 2 - 0.04 ** 2), rel=1e-3)


@pytest.mark.parametrize("text, area", [
    ("rect(0.4, 0.3)", 0.12),
    ("rect(0.4, 0.3, r=0.05, n=64)", 0.12 - (4 - math.pi) * 0.05 ** 2),
    ("slot(0.1, 0.03, n=128)", (0.1 - 0.03) * 0.03 + math.pi * 0.015 ** 2),
    ("sector(0.1, 0.2, 0, 90, n=256)", math.pi / 4 * (0.2 ** 2 - 0.1 ** 2)),
    ("arch(0.8, 2.0, n=128)", 0.8 * 1.6 + math.pi * 0.4 ** 2 / 2),
    ("offset(rect(0.2, 0.2), 0.01)", 0.2 * 0.2 + 4 * 0.2 * 0.01 + math.pi * 0.01 ** 2),
    ("move(rect(0.1, 0.1), 5, 5) + rect(0.1, 0.1)", 0.02),
])
def test_shapes_have_the_area_they_should(text, area):
    pytest.importorskip("manifold3d")
    assert _area(shapes.parse(text)) == pytest.approx(area, rel=2e-3)


def test_a_gear_has_its_teeth_between_root_and_tip():
    pytest.importorskip("manifold3d")
    loops = shapes.parse("gear(24, 0.002)")
    r = np.hypot(*loops[0].T)
    assert r.max() == pytest.approx(0.002 * 13, rel=1e-6)          # tip: pitch radius + module
    assert r.min() == pytest.approx(0.002 * (12 - 1.25), rel=1e-6)   # root: pitch radius - 1.25 module


def test_errors_name_the_problem():
    pytest.importorskip("manifold3d")
    with pytest.raises(shapes.ShapeError, match="no shape called 'box'"):
        shapes.parse("box(1, 1)")
    with pytest.raises(shapes.ShapeError, match="empty"):
        shapes.parse("rect(0.1, 0.1) - rect(0.2, 0.2)")
    with pytest.raises(shapes.ShapeError):
        shapes.parse("__import__('os')")


def test_profile_solid_with_a_hole_is_closed_and_has_hole_walls():
    pytest.importorskip("manifold3d")
    loops = shapes.parse("rect(0.4, 0.3) - circle(0.05, n=128)")
    points, counts, indices, groups = profile_solid.build_loops(loops, 0.02, "XY", True)
    assert _closed(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx((0.12 - math.pi * 0.05 ** 2) * 0.02, rel=1e-3)
    assert len(groups["holes"]) == 128


def test_a_hollow_section_sweeps_into_a_pipe_with_a_wall():
    pytest.importorskip("manifold3d")
    loops, rnd = sweep.section_points("Outline", 0, 0, 0, 0, "circle(0.01, n=64) - circle(0.008, n=64)")
    assert rnd
    path = sweep.parse_points("0 0 0, 0 0.2 0")
    pts, counts, idx, groups, _ = sweep.build(loops, rnd, path, False)
    assert _closed(counts, idx) and groups["inside"]
    assert _volume(pts, counts, idx) == pytest.approx(math.pi * (0.01 ** 2 - 0.008 ** 2) * 0.2, rel=3e-3)
    # Open ended (no caps): the outer wall still faces out.
    pts, counts, idx, _, _ = sweep.build(loops, rnd, path, False, caps=False)
    first = pts[idx[:4]]
    normal = np.cross(first[1] - first[0], first[3] - first[0])
    assert np.dot(normal, first.mean(axis=0) - np.array([0, first.mean(axis=0)[1], 0])) * (
        1 if np.linalg.norm(first[0, [0, 2]]) > 0.009 else -1) > 0


loft = _load("loft")


def test_a_loft_from_circle_to_circle_is_a_frustum():
    pytest.importorskip("manifold3d")
    sections = loft.parse_sections("0: circle(0.05, n=256); 0.2: circle(0.03, n=256)")
    pts, counts, idx, groups = loft.build(sections, 128, 4, False, None)
    assert _closed(counts, idx) and groups["start"] and groups["end"]
    exact = math.pi * 0.2 * (0.05 ** 2 + 0.05 * 0.03 + 0.03 ** 2) / 3
    assert _volume(pts, counts, idx) == pytest.approx(exact, rel=3e-3)


def test_a_loft_joins_unlike_sections_without_twist():
    """Round to square: each ring's first point is on the +u side, so the quads don't spiral."""
    pytest.importorskip("manifold3d")
    sections = loft.parse_sections("0: circle(0.03); 0.1: rect(0.05, 0.05)")
    pts, counts, idx, _ = loft.build(sections, 32, 6, True, None)
    rings = pts.reshape(-1, 32, 3)
    assert rings[0, 0, 0] > 0 and rings[-1, 0, 0] > 0 and abs(rings[-1, 0, 2]) < 1e-9
    assert _volume(pts, counts, idx) > 0


def test_a_loft_along_a_curved_spine_is_closed_and_outward():
    pytest.importorskip("manifold3d")
    sections = loft.parse_sections("0: ellipse(0.02, 0.01); 0.15: circle(0.012); 0.3: circle(0.004)")
    spine = sweep.catmull_rom(sweep.parse_points("0 0 0, 0.05 0.1 0, 0.15 0.2 0, 0.25 0.22 0"), False, 12)
    pts, counts, idx, _ = loft.build(sections, 24, 8, True, spine)
    assert _closed(counts, idx) and _volume(pts, counts, idx) > 0


def test_loft_sections_need_distances():
    with pytest.raises(loft.LoftError, match="distance: shape"):
        loft.parse_sections("circle(0.1); 0.2: circle(0.1)")


def _rect_inset_area(w, h, d):
    return (w - 2 * d) * (h - 2 * d)


@pytest.mark.parametrize("segments", [1, 6])
def test_profile_solid_round_rims_the_solid_and_keeps_it_closed(segments):
    """A 0.4 x 0.3 slab 0.05 thick, its rim rounded 0.01: closed, and its volume the integral of the inset
    outline's area through the depth (the rounded strips at front and back, straight between)."""
    pytest.importorskip("manifold3d")
    loops = [shapes.parse("rect(0.4, 0.3)")[0]]
    pts, counts, idx, groups = profile_solid.build_rounded(loops, 0.05, "ZX", True, 0.01, segments)
    assert _closed(counts, idx) and groups["round"] and groups["front"] and groups["back"]
    r, depth = 0.01, 0.05
    if segments == 6:
        z = np.linspace(0, np.pi / 2, 2001)
        rim = np.trapezoid([_rect_inset_area(0.4, 0.3, r * (1 - np.cos(a))) * r * np.cos(a) for a in z], z)
        exact = 2 * rim + 0.4 * 0.3 * (depth - 2 * r)
        assert _volume(pts, counts, idx) == pytest.approx(exact, rel=2e-3)
    assert _volume(pts, counts, idx) > 0
    assert pts[:, 1].max() == pytest.approx(0.025) and abs(pts[:, 0]).max() == pytest.approx(0.15)


def test_round_works_on_a_concave_outline_with_a_hole():
    """The figure-8 / guitar case Bevel couldn't do: concave outline, a sound hole, rounded rim, closed."""
    pytest.importorskip("manifold3d")
    loops = shapes.parse("spline('0 0, 0.17 0.05, 0.12 0.25, 0.16 0.45, 0 0.5, -0.16 0.45, -0.12 0.25, "
                         "-0.17 0.05', n=12) - move(circle(0.04), 0, 0.3)")
    pts, counts, idx, groups = profile_solid.build_rounded(loops, 0.1, "XY", True, 0.015, 4)
    assert _closed(counts, idx) and groups["holes"] and _volume(pts, counts, idx) > 0


def test_loft_closes_to_tips_and_runs_along_x():
    """A blimp hull: pointed at both ends (0 and a zero-size ellipse), lying along X; closed and outward."""
    pytest.importorskip("manifold3d")
    sections = loft.parse_sections("0: tip; 0.25: ellipse(0.1, 0.12); 0.75: ellipse(0.1, 0.12); 1: ellipse(0, 0)")
    pts, counts, idx, _ = loft.build(sections, 32, 6, True, None, axis="X")
    pts, counts, idx = loft.weld_tips(pts, counts, idx)
    assert _closed(counts, idx) and _volume(pts, counts, idx) > 0
    ext = pts.max(0) - pts.min(0)
    assert ext[0] == pytest.approx(1.0) and ext[2] == pytest.approx(0.2, abs=0.01) and ext[1] > ext[2]


def test_a_tip_in_the_middle_is_refused():
    pytest.importorskip("manifold3d")
    with pytest.raises(loft.LoftError, match="first or the last"):
        loft.parse_sections("0: circle(0.1); 0.5: tip; 1: circle(0.1)")


def test_profile_solid_custom_plane_puts_the_outline_between_three_points():
    """A blade on three 3D points A, B, C: Origin A, U toward B, V toward C."""

    class Node:
        def __init__(self, **v):
            self.v = v

        def get_param(self, name):
            return type("P", (), {"value": self.v[name]})() if name in self.v else None

    a, b, c = np.array([0.2, 0.1, 0.0]), np.array([0.6, 0.3, 0.1]), np.array([0.3, 0.5, 0.2])
    u, v = b - a, c - a
    lu = np.linalg.norm(u)
    vv = v - np.dot(v, u / lu) * u / lu
    outline = np.array([[0.0, 0.0], [lu, 0.0], [np.dot(v, u / lu), np.linalg.norm(vv)]])
    pts, counts, idx, _ = profile_solid.build(outline, 0.01, "XY", True)
    placed = profile_solid.custom_frame(pts, Node(origin=a, u_axis=u, v_axis=v))
    mid = (placed[:3] + placed[3:6]) / 2   # the two caps' corners, averaged: the outline itself
    assert np.allclose(mid, [a, b, c], atol=1e-9)


def test_placement_turns_and_moves_a_made_mesh():
    class Node:
        def get_param(self, name):
            return type("P", (), {"value": {"translate": (1.0, 2.0, 3.0), "rotate": (0.0, 90.0, 0.0)}[name]})()

    pts, nrm = shapes.place(Node(), np.array([[1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    assert np.allclose(pts, [[1.0, 2.0, 2.0]]) and np.allclose(nrm, [[0.0, 0.0, -1.0]])


def test_custom_plane_outline_in_axes_units_spans_three_points():
    class Node:
        def __init__(self, **v):
            self.v = v

        def get_param(self, name):
            return type("P", (), {"value": self.v[name]})() if name in self.v else None

    a, b, c = np.array([0.2, 0.1, 0.0]), np.array([0.6, 0.3, 0.1]), np.array([0.3, 0.5, 0.2])
    pts, _, _, _ = profile_solid.build(np.array([[0, 0], [1, 0], [0, 1.0]]), 0.01, "XY", True)
    placed = profile_solid.custom_frame(pts, Node(origin=a, u_axis=b - a, v_axis=c - a, axes_units=True))
    assert np.allclose((placed[:3] + placed[3:6]) / 2, [a, b, c], atol=1e-9)


def test_a_crossing_outline_warns_where_a_script_sees_it(caplog):
    from pxr import Usd

    from usd_chunks.chunk_script import Scene

    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    try:
        with caplog.at_level("WARNING"):
            s.add("profile_solid", prim_path="/bow", outline="0 0, 1 1, 1 0, 0 1")
        assert any("crosses itself" in r.getMessage() for r in caplog.records)
    finally:
        s.close()
