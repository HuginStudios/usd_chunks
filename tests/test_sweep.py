"""Sweep: a section along a path, closed and wound outward; mitred corners keep their width."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from pxr import Usd

from usd_chunks.chunk_script import Scene

_spec = importlib.util.spec_from_file_location(
    "sweep", Path(__file__).resolve().parents[1] / "chunks" / "modelling" / "sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)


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


def test_a_circle_along_a_line_is_a_capped_cylinder_wound_outward():
    section, rnd = sweep.section_points("Circle", 0.05, 64, 0, 0, "")
    path = sweep.parse_points("0 0 0, 0 0.5 0")
    pts, counts, idx, groups, _ = sweep.build(section, rnd, path, False)
    assert _closed(counts, idx)
    assert _volume(pts, counts, idx) == pytest.approx(math.pi * 0.05 ** 2 * 0.5, rel=3e-3)
    assert groups["start"] and groups["end"]


def test_a_rectangle_round_a_square_is_a_mitred_frame_of_even_width():
    """A frame lying flat: the moulding round a 1 x 1 square stays 0.1 wide at the corners (v is up, so
    the width lies in the square's plane)."""
    section, rnd = sweep.section_points("Rectangle", 0, 0, 0.1, 0.02, "")
    path = sweep.parse_points("0 0 0, 1 0 0, 1 0 1, 0 0 1")
    pts, counts, idx, groups, _ = sweep.build(section, rnd, path, True)
    assert _closed(counts, idx) and not groups["start"]
    # The frame's outer edge is 0.05 outside the square: x from -0.05 to 1.05.
    assert pts[:, 0].min() == pytest.approx(-0.05, abs=1e-6) and pts[:, 0].max() == pytest.approx(1.05, abs=1e-6)
    assert abs(_volume(pts, counts, idx)) == pytest.approx(4 * 1.0 * 0.1 * 0.02, rel=1e-6)
    assert _volume(pts, counts, idx) > 0


def test_a_circle_round_a_closed_arc_is_a_torus_without_a_seam_twist():
    section, rnd = sweep.section_points("Circle", 0.02, 32, 0, 0, "")
    path = sweep.arc_points(0.2, 0, 360, "ZX", 96)[:-1]
    pts, counts, idx, _, _ = sweep.build(section, rnd, path, True)
    assert _closed(counts, idx)
    # The 32-gon section has 0.64 % less area than the circle.
    assert _volume(pts, counts, idx) == pytest.approx(2 * math.pi ** 2 * 0.2 * 0.02 ** 2, rel=1e-2)


def test_corner_radius_bends_a_pipe_through_an_arc():
    path = sweep.round_corners(sweep.parse_points("0 0 0, 0 1 0, 1 1 0"), 0.2, False, 16)
    # The corner is cut: no point near (0, 1), and the arc passes 0.2 * (1 - 1/sqrt2) inside it.
    assert np.min(np.linalg.norm(path - np.array([0, 1, 0]), axis=1)) == pytest.approx(
        0.2 * (math.sqrt(2) - 1), abs=1e-3)


def test_a_helix_climbs_pitch_per_turn():
    pts = sweep.helix_points(0.03, 0.01, 5, 24)
    assert pts[-1, 1] == pytest.approx(0.05)
    assert np.allclose(np.hypot(pts[:, 0], pts[:, 2]), 0.03)
    section, rnd = sweep.section_points("Circle", 0.002, 12, 0, 0, "")
    p, c, i, _, _ = sweep.build(section, rnd, pts, False)
    assert _closed(c, i) and _volume(p, c, i) > 0


def test_twist_and_end_scale():
    section, rnd = sweep.section_points("Rectangle", 0, 0, 0.1, 0.02, "")
    path = sweep.parse_points("0 0 0, 0 0 0.5, 0 0 1")
    pts, counts, idx, _, _ = sweep.build(section, rnd, path, False, twist=90, end_scale=0.5)
    last = pts[-4:]
    # At the end: half the size and turned a quarter, so the 0.1 side now runs up (y) and is 0.05 long.
    assert np.ptp(last[:, 1]) == pytest.approx(0.05, abs=1e-6) and np.ptp(last[:, 0]) == pytest.approx(0.01, abs=1e-6)


def test_bad_points_say_what_is_wrong():
    with pytest.raises(sweep.SweepError, match="threes"):
        sweep.parse_points("0 0 0, 1 1")
    with pytest.raises(sweep.SweepError, match="two points"):
        sweep.parse_points("0 0 0")


def test_twist_on_a_straight_two_point_path_gets_rings_to_turn():
    section, rnd = sweep.section_points("Rectangle", 0, 0, 0.04, 0.02, "")
    pts, counts, idx, _, _ = sweep.build(section, rnd, sweep.parse_points("0 0 0, 0 0.2 0"), False, twist=180)
    assert _closed(counts, idx)
    assert _volume(pts, counts, idx) == pytest.approx(0.04 * 0.02 * 0.2, rel=3e-2)   # a twisted bar keeps its volume (to the quads' fold)


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def test_sweep_chunk_writes_groups_and_says_why_it_cant(scene):
    ok = scene.add("sweep", prim_path="/S/ok", section="Circle", radius=0.01, path_type="Helix",
                   helix_radius=0.03, pitch=0.01, turns=3)
    assert "faces at /S/ok" in ok.get_param("readout").value
    bad = scene.add("sweep", ok, prim_path="/S/bad-name", section="Circle", radius=0.01)
    assert "valid prim path" in bad.get_param("readout").value
