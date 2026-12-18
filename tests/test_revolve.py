"""Revolve: a profile turned about Y, closed at the axis, wound outward."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "revolve", Path(__file__).resolve().parents[1] / "chunks" / "modelling" / "revolve.py")
revolve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(revolve)


def _volume(points, counts, indices):
    at, v = 0, 0.0
    for c in counts:
        f = points[indices[at:at + c]]
        for t in range(1, c - 1):
            v += float(np.dot(f[0], np.cross(f[t], f[t + 1])))
        at += c
    return v / 6


def _edges_shared_twice(counts, indices):
    edges = {}
    at = 0
    for c in counts:
        f = indices[at:at + c]
        for t in range(c):
            e = tuple(sorted((f[t], f[(t + 1) % c])))
            edges[e] = edges.get(e, 0) + 1
        at += c
    return all(n == 2 for n in edges.values())


def test_a_profile_ending_on_the_axis_is_a_closed_solid_wound_outward():
    """The lamp base: a frustum, its volume positive and close to pi h (R^2 + R r + r^2) / 3."""
    points, counts, indices, groups = revolve.build(revolve.parse_profile("0 0, 0.07 0, 0.06 0.02, 0 0.02"),
                                                    128, 360.0, False)
    exact = math.pi * 0.02 * (0.07 ** 2 + 0.07 * 0.06 + 0.06 ** 2) / 3
    assert _volume(points, counts, indices) == pytest.approx(exact, rel=2e-3)
    assert _edges_shared_twice(counts, indices)
    assert set(groups) == {"outside", "start", "end"} and not groups["start"]


def test_a_profile_drawn_top_down_is_wound_the_same():
    points, counts, indices, _ = revolve.build(revolve.parse_profile("0 0.02, 0.06 0.02, 0.07 0, 0 0"),
                                               64, 360.0, False)
    assert _volume(points, counts, indices) > 0


def test_a_closed_section_part_way_round_is_capped():
    """A quarter of a ring: the section caps both cut ends, and the solid is closed."""
    points, counts, indices, groups = revolve.build(
        revolve.parse_profile("0.1 0, 0.12 0, 0.12 0.02, 0.1 0.02"), 16, 90.0, True)
    assert len(groups["start"]) == 2 and len(groups["end"]) == 2   # the square section, in two triangles
    assert _edges_shared_twice(counts, indices)
    exact = math.pi / 4 * (0.12 ** 2 - 0.1 ** 2) * 0.02
    assert _volume(points, counts, indices) == pytest.approx(exact, rel=3e-2)


@pytest.mark.parametrize("text", ["0 0, 0.1 0, 0.1 0.05, 0 0.05", "0 0.05, 0.1 0.05, 0.1 0, 0 0"])
def test_a_solid_turned_part_way_round_is_capped_and_closed(text):
    """A cake slice: a disc's section turned 60 degrees, both cut faces capped, whichever way it is drawn."""
    points, counts, indices, groups = revolve.build(revolve.parse_profile(text), 64, 60.0, False)
    assert groups["start"] and groups["end"]
    assert _edges_shared_twice(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(math.pi * 0.1 ** 2 * 0.05 / 6, rel=2e-3)


def test_a_concave_section_part_way_round_is_capped_and_closed():
    """A bowl's section (an L-ish, concave outline) turned 90 degrees."""
    profile = revolve.parse_profile("0 0, 0.08 0, 0.08 0.06, 0.07 0.06, 0.07 0.01, 0 0.01")
    points, counts, indices, _ = revolve.build(profile, 32, 90.0, False)
    assert _edges_shared_twice(counts, indices)
    assert _volume(points, counts, indices) > 0


def test_a_negative_radius_is_refused():
    with pytest.raises(revolve.ProfileError):
        revolve.parse_profile("0 0, -0.1 0.1")


def _face_area(points, counts, indices, ids):
    at, out, faces = 0, 0.0, set(ids)
    for f, c in enumerate(counts):
        if f in faces:
            p = points[indices[at:at + c]]
            out += float(np.linalg.norm(sum(np.cross(p[t] - p[0], p[t + 1] - p[0]) for t in range(1, c - 1)))) / 2
        at += c
    return out


def test_no_flats_turns_the_profile_as_before():
    """Flats 0 (the default): Segments even columns round the axis, nothing welded, no flats group."""
    profile = revolve.parse_profile("0.1 0, 0.12 0, 0.12 0.02, 0.1 0.02")
    points, counts, _, groups = revolve.build(profile, 16, 360.0, True)
    assert len(points) == 4 * 16 and len(counts) == 4 * 16 and "flats" not in groups


def test_six_flats_make_a_hex_prism_with_sharp_corners():
    """A disc turned past its corners, cut by six flats 0.0065 from the axis: a 13 mm hex across flats."""
    d, h = 0.0065, 0.008
    points, counts, indices, groups = revolve.build(revolve.parse_profile(f"0 0, 0.009 0, 0.009 {h}, 0 {h}"),
                                                    48, 360.0, False, flats=6, flat_distance=d)
    assert _edges_shared_twice(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(2 * math.sqrt(3) * d * d * h, rel=1e-9)
    radial = np.hypot(points[:, 0], points[:, 2])
    assert radial.max() == pytest.approx(d / math.cos(math.radians(30)), rel=1e-9)   # the corners themselves
    side = 2 * d * math.tan(math.radians(30))
    assert _face_area(points, counts, indices, groups["flats"]) == pytest.approx(6 * side * h, rel=1e-9)


def test_a_chamfered_nut_keeps_round_corners_where_the_profile_is_inside_them():
    """A nut's section (a ring with a 30 degree chamfer top and bottom): the flats cut the sides, and the
    chamfer rounds off the corners, as a real nut is made from hex bar."""
    d, r_in = 0.0065, 0.0035
    profile = revolve.parse_profile(f"{r_in} 0, 0.0068 0, 0.0075 0.0012, 0.0075 0.0068, 0.0068 0.008, {r_in} 0.008")
    points, counts, indices, groups = revolve.build(profile, 48, 360.0, True, flats=6, flat_distance=d)
    assert _edges_shared_twice(counts, indices)
    assert _volume(points, counts, indices) > 0
    top = points[np.isclose(points[:, 1], 0.008)]
    assert np.hypot(top[:, 0], top[:, 2]).max() == pytest.approx(0.0068, rel=1e-9)   # the chamfer's circle
    outer = np.hypot(points[:, 0], points[:, 2])
    assert outer.max() == pytest.approx(0.0075, rel=1e-9)   # the corners: the profile's radius, not the hex's
    assert groups["flats"]


def test_one_flat_cuts_a_collar_flat_on_one_side():
    """The chronometer's window collar: a ring 0.03 to 0.04 with one flat 0.035 out along +Z."""
    d, ri, ro, h = 0.035, 0.03, 0.04, 0.01
    profile = revolve.parse_profile(f"{ri} 0, {ro} 0, {ro} {h}, {ri} {h}")
    points, counts, indices, groups = revolve.build(profile, 256, 360.0, True, flats=1, flat_distance=d)
    assert _edges_shared_twice(counts, indices)
    assert points[:, 2].max() == pytest.approx(d, rel=1e-9) and points[:, 2].min() == pytest.approx(-ro, rel=1e-9)
    half = math.acos(d / ro)
    segment = ro * ro * (half - math.sin(half) * math.cos(half))   # the circle's area past the flat
    exact = (math.pi * (ro * ro - ri * ri) - segment) * h
    assert _volume(points, counts, indices) == pytest.approx(exact, rel=2e-4)
    assert _face_area(points, counts, indices, groups["flats"]) == pytest.approx(2 * ro * math.sin(half) * h, rel=1e-9)


def test_flat_angle_turns_the_flats_and_a_part_turn_stays_closed():
    """Flat Angle 90: the flat faces +X. Turned 180 degrees, capped, the half collar is still closed."""
    profile = revolve.parse_profile("0.03 0, 0.04 0, 0.04 0.01, 0.03 0.01")
    points, counts, indices, groups = revolve.build(profile, 32, 180.0, True, flats=1, flat_distance=0.035,
                                                    flat_angle=90.0)
    assert points[:, 0].max() == pytest.approx(0.035, rel=1e-9)
    assert groups["start"] and groups["end"] and groups["flats"]
    assert _edges_shared_twice(counts, indices)
    assert _volume(points, counts, indices) > 0
