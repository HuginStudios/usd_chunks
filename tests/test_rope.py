"""Rope hangs curves between points on other prims, each sagging like a hanging chain."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Usd, UsdGeom
from scipy.optimize import brentq

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _world(stage, path):
    prim = stage.GetPrimAtPath(path)
    m = np.asarray(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim))
    p = np.asarray(UsdGeom.PointBased(prim).GetPointsAttr().Get(), dtype=float)
    return p @ m[:3, :3] + m[3, :3]


def _strands(stage, path):
    curves = UsdGeom.BasisCurves(stage.GetPrimAtPath(path))
    assert curves, f"no BasisCurves at {path}"
    counts = list(curves.GetCurveVertexCountsAttr().Get())
    return np.split(_world(stage, path), np.cumsum(counts)[:-1])


def _gap(strand):
    """The largest gap, straight down (-Y), between a strand and the straight line between its ends."""
    d = strand[-1] - strand[0]
    across = np.hypot(d[0], d[2])
    x = np.hypot(strand[:, 0] - strand[0, 0], strand[:, 2] - strand[0, 2])
    return float(np.max(strand[0, 1] + d[1] * x / across - strand[:, 1]))


def _ship(scene, *after):
    """A 4 x 2 deck (four corner points, y = 0) and a 6 tall mast standing on it, its top face grouped 'top'."""
    deck = scene.add("mesh", *after, mesh_type="grid", prim_path="/Ship/deck", dimx1=2, dimy1=2, width1=4.0,
                     height2=2.0)
    mast = scene.add("mesh", deck, mesh_type="cube", prim_path="/Ship/mast", width=0.2, height=6.0, depth=0.2)
    stood = scene.add("transform", mast, primpath_location="/Ship/mast", ty=0.0)
    return scene.add("select_elements", stood, prim_path="/Ship/mast", method="Facing", group="top", show=False)


def _posts(scene, a=(-5.0, 2.0), b=(5.0, 2.0)):
    """Two small posts, their middles at (x, y, 0) (a cube stands on its base)."""
    post_a = scene.add("mesh", mesh_type="cube", prim_path="/a", width=0.1, height=0.1, depth=0.1)
    post_b = scene.add("mesh", post_a, mesh_type="cube", prim_path="/b", width=0.1, height=0.1, depth=0.1)
    moved = scene.add("transform", post_b, primpath_location="/a", tx=a[0], ty=a[1] - 0.05)
    return scene.add("transform", moved, primpath_location="/b", tx=b[0], ty=b[1] - 0.05)


def test_shrouds_fan_from_the_masthead_to_every_deck_corner(scene):
    top = _ship(scene)
    node = scene.add("rope", top, prim_path="/Ship/mast", from_group="top", to_path="/Ship/deck", sag=0.2,
                     points=60)
    stage = scene.get_stage()
    strands = _strands(stage, f"/Ship/{node.name}")
    corners = _world(stage, "/Ship/deck")
    masthead = _world(stage, "/Ship/mast")[np.asarray(_world(stage, "/Ship/mast"))[:, 1] > 5.9].mean(axis=0)
    assert len(strands) == 4
    assert np.allclose(masthead, (0.0, 6.0, 0.0), atol=1e-5)
    for strand in strands:
        assert len(strand) == 60
        assert np.allclose(strand[0], masthead, atol=1e-5)
        assert np.min(np.linalg.norm(corners - strand[-1], axis=1)) < 1e-5
        assert _gap(strand) == pytest.approx(0.2, abs=2e-3)
    assert {tuple(np.round(s[-1], 4)) for s in strands} == {tuple(np.round(c, 4)) for c in corners}
    assert node.get_param("readout").value == f"4 ropes at /Ship/{node.name}"
    assert node.get_param("out_curves").value == f"/Ship/{node.name}"
    curves = UsdGeom.BasisCurves(stage.GetPrimAtPath(f"/Ship/{node.name}"))
    assert curves.GetTypeAttr().Get() == UsdGeom.Tokens.linear
    assert list(curves.GetWidthsAttr().Get()) == pytest.approx([0.02])


def test_a_level_rope_hangs_as_a_catenary_with_its_points_evenly_along_it(scene):
    posts = _posts(scene)
    node = scene.add("rope", posts, prim_path="/a", to_path="/b", to_at="Centre", sag=1.0, points=101)
    (strand,) = _strands(scene.get_stage(), f"/{node.name}")
    assert np.allclose(strand[[0, -1]], [(-5.0, 2.0, 0.0), (5.0, 2.0, 0.0)], atol=1e-5)
    assert strand[:, 1].min() == pytest.approx(1.0, abs=1e-5)  # the middle point, 1 below the ends
    # A chain hanging from x = -5 to 5 with its lowest point 1 below them: y = a cosh(x / a) + c.
    a = brentq(lambda a: a * np.cosh(5.0 / a) - a - 1.0, 1.0, 100.0)
    assert strand[:, 1] - 1.0 == pytest.approx(a * (np.cosh(strand[:, 0] / a) - 1.0), abs=1e-5)
    assert np.allclose(strand[:, 2], 0.0)
    steps = np.linalg.norm(np.diff(strand, axis=0), axis=1)
    assert steps == pytest.approx(np.full(100, steps.mean()), rel=1e-5)


def test_sag_is_the_largest_gap_below_the_line_when_the_ends_are_at_different_heights(scene):
    posts = _posts(scene, a=(-3.0, 1.0), b=(4.0, 5.0))
    node = scene.add("rope", posts, prim_path="/a", to_path="/b", to_at="Centre", sag=0.4, points=400)
    (strand,) = _strands(scene.get_stage(), f"/{node.name}")
    assert np.allclose(strand[[0, -1]], [(-3.0, 1.0, 0.0), (4.0, 5.0, 0.0)], atol=1e-5)
    assert _gap(strand) == pytest.approx(0.4, abs=1e-4)
    assert np.all(np.diff(strand[:, 1]) > 0)  # this little sag on a steep rope: it climbs all the way


def test_as_many_ends_on_both_sides_pair_up_shortest(scene):
    deck = scene.add("mesh", mesh_type="grid", prim_path="/deck", dimx1=2, dimy1=2, width1=4.0, height2=2.0)
    yard = scene.add("mesh", deck, mesh_type="grid", prim_path="/yard", dimx1=2, dimy1=2, width1=4.0, height2=2.0)
    turned = scene.add("transform", yard, primpath_location="/yard", ty=5.0, ry=180.0)  # its points in the other order
    node = scene.add("rope", turned, prim_path="/yard", from_at="Each Point", to_path="/deck", sag=0.0)
    stage = scene.get_stage()
    strands = _strands(stage, f"/{node.name}")
    assert len(strands) == 4
    for strand in strands:  # straight down: every corner to the one under it
        assert np.allclose(strand[0, [0, 2]], strand[-1, [0, 2]], atol=1e-5)
        assert strand[0, 1] - strand[-1, 1] == pytest.approx(5.0)
        assert np.allclose(strand[:, [0, 2]], strand[0, [0, 2]], atol=1e-5)  # no sag: straight


def test_the_side_with_more_ends_ties_each_to_the_nearest_on_the_other(scene):
    deck = scene.add("mesh", mesh_type="grid", prim_path="/deck", dimx1=2, dimy1=2, width1=4.0, height2=2.0)
    yard = scene.add("mesh", deck, mesh_type="grid", prim_path="/yard", dimx1=2, dimy1=2, width1=6.0, height2=0.5)
    raised = scene.add("transform", yard, primpath_location="/yard", ty=4.0)
    node = scene.add("rope", raised, prim_path="/deck", from_at="Each Point", to_path="/yard",
                     to_group="points 0 3", sag=0.1)
    stage = scene.get_stage()
    strands = _strands(stage, f"/{node.name}")
    ends = _world(stage, "/yard")[[0, 3]]
    assert len(strands) == 4
    for strand in strands:
        nearest = ends[np.argmin(np.linalg.norm(ends - strand[0], axis=1))]
        assert np.allclose(strand[-1], nearest, atol=1e-5)
    assert {tuple(np.round(s[-1], 4)) for s in strands} == {tuple(np.round(e, 4)) for e in ends}


_MOVED_SHIP = """#usda 1.0
def Xform "Ship"
{
    double3 xformOp:translate = (10, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
"""


def test_the_ropes_follow_their_ends_and_sit_right_under_a_moved_parent(scene):
    rig = scene.add("inline_usd", code=_MOVED_SHIP)
    top = _ship(scene, rig)
    node = scene.add("rope", top, prim_path="/Ship/mast", from_group="top", to_path="/Ship/deck",
                     to_group="points 0", sag=0.3)
    stage = scene.get_stage()
    corner = _world(stage, "/Ship/deck")[0]
    (strand,) = _strands(stage, f"/Ship/{node.name}")
    assert np.allclose(strand[0], (10.0, 6.0, 0.0), atol=1e-5)
    assert np.allclose(strand[-1], corner, atol=1e-5)
    assert corner[0] < 10.0  # the deck moved with the ship
    stood = next(c for c in scene.get_chunks() if c.get_param("primpath_location")
                 and c.get_param("primpath_location").value == "/Ship/mast")
    stood.get_param("ty").value = 1.0  # the mast goes up a metre
    (strand,) = _strands(stage, f"/Ship/{node.name}")
    assert np.allclose(strand[0], (10.0, 7.0, 0.0), atol=1e-5)
    assert _gap(strand) == pytest.approx(0.3, abs=5e-3)


def test_straight_up_and_down_ropes_and_empty_or_missing_ends_say_so(scene):
    posts = _posts(scene, a=(0.0, 0.0), b=(0.0, 4.0))
    node = scene.add("rope", posts, prim_path="/a", to_path="/b", to_at="Centre", sag=0.5)
    (strand,) = _strands(scene.get_stage(), f"/{node.name}")
    assert np.allclose(strand[:, [0, 2]], 0.0, atol=1e-6)
    assert node.get_param("readout").value == f"1 rope at /{node.name}; 1 run straight up and down, so they can't sag"
    node.get_param("to_path").value = ""
    assert node.get_param("readout").value == "To: pick a prim"
    node.get_param("to_path").value = "/b"
    node.get_param("from_group").value = "rigging"
    assert node.get_param("readout").value == "From: a: there is no group called 'rigging'"
    node.get_param("from_group").value = ""
    node.get_param("to_path").value = "/nothing"
    assert node.get_param("readout").value == "To: nothing: there is no prim there"


def test_too_many_ropes_say_so_instead_of_taking_minutes(scene):
    """Each Point to Each Point on a 400,000-point mesh asked for 400,000 ropes and took 20 s."""
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=50, dimy1=50)
    node = scene.add("rope", grid, prim_path="/grid", from_at="Each Point", to_path="/grid", to_at="Centre")
    assert node.get_param("readout").value == "2500 ropes is too many (at most 2000): pick fewer ends"
    assert not scene.get_stage().GetPrimAtPath(f"/{node.name}")


def test_curves_to_mesh_sweeps_the_ropes_into_tubes_as_wide_as_width(scene):
    posts = _posts(scene)
    rope = scene.add("rope", posts, prim_path="/a", to_path="/b", to_at="Centre", sag=0.5, width=0.04)
    scene.add("curves_to_mesh", rope, curves_prim=rope.get_param("out_curves"), primpath_location="/rope_mesh",
              sides=8)
    stage = scene.get_stage()
    (strand,) = _strands(stage, f"/{rope.name}")
    tube = _world(stage, "/rope_mesh")
    assert len(tube) >= 8 * len(strand)
    # Each ring of the tube sits round a point of the rope, 0.02 (half the width) from it.
    nearest = np.min(np.linalg.norm(tube[:, None, :] - strand[None, :, :], axis=2), axis=1)
    assert nearest == pytest.approx(np.full(len(tube), 0.02), abs=1e-4)
