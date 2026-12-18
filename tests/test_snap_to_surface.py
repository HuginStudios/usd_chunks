"""Snap to Surface moves points onto another mesh: nearest or along a ray, each point or the group as one."""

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


def _points(stage, path):
    return np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(), dtype=float)


def _ball_and_sheet(scene, sheet_y=2.0):
    """A sphere of radius 1 at the origin and a 3 x 3 sheet of 11 x 11 points above it."""
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=1.0, dimx2=48, dimy2=24)
    sheet = scene.add("mesh", ball, mesh_type="grid", prim_path="/sheet", dimx1=11, dimy1=11, width1=3.0,
                      height2=3.0)
    return scene.add("transform", sheet, primpath_location="/sheet", ty=sheet_y)


def _world(stage, path):
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    m = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
    p = _points(stage, path)
    return p @ m[:3, :3] + m[3, :3]


def test_each_point_dropped_along_a_ray_lies_on_the_sphere(scene):
    sheet = _ball_and_sheet(scene)
    node = scene.add("snap_to_surface", sheet, prim_path="/sheet", target="/ball", method="Along Direction")
    stage = scene.get_stage()
    world = _world(stage, "/sheet")
    over = np.hypot(world[:, 0], world[:, 2]) < 0.9
    radii = np.linalg.norm(world[over], axis=1)
    assert radii == pytest.approx(np.ones(len(radii)), abs=0.02)  # on the 48 x 24 sphere's faces
    assert np.allclose(world[~(np.hypot(world[:, 0], world[:, 2]) < 1.0)][:, 1], 2.0)  # missed: left alone
    reached = int(over.sum())
    assert node.get_param("readout").value.startswith("snapped ")
    assert int(node.get_param("readout").value.split()[1]) >= reached


def test_each_point_to_the_nearest_point_with_an_offset(scene):
    sheet = _ball_and_sheet(scene, sheet_y=1.5)
    scene.add("snap_to_surface", sheet, prim_path="/sheet", target="/ball", offset=0.1)
    radii = np.linalg.norm(_world(scene.get_stage(), "/sheet"), axis=1)
    assert radii == pytest.approx(np.full(len(radii), 1.1), abs=0.02)


def test_whole_group_drops_as_one_until_its_lowest_point_touches(scene):
    floor = scene.add("mesh", mesh_type="grid", prim_path="/floor", dimx1=2, dimy1=2, width1=10.0, height2=10.0)
    box = scene.add("mesh", floor, mesh_type="cube", prim_path="/box", width=1.0, height=1.0, depth=1.0)
    raised = scene.add("move_points", box, prim_path="/box", group="", ty=3.0, rx=20.0)
    stage = scene.get_stage()
    before = _points(stage, "/box")
    scene.add("snap_to_surface", raised, prim_path="/box", target="/floor", method="Along Direction", mode="Whole Group")
    after = _points(stage, "/box")
    assert after[:, 1].min() == pytest.approx(0.0, abs=1e-6)
    shift = after - before
    assert np.allclose(shift, shift[0])  # moved, not bent
    assert np.allclose(shift[0, [0, 2]], 0.0)  # straight down


def test_whole_group_nearest_brings_its_nearest_point_to_the_surface(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=1.0, dimx2=48, dimy2=24)
    box = scene.add("mesh", ball, mesh_type="cube", prim_path="/box", width=0.4, height=0.4, depth=0.4)
    away = scene.add("move_points", box, prim_path="/box", group="", tx=3.0)
    stage = scene.get_stage()
    before = _points(stage, "/box")
    scene.add("snap_to_surface", away, prim_path="/box", target="/ball", mode="Whole Group")
    after = _points(stage, "/box")
    assert np.linalg.norm(after, axis=1).min() == pytest.approx(1.0, abs=0.01)
    assert np.allclose(after - before, (after - before)[0])


def test_the_surfaces_transform_counts_and_a_change_to_it_follows(scene):
    floor = scene.add("mesh", mesh_type="grid", prim_path="/floor", dimx1=3, dimy1=3, width1=10.0, height2=10.0)
    lifted = scene.add("transform", floor, primpath_location="/floor", ty=2.0)
    sheet = scene.add("mesh", lifted, mesh_type="grid", prim_path="/sheet", dimx1=3, dimy1=3)
    high = scene.add("move_points", sheet, prim_path="/sheet", group="", ty=5.0)
    scene.add("snap_to_surface", high, prim_path="/sheet", target="/floor", method="Along Direction")
    stage = scene.get_stage()
    assert np.allclose(_world(stage, "/sheet")[:, 1], 2.0)
    lifted.get_param("ty").value = 3.0
    assert np.allclose(_world(stage, "/sheet")[:, 1], 3.0)


def test_both_ways_and_max_distance(scene):
    floor = scene.add("mesh", mesh_type="grid", prim_path="/floor", dimx1=2, dimy1=2, width1=10.0, height2=10.0)
    sheet = scene.add("mesh", floor, mesh_type="grid", prim_path="/sheet", dimx1=3, dimy1=3)
    low = scene.add("move_points", sheet, prim_path="/sheet", group="", ty=-1.0)
    node = scene.add("snap_to_surface", low, prim_path="/sheet", target="/floor", method="Along Direction")
    stage = scene.get_stage()
    assert node.get_param("readout").value == "nothing reached the surface"  # the floor is behind the rays
    node.get_param("both_ways").value = True
    assert np.allclose(_points(stage, "/sheet")[:, 1], 0.0)
    node.get_param("max_distance").value = 0.5
    assert node.get_param("readout").value == "nothing reached the surface"


def test_a_mesh_onto_itself_or_onto_nothing_says_so(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball")
    node = scene.add("snap_to_surface", ball, prim_path="/ball", target="/ball")
    assert node.get_param("readout").value == "can't snap a mesh onto itself"
    node.get_param("target").value = "/nothing"
    assert node.get_param("readout").value == "no mesh at '/nothing' to snap onto"


def test_keep_thickness_bends_a_plank_onto_a_curved_deck_and_keeps_it_a_plank(scene):
    deck = scene.add("mesh", mesh_type="sphere", prim_path="/deck", radius1=3.0, dimx2=64, dimy2=32)
    plank = scene.add("mesh", deck, mesh_type="cube", prim_path="/plank", width=2.0, height=0.05, depth=0.2,
                      dimx=21)
    high = scene.add("move_points", plank, prim_path="/plank", group="", ty=4.0)
    node = scene.add("snap_to_surface", high, prim_path="/plank", target="/deck", method="Along Direction",
                     keep_thickness=True)
    stage = scene.get_stage()
    kept = _points(stage, "/plank")
    node.get_param("keep_thickness").value = False
    flat = _points(stage, "/plank")
    # Each column of points moves by one amount: top and bottom stay 0.05 apart all along the bend,
    # and the bottom of each column sits on the deck.
    for x in np.unique(np.round(kept[:, 0], 6)):
        column = kept[np.isclose(kept[:, 0], x)]
        assert np.ptp(column[:, 1]) == pytest.approx(0.05, abs=1e-5)
        low = column[column[:, 1] <= column[:, 1].min() + 1e-9]
        assert np.linalg.norm(low, axis=1) == pytest.approx(np.full(len(low), 3.0), abs=0.01)
    assert np.ptp(flat[:, 1][np.isclose(flat[:, 0], 0.0)]) < 1e-6  # without it the plank is squashed flat


def _two_floors(scene):
    """A floor at y 0 for x < 0 and one at y 0.5 for x > 0, under /floors; a sheet above both."""
    low = scene.add("mesh", mesh_type="grid", prim_path="/floors/low", dimx1=2, dimy1=2, width1=2.0, height2=2.0)
    low = scene.add("transform", low, primpath_location="/floors/low", tx=-1.0)
    high = scene.add("mesh", low, mesh_type="grid", prim_path="/floors/high", dimx1=2, dimy1=2, width1=2.0,
                     height2=2.0)
    high = scene.add("transform", high, primpath_location="/floors/high", tx=1.0, ty=0.5)
    sheet = scene.add("mesh", high, mesh_type="grid", prim_path="/sheet", dimx1=9, dimy1=3, width1=3.6, height2=1.0)
    return scene.add("move_points", sheet, prim_path="/sheet", group="", ty=2.0)


@pytest.mark.parametrize("onto", ["/floors/low, /floors/high", "/floors/low /floors/high", "/floors/*", "/floors"])
def test_onto_several_surfaces_snaps_each_point_to_the_one_it_meets(scene, onto):
    sheet = _two_floors(scene)
    node = scene.add("snap_to_surface", sheet, prim_path="/sheet", target=onto, method="Along Direction")
    world = _world(scene.get_stage(), "/sheet")
    assert np.allclose(world[world[:, 0] < -0.01, 1], 0.0)
    assert np.allclose(world[world[:, 0] > 0.01, 1], 0.5)
    assert node.get_param("readout").value == "snapped 27 of 27 points onto low, high"


def test_onto_names_what_it_could_not_use_and_snaps_onto_the_rest(scene):
    sheet = _two_floors(scene)
    node = scene.add("snap_to_surface", sheet, prim_path="/sheet", target="/floors/low,/nothing,/floors/high,oops",
                     method="Along Direction")
    world = _world(scene.get_stage(), "/sheet")
    assert np.allclose(world[world[:, 0] > 0.01, 1], 0.5)
    readout = node.get_param("readout").value
    assert readout.startswith("snapped 27 of 27 points onto low, high")
    assert "no mesh at '/nothing'" in readout and "'oops' isn't a prim path" in readout
    node.get_param("target").value = "/nothing, /also_nothing"
    assert node.get_param("readout").value == "nothing to snap onto: no mesh at '/nothing'; no mesh at '/also_nothing'"


def test_onto_several_leaves_the_mesh_itself_out(scene):
    sheet = _two_floors(scene)
    node = scene.add("snap_to_surface", sheet, prim_path="/sheet", target="/sheet,/floors/low",
                     method="Along Direction")
    world = _world(scene.get_stage(), "/sheet")
    assert np.allclose(world[world[:, 0] < -0.01, 1], 0.0)
    assert node.get_param("readout").value.startswith("left sheet out of Onto: can't snap a mesh onto itself; ")


def _pane_pairs(points):
    """The cube's points in pairs across its thickness (along X before it was turned)."""
    _u, inv = np.unique(np.round(points[:, 1:], 6), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    return [g for g in (np.flatnonzero(inv == k) for k in range(inv.max() + 1)) if len(g) == 2]


def test_keep_thickness_holds_a_tilted_pane_snapped_off_its_normal(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=1.5, dimx2=64, dimy2=32)
    ball = scene.add("transform", ball, primpath_location="/ball", tx=-1.6)
    pane = scene.add("mesh", ball, mesh_type="cube", prim_path="/pane", width=0.1, height=1.0, depth=1.0, dimy=9,
                     dimz=9)
    pairs = _pane_pairs(_points(scene.get_stage(), "/pane"))
    tilted = scene.add("move_points", pane, prim_path="/pane", group="", ry=30.0, tx=1.0)
    node = scene.add("snap_to_surface", tilted, prim_path="/pane", target="/ball", method="Along Direction",
                     dx=-1.0, dy=0.0, dz=0.0, keep_thickness=True)
    stage = scene.get_stage()
    kept = _world(stage, "/pane")
    assert len(pairs) == 81
    # Each pair moved as one: the faces stay 0.1 apart, straight across, as before the snap.
    for a, b in pairs:
        assert np.linalg.norm(kept[a] - kept[b]) == pytest.approx(0.1, abs=1e-6)
    lead = [min(np.linalg.norm(kept[[a, b]] - (-1.6, 0.0, 0.0), axis=1)) for a, b in pairs]
    assert np.allclose(lead, 1.5, atol=0.01)  # each pair's nearer point sits on the ball
    assert "nothing across" not in node.get_param("readout").value
    node.get_param("keep_thickness").value = False
    flat = _world(stage, "/pane")
    assert min(np.linalg.norm(flat[a] - flat[b]) for a, b in pairs) < 0.07  # without it: both faces on the ball


def test_keep_thickness_counts_points_with_nothing_across(scene):
    floor = scene.add("mesh", mesh_type="grid", prim_path="/floor", dimx1=2, dimy1=2, width1=10.0, height2=10.0)
    sheet = scene.add("mesh", floor, mesh_type="grid", prim_path="/sheet", dimx1=3, dimy1=3)
    high = scene.add("move_points", sheet, prim_path="/sheet", group="", ty=1.0)
    node = scene.add("snap_to_surface", high, prim_path="/sheet", target="/floor", method="Along Direction",
                     keep_thickness=True)
    assert np.allclose(_points(scene.get_stage(), "/sheet")[:, 1], 0.0)
    assert node.get_param("readout").value.endswith("; 9 had nothing across the thickness and kept none")


def _post(scene, last, path, at):
    """A 0.1 x 0.4 x 0.1 box standing up (Y) at `at`: (the chunk, its rest points)."""
    last = scene.add("mesh", last, mesh_type="cube", prim_path=path, width=0.1, height=0.4, depth=0.1)
    rest = _points(scene.get_stage(), path)
    return scene.add("move_points", last, prim_path=path, group="", tx=at[0], ty=at[1], tz=at[2]), rest


def test_turn_to_surface_stands_a_group_square_on_a_slope(scene):
    slope = scene.add("mesh", mesh_type="grid", prim_path="/slope", dimx1=2, dimy1=2, width1=10.0, height2=10.0)
    slope = scene.add("transform", slope, primpath_location="/slope", rz=30.0)
    post, rest = _post(scene, slope, "/post", (0.5, 3.0, 0.2))
    node = scene.add("snap_to_surface", post, prim_path="/post", target="/slope", method="Along Direction",
                     mode="Whole Group", align=True)
    world = _world(scene.get_stage(), "/post")
    normal = np.array([-np.sin(np.radians(30.0)), np.cos(np.radians(30.0)), 0.0])
    top, low = rest[:, 1] > rest[:, 1].mean(), rest[:, 1] < rest[:, 1].mean()
    up = world[top].mean(0) - world[low].mean(0)
    assert up / np.linalg.norm(up) == pytest.approx(normal, abs=1e-6)
    assert world[low] @ normal == pytest.approx(np.zeros(low.sum()), abs=1e-6)  # its foot flat on the slope
    assert np.linalg.norm(up) == pytest.approx(0.4, abs=1e-6)  # turned, not bent
    assert node.get_param("readout").value == "moved 8 points onto slope, turned 30.0 deg to its normal"
    node.get_param("align").value = False
    world = _world(scene.get_stage(), "/post")
    assert world[top].mean(0) - world[low].mean(0) == pytest.approx([0.0, 0.4, 0.0], abs=1e-6)  # off: unturned


def test_turn_to_surface_follows_a_ball_with_a_chosen_up_axis(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=1.0, dimx2=96, dimy2=48)
    last, rest = _post(scene, ball, "/post", (0.0, 0.0, 0.0))
    # Lying along +X now, off the ball up and to the side.
    on_side = scene.add("move_points", last, prim_path="/post", group="", rz=-90.0, tx=0.9, ty=1.0, tz=0.3)
    node = scene.add("snap_to_surface", on_side, prim_path="/post", target="/ball", mode="Whole Group", align=True,
                     ux=1.0, uy=0.0, uz=0.0)
    world = _world(scene.get_stage(), "/post")
    top, low = rest[:, 1] > rest[:, 1].mean(), rest[:, 1] < rest[:, 1].mean()
    foot = world[low].mean(0)
    up = world[top].mean(0) - foot
    angle = np.degrees(np.arccos(up @ foot / np.linalg.norm(up) / np.linalg.norm(foot)))
    assert angle < 1.5  # stands out from the ball along its normal
    assert np.linalg.norm(world, axis=1).min() == pytest.approx(1.0, abs=0.01)  # and touches it
    assert ", turned " in node.get_param("readout").value
