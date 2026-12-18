"""Deform bends, twists and tapers along an axis, only within its range and group."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _points(stage, path="/bar"):
    return np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(), dtype=float)


def _bar(scene):
    """A 0.2 x 2 x 0.2 post standing on the origin, with rows of points up it."""
    return scene.add("mesh", mesh_type="cube", prim_path="/bar", width=0.2, height=2.0, depth=0.2, dimy=9)


def test_twist_turns_the_top_and_leaves_the_bottom(scene):
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    scene.add("deform", bar, prim_path="/bar", mode="Twist", amount=90.0)
    after = _points(stage)
    bottom = before[:, 1] < 1e-6
    top = before[:, 1] > 2 - 1e-6
    assert np.allclose(after[bottom], before[bottom])
    assert np.allclose(after[top][:, 0], -before[top][:, 2])  # turned a quarter round Y
    assert np.allclose(after[top][:, 2], before[top][:, 0])
    assert np.allclose(after[:, 1], before[:, 1])


def test_taper_shrinks_towards_the_end_of_the_range(scene):
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    scene.add("deform", bar, prim_path="/bar", mode="Taper", scale=0.5)
    after = _points(stage)
    top = before[:, 1] > 2 - 1e-6
    middle = np.isclose(before[:, 1], 1.0)
    assert np.allclose(np.abs(after[top][:, [0, 2]]), 0.05)
    assert np.allclose(np.abs(after[middle][:, [0, 2]]), 0.075)


def test_bend_curves_the_post_round_a_quarter_circle(scene):
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    scene.add("deform", bar, prim_path="/bar", mode="Bend", amount=90.0, direction=0.0)
    after = _points(stage)
    radius = 2.0 / (np.pi / 2)
    top = after[before[:, 1] > 2 - 1e-6]
    assert np.allclose(top.mean(axis=0), [radius, radius, 0.0], atol=1e-6)
    assert np.allclose(top[:, 1], radius, atol=0.11)  # the top now faces sideways
    assert np.allclose(after[before[:, 1] < 1e-6], before[before[:, 1] < 1e-6])


def test_a_range_keeps_the_part_below_it_still_and_carries_the_part_above(scene):
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    scene.add("deform", bar, prim_path="/bar", mode="Twist", amount=90.0, range_start=0.25, range_end=0.5)
    after = _points(stage)
    low = before[:, 1] <= 0.5 + 1e-6
    high = before[:, 1] >= 1.0 - 1e-6
    assert np.allclose(after[low], before[low])
    assert np.allclose(after[high][:, 0], -before[high][:, 2])  # all of the top half turned the full amount


def test_points_outside_the_group_stay_put(scene):
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    upper = [i for i, p in enumerate(before) if p[1] > 1.0 + 1e-6]
    scene.add("deform", bar, prim_path="/bar", group="points " + " ".join(map(str, upper)), mode="Taper", scale=2.0)
    after = _points(stage)
    still = np.ones(len(before), dtype=bool)
    still[upper] = False
    assert np.allclose(after[still], before[still])
    assert not np.allclose(after[upper], before[upper])


def test_bend_from_the_high_end_keeps_the_top_still_and_curls_the_bottom(scene):
    """The mirror of a bend from the low end: the stern of a hull curls up from its own end."""
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    node = scene.add("deform", bar, prim_path="/bar", mode="Bend", amount=90.0, build_from="High End")
    from_top = _points(stage)
    node.get_param("build_from").value = "Low End"
    from_bottom = _points(stage)
    top = before[:, 1] > 2 - 1e-6
    bottom = before[:, 1] < 1e-6
    assert np.allclose(from_top[top], before[top])
    assert not np.allclose(from_top[bottom], before[bottom])
    # Mirrored top to bottom: each point lands where its mirror twin does in a bend from the low end.
    mirror = np.array([1.0, -1.0, 1.0])
    twin = [int(np.argmin(np.linalg.norm(before - p * mirror - [0, 2, 0], axis=1))) for p in before]
    assert np.allclose(from_top, from_bottom[twin] * mirror + [0, 2, 0], atol=1e-9)


def test_bend_from_the_middle_curls_both_ends_alike(scene):
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    scene.add("deform", bar, prim_path="/bar", mode="Bend", amount=180.0, build_from="Middle")
    after = _points(stage)
    middle = np.isclose(before[:, 1], 1.0)
    top = before[:, 1] > 2 - 1e-6
    bottom = before[:, 1] < 1e-6
    assert np.allclose(after[middle], before[middle])
    # 180 in all, 90 each half: both ends turn a quarter round to face +X, side by side.
    assert np.allclose(np.sort(after[top][:, 0]), np.sort(after[bottom][:, 0]))
    assert np.allclose(after[top][:, 1] - 1.0, 1.0 - after[bottom][:, 1])
    radius = 1.0 / (np.pi / 2)
    assert np.allclose(after[top][:, 0].mean(), radius, atol=1e-6)


def test_twist_from_the_middle_turns_the_ends_opposite_ways(scene):
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    scene.add("deform", bar, prim_path="/bar", mode="Twist", amount=180.0, build_from="Middle")
    after = _points(stage)
    middle = np.isclose(before[:, 1], 1.0)
    top = before[:, 1] > 2 - 1e-6
    bottom = before[:, 1] < 1e-6
    assert np.allclose(after[middle], before[middle])
    assert np.allclose(after[top][:, 0], -before[top][:, 2])  # +90 at the top
    assert np.allclose(after[bottom][:, 0], before[bottom][:, 2])  # -90 at the bottom


def test_one_way_taper_narrows_only_along_direction(scene):
    """A V section: the beam (Z) narrows with height, the length (X) doesn't."""
    bar = _bar(scene)
    stage = scene.get_stage()
    before = _points(stage)
    scene.add("deform", bar, prim_path="/bar", mode="Taper", scale=0.0, one_way=True, direction=90.0,
              build_from="High End")
    after = _points(stage)
    top = before[:, 1] > 2 - 1e-6
    bottom = before[:, 1] < 1e-6
    assert np.allclose(after[:, 0], before[:, 0])  # X untouched
    assert np.allclose(after[top], before[top])  # built from the top, so the top stays
    assert np.allclose(after[bottom][:, 2], 0.0)  # Z squeezed to a line at the bottom: a V


def test_a_mesh_reshaped_by_move_points_is_measured_as_it_is_now(scene):
    """A sphere squashed into a leaf by Move Points keeps the sphere in primvars:rest. Deform measured its
    range there, so the 12 cm leaf was bent as the 1 m sphere and thrown sideways (the potted plant). A mesh
    that isn't animated is measured on its points now: the same as the leaf with no rest at all."""
    sphere = scene.add("mesh", mesh_type="sphere", prim_path="/leaf", radius1=0.5, dimx2=16, dimy2=24)
    squash = scene.add("move_points", sphere, prim_path="/leaf", group="", sx=0.006, sy=0.12, sz=0.05)
    lift = scene.add("move_points", squash, prim_path="/leaf", group="", ty=0.06)
    stage = scene.get_stage()
    shape = _points(stage, "/leaf")
    plain = UsdGeom.Mesh.Define(stage, "/plain")  # the same leaf, made with no rest
    plain.CreatePointsAttr([tuple(p) for p in shape])
    source = UsdGeom.Mesh(stage.GetPrimAtPath("/leaf"))
    plain.CreateFaceVertexCountsAttr(source.GetFaceVertexCountsAttr().Get())
    plain.CreateFaceVertexIndicesAttr(source.GetFaceVertexIndicesAttr().Get())
    settings = dict(mode="Bend", axis="Y", amount=60.0, direction=0.0, range_start=0.1)
    scene.add("deform", lift, prim_path="/leaf", **settings)
    scene.add("deform", prim_path="/plain", **settings)
    bent = _points(stage, "/leaf")
    assert np.allclose(bent, _points(stage, "/plain"), atol=1e-6)
    assert bent[:, 0].max() < 0.07  # bent over by its own 12 cm, not thrown 0.1 m aside


def test_an_animated_mesh_is_measured_at_rest_so_every_frame_bends_alike(scene):
    """Frame 2 wobbles its top sideways. Measured at rest, its lower half (which didn't move) bends exactly as
    frame 1's; measured on its own points, the wobble would move the centre it bends about."""
    bar = _bar(scene)
    stage = scene.get_stage()
    shape = _points(stage)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/bar"))
    wobble = shape.copy()
    wobble[shape[:, 1] > 2 - 1e-6, 0] += 0.3
    mesh.GetPointsAttr().Set([tuple(p) for p in shape], 1)
    mesh.GetPointsAttr().Set([tuple(p) for p in wobble], 2)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("rest", Sdf.ValueTypeNames.Point3fArray, UsdGeom.Tokens.vertex).Set(
        [tuple(p) for p in shape])
    scene.add("deform", bar, prim_path="/bar", mode="Bend", amount=60.0, range_end=0.5)
    attr = mesh.GetPointsAttr()
    one, two = (np.asarray(attr.Get(t), dtype=float) for t in (1, 2))
    lower = shape[:, 1] < 1 + 1e-6
    assert np.allclose(one[lower], two[lower], atol=1e-6)
    assert not np.allclose(one[lower], shape[lower], atol=1e-3)  # it did bend


def test_twist_about_the_object_origin_winds_an_offset_rod_round_the_axis(scene):
    """A rod beside the axis turned about its own bounds' middle, so a Twist did nothing visible (the coil
    spring). About the Object Origin it winds round the axis, any number of turns: 720 is two."""
    bar = _bar(scene)
    beside = scene.add("move_points", bar, prim_path="/bar", group="", tx=1.0)
    stage = scene.get_stage()
    before = _points(stage)
    half = scene.add("deform", beside, prim_path="/bar", mode="Twist", amount=180.0, centre="Object Origin")
    top = before[:, 1] > 2 - 1e-6
    assert np.allclose(_points(stage)[top][:, 0].mean(), -1.0, atol=1e-6)
    half.get_param("amount").value = 720.0
    assert half.get_param("amount").value == 720.0
    assert np.allclose(_points(stage)[top], before[top], atol=1e-6)  # two whole turns
    middle = np.isclose(before[:, 1], 1.0)
    assert np.allclose(_points(stage)[middle][:, 0].mean(), 1.0, atol=1e-6)  # one turn at half height
    quarter = np.isclose(before[:, 1], 0.25)
    assert np.allclose(_points(stage)[quarter][:, 2].mean(), 1.0, atol=1e-6)  # an eighth of 720: a quarter turn


@pytest.mark.parametrize(("axis", "direction", "towards"), [("X", 0.0, (0, 1, 0)), ("X", 90.0, (0, 0, 1)),
                                                             ("X", 180.0, (0, -1, 0)), ("Y", 90.0, (0, 0, 1)),
                                                             ("Z", 90.0, (0, 1, 0))])
def test_direction_is_measured_round_each_axis_as_the_docs_say(scene, axis, direction, towards):
    size = {"X": dict(width=2.0, height=0.2, depth=0.2, dimx=9), "Y": dict(width=0.2, height=2.0, depth=0.2, dimy=9),
            "Z": dict(width=0.2, height=0.2, depth=2.0, dimz=9)}[axis]
    bar = scene.add("mesh", mesh_type="cube", prim_path="/bar", **size)
    stage = scene.get_stage()
    before = _points(stage)
    scene.add("deform", bar, prim_path="/bar", mode="Bend", axis=axis, amount=90.0, direction=direction)
    k = "XYZ".index(axis)
    far = before[:, k] > before[:, k].max() - 1e-6
    moved = (_points(stage)[far] - before[far]).mean(axis=0)
    moved[k] = 0.0
    assert np.allclose(moved / np.linalg.norm(moved), towards, atol=1e-6)
