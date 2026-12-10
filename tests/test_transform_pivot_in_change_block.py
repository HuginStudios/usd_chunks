"""A Transform made with its pivot and its rotation at once turns about that pivot, in a change block too.

Moving the pivot of a Transform that has cooked keeps the object where it is: translate takes up the
difference. Inside a change block the pivot sliders' callbacks wait for the block to end, so they ran with the
rotation already set and shifted translate as though the pivot had been dragged under it. A drop scene that
placed parts that way put a mallet drawn 7.7 m from its own origin 10 m away, off the floor.
"""
from __future__ import annotations

import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks import Scene, chunk


@pytest.fixture
def scene():
    with Scene(host_name="pytest") as scene:
        yield scene


def _make(scene):
    cube = scene.create.cube(prim_path="/thing")
    # The rotation before the pivot: the order a script's keyword arguments can come in.
    return scene.create.transform(cube, primpath_location="/thing", rz=90.0, tx=-4.0, px=5.0, py=0.0, pz=0.0)


@pytest.mark.parametrize("in_block", [False, True], ids=["one by one", "in a change block"])
def test_a_transform_made_with_its_pivot_turns_about_it(scene, in_block) -> None:
    if in_block:
        with chunk.change_block():
            place = _make(scene)
    else:
        place = _make(scene)
    scene.set_output(place)

    m = UsdGeom.Xformable(scene.get_stage().GetPrimAtPath("/thing")).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())
    assert place.get_param("tx").value == pytest.approx(-4.0)
    assert tuple(m.Transform(Gf.Vec3d(5.0, 0.0, 0.0))) == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)


def test_moving_the_pivot_after_a_cook_still_keeps_the_object_in_place(scene) -> None:
    with chunk.change_block():
        place = _make(scene)
    scene.set_output(place)
    prim = scene.get_stage().GetPrimAtPath("/thing")
    before = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    scene.set(place, px=2.0)
    scene.set_output(place)

    after = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert all(abs(after[i][j] - before[i][j]) < 1e-6 for i in range(4) for j in range(4))
    assert place.get_param("tx").value != pytest.approx(-4.0)       # translate took up the move
