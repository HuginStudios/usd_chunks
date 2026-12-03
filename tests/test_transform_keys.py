"""Keyed params in the Transform chunk: the move baked across the keyed range, one cook.

A keyed locator is how a chunk that follows a prim over frames gets a path to follow, saved in the network rather than in a script.
"""
from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from usd_chunks import Scene, chunk


@pytest.fixture
def moved():
    with Scene.new() as scene:
        scene.get_stage().DefinePrim("/World/target", "Xform")
        move = scene.create.transform(primpath_location="/World/target", tx=5.0)
        scene.set_output(move)
        yield scene, move


def _at(stage, frame):
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/target"))
    return xf.ComputeLocalToWorldTransform(Usd.TimeCode(frame)).ExtractTranslation()


def test_keyed_translate_is_baked_between_the_keys(moved) -> None:
    scene, move = moved
    chunk.set_key(move.get_param("tx"), 1, 0.0)
    chunk.set_key(move.get_param("tx"), 11, 10.0)
    chunk.set_key(move.get_param("tz"), 11, 4.0)

    stage = scene.get_stage()
    assert _at(stage, 1)[0] == pytest.approx(0.0)
    assert _at(stage, 6)[0] == pytest.approx(5.0)    # linear between keys
    assert _at(stage, 20)[0] == pytest.approx(10.0)  # held after the last
    assert _at(stage, 1)[2] == pytest.approx(4.0), "a single key holds across the range"
    assert _at(stage, Usd.TimeCode.Default())[0] == pytest.approx(5.0), \
        "the default stays the sliders' transform"


def test_an_unkeyed_param_keeps_its_slider_value_in_the_samples(moved) -> None:
    scene, move = moved
    move.get_param("ty").value = 3.0
    chunk.set_key(move.get_param("tx"), 1, 0.0)
    chunk.set_key(move.get_param("tx"), 11, 10.0)

    assert _at(scene.get_stage(), 6)[1] == pytest.approx(3.0)


def test_keyed_rotation_turns_across_the_range(moved) -> None:
    scene, move = moved
    chunk.set_key(move.get_param("rz"), 1, 0.0)
    chunk.set_key(move.get_param("rz"), 11, 90.0)

    xf = UsdGeom.Xformable(scene.get_stage().GetPrimAtPath("/World/target"))
    m = xf.ComputeLocalToWorldTransform(Usd.TimeCode(6))
    angle = m.ExtractRotation().Decompose((1, 0, 0), (0, 1, 0), (0, 0, 1))[2]
    assert angle == pytest.approx(45.0, abs=1e-3)


def test_clearing_the_keys_leaves_no_samples(moved) -> None:
    scene, move = moved
    chunk.set_key(move.get_param("tx"), 1, 0.0)
    chunk.set_key(move.get_param("tx"), 11, 10.0)
    chunk.clear_keys(move.get_param("tx"))

    assert _at(scene.get_stage(), 6)[0] == pytest.approx(5.0)

