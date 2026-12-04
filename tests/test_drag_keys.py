"""Dragging a keyed param's handle keys it at the current frame.

A keyed param's samples override its slider, so a drag that only set the slider moved nothing:
dragging a keyed path up or down did nothing on screen. The drag now keys each keyed param it moves at the host's current frame, and leaves
its slider as it was, as chunk.set_key does.
"""
from __future__ import annotations

import pytest
from pxr import Gf, Usd, UsdGeom

from chunk_stubs import register_stub_module

from usd_chunks import Scene, chunk
from usd_chunks.gizmo import runtime as chunk_gizmo


@pytest.fixture
def keyed():
    """A Transform with tz keyed 0 -> 10 over frames 1-11; tx unkeyed at 5."""
    with Scene.new() as scene:
        scene.get_stage().DefinePrim("/World/target", "Xform")
        move = scene.create.transform(primpath_location="/World/target", tx=5.0)
        scene.set_output(move)
        chunk.set_key(move.get_param("tz"), 1, 0.0)
        chunk.set_key(move.get_param("tz"), 11, 10.0)
        yield scene, move


def _at(scene, frame):
    xf = UsdGeom.Xformable(scene.get_stage().GetPrimAtPath("/World/target"))
    return xf.ComputeLocalToWorldTransform(Usd.TimeCode(frame)).ExtractTranslation()


def _drag(move, to):
    chunk_gizmo.apply_bindings(move, "transform", Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(*to)))


def test_dragging_a_keyed_param_keys_it_at_the_current_frame(keyed, monkeypatch) -> None:
    scene, move = keyed
    monkeypatch.setattr(scene, "get_current_frame", lambda: 6.0)
    _drag(move, (5.0, 0.0, 8.0))  # up from 5 to 8 at frame 6

    assert chunk.get_keys(move.get_param("tz")) == [(1.0, 0.0), (6.0, 8.0), (11.0, 10.0)]
    assert _at(scene, 6)[2] == pytest.approx(8.0), "the prim moves where the playhead is"
    assert move.get_param("tz").raw_value == pytest.approx(0.0), "the slider stays as it was"
    assert move.get_param("tz").value == pytest.approx(8.0), "at the frame, the new key's value"


def test_an_unkeyed_param_is_set_as_before(keyed, monkeypatch) -> None:
    scene, move = keyed
    monkeypatch.setattr(scene, "get_current_frame", lambda: 6.0)
    _drag(move, (7.0, 0.0, 5.0))  # sideways only; tz where frame 6 has it

    assert move.get_param("tx").value == pytest.approx(7.0)
    assert not chunk.get_keys(move.get_param("tx"))
    assert _at(scene, 6)[0] == pytest.approx(7.0)
    assert _at(scene, 6)[2] == pytest.approx(5.0), "the keyed height did not change"


def test_without_a_current_frame_a_drag_sets_the_slider(keyed) -> None:
    """A headless scene has no playhead: nothing is keyed, the slider is set as before."""
    _scene, move = keyed
    _drag(move, (5.0, 0.0, 8.0))
    assert chunk.get_keys(move.get_param("tz")) == [(1.0, 0.0), (11.0, 10.0)]
    assert move.get_param("tz").value == pytest.approx(8.0)


def _vector_main():
    c = chunk.Chunk("Aim")
    c.add_param(chunk.Vector("aim", "Aim", param=chunk.Slider(min_value=-10.0, max_value=10.0), length=3,
                             default_value=(0.0, 0.0, 0.0)))
    return c


def test_a_vector_at_its_default_can_be_keyed() -> None:
    """chunk.set_key on a vector still at its default made no attribute and returned False:
    keying a vector from scratch silently did nothing."""
    with Scene.new() as scene:
        aim = register_stub_module(main=_vector_main, execute=lambda node: None).load()[0]
        scene.add_chunk(aim)
        assert chunk.set_key(aim.get_param("aim"), 5, (1.0, 2.0, 3.0))
        assert [(f, tuple(v)) for f, v in chunk.get_keys(aim.get_param("aim"))] == [(5.0, (1.0, 2.0, 3.0))]
