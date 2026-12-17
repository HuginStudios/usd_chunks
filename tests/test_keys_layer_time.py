"""Keys are set and cleared at stage time, whatever the layer they are in counts in.

A layer's time samples reach the stage through its layer offset, and that offset scales by
the ratio of time codes per second: a Stage Settings chunk setting the rate to 25 over keys
written at 24 shows keys at frames 1 and 24 at 1.04 and 25. get_keys reports those stage
times, but the keys were written and cleared through an edit target that ignored the
offset, so stage times were taken as the layer's own: clearing the key at 25 cleared layer
time 25, where there is none, and said it had; clearing every key cleared nothing; a key
set at frame 10 showed at 10.42.
"""
from __future__ import annotations

import pytest
from pxr import Sdf

from usd_chunks import Scene, chunk


@pytest.fixture
def rescaled():
    """tx keyed at frames 1 and 24, then the stage's rate taken from 24 to 25."""
    with Scene.new() as scene:
        place = scene.create.transform(name="place")
        tx = place.get_param("tx")
        chunk.set_key(tx, 1, 0.0)
        chunk.set_key(tx, 24, 5.0)
        scene.create.stage_settings(fps=25.0)
        assert scene.get_stage().GetTimeCodesPerSecond() == 25.0
        frames = [f for f, _ in chunk.get_keys(tx)]
        assert frames == pytest.approx([25.0 / 24.0, 25.0]), "the keys moved with the rate"
        yield tx


def test_a_key_is_cleared_at_the_frame_it_shows_at(rescaled) -> None:
    assert chunk.clear_key(rescaled, 25.0)
    assert [f for f, _ in chunk.get_keys(rescaled)] == pytest.approx([25.0 / 24.0])


def test_clearing_every_key_clears_them(rescaled) -> None:
    chunk.clear_keys(rescaled)
    assert chunk.get_keys(rescaled) == []


def test_a_key_lands_on_the_frame_it_is_set_at(rescaled) -> None:
    chunk.set_key(rescaled, 10, 2.0)
    assert (10.0, 2.0) in [(pytest.approx(f), v) for f, v in chunk.get_keys(rescaled)]


# Every frame, not two: a layer's time maps to the stage's in floats, and mapped there and
# back most frames come out a digit off. At 25 fps a key set at frame 9 showed at
# 9.000000000000002, so Clear Key at Frame 9 found no key there, and of keys 1-48 written at
# 24 fps, Clear All Keys left four (layer frames 15, 27, 30 and 31). Some frames no layer
# time shows at exactly (29 at 25 fps: the floats either side map one past it), so a key
# shows at its frame give or take that last digit, far inside what the key menu tells apart.
RATES = (25.0, 23.976, 29.97)
FRAMES = range(1, 49)
SAME_FRAME = 1e-9


def _frames(param) -> list[float]:
    return [f for f, _ in chunk.get_keys(param)]


def _value_at_key(param, frame):
    return next(v for f, v in chunk.get_keys(param) if abs(f - frame) <= SAME_FRAME)


@pytest.mark.parametrize("fps", RATES)
def test_every_key_shows_and_clears_at_the_frame_it_is_set_at(fps) -> None:
    with Scene.new() as scene:
        tx = scene.create.transform(name="place").get_param("tx")
        scene.create.stage_settings(fps=fps)
        for f in FRAMES:
            chunk.set_key(tx, f, float(f))
        assert _frames(tx) == pytest.approx([float(f) for f in FRAMES], abs=SAME_FRAME)

        chunk.set_key(tx, 9, -1.0)
        assert len(_frames(tx)) == len(FRAMES), "a key set again at its frame replaces it"
        assert _value_at_key(tx, 9) == -1.0

        not_cleared = [f for f in FRAMES if not chunk.clear_key(tx, f)]
        assert not_cleared == [], "clear_key found no key at frames it set"
        assert chunk.get_keys(tx) == []


@pytest.mark.parametrize("fps", RATES)
def test_keys_from_before_a_rate_change_clear_where_they_show(fps) -> None:
    with Scene.new() as scene:
        tx = scene.create.transform(name="place").get_param("tx")
        for f in FRAMES:
            chunk.set_key(tx, f, float(f))
        scene.create.stage_settings(fps=fps)
        shown = _frames(tx)
        assert len(shown) == len(FRAMES)

        assert all(chunk.clear_key(tx, f) for f in shown[::2])
        assert _frames(tx) == shown[1::2], "each clear_key took its own key away, and no other"
        chunk.clear_keys(tx)
        assert chunk.get_keys(tx) == []


def test_keys_in_a_sublayer_with_a_time_offset_and_scale() -> None:
    """A department sublayer placed 10 frames in and stretched by 1.1: keys show at the
    frames they are set at, and clear there."""
    with Scene.new() as scene:
        stage = scene.get_stage()
        root = stage.GetRootLayer()
        dept = Sdf.Layer.CreateAnonymous("dept")
        root.subLayerPaths.append(dept.identifier)
        root.subLayerOffsets[len(root.subLayerPaths) - 1] = Sdf.LayerOffset(10.0, 1.1)
        stage.SetEditTarget(dept)
        tx = scene.create.transform(name="place").get_param("tx")
        stage.SetEditTarget(root)

        for f in FRAMES:
            chunk.set_key(tx, f, float(f))
        attr = stage.GetAttributeAtPath(tx._param_attr_path)
        assert len(dept.ListTimeSamplesForPath(attr.GetPath())) == len(FRAMES), "the keys are in the sublayer"
        assert _frames(tx) == pytest.approx([float(f) for f in FRAMES], abs=SAME_FRAME)

        assert all(chunk.clear_key(tx, f) for f in FRAMES[::2])
        assert _frames(tx) == pytest.approx([float(f) for f in FRAMES[1::2]], abs=SAME_FRAME)
        chunk.clear_keys(tx)
        assert chunk.get_keys(tx) == []
