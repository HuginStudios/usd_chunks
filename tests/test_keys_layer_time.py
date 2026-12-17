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
