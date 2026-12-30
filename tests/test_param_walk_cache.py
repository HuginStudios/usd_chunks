"""Walks of a chunk's params kept between cooks: what names prim paths (skip_cook.input_paths)
and what may hold keys (key_bake.keyed_params).

A list of many rows (an Edit Mesh's steps) has hundreds of params, and each cook walked them
all, twice for its prim paths. Which params there are changes only when one comes or goes,
which NameSyncedContainer.params_generation counts; their values and keys are read each time.
"""
from __future__ import annotations

import pytest

from usd_chunks import Scene, chunk, key_bake, skip_cook
from usd_chunks.chunk_core import NameSyncedContainer
from usd_chunks.chunk_flags import ChunkFlags


def _bumps(change) -> bool:
    before = NameSyncedContainer.params_generation
    change()
    return NameSyncedContainer.params_generation != before


def test_a_param_coming_going_or_renamed_counts_as_a_change() -> None:
    with Scene.new():
        group = chunk.Group("group")
        slider = chunk.Slider("a", default_value=0.0)
        assert _bumps(lambda: group.add_param(slider))
        assert _bumps(lambda: setattr(slider, "name", "b"))
        assert group.get_param("b") is slider
        assert not _bumps(lambda: setattr(slider, "value", 2.0))   # a value is not a change of params
        rows = chunk.ListGroup("rows", "Rows", flags=ChunkFlags.GroupFlags.LIST)
        rows.add_param(chunk.Slider("value", default_value=0.0))
        assert _bumps(lambda: setattr(rows, "size", 3))
        assert _bumps(lambda: setattr(rows, "size", 1))


@pytest.fixture
def camera():
    with Scene.new() as scene:
        cam = scene.create.camera(primpath_location="/World/cam")
        scene.set_output(cam)
        yield scene, cam


def test_prim_paths_follow_the_value_once_the_walk_is_kept(camera) -> None:
    _scene, cam = camera
    assert any(str(p) == "/World/cam" for p in skip_cook.input_paths(cam))
    cam.get_param("primpath_location").value = "/World/other"
    paths = {str(p) for p in skip_cook.input_paths(cam)}
    assert "/World/other" in paths and "/World/cam" not in paths


def test_a_key_set_after_the_walk_is_kept_is_found(camera) -> None:
    _scene, cam = camera
    assert key_bake.keyed_params(cam, chunk.get_keys, chunk.key_source) == []
    focal = cam.get_param("focalLength")
    chunk.set_key(focal, 1, 24.0)
    keyed = key_bake.keyed_params(cam, chunk.get_keys, chunk.key_source)
    assert [p for p, _keys in keyed] == [focal]
