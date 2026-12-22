"""Building a network tells the stage sync about a value once, and places handles after the cook.

A solve announces a change at every level that owns it. The stage sync works on the param in
the notice whoever sent it, so each relay (row, list, chunk, scene) only repeated its work.
And an Edit Mesh replayed its steps for a handle's position before the cook that replaced it.
"""

from __future__ import annotations

from types import SimpleNamespace

from pxr import Usd

from usd_chunks import chunk_cook, chunk_notice
from usd_chunks.chunk_script import Scene


class _Source:
    def __init__(self, name, owner):
        self.name, self._owner = name, owner

    def get_owner(self):
        return self._owner


def test_only_a_value_passed_on_from_above_its_param_is_a_relay():
    param, row = object(), object()
    value, name = _Source("value", param), _Source("name", param)
    relayed = chunk_notice._is_relayed_value
    assert not relayed(SimpleNamespace(data=value), value)
    assert not relayed(SimpleNamespace(data=value), param)
    assert relayed(SimpleNamespace(data=value), row)
    assert not relayed(SimpleNamespace(data=name), row)   # a rename is still heard from everywhere


def test_deferred_work_waits_for_the_cook_it_follows_from():
    scene = Scene(Usd.Stage.CreateInMemory(), "pytest")
    try:
        cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
        seen = []
        with chunk_cook.batched_solve():
            cube.get_param("mesh_type").value = "sphere"
            for key, after in (("before", None), ("after", cube)):
                chunk_cook.defer_to_batch_end(key, lambda k=key: seen.append((k, chunk_cook.is_cook_stale(cube))),
                                              after_cook_of=after)
        assert seen == [("before", True), ("after", False)]
    finally:
        scene.close()


def test_deferred_work_still_runs_when_its_chunk_has_nothing_to_cook():
    scene = Scene(Usd.Stage.CreateInMemory(), "pytest")
    try:
        cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
        ran = []
        with chunk_cook.batched_solve():
            chunk_cook.defer_to_batch_end("k", lambda: ran.append(1), after_cook_of=cube)
        assert ran == [1]
    finally:
        scene.close()
