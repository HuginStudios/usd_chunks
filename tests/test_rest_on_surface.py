"""Rest On Surface sets each prim down on the surface under its own footprint, not on the surface's bounds."""

from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _bounds(stage, path):
    return UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(
        stage.GetPrimAtPath(path)).ComputeAlignedRange()


def _set_up(scene):
    """A 4 x 4 floor with a block 0.5 high at x 1.5, and three props up in the air: a book over the
    floor, a cup over the block and a crate off the floor's edge."""
    floor = scene.add("mesh", mesh_type="grid", prim_path="/World/surface/floor", width1=4.0, height2=4.0)
    block = scene.add("mesh", floor, mesh_type="cube", prim_path="/World/surface/block", width=1.0, height=0.5,
                      depth=1.0)
    last = scene.add("transform", block, primpath_location="/World/surface/block", tx=1.5)
    for name, x, y in (("book", -1.0, 2.0), ("cup", 1.5, 3.0), ("crate", 10.0, 1.0)):
        last = scene.add("mesh", last, mesh_type="cube", prim_path=f"/World/props/{name}", width=0.2, height=0.1,
                         depth=0.2)
        last = scene.add("transform", last, primpath_location=f"/World/props/{name}", tx=x, ty=y)
    return last


def test_each_prim_rests_on_the_surface_under_it_not_on_its_bounds(scene):
    last = _set_up(scene)
    rest = scene.add("rest_on_surface", last, prim_path="/World/props/*", onto="/World/surface")
    stage = scene.get_stage()
    # The surface's bounds top is the block's, 0.5; the book is over the floor and comes down to it.
    assert _bounds(stage, "/World/props/book").GetMin()[1] == pytest.approx(0.0, abs=1e-6)
    assert _bounds(stage, "/World/props/cup").GetMin()[1] == pytest.approx(0.5, abs=1e-6)
    assert _bounds(stage, "/World/props/crate").GetMin()[1] == pytest.approx(1.0, abs=1e-6), "no surface under it"
    assert rest.get_param("readout").value == "2 set down"


def test_gap_sinks_them_in_and_a_recook_starts_from_where_they_were(scene):
    last = _set_up(scene)
    rest = scene.add("rest_on_surface", last, prim_path="/World/props/*", onto="/World/surface")
    rest.get_param("gap").value = -0.02
    stage = scene.get_stage()
    assert _bounds(stage, "/World/props/book").GetMin()[1] == pytest.approx(-0.02, abs=1e-6)
    assert _bounds(stage, "/World/props/cup").GetMin()[1] == pytest.approx(0.48, abs=1e-6)


def test_nothing_picked_sets_nothing_down(scene):
    last = _set_up(scene)
    rest = scene.add("rest_on_surface", last, prim_path="/World/props/*")
    assert rest.get_param("readout").value == "0 set down"
    assert _bounds(scene.get_stage(), "/World/props/book").GetMin()[1] == pytest.approx(2.0, abs=1e-6)
