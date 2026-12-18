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


@pytest.mark.parametrize("up", ["Y", "Z"])
def test_a_house_rests_on_what_is_drawn_not_on_its_instancers_prototypes(up):
    # The house's windows and roof tiles are PointInstancers; their prototypes sit at the house's
    # origin and reach below its floor, where nothing is drawn, and held it up about 0.95 off the ground.
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, up)
    s = Scene(stage, "pytest")
    try:
        ground = s.add("mesh", mesh_type="grid", prim_path="/World/ground", width1=40.0, height2=40.0)
        house = s.add("house", ground, house_path="/World/house")
        s.add("rest_on_surface", house, prim_path="/World/house", onto="/World/ground")
        i = 2 if up == "Z" else 1
        assert _bounds(s.get_stage(), "/World/house").GetMin()[i] == pytest.approx(0.0, abs=1e-3)
    finally:
        s.close()


def test_an_instancers_prototypes_are_not_a_surface_to_rest_on(scene):
    # Pillars copied onto a pad at x 10: their prototype sits at the origin, 1 high, where nothing is
    # drawn, and the book over the origin must come down to the floor, not stop on it.
    floor = scene.add("mesh", mesh_type="grid", prim_path="/World/surface/floor", width1=4.0, height2=4.0)
    pad = scene.add("mesh", floor, mesh_type="grid", prim_path="/World/pad", width1=1.0, height2=1.0)
    last = scene.add("transform", pad, primpath_location="/World/pad", tx=10.0)
    last = scene.add("mesh", last, mesh_type="cube", prim_path="/World/pillar", width=0.5, height=2.0, depth=0.5)
    last = scene.add("copy_to_points", last, prim_path="/World/pad", source="/World/pillar",
                     dest_path="/World/surface/pillars", hide_source=True)
    last = scene.add("mesh", last, mesh_type="cube", prim_path="/World/props/book", width=0.2, height=0.1, depth=0.2)
    last = scene.add("transform", last, primpath_location="/World/props/book", ty=3.0)
    scene.add("rest_on_surface", last, prim_path="/World/props/book", onto="/World/surface")
    assert _bounds(scene.get_stage(), "/World/props/book").GetMin()[1] == pytest.approx(0.0, abs=1e-6)
