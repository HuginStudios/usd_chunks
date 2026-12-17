"""Rest On moves prims until the bottom of their bounds rests on another prim's top."""

from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from usd_chunks import Scene


def _bounds(stage, path, frame=Usd.TimeCode.Default()):
    return UsdGeom.BBoxCache(frame, ["default"]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()


def test_a_centred_sphere_rests_on_a_box() -> None:
    """A sphere is centred on its origin: placed by its origin it sinks halfway into the box."""
    with Scene.new() as scene:
        box = scene.create.mesh(prim_path="/World/box", mesh_type="cube", name="Box", height=0.9)  # top at 0.9
        ball = scene.create.mesh(box, prim_path="/World/ball", mesh_type="sphere", name="Ball", radius1=0.25)
        rest = scene.create.rest_on(ball, prim_path="/World/ball", onto="/World/box", name="Rest")
        scene.set_output(rest)
        assert _bounds(scene.get_stage(), "/World/ball").GetMin()[1] == pytest.approx(0.9, abs=1e-5)
        scene.set(rest, offset=0.1)
        assert _bounds(scene.get_stage(), "/World/ball").GetMin()[1] == pytest.approx(1.0, abs=1e-5)


def test_its_own_placement_is_kept_turned_or_scaled() -> None:
    """The prim keeps its own ops (here a tilt, a scale and a move across): only the rise is added."""
    with Scene.new() as scene:
        box = scene.create.mesh(prim_path="/World/box", mesh_type="cube", name="Box", width=2.0, height=0.5)
        ring = scene.create.mesh(box, prim_path="/World/ring", mesh_type="torus", name="Ring")
        tilt = scene.create.transform(ring, primpath_location="/World/ring", tx=0.3, ty=5.0, rx=60.0, sx=0.5,
                                      sy=0.5, sz=0.5, name="Tilt")
        before = _bounds(scene.get_stage(), "/World/ring")
        rest = scene.create.rest_on(tilt, prim_path="/World/ring", onto="/World/box", name="Rest")
        scene.set_output(rest)
        after = _bounds(scene.get_stage(), "/World/ring")
        assert after.GetMin()[1] == pytest.approx(0.5, abs=1e-5)
        assert after.GetSize() == pytest.approx(before.GetSize(), abs=1e-6), "same shape, same turn"
        assert after.GetMidpoint()[0] == pytest.approx(before.GetMidpoint()[0], abs=1e-6), "same place across"


def test_without_onto_it_rests_on_the_ground() -> None:
    with Scene.new() as scene:
        ball = scene.create.mesh(prim_path="/World/ball", mesh_type="sphere", name="Ball", radius1=0.3)
        rest = scene.create.rest_on(ball, prim_path="/World/ball", name="Rest")
        scene.set_output(rest)
        assert _bounds(scene.get_stage(), "/World/ball").GetMin()[1] == pytest.approx(0.0, abs=1e-5)
