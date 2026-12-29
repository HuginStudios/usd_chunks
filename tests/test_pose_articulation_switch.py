"""A joint that is a switch: its part says what it switches, and posing it past half way selects
the variant (a lamp's On)."""
from __future__ import annotations

import pytest

from usd_chunks import Scene

LAMP = """#usda 1.0
def Xform "room"
{
    def Xform "switch" (prepend apiSchemas = ["PhysicsArticulationRootAPI"])
    {
        def Xform "body" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}
        def Xform "rocker" (prepend apiSchemas = ["PhysicsRigidBodyAPI"])
        {
            rel usdchunks:switch:prim = </room/lamp>
            string usdchunks:switch:variantSet = "Light"
        }
        def Scope "joints"
        {
            def PhysicsRevoluteJoint "rocker"
            {
                uniform token physics:axis = "X"
                rel physics:body0 = </room/switch/body>
                rel physics:body1 = </room/switch/rocker>
                float physics:lowerLimit = 0
                float physics:upperLimit = 8
            }
        }
    }
    def Xform "lamp" (
        variants = { string Light = "Off" }
        prepend variantSets = "Light"
    )
    {
        def SphereLight "bulb" {}
        variantSet "Light" = {
            "Off" { over "bulb"
                {
                    float inputs:intensity = 0
                }
            }
            "On" { over "bulb"
                {
                    float inputs:intensity = 5
                }
            }
        }
    }
}
"""


def _bulb(scene) -> float:
    return scene.get_stage().GetPrimAtPath("/room/lamp/bulb").GetAttribute("inputs:intensity").Get()


@pytest.fixture
def switched():
    with Scene.new() as scene:
        room = scene.create.inline_usd(code=LAMP)
        pose = scene.create.pose_articulation(room, prim_path="/room/switch")
        scene.set_output(pose)
        scene.get_stage()
        yield scene, pose


@pytest.mark.parametrize("angle, light", [(0.0, 0.0), (3.0, 0.0), (5.0, 5.0), (8.0, 5.0)])
def test_it_switches_half_way(switched, angle, light) -> None:
    scene, pose = switched
    pose.get_param("rocker").value = angle
    assert _bulb(scene) == pytest.approx(light)


def test_it_switches_back(switched) -> None:
    scene, pose = switched
    pose.get_param("rocker").value = 8.0
    assert _bulb(scene) == pytest.approx(5.0)
    pose.get_param("rocker").value = 0.0
    assert _bulb(scene) == pytest.approx(0.0)


def test_a_set_without_those_variants_is_left_alone() -> None:
    with Scene.new() as scene:
        room = scene.create.inline_usd(code=LAMP.replace('"On"', '"Bright"'))
        pose = scene.create.pose_articulation(room, prim_path="/room/switch")
        scene.set_output(pose)
        scene.get_stage()
        pose.get_param("rocker").value = 8.0
        assert _bulb(scene) == pytest.approx(0.0)
