"""What Pose Articulation writes for a physics engine besides the targets: each joint's
start state, how hard its motor may push, and nothing on a world anchor."""
from __future__ import annotations

import pytest
from pxr import Usd, UsdPhysics

from usd_chunks import Scene
from usd_chunks.chunk_registry import ChunkRegistry

URDF = """<robot name="arm">
  <link name="base"><collision><geometry><box size="0.2 0.2 0.1"/></geometry></collision></link>
  <link name="upper"><inertial><mass value="1"/></inertial>
    <collision><geometry><box size="0.05 0.05 0.4"/></geometry></collision></link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><origin xyz="0 0 0.15"/>
    <axis xyz="0 1 0"/><limit lower="-1.6" upper="1.6" effort="1" velocity="1"/>
  </joint>
</robot>
"""
JOINT = "/World/robot/upper/joint_shoulder"


@pytest.fixture
def posed(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(URDF, encoding="utf-8")
    with Scene.new() as scene:
        robot = scene.create.urdf_import(primpath_location="/World/robot", file_path=str(path))
        pose = scene.create.pose_articulation(robot, prim_path="/World/robot", upper=10.0)
        scene.set_output(pose)
        yield scene, pose


def test_the_joint_starts_where_it_is_posed(posed) -> None:
    """PhysX starts an articulation's joints at 0 unless PhysicsJointStateAPI says otherwise:
    posed at 10 degrees, the arm snapped to rest on the first step."""
    scene, _pose = posed
    joint = scene.get_stage().GetPrimAtPath(JOINT)
    # Authored by name: without PhysxSchema registered (usd-core), GetAppliedSchemas leaves it out.
    assert "PhysicsJointStateAPI:angular" in joint.GetMetadata("apiSchemas").ApplyOperations([])
    assert joint.GetAttribute("state:angular:physics:position").Get() == pytest.approx(10.0)
    assert joint.GetAttribute("state:angular:physics:velocity").Get() == pytest.approx(0.0)


def test_no_state_without_drive_targets(posed) -> None:
    scene, pose = posed
    pose.get_param("write_targets").value = False
    joint = scene.get_stage().GetPrimAtPath(JOINT)
    assert not joint.GetAttribute("state:angular:physics:position").HasAuthoredValue()


def test_an_animated_target_gives_an_animated_start_state() -> None:
    """A target with time samples (a chunk baking a range writes one) is mirrored sample for
    sample, so the joint starts where the target is at the first frame played."""
    found = ChunkRegistry().get_chunk_module("pose_articulation")
    if found.module is None:
        found._exec_module()
    pose_articulation = found.module
    stage = Usd.Stage.CreateInMemory()
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/joint").GetPrim()
    target = UsdPhysics.DriveAPI.Apply(joint, "angular").CreateTargetPositionAttr(5.0)
    target.Set(0.0, 1)
    target.Set(40.0, 11)

    pose_articulation.write_joint_state(joint, "angular")

    state = joint.GetAttribute("state:angular:physics:position")
    assert state.Get(Usd.TimeCode(1)) == pytest.approx(0.0)
    assert state.Get(Usd.TimeCode(11)) == pytest.approx(40.0)
    assert state.Get(Usd.TimeCode.Default()) == pytest.approx(5.0)


def _max_force(scene):
    return scene.get_stage().GetPrimAtPath(JOINT).GetAttribute("drive:angular:physics:maxForce")


def test_max_force_limits_the_motor(posed) -> None:
    """How hard a gripper squeezes: too much and the object squirts out."""
    scene, pose = posed
    assert _max_force(scene).Get() == pytest.approx(1.0), "0, the default, keeps the import's effort"

    pose.get_param("max_force").value = 0.8

    assert _max_force(scene).Get() == pytest.approx(0.8)


def test_max_force_is_not_a_joint_slider(posed) -> None:
    _scene, pose = posed
    pose.get_param("max_force").value = 0.8
    lofted = {p.name for p in pose.get_param("joints").get_params()}
    assert "max_force" not in lofted


def test_the_world_anchor_is_not_posed(posed) -> None:
    """URDF Import's Fixed Base bolts the base to the world with a fixed joint under the base
    link. It has no body0 and nothing to pose: no target or state is written on it."""
    scene, _pose = posed
    anchor = scene.get_stage().GetPrimAtPath("/World/robot/base/world_anchor")
    assert anchor, "Fixed Base is on by default"
    assert not [a for a in anchor.GetAttributes() if a.GetName().startswith(("drive:", "state:"))]
