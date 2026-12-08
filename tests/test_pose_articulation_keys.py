"""Keyed joints in Pose Articulation: time samples on the slider's inputs: attribute
(chunk.set_key), written out as the pose at every frame between the first key and the last.

A gripper keyed open, then closed at frame 40, is what an RBD Solver downstream needs to
pick something up. Pose Articulation has no key code: its keyed sliders read the frame (key_bake).
"""
from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from usd_chunks import Scene, chunk, key_bake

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


@pytest.fixture
def posed(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(URDF, encoding="utf-8")
    with Scene.new() as scene:
        robot = scene.create.urdf_import(primpath_location="/World/robot", file_path=str(path))
        pose = scene.create.pose_articulation(robot, prim_path="/World/robot", upper=10.0)
        scene.set_output(pose)
        scene.get_stage().SetStartTimeCode(1)
        scene.get_stage().SetEndTimeCode(21)
        yield scene, pose


def _exported(scene, tmp_path):
    """Pose Articulation has no key code of its own: its keyed range is written on export
    (key_bake)."""
    path = tmp_path / "posed.usda"
    scene.export(str(path))
    return Usd.Stage.Open(str(path))


def _turned(stage, frame) -> float:
    m = UsdGeom.Xformable(stage.GetPrimAtPath("/World/robot/upper")).ComputeLocalToWorldTransform(
        Usd.TimeCode(frame))
    return m.ExtractRotation().Decompose((1, 0, 0), (0, 1, 0), (0, 0, 1))[1]


def test_keys_are_time_samples_beside_the_value(posed) -> None:
    scene, pose = posed
    param = pose.get_param("upper")
    assert chunk.set_key(param, 1, 0.0)
    assert chunk.set_key(param, 11, 40.0)

    assert chunk.get_keys(param) == [(1.0, 0.0), (11.0, 40.0)]
    assert param.value == pytest.approx(10.0), "keying leaves the slider's value as it is"


def test_the_pose_is_baked_between_the_first_key_and_the_last(posed, tmp_path) -> None:
    scene, pose = posed
    param = pose.get_param("upper")
    chunk.set_key(param, 1, 0.0)
    chunk.set_key(param, 11, 40.0)

    stage = _exported(scene, tmp_path)
    assert _turned(stage, 1) == pytest.approx(0.0, abs=1e-3)
    assert _turned(stage, 6) == pytest.approx(20.0, abs=1e-3)   # linear between keys
    assert _turned(stage, 11) == pytest.approx(40.0, abs=1e-3)
    assert _turned(stage, 20) == pytest.approx(40.0, abs=1e-3)  # held after the last
    assert _turned(stage, Usd.TimeCode.Default()) == pytest.approx(10.0, abs=1e-3), \
        "the default stays the slider's pose"


def test_the_drive_target_follows_the_keys(posed, tmp_path) -> None:
    """What an RBD Solver's motor chases, frame by frame."""
    scene, pose = posed
    param = pose.get_param("upper")
    chunk.set_key(param, 1, 0.0)
    chunk.set_key(param, 11, 40.0)

    stage = _exported(scene, tmp_path)
    target = stage.GetPrimAtPath("/World/robot/upper/joint_shoulder").GetAttribute(
        "drive:angular:physics:targetPosition")
    assert target.Get(Usd.TimeCode(6)) == pytest.approx(20.0)
    assert target.Get(Usd.TimeCode.Default()) == pytest.approx(10.0)


def test_clearing_the_keys_leaves_the_plain_pose(posed, tmp_path) -> None:
    scene, pose = posed
    param = pose.get_param("upper")
    chunk.set_key(param, 1, 0.0)
    chunk.set_key(param, 11, 40.0)
    chunk.clear_keys(param)

    assert chunk.get_keys(param) == []
    assert _turned(_exported(scene, tmp_path), 6) == pytest.approx(10.0, abs=1e-3)


def test_keying_cooks_the_chunk_again(posed, tmp_path) -> None:
    """A new key re-bakes, as a new value does: no execute() needed."""
    scene, pose = posed
    chunk.set_key(pose.get_param("upper"), 1, 0.0)
    chunk.set_key(pose.get_param("upper"), 11, 40.0)
    assert _turned(_exported(scene, tmp_path), 11) == pytest.approx(40.0, abs=1e-3)


def test_one_key_can_be_cleared(posed, tmp_path) -> None:
    scene, pose = posed
    param = pose.get_param("upper")
    for frame, value in ((1, 0.0), (11, 40.0), (21, -20.0)):
        chunk.set_key(param, frame, value)

    assert chunk.clear_key(param, 11)
    assert not chunk.clear_key(param, 11), "no key left there"
    assert chunk.get_keys(param) == [(1.0, 0.0), (21.0, -20.0)]
    assert chunk.is_keyed(param)
    assert _turned(_exported(scene, tmp_path), 11) == pytest.approx(-10.0, abs=1e-3)  # halfway now


def _solver_reads(monkeypatch, solver) -> list:
    """The shoulder's drive target at frame 6, as the solver's stage holds it when it cooks.
    Read in place of its module's execute: what it simulates from, MuJoCo or not."""
    seen = []

    def execute(node):
        joint = node.get_stage().GetPrimAtPath("/World/robot/upper/joint_shoulder")
        seen.append(joint.GetAttribute("drive:angular:physics:targetPosition").Get(Usd.TimeCode(6)))

    monkeypatch.setattr(solver.get_chunk_module().module, "execute", execute)
    return seen


def test_keys_bake_after_reopening(tmp_path, monkeypatch) -> None:
    """The joint sliders are lofted at runtime, after the loader binds params to their
    attributes -- so on reopen nothing points a slider at its keys, and they must be found
    in the file all the same."""
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(URDF, encoding="utf-8")
    network = tmp_path / "keyed.usda"
    with Scene.new(path=str(network)) as scene:
        robot = scene.create.urdf_import(primpath_location="/World/robot", file_path="arm.urdf")
        pose = scene.create.pose_articulation(robot, prim_path="/World/robot", upper=10.0)
        chunk.set_key(pose.get_param("upper"), 1, 0.0)
        chunk.set_key(pose.get_param("upper"), 11, 40.0)
        # What a keyed pose is for: a solver under it, which bakes from the pose's frames:
        # while it cooks, the pose holds them as samples (key_bake.inputs_sampled).
        after = scene.create.rbd_solver(pose, prim_path="/World/robot", frame_count=11, start_frame=1)
        scene.set_output(after)
        scene.save(str(network))
        seen = _solver_reads(monkeypatch, after)

    with Scene.open(str(network)) as scene:
        assert seen and seen[-1] == pytest.approx(20.0)
        joint = scene.get_stage().GetPrimAtPath("/World/robot/upper/joint_shoulder")
        target = joint.GetAttribute("drive:angular:physics:targetPosition")
        assert not target.GetTimeSamples(), "after the bake, the pose is live again"


def test_a_frame_change_does_not_simulate_again(tmp_path, monkeypatch) -> None:
    """The pose above the solver cooks at the new frame; the solver keeps its bake."""
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(URDF, encoding="utf-8")
    with Scene.new() as scene:
        robot = scene.create.urdf_import(primpath_location="/World/robot", file_path=str(urdf))
        pose = scene.create.pose_articulation(robot, prim_path="/World/robot")
        chunk.set_key(pose.get_param("upper"), 1, 0.0)
        chunk.set_key(pose.get_param("upper"), 11, 40.0)
        after = scene.create.rbd_solver(pose, prim_path="/World/robot", frame_count=11, start_frame=1)
        scene.set_output(after)
        seen = _solver_reads(monkeypatch, after)
        monkeypatch.setattr(scene, "get_current_frame", lambda: 6.0, raising=False)
        key_bake.frame_changed(scene)
        assert pose.get_param("upper").value == pytest.approx(20.0)
        assert seen == [], "a new frame is no reason to simulate again"
        chunk.set_key(pose.get_param("upper"), 11, 60.0)  # new keys are
        assert seen and seen[-1] == pytest.approx(30.0)


def test_a_joint_at_rest_on_a_key_is_sampled_at_rest(tmp_path) -> None:
    """At 0 degrees Pose Articulation authors no target for the joint, and leaves it to the
    layers below: that frame's sample is theirs, not the next frame's value."""
    path = tmp_path / "arm.urdf"
    path.write_text(URDF, encoding="utf-8")
    with Scene.new() as scene:
        robot = scene.create.urdf_import(primpath_location="/World/robot", file_path=str(path))
        pose = scene.create.pose_articulation(robot, prim_path="/World/robot")
        scene.set_output(pose)
        scene.get_stage().SetStartTimeCode(1)
        scene.get_stage().SetEndTimeCode(11)
        chunk.set_key(pose.get_param("upper"), 1, 0.0)
        chunk.set_key(pose.get_param("upper"), 11, 40.0)

        stage = _exported(scene, tmp_path)
        target = stage.GetPrimAtPath("/World/robot/upper/joint_shoulder").GetAttribute(
            "drive:angular:physics:targetPosition")
        assert target.Get(Usd.TimeCode(1)) == pytest.approx(0.0)
        assert target.Get(Usd.TimeCode(2)) == pytest.approx(4.0)
        assert target.Get(Usd.TimeCode.Default()) == pytest.approx(0.0), \
            "the slider at rest: the default is the layers below's, not the last frame's"


def test_keys_bake_when_an_edit_cooks_the_solver(tmp_path, monkeypatch) -> None:
    """An edit in a change block cooks the solver in the block's own solve: each frame the
    pose is sampled at still cooks then, so the solver bakes from the keyed frames, not from
    the slider held over the whole range."""
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(URDF, encoding="utf-8")
    with Scene.new() as scene:
        robot = scene.create.urdf_import(primpath_location="/World/robot", file_path=str(urdf))
        pose = scene.create.pose_articulation(robot, prim_path="/World/robot", upper=10.0)
        chunk.set_key(pose.get_param("upper"), 1, 0.0)
        chunk.set_key(pose.get_param("upper"), 11, 40.0)
        after = scene.create.rbd_solver(pose, prim_path="/World/robot", frame_count=11, start_frame=1)
        scene.set_output(after)
        seen = _solver_reads(monkeypatch, after)
        with chunk.change_block():
            after.get_param("frame_count").value = 10
        assert seen and seen[-1] == pytest.approx(20.0)
