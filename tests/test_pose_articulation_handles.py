"""Pose Articulation's joint handles sit on the joints as the arm is drawn, at any frame.

Each handle hung off the articulation root, with an offset read from the pose this chunk
saw at the default time. A keyed joint, or a solve downstream, moved the arm and left
the handles floating where it was not. Each now hangs off its own link, the joint's pivot as
a fixed offset in that link's space, so it goes wherever the link is drawn.
"""
from __future__ import annotations

import math

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from usd_chunks import Scene, chunk, key_bake
from usd_chunks.gizmo import runtime as chunk_gizmo

URDF = """<robot name="arm">
  <link name="base"><collision><geometry><box size="0.2 0.2 0.1"/></geometry></collision></link>
  <link name="upper"><inertial><mass value="1"/></inertial>
    <collision><origin xyz="0 0 0.15"/><geometry><box size="0.05 0.05 0.3"/></geometry></collision></link>
  <link name="fore"><inertial><mass value="1"/></inertial>
    <collision><origin xyz="0 0 0.1"/><geometry><box size="0.04 0.04 0.2"/></geometry></collision></link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><origin xyz="0 0 0.15"/>
    <axis xyz="0 1 0"/><limit lower="-1.6" upper="1.6" effort="1" velocity="1"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="fore"/><origin xyz="0 0 0.3"/>
    <axis xyz="0 1 0"/><limit lower="-1.6" upper="1.6" effort="1" velocity="1"/>
  </joint>
</robot>
"""


def _handle(scene, pose, name):
    stage = scene.get_stage()
    chunk_prim = chunk_gizmo._chunk_prim(stage, pose)
    return next(d for d in chunk_gizmo.resolve_gizmos(chunk_prim) if d.name == name)


def _drawn_at(scene, desc, frame) -> Gf.Vec3d:
    """Where a host draws the handle at frame: its anchor's world transform, then the offset."""
    anchor = scene.get_stage().GetPrimAtPath(desc.anchor[0])
    world = UsdGeom.XformCache(Usd.TimeCode(frame)).GetLocalToWorldTransform(anchor)
    return world.Transform(Gf.Vec3d(*desc.offset))


def test_the_elbow_handle_follows_a_keyed_shoulder(tmp_path, monkeypatch) -> None:
    path = tmp_path / "arm.urdf"
    path.write_text(URDF, encoding="utf-8")
    with Scene.new() as scene:
        robot = scene.create.urdf_import(primpath_location="/World/robot", file_path=str(path))
        pose = scene.create.pose_articulation(robot, prim_path="/World/robot")
        scene.set_output(pose)
        chunk.set_key(pose.get_param("upper"), 1, 0.0)
        chunk.set_key(pose.get_param("upper"), 11, 30.0)

        elbow = _handle(scene, pose, "fore")
        assert elbow.anchor == (Sdf.Path("/World/robot/fore"),), "on its own link, not the root"
        assert elbow.type == "cube"

        def play(frame):  # the timeline moves to frame: the pose cooks there (key_bake)
            monkeypatch.setattr(scene, "get_current_frame", lambda: frame, raising=False)
            key_bake.frame_changed(scene)

        play(1.0)
        assert _drawn_at(scene, elbow, 1) == pytest.approx(Gf.Vec3d(0.0, 0.0, 0.45), abs=1e-5)
        play(11.0)
        turned = math.radians(30.0)
        assert _drawn_at(scene, elbow, 11) == pytest.approx(
            Gf.Vec3d(0.3 * math.sin(turned), 0.0, 0.15 + 0.3 * math.cos(turned)), abs=1e-5), \
            "the shoulder's keyed turn carries the elbow's handle with it"


def test_dragging_a_handle_still_drives_its_joint(tmp_path) -> None:
    path = tmp_path / "arm.urdf"
    path.write_text(URDF, encoding="utf-8")
    with Scene.new() as scene:
        robot = scene.create.urdf_import(primpath_location="/World/robot", file_path=str(path))
        pose = scene.create.pose_articulation(robot, prim_path="/World/robot")
        scene.set_output(pose)
        chunk_gizmo.apply_bindings(pose, "fore", 25.0)
        assert pose.get_param("fore").value == pytest.approx(25.0)
