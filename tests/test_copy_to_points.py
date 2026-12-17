"""Copy to Points puts a copy of a prim on each face or point of a group, facing along the normal."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _instancer(stage, path="/shield_copies"):
    inst = UsdGeom.PointInstancer(stage.GetPrimAtPath(path))
    assert inst, f"no PointInstancer at {path}"
    positions = np.asarray(inst.GetPositionsAttr().Get(), dtype=float)
    turns = [Gf.Rotation(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary()))) for q in inst.GetOrientationsAttr().Get()]
    return inst, positions, turns


def _setup(scene, **kw):
    """A 3 x 3 grid in XZ (normals +Y) and a small cube to copy, placed away from the origin."""
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=4, dimy1=4, width1=3.0, height2=3.0)
    shield = scene.add("mesh", grid, mesh_type="cube", prim_path="/shield", width=0.2, height=0.2, depth=0.05)
    placed = scene.add("transform", shield, primpath_location="/shield", tx=5.0)
    return scene.add("copy_to_points", placed, prim_path="/grid", source="/shield", **kw)


def test_a_copy_sits_on_every_face_with_its_facing_axis_along_the_normal(scene):
    node = _setup(scene)
    stage = scene.get_stage()
    _inst, positions, turns = _instancer(stage)
    assert len(positions) == 9
    assert np.allclose(sorted({round(x, 6) for x in positions[:, 0]}), [-1.0, 0.0, 1.0])
    assert np.allclose(positions[:, 1], 0.0)
    for turn in turns:  # the source's +Z goes up the normal, its +Y away from the world's up as little as it can
        assert Gf.IsClose(turn.TransformDir(Gf.Vec3d(0, 0, 1)), Gf.Vec3d(0, 1, 0), 1e-3)
    assert node.get_param("readout").value == "9 copies of shield at /shield_copies"


def test_the_prototype_drops_the_sources_own_place_and_the_source_is_hidden(scene):
    _setup(scene)
    stage = scene.get_stage()
    proto = stage.GetPrimAtPath("/shield_copies/Prototypes/proto_0")
    assert proto.GetTypeName() == "Mesh"
    assert list(UsdGeom.Xformable(proto).GetXformOpOrderAttr().Get()) == []  # the source's tx=5 is gone
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/shield")).ComputeVisibility() == UsdGeom.Tokens.invisible
    assert UsdGeom.Imageable(proto).GetVisibilityAttr().Get() == UsdGeom.Tokens.inherited


def test_points_every_and_offset(scene):
    node = _setup(scene, on="Points", every=2, offset=0.5)
    _inst, positions, _turns = _instancer(scene.get_stage())
    assert len(positions) == 8  # 16 points, one in two
    assert np.allclose(positions[:, 1], 0.5)  # pushed out along +Y
    node.get_param("every").value = 1
    assert len(_instancer(scene.get_stage())[1]) == 16


@pytest.mark.parametrize("facing, axis", [("+X", (1, 0, 0)), ("-Z", (0, 0, -1)), ("+Y", (0, 1, 0)), ("-Y", (0, -1, 0))])
def test_each_facing_axis_ends_up_along_the_normal(scene, facing, axis):
    _setup(scene, facing=facing)
    for turn in _instancer(scene.get_stage())[2]:
        assert Gf.IsClose(turn.TransformDir(Gf.Vec3d(*axis)), Gf.Vec3d(0, 1, 0), 1e-3)


def test_spin_turns_each_copy_about_the_normal(scene):
    node = _setup(scene)
    before = _instancer(scene.get_stage())[2][0].TransformDir(Gf.Vec3d(1, 0, 0))
    node.get_param("spin").value = 90.0
    after = _instancer(scene.get_stage())[2][0].TransformDir(Gf.Vec3d(1, 0, 0))
    assert abs(Gf.Dot(before, after)) < 1e-3  # a quarter turn
    assert abs(after[1]) < 1e-3  # still flat on the surface


def test_the_copies_follow_the_mesh_and_its_transform(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    lifted = scene.add("move_points", grid, prim_path="/grid", group="", ty=2.0)
    moved = scene.add("transform", lifted, primpath_location="/grid", tz=3.0)
    shield = scene.add("mesh", moved, mesh_type="cube", prim_path="/shield", width=0.2)
    scene.add("copy_to_points", shield, prim_path="/grid", source="/shield")
    positions = _instancer(scene.get_stage())[1]
    assert np.allclose(positions[:, 1], 2.0) and np.allclose(positions[:, 2].mean(), 3.0)


def test_a_missing_source_says_so(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    node = scene.add("copy_to_points", grid, prim_path="/grid", source="/nothing")
    assert node.get_param("readout").value == "no source prim at '/nothing'"
    assert not scene.get_stage().GetPrimAtPath("/nothing_copies")


def test_each_copy_keeps_the_sources_size_and_turn_but_not_its_place(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=2, dimy1=2)
    spike = scene.add("mesh", grid, mesh_type="cone", prim_path="/spike")
    sized = scene.add("transform", spike, primpath_location="/spike", tx=4.0, sx=0.5, sy=2.0, sz=0.5, ry=30.0)
    scene.add("copy_to_points", sized, prim_path="/grid", source="/spike", facing="+Y")
    proto = scene.get_stage().GetPrimAtPath("/spike_copies/Prototypes/proto_0")
    local = UsdGeom.Xformable(proto).GetLocalTransformation()
    assert Gf.IsClose(local.ExtractTranslation(), Gf.Vec3d(0, 0, 0), 1e-9)
    assert Gf.IsClose(local.TransformDir(Gf.Vec3d(0, 1, 0)), Gf.Vec3d(0, 2, 0), 1e-6)  # still 2 tall
