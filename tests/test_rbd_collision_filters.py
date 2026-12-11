"""RBD Solver honours UsdPhysics collision filtering.

Four things in USD switch a contact off: physics:collisionEnabled on a collider and on a
joint, PhysicsFilteredPairsAPI and PhysicsCollisionGroup. MuJoCo already skips a body
against its parent, but not where the parent is welded to the world, so a door hinged on a
pinned base swung into the base and stopped; nothing else was read at all.

Most tests drop a door hinged on a base's top edge: it falls over onto the base, or onto a
lid welded on it, and stops near 70 degrees; where the contact is filtered it swings on
through. The angle tells which.
"""

from __future__ import annotations

import math

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

import chunks.dynamics.rbd_solver as rbd

if not rbd._HAS_MUJOCO:
    pytest.skip("mujoco not installed", allow_module_level=True)

import mujoco  # noqa: E402

STOPPED, THROUGH = 85.0, 100.0   # degrees the door swings: stopped by a contact, or not


def _body(stage, path, half, centre, translate=(0.0, 0.0, 0.0), lean=0.0):
    """A rigid body: an Xform holding one box collider of half-size `half` at `centre`."""
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if lean:
        xf.AddRotateYOp().Set(lean)
    UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(1.0)
    cube = UsdGeom.Cube.Define(stage, path + "/geo")
    cube.CreateSizeAttr(2.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*centre))
    cube.AddScaleOp().Set(Gf.Vec3f(*half))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return xf.GetPrim()


def _joint(stage, path, schema, parent, child, axis=None):
    joint = schema.Define(stage, path)
    if parent is not None:
        joint.CreateBody0Rel().SetTargets([parent.GetPath()])
    joint.CreateBody1Rel().SetTargets([child.GetPath()])
    if axis:
        joint.CreateAxisAttr(axis)
    return joint


def _hinge_scene(lid=False):
    """A base pinned to the world and a door on its top edge, leaning 20 degrees, about to fall over onto it.

    With `lid`, a plate welded on the base's top where the door lands: it stops the door a
    little before the base would.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/root")
    base = _body(stage, "/root/Base", (0.2, 0.2, 0.2), (0.0, 0.0, 0.2))
    door = _body(stage, "/root/Door", (0.01, 0.1, 0.15), (0.0, 0.0, 0.15), translate=(0.0, 0.0, 0.42), lean=20.0)
    _joint(stage, "/root/Base/pin", UsdPhysics.FixedJoint, None, base)
    _joint(stage, "/root/Door/hinge", UsdPhysics.RevoluteJoint, base, door, axis="Y")
    if lid:
        plate = _body(stage, "/root/Lid", (0.08, 0.1, 0.01), (0.12, 0.0, 0.405))
        _joint(stage, "/root/Lid/weld", UsdPhysics.FixedJoint, base, plate)
    return stage


def _swing(stage, free_root=False, seconds=1.0):
    """Build the scene's model as the solver does and step it; the door's widest swing in degrees."""
    roots = rbd.read_articulations(stage.GetPrimAtPath("/root"))
    model, data, _ordered = rbd.build_articulated_spec(
        roots, gravity=-9.81, friction=0.5, restitution=0.0, mass=1.0, substeps=10, dt=1 / 24.0,
        up_idx=2, solver_iters=30, collision_prims=[], free_root=free_root,
    )
    adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Door_joint")]
    widest = 0.0
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        widest = max(widest, abs(float(data.qpos[adr])))
    return math.degrees(widest)


def _group(stage, path, members, filtered=(), invert=False, merge=""):
    group = UsdPhysics.CollisionGroup.Define(stage, path)
    for member in members:
        group.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(member)
    for other in filtered:
        group.CreateFilteredGroupsRel().AddTarget(other)
    if invert:
        group.CreateInvertFilteredGroupsAttr(True)
    if merge:
        group.CreateMergeGroupNameAttr(merge)
    return group


# --- joints ------------------------------------------------------------------------------


def test_a_jointed_pair_never_touches_even_on_a_pinned_base() -> None:
    """collisionEnabled is false on a joint unless authored: the door swings through its own base."""
    assert _swing(_hinge_scene()) > THROUGH


def test_a_joint_authored_to_collide_touches_where_mujoco_would_part_them() -> None:
    """A free base is the door's parent, which MuJoCo filters; collisionEnabled true keeps them touching."""
    stage = _hinge_scene()
    UsdPhysics.Joint(stage.GetPrimAtPath("/root/Door/hinge")).CreateCollisionEnabledAttr(True)
    assert _swing(stage, free_root=True) < STOPPED


def test_joints_in_a_scope_beside_the_links_count_too() -> None:
    """Links under /root/links, joints under /root/joints: the joints read_articulations found are the ones read."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/root/links")
    UsdGeom.Scope.Define(stage, "/root/joints")
    base = _body(stage, "/root/links/Base", (0.2, 0.2, 0.2), (0.0, 0.0, 0.2))
    door = _body(stage, "/root/links/Door", (0.01, 0.1, 0.15), (0.0, 0.0, 0.15), translate=(0.0, 0.0, 0.42), lean=20.0)
    _joint(stage, "/root/joints/pin", UsdPhysics.FixedJoint, None, base)
    _joint(stage, "/root/joints/hinge", UsdPhysics.RevoluteJoint, base, door, axis="Y")
    assert _swing(stage) > THROUGH


def test_a_base_fixed_to_a_collider_still_lands_on_it_when_freed() -> None:
    """A joint to a collider only anchors the base, and a freed root drops that: it filters nothing.

    Read as a pair that never touches, the base fell through the table it was fixed to.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    table = _box_mesh(stage, "/table", (0.0, 0.0, 0.45), (2.0, 2.0, 0.9))
    UsdPhysics.CollisionAPI.Apply(table)
    UsdGeom.Xform.Define(stage, "/root")
    base = _body(stage, "/root/Base", (0.1, 0.1, 0.05), (0.0, 0.0, 0.0), translate=(0.0, 0.0, 1.0))
    _joint(stage, "/root/Base/mount", UsdPhysics.FixedJoint, table, base)
    roots = rbd.read_articulations(stage.GetPrimAtPath("/root"))
    model, data, _ordered = rbd.build_articulated_spec(
        roots, gravity=-9.81, friction=0.5, restitution=0.0, mass=1.0, substeps=10, dt=1 / 24.0,
        up_idx=2, solver_iters=30, collision_prims=[table], free_root=True,
    )
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert data.xpos[model.body("Base").id][2] == pytest.approx(0.95, abs=0.02)


# --- filtered pairs ----------------------------------------------------------------------


def test_a_lid_welded_on_the_base_stops_the_door() -> None:
    assert _swing(_hinge_scene(lid=True)) < STOPPED


def test_filtered_pairs_part_two_bodies() -> None:
    stage = _hinge_scene(lid=True)
    UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath("/root/Door")).CreateFilteredPairsRel().AddTarget("/root/Lid")
    assert _swing(stage) > THROUGH


def test_a_filtered_pair_named_from_the_other_side_or_by_its_collider_works_too() -> None:
    stage = _hinge_scene(lid=True)
    lid_collider = stage.GetPrimAtPath("/root/Lid/geo")
    UsdPhysics.FilteredPairsAPI.Apply(lid_collider).CreateFilteredPairsRel().AddTarget("/root/Door/geo")
    assert _swing(stage) > THROUGH


# --- a collider switched off -------------------------------------------------------------


def test_a_collider_with_collision_off_touches_nothing_and_adds_no_mass() -> None:
    """MassAPI: a collider with its collision off is not simulated. The lid keeps its authored mass all the same."""
    stage = _hinge_scene(lid=True)
    UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/root/Lid/geo")).CreateCollisionEnabledAttr(False)
    assert _swing(stage) > THROUGH

    roots = rbd.read_articulations(stage.GetPrimAtPath("/root"))
    model, _data, _ordered = rbd.build_articulated_spec(
        roots, gravity=-9.81, friction=0.5, restitution=0.0, mass=1.0, substeps=10, dt=1 / 24.0,
        up_idx=2, solver_iters=30, collision_prims=[], free_root=False,
    )
    lid = model.body("Lid").id
    assert model.body_mass[lid] == pytest.approx(1.0)
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == lid]
    assert all(model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0 for g in geoms)


def test_a_collider_with_collision_off_leaves_the_centre_of_mass_alone() -> None:
    """A base with a second collider, switched off, a metre to the side: the centre of mass stays on the first."""
    stage = _hinge_scene()
    off = UsdGeom.Cube.Define(stage, "/root/Base/off")
    off.CreateSizeAttr(2.0)
    off.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.2))
    off.AddScaleOp().Set(Gf.Vec3f(0.2, 0.2, 0.2))
    UsdPhysics.CollisionAPI.Apply(off.GetPrim()).CreateCollisionEnabledAttr(False)
    roots = rbd.read_articulations(stage.GetPrimAtPath("/root"))
    model, _data, _ordered = rbd.build_articulated_spec(
        roots, gravity=-9.81, friction=0.5, restitution=0.0, mass=1.0, substeps=10, dt=1 / 24.0,
        up_idx=2, solver_iters=30, collision_prims=[], free_root=False,
    )
    base = model.body("Base").id
    assert model.body_mass[base] == pytest.approx(1.0)
    assert model.body_ipos[base][0] == pytest.approx(0.0, abs=1e-6)


# --- collision groups --------------------------------------------------------------------


def test_collision_groups_part_the_door_from_the_lid() -> None:
    stage = _hinge_scene(lid=True)
    _group(stage, "/groups/doors", ["/root/Door"], filtered=["/groups/lids"])
    _group(stage, "/groups/lids", ["/root/Lid"])
    assert _swing(stage) > THROUGH


def test_groups_that_dont_filter_each_other_still_touch() -> None:
    stage = _hinge_scene(lid=True)
    _group(stage, "/groups/doors", ["/root/Door"])
    _group(stage, "/groups/lids", ["/root/Lid"])
    assert _swing(stage) < STOPPED


def test_the_contact_bits_agree_with_the_usdphysics_group_table() -> None:
    """Filtered, inverted and merged groups: every pair of groups meets exactly where UsdPhysics says."""
    stage = Usd.Stage.CreateInMemory()
    paths = {name: f"/c/{name}" for name in "abcde"}
    for path in paths.values():
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, path).GetPrim())
    _group(stage, "/g/A", [paths["a"]], filtered=["/g/B"])
    _group(stage, "/g/B", [paths["b"]], merge="m")
    _group(stage, "/g/C", [paths["c"]], filtered=["/g/A"], invert=True)
    _group(stage, "/g/D", [paths["d"]], merge="m")
    _group(stage, "/g/E", [paths["e"]], filtered=["/g/E"])  # its own members never touch

    masks = rbd._group_masks(stage, [*paths.values(), "/c/ungrouped"])
    table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(stage)
    group_of = {"a": "/g/A", "b": "/g/B", "c": "/g/C", "d": "/g/D", "e": "/g/E"}
    for first in "abcde":
        for second in "abcde":
            ct1, ca1 = masks[paths[first]]
            ct2, ca2 = masks[paths[second]]
            meets = bool(ct1 & ca2 or ct2 & ca1)
            assert meets == table.IsCollisionEnabled(Sdf.Path(group_of[first]), Sdf.Path(group_of[second])), \
                (first, second)
        # A collider in no group keeps MuJoCo's (1, 1) and meets every group but the inverted
        # one, which collides with nothing but its filtered groups.
        ct, ca = masks[paths[first]]
        assert bool(ct & 1 or ca & 1) == (first != "c"), first
    assert "/c/ungrouped" not in masks


def test_an_inverted_group_falls_through_an_ungrouped_table_onto_the_catch_ground() -> None:
    """Inverted, a group meets its filtered groups only: not the table. The solver's own ground still catches it."""
    def inverted(box, _table):
        _group(box.GetStage(), "/groups/box", [str(box.GetPath())], invert=True)
    assert _drop_on_table(inverted) == pytest.approx(0.95, abs=0.02)


def test_only_the_groups_holding_a_collider_of_the_solve_count_to_the_limit() -> None:
    """Forty groups on the stage, two of them used: the two still part the door from the lid."""
    stage = _hinge_scene(lid=True)
    _group(stage, "/groups/doors", ["/root/Door"], filtered=["/groups/lids"])
    _group(stage, "/groups/lids", ["/root/Lid"])
    for i in range(40):
        _group(stage, f"/groups/other_{i}", [f"/elsewhere/c{i}"])
    assert _swing(stage) > THROUGH


def test_a_group_holding_only_colliders_switched_off_takes_no_contact_bit() -> None:
    """Thirty groups holding a collider each, and a thirty-first whose collider is off: still under the limit."""
    stage = Usd.Stage.CreateInMemory()
    for i in range(31):
        cube = UsdGeom.Cube.Define(stage, f"/root/Base/c{i}")
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(i < 30)
        # Each filters the next, so no two groups are alike and share a bit.
        _group(stage, f"/g/G{i}", [str(cube.GetPath())], filtered=[f"/g/G{i + 1}"] if i < 30 else [])
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/root/Base"))
    flt = rbd._CollisionFilter.read(stage, links=[stage.GetPrimAtPath("/root/Base")])
    assert all(flt.masks[f"/root/Base/c{i}"] != (1, 1) for i in range(30))
    assert flt.masks["/root/Base/c30"] == (0, 0)


def test_groups_the_table_cant_tell_apart_share_a_contact_bit() -> None:
    """Forty merged groups, each holding a collider of the solve, are one group: one bit, not over the limit."""
    stage = Usd.Stage.CreateInMemory()
    paths = [f"/c/c{i}" for i in range(40)]
    for i, path in enumerate(paths):
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, path).GetPrim())
        _group(stage, f"/g/G{i}", [path], merge="all")
    masks = rbd._group_masks(stage, paths)
    assert len(masks) == 40 and len(set(masks.values())) == 1


# --- the rigid path ----------------------------------------------------------------------


def _box_mesh(stage, path, centre, size):
    cx, cy, cz = centre
    hx, hy, hz = (s * 0.5 for s in size)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set([
        (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
    ])
    mesh.GetFaceVertexCountsAttr().Set([4] * 6)
    mesh.GetFaceVertexIndicesAttr().Set([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    return mesh.GetPrim()


def _layered_stage():
    """A Z-up stage authoring into a sublayer, so a bake layer put on top outranks it; and its root layer."""
    root = Sdf.Layer.CreateAnonymous("root")
    base = Sdf.Layer.CreateAnonymous("base")
    root.subLayerPaths = [base.identifier]
    stage = Usd.Stage.Open(root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetEditTarget(Usd.EditTarget(base))
    return stage, root


def _bake_layer(root):
    bake = Sdf.Layer.CreateAnonymous("bake")
    root.subLayerPaths.insert(0, bake.identifier)
    return bake


def _box_and_table(stage):
    return (_box_mesh(stage, "/box", (0.0, 0.0, 1.3), (0.1, 0.1, 0.1)),
            _box_mesh(stage, "/table", (0.0, 0.0, 0.95), (1.0, 1.0, 0.1)))


def _drop_on_table(filter_table=None, frames=30, build=_box_and_table, collider_mode="Box"):
    """A 10 cm box dropped on a slab 0.9 to 1.0 m up; its centre's height at the end.

    The solver adds a catch-all ground at the lowest point of the colliders that collide, the
    slab's underside, so a box that goes through the slab comes to rest on that: 0.95 m
    against 1.05 on top. Where the slab collides with nothing, the box falls on.
    """
    stage, root = _layered_stage()
    box, table = build(stage)
    if filter_table:
        filter_table(box, table)
    bake = _bake_layer(root)
    rbd.simulate_mujoco(stage, box, bake, frames, 24.0, -9.81, 1.0, 20, [0, 0, 0], [0, 0, 0], 1, Gf.Matrix4d(1.0),
                        collision_prims=[table], shape_type="Convex Hull", collider_mode=collider_mode)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode(frames), [UsdGeom.Tokens.default_]).ComputeWorldBound(box)
    return bounds.ComputeAlignedRange().GetMidpoint()[2]


def test_a_free_body_lands_on_the_table() -> None:
    assert _drop_on_table() == pytest.approx(1.05, abs=0.02)


def test_a_free_body_falls_through_a_table_it_filters() -> None:
    def pair(box, table):
        UsdPhysics.FilteredPairsAPI.Apply(box).CreateFilteredPairsRel().AddTarget(table.GetPath())
    assert _drop_on_table(pair) == pytest.approx(0.95, abs=0.02)


def _table_off(_box, table):
    UsdPhysics.CollisionAPI.Apply(table).CreateCollisionEnabledAttr(False)


@pytest.mark.parametrize("collider_mode", ["Box", "Auto"])
def test_a_free_body_falls_through_a_table_with_collision_off(collider_mode) -> None:
    """Nothing catches it: the catch-all ground is set by colliders that collide, and the slab doesn't."""
    assert _drop_on_table(_table_off, collider_mode=collider_mode) < 0.5


@pytest.mark.parametrize("collider_mode", ["Box", "Auto"])
def test_a_free_body_falls_through_a_table_whose_child_collider_is_off(collider_mode) -> None:
    """The usual layout: the collision list names an Xform, CollisionAPI is on the mesh under it."""
    def build(stage):
        UsdGeom.Xform.Define(stage, "/table")
        geo = _box_mesh(stage, "/table/geo", (0.0, 0.0, 0.95), (1.0, 1.0, 0.1))
        UsdPhysics.CollisionAPI.Apply(geo).CreateCollisionEnabledAttr(False)
        return _box_mesh(stage, "/box", (0.0, 0.0, 1.3), (0.1, 0.1, 0.1)), stage.GetPrimAtPath("/table")
    assert _drop_on_table(build=build, collider_mode=collider_mode) < 0.5


@pytest.mark.parametrize("collider_mode", ["Box", "Auto"])
def test_a_free_body_whose_child_collider_is_off_falls_through_the_table(collider_mode) -> None:
    """RigidBodyAPI on an Xform, CollisionAPI off on its mesh: the body touches nothing, the catch-all ground too."""
    def build(stage):
        UsdGeom.Xform.Define(stage, "/box")
        geo = _box_mesh(stage, "/box/geo", (0.0, 0.0, 1.3), (0.1, 0.1, 0.1))
        UsdPhysics.CollisionAPI.Apply(geo).CreateCollisionEnabledAttr(False)
        return stage.GetPrimAtPath("/box"), _box_mesh(stage, "/table", (0.0, 0.0, 0.95), (1.0, 1.0, 0.1))
    assert _drop_on_table(build=build, collider_mode=collider_mode) < 0.5


def test_a_mesh_with_collision_off_is_left_out_of_the_body_hull() -> None:
    """A 10 cm cube on top collides, the one just under it doesn't: the top one lands on the table, the other sinks in.

    At rest the two span 0.9 to 1.1 m, centre 1.0; with the lower one in the hull, 1.0 to 1.2.
    """
    def build(stage):
        UsdGeom.Xform.Define(stage, "/box")
        UsdPhysics.CollisionAPI.Apply(_box_mesh(stage, "/box/top", (0.0, 0.0, 1.5), (0.1, 0.1, 0.1)))
        under = _box_mesh(stage, "/box/under", (0.0, 0.0, 1.4), (0.1, 0.1, 0.1))
        UsdPhysics.CollisionAPI.Apply(under).CreateCollisionEnabledAttr(False)
        return stage.GetPrimAtPath("/box"), _box_mesh(stage, "/table", (0.0, 0.0, 0.95), (1.0, 1.0, 0.1))
    assert _drop_on_table(build=build) == pytest.approx(1.0, abs=0.02)


def _room(stage):
    """One collider, /env, holding a table, a floor under it and a lamp off to the side; the box over the table."""
    UsdGeom.Xform.Define(stage, "/env")
    for name, centre, size in (("table", (0.0, 0.0, 0.95), (1.0, 1.0, 0.1)),
                               ("floor", (0.0, 0.0, -0.05), (4.0, 4.0, 0.1)),
                               ("lamp", (1.5, 1.5, 0.5), (0.1, 0.1, 1.0))):
        UsdPhysics.CollisionAPI.Apply(_box_mesh(stage, f"/env/{name}", centre, size))
    return _box_mesh(stage, "/box", (0.0, 0.0, 1.3), (0.1, 0.1, 0.1)), stage.GetPrimAtPath("/env")


def test_a_filtered_pair_naming_one_collider_of_several_parts_the_body_from_none() -> None:
    """MuJoCo parts whole bodies, and /env is one: the pair is left out, not widened to the table and floor."""
    def lamp(box, _env):
        UsdPhysics.FilteredPairsAPI.Apply(box).CreateFilteredPairsRel().AddTarget("/env/lamp")
    assert _drop_on_table(lamp, build=_room) == pytest.approx(1.05, abs=0.02)


def test_a_collision_group_holding_one_collider_of_several_is_not_widened_to_all() -> None:
    def groups(box, _env):
        stage = box.GetStage()
        _group(stage, "/groups/boxes", ["/box"], filtered=["/groups/lamps"])
        _group(stage, "/groups/lamps", ["/env/lamp"])
    assert _drop_on_table(groups, build=_room) == pytest.approx(1.05, abs=0.02)


def test_a_filtered_pair_naming_the_only_collider_under_a_prim_parts_the_whole_prim() -> None:
    """/table holds one collider, /table/geo: naming it names all of /table."""
    def build(stage):
        UsdGeom.Xform.Define(stage, "/table")
        UsdPhysics.CollisionAPI.Apply(_box_mesh(stage, "/table/geo", (0.0, 0.0, 0.95), (1.0, 1.0, 0.1)))
        return _box_mesh(stage, "/box", (0.0, 0.0, 1.3), (0.1, 0.1, 0.1)), stage.GetPrimAtPath("/table")

    def pair(box, _table):
        UsdPhysics.FilteredPairsAPI.Apply(box).CreateFilteredPairsRel().AddTarget("/table/geo")
    assert _drop_on_table(pair, build=build) == pytest.approx(0.95, abs=0.02)


def test_a_kept_live_model_is_built_again_when_a_collider_mesh_is_switched_off() -> None:
    """A live settle keeps its model while the key holds: switching one mesh of a collider off changes the key."""
    stage, _root = _layered_stage()
    UsdGeom.Xform.Define(stage, "/table")
    for name, x in (("left", -1.0), ("right", 1.0)):
        UsdPhysics.CollisionAPI.Apply(_box_mesh(stage, f"/table/{name}", (x, 0.0, 0.95), (1.0, 1.0, 0.1)))
    roots = rbd.read_articulations(_hinge_scene().GetPrimAtPath("/root"))
    table = [stage.GetPrimAtPath("/table")]

    def key():
        return rbd._live_model_key(roots, table, (rbd._articulated_filter(roots, table).key(),))
    before = key()
    UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/table/left")).CreateCollisionEnabledAttr(False)
    assert key() != before


def test_an_instancer_falls_through_a_table_with_collision_off() -> None:
    """The instancer path builds the colliders the same way: the slab is not built as a box of its bounds."""
    stage, root = _layered_stage()
    _box_mesh(stage, "/protos/cube/geo", (0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    inst = UsdGeom.PointInstancer.Define(stage, "/scatter")
    inst.GetPrototypesRel().SetTargets([Sdf.Path("/protos/cube")])
    inst.GetPositionsAttr().Set([Gf.Vec3f(0.0, 0.0, 1.3)])
    inst.GetProtoIndicesAttr().Set([0])
    table = _box_mesh(stage, "/table", (0.0, 0.0, 0.95), (1.0, 1.0, 0.1))
    _table_off(None, table)
    rbd.simulate_mujoco_instancer(stage, inst.GetPrim(), _bake_layer(root), [table], 30, 24.0, -9.81, 1.0, 20,
                                  [0, 0, 0], [0, 0, 0], 1, shape_type="Box")
    assert inst.GetPositionsAttr().Get(30)[0][2] < 0.5
