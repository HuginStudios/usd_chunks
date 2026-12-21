"""Lattice Cage fits a grid of control points round a mesh; Lattice moves the mesh as the cage moved."""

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


def _points(stage, path, time=Usd.TimeCode.Default()):
    return np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(time), dtype=float)


def _world(stage, path):
    prim = stage.GetPrimAtPath(path)
    m = np.asarray(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim))
    p = _points(stage, path)
    return p @ m[:3, :3] + m[3, :3]


def _box(scene, *after, **kw):
    """A 2 x 2 x 2 box standing on y = 0, from x, z = -1 to 1, 8 points to a side."""
    return scene.add("mesh", *after, mesh_type="cube", prim_path="/box", width=2.0, height=2.0, depth=2.0, dimx=8,
                     dimy=8, dimz=8, **kw)


def test_the_cage_is_a_grid_round_the_mesh_with_its_sides_as_groups(scene):
    box = _box(scene)
    cage = scene.add("lattice_cage", box, prim_path="/box", points_x=3, points_y=4, points_z=2, padding=0.05)
    stage = scene.get_stage()
    prim = stage.GetPrimAtPath("/box_lattice")
    mesh = UsdGeom.Mesh(prim)
    points = _points(stage, "/box_lattice")
    assert len(points) == 3 * 4 * 2
    assert len(mesh.GetFaceVertexCountsAttr().Get()) == 2 * 3 * 2 + 3 * 1 * 3 + 2 * 1 * 4  # every cell side
    assert np.allclose(points.min(axis=0), (-1.1, -0.1, -1.1), atol=1e-6)
    assert np.allclose(points.max(axis=0), (1.1, 2.1, 1.1), atol=1e-6)
    rest = np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar("rest").Get(), dtype=float)
    assert np.allclose(rest, points)
    assert prim.GetCustomDataByKey("modellingLattice") == Gf.Vec3i(3, 4, 2)
    top = sorted(UsdGeom.Subset(stage.GetPrimAtPath("/box_lattice/max_y")).GetIndicesAttr().Get())
    assert len(top) == 3 * 2 and np.allclose(points[top][:, 1], 2.1)
    assert cage.get_param("out_cage").value == "/box_lattice"
    assert cage.get_param("readout").value == "3 x 4 x 2 cage round 296 points at /box_lattice"


def test_the_cage_lines_up_with_the_mesh_under_its_transform(scene):
    box = _box(scene)
    turned = scene.add("transform", box, primpath_location="/box", tx=4.0, ry=30.0)
    scene.add("lattice_cage", turned, prim_path="/box", padding=0.0)
    stage = scene.get_stage()
    world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/box")))
    cage = _world(stage, "/box_lattice") @ np.linalg.inv(world)[:3, :3] + np.linalg.inv(world)[3, :3]
    for axis, values in enumerate(((-1, 0, 1), (0, 1, 2), (-1, 0, 1))):  # in the box's own axes: a straight grid
        assert sorted({round(v, 5) for v in cage[:, axis]}) == list(values)


def _cage_and_lattice(scene, move=None, cage_kw=None, **lattice_kw):
    box = _box(scene)
    cage = scene.add("lattice_cage", box, prim_path="/box", padding=0.0, **(cage_kw or {}))
    last = cage
    if move:
        last = scene.add("move_points", cage, prim_path="/box_lattice", **move)
    lattice = scene.add("lattice", last, prim_path="/box", cage=cage.get_param("out_cage"), **lattice_kw)
    return box, cage, last, lattice


def test_an_untouched_cage_leaves_the_mesh_as_it_was(scene):
    _box_node, _cage, _last, lattice = _cage_and_lattice(scene)
    stage = scene.get_stage()
    before = _points(stage, "/box")  # read through the lattice: compare to the box's own points
    scene2 = Scene(Usd.Stage.CreateInMemory(), "pytest")
    _box(scene2)
    plain = _points(scene2.get_stage(), "/box")
    scene2.close()
    assert np.allclose(before, plain, atol=1e-6)
    assert lattice.get_param("readout").value == "296 points moved by a 3 x 3 x 3 lattice"


def test_smooth_moves_each_point_by_the_bernstein_blend(scene):
    """The top layer up 1: a point a share v of the way up rises by v squared (3 layers), x and z stay."""
    _cage_and_lattice(scene, move=dict(group="max_y", ty=1.0))
    stage = scene.get_stage()
    scene2 = Scene(Usd.Stage.CreateInMemory(), "pytest")
    _box(scene2)
    plain = _points(scene2.get_stage(), "/box")
    scene2.close()
    after = _points(stage, "/box")
    v = plain[:, 1] / 2.0
    assert np.allclose(after[:, 1], plain[:, 1] + v ** 2, atol=1e-5)
    assert np.allclose(after[:, [0, 2]], plain[:, [0, 2]], atol=1e-6)


def test_linear_follows_the_cell_round_each_point(scene):
    """The same move, Linear: the lower cell doesn't move; the upper one stretches straight."""
    _cage_and_lattice(scene, move=dict(group="max_y", ty=1.0), interpolation="Linear")
    after = _points(scene.get_stage(), "/box")
    scene2 = Scene(Usd.Stage.CreateInMemory(), "pytest")
    _box(scene2)
    plain = _points(scene2.get_stage(), "/box")
    scene2.close()
    v = plain[:, 1] / 2.0
    assert np.allclose(after[:, 1], plain[:, 1] + np.maximum(0.0, 2.0 * v - 1.0), atol=1e-5)


def test_the_middle_control_point_bulges_the_middle_and_amount_scales_it(scene):
    """The one inside point of a 3 x 3 x 3 cage (point 13) moved +X 1: the middle moves 1/8, the corners not."""
    _box_node, _cage, _last, lattice = _cage_and_lattice(scene, move=dict(group="points 13", tx=1.0))
    stage = scene.get_stage()
    after = _points(stage, "/box")
    scene2 = Scene(Usd.Stage.CreateInMemory(), "pytest")
    _box(scene2)
    plain = _points(scene2.get_stage(), "/box")
    scene2.close()
    shift = after - plain
    u = (plain + (1.0, 0.0, 1.0)) / 2.0
    weight = np.prod(2.0 * u * (1.0 - u), axis=1)  # the middle Bernstein weight on each axis
    assert np.allclose(shift[:, 0], weight, atol=1e-5)
    corners = np.all(np.isclose(np.abs(plain - (0, 1, 0)), 1.0), axis=1)
    assert np.allclose(shift[corners], 0.0, atol=1e-6)
    lattice.get_param("amount").value = 0.5
    assert np.allclose(_points(stage, "/box")[:, 0] - plain[:, 0], 0.5 * weight, atol=1e-5)


def test_a_cage_round_a_group_leaves_the_rest_of_the_mesh(scene):
    box = _box(scene)
    upper = scene.add("select_elements", box, prim_path="/box", method="Box", element="Points", px=2.0, nx=2.0,
                      py=2.5, ny=-1.2, pz=2.0, nz=2.0, group="upper", show=False)
    cage = scene.add("lattice_cage", upper, prim_path="/box", group="upper", padding=0.0)
    up = scene.add("move_points", cage, prim_path="/box_lattice", group="max_y", ty=1.0)
    lattice = scene.add("lattice", up, prim_path="/box", cage=cage.get_param("out_cage"))
    stage = scene.get_stage()
    after = _points(stage, "/box")
    scene2 = Scene(Usd.Stage.CreateInMemory(), "pytest")
    _box(scene2)
    plain = _points(scene2.get_stage(), "/box")
    scene2.close()
    below = plain[:, 1] < 1.2 - 1e-6
    assert np.allclose(after[below], plain[below])  # outside the cage: put
    assert after[:, 1].max() == pytest.approx(3.0, abs=1e-5)
    assert lattice.get_param("readout").value.startswith(f"{int((~below).sum())} points moved")


def test_mesh_and_cage_under_different_transforms(scene):
    """The cage written under a moved parent, the mesh moved too: the result is the same shape."""
    box = _box(scene)
    moved = scene.add("transform", box, primpath_location="/box", tx=5.0, rz=20.0)
    rig = scene.add("inline_usd", moved, code=_RIG)
    cage = scene.add("lattice_cage", rig, prim_path="/box", padding=0.0, dest_path="/Rig/cage")
    up = scene.add("move_points", cage, prim_path="/Rig/cage", group="max_y", ty=0.5)
    scene.add("lattice", up, prim_path="/box", cage=cage.get_param("out_cage"))
    after = _points(scene.get_stage(), "/box")  # in the box's own space
    scene2 = Scene(Usd.Stage.CreateInMemory(), "pytest")
    _box(scene2)
    plain = _points(scene2.get_stage(), "/box")
    scene2.close()
    # Move Points moves the cage's top along its own +Y, which is the box's +Y turned by nothing
    # more than the box's own turn: so in the box's space the top rises by 0.5 / (cage scale 1).
    v = plain[:, 1] / 2.0
    world_up = np.array([0.0, 0.5, 0.0])
    turn = np.asarray(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 20.0)))[:3, :3]
    local_up = world_up @ np.linalg.inv(turn)  # the cage's +Y in the box's space (cage axes are world here)
    assert np.allclose(after - plain, np.outer(v ** 2, local_up), atol=1e-5)


_RIG = """#usda 1.0
def Xform "Rig"
{
    double3 xformOp:translate = (0, 3, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
"""


def test_an_animated_mesh_is_deformed_on_every_frame(scene):
    mesh = UsdGeom.Mesh.Define(scene.get_stage(), "/anim")
    corners = [(x, y, z) for x in (-1, 1) for y in (0, 2) for z in (-1, 1)]
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    for frame in (1, 2):
        mesh.GetPointsAttr().Set([Gf.Vec3f(x * frame, y, z) for x, y, z in corners], frame)
    cage = scene.add("lattice_cage", prim_path="/anim", padding=0.5)
    up = scene.add("move_points", cage, prim_path="/anim_lattice", group="max_y", ty=1.0)
    scene.add("lattice", up, prim_path="/anim", cage=cage.get_param("out_cage"))
    stage = scene.get_stage()
    for frame in (1, 2):
        got = _points(stage, "/anim", Usd.TimeCode(frame))
        assert got[:, 1].max() > 2.0 + 1e-3, frame  # the top rose on both frames
        assert np.allclose(got[:, 0], np.array(corners)[:, 0] * frame, atol=1e-5)


def test_wrong_cages_and_a_mesh_outside_say_so(scene):
    box = _box(scene)
    other = scene.add("mesh", box, mesh_type="cube", prim_path="/other")
    lattice = scene.add("lattice", other, prim_path="/box")
    assert lattice.get_param("readout").value == "pick a cage (from Lattice Cage)"
    lattice.get_param("cage").value = "/other"
    assert lattice.get_param("readout").value == "other isn't a lattice cage: make one with Lattice Cage"
    lattice.get_param("cage").value = "/nothing"
    assert lattice.get_param("readout").value == "there is no cage there"


def test_a_cage_with_other_points_or_missing_the_mesh_says_so(scene):
    box = _box(scene)
    far = scene.add("mesh", box, mesh_type="cube", prim_path="/far")
    moved = scene.add("transform", far, primpath_location="/far", tx=20.0)
    cage = scene.add("lattice_cage", moved, prim_path="/far")
    lattice = scene.add("lattice", cage, prim_path="/box", cage=cage.get_param("out_cage"))
    assert lattice.get_param("readout").value == "no points of box are inside the cage"
    split = scene.add("subdivide", cage, prim_path="/far_lattice", group="", method="Bake")
    lattice2 = scene.add("lattice", split, prim_path="/far", cage="/far_lattice")
    assert lattice2.get_param("readout").value.startswith("far_lattice has ")
    assert lattice2.get_param("readout").value.endswith(" points, not the 27 of a 3 x 3 x 3 lattice")


def test_the_deformation_stays_live(scene):
    box, cage, up, lattice = _cage_and_lattice(scene, move=dict(group="max_y", ty=1.0))
    stage = scene.get_stage()
    assert _points(stage, "/box")[:, 1].max() == pytest.approx(3.0, abs=1e-5)
    up.get_param("ty").value = 2.0
    assert _points(stage, "/box")[:, 1].max() == pytest.approx(4.0, abs=1e-5)
    box.get_param("height").value = 4.0  # the mesh above grows: the cage is fitted again, the move kept
    assert _points(stage, "/box")[:, 1].max() == pytest.approx(6.0, abs=1e-5)


def test_one_cage_round_several_meshes_deforms_them_all(scene):
    """Walls and a roof beside them: the cage fits round both, and one Lattice moves both."""
    box = _box(scene)
    roof = scene.add("mesh", box, mesh_type="cube", prim_path="/roof", width=2.0, height=1.0, depth=2.0)
    lifted = scene.add("transform", roof, primpath_location="/roof", ty=2.0)
    cage = scene.add("lattice_cage", lifted, prim_path="/box /roof", padding=0.0, dest_path="/cage")
    assert cage.get_param("readout").value == "3 x 3 x 3 cage round 304 points of 2 meshes at /cage"
    points = _points(scene.get_stage(), "/cage")
    assert np.allclose(points.min(axis=0), (-1, 0, -1)) and np.allclose(points.max(axis=0), (1, 3, 1))
    up = scene.add("move_points", cage, prim_path="/cage", group="max_y", tx=1.0)
    lattice = scene.add("lattice", up, prim_path="/box /roof", cage=cage.get_param("out_cage"))
    assert lattice.get_param("readout").value == ("296 points moved by a 3 x 3 x 3 lattice; "
                                                  "8 points moved by a 3 x 3 x 3 lattice")
    roof_world = _world(scene.get_stage(), "/roof")
    scene2 = Scene(Usd.Stage.CreateInMemory(), "pytest")
    r2 = scene2.add("mesh", mesh_type="cube", prim_path="/roof", width=2.0, height=1.0, depth=2.0)
    scene2.add("transform", r2, primpath_location="/roof", ty=2.0)
    plain = _world(scene2.get_stage(), "/roof")
    scene2.close()
    assert np.allclose(roof_world[:, 0] - plain[:, 0], (plain[:, 1] / 3.0) ** 2, atol=1e-5)
