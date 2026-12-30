"""Move Points moves a group of points, softly around it, at every time sample, and its handle drives it."""

from __future__ import annotations

import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks.chunk_script import Scene
from usd_chunks.gizmo import runtime as chunk_gizmo


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _points(stage, path, time=Usd.TimeCode.Default()):
    return [Gf.Vec3d(p) for p in UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(time)]


def _top(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    return scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)


def test_translate_moves_only_the_group(scene):
    top = _top(scene)
    stage = scene.get_stage()
    before = _points(stage, "/cube")
    scene.add("move_points", top, prim_path="/cube", group="top", ty=0.5)
    after = _points(stage, "/cube")

    for old, new in zip(before, after):
        expected = old + Gf.Vec3d(0, 0.5, 0) if old[1] > 0.5 else old
        assert Gf.IsClose(new, expected, 1e-6)


def test_scale_turns_about_the_middle_of_the_group(scene):
    top = _top(scene)
    stage = scene.get_stage()
    before = _points(stage, "/cube")
    scene.add("move_points", top, prim_path="/cube", group="top", sx=2.0, sz=2.0)
    after = _points(stage, "/cube")
    for old, new in zip(before, after):
        if old[1] > 0.5:  # the top doubles in size about its own middle, (0, 1, 0)
            assert Gf.IsClose(new, Gf.Vec3d(old[0] * 2, old[1], old[2] * 2), 1e-6)
        else:
            assert Gf.IsClose(new, old, 1e-6)


def test_a_soft_radius_moves_the_points_around_the_group_less(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=11, dimy1=11, width1=10.0, height2=10.0)
    middle = scene.add("select_elements", grid, prim_path="/grid", method="Sphere", element="Points",
                       sphere_radius=0.1, show=False)
    move = scene.add("move_points", middle, prim_path="/grid", ty=1.0, soft_radius=3.0)
    stage = scene.get_stage()
    heights = {(round(p[0]), round(p[2])): p[1] for p in _points(stage, "/grid")}

    assert heights[(0, 0)] == pytest.approx(1.0)
    assert 0.0 < heights[(1, 0)] < heights[(0, 0)]
    assert 0.0 < heights[(2, 0)] < heights[(1, 0)]
    assert heights[(4, 0)] == pytest.approx(0.0)
    assert "more softly" in move.get_param("readout").value


def test_empty_group_moves_the_whole_mesh(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    before = _points(stage, "/cube")
    scene.add("move_points", cube, prim_path="/cube", group="", tx=2.0)
    assert all(Gf.IsClose(b + Gf.Vec3d(2, 0, 0), a, 1e-6) for a, b in zip(_points(stage, "/cube"), before))


def test_the_handle_sits_on_the_group_and_two_drags_add_up(scene):
    top = _top(scene)
    move = scene.add("move_points", top, prim_path="/cube", group="top")
    stage = scene.get_stage()
    handle = next(h for h in chunk_gizmo.resolve_gizmos(stage.GetPrimAtPath("/cube")) if h.type == "transform")
    assert move_offset(move) == pytest.approx((0.0, 1.0, 0.0))

    for _ in range(2):
        move.start_gizmo()
        chunk_gizmo.apply_bindings(move, handle.name, Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0.25, 0)))
        move.stop_gizmo()
    assert move.get_param("ty").value == pytest.approx(0.5)
    assert max(p[1] for p in _points(stage, "/cube")) == pytest.approx(1.5)
    assert move_offset(move) == pytest.approx((0.0, 1.5, 0.0))


def move_offset(move):
    module = move._module_hook("gizmo_offset")
    return module(move, "transform")


def test_an_animated_mesh_is_moved_on_every_frame(scene):
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/anim")
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    square = [Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 0, 1), Gf.Vec3f(0, 0, 1)]
    for frame in (1, 2):
        mesh.GetPointsAttr().Set([p + Gf.Vec3f(frame, 0, 0) for p in square], frame)

    scene.add("move_points", prim_path="/anim", group="points 0", ty=1.0)

    for frame in (1, 2):
        moved = _points(stage, "/anim", frame)
        assert Gf.IsClose(moved[0], Gf.Vec3d(frame, 1, 0), 1e-6)
        assert Gf.IsClose(moved[1], Gf.Vec3d(frame + 1, 0, 0), 1e-6)


def test_along_normal_pushes_every_point_out_by_the_same_distance(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=0.5, dimx2=16, dimy2=8)
    move = scene.add("move_points", ball, prim_path="/ball", group="", normal=0.1)
    radii = [p.GetLength() for p in _points(scene.get_stage(), "/ball")]
    assert radii == pytest.approx([0.6] * len(radii), abs=1e-3)  # point normals: area-weighted, near radial
    assert move.get_param("readout").value.startswith("pushed")


def test_translate_places_the_pivot_point_and_turns_about_it(scene):
    """Put a part's anchor point on a spot: no pivot maths outside the network."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    before = _points(stage, "/cube")
    scene.add("move_points", cube, prim_path="/cube", group="", pivot="points 0", place=True,
              tx=3.0, ty=4.0, tz=5.0, ry=90.0)
    after = _points(stage, "/cube")
    assert Gf.IsClose(after[0], Gf.Vec3d(3, 4, 5), 1e-6)
    turn = Gf.Rotation(Gf.Vec3d(0, 1, 0), 90.0)
    for old, new in zip(before, after):
        assert Gf.IsClose(new, Gf.Vec3d(3, 4, 5) + turn.TransformDir(old - before[0]), 1e-6)


def _wall(scene):
    """A 4 x 2 wall of 9 x 9 points, and a group of three bottom points 2 apart."""
    wall = scene.add("mesh", mesh_type="cube", prim_path="/wall", width=4.0, height=2.0, depth=0.2, dimx=9, dimy=9)
    points = _points(scene.get_stage(), "/wall")
    feet = [i for i, p in enumerate(points) if p[1] < 1e-6 and p[2] > 0 and round(p[0], 6) in (-2.0, 0.0, 2.0)]
    assert len(feet) == 3
    return scene.add("select_elements", wall, prim_path="/wall", element="Points", group="feet",
                     picked="points " + " ".join(map(str, feet)), show=False)


def _lift_by_height(stage, before):
    """{rest height: set of distinct lifts} over the front of the wall."""
    lifts = {}
    for old, new in zip(before, _points(stage, "/wall")):
        if old[2] > 0:
            lifts.setdefault(round(old[1], 6), set()).add(round(new[1] - old[1], 6))
    return lifts


def test_measured_along_an_axis_the_falloff_is_even_between_sparse_points(scene):
    feet = _wall(scene)
    stage = scene.get_stage()
    before = _points(stage, "/wall")
    move = scene.add("move_points", feet, prim_path="/wall", group="feet", ty=0.5, soft_radius=1.5,
                     soft_measure="Along Y")
    even = _lift_by_height(stage, before)
    assert all(len(lifts) == 1 for lifts in even.values())  # one lift per height: an even falloff
    assert even[0.0] == {0.5} and even[1.5] == {0.0}
    move.get_param("soft_measure").value = "Nearest Point"
    bumpy = _lift_by_height(stage, before)
    assert len(bumpy[0.0]) > 1  # nearest point: between the feet the wall lags behind


def test_measured_to_the_group_surface_the_middle_of_a_face_is_as_near_as_its_corners(scene):
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/two")
    floor = [(0, 0, 0), (0, 0, 4), (4, 0, 4), (4, 0, 0)]
    above = [(0.5 + 0.75 * i, 0.5, 0.5 + 0.75 * j) for i in range(5) for j in range(5)]
    quads = [[4 + i * 5 + j, 4 + i * 5 + j + 1, 4 + (i + 1) * 5 + j + 1, 4 + (i + 1) * 5 + j]
             for i in range(4) for j in range(4)]
    mesh.CreatePointsAttr(floor + above)
    mesh.CreateFaceVertexCountsAttr([4] * (1 + len(quads)))
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3] + [k for q in quads for k in q])
    move = scene.add("move_points", prim_path="/two", group="faces 0", ty=1.0, soft_radius=1.0,
                     soft_measure="Group Surface")
    lifts = [p[1] - 0.5 for p in _points(stage, "/two")[4:]]
    assert lifts == pytest.approx([0.5] * 25, abs=0.02)  # half a radius above the floor: smoothstep 0.5
    move.get_param("soft_measure").value = "Nearest Point"
    lifts = [p[1] - 0.5 for p in _points(stage, "/two")[4:]]
    assert min(lifts) == pytest.approx(0.0)  # the middle is over 2 from every corner


def test_no_group_given_moves_the_whole_mesh_as_the_docs_say(scene):
    """The default Group is 'selected' (what Select writes), so a call naming no group did nothing: 'there is
    no group called selected'. On a mesh with no such group the whole mesh moves now, as an empty Group does,
    and the readout says why."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    before = _points(stage, "/cube")
    move = scene.add("move_points", cube, prim_path="/cube", tx=2.0)
    assert all(Gf.IsClose(b + Gf.Vec3d(2, 0, 0), a, 1e-6) for a, b in zip(_points(stage, "/cube"), before))
    assert move.get_param("readout").value == ("moved 8 points (the whole mesh: it has no 'selected' group, "
                                               "the default Group)")


def test_a_select_above_with_its_default_group_still_picks_what_moves(scene):
    """Saved networks keep only values that differ from the default: Select -> Move Points both left on
    'selected' must still move only the pick."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    select = scene.add("select_elements", cube, prim_path="/cube", method="Facing", show=False)
    stage = scene.get_stage()
    before = _points(stage, "/cube")
    scene.add("move_points", select, prim_path="/cube", ty=1.0)
    moved = [a[1] - b[1] for a, b in zip(_points(stage, "/cube"), before)]
    assert sorted(round(m, 6) for m in moved) == [0.0] * 4 + [1.0] * 4


needs_point_handles = pytest.mark.skipif(not hasattr(chunk_gizmo, "apply_points"),
                                         reason="this usd_chunks has no points handles")


@needs_point_handles
def test_picked_dots_become_the_group_and_the_handle_moves_them(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    before = _points(stage, "/cube")
    move = scene.add("move_points", cube, prim_path="/cube", group="", ty=0.5)
    # a dot on every point, where this chunk has put it
    dots = chunk_gizmo.handle_points(move, "points")
    assert [Gf.IsClose(Gf.Vec3d(c), b + Gf.Vec3d(0, 0.5, 0), 1e-6) for c, b in zip(dots, before)] == [True] * len(before)

    chunk_gizmo.apply_points(move, "points", [0, 1])
    assert move.get_param("group").value == "points 0-1"
    assert list(chunk_gizmo.picked_points(move, "points")) == [0, 1]
    after = _points(stage, "/cube")
    for k, (old, new) in enumerate(zip(before, after)):
        assert Gf.IsClose(new, old + Gf.Vec3d(0, 0.5 if k < 2 else 0.0, 0), 1e-6)
    # the handle has gone to the picked points
    middle = (before[0] + before[1]) * 0.5 + Gf.Vec3d(0, 0.5, 0)
    assert move_offset(move) == pytest.approx(tuple(middle))


@needs_point_handles
def test_a_group_from_select_shows_as_picked_dots(scene):
    top = _top(scene)
    move = scene.add("move_points", top, prim_path="/cube", group="top")
    stage = scene.get_stage()
    picked = list(chunk_gizmo.picked_points(move, "points"))
    tops = [k for k, p in enumerate(_points(stage, "/cube")) if p[1] > 0.5]
    assert picked == tops and len(picked) == 4


@needs_point_handles
def test_the_dots_are_this_chunks_points_not_the_prims_after_a_later_chunk(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    move = scene.add("move_points", cube, prim_path="/cube", group="points 0")
    scene.add("subdivide", move, prim_path="/cube", levels=1, method="Bake")
    stage = scene.get_stage()
    assert len(_points(stage, "/cube")) > 8
    assert len(chunk_gizmo.handle_points(move, "points")) == 8


@needs_point_handles
def test_the_ring_sets_soft_radius_and_the_falloff_follows(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=11, dimy1=11, width1=10.0, height2=10.0)
    move = scene.add("move_points", grid, prim_path="/grid", group="", ty=1.0)
    stage = scene.get_stage()
    middle = next(k for k, p in enumerate(_points(stage, "/grid")) if abs(p[0]) < 1e-6 and abs(p[2]) < 1e-6)
    chunk_gizmo.apply_points(move, "points", [middle])
    assert chunk_gizmo.falloff_radius(move, "points") == pytest.approx(0.0)

    assert chunk_gizmo.apply_falloff(move, "points", 3.0)
    assert move.get_param("soft_radius").value == pytest.approx(3.0)
    assert move.get_param("group").value == f"points {middle}"
    heights = [p[1] for p in _points(stage, "/grid")]
    assert heights[middle] == pytest.approx(1.0)
    assert sum(1 for h in heights if 0.0 < h < 1.0) > 4   # the neighbours follow, less


@needs_point_handles
def test_the_dots_come_with_the_meshs_edges(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    move = scene.add("move_points", cube, prim_path="/cube", group="", ty=0.5)
    points, pairs = chunk_gizmo.handle_edges(move, "points")
    assert len(points) == 8 and len(pairs) == 2 * 12
    assert min(p[1] for p in points) == pytest.approx(0.5)   # where this chunk put them
