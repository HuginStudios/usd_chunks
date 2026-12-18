"""Edit Mesh: a stack of hand edits replayed in order -- move, extrude, delete, loop cut -- with
the viewport's dots and picks, and picks that find their elements again when a step above
renumbers the mesh."""

from __future__ import annotations

import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks.chunk_script import Scene
from usd_chunks.gizmo import runtime as chunk_gizmo

needs_point_handles = pytest.mark.skipif(not hasattr(chunk_gizmo, "apply_falloff"),
                                         reason="this usd_chunks has no points handles")


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _mesh(stage, path="/cube"):
    m = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return ([Gf.Vec3d(p) for p in m.GetPointsAttr().Get()], list(m.GetFaceVertexCountsAttr().Get()),
            list(m.GetFaceVertexIndicesAttr().Get()))


def _edit(scene, steps, path="/cube"):
    """A cube and an Edit Mesh on it with these steps: [{"op": ..., "pick": ..., ...}]."""
    cube = scene.add("mesh", mesh_type="cube", prim_path=path)
    node = scene.add("edit_mesh", cube, prim_path=path)
    _set_steps(node, steps)
    return node


def _set_steps(node, steps):
    rows = node.get_param("steps")
    rows.size = len(steps)
    for i, step in enumerate(steps):
        for name, value in step.items():
            rows.get_indexed_param(name, i).value = value


def _top_points(points):
    return [k for k, p in enumerate(points) if p[1] > 0.5]


def _faces_of(counts, indices, points, test):
    out, at = [], 0
    for f, n in enumerate(counts):
        if all(test(points[i]) for i in indices[at:at + n]):
            out.append(f)
        at += n
    return out


def test_a_move_step_moves_only_its_pick(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    before, _c, _i = _mesh(stage)
    top = _top_points(before)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Move", "pick": "points " + " ".join(map(str, top)), "ty": 0.5}])

    after, _c, _i = _mesh(stage)
    for k, (old, new) in enumerate(zip(before, after)):
        assert Gf.IsClose(new, old + Gf.Vec3d(0, 0.5 if k in top else 0.0, 0), 1e-6)
    assert "moved 4 points" in node.get_param("readout").value


def test_an_extrude_then_a_move_of_what_it_made(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    points, counts, indices = _mesh(stage)
    top = _faces_of(counts, indices, points, lambda p: p[1] > 0.5)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [
        {"op": "Extrude", "pick": f"faces {top[0]}", "distance": 0.5},
        {"op": "Move", "pick": "extruded", "sx": 0.5, "sz": 0.5},
    ])

    after, counts2, _i = _mesh(stage)
    assert len(counts2) == len(counts) + 4          # the top and four walls in place of one face
    high = [p for p in after if p[1] > 1.4]
    assert len(high) == 4 and max(abs(p[0]) for p in high) == pytest.approx(0.25, abs=1e-6)
    assert "extruded 1 face" in node.get_param("readout").value


def test_a_delete_step_takes_faces_away(scene):
    node = _edit(scene, [{"op": "Delete", "pick": "faces 0 1"}])
    _p, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 4
    assert "deleted 2 faces" in node.get_param("readout").value


def test_a_loop_cut_cuts_across_the_edge_between_two_points(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    points, counts, indices = _mesh(stage)
    a, b = indices[0], indices[1]   # an edge of the first face
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Loop Cut", "pick": f"points {a} {b}", "cuts": 1, "position": 0.5}])

    after, counts2, _i = _mesh(stage)
    assert len(after) == len(points) + 4 and len(counts2) == len(counts) + 4
    assert "cut 1 loop" in node.get_param("readout").value


def test_a_bad_pick_skips_its_step_and_says_so(scene):
    node = _edit(scene, [{"op": "Delete", "pick": "faces 99"}, {"op": "Move", "pick": "points 0", "tx": 1.0}])
    readout = node.get_param("readout").value
    assert "0 Delete: skipped" in readout and "1 Move: moved 1 point" in readout


@needs_point_handles
def test_the_edited_steps_dots_are_its_mesh_and_a_click_picks_faces(scene):
    node = _edit(scene, [{"op": "Delete", "pick": "faces 0"}, {"op": "Extrude"}])
    names = [g.name for g in chunk_gizmo.get_gizmos(node)]
    assert "pick_1" in names and "move_1" not in names     # the last step; no move handle on an extrude

    dots = chunk_gizmo.handle_points(node, "pick_1")
    assert len(dots) == 5                                    # one per face left: five
    chunk_gizmo.apply_points(node, "pick_1", [2])
    assert node.get_param("steps").get_indexed_param("pick", 1).value == "faces 2"
    assert list(chunk_gizmo.picked_points(node, "pick_1")) == [2]
    _p, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 5 + 4


@needs_point_handles
def test_a_move_step_has_a_handle_on_its_pick_and_a_falloff(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    top = _top_points(_mesh(stage)[0])
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Move"}])
    chunk_gizmo.apply_points(node, "pick_0", top)
    assert chunk_gizmo.apply_falloff(node, "pick_0", 2.0)
    rows = node.get_param("steps")
    assert rows.get_indexed_param("soft", 0).value == pytest.approx(2.0)

    offset = node._module_hook("gizmo_offset")(node, "move_0")
    assert offset == pytest.approx((0.0, 1.0, 0.0))
    node.start_gizmo()
    chunk_gizmo.apply_bindings(node, "move_0", Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0.5, 0)))
    node.stop_gizmo()
    assert rows.get_indexed_param("ty", 0).value == pytest.approx(0.5)
    assert max(p[1] for p in _mesh(stage)[0]) == pytest.approx(1.5)


@needs_point_handles
def test_a_clicked_pick_is_found_again_when_a_step_above_renumbers(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    points, counts, indices = _mesh(stage)
    top_face = _faces_of(counts, indices, points, lambda p: p[1] > 0.5)[0]
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    # Step 1 moves the top face's points, picked by clicking (so it keeps where they were).
    _set_steps(node, [{"op": "Delete", "pick": "faces 99"}, {"op": "Move", "ty": 0.25}])
    node.get_param("active").value = 1
    chunk_gizmo.apply_points(node, "pick_1", _top_points(points))
    before = sorted(round(p[1], 6) for p in _mesh(stage)[0])

    # Now step 0 deletes a face below it: the points are renumbered, the pick follows them.
    bottom = _faces_of(counts, indices, points, lambda p: p[1] < 0.5)[0]   # the cube sits on y = 0
    assert bottom != top_face
    node.get_param("steps").get_indexed_param("pick", 0).value = f"faces {bottom}"
    after, counts2, _i = _mesh(stage)
    assert len(counts2) == len(counts) - 1
    assert sorted(round(p[1], 6) for p in after if p[1] > 0.6) == [1.25] * 4
    assert "re-found its pick" in node.get_param("readout").value
    assert before.count(1.25) == 4


@needs_point_handles
def test_the_edited_step_shows_its_mesh_as_edges(scene):
    node = _edit(scene, [{"op": "Extrude", "pick": "faces 0", "distance": 0.5}, {"op": "Delete"}])
    points, pairs = chunk_gizmo.handle_edges(node, "pick_1")
    assert len(points) == 12 and len(pairs) == 2 * 20      # the cube after the extrude: 12 points, 20 edges
