"""Edit Mesh: a stack of hand edits replayed in order -- move, extrude, delete, loop cut -- with
the viewport's dots and picks, and picks that find their elements again when a step above
renumbers the mesh."""

from __future__ import annotations

import numpy as np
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
    assert "extruded 1 face" in _edit_mesh_module().replay(node).notes[0]   # the readout says the last


def test_a_change_to_the_last_step_runs_only_that_step_again(scene, monkeypatch):
    """A drag on the last step replays it alone, on the kept mesh before it, and comes out as
    replaying every step does."""
    import numpy as np

    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    points, counts, indices = _mesh(scene.get_stage())
    top = _faces_of(counts, indices, points, lambda p: p[1] > 0.5)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [
        {"op": "Extrude", "pick": f"faces {top[0]}", "distance": 0.5},
        {"op": "Move", "pick": "extruded", "sx": 0.5, "sz": 0.5},
        {"op": "Extrude", "pick": "extruded", "distance": 0.3},
    ])
    em = _edit_mesh_module()
    em.replay(node)
    ran = []
    step = em._step
    monkeypatch.setattr(em, "_step", lambda state, row, said: ran.append(row["op"]) or step(state, row, said))
    node.get_param("steps").get_indexed_param("distance", 2).value = 0.8
    again = em.replay(node)
    assert ran == ["Extrude"]

    em._REPLAYS.clear()
    whole = em.replay(node)
    assert len(ran) == 4
    assert np.allclose(again.states[-1].points, whole.states[-1].points)
    assert np.allclose(again.edit.points, whole.edit.points)
    assert again.notes == whole.notes


def test_steps_pick_a_group_a_select_above_names(scene):
    """A Select above names the top; the steps pick it by name. The group changes no point, so
    a replay kept from before the group was there must not stand in for one after."""
    from usd_chunks import chunk

    with chunk.change_block():                      # built as a script builds, cooked once after
        cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
        top = scene.add("select_elements", cube, prim_path="/cube", group="top", method="Facing",
                        dx=0.0, dy=1.0, dz=0.0)
        node = scene.add("edit_mesh", top, prim_path="/cube", steps=[
            {"op": "Extrude", "pick": "top", "distance": 0.3, "end_scale": 0.6},
            {"op": "Extrude", "pick": "extruded", "distance": 0.5, "end_scale": 1.6},
            {"op": "Move", "pick": "extruded", "ty": 0.1},
        ])
    readout = node.get_param("readout").value
    assert "skipped" not in readout, readout
    _p, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 14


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
    rows = node.get_param("steps")
    assert rows.get_indexed_param("pick", 1).value == "faces 2"
    assert list(chunk_gizmo.picked_points(node, "pick_1")) == [2]
    # Picking never changes the mesh: the extrude still waiting for its pick became the pick.
    assert rows.get_indexed_param("op", 1).value == "Move"
    _p, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 5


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


def test_the_edited_steps_faces_are_the_mesh_its_dots_and_edges_are_on(scene):
    """A viewport hides the dots and edges behind these, not behind the mesh on screen (which a
    Subdivide below may smooth off the cage)."""
    node = _edit(scene, [{"op": "Extrude", "pick": "faces 0", "distance": 0.5}, {"op": "Delete"}])
    points, corners = chunk_gizmo.handle_faces(node, "pick_1")
    edge_points, pairs = chunk_gizmo.handle_edges(node, "pick_1")
    assert list(points) == list(edge_points)
    assert len(corners) == 3 * 2 * 10                      # 10 quads, two triangles each
    triangles = [tuple(corners[k:k + 3]) for k in range(0, len(corners), 3)]
    sides = {frozenset(e) for t in triangles for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    assert all(frozenset(pairs[k:k + 2]) in sides for k in range(0, len(pairs), 2))   # every edge on a face


# -- box modelling: modes, directions, edges -------------------------------------------------


def _edit_mesh_module():
    import importlib.util
    import sys
    from pathlib import Path

    name = "_test_edit_mesh_hooks"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "chunks" / "modelling" / "edit_mesh.py"
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def _top_face(scene):
    points, counts, indices = _mesh(scene.get_stage())
    return _faces_of(counts, indices, points, lambda p: p[1] > 0.5)[0]


def _top_edges_text(points, counts, indices):
    """The top face's edges as 'edges a/b ...'."""
    top = set(_top_points(points))
    at, pairs = 0, []
    for n in counts:
        face = indices[at:at + n]
        for k in range(n):
            a, b = face[k], face[(k + 1) % n]
            if a in top and b in top:
                pairs.append((min(a, b), max(a, b)))
        at += n
    return "edges " + " ".join(f"{a}/{b}" for a, b in sorted(set(pairs)))


def test_an_extrude_along_an_axis_moves_the_top_along_it(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    before, _c, _i = _mesh(scene.get_stage())
    top_y = max(p[1] for p in before)
    face = _top_face(scene)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Extrude", "pick": f"faces {face}", "direction": "X", "distance": 0.5}])

    after, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 6 + 4
    new = after[len(before):]
    assert len(new) == 4
    # Slid along X, not up: the top stays at its height and moves 0.5 over.
    assert all(p[1] == pytest.approx(top_y) for p in new)
    old_top = sorted(p[0] for p in before if p[1] > 0.5)
    assert sorted(p[0] for p in new) == pytest.approx([x + 0.5 for x in old_top])
    assert "along X" in node.get_param("readout").value


def test_an_extrude_scale_tapers_the_top_about_its_middle(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    before, _c, _i = _mesh(scene.get_stage())
    half = max(p[0] for p in before)
    face = _top_face(scene)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Extrude", "pick": f"faces {face}", "direction": "Y", "distance": 1.0,
                       "end_scale": 0.5}])

    after, _c, _i = _mesh(scene.get_stage())
    new = after[len(before):]
    assert max(abs(p[0]) for p in new) == pytest.approx(half * 0.5)
    assert all(p[1] == pytest.approx(max(q[1] for q in before) + 1.0) for p in new)


def test_a_free_extrude_places_the_new_part_by_its_transform(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    before, _c, _i = _mesh(scene.get_stage())
    face = _top_face(scene)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Extrude", "pick": f"faces {face}", "direction": "Free", "ty": 0.75,
                       "sx": 0.5, "sz": 0.5}])

    after, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 10
    new = after[len(before):]
    half = max(p[0] for p in before)
    assert max(abs(p[0]) for p in new) == pytest.approx(half * 0.5)
    assert all(p[1] == pytest.approx(max(q[1] for q in before) + 0.75) for p in new)
    names = [g.name for g in chunk_gizmo.get_gizmos(node)]
    assert "move_0" in names                       # a free extrude has a transform handle


def test_edges_extrude_as_a_strip_of_quads(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    face = _top_face(scene)
    points, counts, indices = _mesh(stage)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    # An open box (no lid), then its rim pulled up as a wall: Blender's E on the border edges.
    _set_steps(node, [
        {"op": "Delete", "pick": f"faces {face}"},
        {"op": "Extrude", "mode": "Edges", "pick": _top_edges_text(points, counts, indices),
         "direction": "Y", "distance": 0.5},
    ])

    after, counts2, indices2 = _mesh(stage)
    assert len(counts2) == 5 + 4                  # five box sides, four new wall quads
    assert len(after) == 8 + 4
    top_y = max(p[1] for p in points)
    assert sorted(round(p[1], 6) for p in after).count(round(top_y + 0.5, 6)) == 4
    # The walls carry on the sides' winding: every edge has its two faces going opposite ways.
    half_edges = set()
    at = 0
    for n in counts2:
        f = indices2[at:at + n]
        for k in range(n):
            e = (f[k], f[(k + 1) % n])
            assert e not in half_edges
            half_edges.add(e)
        at += n
    assert "extruded 4 edges along Y" in node.get_param("readout").value


def test_picked_points_extrude_the_face_they_close(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    points, _c, _i = _mesh(scene.get_stage())
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Extrude", "mode": "Points", "pick": "points " + " ".join(map(str, _top_points(points))),
                       "distance": 0.5}])
    _p, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 10
    assert "extruded 1 face" in node.get_param("readout").value


def test_a_lone_point_cannot_extrude_and_says_why(scene):
    node = _edit(scene, [{"op": "Extrude", "mode": "Points", "pick": "points 0"}])
    _p, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 6
    assert "loose edges" in node.get_param("readout").value


def test_deleting_a_point_takes_the_faces_round_it(scene):
    node = _edit(scene, [{"op": "Delete", "mode": "Points", "pick": "points 0"}])
    _p, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 3                        # a cube corner touches three faces
    assert "deleted 3 faces" in node.get_param("readout").value


def test_a_loop_cut_takes_a_picked_edge(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    points, counts, indices = _mesh(scene.get_stage())
    a, b = indices[0], indices[1]
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Loop Cut", "mode": "Edges", "pick": f"edges {a}/{b}", "cuts": 2}])
    _after, counts2, _i = _mesh(scene.get_stage())
    assert len(counts2) == len(counts) + 8
    assert "cut 2 loops" in node.get_param("readout").value


def test_edge_mode_dots_sit_on_edge_middles_and_a_click_writes_point_pairs(scene, monkeypatch):
    hooks = _edit_mesh_module()
    if not hasattr(chunk_gizmo, "parse_points"):   # a usd_chunks with no points handles: a stand-in
        monkeypatch.setattr(chunk_gizmo, "parse_points", lambda t: [int(v) for v in str(t).split() if v.isdigit()],
                            raising=False)
    node = _edit(scene, [{"op": "Extrude", "mode": "Edges"}])
    dots = np.asarray(hooks.gizmo_points(node, "pick_0"))
    assert len(dots) == 12                         # a cube's twelve edges
    points, _c, _i = _mesh(scene.get_stage())
    pts = np.asarray([tuple(p) for p in points])
    mids = {tuple(np.round((pts[a] + pts[b]) * 0.5, 6)) for a in range(8) for b in range(8)}
    assert all(tuple(np.round(d, 6)) in mids for d in dots)

    assert hooks.gizmo_changed(node, "pick_0", "points 3")
    pick = node.get_param("steps").get_indexed_param("pick", 0).value
    assert pick.startswith("edges ") and "/" in pick
    assert list(hooks.gizmo_picked(node, "pick_0")) == [3]


# -- keys: E, S, G, R, X, L, 1, 2, 3 over the dots, through the gizmo runtime as the viewport sends them ----

needs_keys = pytest.mark.skipif(not hasattr(chunk_gizmo, "press_key"), reason="this usd_chunks has no handle keys")


def _picked_top(scene):
    """A cube and an Edit Mesh whose one step picks the top face and moves nothing: a pick."""
    node = _edit(scene, [{"op": "Move", "mode": "Faces", "pick": "faces 0"}])
    _set_steps(node, [{"op": "Move", "mode": "Faces", "pick": f"faces {_top_face(scene)}"}])
    return node


def _drag(node, key, value=None, kept=True, name="pick_0"):
    node.start_gizmo()
    spec = chunk_gizmo.press_key(node, name, key)
    if value is not None:
        chunk_gizmo.apply_key(node, name, spec["params"], value)
    chunk_gizmo.end_key(node, name, key, kept)
    node.stop_gizmo()
    return spec


def _ops(node):
    rows = node.get_param("steps")
    return [rows.get_indexed_param("op", i).value for i in range(rows.size)]


def _top_y(scene):
    return max(p[1] for p in _mesh(scene.get_stage())[0])


@needs_keys
def test_the_dots_answer_e_s_g_r_x_v_l_and_1_2_3(scene):
    node = _picked_top(scene)
    assert chunk_gizmo.handle_keys(node, "pick_0") == ["E", "S", "G", "R", "X", "V", "F", "M", "L", "1", "2", "3"]


@needs_keys
def test_e_on_a_pick_extrudes_it_out_along_its_normal(scene):
    node = _picked_top(scene)
    top = _top_y(scene)
    spec = _drag(node, "E", 0.5)
    assert spec["kind"] == "distance"
    assert spec["axis"] == pytest.approx((0.0, 1.0, 0.0))
    assert spec["origin"][1] == pytest.approx(top)
    assert _ops(node) == ["Extrude"], "the pick became the extrude, no step after it"
    assert _top_y(scene) == pytest.approx(top + 0.5)
    assert len(_mesh(scene.get_stage())[1]) == 10


@needs_keys
def test_esc_puts_the_pick_back(scene):
    node = _picked_top(scene)
    before = _mesh(scene.get_stage())
    _drag(node, "E", 0.5, kept=False)
    assert _ops(node) == ["Move"]
    assert _mesh(scene.get_stage())[1] == before[1]


@needs_keys
def test_e_again_extrudes_the_top_it_made(scene):
    node = _picked_top(scene)
    node.get_param("keep_steps").value = True
    top = _top_y(scene)
    _drag(node, "E", 0.5)
    _drag(node, "E", 0.25)
    rows = node.get_param("steps")
    assert _ops(node) == ["Extrude", "Extrude"]
    assert rows.get_indexed_param("pick", 1).value == "extruded"
    assert _top_y(scene) == pytest.approx(top + 0.75)
    assert len(_mesh(scene.get_stage())[1]) == 14


@needs_keys
def test_e_then_s_scales_the_top_it_made(scene):
    node = _picked_top(scene)
    _drag(node, "E", 0.5)
    spec = _drag(node, "S", 0.5)
    assert spec["kind"] == "scale" and spec["params"] == ("steps.end_scale[0]",)
    assert _ops(node) == ["Extrude"]
    points = _mesh(scene.get_stage())[0]
    top = max(p[1] for p in points)
    xs = [p[0] for p in points if abs(p[1] - top) < 1e-6]
    assert max(xs) - min(xs) == pytest.approx(0.5 * 2 * max(abs(p[0]) for p in points))


@needs_keys
def test_g_after_an_extrude_moves_what_it_made(scene):
    node = _picked_top(scene)
    node.get_param("keep_steps").value = True
    _drag(node, "E", 0.5)
    top = _top_y(scene)
    spec = _drag(node, "G", (0.0, 0.0, 0.3))
    assert spec["kind"] == "move"
    assert _ops(node) == ["Extrude", "Move"]
    assert node.get_param("steps").get_indexed_param("pick", 1).value == "extruded"
    points = _mesh(scene.get_stage())[0]
    assert max(p[2] for p in points if abs(p[1] - top) < 1e-6) == pytest.approx(
        max(p[2] for p in points if abs(p[1] - top) > 1e-6) + 0.3)


@needs_keys
def test_x_during_e_extrudes_along_x(scene):
    node = _picked_top(scene)
    node.start_gizmo()
    chunk_gizmo.press_key(node, "pick_0", "E")
    spec = chunk_gizmo.press_key(node, "pick_0", "X")
    chunk_gizmo.end_key(node, "pick_0", "E", True)
    node.stop_gizmo()
    assert spec["axis"] == (1.0, 0.0, 0.0)
    assert node.get_param("steps").get_indexed_param("direction", 0).value == "X"


@needs_keys
def test_x_deletes_the_picked_face(scene):
    node = _picked_top(scene)
    faces = len(_mesh(scene.get_stage())[1])
    node.start_gizmo()
    assert chunk_gizmo.press_key(node, "pick_0", "X") is None       # no drag: it is done
    node.stop_gizmo()
    assert _ops(node) == ["Delete"], "the pick became the delete"
    assert len(_mesh(scene.get_stage())[1]) == faces - 1


@needs_keys
def test_x_after_an_extrude_deletes_its_top(scene):
    node = _picked_top(scene)
    node.get_param("keep_steps").value = True
    _drag(node, "E", 0.5)
    faces = len(_mesh(scene.get_stage())[1])
    chunk_gizmo.press_key(node, "pick_0", "X")
    assert _ops(node) == ["Extrude", "Delete"]
    assert node.get_param("steps").get_indexed_param("pick", 1).value == "extruded"
    assert len(_mesh(scene.get_stage())[1]) == faces - 1


@needs_keys
def test_2_switches_to_edges_and_brings_the_pick_along(scene):
    hooks = _edit_mesh_module()
    node = _picked_top(scene)
    chunk_gizmo.press_key(node, "pick_0", "2")
    rows = node.get_param("steps")
    assert _ops(node) == ["Move"] and rows.get_indexed_param("mode", 0).value == "Edges"
    assert len(hooks.gizmo_picked(node, "pick_0")) == 4             # the top face's edges
    chunk_gizmo.press_key(node, "pick_0", "1")
    assert rows.get_indexed_param("mode", 0).value == "Points"
    assert len(hooks.gizmo_picked(node, "pick_0")) == 4             # its corners
    chunk_gizmo.press_key(node, "pick_0", "3")
    assert len(hooks.gizmo_picked(node, "pick_0")) == 1             # the face again


@needs_keys
def test_3_after_a_loop_cut_picks_in_a_new_step(scene):
    hooks = _edit_mesh_module()
    node = _edit(scene, [{"op": "Loop Cut"}])
    node.get_param("keep_steps").value = True
    assert hooks.gizmo_changed(node, "pick_0", "points 0")
    chunk_gizmo.press_key(node, "pick_0", "3")
    rows = node.get_param("steps")
    assert _ops(node) == ["Loop Cut", "Move"]
    assert rows.get_indexed_param("mode", 1).value == "Faces"
    assert not rows.get_indexed_param("pick", 1).value.strip()      # a loop's edges close no face


needs_rotate = pytest.mark.skipif("rotate" not in getattr(chunk_gizmo, "KEY_DRAG_KINDS", ()),
                                  reason="this usd_chunks has no rotate key drags")


@needs_keys
@needs_rotate
def test_e_then_r_turns_the_top_it_made_about_its_middle(scene):
    node = _picked_top(scene)
    node.get_param("keep_steps").value = True
    _drag(node, "E", 0.5)
    top = _top_y(scene)
    spec = _drag(node, "R", (0.0, 0.0, 30.0))
    assert spec["kind"] == "rotate" and spec["axis"] is None
    assert spec["params"] == ("steps.rx[1]", "steps.ry[1]", "steps.rz[1]")
    assert spec["origin"][1] == pytest.approx(top)
    assert _ops(node) == ["Extrude", "Move"]
    assert node.get_param("steps").get_indexed_param("pick", 1).value == "extruded"
    points = np.asarray(_mesh(scene.get_stage())[0])
    turned = points[points[:, 1] > top - 0.5 + 1e-6]          # the top ring, tilted
    assert np.ptp(turned[:, 1]) > 0.1
    assert turned.mean(axis=0)[1] == pytest.approx(top)       # about its middle


@needs_keys
@needs_rotate
def test_r_then_y_turns_about_y_from_where_it_started(scene):
    node = _picked_top(scene)
    node.start_gizmo()
    chunk_gizmo.press_key(node, "pick_0", "R")
    chunk_gizmo.apply_key(node, "pick_0", ("steps.rx[0]", "steps.ry[0]", "steps.rz[0]"), (0.0, 0.0, 25.0))
    spec = chunk_gizmo.press_key(node, "pick_0", "Y")
    chunk_gizmo.end_key(node, "pick_0", "R", True)
    node.stop_gizmo()
    assert spec["axis"] == (0.0, 1.0, 0.0) and spec["start"] == (0.0, 0.0, 0.0)
    rows = node.get_param("steps")
    assert rows.get_indexed_param("rz", 0).value == pytest.approx(0.0)
    assert _ops(node) == ["Move"], "the pick became the turn"


@needs_keys
@needs_rotate
def test_a_dropped_r_puts_the_angles_back(scene):
    node = _picked_top(scene)
    _drag(node, "G", (0.0, 0.2, 0.0))
    _drag(node, "R", (10.0, 0.0, 0.0), kept=False)
    rows = node.get_param("steps")
    assert _ops(node) == ["Move"]
    assert rows.get_indexed_param("rx", 0).value == pytest.approx(0.0)
    assert rows.get_indexed_param("ty", 0).value == pytest.approx(0.2)


# -- what the dots show after a step: its result, as Blender does --------------------------


def test_after_an_extrude_the_dots_show_its_result_with_its_top_picked(scene):
    hooks = _edit_mesh_module()
    node = _edit(scene, [{"op": "Move", "mode": "Faces", "pick": "faces 0"}])
    _set_steps(node, [{"op": "Extrude", "mode": "Faces", "pick": f"faces {_top_face(scene)}", "distance": 0.5}])
    assert len(hooks.gizmo_points(node, "pick_0")) == 10       # the extruded mesh's faces
    _pts, pairs = hooks.gizmo_edges(node, "pick_0")
    assert len(pairs) == 20
    picked = list(hooks.gizmo_picked(node, "pick_0"))
    dots = np.asarray(hooks.gizmo_points(node, "pick_0"))
    assert len(picked) == 1 and dots[picked[0]][1] == pytest.approx(_top_y(scene))


def test_a_click_on_the_result_starts_a_new_pick_after_it(scene):
    hooks = _edit_mesh_module()
    if not hasattr(chunk_gizmo, "parse_points"):
        pytest.skip("this usd_chunks has no points handles")
    node = _edit(scene, [{"op": "Move", "mode": "Faces", "pick": "faces 0"}])
    node.get_param("keep_steps").value = True
    _set_steps(node, [{"op": "Extrude", "mode": "Faces", "pick": f"faces {_top_face(scene)}", "distance": 0.5}])
    pick = node.get_param("steps").get_indexed_param("pick", 0).value
    assert hooks.gizmo_changed(node, "pick_0", "points 9")
    rows = node.get_param("steps")
    assert _ops(node) == ["Extrude", "Move"]
    assert rows.get_indexed_param("pick", 0).value == pick, "the extrude's own pick stays"
    assert rows.get_indexed_param("pick", 1).value == "faces 9"
    assert rows.get_indexed_param("mode", 1).value == "Faces"


def test_an_extrude_still_to_pick_and_a_chosen_edit_step_show_the_mesh_before(scene):
    hooks = _edit_mesh_module()
    node = _edit(scene, [{"op": "Extrude", "mode": "Faces"}])
    assert len(hooks.gizmo_points(node, "pick_0")) == 6        # nothing picked yet: the cube
    _set_steps(node, [{"op": "Move", "mode": "Faces", "pick": "faces 0"}])
    _set_steps(node, [{"op": "Extrude", "mode": "Faces", "pick": f"faces {_top_face(scene)}", "distance": 0.5}])
    node.get_param("active").value = 0
    assert len(hooks.gizmo_points(node, "pick_0")) == 6


def test_picking_never_changes_the_mesh_a_click_after_a_move_starts_a_new_pick(scene):
    hooks = _edit_mesh_module()
    if not hasattr(chunk_gizmo, "parse_points"):
        pytest.skip("this usd_chunks has no points handles")
    node = _edit(scene, [{"op": "Move", "mode": "Faces", "pick": "faces 0"}])
    node.get_param("keep_steps").value = True
    _set_steps(node, [{"op": "Move", "mode": "Faces", "pick": f"faces {_top_face(scene)}", "ty": 0.3}])
    before = _mesh(scene.get_stage())[0]
    assert hooks.gizmo_changed(node, "pick_0", "points 1")
    assert _ops(node) == ["Move", "Move"]
    assert node.get_param("steps").get_indexed_param("pick", 1).value == "faces 1"
    assert _mesh(scene.get_stage())[0] == before


def test_the_extrude_button_turns_the_pick_into_an_extrude(scene):
    hooks = _edit_mesh_module()
    node = _picked_top(scene)
    top = _top_y(scene)
    hooks._ADD["Extrude"](node, None, None)
    assert _ops(node) == ["Extrude"]
    assert _top_y(scene) > top


def test_the_extrude_button_after_an_extrude_extrudes_its_top(scene):
    hooks = _edit_mesh_module()
    node = _edit(scene, [{"op": "Move", "mode": "Faces", "pick": "faces 0"}])
    node.get_param("keep_steps").value = True
    _set_steps(node, [{"op": "Extrude", "mode": "Faces", "pick": f"faces {_top_face(scene)}", "distance": 0.5}])
    hooks._ADD["Extrude"](node, None, None)
    rows = node.get_param("steps")
    assert _ops(node) == ["Extrude", "Extrude"]
    assert rows.get_indexed_param("pick", 1).value == "extruded"


def test_each_step_folds_to_one_line_naming_it(scene):
    from usd_chunks.chunk_flags import ChunkFlags
    if not hasattr(ChunkFlags.GroupFlags, "FOLD_ROWS"):
        pytest.skip("this usd_chunks has no folding list rows")
    node = _picked_top(scene)
    _set_steps(node, [{"op": "Move", "mode": "Faces", "pick": "faces 4"},
                      {"op": "Extrude", "mode": "Faces", "pick": "extruded", "distance": 0.5}])
    rows = node.get_param("steps").proxy_params
    assert all(r.has_state(ChunkFlags.State.COLLAPSED) for r in rows)
    assert [r.get_label() for r in rows] == ["0  Pick  faces 4", "1  Extrude  extruded  0.5"]


def test_a_reopened_network_names_its_steps_before_any_cook(scene, tmp_path, monkeypatch):
    from usd_chunks.chunk_flags import ChunkFlags
    if not hasattr(ChunkFlags.GroupFlags, "FOLD_ROWS"):
        pytest.skip("this usd_chunks has no folding list rows")
    node = _picked_top(scene)
    _set_steps(node, [{"op": "Move", "mode": "Faces", "pick": "faces 4"},
                      {"op": "Extrude", "mode": "Faces", "pick": "extruded", "distance": 0.5}])
    path = tmp_path / "net.usda"
    scene.save(str(path))
    monkeypatch.setenv("USD_CHUNKS_SKIP_COOKS", "1")
    again = Scene.open(str(path))
    try:
        (edit,) = [c for c in again.get_chunks() if c.get_param("steps") is not None]
        steps = edit.get_param("steps")
        assert steps.has_state(ChunkFlags.State.COLLAPSED)
        assert [r.get_label() for r in steps.proxy_params] == ["0  Pick  faces 4", "1  Extrude  extruded  0.5"]
    finally:
        again.close()


def test_a_loop_cut_shows_its_loop_under_the_mouse_before_the_click(scene):
    hooks = _edit_mesh_module()
    node = _edit(scene, [{"op": "Loop Cut"}])
    assert len(hooks.gizmo_points(node, "pick_0")) == 12          # Auto: the cube's edges, to cut across
    lines = np.asarray(hooks.gizmo_hover(node, "pick_0", 0))
    assert lines.shape == (4, 2, 3)                                # round the cube: four faces, four edges
    faces = len(_mesh(scene.get_stage())[1])
    assert faces == 6, "hovering cuts nothing"
    assert hooks.gizmo_hover(_edit(scene, [{"op": "Move"}], path="/other"), "pick_0", 0) is None


def test_the_node_says_its_keys(scene):
    node = _picked_top(scene)
    text = node.get_param("_shortcuts").value
    assert "E extrude" in text and "R rotate" in text and "Esc" in text


@needs_keys
def test_l_starts_a_loop_cut_whose_new_edges_stay_picked_for_s(scene):
    """L as Blender's Ctrl+R: a Loop Cut step waiting for its edge; the click cuts, and the new
    loop is what is picked after it, so S scales the loop."""
    hooks = _edit_mesh_module()
    node = _picked_top(scene)
    node.get_param("keep_steps").value = True
    node.start_gizmo()
    assert chunk_gizmo.press_key(node, "pick_0", "L") is None       # no drag: the click is the cut
    node.stop_gizmo()
    assert _ops(node) == ["Move", "Loop Cut"]
    chunk_gizmo.press_key(node, "pick_1", "L")                        # again: still the one step
    assert _ops(node) == ["Move", "Loop Cut"]

    assert hooks.gizmo_changed(node, "pick_1", "points 0")           # click the edge, as the viewport does
    picked = list(hooks.gizmo_picked(node, "pick_1"))
    assert len(picked) == 4                                           # the loop round the cube, lit
    _pts, pairs = hooks.gizmo_edges(node, "pick_1")
    points = np.asarray(_pts)
    ys = {round(float(points[pairs[e]][:, 1].mean()), 6) for e in picked}
    assert len(ys) == 1 or len({round(float(points[pairs[e]][:, 0].mean()), 6) for e in picked}) == 1

    spec = _drag(node, "S", (2.0, 2.0, 2.0), name="pick_1")
    assert spec["kind"] == "scale"
    assert _ops(node) == ["Move", "Loop Cut", "Move"]
    assert node.get_param("steps").get_indexed_param("pick", 2).value == "loop_cut"
    assert "moved 4 points" in node.get_param("readout").value


@needs_keys
def test_the_loop_slides_after_the_click_until_a_click_settles_it(scene):
    """As Blender's Ctrl+R: after the click that cuts, the mouse slides the loop along the edges."""
    node = _edit(scene, [{"op": "Loop Cut"}])
    assert chunk_gizmo.key_after_pick(node, "pick_0") is None         # nothing cut yet
    chunk_gizmo.apply_points(node, "pick_0", [0])                    # the click, as the viewport sends it
    key = chunk_gizmo.key_after_pick(node, "pick_0")
    assert key == "SLIDE"
    before = np.asarray(_mesh(scene.get_stage())[0])
    spec = _drag(node, key, 0.8)
    assert spec["kind"] == "distance" and spec["params"] == ("steps.position[0]",)
    assert spec["start"] == pytest.approx(0.5)
    assert np.linalg.norm(spec["axis"]) == pytest.approx(1.0)        # the cube's edge, 1 long
    assert node.get_param("steps").get_indexed_param("position", 0).value == pytest.approx(0.8)
    assert not np.allclose(np.asarray(_mesh(scene.get_stage())[0]), before)
    assert chunk_gizmo.key_after_pick(node, "pick_0") is None         # once per cut


@needs_keys
def test_a_dropped_slide_keeps_the_cut_in_the_middle(scene):
    node = _edit(scene, [{"op": "Loop Cut"}])
    chunk_gizmo.apply_points(node, "pick_0", [0])
    _drag(node, chunk_gizmo.key_after_pick(node, "pick_0"), 0.9, kept=False)
    rows = node.get_param("steps")
    assert _ops(node) == ["Loop Cut"] and rows.get_indexed_param("pick", 0).value.strip()
    assert rows.get_indexed_param("position", 0).value == pytest.approx(0.5)


def test_a_click_on_nothing_lets_go_of_what_a_step_left_picked(scene):
    """After a scale of the loop, a click elsewhere: nothing picked, the scale stays."""
    hooks = _edit_mesh_module()
    node = _picked_top(scene)
    node.get_param("keep_steps").value = True
    hooks.gizmo_changed(node, "pick_0", "")
    assert not node.get_param("steps").get_indexed_param("pick", 0).value.strip()
    _set_steps(node, [{"op": "Move", "mode": "Faces", "pick": f"faces {_top_face(scene)}", "sx": 2.0}])
    assert len(hooks.gizmo_picked(node, "pick_0")) == 1               # the result, its pick lit
    assert hooks.gizmo_changed(node, "pick_0", "")
    assert _ops(node) == ["Move", "Move"]
    assert len(hooks.gizmo_picked(node, "pick_1")) == 0
    if hasattr(chunk_gizmo, "press_key"):
        chunk_gizmo.press_key(node, "pick_1", "L")                     # the empty pick is taken over
        assert _ops(node) == ["Move", "Loop Cut"]


def test_edges_and_faces_are_lit_whole_not_as_dots(scene):
    """In Edges and Faces mode the viewport is told what each dot is, to light the element itself."""
    node = _edit(scene, [{"op": "Loop Cut"}])
    kind, points, corners, owner = chunk_gizmo.handle_elements(node, "pick_0")
    assert kind == "edges" and len(corners) == 24 and list(owner) == list(range(12))
    node = _edit(scene, [{"op": "Extrude", "mode": "Faces"}], path="/other")
    kind, points, corners, owner = chunk_gizmo.handle_elements(node, "pick_0")
    assert kind == "faces" and len(corners) == 36 and sorted(set(owner)) == list(range(6))
    node = _edit(scene, [{"op": "Move", "mode": "Points"}], path="/third")
    assert chunk_gizmo.handle_elements(node, "pick_0") is None


def _pieces(counts, indices):
    """How many pieces of faces joined through shared points."""
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    at = 0
    for n in counts:
        ids = indices[at:at + n]
        for k in ids[1:]:
            parent[find(k)] = find(ids[0])
        at += n
    return len({find(i) for i in indices})


def test_a_rip_along_a_loop_parts_the_mesh_in_two(scene):
    # A loop round the cube's middle, then a Rip on its edges: top and bottom come apart.
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    _p, _c, first = _mesh(scene.get_stage())
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Loop Cut", "pick": f"points {first[0]} {first[1]}", "cuts": 1},
                      {"op": "Rip", "mode": "Edges", "pick": "loop_cut"}])
    points, counts, indices = _mesh(scene.get_stage())
    assert len(counts) == 10 and len(points) == 16, "the loop's 4 points copied"
    assert _pieces(counts, indices) == 2
    assert "ripped 4 edges, 4 points added" in node.get_param("readout").value


def test_a_rip_of_faces_tears_them_off_along_their_border(scene):
    node = _edit(scene, [{"op": "Rip", "mode": "Faces", "pick": "faces 0"}])
    points, counts, indices = _mesh(scene.get_stage())
    assert len(counts) == 6 and len(points) == 12
    assert _pieces(counts, indices) == 2
    assert "ripped 4 edges" in node.get_param("readout").value


def test_v_rips_the_pick(scene):
    node = _edit(scene, [{"op": "Move", "mode": "Faces", "pick": "faces 0"}])
    edit_mesh = _edit_mesh_module()
    edit_mesh._delete_pick(node, 0, "Rip")
    assert _ops(node) == ["Rip"]


def test_a_circle_puts_a_grid_patch_round(scene):
    # The cube's top, cut 3 x 3, then Circle on the top: its border points end at one radius.
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    node = scene.add("loop_cut", cube, prim_path="/cube", along="X", cuts=2)
    node = scene.add("loop_cut", node, prim_path="/cube", along="Z", cuts=2)
    sel = scene.add("select_elements", node, prim_path="/cube", group="top", method="Facing", dx=0.0, dy=1.0, dz=0.0)
    edit = scene.add("edit_mesh", sel, prim_path="/cube")
    _set_steps(edit, [{"op": "Circle", "mode": "Faces", "pick": "top"}])
    points, _c, _i = _mesh(scene.get_stage())
    top = [p for p in points if p[1] > 0.999]
    assert len(top) == 16
    radii = sorted(((p[0]) ** 2 + (p[2]) ** 2) ** 0.5 for p in top)
    assert abs(radii[-1] - 0.5) < 1e-6 and abs(radii[4] - 0.5) < 1e-6, "the 12 border points on r = 0.5"
    assert abs(radii[0] - 0.5 / 3) < 1e-6, "the 4 inner points on a third of it"
    assert "put 16 points on a circle" in edit.get_param("readout").value


def test_a_circle_is_round_on_a_turned_patch(scene):
    # A square patch has no axes of its own: the rings must follow its edges, however it is turned.
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    node = scene.add("loop_cut", cube, prim_path="/cube", along="X", cuts=2)
    node = scene.add("loop_cut", node, prim_path="/cube", along="Z", cuts=2)
    sel = scene.add("select_elements", node, prim_path="/cube", group="top", method="Facing", dx=0.0, dy=1.0, dz=0.0)
    edit = scene.add("edit_mesh", sel, prim_path="/cube")
    _set_steps(edit, [{"op": "Move", "pick": "*", "ry": 30.0}, {"op": "Circle", "mode": "Faces", "pick": "top"}])
    points, _c, _i = _mesh(scene.get_stage())
    top = [p for p in points if p[1] > 0.999]
    radii = sorted(((p[0]) ** 2 + (p[2]) ** 2) ** 0.5 for p in top)
    assert abs(radii[4] - 0.5) < 1e-6 and abs(radii[-1] - 0.5) < 1e-6


def test_a_step_on_an_empty_group_names_it_and_a_step_that_multiplies_faces_is_called_out(scene):
    """The box bot's seam: a Select whose Box missed left its group empty, and the steps on it did
    nothing with only 'nothing picked' to say so. The readout names the empty group now. A step that
    makes the mesh four times as big or more says so too, whichever step it is."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    seam = scene.add("select_elements", cube, prim_path="/cube", group="seam", method="Box",
                     px=9.0, nx=-7.0, py=9.0, ny=9.0, pz=9.0, nz=9.0)
    node = scene.add("edit_mesh", seam, prim_path="/cube", steps=[
        {"op": "Extrude", "pick": "seam", "distance": 0.1},
        {"op": "Loop Cut", "pick": "edges 0/1", "cuts": 60},
        {"op": "Move", "pick": "points 0", "ty": 0.1},
    ])
    readout = node.get_param("readout").value
    assert "0 Extrude: nothing picked: 'seam' is empty" in readout, readout
    assert "6 -> 246 faces (grew x41)" in readout, readout


def _grid_edit(scene, steps, cuts=4):
    """A flat top of a cube cut into a grid (cuts + 1 squares each way), and an Edit Mesh on it."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    node = scene.add("loop_cut", cube, prim_path="/cube", along="X", cuts=cuts)
    node = scene.add("loop_cut", node, prim_path="/cube", along="Z", cuts=cuts)
    before = _mesh(scene.get_stage())
    edit = scene.add("edit_mesh", node, prim_path="/cube")
    _set_steps(edit, steps(before[0]))
    return before, edit


def _closed_and_wound(counts, indices):
    """Every edge once each way: closed, two faces an edge, all facing the same way."""
    seen, at = [], 0
    for n in counts:
        ids = indices[at:at + n]
        seen += [(a, b) for a, b in zip(ids, ids[1:] + ids[:1])]
        at += n
    return len(seen) == len(set(seen)) and all((b, a) in set(seen) for a, b in seen)


def _row_of(points, z, x0, x1):
    return "points " + " ".join(str(k) for k, p in enumerate(points)
                                if p[1] > 0.99 and abs(p[2] - z) < 1e-6 and x0 - 1e-6 <= p[0] <= x1 + 1e-6)


def test_rip_fill_puts_a_line_in_the_middle_of_a_face_grid_and_keeps_it_all_quads(scene):
    # Three edges in a row on the top, ending inside it: two inner points open, the ends stay.
    (points, counts, _i), node = _grid_edit(scene, lambda p: [
        {"op": "Rip Fill", "mode": "Points", "pick": _row_of(p, 0.1, -0.3, 0.3), "distance": 0.04}])
    after, counts2, indices2 = _mesh(scene.get_stage())
    assert set(counts2) == {4} and _closed_and_wound(counts2, indices2) and _pieces(counts2, indices2) == 1
    assert len(counts2) == len(counts) + 4                 # two for the middle edge, one closing each end
    assert len(after) == len(points) + 4                   # each inner point: two sides and the line, for one
    top = [p for p in after if p[1] > 0.99 and abs(abs(p[0]) - 0.1) < 1e-6]
    zs = sorted({round(p[2], 4) for p in top})
    assert 0.08 in zs and 0.1 in zs and 0.12 in zs         # 0.04 wide, the new line where the edges were
    assert "opened 3 edges" in node.get_param("readout").value


def test_the_new_line_is_a_group_the_next_step_moves(scene):
    _before, _node = _grid_edit(scene, lambda p: [
        {"op": "Rip Fill", "mode": "Points", "pick": _row_of(p, 0.1, -0.3, 0.3), "distance": 0.04},
        {"op": "Move", "mode": "Points", "pick": "rip_line", "ty": -0.05}])
    after, _c, _i = _mesh(scene.get_stage())
    low = [p for p in after if 0.9 < p[1] < 0.99]
    assert len(low) == 2 and all(abs(p[2] - 0.1) < 1e-6 for p in low)


def test_rip_fill_round_faces_is_a_closed_ring(scene):
    def steps(p):
        return [{"op": "Rip Fill", "mode": "Points", "distance": 0.02,
                 "pick": "points " + " ".join(str(k) for k, q in enumerate(p) if q[1] > 0.99
                                              and max(abs(q[0]), abs(q[2])) < 0.11)}]
    (_p, counts, _i), _node = _grid_edit(scene, steps)
    _after, counts2, indices2 = _mesh(scene.get_stage())
    assert set(counts2) == {4} and _closed_and_wound(counts2, indices2)
    assert len(counts2) == len(counts) + 8                 # four edges round one square, two rows each


def test_rip_fill_never_opens_past_the_faces_beside_it(scene):
    _before, _node = _grid_edit(scene, lambda p: [
        {"op": "Rip Fill", "mode": "Points", "pick": _row_of(p, 0.1, -0.3, 0.3), "distance": 5.0}])
    after, counts, indices = _mesh(scene.get_stage())
    zs = [p[2] for p in after if p[1] > 0.99 and abs(p[0] - 0.1) < 1e-6]
    assert len(set(round(z, 5) for z in zs)) == len(zs)    # no two points of the column fall together
    assert _closed_and_wound(counts, indices)


def test_rip_fill_carries_the_uvs(scene):
    _before, _node = _grid_edit(scene, lambda p: [
        {"op": "Rip Fill", "mode": "Points", "pick": _row_of(p, 0.1, -0.3, 0.3), "distance": 0.04}])
    mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/cube"))
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    if st and st.HasValue():
        assert len(st.ComputeFlattened()) == sum(mesh.GetFaceVertexCountsAttr().Get())


def test_rip_fill_of_one_edge_inside_the_mesh_says_nothing_opened(scene):
    (_p, counts, _i), node = _grid_edit(scene, lambda p: [
        {"op": "Rip Fill", "mode": "Points", "pick": _row_of(p, 0.1, -0.1, 0.1), "distance": 0.04}])
    assert "nothing opened" in node.get_param("readout").value
    assert len(_mesh(scene.get_stage())[1]) == len(counts)


def test_fill_closes_the_hole_a_deleted_face_left(scene):
    _node = _edit(scene, [{"op": "Delete", "pick": "faces 0"}])
    points, counts, indices = _mesh(scene.get_stage())
    seen = [(a, b) for k in range(5) for a, b in zip(indices[4 * k:4 * k + 4], indices[4 * k + 1:4 * k + 4] + [indices[4 * k]])]
    rim = " ".join(str(k) for k in sorted({p for a, b in seen if (b, a) not in seen for p in (a, b)}))
    _set_steps(_node, [{"op": "Delete", "pick": "faces 0"}, {"op": "Fill", "mode": "Points", "pick": f"points {rim}"}])
    _after, counts2, indices2 = _mesh(scene.get_stage())
    assert counts2 == [4] * 6 and _closed_and_wound(counts2, indices2)
    assert "with 1 face" in _node.get_param("readout").value


def test_fill_closes_a_big_hole_with_quads(scene):
    # Nine squares taken out of the top: a hole of twelve points, closed with five quads.
    def steps(p):
        middle = "points " + " ".join(str(k) for k, q in enumerate(p) if q[1] > 0.99 and max(abs(q[0]), abs(q[2])) < 0.11)
        rim = "points " + " ".join(str(k) for k, q in enumerate(p) if q[1] > 0.99 and abs(max(abs(q[0]), abs(q[2])) - 0.3) < 1e-6)
        return [{"op": "Delete", "mode": "Points", "pick": middle}, {"op": "Fill", "mode": "Points", "pick": rim}]
    (points, counts, _i), node = _grid_edit(scene, steps)
    # The delete renumbers the points: pick the rim again on what it left.
    _set_steps(node, steps(points)[:1])
    left = _mesh(scene.get_stage())[0]
    _set_steps(node, [steps(points)[0], steps(left)[1]])
    _after, counts2, indices2 = _mesh(scene.get_stage())
    assert set(counts2) == {4} and len(counts2) == len(counts) - 9 + 5 and _closed_and_wound(counts2, indices2)


def test_fill_of_two_open_edges_makes_a_quad_between_them(scene):
    plane = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    node = scene.add("edit_mesh", plane, prim_path="/cube")
    face = _top_face(scene)
    points, counts, indices = _mesh(scene.get_stage())
    a, b, c, d = indices[4 * face:4 * face + 4]
    _set_steps(node, [{"op": "Delete", "pick": f"faces {face}"}])
    # Two opposite sides of the hole, picked as edges.
    _set_steps(node, [{"op": "Delete", "pick": f"faces {face}"},
                      {"op": "Fill", "mode": "Edges", "pick": f"edges {min(a, b)}/{max(a, b)} {min(c, d)}/{max(c, d)}"}])
    _p, counts2, indices2 = _mesh(scene.get_stage())
    assert counts2 == [4] * 6 and _closed_and_wound(counts2, indices2)


def test_fill_says_when_nothing_is_open(scene):
    node = _edit(scene, [{"op": "Fill", "mode": "Points", "pick": "points 0 1 2 3"}])
    assert "nothing open to fill" in node.get_param("readout").value
    assert len(_mesh(scene.get_stage())[1]) == 6


def test_f_fills_the_pick(scene):
    node = _edit(scene, [{"op": "Delete", "pick": "faces 0"}, {"op": "Move", "mode": "Points", "pick": "*"}])
    _edit_mesh_module().gizmo_key(node, "pick_1", "F")
    assert _ops(node) == ["Delete", "Fill"]
    _p, counts, indices = _mesh(scene.get_stage())
    assert counts == [4] * 6 and _closed_and_wound(counts, indices)


def test_fill_joins_a_torn_off_patch_to_its_hole_with_a_ring(scene):
    # The middle 3 x 3 squares torn off, shrunk, then both borders picked: one ring of 12 quads.
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    node = scene.add("loop_cut", cube, prim_path="/cube", along="X", cuts=4)
    node = scene.add("loop_cut", node, prim_path="/cube", along="Z", cuts=4)
    sel = scene.add("select_elements", node, prim_path="/cube", group="btn", method="Box", element="Faces",
                    px=0.25, nx=0.25, py=2.0, ny=-0.9, pz=0.25, nz=0.25, show=False)
    faces = len(_mesh(scene.get_stage())[1])
    edit = scene.add("edit_mesh", sel, prim_path="/cube")
    rows = [{"op": "Rip", "mode": "Faces", "pick": "btn"}, {"op": "Move", "mode": "Faces", "pick": "btn", "sx": 0.7, "sz": 0.7}]
    _set_steps(edit, rows)
    points, counts, indices = _mesh(scene.get_stage())
    assert _pieces(counts, indices) == 2
    seen, at = set(), 0
    for n in counts:
        ids = indices[at:at + n]
        seen |= set(zip(ids, ids[1:] + ids[:1]))
        at += n
    rim = sorted({p for a, b in seen if (b, a) not in seen for p in (a, b)})
    assert len(rim) == 24
    _set_steps(edit, [*rows, {"op": "Fill", "mode": "Points", "pick": "points " + " ".join(map(str, rim))}])
    _p, counts, indices = _mesh(scene.get_stage())
    assert len(counts) == faces + 12 and set(counts) == {4}
    assert _closed_and_wound(counts, indices) and _pieces(counts, indices) == 1


def test_fill_still_caps_two_holes_of_one_piece(scene):
    # A box open at both ends is one piece: F closes each end, it does not join them.
    node = _edit(scene, [{"op": "Delete", "pick": "faces 0"}])
    before = _mesh(scene.get_stage())
    opposite = next(f for f in range(5) if not set(before[2][4 * f:4 * f + 4]) & _rim(before[1], before[2]))
    _set_steps(node, [{"op": "Delete", "pick": "faces 0"}, {"op": "Delete", "pick": f"faces {opposite}"},
                      {"op": "Fill", "mode": "Points", "pick": "*"}])
    _p, counts, indices = _mesh(scene.get_stage())
    assert counts == [4] * 6 and _closed_and_wound(counts, indices)


def _rim(counts, indices):
    seen, at = set(), 0
    for n in counts:
        ids = indices[at:at + n]
        seen |= set(zip(ids, ids[1:] + ids[:1]))
        at += n
    return {p for a, b in seen if (b, a) not in seen for p in (a, b)}


def test_a_long_stack_labels_its_rows_without_nesting(scene, caplog):
    # Each header set called the labelling again from inside: 300 steps ran out of stack.
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    steps = [{"op": "Move", "mode": "Points", "pick": f"points {k % 8}", "ty": 0.001} for k in range(300)]
    node = scene.create.edit_mesh(cube, prim_path="/cube", steps=steps)
    assert "300 steps" in node.get_param("readout").value
    labels = [g.label for g in node.get_param("steps").proxy_params]
    assert labels[0] == "0  Move  points 0" and labels[299] == "299  Move  points 3"
    assert "RecursionError" not in caplog.text and "failed to run method" not in caplog.text


def test_setting_many_steps_does_not_label_every_row_for_every_value(scene, monkeypatch):
    # Filling 60 steps relabelled all of them at each value: the cost went with the square.
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    scene.create.edit_mesh(cube, prim_path="/cube")
    edit_mesh = _edit_mesh_module()
    calls = []
    label = edit_mesh._label_rows
    monkeypatch.setattr(edit_mesh, "_label_rows", lambda node: (calls.append(1), label(node))[1])
    steps = [{"op": "Move", "mode": "Points", "pick": f"points {k % 8}", "ty": 0.001} for k in range(60)]
    node = scene.create.edit_mesh(cube, prim_path="/cube", steps=steps)
    assert len(calls) < 30
    assert node.get_param("steps").proxy_params[59].label == "59  Move  points 3"
    # A person changing one row still sees its header follow.
    node.get_param("steps").get_indexed_param("pick", 5).value = "points 7"
    assert node.get_param("steps").proxy_params[5].label == "5  Move  points 7"


def test_merge_at_center_makes_the_picked_points_one(scene):
    node = _edit(scene, [])
    points, _c, indices = _mesh(scene.get_stage())
    a, b = indices[0], indices[1]
    _set_steps(node, [{"op": "Merge", "mode": "Points", "pick": f"points {a} {b}"}])
    after, counts, indices2 = _mesh(scene.get_stage())
    assert len(after) == 7 and sorted(counts) == [3, 3, 4, 4, 4, 4]      # the two faces on that edge lose a corner
    assert _closed_and_wound(counts, indices2)
    middle = (points[a] + points[b]) * 0.5
    assert any((p - middle).GetLength() < 1e-6 for p in after)
    assert "merged 2 points into 1, 2 new triangles" in node.get_param("readout").value


def test_merging_a_face_away_closes_the_mesh_over_it(scene):
    node = _edit(scene, [{"op": "Merge", "mode": "Faces", "pick": "faces 0"}])
    points, counts, indices = _mesh(scene.get_stage())
    assert len(points) == 5 and sorted(counts) == [3, 3, 3, 3, 4]        # a pyramid
    assert _closed_and_wound(counts, indices) and "1 face gone" in node.get_param("readout").value


def test_collapse_takes_each_run_of_edges_to_its_own_point(scene):
    # A loop's worth of edges across a grid row, collapsed: the row of squares is gone, all quads left.
    def steps(p):
        pairs = []
        for x in sorted({round(q[0], 4) for q in p if q[1] > 0.99}):
            col = [k for k, q in enumerate(p) if q[1] > 0.99 and abs(q[0] - x) < 1e-4 and abs(abs(q[2]) - 0.1) < 1e-4]
            pairs.append("{}/{}".format(*sorted(col)))
        return [{"op": "Merge", "mode": "Edges", "merge": "Collapse", "pick": "edges " + " ".join(pairs)}]
    (points, counts, _i), node = _grid_edit(scene, steps)
    after, counts2, indices2 = _mesh(scene.get_stage())
    assert len(after) == len(points) - 6 and len(counts2) == len(counts) - 5
    assert _closed_and_wound(counts2, indices2)
    assert "merged 12 points into 6" in node.get_param("readout").value


def test_merge_by_distance_welds_a_rip_shut(scene):
    node = _edit(scene, [{"op": "Rip", "mode": "Faces", "pick": "faces 0"},
                         {"op": "Merge", "mode": "Points", "pick": "*", "merge": "By Distance", "distance": 0.001}])
    points, counts, indices = _mesh(scene.get_stage())
    assert len(points) == 8 and counts == [4] * 6
    assert _closed_and_wound(counts, indices) and _pieces(counts, indices) == 1
    _set_steps(node, [{"op": "Merge", "mode": "Points", "pick": "*", "merge": "By Distance", "distance": 0.001}])
    assert "no two picked points within 0.001" in node.get_param("readout").value


def test_merge_keeps_creases_and_warns_of_a_bad_edge(scene):
    node = _edit(scene, [])
    _p, _c, indices = _mesh(scene.get_stage())
    a, b, c, d = indices[:4]
    _set_steps(node, [{"op": "Crease", "mode": "Points", "pick": f"points {b} {c}", "sharpness": 4.0},
                      {"op": "Merge", "mode": "Points", "pick": f"points {a} {b}"}])
    mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/cube"))
    assert list(mesh.GetCreaseSharpnessesAttr().Get()) == [4.0]          # still on the edge from the merged point
    # Opposite corners of a face: it goes, and the two halves of the cube meet in a point there.
    _set_steps(node, [{"op": "Merge", "mode": "Points", "pick": f"points {a} {c}"}])
    _p, counts, _i = _mesh(scene.get_stage())
    assert len(counts) == 5


@needs_keys
def test_m_merges_the_pick(scene):
    node = _picked_top(scene)
    node.start_gizmo()
    assert chunk_gizmo.press_key(node, "pick_0", "M") is None
    node.stop_gizmo()
    assert _ops(node) == ["Merge"]
    _p, counts, indices = _mesh(scene.get_stage())
    assert sorted(counts) == [3, 3, 3, 3, 4] and _closed_and_wound(counts, indices)
