"""Edit Mesh holds the latest mesh, not a history of it.

It kept every edit as a step and replayed them on each cook. A hand took 138 of them: 10 s to
open, 0.6 s an edit. And the history could not be used: a loop added at step 5 moved every
number the later steps picked by, and turned the hand to scrap without a word. So a new edit
now puts the ones before it into the mesh, and undo is the way back.
"""
from __future__ import annotations

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, Vt

from test_edit_mesh import (_drag, _edit, _edit_mesh_module, _mesh, _ops, _picked_top, _set_steps, needs_keys,
                            needs_point_handles)
from usd_chunks import chunk_undo
from usd_chunks.chunk_script import Scene
from usd_chunks.gizmo import runtime as chunk_gizmo

pytestmark = [needs_keys, needs_point_handles]


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _shape(scene, path="/cube"):
    points, counts, indices = _mesh(scene.get_stage(), path)
    return np.array(points).round(5).tolist(), counts, indices


def _last(node):
    """The handle on the last step's dots: its number moves on only when steps are kept."""
    return f"pick_{node.get_param('steps').size - 1}"


def _edits(scene, node):
    """What a modeller does, one edit after another: yields after each."""
    hooks = _edit_mesh_module()
    _drag(node, "E", 0.4, name=_last(node))
    yield "extrude"
    _drag(node, "E", 0.3, name=_last(node))
    yield "extrude its top"
    chunk_gizmo.press_key(node, _last(node), "2")
    _drag(node, "G", (0.0, 0.1, 0.0), name=_last(node))
    yield "move its edges"
    node.get_param("add_loop_cut").click()
    hooks.gizmo_changed(node, _last(node), "points 0")
    yield "cut a loop"
    _drag(node, "S", 1.5, name=_last(node))
    yield "scale the loop"
    chunk_gizmo.press_key(node, _last(node), "3")
    hooks.gizmo_changed(node, _last(node), "points 2")
    chunk_gizmo.press_key(node, _last(node), "X")
    yield "delete a face"


def test_the_same_edits_make_the_same_mesh_with_and_without_the_history(scene):
    shapes = {}
    for keep in (True, False):
        node = _edit(scene, [{"op": "Move", "mode": "Faces", "pick": "faces 0"}], path=f"/m{int(keep)}")
        node.get_param("keep_steps").value = keep
        shapes[keep] = [(what, _shape(scene, f"/m{int(keep)}")) for what in _edits(scene, node)]
        steps = node.get_param("steps").size
        assert (steps > 5) if keep else (steps == 1), steps
        assert bool(node.get_param("latest_mesh").value) is not keep
    assert len({str(shape) for _what, shape in shapes[False]}) == 6      # each did something
    for kept, latest in zip(shapes[True], shapes[False]):
        assert kept == latest


def test_the_last_edit_can_still_be_changed(scene):
    node = _picked_top(scene)
    _drag(node, "E", 0.4)
    _drag(node, "E", 0.3)
    assert _ops(node) == ["Extrude"]
    before = max(p[1] for p in _shape(scene)[0])
    node.get_param("steps").get_indexed_param("distance", 0).value = 0.5
    assert max(p[1] for p in _shape(scene)[0]) == pytest.approx(before + 0.2, abs=1e-5)


def test_a_new_step_starts_from_the_defaults_not_the_last_ones_values(scene):
    node = _picked_top(scene)
    _set_steps(node, [{"op": "Extrude", "pick": "faces 0", "distance": 0.3, "inset": 0.1, "end_scale": 0.5}])
    _drag(node, "E", 0.2)
    row = node.get_param("steps")
    assert [row.get_indexed_param(n, 0).value for n in ("inset", "end_scale")] == [0.0, 1.0]


def test_a_dropped_drag_leaves_the_edit_before_it_as_a_step(scene):
    node = _picked_top(scene)
    _drag(node, "E", 0.4)
    shape = _shape(scene)
    _drag(node, "E", 0.3, kept=False)
    assert _shape(scene) == shape
    assert _ops(node) == ["Extrude"] and not node.get_param("latest_mesh").value
    assert node.get_param("steps").get_indexed_param("distance", 0).value == pytest.approx(0.4)


def test_undo_takes_back_one_edit_at_a_time_and_redo_brings_it_back(scene):
    node = _picked_top(scene)
    undo = chunk_undo.UndoStack(scene.get_stage())
    try:
        seen = [_shape(scene)]
        undo.note_input()
        for _what in _edits(scene, node):
            seen.append(_shape(scene))
            undo.note_input()

        def walk(step):
            """Each shape on the way, repeats and picks (which change no shape) left out."""
            out = [_shape(scene)]
            for _ in range(60):
                if not step():
                    break
                if (shape := _shape(scene)) != out[-1]:
                    out.append(shape)
            return out

        assert walk(undo.undo) == seen[::-1]
        assert not node.get_param("latest_mesh").value
        assert walk(undo.redo) == seen
        _edit_mesh_module().gizmo_changed(node, _last(node), "points 1")
        _drag(node, "G", (0.0, 0.2, 0.0), name=_last(node))      # and work goes on from there
        assert _shape(scene) != seen[-1]
    finally:
        undo.close()


def test_undo_keeps_a_long_value_once(scene):
    node = _picked_top(scene)
    history = chunk_undo.History(scene.get_stage())
    history.listen()
    try:
        node.get_param("latest_mesh").value = "/cube 0 short"
        start = history.key()
        long = "x" * 100_000
        attr = next(a for a in _chunk_prim(scene, node).GetAttributes() if a.GetName().endswith("latest_mesh"))
        history.close()
        attr.Set(long)
        history.observe({(lid, attr.GetPrimPath()) for lid in history.layers})
        held = history.key()
        text = "".join(t or "" for change in history.changes.values() for *_k, a, b in change for t in (a, b))
        assert long not in text and len(text) < 100_000
        history.move_to(start)
        assert attr.Get() != long
        history.move_to(held)
        assert attr.Get() == long
    finally:
        history.close()


def _chunk_prim(scene, node):
    return next(p for p in scene.get_stage().TraverseAll() if p.GetTypeName() == "Chunk" and p.GetName() == node.name)


def test_a_damaged_mesh_is_told(scene):
    node = _edit(scene, [])
    before = _shape(scene)
    node.get_param("latest_mesh").value = "/cube 0 short"
    assert "can't be read" in node.get_param("readout").value and _shape(scene) == before


def test_it_saves_and_opens_with_the_mesh_and_goes_on(scene, tmp_path):
    node = _picked_top(scene)
    for _what in _edits(scene, node):
        pass
    shape, name = _shape(scene), node.name
    scene.save(str(tmp_path / "m.usda"))
    again = Scene.open(str(tmp_path / "m.usda"))
    try:
        assert _shape(again) == shape
        node = next(c for c in again.chunks_in_order() if c.name == name)
        _edit_mesh_module().gizmo_changed(node, _last(node), "points 1")
        _drag(node, "E", 0.2, name=_last(node))
        assert _shape(again) != shape and _ops(node) == ["Extrude"]
    finally:
        again.close()


def test_a_saved_history_opens_as_it_was_and_is_applied_by_the_next_edit(scene, tmp_path):
    steps = [{"op": "Extrude", "pick": "faces 0", "distance": 0.3}, {"op": "Extrude", "pick": "extruded", "distance": 0.2}]
    name = _edit(scene, steps).name
    shape = _shape(scene)
    scene.save(str(tmp_path / "m.usda"))
    again = Scene.open(str(tmp_path / "m.usda"))
    try:
        node = next(c for c in again.chunks_in_order() if c.name == name)
        assert _ops(node) == ["Extrude", "Extrude"] and _shape(again) == shape
        _drag(node, "G", (0.0, 0.0, 0.1), name="pick_1")
        assert _ops(node) == ["Move"] and len(_shape(again)[1]) == len(shape[1])
    finally:
        again.close()


def test_a_script_applies_a_batch_and_writes_the_next(scene):
    node = _edit(scene, [{"op": "Extrude", "pick": "faces 0", "distance": 0.3},
                         {"op": "Extrude", "pick": "extruded", "distance": 0.2}])
    shape = _shape(scene)
    node.get_param("apply").click()
    assert _shape(scene) == shape
    scene.set(node, steps=[{"op": "Extrude", "pick": "extruded", "distance": 0.1}])      # the group is still there
    assert len(_shape(scene)[1]) == len(shape[1]) + 4
    assert "1 step;" in node.get_param("readout").value
    scene.set(node, steps=[{"op": "Extrude", "pick": "extruded", "distance": 0.1}])      # sent again: not twice
    assert len(_shape(scene)[1]) == len(shape[1]) + 4


def test_a_list_of_steps_set_on_a_node_cooks_once(scene, monkeypatch):
    node = _edit(scene, [])
    readout = node.get_param("readout")
    seen = []
    monkeypatch.setattr(type(readout), "__setattr__", _recording(type(readout).__setattr__, readout, seen))
    scene.set(node, steps=[{"op": "Move", "pick": "faces 0", "ty": 0.1, "sx": 1.1}] * 20)
    assert len(seen) <= 2 and "20 steps" in readout.value


def _recording(setter, target, seen):
    def record(self, name, value):
        if self is target and name == "value":
            seen.append(value)
        setter(self, name, value)
    return record


def test_a_change_above_is_told_not_taken_and_start_over_takes_it(scene):
    node = _edit(scene, [{"op": "Extrude", "pick": "faces 0", "distance": 0.3}])
    node.get_param("apply").click()
    shape = _shape(scene)
    assert "changed" not in node.get_param("readout").value
    cube = next(c for c in scene.chunks_in_order() if c.name != node.name)
    scene.set(cube, mesh_type="sphere")
    assert _shape(scene) == shape
    assert "changed since" in node.get_param("readout").value
    node.get_param("start_over").click()
    assert len(_shape(scene)[1]) > 20 and not node.get_param("latest_mesh").value


def test_another_mesh_picked_is_not_written_over(scene):
    node = _edit(scene, [{"op": "Extrude", "pick": "faces 0", "distance": 0.3}])
    node.get_param("apply").click()
    other = scene.add("mesh", mesh_type="cube", prim_path="/other")
    before = _shape(scene, "/other")
    node.add_dependency(other)
    node.get_param("prim_path").value = "/other"
    assert _shape(scene, "/other") == before
    assert "/cube" in node.get_param("readout").value and "Start Over" in node.get_param("readout").value


def test_what_hangs_off_the_mesh_comes_along(tmp_path):
    file = tmp_path / "dressed.usda"
    stage = Usd.Stage.CreateNew(str(file))
    mesh = UsdGeom.Mesh.Define(stage, "/cube")
    mesh.CreatePointsAttr([(x, y, z) for y in (0, 1) for z in (0, 1) for x in (0, 1)])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
    mesh.CreateNormalsAttr([(0, 1, 0)] * 24)
    mesh.SetNormalsInterpolation("faceVarying")
    api = UsdGeom.PrimvarsAPI(mesh)
    api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(
        Vt.Vec2fArray([(i / 24, 0) for i in range(24)]))
    api.CreatePrimvar("face_id", Sdf.ValueTypeNames.IntArray, "uniform").Set(Vt.IntArray(range(6)))
    pair = api.CreatePrimvar("pair", Sdf.ValueTypeNames.FloatArray, "vertex", 2)
    pair.Set(Vt.FloatArray([float(i) for i in range(16)]))
    api.CreatePrimvar("tint", Sdf.ValueTypeNames.Float, "constant").Set(0.5)
    mesh.CreateCreaseIndicesAttr([0, 1])
    mesh.CreateCreaseLengthsAttr([2])
    mesh.CreateCreaseSharpnessesAttr([5.0])
    UsdGeom.Subset.CreateGeomSubset(mesh, "side", "face", [4])
    stage.Save()

    def values(scene):
        prim = scene.get_stage().GetPrimAtPath("/cube")
        out = {a.GetName(): str(a.Get()) for a in prim.GetAttributes() if a.HasAuthoredValue()}
        out |= {s.GetPrim().GetName(): str(s.GetIndicesAttr().Get())
                for s in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim))}
        out["pair size"] = UsdGeom.PrimvarsAPI(prim).GetPrimvar("pair").GetElementSize()
        return out

    scene = Scene(Usd.Stage.CreateInMemory(), "pytest")
    try:
        below = scene.add("sublayer", imports=[str(file)])
        node = scene.add("edit_mesh", below, prim_path="/cube")
        _set_steps(node, [{"op": "Extrude", "pick": "faces 1", "distance": 0.3}, {"op": "Delete", "pick": "faces 0"}])
        kept = values(scene)
        assert "normals" not in kept and kept["pair size"] == 2 and "primvars:st" in kept
        node.get_param("apply").click()
        applied = values(scene)
        assert applied == kept
        _set_steps(node, [])
        assert values(scene) == kept
        _set_steps(node, [{"op": "Extrude", "pick": "side", "distance": 0.1}])
        after = values(scene)
        assert "normals" not in after      # the old ones above don't show through
        n = len(after["primvars:face_id"].strip("[]").split(","))
        assert n == len(UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/cube")).GetFaceVertexCountsAttr().Get())
    finally:
        scene.close()


def test_an_animated_mesh_keeps_its_steps(tmp_path):
    file = tmp_path / "moving.usda"
    stage = Usd.Stage.CreateNew(str(file))
    mesh = UsdGeom.Mesh.Define(stage, "/m")
    for t in (1, 2):
        mesh.CreatePointsAttr().Set([(0, 0, t), (1, 0, t), (1, 1, t), (0, 1, t)], t)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    stage.Save()
    scene = Scene(Usd.Stage.CreateInMemory(), "pytest")
    try:
        node = scene.add("edit_mesh", scene.add("sublayer", imports=[str(file)]), prim_path="/m")
        _set_steps(node, [{"op": "Extrude", "pick": "faces 0", "distance": 0.3}])
        node.get_param("apply").click()
        assert _ops(node) == ["Extrude"] and not node.get_param("latest_mesh").value
        assert "animated" in node.get_param("readout").value
        points = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/m")).GetPointsAttr()
        assert len(points.GetTimeSamples()) == 2
    finally:
        scene.close()
