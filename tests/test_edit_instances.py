"""Edit Instances keeps hand edits on single instances of a scatter, picked and dragged in the viewport."""
from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, UsdGeom, Vt

from usd_chunks import Scene, chunk, chunk_undo, cook_cache, open_cache
from usd_chunks.gizmo import runtime as chunk_gizmo

ROCKS = "/World/rocks"


def _scatter(scene, *names):
    """40 balls scattered on a flat ground, and an Edit Instances per name after them."""
    with chunk.change_block():
        ground = scene.create.grid(prim_path="/World/ground", width1=10.0, height2=10.0, dimx1=20, dimy1=20,
                                   grid_checker=False)
        ball = scene.create.sphere(ground, prim_path="/protos/ball", radius1=0.3, dimx2=12, dimy2=8)
        last = scatter = scene.create.scatter_points(
            ball, surface_prim="/World/ground", inst_path=ROCKS, auto_spacing=False, spacing=0.8, max_count=40,
            prototypes=[{"proto_path": "/protos/ball", "proto_weight": 100.0}], seed=2, name="Sc")
        edits = []
        for name in names or ("Edit",):
            last = scene.create.edit_instances(last, prim_path=ROCKS, name=name)
            edits.append(last)
    scene.set_output(last)
    scene.cook(last)
    return (scatter, *edits)


def _instancer(scene):
    return UsdGeom.PointInstancer(scene.get_stage().GetPrimAtPath(ROCKS))


def _where(scene):
    return np.asarray(_instancer(scene).GetPositionsAttr().Get(), dtype=np.float64)


def _click(edit, point):
    edit.start_gizmo()
    chunk_gizmo.apply_stroke(edit, "pick", [(Gf.Vec3d(*map(float, point)), 1.0, None)])
    edit.stop_gizmo()


def _drag(edit, row, point):
    edit.start_gizmo()
    chunk_gizmo.apply_bindings(edit, f"move_{row}", Gf.Vec3d(*map(float, point)))
    edit.stop_gizmo()


def _handles(scene, name, row=0):
    prim = scene.get_stage().GetPrimAtPath(f"{ROCKS}_edits/{name}_{row}")
    return [h.name for h in chunk_gizmo.resolve_gizmos(prim) if h.type == "translate"] if prim else []


def _set(edit, row, **values):
    for name, value in values.items():
        edit.get_param("edits").get_indexed_param(name, row).value = value


def test_a_click_picks_the_instance_under_it_once():
    with Scene() as scene:
        _, edit = _scatter(scene)
        rocks = _where(scene)
        _click(edit, rocks[5] + [0, 0.2, 0])
        assert edit.get_param("edits").size == 1
        assert _handles(scene, "Edit") == ["move_0"]
        _click(edit, rocks[5])
        assert edit.get_param("edits").size == 1, "it has a row already"
        _click(edit, rocks[5] + [0, 30, 0])
        assert edit.get_param("edits").size == 1, "nothing stands there"


def test_a_drag_moves_that_instance_and_no_other():
    with Scene() as scene:
        _, edit = _scatter(scene)
        before = _where(scene)
        _click(edit, before[5])
        _drag(edit, 0, before[5] + [0, 1, 0])
        _drag(edit, 0, before[5] + [0.5, 1, 0])
        moved = _where(scene) - before
        assert moved[5] == pytest.approx([0.5, 1, 0], abs=1e-4)
        assert np.abs(np.delete(moved, 5, axis=0)).max() < 1e-5


def test_turn_size_and_remove_are_on_the_row():
    with Scene() as scene:
        _, edit = _scatter(scene)
        turned, scales = _instancer(scene).GetOrientationsAttr().Get(), _instancer(scene).GetScalesAttr().Get()
        _click(edit, _where(scene)[5])
        _set(edit, 0, size=2.0, turn=90.0, remove=True)
        scene.cook(edit)
        out = _instancer(scene)
        was = np.asarray(scales, dtype=np.float64) if scales else np.ones((40, 3))
        ratio = np.asarray(out.GetScalesAttr().Get(), dtype=np.float64) / was
        assert ratio[5] == pytest.approx([2, 2, 2], rel=1e-3)
        assert np.delete(ratio, 5, axis=0) == pytest.approx(1.0, rel=1e-3)
        a = Gf.Rotation(Gf.Quatd(turned[5])) if turned else Gf.Rotation(Gf.Quatd(1.0))
        between = a.GetInverse() * Gf.Rotation(Gf.Quatd(out.GetOrientationsAttr().Get()[5]))
        assert min(between.GetAngle(), 360 - between.GetAngle()) == pytest.approx(90, abs=0.5)
        assert list(out.ComputeMaskAtTime(0)).count(False) == 1 and not out.ComputeMaskAtTime(0)[5]


def test_another_seed_leaves_the_edit_waiting_for_its_place():
    with Scene() as scene:
        scatter, edit = _scatter(scene)
        before = _where(scene)
        _click(edit, before[5])
        _drag(edit, 0, before[5] + [0, 1, 0])
        scatter.get_param("seed").value = 99
        scene.cook(edit)
        assert np.abs(_where(scene)[:, 1]).max() < 1e-4, "no other instance was lifted"
        assert "1 not found" in edit.get_param("readout").value
        scatter.get_param("seed").value = 2
        scene.cook(edit)
        assert _where(scene)[5][1] == pytest.approx(1.0, abs=1e-4)


def test_two_of_them_on_one_scatter_keep_their_own_handles():
    with Scene() as scene:
        _, first, second = _scatter(scene, "First", "Second")
        before = _where(scene)
        _click(first, before[5])
        _click(second, before[9])
        assert (_handles(scene, "First"), _handles(scene, "Second")) == (["move_0"], ["move_0"])
        _drag(first, 0, before[5] + [0, 1, 0])
        _drag(second, 0, before[9] + [0, 2, 0])
        up = (_where(scene) - before)[:, 1]
        assert (up[5], up[9]) == pytest.approx((1.0, 2.0), abs=1e-4)
        assert np.count_nonzero(up > 1e-4) == 2


def test_a_hidden_instance_is_not_picked():
    with Scene() as scene:
        _, edit = _scatter(scene)
        rocks = _where(scene)
        module = edit.get_chunk_module().module
        data = module._read(edit)
        assert module.under(edit, data, rocks[5]) == 5
        data.shown[5] = False
        assert module.under(edit, data, rocks[5]) != 5


def test_undo_takes_back_a_drag_and_keeps_the_pick():
    with Scene() as scene:
        _, edit = _scatter(scene)
        history = chunk_undo.UndoStack(scene.get_stage())
        try:
            before = _where(scene)
            history.note_input()
            _click(edit, before[5])
            history.note_input()
            _drag(edit, 0, before[5] + [0, 1, 0])
            assert _where(scene)[5][1] == pytest.approx(1.0, abs=1e-4)
            history.undo()
            edit = scene.get_chunk("Edit")
            scene.cook(edit)
            assert _where(scene)[5][1] == pytest.approx(0.0, abs=1e-4)
            assert edit.get_param("edits").size == 1
        finally:
            history.close()


def test_a_reopened_network_still_has_its_handles(tmp_path, monkeypatch):
    """Opening reads results back without a cook, so nothing a cook left in memory is there."""
    monkeypatch.setenv(open_cache.ENV, "1")
    monkeypatch.setenv(cook_cache.ENV, "1")
    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cache"))
    path = str(tmp_path / "net.usda")
    with Scene.new(path=path) as scene:
        _, edit = _scatter(scene)
        before = _where(scene)
        _click(edit, before[5])
        _drag(edit, 0, before[5] + [0, 1, 0])
        scene.save()
        open_cache.wait()
    with Scene.open(path) as scene:
        edit = scene.get_chunk("Edit")
        assert _handles(scene, "Edit") == ["move_0"]
        _drag(edit, 0, before[5] + [0, 2, 0])
        assert _where(scene)[5] == pytest.approx(before[5] + [0, 2, 0], abs=1e-4)


def test_a_scatter_moved_as_a_whole_still_takes_a_drag_in_the_world():
    with Scene() as scene:
        with chunk.change_block():
            ball = scene.create.sphere(prim_path="/protos/ball", radius1=0.3, dimx2=12, dimy2=8)
            edit = scene.create.edit_instances(ball, prim_path=ROCKS, name="Edit")
        inst = UsdGeom.PointInstancer.Define(scene.get_stage(), ROCKS)
        inst.CreatePrototypesRel().SetTargets(["/protos/ball"])
        inst.CreatePositionsAttr(Vt.Vec3fArray([(0, 0, 0), (3, 0, 0)]))
        inst.CreateProtoIndicesAttr([0, 0])
        inst.AddTranslateOp().Set(Gf.Vec3d(10, 0, 0))
        inst.AddScaleOp().Set(Gf.Vec3f(2, 2, 2))
        edit.execute()
        _click(edit, (16, 0, 0))
        assert edit.get_param("edits").size == 1
        _drag(edit, 0, (16, 4, 0))
        assert _where(scene)[1] == pytest.approx([3, 2, 0], abs=1e-4), "4 in the world is 2 in a scatter scaled by 2"
