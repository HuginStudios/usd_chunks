"""Nudge sculpts with brush strokes kept by position, so a renumbering above or an animated mesh keeps the sculpt."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from usd_chunks import chunk_undo
from usd_chunks.chunk_script import Scene
from usd_chunks.gizmo import runtime as chunk_gizmo


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _points(stage, path, time=Usd.TimeCode.Default()):
    return np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(time), dtype=float)


def _stroke(nudge, *world_points):
    """What the viewport brush does for one stroke: open the bracket, one sample per move, close it."""
    nudge.start_gizmo()
    for p in world_points:
        chunk_gizmo.apply_stroke(nudge, "sculpt", [(Gf.Vec3d(*p), 1.0, Gf.Vec3d(0, 1, 0))])
    nudge.stop_gizmo()


def _grid(scene):
    return scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=21, dimy1=21, width1=4.0, height2=4.0)


def test_a_pull_stroke_raises_the_surface_under_it_and_is_one_undo_step(scene):
    grid = _grid(scene)
    nudge = scene.add("nudge", grid, prim_path="/grid", radius=0.5, strength=1.0)
    stage = scene.get_stage()
    before = _points(stage, "/grid")
    undo = chunk_undo.UndoStack(stage)
    try:
        undo.note_input()
        _stroke(nudge, (0, 0, 0), (0.1, 0, 0), (0.2, 0, 0))
        after = _points(stage, "/grid")
        lifted = after[:, 1] - before[:, 1]
        centre = np.argmin(np.linalg.norm(before - [0.1, 0, 0], axis=1))
        far = np.argmin(np.linalg.norm(before - [1.5, 0, 1.5], axis=1))
        assert lifted[centre] > 0.05
        assert lifted[far] == pytest.approx(0.0)
        assert len(nudge.get_param("strokes").value.splitlines()) == 1
        assert nudge.get_param("readout").value == "1 stroke"

        assert undo.undo()
        assert nudge.get_param("strokes").value == ""
        assert np.allclose(_points(stage, "/grid"), before)
    finally:
        undo.close()


def test_push_lowers_and_smooth_evens_out_a_bump(scene):
    grid = _grid(scene)
    nudge = scene.add("nudge", grid, prim_path="/grid", radius=0.6, strength=1.0)
    stage = scene.get_stage()
    nudge.get_param("mode").value = "Push"
    _stroke(nudge, (0, 0, 0))
    dent = _points(stage, "/grid")[:, 1].min()
    assert dent < -0.01

    nudge.get_param("mode").value = "Smooth"
    for _ in range(3):
        _stroke(nudge, (0, 0, 0), (0.05, 0, 0))
    assert _points(stage, "/grid")[:, 1].min() > dent


def test_the_sculpt_stays_in_place_when_points_are_renumbered_above(scene):
    grid = _grid(scene)
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="faces 0-39", show=False)
    delete = scene.add("delete_elements", pick, prim_path="/grid", group="")  # nothing deleted yet
    nudge = scene.add("nudge", delete, prim_path="/grid", radius=0.6, strength=1.0)
    stage = scene.get_stage()
    _stroke(nudge, (0, 0, 0.5))
    sculpted = {tuple(np.round(p[[0, 2]], 4)): p[1] for p in _points(stage, "/grid")}

    delete.get_param("group").value = "selected"  # two rows of faces go: every point is renumbered
    after = _points(stage, "/grid")
    assert len(after) < len(sculpted)
    for p in after:
        assert p[1] == pytest.approx(sculpted[tuple(np.round(p[[0, 2]], 4))], abs=1e-6)


def test_an_animated_mesh_keeps_the_sculpt_on_its_surface_every_frame(scene):
    stage = scene.get_stage()
    rest = np.array([[x, 0.0, z] for z in np.linspace(-1, 1, 11) for x in np.linspace(-1, 1, 11)])
    faces = [[r * 11 + c, (r + 1) * 11 + c, (r + 1) * 11 + c + 1, r * 11 + c + 1] for r in range(10) for c in range(10)]
    mesh = UsdGeom.Mesh.Define(stage, "/anim")
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    stood_up = rest[:, [0, 2, 1]]  # the same sheet turned 90 degrees about X, to stand upright
    mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in rest], 1)
    mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in stood_up], 2)
    rest_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("rest", Sdf.ValueTypeNames.Point3fArray,
                                                           UsdGeom.Tokens.vertex)
    rest_primvar.Set([Gf.Vec3f(*p) for p in rest])

    nudge = scene.add("nudge", prim_path="/anim", radius=0.5, strength=1.0)
    _stroke(nudge, (0, 0, 0))
    centre = 60  # the middle point
    frame1 = _points(stage, "/anim", 1)
    frame2 = _points(stage, "/anim", 2)
    lift = frame1[centre] - rest[centre]
    assert lift[1] > 0.02 and abs(lift[0]) < 1e-6 and abs(lift[2]) < 1e-6
    # On frame 2 the sheet stands up, and so does the bump: the same height, along the new normal.
    moved = frame2[centre] - stood_up[centre]
    assert np.linalg.norm(moved) == pytest.approx(np.linalg.norm(lift), rel=1e-3)
    assert abs(moved[1]) < 1e-6


def test_remove_last_and_clear(scene):
    grid = _grid(scene)
    nudge = scene.add("nudge", grid, prim_path="/grid")
    _stroke(nudge, (0, 0, 0))
    _stroke(nudge, (1, 0, 0))
    assert len(nudge.get_param("strokes").value.splitlines()) == 2
    nudge.get_param("remove_last").click()
    assert len(nudge.get_param("strokes").value.splitlines()) == 1
    nudge.get_param("clear").click()
    assert nudge.get_param("strokes").value == ""
    assert np.allclose(_points(scene.get_stage(), "/grid")[:, 1], 0.0)


def test_no_mesh_and_no_strokes_are_not_errors(scene):
    nudge = scene.add("nudge")
    assert nudge.get_param("readout").value == "pick a mesh"
    grid = _grid(scene)
    other = scene.add("nudge", grid, prim_path="/grid")
    assert "paint on the mesh" in other.get_param("readout").value


def _big_grid(scene, width=100.0):
    """A 100-unit grid with its points 2 units apart: far bigger than Nudge's first Size."""
    return scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=51, dimy1=51, width1=width, height2=width)


def test_a_new_nudge_sizes_its_brush_to_the_mesh_so_a_stroke_shows(scene):
    """Size is in scene units, so a fixed first Size was lost between the points of a big
    mesh: on a 100-unit grid a stroke recorded dabs and moved nothing."""
    grid = _big_grid(scene)
    nudge = scene.add("nudge", grid, prim_path="/grid")
    stage = scene.get_stage()
    size = nudge.get_param("radius")
    assert size.value == pytest.approx(10.0)
    assert size.max_value >= size.value

    before = _points(stage, "/grid")
    _stroke(nudge, (0, 0, 0), (1, 0, 0), (2, 0, 0))
    assert (_points(stage, "/grid")[:, 1] - before[:, 1]).max() > 0.5


def test_the_size_follows_the_mesh_until_it_is_set_by_hand(scene):
    grid = _big_grid(scene, width=4.0)
    nudge = scene.add("nudge", grid, prim_path="/grid")
    assert nudge.get_param("radius").value == pytest.approx(0.4)

    grid.get_param("width1").value = 100.0
    grid.get_param("height2").value = 100.0
    assert nudge.get_param("radius").value == pytest.approx(10.0)

    nudge.get_param("radius").value = 3.0
    grid.get_param("width1").value = 50.0
    assert nudge.get_param("radius").value == pytest.approx(3.0)


def test_a_brush_smaller_than_the_gap_between_points_says_so(scene):
    grid = _big_grid(scene)
    nudge = scene.add("nudge", grid, prim_path="/grid", radius=0.25)
    readout = nudge.get_param("readout").value
    assert "smaller than the 2 between points" in readout, readout
