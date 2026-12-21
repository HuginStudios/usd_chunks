"""Creases: Edit Mesh's Crease step marks edges, the steps after it and other mesh chunks carry
them, and Subdivide with Smooth keeps them sharp by OpenSubdiv's semi-sharp rules."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _set_steps(node, steps):
    rows = node.get_param("steps")
    rows.size = len(steps)
    for i, step in enumerate(steps):
        for name, value in step.items():
            rows.get_indexed_param(name, i).value = value


def _mesh(stage, path="/cube"):
    return UsdGeom.Mesh(stage.GetPrimAtPath(path))


def _creases(stage, path="/cube"):
    """{(low point, high point): sharpness} from the mesh's crease attributes."""
    m = _mesh(stage, path)
    idx = list(m.GetCreaseIndicesAttr().Get() or [])
    lengths = list(m.GetCreaseLengthsAttr().Get() or [])
    sharp = list(m.GetCreaseSharpnessesAttr().Get() or [])
    out, at = {}, 0
    for n, s in zip(lengths, sharp):
        run = idx[at:at + n]
        at += n
        for a, b in zip(run, run[1:]):
            out[(min(a, b), max(a, b))] = s
    return out


def _points(stage, path="/cube"):
    return np.asarray(_mesh(stage, path).GetPointsAttr().Get(), dtype=float)


def _top_face_pick(stage):
    """'faces N' for the cube's top face."""
    m = _mesh(stage)
    pts = _points(stage)
    counts, idx = list(m.GetFaceVertexCountsAttr().Get()), list(m.GetFaceVertexIndicesAttr().Get())
    at = 0
    for f, n in enumerate(counts):
        if all(pts[i][1] > pts[:, 1].max() - 1e-6 for i in idx[at:at + n]):
            return f"faces {f}"
        at += n
    raise AssertionError("no top face")


def _creased_cube(scene, steps_after=(), sharpness=10.0):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Crease", "mode": "Faces", "pick": _top_face_pick(stage), "sharpness": sharpness},
                      *steps_after])
    return node


def test_crease_marks_the_border_of_picked_faces(scene):
    node = _creased_cube(scene)
    stage = scene.get_stage()
    creases = _creases(stage)
    pts = _points(stage)
    top = pts[:, 1].max()
    assert len(creases) == 4 and set(creases.values()) == {10.0}
    assert all(pts[a][1] == top and pts[b][1] == top for a, b in creases)
    assert "creased 4 edges at 10" in node.get_param("readout").value


def test_auto_mode_creases_a_face_groups_border_not_its_inside_edges(scene):
    """A 3 x 3 cap picked by its group, in Auto mode: the 12 edges round it, not the 12 inside,
    so after Circle and Subdivide the rim is a smooth curve, not the 12-sided cage."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    m = scene.add("loop_cut", cube, prim_path="/cube", along="X", cuts=2)
    m = scene.add("loop_cut", m, prim_path="/cube", along="Z", cuts=2)
    m = scene.add("select_elements", m, prim_path="/cube", group="cap", method="Facing", dx=0.0, dy=1.0, dz=0.0)
    node = scene.add("edit_mesh", m, prim_path="/cube")
    _set_steps(node, [{"op": "Circle", "pick": "cap"}, {"op": "Crease", "pick": "cap", "sharpness": 3.0}])
    stage = scene.get_stage()
    creases = _creases(stage)
    pts = _points(stage)
    centre = pts[pts[:, 1] > pts[:, 1].max() - 1e-6][:, [0, 2]].mean(axis=0)
    radius = {round(float(np.hypot(*(pts[a][[0, 2]] - centre))), 6) for e in creases for a in e}
    assert len(creases) == 12 and len(radius) == 1
    assert "creased 12 edges at 3" in node.get_param("readout").value
    smooth = scene.add("subdivide", node, prim_path="/cube", levels=3, smooth=True, method="Bake")
    scene.cook(smooth)
    pts = _points(stage)
    rim = pts[pts[:, 1] > pts[:, 1].max() - 1e-6][:, [0, 2]] - centre
    r = np.sort(np.hypot(rim[:, 0], rim[:, 1]))[-48:]
    assert r.max() - r.min() < 0.01 * r.max()   # round: the 12-gon cage was 3.4 % out


def test_sharpness_0_takes_a_crease_off(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    pick = _top_face_pick(stage)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Crease", "mode": "Faces", "pick": pick, "sharpness": 10.0},
                      {"op": "Crease", "mode": "Faces", "pick": pick, "sharpness": 0.0}])
    assert _creases(stage) == {}
    assert "uncreased 4 edges" in node.get_param("readout").value


def test_a_loop_cut_across_a_creased_edge_leaves_both_halves_creased(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    pts = _points(stage)
    top = pts[:, 1].max()
    on_top = [i for i, p in enumerate(pts) if p[1] == top]
    # A top edge along X (its two points share z): the loop across it goes over the top and
    # splits two creased edges.
    a, b = next((i, j) for i in on_top for j in on_top if i < j and abs(pts[i][2] - pts[j][2]) < 1e-9)
    node = scene.add("edit_mesh", cube, prim_path="/cube")
    _set_steps(node, [{"op": "Crease", "mode": "Faces", "pick": _top_face_pick(stage), "sharpness": 10.0},
                      {"op": "Loop Cut", "mode": "Points", "pick": f"points {a} {b}", "cuts": 1, "position": 0.5}])
    creases = _creases(stage)
    assert len(_mesh(stage).GetFaceVertexCountsAttr().Get()) == 10   # the cut went round: 4 faces split
    assert len(creases) == 6 and set(creases.values()) == {10.0}


def test_a_move_after_a_crease_keeps_it(scene):
    _creased_cube(scene, [{"op": "Move", "pick": "*", "ty": 0.25}])
    assert len(_creases(scene.get_stage())) == 4


def test_subdivide_keeps_a_sharpness_10_rim_on_the_top(scene):
    node = _creased_cube(scene)
    before = _points(scene.get_stage())
    scene.add("subdivide", node, prim_path="/cube", levels=2, smooth=True, method="Bake")
    pts = _points(scene.get_stage())
    assert abs(pts[:, 1].max() - before[:, 1].max()) < 1e-9   # the top stays flat out to its rim
    assert pts[:, 1].min() > before[:, 1].min() + 0.01         # the bottom still rounds off


def test_subdivide_rounds_the_rim_more_as_the_sharpness_falls(scene):
    tops = []
    for sharpness in (10.0, 1.0, 0.5):
        s = Scene(Usd.Stage.CreateInMemory(), "pytest")
        try:
            cube = s.add("mesh", mesh_type="cube", prim_path="/cube")
            node = s.add("edit_mesh", cube, prim_path="/cube")
            _set_steps(node, [{"op": "Crease", "mode": "Faces", "pick": _top_face_pick(s.get_stage()),
                               "sharpness": sharpness}])
            s.add("subdivide", node, prim_path="/cube", levels=2, smooth=True, method="Bake")
            pts = _points(s.get_stage())
            # How far the rim's corner came in: the top's widest x at its own height.
            tops.append(pts[pts[:, 1] > pts[:, 1].max() - 1e-6][:, 0].max())
        finally:
            s.close()
    assert tops[0] > tops[1] > tops[2]


def test_subdivide_leaves_the_rest_of_the_sharpness(scene):
    node = _creased_cube(scene, sharpness=3.0)
    scene.add("subdivide", node, prim_path="/cube", levels=2, smooth=True, method="Bake")
    creases = _creases(scene.get_stage())
    assert len(creases) == 16 and set(creases.values()) == {1.0}   # 4 edges, each in 4 pieces, 3 - 2 left
