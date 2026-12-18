"""Boxes makes many boxes from corners: one mesh with a group each, or a prim each, repeated and mirrored."""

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


def _box(stage, path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
        stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def _mesh(stage, path):
    m = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return (np.asarray(m.GetPointsAttr().Get(), dtype=float), list(m.GetFaceVertexCountsAttr().Get()),
            list(m.GetFaceVertexIndicesAttr().Get()))


def _closed_volume(points, counts, indices):
    edges, at, v = {}, 0, 0.0
    for c in counts:
        f = indices[at:at + c]
        q = points[f]
        for t in range(1, c - 1):
            v += float(np.dot(q[0], np.cross(q[t], q[t + 1])))
        for t in range(c):
            e = tuple(sorted((f[t], f[(t + 1) % c])))
            edges[e] = edges.get(e, 0) + 1
        at += c
    return all(n == 2 for n in edges.values()), v / 6


def test_boxes_from_corners_one_mesh_with_a_group_each(scene):
    node = scene.add("boxes", prim_path="/Cab/carcass",
                     boxes="side_l: 0 0 0 0.02 2 0.6; side_r: 1.0 0 0 0.98 2 0.6\nshelf: 0.02 1 0 0.98 1.02 0.58  # mid")
    points, counts, indices = _mesh(scene.get_stage(), "/Cab/carcass")
    closed, volume = _closed_volume(points, counts, indices)
    assert closed and volume == pytest.approx(2 * 0.02 * 2 * 0.6 + 0.96 * 0.02 * 0.58)
    groups = {s.GetPrim().GetName() for s in UsdGeom.Subset.GetAllGeomSubsets(
        UsdGeom.Imageable(scene.get_stage().GetPrimAtPath("/Cab/carcass")))}
    assert {"side_l", "side_r", "shelf"} <= groups and "3 boxes" in node.get_param("readout").value


def test_boxes_separate_and_placed(scene):
    scene.add("boxes", prim_path="/Steps", boxes="0 0 0 1 0.2 0.3; 0 0.2 0.3 1 0.4 0.6", separate=True,
              translate=(5.0, 0.0, 0.0))
    lo, hi = _box(scene.get_stage(), "/Steps/box1")
    assert np.allclose(lo, (5.0, 0.2, 0.3)) and np.allclose(hi, (6.0, 0.4, 0.6))


def test_boxes_say_what_is_wrong(scene):
    node = scene.add("boxes", prim_path="/B", boxes="0 0 0 1 1")
    assert "six numbers" in node.get_param("readout").value


def test_boxes_rows_repeat_by_a_step_and_mirror(scene):
    """Six shelves 0.3 apart; a side and its mirrored twin; a drawer column repeated and mirrored."""
    scene.add("boxes", prim_path="/Cab", separate=True, boxes=(
        "shelf: -0.48 0.3 0 0.48 0.32 0.5 * 6 step 0 0.3 0\n"
        "side: 0.48 0 0 0.5 2 0.5 mirror x\n"
        "drawer: 0.1 0.05 0.5 0.45 0.25 0.52 * 3 step 0 0.22 0 mirror x about 0"))
    stage = scene.get_stage()
    names = {p.GetName() for p in stage.GetPrimAtPath("/Cab").GetChildren()}
    assert {f"shelf{i}" for i in range(6)} <= names and {"side", "side_m"} <= names
    assert {"drawer2", "drawer2_m"} <= names and len(names) == 6 + 2 + 6
    lo, hi = _box(stage, "/Cab/shelf5")
    assert lo[1] == pytest.approx(0.3 + 5 * 0.3)
    lo, hi = _box(stage, "/Cab/side_m")
    assert lo[0] == pytest.approx(-0.5) and hi[0] == pytest.approx(-0.48)
    lo, hi = _box(stage, "/Cab/drawer1_m")
    assert lo[0] == pytest.approx(-0.45) and lo[1] == pytest.approx(0.05 + 0.22)


def test_a_repeat_without_a_step_says_so(scene):
    node = scene.add("boxes", prim_path="/B", boxes="0 0 0 1 1 1 * 3")
    assert "needs a 'step" in node.get_param("readout").value


def test_boxes_at_listed_positions_and_mirrored(scene):
    scene.add("boxes", prim_path="/Bay", separate=True, boxes=(
        "shelf: -0.48 0 0 0.48 0.02 0.5 at y 0.064 0.365 0.449 0.83\n"
        "rail: 0.3 0 0 0.32 0.02 0.5 at y 0.5 1.5 mirror x"))
    stage = scene.get_stage()
    for i, y in enumerate((0.064, 0.365, 0.449, 0.83)):
        lo, hi = _box(stage, f"/Bay/shelf{i}")
        assert lo[1] == pytest.approx(y, abs=1e-6) and hi[1] - lo[1] == pytest.approx(0.02, abs=1e-6)
    lo, hi = _box(stage, "/Bay/rail1_m")
    assert lo[1] == pytest.approx(1.5, abs=1e-6) and lo[0] == pytest.approx(-0.32, abs=1e-6)


def test_at_and_a_step_together_are_refused(scene):
    node = scene.add("boxes", prim_path="/B", boxes="0 0 0 1 1 1 * 2 step 0 1 0 at y 0 3")
    assert "either" in node.get_param("readout").value


def test_boxes_rows_list_with_repeat_and_mirror(scene):
    """The Rows list, as a script sets it: a dict per row."""
    node = scene.add("boxes", prim_path="/Cab", separate=True, rows=[
        {"name": "side", "min": (0.48, 0, 0), "max": (0.5, 2, 0.5), "mirror": "X"},
        {"name": "shelf", "min": (-0.48, 0.3, 0), "max": (0.48, 0.32, 0.5), "repeat": "Step", "count": 3,
         "step": (0, 0.4, 0)},
        {"name": "rail", "min": (-0.3, 0, 0.2), "max": (0.3, 0.02, 0.22), "repeat": "At", "at_axis": "Y",
         "at_values": "1.1 1.7"},
    ])
    stage = scene.get_stage()
    names = {p.GetName() for p in stage.GetPrimAtPath("/Cab").GetChildren()}
    assert names == {"side", "side_m", "shelf0", "shelf1", "shelf2", "rail0", "rail1"}
    lo, _ = _box(stage, "/Cab/shelf2")
    assert lo[1] == pytest.approx(0.3 + 0.8, abs=1e-6)
    lo, _ = _box(stage, "/Cab/rail1")
    assert lo[1] == pytest.approx(1.7, abs=1e-6)
    assert "7 boxes" in node.get_param("readout").value


def test_boxes_rows_and_table_add_up(scene):
    scene.add("boxes", prim_path="/B", separate=True, rows=[{"name": "a", "min": (0, 0, 0), "max": (1, 1, 1)}],
              boxes="b: 2 0 0 3 1 1")
    assert {p.GetName() for p in scene.get_stage().GetPrimAtPath("/B").GetChildren()} == {"a", "b"}
