"""Knife Cut from a script: long and closed lines, a curve prim, a plane, and the faces on one side of the cut.

The older Knife Cut tests (a drawn stroke, a bent line, animation) are in test_cuts.py.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pxr import Usd, UsdGeom, Vt

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _read(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return (np.asarray(mesh.GetPointsAttr().Get(), dtype=float), list(mesh.GetFaceVertexCountsAttr().Get()),
            list(mesh.GetFaceVertexIndicesAttr().Get()))


def _centres(points, counts, indices):
    out, start = [], 0
    for n in counts:
        out.append(points[indices[start : start + n]].mean(axis=0))
        start += n
    return np.asarray(out)


def _no_cracks(counts, indices):
    half, start = set(), 0
    for n in counts:
        face = indices[start : start + n]
        half.update(zip(face, face[1:] + face[:1]))
        start += n
    return [(a, b) for a, b in half if (b, a) not in half]


def _faces_in(stage, path):
    return sorted(UsdGeom.Subset(stage.GetPrimAtPath(path)).GetIndicesAttr().Get() or [])


def _text(points):
    return "; ".join(" ".join(f"{v:.6f}" for v in p) for p in points)


def _square_loop(half, n_side, y=0.0):
    """A closed square on the XZ grid, anticlockwise seen from above (+Y), `n_side` parts a side."""
    corners = [(half, -half), (half, half), (-half, half), (-half, -half)]
    corners = corners[::-1]  # (+Y up, X right, Z toward you): this order turns anticlockwise from above
    pts = []
    for (x0, z0), (x1, z1) in zip(corners, corners[1:] + corners[:1]):
        for t in np.linspace(0.0, 1.0, n_side, endpoint=False):
            pts.append((x0 + (x1 - x0) * t, y, z0 + (z1 - z0) * t))
    return pts + [pts[0]]


def _box(scene):
    return scene.add("rounded_box", prim_path="/box", width=2.0, height=1.0, depth=1.2, radius=0.15, segments=4,
                     divisions=12)


def _round_box(n, y, wobble):
    """A closed line round the rounded box at height y, waving up and down, `n` parts long."""
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        x, z = math.cos(a), math.sin(a)
        s = min(1.0 / max(abs(x), 1e-9), 0.6 / max(abs(z), 1e-9))
        pts.append((x * s, y + wobble * math.sin(3 * a), z * s))
    return pts + [pts[0]]


def test_a_long_closed_line_round_a_box_cuts_it_in_two(scene):
    """48 parts, each shorter than a face: no gaps at the joints, and quick (it used to ask for gigabytes)."""
    box = _box(scene)
    knife = scene.add("knife_cut", box, prim_path="/box", line=_text(_round_box(48, 0.8, 0.03)),
                      side_group="roof", side="Smaller")
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/box")
    assert _no_cracks(counts, indices) == []
    centres = _centres(points, counts, indices)
    roof = _faces_in(stage, "/box/roof")
    rest = np.setdiff1d(np.arange(len(counts)), roof)
    assert len(roof) > 100
    assert centres[roof, 1].min() > 0.76 and centres[rest, 1].max() < 0.84
    assert np.isclose(centres[roof, 1].max(), 1.0, atol=1e-3)  # the whole top came with it
    assert knife.get_param("readout").value.endswith(f"{len(roof)} faces in 'roof'")


@pytest.mark.parametrize("side, top", [("Smaller", True), ("Larger", False), ("Left", False), ("Right", True)])
def test_side_picks_the_part_by_size_or_by_the_side_of_the_line(scene, side, top):
    """The line runs with +Y on its right seen from outside (anticlockwise seen from below)."""
    box = _box(scene)
    scene.add("knife_cut", box, prim_path="/box", line=_text(_round_box(24, 0.8, 0.0)), side_group="part",
              side=side)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/box")
    part = _faces_in(stage, "/box/part")
    heights = _centres(points, counts, indices)[part, 1]
    assert len(part)
    assert (heights.min() > 0.79) if top else (heights.max() < 0.81)


def test_a_closed_loop_on_a_grid_gives_the_faces_inside_it(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=11, dimy1=11, width1=4.0, height2=4.0)
    scene.add("knife_cut", grid, prim_path="/grid", line=_text(_square_loop(0.9, 6)), side_group="door")
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/grid")
    centres = _centres(points, counts, indices)
    door = _faces_in(stage, "/grid/door")
    inside = np.flatnonzero((np.abs(centres[:, 0]) < 0.9) & (np.abs(centres[:, 2]) < 0.9))
    assert door == sorted(inside.tolist())
    starts = np.cumsum([0] + counts[:-1])
    area = 0.0
    for f in door:
        ring = points[indices[starts[f] : starts[f] + counts[f]]]
        area += 0.5 * abs(np.sum(ring[:, 2] * np.roll(ring[:, 0], -1) - ring[:, 0] * np.roll(ring[:, 2], -1)))
    # Cut exactly on the line, but for the loop's corners: each is inside a face, cut straight across it.
    assert 1.8 * 1.8 - 4 * 0.1 * 0.1 / 2 - 1e-6 <= area <= 1.8 * 1.8


def test_left_is_inside_a_loop_drawn_anticlockwise(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=11, dimy1=11, width1=4.0, height2=4.0)
    knife = scene.add("knife_cut", grid, prim_path="/grid", line=_text(_square_loop(0.9, 3)), side_group="door",
                      side="Left")
    stage = scene.get_stage()
    left = _faces_in(stage, "/grid/door")
    knife.get_param("side").value = "Smaller"
    assert _faces_in(stage, "/grid/door") == left
    knife.get_param("side").value = "Right"
    assert len(set(_faces_in(stage, "/grid/door")) & set(left)) == 0


def test_a_line_that_neither_closes_nor_reaches_an_edge_has_no_sides(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=5, dimy1=5, width1=4.0, height2=4.0)
    knife = scene.add("knife_cut", grid, prim_path="/grid", line="-0.6 0 0.3; 0.6 0 0.3", side_group="half")
    assert "no sides" in knife.get_param("readout").value
    assert _faces_in(scene.get_stage(), "/grid/half") == []
    knife.get_param("line").value = "-2.5 0 0.3; 2.5 0 0.3"  # edge to edge: two halves
    centres = _centres(*_read(scene.get_stage(), "/grid"))
    half = _faces_in(scene.get_stage(), "/grid/half")
    assert len(half) and (np.all(centres[half, 2] > 0.3) or np.all(centres[half, 2] < 0.3))


def test_a_plane_cuts_all_the_way_round(scene):
    box = _box(scene)
    knife = scene.add("knife_cut", box, prim_path="/box", cut_along="Plane", plane_point=(0.0, 0.7, 0.0),
                      plane_normal=(0.0, 1.0, 0.0), side_group="top", side="Left")
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/box")
    assert _no_cracks(counts, indices) == []
    assert np.sum(np.isclose(points[:, 1], 0.7, atol=1e-6)) >= 4 * 12  # a ring of new points at the plane
    heights = _centres(points, counts, indices)[_faces_in(stage, "/box/top"), 1]
    assert heights.min() > 0.7
    assert "faces in 'top'" in knife.get_param("readout").value
    knife.get_param("plane_normal").value = (0.0, 0.0, 0.0)
    assert knife.get_param("readout").value == "give the plane a Normal"


def test_a_curve_prim_is_the_line(scene):
    """The curve is 5 cm above the grid: its points are moved onto the mesh."""
    stage = scene.get_stage()
    curve = UsdGeom.BasisCurves.Define(stage, "/guide")
    loop = _square_loop(0.9, 6, y=0.05)[:-1]
    curve.CreatePointsAttr(Vt.Vec3fArray([tuple(p) for p in loop]))
    curve.CreateCurveVertexCountsAttr([len(loop)])
    curve.CreateTypeAttr("linear")
    curve.CreateWrapAttr("periodic")
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=11, dimy1=11, width1=4.0, height2=4.0)
    knife = scene.add("knife_cut", grid, prim_path="/grid", cut_along="Curve", curve_path="/guide",
                      side_group="door")
    points, counts, indices = _read(stage, "/grid")
    centres = _centres(points, counts, indices)
    inside = np.flatnonzero((np.abs(centres[:, 0]) < 0.9) & (np.abs(centres[:, 2]) < 0.9))
    assert _faces_in(stage, "/grid/door") == sorted(inside.tolist())
    assert np.allclose(points[:, 1], 0.0)
    knife.get_param("curve_path").value = "/nothing"
    assert "not a curve" in knife.get_param("readout").value


def test_curve_mode_without_a_curve_says_so(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    knife = scene.add("knife_cut", grid, prim_path="/grid", cut_along="Curve")
    assert knife.get_param("readout").value == "pick a curve to cut along (Curve)"
