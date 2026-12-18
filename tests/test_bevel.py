"""Bevel rounds or chamfers edges into closed, outward-facing strips and corner patches, carrying UVs."""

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


def _read(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return (np.asarray(mesh.GetPointsAttr().Get(), dtype=float), list(mesh.GetFaceVertexCountsAttr().Get()),
            list(mesh.GetFaceVertexIndicesAttr().Get()))


def _shape(points, counts, indices):
    """(open half-edges, volume)."""
    half, start, volume = set(), 0, 0.0
    for n in counts:
        face = indices[start : start + n]
        start += n
        half.update(zip(face, face[1:] + face[:1]))
        for i in range(1, n - 1):
            volume += np.dot(points[face[0]], np.cross(points[face[i]], points[face[i + 1]])) / 6.0
    return [(a, b) for a, b in half if (b, a) not in half], volume


def _concave(points, counts, indices):
    """How many faces fold over when fanned from their first corner, as a renderer draws them.

    Measured against the face's own size, so a point lying on a straight edge (a 180 degree
    corner, whose fan triangle is flat) isn't counted for rounding noise.
    """
    bad, start = 0, 0
    for n in counts:
        p = points[indices[start : start + n]]
        start += n
        normal = sum(np.cross(p[i], p[(i + 1) % n]) for i in range(n))
        size = max(float(np.dot(normal, normal)), 1e-30)
        bad += any(np.dot(np.cross(p[i] - p[0], p[i + 1] - p[0]), normal) / size < -1e-4 for i in range(1, n - 1))
    return bad


def _cube(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    points = _read(scene.get_stage(), "/cube")[0]
    top = [i for i, p in enumerate(points) if p[1] > 0.5]
    return cube, top


def test_chamfering_one_edge_cuts_a_corner_off_the_box(scene):
    cube, top = _cube(scene)
    bevel = scene.add("bevel", cube, prim_path="/cube", group=f"edges {top[0]}/{top[1]}", width=0.1, segments=1)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    border, volume = _shape(points, counts, indices)
    assert border == []
    assert volume == pytest.approx(1.0 - 0.1 * 0.1 / 2)  # a triangular prism off one edge
    assert sorted(counts) == [4, 4, 4, 4, 4, 5, 5]  # the strip, and the two end faces gain a corner
    assert len(points) == 10
    assert list(UsdGeom.Subset(stage.GetPrimAtPath("/cube/bevel_faces")).GetIndicesAttr().Get()) == [6]
    assert bevel.get_param("readout").value == "bevelled 1 edge"


def test_rounding_every_edge_gives_strips_and_corner_patches(scene):
    cube, _top = _cube(scene)
    bevel = scene.add("bevel", cube, prim_path="/cube", width=0.1, segments=3)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    border, volume = _shape(points, counts, indices)
    assert border == []
    # Each corner patch is a fan of 9 triangles round a new middle point, so it can't fold over.
    assert len(counts) == 6 + 12 * 3 + 8 * 9
    assert len(points) == 24 + 12 * 2 * 2 + 8
    assert 1.0 - 12 * 0.005 < volume < 1.0  # rounder than a chamfer, still less than the box
    assert len(UsdGeom.Subset(stage.GetPrimAtPath("/cube/bevel_faces")).GetIndicesAttr().Get()) == 12 * 3 + 8 * 9
    assert _concave(points, counts, indices) == 0

    bevel.get_param("segments").value = 1
    points, counts, indices = _read(stage, "/cube")
    assert sorted(set(counts)) == [3, 4] and len(counts) == 26
    assert _shape(points, counts, indices)[1] < volume


def test_two_bevelled_edges_meeting_at_a_corner_stay_closed(scene):
    cube, top = _cube(scene)
    group = f"edges {top[0]}/{top[1]} {top[0]}/{top[2]} {top[1]}/{top[3]}"
    scene.add("bevel", cube, prim_path="/cube", group=group, width=0.15, segments=2)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    border, volume = _shape(points, counts, indices)
    assert border == []
    assert 0.9 < volume < 1.0
    assert _concave(points, counts, indices) == 0


def test_a_bevel_where_four_faces_meet_stays_flat_and_closed(scene):
    """A table top with a leg: where the leg meets the top, four faces share each corner point."""
    slab = scene.add("mesh", mesh_type="cube", prim_path="/top", width=1.0, height=0.1, depth=1.0, dimx=4, dimz=4)
    under = scene.add("select_elements", slab, prim_path="/top", method="Facing", dy=-1.0, show=False)
    middle = scene.add("group_edit", under, prim_path="/top", group_a="selected", operation="Shrink", group="mid",
                       show=False)
    leg = scene.add("extrude", middle, prim_path="/top", group="mid", distance=0.5)
    assert leg.get_param("readout").value == "extruded 1 face"
    scene.add("bevel", leg, prim_path="/top", width=0.02, segments=3)
    points, counts, indices = _read(scene.get_stage(), "/top")
    border, volume = _shape(points, counts, indices)
    assert border == []
    assert volume > 0
    assert _concave(points, counts, indices) == 0


def test_angle_keeps_soft_edges_whole(scene):
    sphere = scene.add("mesh", mesh_type="sphere", prim_path="/ball", dimx2=24, dimy2=24)
    bevel = scene.add("bevel", sphere, prim_path="/ball", angle=40.0)
    assert bevel.get_param("readout").value == "no edges to bevel"


def test_an_open_mesh_keeps_its_border_and_gets_no_new_holes(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="*", show=False)
    box = scene.add("extrude", pick, prim_path="/grid", distance=0.5)  # an open box: no bottom
    stage = scene.get_stage()
    scene.add("bevel", box, prim_path="/grid", width=0.05, segments=2)
    points, counts, indices = _read(stage, "/grid")
    border = _shape(points, counts, indices)[0]
    assert border  # still open at the bottom...
    assert all(abs(points[a][1]) < 1e-6 and abs(points[b][1]) < 1e-6 for a, b in border)  # ...and only there
    st = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/grid")).GetPrimvar("st").ComputeFlattened()
    assert len(st) == sum(counts)


def test_width_is_kept_smaller_than_the_edges(scene):
    cube, _top = _cube(scene)
    scene.add("bevel", cube, prim_path="/cube", width=5.0, segments=1)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    border, volume = _shape(points, counts, indices)
    assert border == [] and volume > 0


@pytest.mark.parametrize("segments", [1, 3])
def test_a_bevel_round_a_rim_runs_on_without_slivers(scene, segments):
    """A mug's rim: the bevel runs straight on through every point of the circle."""
    tube = scene.add("mesh", mesh_type="tube", prim_path="/mug", rows=3, cols=16, radius=0.4, height1=1.0, caps=True)
    top = scene.add("select_elements", tube, prim_path="/mug", method="Facing", group="top", show=False)
    lip = scene.add("inset", top, prim_path="/mug", group="top", amount=0.05, mode="Region", border_group="rim")
    hollow = scene.add("extrude", lip, prim_path="/mug", group="inset", distance=-0.8)
    bevel = scene.add("bevel", hollow, prim_path="/mug", group="rim", width=0.02, segments=segments)
    points, counts, indices = _read(scene.get_stage(), "/mug")
    border, volume = _shape(points, counts, indices)
    assert bevel.get_param("readout").value == "bevelled 32 edges"
    assert border == []
    assert volume > 0
    assert _concave(points, counts, indices) == 0
    # Two strips of `segments` faces round each of the 16 rim quads' inner and outer edges; no patches.
    assert len(UsdGeom.Subset(scene.get_stage().GetPrimAtPath("/mug/bevel_faces")).GetIndicesAttr().Get()) == 32 * segments


@pytest.mark.parametrize("segments", [1, 2, 5])
def test_a_bevel_on_a_tapered_extrude_stays_closed(scene, segments):
    """Only some edges sharp enough: corner patches were wound by summed normals and came out inside out."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    extrude = scene.add("extrude", cube, prim_path="/cube", group="faces 0-1", distance=0.032, inset=0.021)
    bevel = scene.add("bevel", extrude, prim_path="/cube", width=0.0358, segments=segments, angle=80.0)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    # Narrower than asked: the extrude's walls are shorter than Width, and the readout says so.
    assert bevel.get_param("readout").value.startswith("bevelled 6 edges; Width 0.0358 narrowed to 0.0196")
    assert _shape(points, counts, indices)[0] == []


def test_a_bevel_through_a_point_in_the_middle_of_a_straight_edge_stays_closed(scene):
    """A loop cut that stops at a tube's end caps leaves a point partway along a straight edge."""
    tube = scene.add("mesh", mesh_type="tube", prim_path="/tube", rows=4, cols=8, caps=True)
    loop = scene.add("loop_cut", tube, prim_path="/tube", edge="edges 0/1", cuts=2)
    bevel = scene.add("bevel", loop, prim_path="/tube", width=0.05, segments=1, angle=30.0)
    points, counts, indices = _read(scene.get_stage(), "/tube")
    assert "bevelled" in bevel.get_param("readout").value
    assert _shape(points, counts, indices)[0] == []
    assert all(len(set(indices[s:s + n])) == n for s, n in zip(np.cumsum([0] + counts[:-1]), counts))


def _folds(points, counts, indices):
    """Edges whose two faces face more than 120 degrees apart: the surface doubles back there."""
    normals, faces_of, start = [], {}, 0
    for f, n in enumerate(counts):
        face = indices[start : start + n]
        start += n
        p = points[face]
        normal = sum(np.cross(p[i], p[(i + 1) % n]) for i in range(n))
        normals.append(normal / max(np.linalg.norm(normal), 1e-30))
        for a, b in zip(face, face[1:] + face[:1]):
            faces_of.setdefault((min(a, b), max(a, b)), []).append(f)
    return sum(np.dot(normals[f[0]], normals[f[1]]) < -0.5 for f in faces_of.values() if len(f) == 2)


@pytest.mark.parametrize("shape", ["post", "flare"])
@pytest.mark.parametrize("segments", [3, 5])
def test_a_round_edge_running_into_inward_ones_makes_no_fold(scene, shape, segments):
    """A post's upright edge rounds down into the inward edges at its foot (and a flared top's).

    The corner patch there narrows to a point; fanned from one middle point, its faces folded.
    """
    slab = scene.add("mesh", mesh_type="cube", prim_path="/slab", width=1.0 if shape == "post" else 0.4,
                     height=1.0 if shape == "post" else 0.4, depth=0.2)
    top = scene.add("select_elements", slab, prim_path="/slab", method="Facing", dx=0.0, dy=0.0, dz=1.0,
                    angle=10.0, group="top", show=False)
    if shape == "post":
        top = scene.add("inset", top, prim_path="/slab", group="top", amount=0.3, mode="Region", inner_group="top")
    raised = scene.add("extrude", top, prim_path="/slab", group="top", distance=0.3 if shape == "post" else 0.1,
                       inset=0.0 if shape == "post" else -0.26)
    scene.add("bevel", raised, prim_path="/slab", width=0.05, segments=segments, angle=30.0)
    points, counts, indices = _read(scene.get_stage(), "/slab")
    assert _shape(points, counts, indices)[0] == []
    assert _folds(points, counts, indices) == 0
    assert _concave(points, counts, indices) == 0


def test_a_bevel_after_a_boolean_makes_no_face_that_repeats_a_point(scene):
    pytest.importorskip("manifold3d")
    cone = scene.add("mesh", mesh_type="cone", prim_path="/cone", cone_rows=5, cone_cols=11)
    ball = scene.add("mesh", cone, mesh_type="sphere", prim_path="/ball", radius1=1.0287)
    moved = scene.add("transform", ball, primpath_location="/ball", tx=-0.5217, ty=1.0867, tz=-0.4452)
    cut = scene.add("boolean", moved, prim_path="/cone", cutter="/ball")
    scene.add("bevel", cut, prim_path="/cone", width=0.0253, segments=4, angle=80.39)
    points, counts, indices = _read(scene.get_stage(), "/cone")
    starts = np.cumsum([0] + counts[:-1])
    assert all(len(set(indices[s:s + n])) == n for s, n in zip(starts, counts))
    # Closed too. (Width is clamped to fit the Boolean's thin triangles, so a few strips are a
    # fraction of a millimetre wide; folds that small aren't checked.)
    assert _shape(points, counts, indices)[0] == []


@pytest.mark.parametrize("segments", [1, 3])
def test_a_wide_bevel_on_every_edge_of_a_sphere_turns_no_face_inside_out(scene, segments):
    """Every edge of a small triangle bevelled moves its corners in from all sides: past the
    circle that fits in it, it turned inside out (a fold at each triangle round the poles)."""
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", dimx2=19, dimy2=10)
    scene.add("bevel", ball, prim_path="/ball", width=0.0755, segments=segments, angle=1.0)
    points, counts, indices = _read(scene.get_stage(), "/ball")
    assert _shape(points, counts, indices)[0] == []
    assert _folds(points, counts, indices) == 0


def _closed_and_wound(counts, indices):
    """Every edge is used by exactly two faces, once in each direction."""
    half, start = {}, 0
    for n in counts:
        face = indices[start : start + n]
        start += n
        for a, b in zip(face, face[1:] + face[:1]):
            half[(a, b)] = half.get((a, b), 0) + 1
    return all(n == 1 and half.get((b, a)) == 1 for (a, b), n in half.items())


def test_bevel_after_an_inset_touching_itself_at_a_point_leaves_no_holes(scene):
    """Found by a stress test (a sphere, Each Face Extrude, Inset, Bevel): the Inset made four faces
    on an edge where its region touched itself at a point, and the Bevel after it left 18 holes."""
    box = scene.add("mesh", mesh_type="cube", prim_path="/box", width=1.0, height=1.0, depth=1.0, dimx=3, dimy=2,
                    dimz=3)
    points, counts, indices = _read(scene.get_stage(), "/box")
    starts = np.cumsum([0] + counts[:-1])
    centres = np.array([points[indices[s:s + n]].mean(axis=0) for s, n in zip(starts, counts)])
    top = np.isclose(centres[:, 1], 1.0)
    a = int(np.flatnonzero(top & (centres[:, 0] < 0) & (centres[:, 2] < 0))[0])
    b = int(np.flatnonzero(top & (centres[:, 0] > 0) & (centres[:, 2] > 0))[0])
    pair = scene.add("select_elements", box, prim_path="/box", picked=f"faces {a} {b}", group="pair", show=False)
    inset = scene.add("inset", pair, prim_path="/box", group="pair", amount=0.1, depth=-0.1, mode="Region")
    bevel = scene.add("bevel", inset, prim_path="/box", group="", width=0.03, segments=2)
    points, counts, indices = _read(scene.get_stage(), "/box")
    assert bevel.get_param("readout").value.startswith("bevelled ")
    assert _closed_and_wound(counts, indices)


def test_points_whose_faces_are_not_one_fan_are_left_alone(scene):
    """Two cubes sharing one corner point: walking round that point reaches one cube's faces
    only, and bevelling its edges left six holes. They are left alone now, and the readout says so."""
    cube = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    a = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    b_ids = [7] + list(range(8, 15))  # the second cube's first point is the first cube's last, (1, 1, 1)
    faces = cube + [[b_ids[i] for i in f] for f in cube]
    mesh = UsdGeom.Mesh.Define(scene.get_stage(), "/pair")
    mesh.CreatePointsAttr(a + [(x + 1, y + 1, z + 1) for x, y, z in a][1:])
    mesh.CreateFaceVertexCountsAttr([4] * 12)
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    bevel = scene.add("bevel", prim_path="/pair", group="", width=0.1, segments=2)
    _points, counts, indices = _read(scene.get_stage(), "/pair")
    assert _closed_and_wound(counts, indices)
    assert bevel.get_param("readout").value == ("bevelled 18 edges; 6 edges left alone: the faces round their "
                                                "points aren't one fan (a mesh that isn't manifold)")


def test_an_edge_of_no_length_leaves_its_points_alone_not_the_whole_bevel(scene):
    """A box whose corner (1, 1, 1) is two points in one place, an edge of no length between them:
    it made the width clamp zero and the Bevel did nothing. Its edges (the three box edges there and the
    one of no length) are left alone now."""
    points = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)] + [(1, 1, 1)]
    faces = [[0, 1, 3, 2], [4, 6, 7, 8, 5], [0, 4, 5, 1], [2, 3, 8, 7, 6], [0, 2, 6, 4], [1, 5, 8, 3]]
    mesh = UsdGeom.Mesh.Define(scene.get_stage(), "/box")
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    bevel = scene.add("bevel", prim_path="/box", group="", width=0.05, segments=2)
    _points, counts, indices = _read(scene.get_stage(), "/box")
    assert _closed_and_wound(counts, indices)
    assert bevel.get_param("readout").value == ("bevelled 9 edges; 4 edges left alone: they meet an edge of no "
                                                "length (a face of no area beside them)")


def _face_normals(points, counts, indices):
    out, start = [], 0
    for n in counts:
        p = points[indices[start : start + n]]
        start += n
        normal = sum(np.cross(p[i], p[(i + 1) % n]) for i in range(n))
        out.append(normal / max(np.linalg.norm(normal), 1e-30))
    return np.asarray(out)


def test_along_y_rounds_a_box_in_plan(scene):
    """One Bevel, Along Y: the four upright edges only, so the top and bottom become one rounded
    rectangle each (sand3d's rect(w, d, r) extruded), and every new face stands upright."""
    cube, _top = _cube(scene)
    bevel = scene.add("bevel", cube, prim_path="/cube", along="Y", width=0.1, segments=4)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    border, volume = _shape(points, counts, indices)
    assert border == [] and _concave(points, counts, indices) == 0
    normals = _face_normals(points, counts, indices)
    caps = [f for f in range(len(counts)) if abs(normals[f][1]) > 0.99]
    assert sorted(counts[f] for f in caps) == [20, 20], "top and bottom: four corners of five points each"
    new = list(UsdGeom.Subset(stage.GetPrimAtPath("/cube/bevel_faces")).GetIndicesAttr().Get())
    assert len(new) == 16 and all(abs(normals[f][1]) < 1e-6 for f in new)
    # A true quarter circle of radius Width at each corner: every point of it on the circle,
    # and the volume that of the polygon through those points.
    for sx in (-1, 1):
        for sz in (-1, 1):
            centre = np.array([sx * 0.4, sz * 0.4])
            xz = points[:, [0, 2]]
            ring = xz[(xz[:, 0] * sx > 0.4 - 1e-6) & (xz[:, 1] * sz > 0.4 - 1e-6)]
            assert len(ring) == 10  # the arc's five points, top and bottom
            assert np.allclose(np.linalg.norm(ring - centre, axis=1), 0.1, atol=1e-6)  # float32 points
    corner_loss = 0.1**2 - 4 * 0.5 * 0.1**2 * np.sin(np.pi / 8)
    assert volume == pytest.approx(1.0 - 4 * corner_loss, abs=1e-6)
    assert "bevelled 4 edges" in bevel.get_param("readout").value


def test_along_narrows_a_group_to_one_direction(scene):
    """Group 'top' with Along X: the top's two edges that run along X, not the other two."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    top = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)
    scene.add("bevel", top, prim_path="/cube", group="top", along="X", width=0.1, segments=3)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    assert _shape(points, counts, indices)[0] == []
    normals = _face_normals(points, counts, indices)
    new = list(UsdGeom.Subset(stage.GetPrimAtPath("/cube/bevel_faces")).GetIndicesAttr().Get())
    assert len(new) == 6 and all(abs(normals[f][0]) < 1e-6 for f in new), "two strips, both running along X"


def test_nothing_along_the_axis_is_said(scene):
    cube, top = _cube(scene)
    across = next(f"edges {a}/{b}" for a in top for b in top if a < b and
                  abs(_read(scene.get_stage(), "/cube")[0][a][0] - _read(scene.get_stage(), "/cube")[0][b][0]) > 0.5)
    bevel = scene.add("bevel", cube, prim_path="/cube", group=across, along="Z")
    assert "no edges along Z to bevel" in bevel.get_param("readout").value


def test_a_round_can_be_wider_than_the_edge_it_rounds_is_long(scene):
    """A flat leg's end (45 wide, 26 deep) rounded front-on, Along Z: an 18 mm round across the 45 mm face,
    on the 26 mm end edges. The edges' own length doesn't bound it; it used to be cut to 45% of 26 mm."""
    leg = scene.add("mesh", mesh_type="cube", prim_path="/leg", width=0.045, height=0.44, depth=0.026)
    end = scene.add("select_elements", leg, prim_path="/leg", method="Facing", dy=-1.0, angle=10.0, group="foot",
                    show=False)
    scene.add("bevel", end, prim_path="/leg", group="foot", along="Z", width=0.018, segments=8)
    points, counts, indices = _read(scene.get_stage(), "/leg")
    assert _shape(points, counts, indices)[0] == []
    low = points[points[:, 1] < 0.018 + 1e-6]
    for side in (-1, 1):
        centre = np.array([side * (0.0225 - 0.018), 0.018])
        arc = low[np.sign(low[:, 0]) == side][:, :2]
        arc = arc[np.abs(arc[:, 0]) > 0.0225 - 0.018 - 1e-6]
        assert len(arc) >= 9 * 2  # the arc's points, front and back
        assert np.allclose(np.linalg.norm(arc - centre, axis=1), 0.018, atol=1e-6)

def _guitar_outline():
    """The acoustic guitar body from the 100-asset test: a figure-8 of half widths up its length, rounded
    three times (Chaikin), 208 points. Profile Solid fans its caps' triangles from a few outline points,
    so one point is a corner of over a hundred of them."""
    half = [(0.0, 0.0), (0.006, 0.08), (0.03, 0.15), (0.08, 0.186), (0.15, 0.196), (0.21, 0.183), (0.26, 0.15),
            (0.3, 0.123), (0.33, 0.126), (0.38, 0.142), (0.43, 0.136), (0.47, 0.108), (0.495, 0.06), (0.5, 0.0)]
    points = [(w, y) for y, w in half] + [(-w, y) for y, w in reversed(half[1:-1])]
    for _ in range(3):
        points = [q for i, a in enumerate(points) for b in [points[(i + 1) % len(points)]]
                  for q in ((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]),
                            (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))]
    return ", ".join(f"{u:.6g} {v:.6g}" for u, v in points)


@pytest.mark.parametrize("segments", [1, 3])
def test_a_point_with_a_hundred_faces_round_it_is_bevelled_without_a_hole(scene, segments):
    """Bevel walked at most 64 faces round a point and gave up on more, leaving a hole there: a Boolean below
    the guitar's body (and the sneaker's) then failed with 'the mesh isn't closed'."""
    pytest.importorskip("manifold3d")
    solid = scene.add("profile_solid", prim_path="/body", outline=_guitar_outline(), plane="XY", depth=0.1)
    _points, counts, indices = _read(scene.get_stage(), "/body")
    assert max(np.bincount(indices)) > 64
    bevel = scene.add("bevel", solid, prim_path="/body", group="front back", width=0.004, segments=segments)
    points, counts, indices = _read(scene.get_stage(), "/body")
    assert _closed_and_wound(counts, indices)
    # Narrowed, and says so: the caps' long thin triangles can't take 4 mm.
    assert bevel.get_param("readout").value.startswith("bevelled 416 edges; Width 0.004 narrowed to")
    hole = scene.add("mesh", bevel, mesh_type="tube", prim_path="/hole", radius=0.05, height1=0.3, rows=2, cols=24,
                     caps=True)
    hole = scene.add("transform", hole, primpath_location="/hole", rx=90.0, ty=0.355, tz=-0.15)
    cut = scene.add("boolean", hole, prim_path="/body", cutter="/hole")
    assert "from the cutter" in cut.get_param("readout").value


def test_a_width_too_wide_for_the_mesh_is_narrowed_and_says_so(scene, caplog):
    cube, _top = _cube(scene)
    bevel = scene.add("bevel", cube, prim_path="/cube", width=0.8, segments=2)
    readout = bevel.get_param("readout").value
    assert readout.startswith("bevelled 12 edges; Width 0.8 narrowed to 0.45")
    assert "narrowed to 0.45" in caplog.text
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _closed_and_wound(counts, indices)
