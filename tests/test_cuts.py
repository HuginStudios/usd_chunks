"""Knife Cut and Loop Cut split faces without cracks, carry UVs, follow animation, and keep a Nudge in place."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks.chunk_script import Scene
from usd_chunks.gizmo import runtime as chunk_gizmo


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _read(stage, path, time=Usd.TimeCode.Default()):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return (np.asarray(mesh.GetPointsAttr().Get(time), dtype=float), list(mesh.GetFaceVertexCountsAttr().Get()),
            list(mesh.GetFaceVertexIndicesAttr().Get()))


def _faces(counts, indices):
    out, start = [], 0
    for n in counts:
        out.append(indices[start : start + n])
        start += n
    return out


def _no_cracks(counts, indices):
    """Every half-edge inside the mesh has a twin: no T-junctions, no open seams that weren't there."""
    half = set()
    for face in _faces(counts, indices):
        half.update(zip(face, face[1:] + face[:1]))
    border = [(a, b) for a, b in half if (b, a) not in half]
    return border


def _group(stage, path):
    """An edge group, as (n, 2) point pairs."""
    mesh_path, _, name = path.rpartition("/")
    return np.asarray(stage.GetPrimAtPath(mesh_path).GetAttribute(f"modelling:edges:{name}").Get()).reshape(-1, 2)


def _grid(scene, n=4, size=3.0):
    return scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=n, dimy1=n, width1=size, height2=size)


def _brush(node, gizmo, *world_points):
    node.start_gizmo()
    for p in world_points:
        chunk_gizmo.apply_stroke(node, gizmo, [(Gf.Vec3d(*p), 1.0, Gf.Vec3d(0, 1, 0))])
    node.stop_gizmo()


# -- Knife Cut ---------------------------------------------------------------------------


def test_a_knife_line_splits_the_faces_under_it(scene):
    grid = _grid(scene)
    knife = scene.add("knife_cut", grid, prim_path="/grid", line="-1.4 0 0.2; 1.4 0 0.2")
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/grid")
    assert len(counts) == 12
    assert len(points) == 20
    assert len(_no_cracks(counts, indices)) == 4 * 3 + 2  # only the outer border (12 edges, 2 of them split)
    new = points[16:]
    assert np.allclose(new[:, 2], 0.2)
    assert len(_group(stage, "/grid/cut_edges")) == 3
    assert knife.get_param("readout").value == "cut 3 faces"
    st = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/grid")).GetPrimvar("st").ComputeFlattened()
    assert len(st) == sum(counts)


def test_a_knife_across_a_box_cuts_the_top_only_unless_cut_through(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    knife = scene.add("knife_cut", cube, prim_path="/cube", line="-0.6 1 0; 0.6 1 0")
    stage = scene.get_stage()
    _points, counts, indices = _read(stage, "/cube")
    assert sorted(counts) == [4, 4, 4, 4, 4, 5, 5]  # top in two; the sides it ends on gain a point
    assert _no_cracks(counts, indices) == []

    knife.get_param("through").value = True  # all the way round: top, bottom and both sides
    _points, counts, indices = _read(stage, "/cube")
    assert counts == [4] * 10
    assert _no_cracks(counts, indices) == []


def test_drawing_a_stroke_writes_the_line_once(scene):
    grid = _grid(scene)
    knife = scene.add("knife_cut", grid, prim_path="/grid")
    assert "draw a line" in knife.get_param("readout").value
    _brush(knife, "knife", *[(x, 0.0, 0.2) for x in np.linspace(-1.4, 1.4, 12)])
    line = knife.get_param("line").value
    assert len(line.splitlines()) == 1
    assert len(line.split(";")) == 2  # a straight stroke is kept as its two ends
    assert len(_read(scene.get_stage(), "/grid")[1]) == 12


def test_a_bent_line_cuts_along_both_parts(scene):
    grid = _grid(scene, n=6, size=5.0)
    scene.add("knife_cut", grid, prim_path="/grid", line="-2.4 0 0.1; 0.1 0 0.1; 0.1 0 2.4")
    points, counts, indices = _read(scene.get_stage(), "/grid")
    assert len(counts) > 25
    border = _no_cracks(counts, indices)
    assert all(abs(abs(points[a][0]) - 2.5) < 1e-6 or abs(abs(points[a][2]) - 2.5) < 1e-6 for a, _b in border)


def test_a_knife_above_a_nudge_keeps_the_sculpt_in_place(scene):
    grid = _grid(scene, n=11, size=4.0)
    knife = scene.add("knife_cut", grid, prim_path="/grid")
    nudge = scene.add("nudge", knife, prim_path="/grid", radius=1.0, strength=1.0)
    stage = scene.get_stage()
    _brush(nudge, "sculpt", (0.0, 0.0, 0.0), (0.2, 0.0, 0.0))
    sculpted = {tuple(np.round(p[[0, 2]], 4)): p[1] for p in _read(stage, "/grid")[0]}

    knife.get_param("line").value = "-1.9 0 0.13; 1.9 0 0.13"  # new points, renumbered faces
    points = _read(stage, "/grid")[0]
    assert len(points) > len(sculpted)
    for p in points:
        key = tuple(np.round(p[[0, 2]], 4))
        if key in sculpted:
            assert p[1] == pytest.approx(sculpted[key], abs=1e-6)
    cut = points[np.isclose(points[:, 2], 0.13)]
    assert (cut[np.abs(cut[:, 0]) < 0.5][:, 1] > 0.01).all()  # the new points under the brush follow it


def test_an_animated_mesh_is_cut_the_same_on_every_frame(scene):
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/anim")
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1])
    square = [Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 0, 1), Gf.Vec3f(0, 0, 1)]
    for frame in (1, 2):
        mesh.GetPointsAttr().Set([p * frame for p in square], frame)
    scene.add("knife_cut", prim_path="/anim", line="0.5 0 -0.1; 0.5 0 1.1")
    for frame in (1, 2):
        points, counts, _indices = _read(stage, "/anim", frame)
        assert counts == [4, 4]
        assert np.allclose(sorted(points[4:, 0]), [0.5 * frame, 0.5 * frame])


# -- Loop Cut ----------------------------------------------------------------------------


def test_a_loop_cut_runs_all_round_a_cube(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    top = [i for i, p in enumerate(points) if p[1] > 0.5]
    loop = scene.add("loop_cut", cube, prim_path="/cube", edge=f"edges {top[0]}/{top[1]}")
    points, counts, indices = _read(stage, "/cube")
    assert counts == [4] * 10
    assert len(points) == 12
    assert _no_cracks(counts, indices) == []
    assert len(_group(stage, "/cube/loop_edges")) == 4
    assert loop.get_param("readout").value == "4 new edges, 6 -> 10 faces"

    loop.get_param("cuts").value = 3
    points, counts, indices = _read(stage, "/cube")
    assert len(counts) == 6 + 12 and len(points) == 8 + 12
    assert _no_cracks(counts, indices) == []


def test_a_loop_cut_stops_at_the_border_and_slides_with_position(scene):
    grid = _grid(scene)  # 3 x 3 quads, points 4 apart along x
    scene.add("loop_cut", grid, prim_path="/grid", edge="edges 0/1", position=0.25)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/grid")
    assert len(counts) == 12 and len(points) == 20
    new = points[16:]
    first, second = points[0], points[1]
    expected = first + (second - first) * 0.25
    assert any(np.allclose(p, expected) for p in new)
    assert len(set(np.round(np.dot(new - first, second - first), 6))) == 1  # one straight loop across


def test_a_ring_stops_at_a_face_that_isnt_a_quad_and_gives_it_the_point(scene):
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/strip")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 1), (3, 0, 0.5)])
    mesh.CreateFaceVertexCountsAttr([4, 4, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 3, 4, 1, 1, 4, 5, 2, 2, 5, 6])
    scene.add("loop_cut", prim_path="/strip", edge="edges 0/3")
    points, counts, indices = _read(stage, "/strip")
    assert counts == [4, 4, 4, 4, 4]  # each quad in two; the triangle gains the new point
    half = {(a, b) for f in _faces(counts, indices) for a, b in zip(f, f[1:] + f[:1])}
    assert all((b, a) in half for a, b in half if a >= 7 and b >= 7)


def test_clicking_near_an_edge_picks_it(scene):
    grid = _grid(scene)
    loop = scene.add("loop_cut", grid, prim_path="/grid")
    assert "pick an edge" in loop.get_param("readout").value
    _brush(loop, "pick", (-1.0, 0.0, -1.45))
    assert loop.get_param("edge").value.startswith("edges ")
    assert len(_read(scene.get_stage(), "/grid")[1]) == 12


def test_an_edge_group_follows_its_edge_when_the_edge_is_cut_in_two(scene):
    grid = _grid(scene)
    points = _read(scene.get_stage(), "/grid")[0]
    a = int(np.argmin(np.linalg.norm(points - [-0.5, 0, -0.5], axis=1)))
    b = int(np.argmin(np.linalg.norm(points - [-0.5, 0, 0.5], axis=1)))
    pick = scene.add("select_elements", grid, prim_path="/grid", element="Edges", group="rail",
                     picked=f"edges {a}/{b}", show=False)
    scene.add("knife_cut", pick, prim_path="/grid", line="-1.4 0 0.2; 1.4 0 0.2")
    rail = _group(scene.get_stage(), "/grid/rail")
    assert len(rail) == 2  # both halves
    assert {a, b} <= set(rail.reshape(-1).tolist())


def test_position_is_measured_from_the_lower_numbered_point_whichever_way_the_face_winds(scene):
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/strip")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 1)])
    mesh.CreateFaceVertexCountsAttr([4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 4, 3, 1, 2, 5, 4])  # the border edge runs 3 -> 0
    scene.add("loop_cut", prim_path="/strip", edge="edges 0/3", position=0.25)
    points = _read(stage, "/strip")[0]
    assert any(np.allclose(p, (0, 0, 0.25)) for p in points[6:])
    assert any(np.allclose(p, (2, 0, 0.25)) for p in points[6:])  # the same side all along the ring


def test_a_knife_a_hair_away_from_a_point_cuts_through_the_point_not_beside_it(scene):
    """A line a millionth off a point made a sliver face there, and a value saved as a 32-bit
    float could flip which: the same network cooked differently after reopening."""
    grid = _grid(scene)
    scene.add("knife_cut", grid, prim_path="/grid", line="-1.4 0 -0.499999; 1.4 0 -0.499999")  # beside a row
    points = _read(scene.get_stage(), "/grid")[0]
    gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2) + np.eye(len(points)) * 10
    assert gaps.min() > 1e-3


def _tapered_strip(stage):
    """Two quads whose cross edges are 1, 2 and 3 long, all running up from z = 0."""
    mesh = UsdGeom.Mesh.Define(stage, "/strip")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (1, 0, 2), (2, 0, 3)])
    mesh.CreateFaceVertexCountsAttr([4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 3, 4, 1, 1, 4, 5, 2])


def _new_points(stage):
    return sorted(map(tuple, np.round(_read(stage, "/strip")[0][6:], 4).tolist()))


@pytest.mark.parametrize(("params", "expected"), [
    # Offset: the same distance up every edge, however long.
    (dict(offset=0.25), [(0, 0, 0.25), (1, 0, 0.25), (2, 0, 0.25)]),
    (dict(offset=0.25, cuts=2), [(0, 0, 0.25), (0, 0, 0.5), (1, 0, 0.25), (1, 0, 0.5), (2, 0, 0.25), (2, 0, 0.5)]),
    # Mirrored: the same from the far end too.
    (dict(offset=0.25, mirrored=True), [(0, 0, 0.25), (0, 0, 0.75), (1, 0, 0.25), (1, 0, 1.75), (2, 0, 0.25),
                                        (2, 0, 2.75)]),
    (dict(position=0.2, mirrored=True), [(0, 0, 0.2), (0, 0, 0.8), (1, 0, 0.4), (1, 0, 1.6), (2, 0, 0.6),
                                         (2, 0, 2.4)]),
    # Flip: measured from the edge's other point.
    (dict(position=0.25, flip=True), [(0, 0, 0.75), (1, 0, 1.5), (2, 0, 2.25)]),
    (dict(offset=0.25, flip=True), [(0, 0, 0.75), (1, 0, 1.75), (2, 0, 2.75)]),
])
def test_offset_mirrored_and_flip_place_loops_by_distance_and_from_either_end(scene, params, expected):
    _tapered_strip(scene.get_stage())
    scene.add("loop_cut", prim_path="/strip", edge="edges 0/3", **params)
    # Row by row: pytest.approx takes no nested lists (pytest 9 raises TypeError).
    np.testing.assert_allclose(_new_points(scene.get_stage()), expected, atol=1e-6)
    counts, indices = _read(scene.get_stage(), "/strip")[1:]
    assert len(counts) == 2 * (len(expected) // 3 + 1)


def test_an_offset_longer_than_an_edge_closes_the_loops_up_on_it(scene):
    """On the short edge, two Mirrored loops 0.8 in can't fit: they sit a third of the way in
    from each end, still in order, so no face folds."""
    _tapered_strip(scene.get_stage())
    scene.add("loop_cut", prim_path="/strip", edge="edges 0/3", offset=0.8, mirrored=True)
    new = _new_points(scene.get_stage())
    on_short = [p[2] for p in new if p[0] == 0]
    assert on_short == pytest.approx([1 / 3, 2 / 3], abs=1e-4)
    on_long = [p[2] for p in new if p[0] == 2]
    assert on_long == pytest.approx([0.8, 2.2])


# -- Loop Cut, Along -----------------------------------------------------------------------

def test_along_z_cuts_round_a_box_with_no_edge_picked(scene):
    """Support loops near the front and back faces, by direction alone: no point numbers."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    loop = scene.add("loop_cut", cube, prim_path="/cube", along="Z", offset=0.1, mirrored=True)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    assert _no_cracks(counts, indices) == []
    new = points[8:]
    assert len(new) == 8 and np.allclose(np.sort(np.abs(new[:, 2])), 0.4)
    assert len(_group(stage, "/cube/loop_edges")) == 8  # four edges round each loop
    assert loop.get_param("readout").value == "8 new edges, 6 -> 14 faces"


def test_along_measures_from_the_low_end_whatever_the_point_numbers(scene):
    """The same strip twice, numbered from the bottom and from the top: Along Z, Offset 0.25 lands
    0.25 up from z = 0 on both, where the picked edge would follow the numbering."""
    stage = scene.get_stage()
    _tapered_strip(stage)
    flipped = UsdGeom.Mesh.Define(stage, "/strip_down")
    flipped.CreatePointsAttr([(0, 0, 1), (1, 0, 2), (2, 0, 3), (0, 0, 0), (1, 0, 0), (2, 0, 0)])
    flipped.CreateFaceVertexCountsAttr([4, 4])
    flipped.CreateFaceVertexIndicesAttr([3, 0, 1, 4, 4, 1, 2, 5])
    scene.add("loop_cut", prim_path="/strip", along="Z", offset=0.25)
    scene.add("loop_cut", prim_path="/strip_down", along="Z", offset=0.25)
    for path in ("/strip", "/strip_down"):
        new = _read(stage, path)[0][6:]
        assert np.allclose(np.sort(new[:, 2]), 0.25), path


def test_along_round_a_divided_bar_follows_its_whole_outline(scene):
    """A flat bar divided along its width and length: its outline is many edges along Z, in one ring.
    Along Z puts one loop each side right round it, every new point the Offset in from the face -
    the stool leg's support loops."""
    bar = scene.add("mesh", mesh_type="cube", prim_path="/bar", width=0.04, height=0.44, depth=0.023, dimx=5,
                    dimy=4)
    before = len(_read(scene.get_stage(), "/bar")[0])
    scene.add("loop_cut", bar, prim_path="/bar", along="Z", offset=0.004, mirrored=True)
    points, counts, indices = _read(scene.get_stage(), "/bar")
    assert _no_cracks(counts, indices) == []
    new = points[before:]
    assert len(new) == 2 * 2 * (4 + 3)  # two loops, each a point on every outline edge along Z (2 x (4 + 3))
    assert np.allclose(np.abs(new[:, 2]), 0.0115 - 0.004, atol=1e-6)


def test_along_keeps_only_the_picked_edges_that_way_and_says_when_none_do(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    points = _read(scene.get_stage(), "/cube")[0]
    a, b = next((i, j) for i in range(8) for j in range(i + 1, 8)
                if abs(points[i][0] - points[j][0]) > 0.5 and np.allclose(points[i][1:], points[j][1:]))
    loop = scene.add("loop_cut", cube, prim_path="/cube", edge=f"edges {a}/{b}", along="Z")
    # The pick is kept: no slice of the whole cube in its place.
    assert "no picked edge runs along Z" in loop.get_param("readout").value
    assert len(_read(scene.get_stage(), "/cube")[0]) == 8
