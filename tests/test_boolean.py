"""Boolean cuts, joins and intersects closed meshes, keeps whole faces whole, writes the cutter's faces as a
group and carries UVs."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom

from usd_chunks.chunk_script import Scene

pytest.importorskip("manifold3d")


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _read(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return (np.asarray(mesh.GetPointsAttr().Get(), dtype=float), list(mesh.GetFaceVertexCountsAttr().Get()),
            list(mesh.GetFaceVertexIndicesAttr().Get()))


def _volume(points, counts, indices):
    total, start = 0.0, 0
    for n in counts:
        face = indices[start : start + n]
        start += n
        for i in range(1, n - 1):
            total += np.dot(points[face[0]], np.cross(points[face[i]], points[face[i + 1]])) / 6.0
    return total


def _closed(counts, indices):
    half, start = set(), 0
    for n in counts:
        face = indices[start : start + n]
        start += n
        half.update(zip(face, face[1:] + face[:1]))
    return all((b, a) in half for a, b in half)


def _setup(scene, **params):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    post = scene.add("mesh", cube, mesh_type="cube", prim_path="/post", width=0.5, height=2.0, depth=0.5)
    lower = scene.add("transform", post, primpath_location="/post", ty=-0.5)  # pokes out top and bottom
    return scene.add("boolean", lower, prim_path="/cube", cutter="/post", **params)


def _convex_faces(points, counts, indices):
    """Every face convex, so a renderer's fan of it doesn't fold."""
    start = 0
    for n in counts:
        p = points[indices[start : start + n]]
        start += n
        normal = sum(np.cross(p[i], p[(i + 1) % n]) for i in range(n))
        for i in range(n):
            turn = np.dot(np.cross(p[i] - p[i - 1], p[(i + 1) % n] - p[i]), normal)
            if turn < -1e-9:
                return False
    return True


# Every face a quad: Difference, the cube's four sides, the hole's four walls, and the top and
# bottom each split round the hole into four; Union, the cube's sides, top and bottom (four
# each), the post's eight side pieces and its two ends; Intersect, the box where they overlap.
@pytest.mark.parametrize(("operation", "volume", "polygons", "quads"),
                         [("Difference", 0.75, 16, 16), ("Union", 1.25, 22, 22), ("Intersect", 0.25, 6, 6)])
def test_each_operation_makes_the_right_closed_solid(scene, operation, volume, polygons, quads):
    boolean = _setup(scene, operation=operation)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert sum(n >= 4 for n in counts) == polygons and counts.count(4) == quads
    assert _closed(counts, indices)
    assert _convex_faces(points, counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(volume, abs=1e-5)
    assert "from the cutter" in boolean.get_param("readout").value


def test_a_face_with_a_round_hole_is_split_into_convex_pieces(scene):
    """A face with a hole can't be one polygon. Its triangles are joined into convex pieces where
    they pair up, instead of all left as triangles (72 of them here, before)."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    tube = scene.add("mesh", cube, mesh_type="tube", prim_path="/tube", rows=2, cols=16, radius=0.25, height1=2.0,
                     caps=True)
    lower = scene.add("transform", tube, primpath_location="/tube", ty=-0.5)
    boolean = scene.add("boolean", lower, prim_path="/cube", cutter="/tube")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _closed(counts, indices)
    assert _convex_faces(points, counts, indices)
    assert counts.count(3) <= 24 and len(counts) <= 52
    assert boolean.get_param("readout").value == f"{len(counts)} faces ({counts.count(3)} triangles), 16 from the cutter"


def test_the_hole_walls_are_written_as_a_group_and_the_cutter_is_hidden(scene):
    boolean = _setup(scene)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    walls = list(UsdGeom.Subset(stage.GetPrimAtPath("/cube/cut_faces")).GetIndicesAttr().Get())
    assert len(walls) == 4  # the four sides of the hole, each one polygon
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for f in walls:
        assert counts[f] >= 4
        corners = points[indices[start[f] : start[f] + counts[f]]]
        assert np.allclose(np.abs(corners[:, [0, 2]]).max(axis=1), 0.25)  # on the post's sides
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/post")).ComputeVisibility() == UsdGeom.Tokens.invisible

    boolean.get_param("hide_cutter").value = False
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/post")).ComputeVisibility() == UsdGeom.Tokens.inherited


def test_uvs_on_the_mesh_surface_carry_across(scene):
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/box")
    corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    mesh.CreatePointsAttr(corners)
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=1.3)  # pokes out of every side
    scene.add("boolean", ball, prim_path="/box", cutter="/ball")

    _points, counts, _indices = _read(stage, "/box")
    flat = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/box")).GetPrimvar("st").ComputeFlattened())
    assert len(flat) == sum(counts)
    assert flat.min() >= -1e-6 and flat.max() <= 1 + 1e-6
    assert len(np.unique(np.round(flat, 4), axis=0)) > 4  # blended, not just copied corners


def test_uvs_come_from_the_triangle_each_point_lies_on(scene):
    """Each face's UVs are an exact function of position (the box's +Z face: u = (x+1)/2,
    v = (y+1)/2), so every corner left on that face must match. The ids manifold3d returned
    were regrouped by plane (as_original), so the UVs were blended from the wrong triangles."""
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/box")
    mesh.CreatePointsAttr([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)  # on the +Z face, 1 5 7 3: (x+1)/2, (y+1)/2
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=1.3)
    scene.add("boolean", ball, prim_path="/box", cutter="/ball")
    points, counts, indices = _read(stage, "/box")
    flat = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/box")).GetPrimvar("st").ComputeFlattened())
    corners = points[indices]
    face_of = np.repeat(np.arange(len(counts)), counts)
    on_top = np.array([np.allclose(corners[face_of == f][:, 2], 1.0, atol=1e-5) for f in range(len(counts))])
    top = on_top[face_of]  # corners of the faces lying on +Z (a side face's top corners have the side's UVs)
    assert top.sum() >= 12
    expected = (corners[top][:, :2] + 1.0) / 2.0
    assert np.allclose(flat[top], expected, atol=1e-4)


def test_an_open_mesh_is_reported_and_left_alone(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    ball = scene.add("mesh", grid, mesh_type="sphere", prim_path="/ball", radius1=0.3)
    boolean = scene.add("boolean", ball, prim_path="/grid", cutter="/ball")
    assert "isn't closed" in boolean.get_param("readout").value
    assert len(_read(scene.get_stage(), "/grid")[1]) == 16


def test_no_cutter_is_not_an_error(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    boolean = scene.add("boolean", cube, prim_path="/cube")
    assert boolean.get_param("readout").value == "pick a cutter mesh"


def test_slicing_a_slab_off_leaves_a_box_of_quads(scene):
    """Each side is cut but stays one rectangle, and the cutter's face is the new top."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    slab = scene.add("mesh", cube, mesh_type="cube", prim_path="/slab", width=2.0, height=1.0, depth=2.0)
    lift = scene.add("transform", slab, primpath_location="/slab", ty=0.7)
    boolean = scene.add("boolean", lift, prim_path="/cube", cutter="/slab")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert counts == [4] * 6
    assert _closed(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(0.7, abs=1e-5)
    assert boolean.get_param("readout").value == "6 faces (0 triangles), 1 from the cutter"


def test_loop_cut_finds_a_ring_after_a_boolean(scene):
    """A ring of quads the cut didn't reach is still quads, so Loop Cut can walk it. All
    triangles, as the Boolean used to leave, it found no ring."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube", dimx=5, dimy=5, dimz=5)
    ball = scene.add("mesh", cube, mesh_type="sphere", prim_path="/ball", radius1=0.3)
    corner = scene.add("transform", ball, primpath_location="/ball", tx=0.5, ty=1.0, tz=0.5)
    cut = scene.add("boolean", corner, prim_path="/cube", cutter="/ball")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert counts.count(4) >= 90  # of the 96 quads, only those round one corner are touched
    # An edge on the far (-X) side, running along Y.
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    edge = None
    for f, n in enumerate(counts):
        face = indices[start[f] : start[f] + n]
        if n == 4 and np.allclose(points[face][:, 0], -0.5):
            for a, b in zip(face, face[1:] + face[:1]):
                if abs(points[a][1] - points[b][1]) > 0.1:
                    edge = (min(a, b), max(a, b))
                    break
            break
    assert edge is not None
    loop = scene.add("loop_cut", cut, prim_path="/cube", edge=f"edges {edge[0]}/{edge[1]}", cuts=1)
    readout = loop.get_param("readout").value
    assert readout.endswith("new edges") and int(readout.split()[0]) >= 4
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _closed(counts, indices)


def test_a_bevel_after_a_boolean_keeps_its_width(scene):
    """The Boolean's points are 32-bit, so a point it leaves partway along an edge turns by a
    hair. Bevel took that for a corner that sharp and clamped every bevel to nothing: the
    faces it made all had no area."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube", width=0.72, height=0.72, depth=0.16)
    top = scene.add("select_elements", cube, prim_path="/cube", method="Facing", dx=0.0, dy=0.0, dz=1.0,
                    angle=10.0, group="top", show=False)
    shaft = scene.add("extrude", top, prim_path="/cube", group="top", distance=0.5, inset=0.2, top_group="shaft_top")
    flare = scene.add("extrude", shaft, prim_path="/cube", group="shaft_top", distance=0.1, inset=-0.26,
                      top_group="flare_top")
    rim = scene.add("extrude", flare, prim_path="/cube", group="flare_top", distance=0.09)
    ball = scene.add("mesh", rim, mesh_type="sphere", prim_path="/ball", radius1=0.42, dimx2=72, dimy2=36)
    place = scene.add("transform", ball, primpath_location="/ball", ty=0.36, tz=1.06)
    bowl = scene.add("boolean", place, prim_path="/cube", cutter="/ball")
    scene.add("bevel", bowl, prim_path="/cube", width=0.025, segments=3, angle=30.0)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    start, areas = 0, []
    for n in counts:
        p = points[indices[start : start + n]]
        start += n
        areas.append(np.linalg.norm(sum(np.cross(p[i], p[(i + 1) % n]) for i in range(n))) / 2)
    assert min(areas) > 1e-10
    assert _closed(counts, indices)


def test_faces_the_cut_missed_come_through_corner_for_corner(scene):
    """Untouched faces are copied as they were, starting at the same corner, rather than each
    rebuilt from its triangles (which took seconds on a big mesh)."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube", dimx=5, dimy=5, dimz=5)
    before_points, before_counts, before_indices = _read(scene.get_stage(), "/cube")
    ball = scene.add("mesh", cube, mesh_type="sphere", prim_path="/ball", radius1=0.3)
    corner = scene.add("transform", ball, primpath_location="/ball", tx=0.5, ty=1.0, tz=0.5)
    scene.add("boolean", corner, prim_path="/cube", cutter="/ball")
    points, counts, indices = _read(scene.get_stage(), "/cube")

    def outlines(points, counts, indices):
        out, start = set(), 0
        for n in counts:
            out.add(tuple(np.round(points[indices[start : start + n]], 5).reshape(-1)))
            start += n
        return out

    kept = outlines(before_points, before_counts, before_indices) & outlines(points, counts, indices)
    assert len(kept) == 96 - 3 * 3  # the ball cuts three quads on each of the three sides round its corner


def _posts(scene, *places, root="/post_"):
    """A unit cube and a 0.2-wide post through it (top to bottom) at each (x, z): one chain."""
    last = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    paths = []
    for i, (x, z, along_x) in enumerate(places):
        path = f"{root}{i}"
        size = dict(width=2.0, height=0.2, depth=0.2) if along_x else dict(width=0.2, height=2.0, depth=0.2)
        last = scene.add("mesh", last, mesh_type="cube", prim_path=path, **size)
        last = scene.add("transform", last, primpath_location=path, tx=x, tz=z, ty=0.4 if along_x else -0.5)
        paths.append(path)
    return last, paths


@pytest.mark.parametrize("cutter", ["/post_0, /post_1", "/post_*", "/posts"])
def test_several_cutters_cut_as_one_in_one_boolean(scene, cutter):
    """A list, a pattern or a group: two holes from one Boolean, the walls of both in the cut group."""
    last, paths = _posts(scene, (-0.25, 0.0, False), (0.25, 0.0, False),
                         root="/posts/post_" if cutter == "/posts" else "/post_")
    boolean = scene.add("boolean", last, prim_path="/cube", cutter=cutter)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    assert _closed(counts, indices) and _convex_faces(points, counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(1.0 - 2 * 0.04, abs=1e-5)
    walls = list(UsdGeom.Subset(stage.GetPrimAtPath("/cube/cut_faces")).GetIndicesAttr().Get())
    assert len(walls) == 8  # four per hole
    for path in paths:
        assert UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility() == UsdGeom.Tokens.invisible
    assert boolean.get_param("readout").value.endswith("8 from 2 cutters")


def test_overlapping_cutters_cut_their_union(scene):
    """An upright post and a cross bar meeting inside the cube: the overlap is taken away once."""
    last, _paths = _posts(scene, (0.0, 0.0, False), (0.0, 0.0, True))
    scene.add("boolean", last, prim_path="/cube", cutter="/post_*")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _closed(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(1.0 - (0.04 + 0.04 - 0.008), abs=1e-5)


def test_a_pattern_that_matches_the_mesh_leaves_it_out(scene):
    last, _paths = _posts(scene, (-0.25, 0.0, False), (0.25, 0.0, False))
    boolean = scene.add("boolean", last, prim_path="/cube", cutter="/*")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _volume(points, counts, indices) == pytest.approx(0.92, abs=1e-5)
    assert UsdGeom.Imageable(scene.get_stage().GetPrimAtPath("/cube")).ComputeVisibility() != UsdGeom.Tokens.invisible
    assert boolean.get_param("readout").value.endswith("from 2 cutters")

    boolean.get_param("cutter").value = "/cube"
    assert "the cutter is the mesh itself" in boolean.get_param("readout").value


def test_an_open_cutter_among_several_is_named(scene):
    last, _paths = _posts(scene, (-0.25, 0.0, False))
    grid = scene.add("mesh", last, mesh_type="grid", prim_path="/sheet")
    boolean = scene.add("boolean", grid, prim_path="/cube", cutter="/post_0, /sheet")
    assert "the cutter /sheet isn't closed" in boolean.get_param("readout").value
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _volume(points, counts, indices) == pytest.approx(1.0, abs=1e-5), "left as it was"

def _gear_outline(teeth=24, module=0.0025):
    """A spur gear's outline (involute flanks), as the 100-asset test's gear pushed with Profile Solid."""
    rp = teeth * module / 2
    rb = rp * math.cos(math.radians(20))
    ra, rf = rp + module, rp - 1.25 * module

    def inv(a):
        return math.tan(a) - a

    half = math.pi / (2 * teeth) + inv(math.acos(rb / rp))
    flank = [(rb + (ra - rb) * i / 6, half - inv(math.acos(rb / (rb + (ra - rb) * i / 6)))) for i in range(7)]
    pts = []
    for k in range(teeth):
        c = 2 * math.pi * k / teeth
        tooth = [(rf, c - half), *((r, c - a) for r, a in flank), *((r, c + a) for r, a in reversed(flank)),
                 (rf, c + half), (rf, c + math.pi / teeth)]
        pts += [(r * math.cos(t), r * math.sin(t)) for r, t in tooth]
    return ", ".join(f"{u:.6g} {v:.6g}" for u, v in pts)


def _edge_lengths(points, counts, indices):
    out, start = [], 0
    for n in counts:
        face = indices[start : start + n]
        start += n
        out += [float(np.linalg.norm(points[a] - points[b])) for a, b in zip(face, face[1:] + face[:1])]
    return np.asarray(out)


def test_a_cut_passing_a_hair_from_a_point_leaves_no_edge_of_no_length(scene):
    """The spur gear from the 100-asset test: a hub joined on, then a bore and keyway cut through it. manifold3d
    kept two points a fraction of a micron apart (or in one place) where the bore's edges passed the hub's
    points, and a Bevel below left the 56 edges there alone. They are one point now, and the faces between
    them, which had no area, are gone."""
    gear = scene.add("profile_solid", prim_path="/gear", outline=_gear_outline(), plane="XY", depth=0.015)
    gear = scene.add("transform", gear, primpath_location="/gear", rx=-90.0, ty=0.0075)
    hub = scene.add("mesh", gear, mesh_type="tube", prim_path="/hub", radius=0.017, height1=0.012, rows=2, cols=64,
                    caps=True)
    hub = scene.add("transform", hub, primpath_location="/hub", ty=0.013)
    joined = scene.add("boolean", hub, prim_path="/gear", cutter="/hub", operation="Union")
    bore = scene.add("mesh", joined, mesh_type="tube", prim_path="/bore", radius=0.008, height1=0.06, rows=2,
                     cols=48, caps=True)
    bore = scene.add("transform", bore, primpath_location="/bore", ty=-0.02)
    key = scene.add("mesh", bore, mesh_type="cube", prim_path="/key", width=0.005, height=0.06, depth=0.006)
    key = scene.add("transform", key, primpath_location="/key", ty=-0.02, tz=0.008)
    scene.add("boolean", key, prim_path="/gear", cutter="/bore, /key", operation="Difference")
    points, counts, indices = _read(scene.get_stage(), "/gear")
    assert _closed(counts, indices)
    assert _edge_lengths(points, counts, indices).min() > 1e-6
    bevel = scene.add("bevel", key, prim_path="/gear", width=0.0006, segments=1, angle=60.0)
    assert "no length" not in bevel.get_param("readout").value
    assert _closed(*_read(scene.get_stage(), "/gear")[1:])


@pytest.mark.parametrize(("operation", "says"), [("Difference", "doesn't touch the mesh, so nothing was cut"),
                                                  ("Union", "lies inside the mesh, so the Union adds nothing")])
def test_a_cutter_that_misses_is_reported_and_left_visible(scene, operation, says, caplog):
    """A Difference whose cutter is beside the mesh read '... 0 from the cutter' and hid the cutter: easy to
    miss in a long chain (the watering can's rose: a second Transform moved its cutter on from the first,
    to above the rose). Now the readout and the log say where both are, and the cutter stays visible."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    size = 0.2 if operation == "Union" else 0.5
    post = scene.add("mesh", cube, mesh_type="cube", prim_path="/post", width=size, height=size, depth=size)
    moved = scene.add("transform", post, primpath_location="/post", ty=0.2 if operation == "Union" else 2.0)
    stage = scene.get_stage()
    before = _read(stage, "/cube")[1]
    boolean = scene.add("boolean", moved, prim_path="/cube", cutter="/post", operation=operation)
    readout = boolean.get_param("readout").value
    assert says in readout and "in the mesh's space" in readout
    assert says in caplog.text
    assert _read(stage, "/cube")[1] == before
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/post")).ComputeVisibility() == UsdGeom.Tokens.inherited


def test_an_intersect_that_misses_leaves_the_mesh_as_it_was(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    post = scene.add("mesh", cube, mesh_type="cube", prim_path="/post", width=0.5, height=0.5, depth=0.5)
    moved = scene.add("transform", post, primpath_location="/post", tx=3.0)
    boolean = scene.add("boolean", moved, prim_path="/cube", cutter="/post", operation="Intersect")
    assert "Intersect would leave nothing" in boolean.get_param("readout").value
    assert len(_read(scene.get_stage(), "/cube")[1]) == 6
