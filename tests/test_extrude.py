"""Extrude and Inset make closed, consistently wound faces, write their groups and carry UVs along."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks.chunk_script import Scene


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


def _closed_and_wound(counts, indices):
    """Every edge is used by exactly two faces, once in each direction."""
    half = {}
    for face in _faces(counts, indices):
        for a, b in zip(face, face[1:] + face[:1]):
            half[(a, b)] = half.get((a, b), 0) + 1
    return all(n == 1 and half.get((b, a)) == 1 for (a, b), n in half.items())


def _group(stage, path):
    return sorted(UsdGeom.Subset(stage.GetPrimAtPath(path)).GetIndicesAttr().Get())


def _volume(points, counts, indices):
    total = 0.0
    for face in _faces(counts, indices):
        p0 = points[face[0]]
        for i in range(1, len(face) - 1):
            total += np.dot(p0, np.cross(points[face[i]], points[face[i + 1]])) / 6.0
    return total


def _cube_top(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    return scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)


def test_extruding_the_top_of_a_cube_makes_a_taller_closed_box(scene):
    top = _cube_top(scene)
    extrude = scene.add("extrude", top, prim_path="/cube", group="top", distance=0.5)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")

    assert counts == [4] * 10
    assert len(points) == 12
    assert points[:, 1].max() == pytest.approx(1.5)
    assert _closed_and_wound(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(1.5)  # outward-facing: positive volume
    assert len(_group(stage, "/cube/extruded")) == 1
    assert len(_group(stage, "/cube/extrude_sides")) == 4
    # The pick from above follows its face up.
    assert _group(stage, "/cube/top") == _group(stage, "/cube/extruded")
    assert extrude.get_param("readout").value == "extruded 1 face"


def test_divisions_add_rows_up_the_walls(scene):
    top = _cube_top(scene)
    scene.add("extrude", top, prim_path="/cube", group="top", distance=0.6, divisions=3)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert len(counts) == 5 + 1 + 12
    assert len(points) == 8 + 4 * 3
    assert _closed_and_wound(counts, indices)
    assert sorted({round(y, 4) for y in points[:, 1]}) == [0.0, 1.0, 1.2, 1.4, 1.6]


def test_a_negative_distance_and_an_inset_make_a_tapered_dent(scene):
    top = _cube_top(scene)
    scene.add("extrude", top, prim_path="/cube", group="top", distance=-0.3, inset=0.1)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    inner = points[points[:, 1] < 0.9 + 1e-9]
    inner = inner[inner[:, 1] > 0.5]
    assert np.allclose(np.abs(inner[:, [0, 2]]), 0.4)
    assert np.allclose(inner[:, 1], 0.7)
    assert _closed_and_wound(counts, indices)
    assert _volume(points, counts, indices) < 1.0


def test_region_keeps_neighbours_joined_and_each_face_does_not(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=2)  # two faces side by side
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="*", show=False)
    extrude = scene.add("extrude", pick, prim_path="/grid", distance=0.5)
    stage = scene.get_stage()
    assert len(_group(stage, "/grid/extrude_sides")) == 6
    extrude.get_param("mode").value = "Each Face"
    assert len(_group(stage, "/grid/extrude_sides")) == 8


def test_uvs_and_primvars_follow_the_new_faces(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="faces 0", show=False)
    scene.add("extrude", pick, prim_path="/grid", distance=0.5)
    stage = scene.get_stage()
    _points, counts, _indices = _read(stage, "/grid")
    api = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/grid"))
    assert len(api.GetPrimvar("st").ComputeFlattened()) == sum(counts)
    rest = np.asarray(api.GetPrimvar("rest").ComputeFlattened())
    assert len(rest) == len(_points)
    assert np.allclose(rest, _points)  # the new points rest where they are


def test_extruding_a_whole_closed_mesh_grows_it_without_walls(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    pick = scene.add("select_elements", cube, prim_path="/cube", picked="*", show=False)
    scene.add("extrude", pick, prim_path="/cube", distance=0.5)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert counts == [4] * 6 and len(points) == 8
    assert _volume(points, counts, indices) == pytest.approx(8.0)  # every face moved out by 0.5: a 2 x 2 x 2 box


def test_nothing_picked_leaves_the_mesh_alone(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    pick = scene.add("select_elements", cube, prim_path="/cube", show=False)
    extrude = scene.add("extrude", pick, prim_path="/cube")
    assert _read(scene.get_stage(), "/cube")[1] == [4] * 6
    assert extrude.get_param("readout").value == "no faces to extrude"


def test_inset_puts_a_smaller_face_inside_each_picked_face(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=2, dimy1=2, width1=2.0, height2=2.0)
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="*", show=False)
    scene.add("inset", pick, prim_path="/grid", amount=0.25)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/grid")
    assert counts == [4] * 5
    inner = _faces(counts, indices)[_group(stage, "/grid/inset")[0]]
    assert np.allclose(np.abs(points[inner][:, [0, 2]]), 0.75)
    assert len(_group(stage, "/grid/inset_border")) == 4


def test_an_animated_mesh_is_extruded_on_every_frame(scene):
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/anim")
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1])  # facing +Y
    square = [Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 0, 1), Gf.Vec3f(0, 0, 1)]
    for frame in (1, 2):
        mesh.GetPointsAttr().Set([p + Gf.Vec3f(0, frame, 0) for p in square], frame)
    scene.add("extrude", prim_path="/anim", group="*", distance=0.5)
    for frame in (1, 2):
        points = _read(stage, "/anim", frame)[0]
        assert points[:, 1].max() == pytest.approx(frame + 0.5)
        assert points[:, 1].min() == pytest.approx(frame)


def test_end_scale_tapers_every_row_up_the_walls_evenly(scene):
    """A knee extruded in three rows with its foot drawn in: the middle rows used to stay full width."""
    top = _cube_top(scene)
    scene.add("extrude", top, prim_path="/cube", group="top", distance=1.0, divisions=4, end_scale=0.5)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _closed_and_wound(counts, indices)
    for y, half in ((1.25, 0.4375), (1.5, 0.375), (1.75, 0.3125), (2.0, 0.25)):
        ring = points[np.isclose(points[:, 1], y)]
        assert len(ring) == 4 and np.allclose(np.abs(ring[:, [0, 2]]), half), y


def test_end_scale_sizes_each_region_about_its_own_middle(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=6, dimy1=2, width1=5.0)  # five in a row
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="faces 0 1 3 4", show=False)
    scene.add("extrude", pick, prim_path="/grid", distance=0.5, end_scale=0.5)
    points, counts, indices = _read(scene.get_stage(), "/grid")
    tops = points[points[:, 1] > 0.25]
    # Two regions, faces 0-1 and 3-4 (x -2.5..-0.5 and 0.5..2.5), each halved about its own middle.
    assert sorted({round(x, 6) for x in tops[:, 0]}) == [-2.0, -1.5, -1.0, 1.0, 1.5, 2.0]


def _hollow(scene, **extrude):
    """A 1 x 1 x 1 box with rows at y 0.25, 0.5 and 0.75, its top inset 0.1 and extruded down 0.6."""
    box = scene.add("mesh", mesh_type="cube", prim_path="/box", width=1.0, height=1.0, depth=1.0, dimx=2, dimy=5,
                    dimz=2)
    top = scene.add("select_elements", box, prim_path="/box", method="Facing", group="top", show=False)
    inset = scene.add("inset", top, prim_path="/box", group="top", amount=0.1, mode="Region")
    return scene.add("extrude", inset, prim_path="/box", group="inset", distance=-0.6, **extrude)


def _lining_heights(stage):
    points, _counts, _indices = _read(stage, "/box")
    inside = points[(np.abs(points[:, 0]) < 0.45) & (np.abs(points[:, 2]) < 0.45)]
    return sorted({round(float(y), 4) for y in inside[:, 1]})


def test_follow_rows_gives_the_walls_a_row_at_every_row_of_the_mesh_beside_them(scene):
    """A lining extruded inside planking: its rows used to be even, so a bend later cut them through."""
    extrude = _hollow(scene, spacing="Follow Rows")
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/box")
    assert _lining_heights(stage) == [0.4, 0.5, 0.75, 1.0]  # the box's rows at 0.75 and 0.5, the floor at 0.4
    assert _closed_and_wound(counts, indices)
    assert len(_group(stage, "/box/extrude_sides")) == 4 * 3
    assert extrude.get_param("readout").value == "extruded 1 face, walls 3 rows high"
    extrude.get_param("spacing").value = "Even"
    extrude.get_param("divisions").value = 3
    assert _lining_heights(stage) == [0.4, 0.6, 0.8, 1.0]
    assert extrude.get_param("readout").value == "extruded 1 face"


def test_divisions_split_each_gap_between_the_rows_it_follows(scene):
    _hollow(scene, spacing="Follow Rows", divisions=2)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/box")
    assert _lining_heights(stage) == [0.4, 0.45, 0.5, 0.625, 0.75, 0.875, 1.0]
    assert _closed_and_wound(counts, indices)


def test_a_mesh_with_no_rows_between_the_ends_gives_the_even_walls(scene):
    top = _cube_top(scene)
    scene.add("extrude", top, prim_path="/cube", group="top", distance=0.6, divisions=3, spacing="Follow Rows")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert sorted({round(y, 4) for y in points[:, 1]}) == [0.0, 1.0, 1.2, 1.4, 1.6]  # as Even


def test_each_face_follows_the_rows_along_its_own_normal(scene):
    """The top goes down past two rows; a side face, along X, has none to pass: their walls differ."""
    box = scene.add("mesh", mesh_type="cube", prim_path="/box", width=1.0, height=1.0, depth=1.0, dimx=2, dimy=5,
                    dimz=2)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/box")
    centres = np.array([points[f].mean(axis=0) for f in _faces(counts, indices)])
    top = int(np.argmax(centres[:, 1]))
    side = int(np.argmax(centres[:, 0] - np.abs(centres[:, 1] - 0.625)))  # +X, the row from 0.5 to 0.75
    pick = scene.add("select_elements", box, prim_path="/box", picked=f"faces {top} {side}", show=False)
    extrude = scene.add("extrude", pick, prim_path="/box", distance=-0.6, mode="Each Face", spacing="Follow Rows")
    points, counts, indices = _read(stage, "/box")
    assert _closed_and_wound(counts, indices)
    assert len(_group(stage, "/box/extrude_sides")) == 4 * 3 + 4 * 1
    assert extrude.get_param("readout").value == "extruded 2 faces, walls 1-3 rows high"
    faces = _faces(counts, indices)
    walls = [faces[i] for i in _group(stage, "/box/extrude_sides")]
    # The side face's walls run in along X from 0.5 to -0.1 (middles at x 0.2); the rest are the top's.
    top_walls = [w for w in walls if not np.isclose(points[w].mean(axis=0)[0], 0.2)]
    assert len(top_walls) == 12
    assert sorted({round(float(y), 4) for w in top_walls for y in points[w][:, 1]}) == [0.4, 0.5, 0.75, 1.0]


def test_a_mesh_with_too_many_heights_to_follow_is_spaced_evenly_and_says_so(scene):
    """A dense sphere has a height for nearly every point beside a patch pushed into it."""
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", radius1=1.0, dimx2=128, dimy2=64)
    side = scene.add("select_elements", ball, prim_path="/ball", method="Box", px=1.1, nx=-0.95, py=0.1, ny=0.1,
                     pz=0.1, nz=0.1, group="patch", show=False)
    extrude = scene.add("extrude", side, prim_path="/ball", group="patch", distance=-0.5, divisions=2,
                        spacing="Follow Rows")
    points, counts, indices = _read(scene.get_stage(), "/ball")
    assert _closed_and_wound(counts, indices)
    text = extrude.get_param("readout").value
    assert "walls 2 rows high" in text and "had more than 256 rows round it" in text and "spaced evenly" in text



def _wall(stage):
    """(thinnest, thickest) the wall gets, over both long sides: skin minus lining across, up the height."""
    points, _counts, _indices = _read(stage, "/box")
    lo, hi = np.inf, -np.inf
    for sign in (1, -1):
        lines = []
        for x in (0.5, 0.4):  # the skin, then the lining
            p = points[np.isclose(np.abs(points[:, 0]), x) & (np.sign(points[:, 2]) == sign)]
            ys = np.unique(np.round(p[:, 1], 6))
            pick = np.max if sign > 0 else np.min
            lines.append((ys, np.array([pick(p[np.isclose(p[:, 1], y, atol=1e-6)][:, 2]) for y in ys])))
        (skin_y, skin_z), (lining_y, lining_z) = lines
        y = np.linspace(lining_y.min(), lining_y.max(), 2001)
        gap = (np.interp(y, skin_y, skin_z) - np.interp(y, lining_y, lining_z)) * sign
        lo, hi = min(lo, gap.min()), max(hi, gap.max())
    return lo, hi


def _lapped_hollow(scene, **extrude):
    """A 1 x 1 x 1 box with seams at 0.25, 0.5 and 0.75 and a lap 0.05 above the lower two (Loop Cuts),
    its top inset 0.1 and extruded down 0.75, then its bottom pushed sideways with a soft falloff up."""
    last = scene.add("mesh", mesh_type="cube", prim_path="/box", width=1.0, height=1.0, depth=1.0, dimx=2, dimy=5,
                     dimz=2)
    for low in (0.25, 0.5):
        points, _counts, _indices = _read(scene.get_stage(), "/box")
        corner = np.isclose(points[:, 0], 0.5) & np.isclose(points[:, 2], 0.5)
        a = int(np.flatnonzero(corner & np.isclose(points[:, 1], low))[0])
        b = int(np.flatnonzero(corner & np.isclose(points[:, 1], low + 0.25))[0])
        last = scene.add("loop_cut", last, prim_path="/box", edge=f"edges {min(a, b)}/{max(a, b)}",
                         position=0.2 if a < b else 0.8)
    last = scene.add("select_elements", last, prim_path="/box", method="Facing", group="top", show=False)
    last = scene.add("inset", last, prim_path="/box", group="top", amount=0.1, mode="Region")
    hollow = scene.add("extrude", last, prim_path="/box", group="inset", distance=-0.75, **extrude)
    keel = scene.add("select_elements", hollow, prim_path="/box", method="Box", element="Points", px=1.0, nx=1.0,
                     py=0.01, ny=0.01, pz=1.0, nz=1.0, group="keel", show=False)
    scene.add("move_points", keel, prim_path="/box", group="keel", tz=-0.4, soft_radius=0.5, soft_measure="Along Y")
    return hollow


def test_a_lining_following_the_rows_keeps_its_thickness_through_a_soft_push(scene):
    """Shaping after the hollowing moves skin and lining alike, height by height. Rows only where
    the skin has them keep the wall 0.1 thick all the way up, on both sides."""
    hollow = _lapped_hollow(scene, spacing="Follow Rows")
    assert _lining_heights(scene.get_stage()) == [0.25, 0.3, 0.5, 0.55, 0.75, 1.0]
    assert hollow.get_param("readout").value == "extruded 1 face, walls 5 rows high"
    assert _wall(scene.get_stage()) == pytest.approx((0.1, 0.1), abs=1e-4)


@pytest.mark.parametrize("divisions", [3, 6])
def test_an_even_lining_thins_and_thickens_through_the_same_push(scene, divisions):
    """Even rows miss the laps; more of them (6, against Follow Rows' 5) still miss."""
    _lapped_hollow(scene, divisions=divisions)
    thinnest, thickest = _wall(scene.get_stage())
    assert thinnest < 0.085 and thickest > 0.115


def test_rings_off_to_one_side_are_not_rows_to_follow(scene):
    """A post's rings stand beside a face extruded elsewhere on the floor, not round it: its walls
    don't take them (a dense curved mesh, Each Face, made 100,000 faces from 770 that way)."""
    floor = scene.add("mesh", mesh_type="grid", prim_path="/floor", dimx1=5, dimy1=2, width1=4.0, height2=1.0)
    post = scene.add("select_elements", floor, prim_path="/floor", picked="faces 0", group="post", show=False)
    other = scene.add("select_elements", post, prim_path="/floor", picked="faces 3", group="other", show=False)
    up = scene.add("extrude", other, prim_path="/floor", group="post", distance=1.0, divisions=4)
    extrude = scene.add("extrude", up, prim_path="/floor", group="other", distance=1.0, spacing="Follow Rows")
    points, counts, indices = _read(scene.get_stage(), "/floor")
    assert extrude.get_param("readout").value == "extruded 1 face, walls 1 row high"
    # The post's walls go round its own top, though: extruded again, Follow Rows takes the post's rings.
    extrude.get_param("group").value = "post"
    extrude.get_param("distance").value = -1.0
    assert extrude.get_param("readout").value == "extruded 1 face, walls 4 rows high"


def _diagonal_top(scene):
    """A 1 x 1 x 1 box with 2 x 2 faces on top, and two of them that touch only at the middle point."""
    box = scene.add("mesh", mesh_type="cube", prim_path="/box", width=1.0, height=1.0, depth=1.0, dimx=3, dimy=2,
                    dimz=3)
    points, counts, indices = _read(scene.get_stage(), "/box")
    centres = np.array([points[f].mean(axis=0) for f in _faces(counts, indices)])
    top = np.isclose(centres[:, 1], 1.0)
    a = int(np.flatnonzero(top & (centres[:, 0] < 0) & (centres[:, 2] < 0))[0])
    b = int(np.flatnonzero(top & (centres[:, 0] > 0) & (centres[:, 2] > 0))[0])
    return scene.add("select_elements", box, prim_path="/box", picked=f"faces {a} {b}", group="pair", show=False)


@pytest.mark.parametrize("kind, params", [("extrude", dict(distance=0.3)),
                                          ("inset", dict(amount=0.1, depth=-0.1, mode="Region")),
                                          ("inset", dict(amount=0.1, depth=0.0, mode="Region"))])
def test_a_region_touching_itself_at_a_point_stays_closed(scene, kind, params):
    """Two picked faces meeting only at a corner are one region, but their walls used to share one
    moved copy of that corner: four faces on one edge, and a Bevel after it left holes."""
    pair = _diagonal_top(scene)
    scene.add(kind, pair, prim_path="/box", group="pair", **params)
    points, counts, indices = _read(scene.get_stage(), "/box")
    assert _closed_and_wound(counts, indices)
    middle = np.flatnonzero(np.all(np.isclose(points, (0.0, 1.0, 0.0)), axis=1))
    assert len(middle) == 1  # the old point stays where the two walls meet


@pytest.mark.parametrize("kind, params, groups", [
    ("inset", dict(amount=0.0, depth=0.0, mode="Region"), ("inset", "inset_border")),
    ("extrude", dict(distance=0.0, inset=0.0), ("extruded", "extrude_sides")),
])
def test_nothing_moving_leaves_the_mesh_and_still_writes_the_groups(scene, kind, params, groups):
    """An Inset or Extrude at 0 used to make faces of no area, and a Bevel after it did nothing at all."""
    top = _cube_top(scene)
    stage = scene.get_stage()
    before = _read(stage, "/cube")
    node = scene.add(kind, top, prim_path="/cube", group="top", **params)
    after = _read(stage, "/cube")
    assert after[1] == before[1] and after[2] == before[2]
    assert np.allclose(after[0], before[0])
    assert _group(stage, f"/cube/{groups[0]}") == _group(stage, "/cube/top")
    assert _group(stage, f"/cube/{groups[1]}") == []
    bevel = scene.add("bevel", node, prim_path="/cube", group="", width=0.05, segments=2)
    assert bevel.get_param("readout").value == "bevelled 12 edges"
