"""Subdivide splits faces into quads, keeps the shape and the mesh closed, and carries UVs and groups."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom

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


def _faces(counts, indices):
    out, start = [], 0
    for n in counts:
        out.append(indices[start : start + n])
        start += n
    return out


def _closed_and_wound(counts, indices):
    half = {}
    for face in _faces(counts, indices):
        for a, b in zip(face, face[1:] + face[:1]):
            half[(a, b)] = half.get((a, b), 0) + 1
    return all(n == 1 and half.get((b, a)) == 1 for (a, b), n in half.items())


def _volume(points, counts, indices):
    total = 0.0
    for face in _faces(counts, indices):
        for i in range(1, len(face) - 1):
            total += np.dot(points[face[0]], np.cross(points[face[i]], points[face[i + 1]])) / 6.0
    return total


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_a_cube_splits_into_four_quads_per_quad_each_level_and_keeps_its_shape(scene, levels):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    before = _read(scene.get_stage(), "/cube")
    node = scene.add("subdivide", cube, prim_path="/cube", levels=levels, method="Bake")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert len(counts) == 6 * 4**levels and set(counts) == {4}
    assert _closed_and_wound(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(_volume(*before), rel=1e-6)
    assert np.allclose(points.min(axis=0), before[0].min(axis=0)) and np.allclose(points.max(axis=0), before[0].max(axis=0))
    assert node.get_param("readout").value == f"6 -> {6 * 4**levels} faces"


def test_a_group_splits_only_its_faces_and_the_neighbours_take_the_new_points(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    top = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)
    scene.add("subdivide", top, prim_path="/cube", group="top", levels=1, method="Bake")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    # Top: four quads; the four sides each gain the edge middle they share with it.
    assert sorted(counts) == [4] * 4 + [4] + [5] * 4
    assert _closed_and_wound(counts, indices)
    group = UsdGeom.Subset(scene.get_stage().GetPrimAtPath("/cube/top"))
    assert len(group.GetIndicesAttr().Get()) == 4


def test_face_varying_uvs_follow_the_split(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    uvs = scene.add("uv_project", cube, prim_path="/cube", method="Box", tile_size=1.0)
    stage = scene.get_stage()
    before = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/cube")).GetPrimvar("st").ComputeFlattened())
    scene.add("subdivide", uvs, prim_path="/cube", levels=1, method="Bake")
    st = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/cube")).GetPrimvar("st")
    counts = _read(stage, "/cube")[1]
    after = np.asarray(st.ComputeFlattened())
    assert len(after) == sum(counts)
    # Middles and centres sit between the corners' UVs, so the range stays the same.
    assert np.allclose(after.min(axis=0), before.min(axis=0)) and np.allclose(after.max(axis=0), before.max(axis=0))


def test_an_edge_field_shows_a_band_after_subdividing(scene):
    """On a bare cube every point is on an edge, so the whole cube is 'edge'; split, the
    middle of each face is clear."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    split = scene.add("subdivide", cube, prim_path="/cube", levels=3, method="Bake")
    scene.add("edge_field", split, prim_path="/cube", primvar="edges", width=0.05)
    field = np.asarray(UsdGeom.PrimvarsAPI(scene.get_stage().GetPrimAtPath("/cube")).GetPrimvar("edges").Get())
    assert field.min() == pytest.approx(0.0) and field.max() == pytest.approx(1.0)


def _box(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    return (lo + hi) / 2, (hi - lo) / 2


def test_smooth_puts_a_cubes_points_where_catmull_clark_does(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    centre, half = _box(_read(scene.get_stage(), "/cube")[0])
    scene.add("subdivide", cube, prim_path="/cube", levels=1, smooth=True, method="Bake")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert len(counts) == 24 and _closed_and_wound(counts, indices)
    out = np.sort(np.abs((points - centre) / half), axis=1)
    # A corner moves in to 5/9 on each axis, an edge's middle to 3/4, a face's centre stays.
    assert sum(np.allclose(p, [5 / 9] * 3) for p in out) == 8
    assert sum(np.allclose(p, [0, 0.75, 0.75]) for p in out) == 12
    assert sum(np.allclose(p, [0, 0, 1]) for p in out) == 6


def test_smooth_levels_round_a_cube_towards_a_ball(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    centre, half = _box(_read(scene.get_stage(), "/cube")[0])
    scene.add("subdivide", cube, prim_path="/cube", levels=3, smooth=True, method="Bake")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    radius = np.linalg.norm((points - centre) / half, axis=1)
    assert len(counts) == 6 * 4**3 and _closed_and_wound(counts, indices)
    assert radius.max() / radius.min() < 1.25  # a cube's corners are 1.73 times as far as its faces
    assert 0 < _volume(points, counts, indices) < 0.6 * 8 * np.prod(half)


def test_smooth_on_a_group_leaves_the_faces_outside_it_in_place(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    before = _read(scene.get_stage(), "/cube")[0]
    bottom = scene.add("select_elements", cube, prim_path="/cube", method="Facing", dx=0.0, dy=-1.0, dz=0.0,
                       group="bottom", show=False)
    scene.add("subdivide", bottom, prim_path="/cube", group="* ^bottom", levels=2, smooth=True, method="Bake")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _closed_and_wound(counts, indices)
    # The bottom's corners stay, so it keeps its shape; the top's corners round off.
    low = before[before[:, 1] < before[:, 1].mean()]
    high = before[before[:, 1] > before[:, 1].mean()]
    assert all(np.isclose(np.linalg.norm(points - p, axis=1), 0).any() for p in low)
    assert not any(np.isclose(np.linalg.norm(points - p, axis=1), 0).any() for p in high)
    assert counts.count(4) == len(counts) - 1 and max(counts) == 4 * 2**2  # the bottom took 4 middles a side


def test_smooth_keeps_an_open_grid_flat_and_its_corners_in_place(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    before = _read(scene.get_stage(), "/grid")[0]
    scene.add("subdivide", grid, prim_path="/grid", levels=2, smooth=True, method="Bake")
    points = _read(scene.get_stage(), "/grid")[0]
    assert np.allclose(points[:, 1], before[0, 1])
    assert np.allclose(points.min(axis=0), before.min(axis=0)) and np.allclose(points.max(axis=0), before.max(axis=0))


def test_a_colour_per_face_under_a_pick_highlight_follows_the_split(scene):
    """The colour under a Select's highlight is put back through the split, one per new face,
    not as it was before the split (6 colours on 24 faces)."""
    stage = scene.get_stage()
    box = UsdGeom.Mesh.Define(stage, "/box")
    box.CreatePointsAttr([(x, y, z) for x in (-0.5, 0.5) for y in (0, 1) for z in (-0.5, 0.5)])
    box.CreateFaceVertexCountsAttr([4] * 6)
    box.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
    colour = UsdGeom.PrimvarsAPI(box).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                                                     UsdGeom.Tokens.uniform)
    colour.Set([(0.1 * i, 0.5, 0.2) for i in range(6)])
    pick = scene.add("select_elements", prim_path="/box", method="Pick", picked="faces 0", group="one", show=True)
    scene.add("subdivide", pick, prim_path="/box", levels=1, method="Bake")
    after = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/box")).GetPrimvar("displayColor")
    values = np.asarray(after.Get())
    assert after.GetInterpolation() == UsdGeom.Tokens.uniform
    assert len(values) == 24
    assert np.allclose(sorted(set(np.round(values[:, 0], 3))), [0.1 * i for i in range(6)])


def test_a_new_subdivide_leaves_the_cage_for_the_renderer_to_subdivide(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    before, _, _ = _read(scene.get_stage(), "/cube")
    node = scene.add("subdivide", cube, prim_path="/cube", levels=2, smooth=True)
    assert node.get_param("method").value == "Renderer"
    points, counts, _ = _read(scene.get_stage(), "/cube")
    assert len(counts) == 6 and np.allclose(points, before)
    assert UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/cube")).GetSubdivisionSchemeAttr().Get() == "catmullClark"
    assert "the renderer subdivides it" in node.get_param("readout").value
    node.get_param("smooth").value = False
    assert UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/cube")).GetSubdivisionSchemeAttr().Get() == "bilinear"
    node.get_param("levels").value = 0
    assert UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/cube")).GetSubdivisionSchemeAttr().Get() == "none"


def test_a_group_is_baked_even_with_the_renderer_method(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    top = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)
    node = scene.add("subdivide", top, prim_path="/cube", group="top", levels=1, method="Renderer")
    assert len(_read(scene.get_stage(), "/cube")[1]) == 9
    assert node.get_param("readout").value.endswith("(baked: a Group can't be left to the renderer)")
