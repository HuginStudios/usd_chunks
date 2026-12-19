"""SDF Sculpt: shapes fused into one as signed distance fields -- added, subtracted, intersected,
blended -- by a list that fills itself, with the meshes fused taken out of the scene."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from usd_chunks import chunk
from usd_chunks.chunk_script import Scene

pytest.importorskip("skimage")
pytest.importorskip("scipy")


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _points(stage, path):
    m = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    pts = np.asarray(m.GetPointsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
    counts = list(m.GetFaceVertexCountsAttr().Get() or [])
    idx = np.asarray(m.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    tris, at = [], 0
    for c in counts:
        tris += [(idx[at], idx[at + k], idx[at + k + 1]) for k in range(1, c - 1)]
        at += c
    return pts, np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def _volume(pts, tris):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _is_closed(tris):
    half = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    keys = {tuple(e) for e in half.tolist()}
    return len(keys) == len(half) and all((b, a) in keys for a, b in keys)


def _shape(scene, name, kind="cube", at=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), **params):
    # Chained, as in the graph: each shape below the last, so the sculpt below them sees them all.
    above = getattr(scene, "_last_shape", None)
    args = (above,) if above is not None else ()
    node = scene.add("mesh", *args, mesh_type=kind, prim_path=f"/sculpt_shapes/{name}", **params)
    scene._last_shape = node
    api = UsdGeom.XformCommonAPI(scene.get_stage().GetPrimAtPath(f"/sculpt_shapes/{name}"))
    api.SetTranslate(Gf.Vec3d(*at))
    api.SetScale(Gf.Vec3f(*scale))
    return node


def _prim_shape(scene, name, kind, at=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), **params):
    """One of the Shape chunk's USD shapes (Cube, Sphere, ...), chained like _shape."""
    above = getattr(scene, "_last_shape", None)
    args = (above,) if above is not None else ()
    node = scene.add("shape", *args, shape_type=kind, prim_path=f"/sculpt_shapes/{name}", **params)
    scene._last_shape = node
    api = UsdGeom.XformCommonAPI(scene.get_stage().GetPrimAtPath(f"/sculpt_shapes/{name}"))
    api.SetTranslate(Gf.Vec3d(*at))
    api.SetScale(Gf.Vec3f(*scale))
    return node


def _sculpt(scene, ops=None, **params):
    params.setdefault("shapes_path", "/sculpt_shapes")
    node = scene.add("sdf_sculpt", scene._last_shape, prim_path="/sculpt", **params)
    if ops:
        rows = node.get_param("shapes")
        with chunk.change_block():
            for i, (op, blend) in enumerate(ops):
                rows.get_indexed_param("op", i).value = op
                rows.get_indexed_param("blend", i).value = blend
    return node


def _rows(node):
    rows = node.get_param("shapes")
    return [(rows.get_indexed_param("mesh", i).value, rows.get_indexed_param("op", i).value) for i in range(rows.size)]


def test_one_cube_fuses_to_a_closed_mesh_of_its_size_and_is_taken_out(scene):
    _shape(scene, "a")
    stage = scene.get_stage()
    cube_volume = _volume(*_points(stage, "/sculpt_shapes/a"))
    node = _sculpt(scene, blend=0.0)

    assert _rows(node) == [("/sculpt_shapes/a", "Add")]
    pts, tris = _points(stage, "/sculpt")
    assert _is_closed(tris)
    assert _volume(pts, tris) == pytest.approx(cube_volume, rel=0.05)
    assert not stage.GetPrimAtPath("/sculpt_shapes/a").IsActive()      # Remove Shapes is on
    assert "triangles (preview) at /sculpt" in node.get_param("readout").value


def test_remove_shapes_off_leaves_the_meshes(scene):
    _shape(scene, "a")
    _sculpt(scene, remove=False)
    assert scene.get_stage().GetPrimAtPath("/sculpt_shapes/a").IsActive()


def test_subtract_carves_the_second_mesh_out_of_the_first(scene):
    _shape(scene, "a")
    stage = scene.get_stage()
    pts_a, _t = _points(stage, "/sculpt_shapes/a")
    size = float(np.ptp(pts_a[:, 0]))
    whole = size ** 3
    # The second cube moved half a side along X, and taller and deeper than the first (no faces
    # shared with it, which leave slivers in any boolean): half of the first is cut away.
    _shape(scene, "b", at=(size / 2, -0.2 * size, 0.0), scale=(1.0, 1.4, 1.4))
    _sculpt(scene, ops=[("Add", 0.0), ("Subtract", 0.0)])
    fused = _volume(*_points(stage, "/sculpt"))
    assert fused == pytest.approx(whole / 2, rel=0.06)
    assert _points(stage, "/sculpt")[0][:, 0].max() <= pts_a[:, 0].min() + size / 2 + 0.03 * size


def test_intersect_keeps_only_the_overlap(scene):
    _shape(scene, "a")
    stage = scene.get_stage()
    size = float(np.ptp(_points(stage, "/sculpt_shapes/a")[0][:, 0]))
    _shape(scene, "b", at=(size / 2, -0.2 * size, 0.0), scale=(1.0, 1.4, 1.4))
    _sculpt(scene, ops=[("Add", 0.0), ("Intersect", 0.0)])
    assert _volume(*_points(stage, "/sculpt")) == pytest.approx(size ** 3 / 2, rel=0.06)


def test_blend_fills_a_fillet_where_two_meshes_meet(scene):
    _shape(scene, "a")
    size = float(np.ptp(_points(scene.get_stage(), "/sculpt_shapes/a")[0][:, 0]))
    _shape(scene, "b", at=(size * 0.9, size * 0.5, 0.0))
    node = _sculpt(scene, ops=[("Add", 0.0), ("Add", 0.0)])
    hard = _volume(*_points(scene.get_stage(), "/sculpt"))
    node.get_param("shapes").get_indexed_param("blend", 1).value = 0.3 * size
    soft = _volume(*_points(scene.get_stage(), "/sculpt"))
    assert soft > hard * 1.01


def test_the_list_follows_the_meshes_and_keeps_each_ones_op(scene):
    _shape(scene, "a")
    _shape(scene, "b", at=(0.3, 0.0, 0.0))
    _shape(scene, "c", at=(0.0, 1.5, 0.0))
    node = _sculpt(scene, shapes_path="/sculpt_shapes/a, /sculpt_shapes/b")
    node.get_param("shapes").get_indexed_param("op", 1).value = "Subtract"
    assert _rows(node) == [("/sculpt_shapes/a", "Add"), ("/sculpt_shapes/b", "Subtract")]
    node.get_param("shapes_path").value = "/sculpt_shapes"       # c comes in, b keeps its op
    assert _rows(node) == [("/sculpt_shapes/a", "Add"), ("/sculpt_shapes/b", "Subtract"),
                           ("/sculpt_shapes/c", "Add")]
    # A cook after the shapes were taken out still finds them: nothing drops out.
    node.get_param("resolution").value = 40
    assert len(_rows(node)) == 3
    assert "skipped" not in node.get_param("readout").value


def test_final_detail_meshes_finer(scene):
    _shape(scene, "a", kind="sphere")
    node = _sculpt(scene, resolution=24, final_resolution=96)
    _p, coarse = _points(scene.get_stage(), "/sculpt")
    node.get_param("detail").value = "Final"
    _p, fine = _points(scene.get_stage(), "/sculpt")
    assert len(fine) > 4 * len(coarse)
    assert "(final)" in node.get_param("readout").value


def test_an_open_mesh_is_skipped_and_said(scene):
    _shape(scene, "a")
    _shape(scene, "flat", kind="grid", at=(3.0, 0.0, 0.0))
    node = _sculpt(scene)
    assert "flat: skipped, not closed" in node.get_param("readout").value
    assert scene.get_stage().GetPrimAtPath("/sculpt_shapes/flat").IsActive()   # not fused, not taken out


# -- the Shape chunk's shapes: exact fields ------------------------------------------------


def test_a_shape_sphere_is_round_to_the_cell(scene):
    _prim_shape(scene, "ball", "Sphere", at=(1.0, 0.0, 0.0), sphere_radius=0.5)
    _sculpt(scene)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    radius = np.linalg.norm(pts - [1.0, 0.0, 0.0], axis=1)
    assert np.abs(radius - 0.5).max() < 0.004          # no pits: exact, not sampled
    assert _volume(pts, tris) == pytest.approx(4 / 3 * np.pi * 0.5 ** 3, rel=0.02)
    assert _is_closed(tris)


def test_a_scaled_shape_cube_is_a_box_of_that_size(scene):
    _prim_shape(scene, "box", "Cube", scale=(2.0, 1.0, 0.5), cube_size=1.0)
    _sculpt(scene)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert pts.min(axis=0) == pytest.approx([-1.0, -0.5, -0.25], abs=0.01)
    assert pts.max(axis=0) == pytest.approx([1.0, 0.5, 0.25], abs=0.01)
    assert _volume(pts, tris) == pytest.approx(2.0 * 1.0 * 0.5, rel=0.02)


def test_a_cylinder_follows_its_axis_and_a_cone_points_up_it(scene):
    _prim_shape(scene, "rod", "Cylinder", axis="X", round_radius=0.2, round_height=2.0)
    _prim_shape(scene, "cap", "Cone", at=(0.0, 2.0, 0.0), round_radius=0.5, round_height=1.0)
    _sculpt(scene, ops=[("Add", 0.0), ("Add", 0.0)])
    pts, tris = _points(scene.get_stage(), "/sculpt")
    rod = pts[pts[:, 1] < 1.0]
    assert rod[:, 0].min() == pytest.approx(-1.0, abs=0.03) and rod[:, 0].max() == pytest.approx(1.0, abs=0.03)
    cone = pts[pts[:, 1] > 1.0]
    assert cone[:, 1].max() == pytest.approx(2.5, abs=0.04)       # its point, half its height up
    expected = np.pi * 0.2 ** 2 * 2.0 + np.pi * 0.5 ** 2 * 1.0 / 3.0
    assert _volume(pts, tris) == pytest.approx(expected, rel=0.04)


def test_a_shape_sphere_subtracted_from_a_mesh_cube(scene):
    _shape(scene, "a")
    stage = scene.get_stage()
    corner = _points(stage, "/sculpt_shapes/a")[0].max(axis=0)
    _prim_shape(scene, "bite", "Sphere", at=tuple(corner), sphere_radius=0.4)
    _sculpt(scene, ops=[("Add", 0.0), ("Subtract", 0.0)])
    pts, tris = _points(stage, "/sculpt")
    expected = 1.0 - (4 / 3 * np.pi * 0.4 ** 3) / 8
    assert _volume(pts, tris) == pytest.approx(expected, rel=0.03)
    assert np.linalg.norm(pts - corner, axis=1).min() > 0.38


def test_a_mesh_of_long_thin_faces_fuses_flat(scene):
    """A squarish superellipsoid's sides are a few long thin triangles, with their middles far
    from most of their surface. The field must find them from anywhere along them: looked up
    by their middles alone, the nearest face is missed and the side comes out rippled."""
    slab = scene.add("superellipsoid", prim_path="/sculpt_shapes/slab", preset="Custom", east_west=0.22,
                     north_south=0.45, size=(1.95, 0.33, 0.9), segments=96)
    node = scene.add("sdf_sculpt", slab, shapes_path="/sculpt_shapes", prim_path="/sculpt", resolution=230)
    assert "triangles" in node.get_param("readout").value
    pts, _tris = _points(scene.get_stage(), "/sculpt")
    side = (np.abs(pts[:, 0]) < 0.5) & (pts[:, 2] > 0.5) & (np.abs(pts[:, 1]) < 0.12)
    assert side.sum() > 50
    assert np.ptp(pts[side, 2]) < 0.004       # flat, as the slab is (was 0.01 of ripple)


def _module():
    import importlib.util
    from pathlib import Path

    source = Path(__file__).parents[1] / "chunks" / "modelling" / "sdf_sculpt.py"
    spec = importlib.util.spec_from_file_location("sdf_sculpt_under_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ELL = "0 0, 1.2 0, 1.2 0.3, 0.4 0.3, 0.4 1.0, 0 1.0"


def _profile(scene, name, **params):
    above = getattr(scene, "_last_shape", None)
    args = (above,) if above is not None else ()
    node = scene.add("profile_solid", *args, prim_path=f"/sculpt_shapes/{name}", **params)
    scene._last_shape = node
    return node


@pytest.mark.parametrize("turn, stretch", [((0.0, 30.0, 0.0), (1.0, 1.0, 1.0)),     # across the grid
                                           ((0.0, 90.0, 0.0), (1.1, 0.8, 1.3))])    # along it, stretched
def test_a_profile_solid_fuses_as_its_exact_prism(scene, turn, stretch):
    """Profile Solid notes the prism it made: the sculpt takes its field from that, exactly, and it
    comes out the same as from its triangles -- turned, or stretched along its axes."""
    sdf_sculpt = _module()
    _profile(scene, "ell", outline=_ELL, plane="ZX", depth=0.5, translate=(0.3, -0.2, 0.1), rotate=turn)
    stage = scene.get_stage()
    prim = stage.GetPrimAtPath("/sculpt_shapes/ell")
    UsdGeom.XformCommonAPI(prim).SetScale(Gf.Vec3f(*stretch))
    assert prim.GetCustomDataByKey(sdf_sculpt.PRISM_KEY)
    out = Sdf.Path("/sculpt")
    shape = sdf_sculpt.read_shape(stage, prim.GetPath(), out, UsdGeom.XformCache())
    assert shape["kind"] == "Prism"
    as_mesh = dict(shape, kind="Mesh", tris=_points(stage, "/sculpt_shapes/ell")[1])
    lo, voxel = shape["points"].min(axis=0) - 0.1, 0.01
    dims = np.ceil((shape["points"].max(axis=0) + 0.1 - lo) / voxel).astype(int) + 1
    exact = sdf_sculpt.implicit_field(shape, lo, voxel, np.zeros(3, int), dims)
    a0, a1, by_tris = sdf_sculpt.mesh_field(as_mesh, lo, voxel, dims, reach=0.05)
    exact = exact[a0[0]:a1[0], a0[1]:a1[1], a0[2]:a1[2]]
    near = np.abs(by_tris) < 0.02     # the triangles' field is exact this near (its reach), approximate past it
    assert near.sum() > 1000
    assert np.abs(exact[near] - by_tris[near]).max() < 1e-4
    clear = near & (np.abs(by_tris) > 1e-4)     # cells on the surface may fall either side
    assert np.array_equal(exact[clear] < 0, by_tris[clear] < 0)


def test_a_changed_profile_solid_is_read_as_its_triangles(scene):
    """Once something moves the made points, the prism note no longer says what the mesh is."""
    sdf_sculpt = _module()
    _profile(scene, "ell", outline=_ELL, plane="XY", depth=0.5)
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/sculpt_shapes/ell"))
    pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
    pts[0, 0] += 0.2
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
    shape = sdf_sculpt.read_shape(stage, mesh.GetPath(), Sdf.Path("/sculpt"), UsdGeom.XformCache())
    assert shape["kind"] == "Mesh"


def test_an_intersect_shrinks_the_cells_to_its_box(scene):
    """A small shape intersected last with a big one: the cells span the small one only, so it
    meshes at its own fine size, not the big one's."""
    sdf_sculpt = _module()
    big = {"kind": "Cube", "rot": np.eye(3), "t": np.zeros(3), "scale": np.ones(3), "size": 10.0}
    small = {"kind": "Cube", "rot": np.eye(3), "t": np.array([1.0, 0.0, 0.0]), "scale": np.ones(3), "size": 0.5}
    rows = [{"op": "Add", "blend": 0.0, "mesh": "/a"}, {"op": "Intersect", "blend": 0.0, "mesh": "/b"}]
    lo, hi = sdf_sculpt._extent([big, small], rows)
    assert np.allclose(lo, [0.75, -0.25, -0.25]) and np.allclose(hi, [1.25, 0.25, 0.25])
    rows[1]["op"] = "Subtract"
    lo, hi = sdf_sculpt._extent([big, small], rows)
    assert np.allclose(hi - lo, 10.0)


def test_normals_follow_the_field_not_the_cells(scene):
    """A sphere's normals point straight out from its centre: the field's gradient, smooth, where
    normals averaged from marching cubes' triangles show the grid's steps."""
    _prim_shape(scene, "ball", "sphere")
    _sculpt(scene, resolution=40)
    mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/sculpt"))
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    normals = np.asarray(mesh.GetNormalsAttr().Get(), dtype=np.float64)
    radial = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    off = np.degrees(np.arccos(np.clip((normals * radial).sum(axis=1), -1, 1)))
    assert off.mean() < 0.65 and off.max() < 1.8       # averaged from the triangles: 0.87 and 2.1
