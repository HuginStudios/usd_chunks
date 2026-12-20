"""SDF Sculpt: shapes fused into one as signed distance fields -- added, subtracted, intersected,
blended -- by a list that fills itself, with the meshes fused taken out of the scene."""

from __future__ import annotations

import sys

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


def _superellipsoid(scene, name, **params):
    above = getattr(scene, "_last_shape", None)
    args = (above,) if above is not None else ()
    node = scene.add("superellipsoid", *args, prim_path=f"/sculpt_shapes/{name}", **params)
    scene._last_shape = node
    return node


@pytest.mark.parametrize("preset, turn, stretch", [("Rounded Cube", (0.0, 30.0, 10.0), (1.0, 1.0, 1.0)),
                                                   ("Sphere", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
                                                   ("Star", (0.0, 90.0, 0.0), (1.2, 0.8, 1.0))])
def test_a_superellipsoid_fuses_as_its_formula(scene, preset, turn, stretch):
    """Superellipsoid notes its formula: the sculpt reads it as one, its zero where the mesh's
    points are, turned and stretched along its axes."""
    sdf_sculpt = _module()
    _superellipsoid(scene, "blob", preset=preset, size=(0.5, 0.3, 0.4), translate=(0.2, 0.1, -0.1), rotate=turn,
                    segments=32)
    stage = scene.get_stage()
    prim = stage.GetPrimAtPath("/sculpt_shapes/blob")
    UsdGeom.XformCommonAPI(prim).SetScale(Gf.Vec3f(*stretch))
    shape = sdf_sculpt.read_shape(stage, prim.GetPath(), Sdf.Path("/sculpt"), UsdGeom.XformCache())
    assert shape["kind"] == "Superellipsoid"
    pts = _points(stage, "/sculpt_shapes/blob")[0] * np.asarray(stretch)
    formula, order = sdf_sculpt._implicit_local(shape)
    q = (pts - shape["t"]) @ shape["rot"].T
    assert np.abs(formula(q[:, order])).max() < 2e-3          # the mesh's points are on its surface
    assert formula(np.zeros((1, 3)))[0] < 0                    # inside at its middle
    far = (np.array([[5.0, 0.0, 0.0]]) - shape["t"]) @ shape["rot"].T
    d = formula(far)[0]
    assert 0.0 < d < 5.0                                        # a bound out there: never past the shape
    if preset != "Star":
        assert d > 4.0                                          # and close for a convex one (a star's cusps slow it)


def test_a_sphere_superellipsoid_measures_as_a_sphere(scene):
    sdf_sculpt = _module()
    q = np.random.default_rng(1).uniform(-2, 2, (500, 3))
    d = sdf_sculpt.sdf_superellipsoid(q, (0.5, 0.5, 0.5), 1.0, 1.0)
    assert np.abs(d - (np.linalg.norm(q, axis=1) - 0.5)).max() < 1e-3


def test_superellipsoids_fused_leave_their_field_on_the_mesh(scene):
    _superellipsoid(scene, "a", preset="Rounded Cube", size=(0.5, 0.5, 0.5))
    _superellipsoid(scene, "b", preset="Sphere", size=(0.3, 0.3, 0.3), translate=(0.5, 0.5, 0.0))
    _sculpt(scene, resolution=40)
    note = _note(scene.get_stage())
    assert note is not None and [s["kind"] for s in note["shapes"]] == ["Superellipsoid", "Superellipsoid"]
    assert note["shapes"][0]["size"] == pytest.approx([0.5, 0.5, 0.5]) and note["shapes"][0]["ew"] == 0.35
    pts = _points(scene.get_stage(), "/sculpt")[0]
    assert np.abs(_field_from_note(note, pts)).max() < 0.03     # the mesh lies on the noted field


def test_a_changed_superellipsoid_is_read_as_its_triangles(scene):
    sdf_sculpt = _module()
    _superellipsoid(scene, "blob")
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/sculpt_shapes/blob"))
    pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
    pts[0, 0] += 0.2
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
    shape = sdf_sculpt.read_shape(stage, mesh.GetPath(), Sdf.Path("/sculpt"), UsdGeom.XformCache())
    assert shape["kind"] == "Mesh"


# -- the field note: what the mesh was made from, for a renderer to draw exactly -------------------


def _note(stage, path="/sculpt"):
    import json

    raw = stage.GetPrimAtPath(path).GetCustomDataByKey("sdf:field")
    return json.loads(raw) if raw else None


def _field_from_note(note, p):
    """The field at points p, from the note alone, as a renderer would build it."""
    import importlib

    m = importlib.import_module("chunks.modelling.sdf_sculpt")

    d = np.full(len(p), 1.0e6)
    for s in note["shapes"]:
        shape = {k: (np.asarray(v, dtype=np.float64) if k in ("rot", "t", "scale") else v) for k, v in s.items()}
        shape["rot"] = shape["rot"].reshape(3, 3)
        formula, order = m._implicit_local(shape)
        q = (p - shape["t"]) @ shape["rot"].T
        d = m._JOIN[s["op"]](d, formula(q[:, order]), s["blend"])
    return d


def test_shapes_fused_leave_their_field_on_the_mesh(scene):
    _prim_shape(scene, "ball", "Sphere", at=(0.4, 0.0, 0.0), scale=(1.0, 1.5, 1.0), sphere_radius=0.5)
    _prim_shape(scene, "rod", "Capsule", axis="X", round_radius=0.2, round_height=1.0)
    _prim_shape(scene, "hole", "Cylinder", at=(0.4, 0.0, 0.0), round_radius=0.15, round_height=3.0)
    _sculpt(scene, ops=[("Add", 0.0), ("Add", 0.15), ("Subtract", 0.05)])
    stage = scene.get_stage()
    note = _note(stage)
    assert [s["kind"] for s in note["shapes"]] == ["Sphere", "Capsule", "Cylinder"]
    assert [s["op"] for s in note["shapes"]] == ["Add", "Add", "Subtract"]
    pts, _ = _points(stage, "/sculpt")
    assert np.all(pts >= np.asarray(note["lo"]) - 1e-9) and np.all(pts <= np.asarray(note["hi"]) + 1e-9)
    # the mesh lies on the note's field, within a cell
    assert np.abs(_field_from_note(note, pts)).max() < note["voxel"]


def test_a_mesh_shape_leaves_no_field(scene):
    _shape(scene, "a", at=(0.0, 0.0, 0.0))
    _prim_shape(scene, "ball", "Sphere", at=(0.8, 0.0, 0.0), sphere_radius=0.5)
    _sculpt(scene, ops=[("Add", 0.0), ("Add", 0.1)])
    assert _note(scene.get_stage()) is None


def test_the_field_names_the_points_it_was_made_with(scene):
    import zlib

    _prim_shape(scene, "ball", "Sphere", sphere_radius=0.5)
    _sculpt(scene)
    stage = scene.get_stage()
    raw = UsdGeom.Mesh(stage.GetPrimAtPath("/sculpt")).GetPointsAttr().Get()
    assert _note(stage)["check"] == zlib.crc32(np.ascontiguousarray(raw, dtype=np.float32).tobytes())


# -- the sculpt's own shapes ---------------------------------------------------------------


def _own(scene, rows, **params):
    params.setdefault("blend", 0.0)
    params.setdefault("resolution", 96)
    params.setdefault("prim_path", "/sculpt")
    return scene.add("sdf_sculpt", shapes_path="", shapes=rows, **params)


def _row_of(form, **cells):
    return {"form": form, "blend": 0.0, **cells}


@pytest.mark.parametrize("form, volume", [
    ("Cube", 1.0),
    ("Sphere", 4.0 / 3.0 * np.pi * 0.5 ** 3),
    ("Cylinder", np.pi * 0.25),
    ("Cone", np.pi * 0.25 / 3.0),
    ("Torus", 2 * np.pi ** 2 * 0.35 * 0.15 ** 2),
])
def test_an_own_shape_is_one_unit_across_at_scale_one(scene, form, volume):
    node = _own(scene, [_row_of(form, radius=0.15)])
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris), node.get_param("readout").value
    assert _volume(pts, tris) == pytest.approx(volume, rel=0.05)
    assert np.allclose(pts.min(axis=0)[[0, 2]], -0.5, atol=0.02)


def test_own_shapes_move_turn_and_scale_by_their_row(scene):
    _own(scene, [_row_of("Cube", tx=2.0, ty=1.0, sx=2.0, sy=0.5, sz=1.0, ry=90.0)])
    pts, _tris = _points(scene.get_stage(), "/sculpt")
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    assert np.allclose(lo, [1.5, 0.75, -1.0], atol=0.03) and np.allclose(hi, [2.5, 1.25, 1.0], atol=0.03)


def test_bevel_rounds_a_cube_s_edges_and_thickness_hollows_it(scene):
    _own(scene, [_row_of("Cube", bevel=0.2)])
    stage = scene.get_stage()
    pts, tris = _points(stage, "/sculpt")
    a, r = 1.0 - 0.4, 0.2      # a box 0.6 across, grown 0.2 round: faces, edges as quarter rounds, corners
    rounded = a ** 3 + 6 * a * a * r + 3 * np.pi * r * r * a + 4.0 / 3.0 * np.pi * r ** 3
    assert _volume(pts, tris) == pytest.approx(rounded, rel=0.05)
    assert np.allclose(pts.max(axis=0), 0.5, atol=0.02)      # as big as it was
    node = _own(scene, [_row_of("Sphere", shell=0.1)], prim_path="/hollow")
    pts, tris = _points(stage, "/hollow")
    assert _volume(pts, tris) == pytest.approx(4.0 / 3.0 * np.pi * (0.5 ** 3 - 0.4 ** 3), rel=0.08), \
        node.get_param("readout").value


def test_mirror_adds_the_shape_s_mirror_image(scene):
    _own(scene, [_row_of("Sphere", tx=1.0, mirror_x=True)])
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _volume(pts, tris) == pytest.approx(2 * 4.0 / 3.0 * np.pi * 0.125, rel=0.05)
    assert pts[:, 0].min() == pytest.approx(-1.5, abs=0.02)


def test_a_curve_is_a_tube_along_its_bezier(scene):
    node = _own(scene, [_row_of("Curve", curve="0,0,0  0,1,0  1,1,0  1,2,0", radius=0.1, radius_end=0.1)])
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris), node.get_param("readout").value
    assert pts[:, 1].min() == pytest.approx(-0.1, abs=0.03) and pts[:, 1].max() == pytest.approx(2.1, abs=0.03)
    assert np.ptp(pts[:, 2]) == pytest.approx(0.2, abs=0.03)


def test_a_chamfer_cuts_the_join_flat(scene):
    rows = [_row_of("Cube", sy=2.0), _row_of("Cube", tx=0.9, blend=0.3)]
    smooth = _own(scene, rows, prim_path="/smooth")
    rows[1]["blend_mode"] = "Chamfer"
    chamfer = _own(scene, rows, prim_path="/chamfer")
    vs = _volume(*_points(scene.get_stage(), "/smooth"))
    vc = _volume(*_points(scene.get_stage(), "/chamfer"))
    assert smooth is not chamfer and vc != pytest.approx(vs, rel=1e-3)
    assert 2.9 < vc < 3.2 and 2.9 < vs < 3.2     # 2 + 1, less their 0.1 overlap, plus the join's fill


def test_own_shapes_leave_their_field_as_a_note(scene):
    import json

    _own(scene, [_row_of("Torus"), _row_of("Curve", op="Subtract", mirror_z=True, blend_mode="Chamfer", blend=0.05)])
    note = json.loads(scene.get_stage().GetPrimAtPath("/sculpt").GetCustomDataByKey("sdf:field"))
    torus, curve = note["shapes"]
    assert torus["kind"] == "Torus" and torus["ring"] == pytest.approx(0.4) and torus["radius"] == pytest.approx(0.1)
    assert curve["kind"] == "Curve" and len(curve["ctrl"]) == 12 and curve["mirror"] == [False, False, True]
    assert curve["chamfer"] and curve["op"] == "Subtract"


def test_an_off_row_is_left_out(scene):
    _own(scene, [_row_of("Cube"), _row_of("Sphere", tx=3.0, on=False)])
    pts, _tris = _points(scene.get_stage(), "/sculpt")
    assert pts[:, 0].max() == pytest.approx(0.5, abs=0.02)


def test_the_buttons_add_a_shape_and_remove_the_one_being_edited(scene):
    node = _own(scene, [])
    module = _module()
    module._ADD["Sphere"](node, None, None)
    module._ADD["Torus"](node, None, None)
    rows = node.get_param("shapes")
    assert [rows.get_indexed_param("form", i).value for i in range(rows.size)] == ["Sphere", "Torus"]
    node.get_param("active").value = 0
    module._remove_shape(node, None, None)
    assert [rows.get_indexed_param("form", i).value for i in range(rows.size)] == ["Torus"]


def test_the_handle_moves_the_shape_being_edited_and_a_dot_picks_one(scene):
    node = _own(scene, [_row_of("Cube"), _row_of("Sphere", tx=2.0)])
    module = _module()
    names = [g.name for g in module.gizmos(node)]
    assert "move_1" in names
    assert module.gizmo_offset(node, "move_1") == pytest.approx((2.0, 0.0, 0.0))
    dots = module.gizmo_points(node, "pick")
    assert np.allclose(dots, [[0, 0, 0], [2, 0, 0]])
    assert module.gizmo_changed(node, "pick", "points 0")
    assert node.get_param("active").value == 0
    module.gizmo_changed(node, "move_0", Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.0, 1.5, 0.0)))
    rows = node.get_param("shapes")
    assert rows.get_indexed_param("ty", 0).value == pytest.approx(1.5)
    pts, _tris = _points(scene.get_stage(), "/sculpt")
    assert pts[:, 1].max() == pytest.approx(2.0, abs=0.03)


def test_a_mesh_row_moves_its_shape_on_about_its_middle(scene):
    _shape(scene, "a", at=(5.0, 0.0, 0.0))
    node = _sculpt(scene, blend=0.0)
    rows = node.get_param("shapes")
    assert rows.get_indexed_param("form", 0).value == "Mesh"
    rows.get_indexed_param("sy", 0).value = 2.0
    pts, _tris = _points(scene.get_stage(), "/sculpt")
    assert np.ptp(pts[:, 1]) == pytest.approx(2.0 * np.ptp(_points(scene.get_stage(), "/sculpt_shapes/a")[0][:, 1]), rel=0.05)
    assert (pts[:, 0].min() + pts[:, 0].max()) / 2 == pytest.approx(5.0, abs=0.05)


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


def test_a_named_row_says_its_name_and_a_click_on_its_part_picks_it(scene):
    node = _own(scene, [_row_of("Cube", name="mug"), _row_of("Sphere", name="ear", tx=1.0, sx=0.6, sy=0.6, sz=0.6)])
    group = node.get_param("shapes").proxy_params[1]
    assert group.label.startswith("1  ear  Add")
    from usd_chunks.gizmo import runtime

    kind, points, corners, whose = runtime.handle_elements(node, "pick")
    whose = np.asarray(whose)
    assert kind == "faces" and len(corners) == 3 * len(whose)
    middles = np.asarray(points)[np.asarray(corners).reshape(-1, 3)].mean(axis=1)
    assert np.all(whose[middles[:, 0] > 1.1] == 1)      # the far side of the ear: the ear
    assert np.all(whose[middles[:, 0] < -0.3] == 0)     # the far side of the mug: the mug
    assert set(whose.tolist()) == {0, 1}


def test_a_drag_meshes_rough_and_the_release_in_full(scene):
    node = _own(scene, [_row_of("Sphere")], resolution=160)
    full = len(_points(scene.get_stage(), "/sculpt")[1])
    node.start_gizmo()
    node.get_param("shapes").get_indexed_param("tx", 0).value = 0.5
    rough = len(_points(scene.get_stage(), "/sculpt")[1])
    node.stop_gizmo()
    after = len(_points(scene.get_stage(), "/sculpt")[1])
    assert rough < 0.3 * full and after == pytest.approx(full, rel=0.05)


def test_materials_make_face_subsets_coloured_and_a_cut_takes_its_neighbour_s(scene):
    rows = [_row_of("Cube", material="plastic", color=(0.1, 0.1, 0.1), sx=2.0),
            _row_of("Sphere", material="rubber", color=(0.8, 0.2, 0.2), tx=1.0, sx=0.8, sy=0.8, sz=0.8),
            _row_of("Cube", op="Subtract", tx=-1.0, sx=0.2)]          # a cut, no material: the plastic's
    _own(scene, rows)
    mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/sculpt"))
    subsets = {s.GetPrim().GetName(): s for s in UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind")}
    assert set(subsets) == {"plastic", "rubber"}
    pts, tris = _points(scene.get_stage(), "/sculpt")
    middles = pts[tris].mean(axis=1)
    rubber = np.asarray(subsets["rubber"].GetIndicesAttr().Get())
    plastic = np.asarray(subsets["plastic"].GetIndicesAttr().Get())
    assert len(rubber) + len(plastic) == len(tris)
    assert middles[rubber][:, 0].min() > 0.3                   # the ball's faces, out to the right
    assert np.all(middles[plastic][:, 0] < 1.2)
    colors = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").Get())
    assert colors.shape == (len(tris), 3) and np.allclose(colors[rubber[0]], (0.8, 0.2, 0.2))


def test_one_material_on_every_face_makes_no_subset(scene):
    """A subset of every face says nothing: the one material binds to the mesh itself."""
    node = _own(scene, [_row_of("Cube", material="steel"), _row_of("Sphere", op="Subtract", ty=0.5, material="steel")])
    mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/sculpt"))
    assert not UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind")
    assert not mesh.GetPrim().GetChildren()
    assert "subsets" not in node.get_param("readout").value


def test_materials_as_meshes_makes_a_mesh_each(scene):
    rows = [_row_of("Cube", material="plastic"), _row_of("Sphere", material="rubber", tx=0.8, sx=0.6, sy=0.6, sz=0.6)]
    _own(scene, rows, parts="Meshes")
    stage = scene.get_stage()
    assert stage.GetPrimAtPath("/sculpt").IsA(UsdGeom.Xform)
    assert {c.GetName() for c in stage.GetPrimAtPath("/sculpt").GetChildren()} == {"plastic", "rubber"}
    assert len(_points(stage, "/sculpt/rubber")[1]) > 50


def _tube_everywhere(m, q, ctrl, r0, r1):
    """Every piece of the tube worked out at every point: what sdf_tube's skipping must match."""
    knots = m.bezier(ctrl, np.linspace(0.0, 1.0, m.CURVE_SEGMENTS + 1))
    ends = m.tube_radii(r0, r1, None, m.CURVE_SEGMENTS)
    return np.min([m.sdf_round_cone(q, knots[i], knots[i + 1], ends[i], ends[i + 1])
                   for i in range(m.CURVE_SEGMENTS)], axis=0)


@pytest.mark.parametrize("spread", ["box", "line"])
def test_a_tube_skipping_pieces_is_the_tube_worked_out_everywhere(spread):
    m = _module()
    ctrl = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [2.0, -1.0, 1.0], [3.0, 0.5, 2.0]])
    rng = np.random.default_rng(3)
    if spread == "box":
        q = rng.uniform(-1.0, 4.0, (100000, 3))
    else:   # points along a line, a hair off it: a ray through a twisted Curve
        t = rng.uniform(0.0, 1.0, (100000, 1))
        q = np.array([-1.0, -1.0, 0.0]) + t * np.array([5.0, 3.0, 2.0]) + rng.normal(0.0, 1e-7, (100000, 3))
    assert np.allclose(m.sdf_tube(q, ctrl, 0.05, 0.2), _tube_everywhere(m, q, ctrl, 0.05, 0.2), atol=1e-12)


def test_a_curve_with_a_radius_on_each_point_swells_between_them(scene):
    # Straight up Y, thin at the ends and fat in the middle: the radius eases along as a
    # Bezier through 0.05, 0.3, 0.3, 0.05, so 0.2375 at the middle.
    curve = "0,-0.6,0,0.05  0,-0.2,0,0.3  0,0.2,0,0.3  0,0.6,0,0.05"
    _own(scene, [_row_of("Curve", curve=curve)], resolution=120)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    middle = pts[np.abs(pts[:, 1]) < 0.02]
    assert np.hypot(middle[:, 0], middle[:, 2]).max() == pytest.approx(0.2375, abs=0.015)
    near_end = pts[np.abs(pts[:, 1] - 0.55) < 0.01]
    assert np.hypot(near_end[:, 0], near_end[:, 2]).max() < 0.12     # a cone tangent to the balls: a little over the axis radius
    m = _module()
    ctrl, radii = m.parse_curve(curve)
    assert ctrl.shape == (4, 3) and np.allclose(radii, [0.05, 0.3, 0.3, 0.05])
    assert m.parse_curve("0,0,0 0,1,0 1,1,0 1,2,0")[1] is None      # without: Radius and Radius End


def test_a_round_cone_is_two_balls_and_the_cone_tangent_to_both():
    m = _module()
    a, b = np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    q = np.random.default_rng(5).uniform(-1.5, 2.5, (4000, 3))
    # Equal radii: a capsule.
    h = np.clip(q[:, 1], 0.0, 1.0)
    capsule = np.linalg.norm(q - h[:, None] * (b - a), axis=1) - 0.2
    assert np.allclose(m.sdf_round_cone(q, a, b, 0.2, 0.2), capsule, atol=1e-9)
    # A steep one: right on its axis past each end, the end ball's distance.
    d = m.sdf_round_cone(np.array([[0.0, -1.0, 0.0], [0.0, 2.0, 0.0]]), a, b, 0.4, 0.05)
    assert np.allclose(d, [1.0 - 0.4, 1.0 - 0.05])
    # The side is the tangent cone: a point out from the middle is that far off its slanted line.
    s = (0.4 - 0.05) / 1.0                            # sin of the half angle * length / length
    cos = np.sqrt(1.0 - s * s)
    point = np.array([[1.0, 0.5, 0.0]])
    # Distance to the cone's side line, through the balls' tangent points.
    t0 = np.array([0.4 * cos, 0.4 * s, 0.0])
    t1 = b + np.array([0.05 * cos, 0.05 * s, 0.0])
    u = (t1 - t0) / np.linalg.norm(t1 - t0)
    v = point[0] - t0
    side = np.linalg.norm(v - (v @ u) * u)
    assert m.sdf_round_cone(point, a, b, 0.4, 0.05)[0] == pytest.approx(side, abs=1e-9)


def test_an_extrude_region_moves_the_surface_inside_it_out_or_in(scene):
    # A long rod up Y; a thin slab across its middle pushes a sharp ring out, one lower presses a groove in.
    rod = _row_of("Cylinder", sx=0.4, sy=2.0, sz=0.4)
    ring = _row_of("Cube", op="Extrude", distance=0.1, sx=1.0, sy=0.1, sz=1.0)
    groove = _row_of("Cube", op="Extrude", distance=-0.05, ty=-0.5, sx=1.0, sy=0.1, sz=1.0)
    _own(scene, [rod, ring, groove], resolution=160)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    across = np.hypot(pts[:, 0], pts[:, 2])

    def at(y):
        return across[np.abs(pts[:, 1] - y) < 0.01].max()

    assert at(0.0) == pytest.approx(0.3, abs=0.01)           # the ring: 0.2 + 0.1
    assert at(-0.5) == pytest.approx(0.15, abs=0.01)         # the groove: 0.2 - 0.05
    assert at(0.5) == pytest.approx(0.2, abs=0.01)           # the rod as it was
    assert at(0.08) == pytest.approx(0.2, abs=0.01)          # sharp: the ring stops at the slab


def _parts(tris):
    """How many separate pieces a triangle mesh is in."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = int(tris.max()) + 1
    a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)))[0]


def test_an_array_makes_copies_along_its_step_and_in_rows(scene):
    box = _row_of("Cube", sx=0.2, sy=0.2, sz=0.2, count=4, step_x=0.5, count2=2, step2_z=0.6)
    _own(scene, [box], resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    assert _parts(tris) == 8
    assert _volume(pts, tris) == pytest.approx(8 * 0.2 ** 3, rel=0.03)
    assert pts.min(axis=0)[[0, 2]] == pytest.approx([-0.1, -0.1], abs=0.01)
    assert pts.max(axis=0)[[0, 2]] == pytest.approx([1.6, 0.7], abs=0.01)


def test_an_array_turned_about_y_makes_a_ring(scene):
    leg = _row_of("Cylinder", tx=1.0, sx=0.2, sy=1.0, sz=0.2, count=4, turn=90.0)
    _own(scene, [leg], resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _parts(tris) == 4
    for x, z in ((1, 0), (0, -1), (-1, 0), (0, 1)):
        near = np.hypot(pts[:, 0] - x, pts[:, 2] - z)
        assert near.min() < 0.11 and np.sort(near)[50] < 0.11    # a leg stands there


def test_a_closed_revolve_profile_is_the_solid_it_spins(scene):
    # Every corner given twice: a cylinder half a unit round and one tall.
    profile = "0,-0.5 0,-0.5 0.5,-0.5 0.5,-0.5 0.5,0.5 0.5,0.5 0,0.5 0,0.5 0,-0.5"
    _own(scene, [_row_of("Revolve", curve=profile)], resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    assert _volume(pts, tris) == pytest.approx(np.pi * 0.25, rel=0.02)
    assert np.hypot(pts[:, 0], pts[:, 2]).max() == pytest.approx(0.5, abs=0.01)


def test_an_open_revolve_profile_is_a_wall_round_it(scene):
    # A quarter circle from the bottom of the axis to the rim: a half-ball bowl, its wall 0.04 thick.
    a = np.radians(np.linspace(-90, 0, 7))
    profile = "  ".join(f"{0.5 * np.cos(t):.4f},{0.5 * np.sin(t):.4f}" for t in a)
    _own(scene, [_row_of("Revolve", curve=profile, radius=0.02)], resolution=160)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    r = np.linalg.norm(pts, axis=1)
    below = pts[:, 1] < -0.05                      # away from the rounded rim
    assert np.abs(r[below] - 0.5).max() < 0.03     # both faces of the wall
    assert (r[below] < 0.49).any() and (r[below] > 0.51).any()
    assert pts[:, 1].max() == pytest.approx(0.02, abs=0.01)    # open at the top: the rim's round


def test_the_field_note_carries_arrays_and_profiles(scene):
    import importlib

    m = importlib.import_module("chunks.modelling.sdf_sculpt")
    rows = [_row_of("Revolve", curve="0,0 0.4,0.05 0.5,0.3", radius=0.02),
            _row_of("Cube", op="Subtract", blend=0.01, ty=0.3, sx=0.06, sy=0.2, sz=0.2, count=6, turn=60.0,
                    tx=0.5),
            _row_of("Sphere", ty=0.2, sx=0.12, sy=0.12, sz=0.12, tx=0.1, count=2, step_z=0.15, count2=2,
                    step2_x=-0.2, blend=0.02)]
    _own(scene, rows, resolution=128)
    stage = scene.get_stage()
    note = _note(stage)
    assert note is not None
    revolve, cuts, balls = note["shapes"]
    assert revolve["kind"] == "Revolve" and revolve["closed"] is False and len(revolve["profile"]) % 2 == 0
    assert cuts["array"]["count"] == 6 and cuts["array"]["turn"] == 60.0
    assert balls["array"]["count2"] == 2

    pts, _tris = _points(stage, "/sculpt")
    d = np.full(len(pts), 1.0e6)
    for s in note["shapes"]:
        shape = {**s, "rot": np.asarray(s["rot"]).reshape(3, 3), "t": np.asarray(s["t"]),
                 "scale": np.asarray(s["scale"])}
        if "profile" in s:
            shape["profile"] = np.asarray(s["profile"]).reshape(-1, 2)
        d = m.join_of(s)(d, m.shape_field(shape, pts), s["blend"])
    assert np.abs(d).max() < note["voxel"]


@pytest.mark.parametrize("profile", [
    "0,-0.5 0,-0.5 0.5,-0.5 0.5,-0.5 0.5,0.5 0.5,0.5 0,0.5 0,0.5 0,-0.5",   # a cylinder: corners, the axis
    "0,0 0.3,0.1 0.2,0.4 0.35,0.6 0,0.8 0,0",                                # a wavy solid on the axis
    "0.1,0 0.3,0 0.3,0.2 0.1,0.2 0.1,0",                                     # a ring off it
    "0,0.004  0.1,0.004  0.1,0.004  0.11,0.02  0.11,0.16  0.115,0.17",       # open: a pot's wall
])
def test_a_profile_measured_in_bins_is_the_profile_measured_everywhere(profile):
    import importlib

    m = importlib.import_module("chunks.modelling.sdf_sculpt")
    pts, closed = m.parse_profile(profile)
    line = m.smooth_profile(pts, closed)
    rng = np.random.default_rng(1)
    p = np.stack([rng.uniform(0, 0.6, 100000), rng.uniform(-0.7, 0.9, 100000)], axis=1)
    d, inside = m.profile_distance(p, line, closed)
    a, b = (line, np.roll(line, -1, 0)) if closed else (line[:-1], line[1:])
    surface = ~((np.abs(a[:, 0]) < 1e-9) & (np.abs(b[:, 0]) < 1e-9))
    every = np.full(len(p), np.inf)
    for x, y in zip(a[surface], b[surface]):
        e = y - x
        h = np.clip(((p - x) @ e) / max(e @ e, 1e-30), 0.0, 1.0)
        every = np.minimum(every, np.linalg.norm(p - x - h[:, None] * e, axis=1))
    assert np.abs(d - every).max() < 1e-12
    if closed:
        crossings = m.sdf_polygon(p, [line]) < 0
        assert np.array_equal(inside[every > 1e-9], crossings[every > 1e-9])


def test_ctrl_c_and_ctrl_v_over_the_dots_paste_a_copy_after_it_that_follows_the_mouse(scene):
    import importlib

    from usd_chunks.gizmo import runtime as gz

    m = importlib.import_module("chunks.modelling.sdf_sculpt")

    def rows_of(node):
        return [m._row(node, i) for i in range(m._rows(node).size)]

    node = _own(scene, [_row_of("Cube", name="fin", sx=0.2, tx=1.0), _row_of("Sphere", ty=1.0)], active=0)
    assert gz.handle_keys(node, "pick") == ["CTRL+C", "CTRL+V"]
    assert gz.press_key(node, "pick", "CTRL+C") is None
    node.start_gizmo()
    drag = gz.press_key(node, "pick", "ctrl+v")
    assert drag["kind"] == "move" and drag["start"] == (1.0, 0.0, 0.0)
    assert drag["params"] == ("shapes.tx[1]", "shapes.ty[1]", "shapes.tz[1]")
    rows = rows_of(node)
    assert [r["name"] for r in rows] == ["fin", "fin copy", ""]           # right after the one copied
    assert rows[1]["sx"] == pytest.approx(0.2) and node.get_param("active").value == 1
    gz.apply_key(node, "pick", drag["params"], (1.0, 0.5, 0.0))
    gz.end_key(node, "pick", "CTRL+V", True)
    node.stop_gizmo()
    assert rows_of(node)[1]["ty"] == pytest.approx(0.5)

    node.start_gizmo()
    gz.press_key(node, "pick", "CTRL+V")
    assert len(rows_of(node)) == 4
    gz.end_key(node, "pick", "CTRL+V", False)                             # Esc: no paste
    node.stop_gizmo()
    assert [r["name"] for r in rows_of(node)] == ["fin", "fin copy", ""]
    assert node.get_param("active").value == 1


# -- Deform, Groove, Avoid and Group ---------------------------------------------------------


def _sculpt_module():
    import importlib

    return importlib.import_module("chunks.modelling.sdf_sculpt")


def test_elongate_stretches_a_sphere_to_a_capsule_its_round_kept(scene):
    _own(scene, [_row_of("Sphere", elongate_y=1.0)], resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    assert pts.min(axis=0) == pytest.approx([-0.5, -1.0, -0.5], abs=0.01)
    assert pts.max(axis=0) == pytest.approx([0.5, 1.0, 0.5], abs=0.01)
    assert _volume(pts, tris) == pytest.approx(4.0 / 3.0 * np.pi * 0.125 + np.pi * 0.25, rel=0.02)


def test_twist_turns_the_top_of_a_bar_and_keeps_its_volume(scene):
    _own(scene, [_row_of("Cube", sy=2.0, twist=90.0)], resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    assert _volume(pts, tris) == pytest.approx(2.0, rel=0.03)

    def widest(y):
        return np.abs(pts[np.abs(pts[:, 1] - y) < 0.02][:, 0]).max()

    assert widest(0.0) == pytest.approx(0.5, abs=0.01)           # untwisted in the middle
    assert widest(0.9) == pytest.approx(0.705, abs=0.02)         # turned 40.5 degrees: its corner out


def test_bend_curves_a_rod_into_a_u(scene):
    _own(scene, [_row_of("Cylinder", sx=0.2, sz=0.2, sy=2.0, bend=180.0)], resolution=160)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    r = 2.0 / np.pi                                              # a half circle 2 long
    assert pts[:, 0].min() == pytest.approx(-0.1, abs=0.01)
    assert pts[:, 0].max() == pytest.approx(r, abs=0.015)        # both ends face +X, on the line x = r
    assert pts[:, 1].max() == pytest.approx(r + 0.1, abs=0.015)
    assert _volume(pts, tris) == pytest.approx(np.pi * 0.01 * 2.0, rel=0.05)    # Pappus: unchanged


def test_taper_narrows_the_top_and_widens_the_bottom(scene):
    _own(scene, [_row_of("Cube", taper=0.5)], resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)

    def widest(y):
        return np.abs(pts[np.abs(pts[:, 1] - y) < 0.01][:, 0]).max()

    assert widest(0.45) == pytest.approx(0.5 * 0.55, abs=0.01)
    assert widest(-0.45) == pytest.approx(0.5 * 1.45, abs=0.01)
    assert _volume(pts, tris) == pytest.approx((1.5 ** 3 - 0.5 ** 3) / 3.0, rel=0.03)


def test_noise_moves_a_sphere_s_surface_in_and_out_by_at_most_its_amount(scene):
    _own(scene, [_row_of("Sphere", noise=0.03, noise_size=0.1)], resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    r = np.linalg.norm(pts, axis=1) - 0.5
    voxel = _note(scene.get_stage())["voxel"]
    assert np.abs(r).max() <= 0.03 + voxel
    assert r.std() > 0.005 and r.min() < -0.01 and r.max() > 0.01


def test_value_noise_is_smooth_and_the_same_each_time():
    m = _sculpt_module()
    p = np.random.default_rng(1).uniform(-50, 50, size=(2000, 3))
    a = m.fbm(p)
    assert np.array_equal(a, m.fbm(p))
    assert np.abs(a).max() <= 1.0 and a.std() > 0.1
    # whole-numbered points take their lattice values, negative ones included
    assert m.value_noise(np.array([[-3.0, 2.0, -7.0]]))[0] == pytest.approx(
        (int(m._hash3(*(np.array([v], dtype=np.uint32) for v in (2 ** 32 - 3, 2, 2 ** 32 - 7)))[0]) >> 8)
        * 2.0 / 2 ** 24 - 1.0)
    step = np.abs(m.fbm(p + 1e-4) - a).max()
    assert step < 0.01


def test_a_groove_cuts_a_channel_along_the_seam(scene):
    rows = [_row_of("Cube"), _row_of("Cube", tx=0.8, sy=0.6, blend=0.06, blend_mode="Groove")]
    _own(scene, rows, resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    # where A's +X face meets B's top (x 0.5, y 0.3): solid when sharp, a channel now
    inside = (pts[:, 0] > 0.44) & (pts[:, 0] < 0.49) & (pts[:, 1] > 0.24) & (pts[:, 1] < 0.29) & (np.abs(pts[:, 2]) < 0.2)
    assert inside.any()
    rows[1]["blend_mode"] = "Smooth"
    rows[1]["blend"] = 0.0
    _own(scene, rows, resolution=128, prim_path="/sharp")
    sharp, _ = _points(scene.get_stage(), "/sharp")
    inside = ((sharp[:, 0] > 0.44) & (sharp[:, 0] < 0.49) & (sharp[:, 1] > 0.24) & (sharp[:, 1] < 0.29)
              & (np.abs(sharp[:, 2]) < 0.2))
    assert not inside.any()


@pytest.mark.parametrize("avoid, sharp", [("floor", True), ("something else", False)])
def test_avoid_keeps_a_blend_off_the_rows_it_names(scene, avoid, sharp):
    rows = [_row_of("Cube", name="floor", sx=2.0, sy=0.2, sz=2.0),
            _row_of("Cylinder", ty=0.5, sx=0.2, sz=0.2, blend=0.2, avoid=avoid)]
    _own(scene, rows, resolution=128)
    pts, _tris = _points(scene.get_stage(), "/sculpt")
    near = (pts[:, 1] > 0.12) & (pts[:, 1] < 0.14) & (np.hypot(pts[:, 0], pts[:, 2]) < 0.6)
    widest = np.hypot(pts[near, 0], pts[near, 2]).max()
    if sharp:
        assert widest == pytest.approx(0.1, abs=0.01)
    else:
        assert widest > 0.15


def test_a_group_is_fused_first_then_joined_as_one_by_its_first_row(scene):
    # A hole with a countersink: the cylinder and the ball added together, then subtracted whole.
    rows = [_row_of("Cube", sx=2.0, sy=2.0, sz=2.0),
            _row_of("Cylinder", group="hole", op="Subtract", sx=0.4, sz=0.4, sy=3.0),
            _row_of("Sphere", group="hole", ty=1.0, sx=0.8, sy=0.8, sz=0.8)]
    node = _own(scene, rows, resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    assert pts[:, 1].max() == pytest.approx(1.0, abs=0.01)           # the ball cut, not added on top
    r = np.hypot(pts[:, 0], pts[:, 2])
    countersink = (np.abs(pts[:, 1] - 0.9) < 0.01) & (r < 0.5)
    assert r[countersink].min() == pytest.approx(np.sqrt(0.16 - 0.01), abs=0.01)
    label = _sculpt_module()._row_label({**rows[1], "name": "", "on": True, "blend_mode": "Smooth"}, 1)
    assert label.startswith("1  [hole] Cylinder 1  Subtract"), (label, node.get_param("readout").value)


def test_the_field_note_carries_deforms_grooves_avoids_and_groups(scene):
    m = _sculpt_module()
    rows = [_row_of("Cube", name="body", sy=0.6, bevel=0.05, twist=30.0),
            _row_of("Cylinder", name="pipe", tx=0.6, sx=0.2, sz=0.2, bend=60.0, blend=0.05, blend_mode="Groove"),
            _row_of("Sphere", tx=-0.4, ty=0.3, sx=0.4, sy=0.4, sz=0.4, noise=0.02, noise_size=0.08, blend=0.1,
                    avoid="pipe"),
            _row_of("Cylinder", group="hole", op="Subtract", blend=0.03, sx=0.15, sz=0.15, sy=2.0, elongate_x=0.2),
            _row_of("Sphere", group="hole", ty=0.3, sx=0.3, sy=0.3, sz=0.3, taper=0.3, blend=0.02)]
    _own(scene, rows, resolution=128)
    stage = scene.get_stage()
    note = _note(stage)
    assert note is not None
    shapes = note["shapes"]
    assert shapes[0]["deform"]["twist"] > 0 and shapes[1]["mode"] == "Groove"
    assert shapes[2]["avoid"] == [1]
    assert shapes[3]["group"] == shapes[4]["group"] and "group" not in shapes[2]
    pts, _tris = _points(stage, "/sculpt")
    assert np.abs(m.note_distance(note, pts)).max() < note["voxel"]


def test_an_array_turns_about_the_axis_and_pivot_it_names(scene):
    # Spokes in a wheel facing +Z, its hub at (1, 2, 0): a thin box from the hub out, 8 round Z.
    spoke = _row_of("Cube", tx=1.25, ty=2.0, sx=0.5, sy=0.04, sz=0.04, count=8, turn=45.0, turn_axis="Z",
                    pivot_x=1.0, pivot_y=2.0)
    _own(scene, [spoke], resolution=128)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    assert pts.min(axis=0) == pytest.approx([0.5, 1.5, -0.02], abs=0.02)
    assert pts.max(axis=0) == pytest.approx([1.5, 2.5, 0.02], abs=0.02)
    note = _note(scene.get_stage())
    assert note["shapes"][0]["array"]["axis"] == "Z" and note["shapes"][0]["array"]["pivot"] == [1.0, 2.0, 0.0]
    assert np.abs(_sculpt_module().note_distance(note, pts)).max() < note["voxel"]


def test_a_turn_about_x_through_its_pivot(scene):
    m = _sculpt_module()
    shape = {"kind": "Sphere", "rot": np.eye(3), "t": np.array([0.0, 1.0, 0.0]), "scale": np.ones(3), "radius": 0.1,
             "array": {"count": 4, "step": [0, 0, 0], "turn": 90.0, "axis": "X", "pivot": [0.0, 0.0, 0.0],
                       "count2": 1, "step2": [0, 0, 0]}}
    ts = np.array([c["t"] for c in m.arrayed(shape)])
    assert ts == pytest.approx(np.array([[0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]]), abs=1e-9)


# -- the sparse grid ------------------------------------------------------------------------


def _mixed_rows():
    """A bit of everything the sparse grid must join as the dense one does."""
    return [
        _row_of("Cube", sx=1.2, sy=0.8, sz=1.0, bevel=0.05),
        _row_of("Sphere", tx=0.6, ty=0.3, sx=0.7, sy=0.7, sz=0.7, blend=0.1),
        _row_of("Cylinder", op="Subtract", blend=0.03, ty=0.2, sx=0.15, sy=2.0, sz=0.15, count=5, turn=72.0,
                tx=0.3),
        _row_of("Cube", op="Extrude", distance=-0.03, ty=-0.2, sx=2.0, sy=0.08, sz=2.0),
        _row_of("Cylinder", group="hole", op="Subtract", tz=0.3, sx=0.2, sz=0.2, sy=3.0),
        _row_of("Sphere", group="hole", tz=0.3, ty=0.4, sx=0.12, sy=0.12, sz=0.12),
        _row_of("Torus", ty=-0.4, sx=1.4, sy=1.4, sz=1.4, radius=0.03, twist=40.0, blend=0.05),
        _row_of("Cube", op="Intersect", blend=0.02, sx=2.4, sy=1.4, sz=2.4),
    ]


def test_the_sparse_grid_makes_the_dense_grids_surface(scene, monkeypatch):
    sculpt = _sculpt_module()
    _own(scene, _mixed_rows(), resolution=120)
    dense_pts, dense_tris = _points(scene.get_stage(), "/sculpt")
    monkeypatch.setattr(sculpt, "SPARSE_FROM", 0)
    _own(scene, _mixed_rows(), resolution=120, prim_path="/sparse")
    pts, tris = _points(scene.get_stage(), "/sparse")
    assert _is_closed(tris)
    assert len(tris) == pytest.approx(len(dense_tris), rel=0.01)
    assert _volume(pts, tris) == pytest.approx(_volume(dense_pts, dense_tris), rel=1e-4)
    assert pts.min(axis=0) == pytest.approx(dense_pts.min(axis=0), abs=1e-6)
    assert pts.max(axis=0) == pytest.approx(dense_pts.max(axis=0), abs=1e-6)


def test_a_sparse_grid_goes_finer_than_a_dense_one_can(scene):
    sculpt = _sculpt_module()
    # A wheel's spokes: half a millimetre on a metre -- past MAX_VOXELS dense, fine sparse.
    rows = [_row_of("Torus", sx=1.0, sy=1.0, sz=1.0, radius=0.02, rx=90.0),
            _row_of("Cylinder", ty=0.22, sx=0.003, sy=0.44, sz=0.003, count=16, turn=22.5, turn_axis="Z")]
    node = _own(scene, rows, resolution=1400)
    assert "capped" not in node.get_param("readout").value
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    # The spokes are there, all the way in: points near the hub.
    assert (np.hypot(pts[:, 0], pts[:, 1]) < 0.05).sum() > 50
    assert sculpt.SPARSE_FROM < 1400 ** 3


# -- Sharp: dual contouring -----------------------------------------------------------------


def _welded_closed(pts, tris):
    """Closed once the vertices a crease split are one again."""
    _u, first, inverse = np.unique(np.round(pts, 9), axis=0, return_index=True, return_inverse=True)
    return _is_closed(inverse.reshape(-1)[tris])


def test_sharp_keeps_a_cube_s_corners_where_smooth_rounds_them(scene):
    rows = [_row_of("Cube", sx=1.0, sy=1.0, sz=1.0, rx=20.0, ry=30.0)]
    _own(scene, rows, resolution=40)
    smooth, _t = _points(scene.get_stage(), "/sculpt")
    _own(scene, rows, resolution=40, surface="Sharp", prim_path="/sharp")
    pts, tris = _points(scene.get_stage(), "/sharp")
    assert _welded_closed(pts, tris)
    assert _volume(pts, tris) == pytest.approx(1.0, rel=0.005)
    # The cube's corners: the sharp mesh reaches them, marching cubes stops short.
    m = _sculpt_module()
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_euler("xyz", [20.0, 30.0, 0.0], degrees=True).as_matrix()
    world = corners @ rot.T
    near_sharp = np.min(np.linalg.norm(pts[None] - world[:, None], axis=2), axis=1)
    near_smooth = np.min(np.linalg.norm(smooth[None] - world[:, None], axis=2), axis=1)
    voxel = 1.0 / 40
    # Dual contouring reaches a corner to a fraction of a cell (less when one cell holds it whole);
    # marching cubes cuts every corner by about a cell.
    assert near_sharp.max() < 0.35 * voxel, near_sharp / voxel
    assert near_sharp.max() < 0.5 * near_smooth.min(), (near_sharp / voxel, near_smooth / voxel)
    assert m is not None


def test_sharp_cuts_and_blends_stay_closed_and_keep_their_volume(scene):
    rows = [_row_of("Cube", sx=1.2, sy=0.8, sz=1.0),
            _row_of("Cylinder", op="Subtract", sx=0.3, sy=2.0, sz=0.3),
            _row_of("Sphere", tx=0.6, ty=0.4, sx=0.5, sy=0.5, sz=0.5, blend=0.1)]
    _own(scene, rows, resolution=96)
    dense_pts, dense_tris = _points(scene.get_stage(), "/sculpt")
    _own(scene, rows, resolution=96, surface="Sharp", prim_path="/sharp")
    pts, tris = _points(scene.get_stage(), "/sharp")
    assert _welded_closed(pts, tris)
    assert _volume(pts, tris) == pytest.approx(_volume(dense_pts, dense_tris), rel=0.01)


def test_simplify_merges_a_flat_face_s_cells_and_keeps_its_corners_and_closure(scene):
    rows = [_row_of("Cube", sx=1.0, sy=1.0, sz=1.0, rx=20.0, ry=30.0),
            _row_of("Cylinder", op="Subtract", sx=0.4, sy=2.0, sz=0.4)]
    _own(scene, rows, resolution=64, surface="Sharp", simplify=0.0)
    full_pts, full_tris = _points(scene.get_stage(), "/sculpt")
    _own(scene, rows, resolution=64, surface="Sharp", simplify=0.05, prim_path="/merged")
    pts, tris = _points(scene.get_stage(), "/merged")
    assert _welded_closed(pts, tris)
    assert len(tris) < 0.5 * len(full_tris), (len(tris), len(full_tris))
    assert _volume(pts, tris) == pytest.approx(_volume(full_pts, full_tris), rel=0.003)
    # Still on the surface: every merged vertex near one of the full mesh's.
    from scipy.spatial import cKDTree
    assert cKDTree(full_pts).query(pts)[0].max() < 2.0 / 64


def test_the_cache_key_follows_the_shapes_read_from_the_stage_and_skips_drags(scene, monkeypatch):
    m = _sculpt_module()
    own = _own(scene, [_row_of("Cube")], prim_path="/own")
    assert m.cache_key(own) == ()   # its own rows only: the params are the whole key

    _prim_shape(scene, "box", "Cube")
    node = _sculpt(scene, resolution=48)
    before = m.cache_key(node)
    assert before and before == m.cache_key(node)
    UsdGeom.XformCommonAPI(scene.get_stage().GetPrimAtPath("/sculpt_shapes/box")).SetTranslate(Gf.Vec3d(0.3, 0, 0))
    assert m.cache_key(node) != before

    monkeypatch.setattr(chunk, "preview_cook", lambda _node: True)
    assert m.cache_key(node) is None


def test_going_back_to_a_sculpt_cooked_before_reads_it_back_from_the_cook_cache(scene, tmp_path, monkeypatch):
    """The in-memory cache holds only the last cook; going back to earlier rows (an undo, a
    row turned off and on) reads that cook back from disk instead of fusing again."""
    from usd_chunks import cook_cache

    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cook_cache"))
    monkeypatch.delenv(cook_cache.ENV, raising=False)
    monkeypatch.setattr(cook_cache, "_MIN_COOK_S", 0.0)
    assert _sculpt_module().config().cache_cook
    node = _own(scene, [_row_of("Cube"), _row_of("Sphere", op="Subtract", ty=0.5)], resolution=40)
    first = _points(scene.get_stage(), "/sculpt")
    fused = []
    # Count fuses in each copy of the module: the registry loads it under its own name.
    for mod in [v for k, v in sys.modules.items() if k.endswith("sdf_sculpt") and hasattr(v, "fuse")]:
        monkeypatch.setattr(mod, "fuse", (lambda real: lambda *a, **k: fused.append(1) or real(*a, **k))(mod.fuse))
    node.get_param("resolution").value = 44
    assert fused, "a new resolution fuses"
    fused.clear()
    node.get_param("resolution").value = 40
    assert not fused                # read back, not fused again
    again = _points(scene.get_stage(), "/sculpt")
    assert np.array_equal(first[0], again[0]) and np.array_equal(first[1], again[1])


# -- Outline and Text ----------------------------------------------------------------------

_SQUARE = "-0.5,-0.5  0.5,-0.5  0.5,0.5  -0.5,0.5"


def test_an_outline_is_its_plan_pushed_scale_z_deep(scene):
    _own(scene, [_row_of("Outline", curve=_SQUARE, sz=0.2)], resolution=120)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    assert _volume(pts, tris) == pytest.approx(0.2, rel=0.02)
    assert np.abs(pts[:, 2]).max() == pytest.approx(0.1, abs=0.01)


def test_an_outline_rounds_each_corner_by_its_own_radius_and_scale_stretches_it(scene):
    r = 0.2
    rounded = "  ".join(f"{x},{y},{r}" for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)))
    _own(scene, [_row_of("Outline", curve=rounded, sx=2.0, sz=0.2)], resolution=160)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    area = 2.0 - (4.0 - np.pi) * r * r              # stretched first, then rounded: corners stay round
    assert _volume(pts, tris) == pytest.approx(area * 0.2, rel=0.02)
    assert np.abs(pts[:, 0]).max() == pytest.approx(1.0, abs=0.01)
    # nothing out at the corner: it is a quarter circle
    cx, cy = np.abs(pts[:, 0]) - (1.0 - r), np.abs(pts[:, 1]) - (0.5 - r)
    corner = (cx > 0) & (cy > 0)
    assert corner.any() and np.hypot(cx[corner], cy[corner]).max() < r + 0.01


def test_a_loop_inside_an_outline_is_a_hole(scene):
    hole = "-0.2,-0.2  0.2,-0.2  0.2,0.2  -0.2,0.2"
    _own(scene, [_row_of("Outline", curve=f"{_SQUARE} | {hole}", sz=0.2)], resolution=160)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris)
    assert _volume(pts, tris) == pytest.approx((1.0 - 0.16) * 0.2, rel=0.03)


def test_bevel_rounds_an_outlines_faces_and_keeps_its_outline(scene):
    _own(scene, [_row_of("Outline", curve=_SQUARE, sz=0.2, bevel=0.05)], resolution=160)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert np.abs(pts[:, 0]).max() == pytest.approx(0.5, abs=0.01)
    assert np.abs(pts[:, 2]).max() == pytest.approx(0.1, abs=0.01)
    # the rim is round: less than the sharp slab by about (1 - pi/4) r^2 along its edges
    lost = (4 - np.pi) * 0.05 ** 2 * 4.0 * 2 / 4      # two rims, each 4 units round
    assert _volume(pts, tris) == pytest.approx(0.2 - lost, rel=0.03)


def test_a_turned_outline_is_the_same_solid(scene):
    _own(scene, [_row_of("Outline", curve=_SQUARE, sz=0.2, rx=30.0, ry=20.0)], resolution=120)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _volume(pts, tris) == pytest.approx(0.2, rel=0.03)


def test_sharp_keeps_an_outlines_corners(scene):
    tri = "-0.5,-0.4  0.5,-0.4  0,0.5"
    _own(scene, [_row_of("Outline", curve=tri, sz=0.3)], resolution=96, surface="Sharp")
    pts, _tris = _points(scene.get_stage(), "/sculpt")
    for corner in ((-0.5, -0.4, 0.15), (0.5, -0.4, -0.15), (0.0, 0.5, 0.15)):
        assert np.linalg.norm(pts - corner, axis=1).min() < 0.5 / 96     # within half a cell


def test_text_is_its_letters_pushed_through(scene):
    import importlib

    m = importlib.import_module("chunks.modelling.sdf_sculpt")
    if m.default_font() is None:
        pytest.skip("no font")
    _own(scene, [_row_of("Text", curve="IO", sx=0.2, sy=0.2, sz=0.05)], resolution=160)
    stage = scene.get_stage()
    pts, tris = _points(stage, "/sculpt")
    assert _is_closed(tris)
    assert _parts(tris) == 2                                   # the I and the O; the O's hole kept
    assert pts[:, 1].max() - pts[:, 1].min() == pytest.approx(0.2, abs=0.03)   # capitals Scale Y tall
    assert abs(pts[:, 0].max() + pts[:, 0].min()) < 0.01       # centred
    note = _note(stage)
    assert note["shapes"][0]["kind"] == "Outline" and len(note["shapes"][0]["counts"]) == 3
    assert np.abs(_field_from_note(note, pts)).max() < note["voxel"]


def test_text_engraves_with_subtract(scene):
    import importlib

    m = importlib.import_module("chunks.modelling.sdf_sculpt")
    if m.default_font() is None:
        pytest.skip("no font")
    rows = [_row_of("Cube", sx=1.0, sy=0.4, sz=0.2),
            _row_of("Text", op="Subtract", curve="HI", sx=0.25, sy=0.25, sz=0.1, tz=0.1)]
    _own(scene, rows, resolution=160)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert _is_closed(tris) and _parts(tris) == 1
    assert _volume(pts, tris) < 0.4 * 0.2 - 0.001              # the letters cut 0.05 deep


def test_a_sculpt_read_back_from_the_cook_cache_still_labels_and_picks_its_rows(scene, tmp_path, monkeypatch):
    from usd_chunks import cook_cache
    from usd_chunks.gizmo import runtime

    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cook_cache"))
    monkeypatch.setattr(cook_cache, "_MIN_COOK_S", 0.0)
    node = _own(scene, [_row_of("Cube", name="mug"), _row_of("Sphere", name="ear", tx=1.0, sx=0.6, sy=0.6, sz=0.6)],
                resolution=40)
    node.get_param("resolution").value = 44
    node.get_param("resolution").value = 40            # read back: no execute, no fuse
    group = node.get_param("shapes").proxy_params[1]
    assert group.label.startswith("1  ear  Add")
    kind, points, corners, whose = runtime.handle_elements(node, "pick")
    whose = np.asarray(whose)
    pts, tris = _points(scene.get_stage(), "/sculpt")
    assert len(points) == len(pts) and len(whose) == len(tris)     # the mesh on the stage, not the 44 one
    middles = np.asarray(points)[np.asarray(corners).reshape(-1, 3)].mean(axis=1)
    assert np.all(whose[middles[:, 0] > 1.1] == 1) and np.all(whose[middles[:, 0] < -0.3] == 0)
