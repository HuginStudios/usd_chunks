"""Scatter Points' Sampling: Tiles -- the spacing rules of Darts from one laid blue-noise tile.

Opt-in, since it is a different layout: Darts stays the default and keeps every saved scene's
layout. Tiles must still hold every instance clear of the others by both radii, fill flat
ground as fully as Darts does, honour the density, Keep Away From and the count, land on the
surface, and give the same layout every time.
"""
from __future__ import annotations

import importlib
import random

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from usd_chunks import Scene

sp = importlib.import_module("chunks.modelling.scatter_points")
cKDTree = pytest.importorskip("scipy.spatial").cKDTree

SIDE = 120.0


def _plane(side=SIDE, tilt=0.0):
    """Two triangles making a square, rising *tilt* in z per unit of x."""
    v0 = np.array([[0, 0, 0], [side, side, side * tilt]], float)
    v1 = np.array([[side, 0, side * tilt], [0, side, 0]], float)
    v2 = np.array([[side, side, side * tilt], [0, 0, 0]], float)
    normal = np.array([-tilt, 0.0, 1.0]) / np.hypot(tilt, 1.0)
    return sp._TriangleSoup(v0, v1, v2, np.array([normal, normal]))


def _tiles(tris, count=10_000_000, mask=None, avoid=None, seed=1, vary=True):
    pos, nor, sc = sp._scatter_tiles(tris, count, random.Random(seed), 3.0, random.Random(seed + 13),
                                     0.3, 0.65, 1.0, mask=mask, avoid=avoid, vary=vary, up_idx=2)
    return np.asarray(pos, dtype=np.float64).reshape(-1, 3), np.asarray(nor).reshape(-1, 3), np.asarray(sc)


def _radii(scales, vary=True):
    return 3.0 / 0.65 * 0.5 * scales if vary else np.full(len(scales), 1.5)


def _kept_one_at_a_time(pts, rad, side, reach):
    """The fill as it was first written: every candidate in draw order, kept unless an
    earlier one it clashes with was kept. Slow, and the rule the fast fill must match."""
    pairs = cKDTree(pts, boxsize=side).query_pairs(reach, output_type="ndarray")
    kept = np.ones(len(pts), dtype=bool)
    if not len(pairs):
        return kept
    i, j = pairs.min(axis=1), pairs.max(axis=1)
    hit = sp._clashes(pts, rad, side, i, j)
    earlier: dict = {}
    for a, b in zip(i[hit].tolist(), j[hit].tolist()):
        earlier.setdefault(b, []).append(a)
    for k in sorted(earlier):
        kept[k] = not kept[earlier[k]].any()
    return kept


@pytest.mark.parametrize("lo, hi", [(1.0, 1.0), (0.8, 1.6), (0.4, 2.0)])
def test_the_batched_fill_keeps_what_one_at_a_time_did(lo, hi):
    """_darts_fill tests candidates against what was kept, in batches, instead of finding
    every clashing pair among all of them (12x on a birch forest's tile, 27x on wide
    scales). Same rule, so the same points -- across batch edges too."""
    gen = np.random.default_rng(4)
    side = 60.0
    n = 3 * sp._DARTS_BATCH + 123  # several batches, the last one partial
    pts = gen.random((n, 2)) * side
    rad = lo + (hi - lo) * gen.random(n)
    reach = 2.0 * hi * (1.0 + 1e-9)
    fast = sp._darts_fill(pts, rad, side, reach, cKDTree)
    assert np.array_equal(fast, _kept_one_at_a_time(pts, rad, side, reach))
    assert 0 < fast.sum() < n


def test_a_full_tile_does_not_test_the_candidates_it_has_no_room_for():
    """Most of a tile's candidates land where it is already full, and each went through a tree
    of the kept points to find that out: nearly all of a Tiles scatter's cook."""
    gen = np.random.default_rng(4)
    side, n = 60.0, 12 * sp._DARTS_BATCH
    pts = gen.random((n, 2)) * side
    rad = 0.6 + 1.2 * gen.random(n)
    seen = []

    def tree(points, **kwargs):
        seen.append(len(points))
        return cKDTree(points, **kwargs)

    reach = 2.0 * 1.8 * (1.0 + 1e-9)
    kept = sp._darts_fill(pts, rad, side, reach, tree)
    assert np.array_equal(kept, _kept_one_at_a_time(pts, rad, side, reach))
    assert sum(seen) < 0.5 * n


def test_kept_in_draw_order_follows_a_chain():
    """0 clashes 1 clashes 2: 0 kept, so 1 is not, so 2 is."""
    keep = sp._kept_in_draw_order(3, np.array([0, 1]), np.array([1, 2]))
    assert keep.tolist() == [True, False, True]


def test_every_instance_keeps_both_radii_from_the_others():
    pos, _, sc = _tiles(_plane())
    r = _radii(sc)
    pairs = cKDTree(pos[:, :2]).query_pairs(2.0 * r.max(), output_type="ndarray")
    d = np.linalg.norm(pos[pairs[:, 0], :2] - pos[pairs[:, 1], :2], axis=1)
    assert not (d < (r[pairs[:, 0]] + r[pairs[:, 1]]) * (1.0 - 1e-6)).any()


def test_plain_spacing_too():
    pos, _, _ = _tiles(_plane(), vary=False)
    nearest = cKDTree(pos[:, :2]).query(pos[:, :2], k=2)[0][:, 1]
    assert nearest.min() >= 3.0 * (1.0 - 1e-6)


def test_fills_flat_ground_as_fully_as_darts():
    tris = _plane()
    darts, _, darts_sc = sp._scatter_sized(tris, 10_000_000, random.Random(1), 3.0, random.Random(14),
                                           0.3, 0.65, 1.0, vary=True)
    pos, _, sc = _tiles(tris)
    assert len(pos) == pytest.approx(len(darts), rel=0.08)
    assert sc.mean() == pytest.approx(np.mean(darts_sc), rel=0.05)


@pytest.mark.parametrize("tilt", [0.58, 1.0])
def test_slopes_fill_like_darts_and_keep_spacing_along_them(tilt):
    """Darts spaces instances along the surface, so a slope takes more per metre of ground;
    Tiles squashes its tile along the fall line to match, and holds the spacing in 3D."""
    tris = _plane(tilt=tilt)
    darts, _, _ = sp._scatter_sized(tris, 10_000_000, random.Random(1), 3.0, random.Random(14),
                                    0.3, 0.65, 1.0, vary=True)
    flat, _, _ = _tiles(_plane())
    pos, _, sc = _tiles(tris)
    assert len(pos) > 1.05 * len(flat)
    assert len(pos) >= 0.85 * len(darts)
    r = _radii(sc)
    pairs = cKDTree(pos).query_pairs(2.0 * r.max(), output_type="ndarray")
    d = np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)
    assert not (d < (r[pairs[:, 0]] + r[pairs[:, 1]]) * (1.0 - 1e-6)).any()


def test_same_layout_every_time():
    a, _, sa = _tiles(_plane())
    b, _, sb = _tiles(_plane())
    assert np.array_equal(a, b) and np.array_equal(sa, sb)


def test_another_seed_another_layout():
    a, _, _ = _tiles(_plane(), seed=1)
    b, _, _ = _tiles(_plane(), seed=2)
    assert len(a) != len(b) or not np.array_equal(a, b)


def test_lands_on_the_surface_with_its_normal():
    tilt = 0.5
    pos, nor, _ = _tiles(_plane(tilt=tilt))
    assert np.allclose(pos[:, 2], pos[:, 0] * tilt, atol=1e-3)
    assert np.allclose(nor, np.array([-tilt, 0.0, 1.0]) / np.hypot(tilt, 1.0), atol=1e-5)
    assert ((pos[:, :2] >= -1e-6) & (pos[:, :2] <= SIDE + 1e-6)).all()


def test_count_thins_evenly():
    full, _, _ = _tiles(_plane())
    pos, _, _ = _tiles(_plane(), count=len(full) // 4)
    assert len(pos) == len(full) // 4
    # Evenly: each half of the square keeps about half.
    left = (pos[:, 0] < SIDE / 2).mean()
    assert left == pytest.approx(0.5, abs=0.05)


def test_density_thins_by_its_weight():
    full, _, _ = _tiles(_plane())

    class Half:
        def sample_many(self, pts):
            return np.where(np.asarray(pts)[:, 0] < SIDE / 2, 1.0, 0.25)

    pos, _, _ = _tiles(_plane(), mask=Half().sample_many)
    left = (pos[:, 0] < SIDE / 2).sum()
    right = len(pos) - left
    assert left == pytest.approx((full[:, 0] < SIDE / 2).sum(), rel=0.02)
    assert right / left == pytest.approx(0.25, abs=0.04)


def test_keeps_away():
    centre = np.array([[SIDE / 2, SIDE / 2, 0.0]])
    avoid = sp._AvoidSet(centre, 10.0)
    pos, _, sc = _tiles(_plane(), avoid=avoid)
    d = np.linalg.norm(pos[:, :2] - centre[0, :2], axis=1)
    assert (d >= 10.0 + _radii(sc) - 1e-6).all()


def _scene_scatter(sampling=None, expect=None):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = UsdGeom.Mesh.Define(stage, "/ground")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(60, 0, 0), Gf.Vec3f(60, 60, 0), Gf.Vec3f(0, 60, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdGeom.Xform.Define(stage, "/protos/rock")
    UsdGeom.Cube.Define(stage, "/protos/rock/geo")
    with Scene(stage) as scene:
        extra = {"sampling": sampling} if sampling else {}
        s = scene.create.scatter_points(surface_prim="/ground", inst_path="/scatter", max_count=100_000,
                                        auto_spacing=False, spacing=2.0, size_spacing=True, seed=3,
                                        **{"prototypes.0.proto_path": "/protos/rock"}, **extra)
        scene.set_output(s)
        assert s.get_param("sampling").value == (expect or sampling)
        inst = UsdGeom.PointInstancer(stage.GetPrimAtPath("/scatter"))
        return np.asarray(inst.GetPositionsAttr().Get())


def test_a_new_scatter_samples_with_tiles_and_darts_is_a_choice():
    tiles = _scene_scatter(expect="Tiles")
    darts = _scene_scatter("Darts")
    assert len(darts) and len(tiles)
    assert len(darts) != len(tiles) or not np.array_equal(darts, tiles)
    assert ((tiles[:, :2] >= 0) & (tiles[:, :2] <= 60)).all() and np.allclose(tiles[:, 2], 0.0, atol=1e-4)


@pytest.mark.parametrize("up", [UsdGeom.Tokens.y, UsdGeom.Tokens.z])
def test_max_slope_over_90_covers_the_underside_with_tiles(up):
    """Tiles drops points from above, so a new scatter (Tiles) with Max Slope 180 put every
    instance on a sphere's top half. Past 90 it samples with Darts, which reaches every face."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, up)
    up_idx = 1 if up == UsdGeom.Tokens.y else 2
    with Scene(stage) as scene:
        sphere = scene.create.sphere(prim_path="/sphere")
        box = scene.create.cube(sphere, prim_path="/proto")
        s = scene.create.scatter_points(box, surface_prim="/sphere", inst_path="/scatter", max_count=400,
                                        auto_spacing=False, spacing=0.1, max_slope=180.0,
                                        **{"prototypes.0.proto_path": "/proto"})
        scene.set_output(s)
        assert s.get_param("sampling").value == "Tiles"
        pos = np.asarray(UsdGeom.PointInstancer(stage.GetPrimAtPath("/scatter")).GetPositionsAttr().Get())
    assert len(pos) == 400
    below = np.mean(pos[:, up_idx] < 0.0)
    assert 0.4 < below < 0.6


def test_a_saved_scatter_without_sampling_loads_as_darts(tmp_path):
    """Saved before Tiles existed (no sampling attribute): it keeps the layout it was made with."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    with Scene(stage) as scene:
        scene.create.scatter_points(name="Old", sampling="Darts")
        path = str(tmp_path / "old.usda")
        scene.save(path)
    layer = Sdf.Layer.FindOrOpen(path)
    assert '"Darts"' not in layer.ExportToString()  # the default, so not written
    with Scene.open(path) as scene:
        assert scene.get_chunk("Old").get_param("sampling").value == "Darts"


def test_sampling_is_saved_with_the_network(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    with Scene(stage) as scene:
        s = scene.create.scatter_points(sampling="Tiles")
        path = str(tmp_path / "net.usda")
        scene.save(path)
        name = s.name
    saved = Sdf.Layer.FindOrOpen(path).ExportToString()
    assert name in saved and '"Tiles"' in saved


def _hills(n=24, side=SIDE, height=18.0):
    """A bumpy heightfield as a triangle soup: slopes facing every way, so every band and the
    3D settle take part."""
    xs = np.linspace(0.0, side, n)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    gz = height * np.sin(gx / side * 3.0 * np.pi) * np.cos(gy / side * 2.0 * np.pi)
    p = np.stack([gx, gy, gz], axis=-1)
    a, b, c, d = p[:-1, :-1].reshape(-1, 3), p[1:, :-1].reshape(-1, 3), p[1:, 1:].reshape(-1, 3), p[:-1, 1:].reshape(-1, 3)
    v0, v1, v2 = np.concatenate([a, a]), np.concatenate([b, c]), np.concatenate([c, d])
    n_ = np.cross(v1 - v0, v2 - v0)
    return sp._TriangleSoup(v0, v1, v2, n_ / np.linalg.norm(n_, axis=1)[:, None])


def test_a_smaller_count_keeps_the_first_of_a_bigger_ones_layout():
    """The count keeps the earliest-ranked instances, so a scatter can stop dropping points
    once it has kept Count of them: a smaller count is the start of a bigger one."""
    full, _, full_sc = _tiles(_hills())
    for count in (1, 37, len(full) // 3, len(full) - 1):
        pos, _, sc = _tiles(_hills(), count=count)
        assert np.array_equal(pos, full[:count]) and np.array_equal(sc, full_sc[:count])


@pytest.mark.parametrize("count", [25, 10_000_000])
def test_dropping_in_short_runs_keeps_the_same_layout(monkeypatch, count):
    """However many runs of ranks the points are dropped in, the layout is the same."""
    once = _tiles(_hills(), count=count)
    monkeypatch.setattr(sp, "_TILE_BLOCK", 97)  # runs of a few hundred points, many runs
    runs = _tiles(_hills(), count=count)
    assert all(np.array_equal(x, y) for x, y in zip(once, runs))


@pytest.mark.parametrize("band", [0, 9, 14, 30, 53])
def test_the_copies_left_unlaid_have_no_point_near_the_band(band):
    """_copies_reaching leaves out only copies of the tile with no point in the band's cells,
    and keeps the box's order: checked against laying every copy in the box."""
    gen = np.random.default_rng(band)
    side, cell, origin, wide = 7.0, 0.9, np.array([-3.0, 2.0]), 80
    s, q = divmod(band, sp._TILE_ASPECTS)
    k = 1.0 - s * sp._TILE_BAND_STEP
    fall = np.array([np.cos(2 * np.pi * q / sp._TILE_ASPECTS), np.sin(2 * np.pi * q / sp._TILE_ASPECTS)])
    squash = np.eye(2) - (1.0 - k) * np.outer(fall, fall)
    unsquash = np.eye(2) - (1.0 - 1.0 / k) * np.outer(fall, fall)
    cells = np.unique(gen.integers(0, 60, 300) * wide + gen.integers(0, 60, 300))
    tile = gen.random((400, 2)) * side
    box = np.array([[origin[0], origin[1]], [origin[0] + 60 * cell, origin[1]],
                    [origin[0], origin[1] + 60 * cell], [origin[0] + 60 * cell, origin[1] + 60 * cell]]) @ unsquash.T
    ia = np.arange(int(np.floor(box[:, 0].min() / side)), int(np.floor(box[:, 0].max() / side)) + 1)
    ib = np.arange(int(np.floor(box[:, 1].min() / side)), int(np.floor(box[:, 1].max() / side)) + 1)
    every = np.stack(np.meshgrid(ia, ib, indexing="ij"), axis=-1).reshape(-1, 2)
    reached = []
    for copy in every:
        at = np.floor(((copy * side + tile) @ squash.T - origin) / cell).astype(np.int64)
        ok = (at[:, 1] >= 0) & (at[:, 1] < wide)
        if np.isin(at[ok, 0] * wide + at[ok, 1], cells).any():
            reached.append(tuple(copy))
    kept = [tuple(c) for c in sp._copies_reaching(cells, wide, cell, origin, unsquash, side, ia, ib)]
    assert set(reached) <= set(kept)
    order = {tuple(c): i for i, c in enumerate(every)}
    assert [order[c] for c in kept] == sorted(order[c] for c in kept)


def test_rows_on_one_ground_work_it_out_once_and_lay_what_a_fresh_ground_lays(monkeypatch):
    """The slope bands, their cells and their trees depend on the ground alone. Worked out on
    every call, they were half of each row's cook on an island's ground; now the soup keeps
    them, and a row on a ground already read lays exactly what it lays on a fresh one."""
    built = []
    real = sp._TileGround.__init__

    def counting(self, triangles, up_idx):
        built.append(up_idx)
        real(self, triangles, up_idx)

    monkeypatch.setattr(sp._TileGround, "__init__", counting)
    shared = _hills()
    first = _tiles(shared, count=400, seed=1)
    second = _tiles(shared, count=900, seed=5)
    assert built == [2]
    fresh = _tiles(_hills(), count=900, seed=5)
    for a, b in zip(second, fresh):
        assert np.array_equal(a, b)
    assert len(first[0]) == 400
