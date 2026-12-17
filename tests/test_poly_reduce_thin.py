"""Poly Reduce's Thin Pieces: keep a share of a tree's loose needles, each kept one grown.

Quadric decimation keeps each piece's own shape, so on a conifer it shrinks every needle to a
sliver and the tree goes bald. In a forest's memory study, the trees' needles were most of
the triangles; keeping a quarter of them, each grown to cover for the rest, cut the frame's
memory by a third and looked the same from mid-distance.
"""
from __future__ import annotations

import importlib

import numpy as np
import pytest
from pxr import Sdf, UsdGeom, Vt

from usd_chunks import Scene, chunk, cook_cache
from usd_chunks.mesh_math import fan_triangulate

pr = importlib.import_module("chunks.modelling.poly_reduce")

N_NEEDLES = 400


@pytest.fixture(autouse=True)
def _own_cook_cache(tmp_path, monkeypatch):
    # The user's cook cache could answer a cook from an earlier run of other code.
    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cook_cache"))


def _tree(stage, path="/Tree", needle_subset="needle_mat"):
    """A box trunk (one piece, subset bark) and N_NEEDLES loose two-quad needles, with UVs."""
    rng = np.random.default_rng(3)
    points, counts, indices = [], [], []
    # The trunk: a closed box, six quads sharing eight points.
    box = np.array([[x, y, z] for z in (0, 4) for y in (-0.2, 0.2) for x in (-0.2, 0.2)], dtype=np.float64)
    points += box.tolist()
    for quad in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        counts.append(4)
        indices += list(quad)
    bark = list(range(6))
    # The needles: a strip of two quads each, 0.2 long, its own six points.
    for _ in range(N_NEEDLES):
        centre = rng.uniform([-2, -2, 1], [2, 2, 4])
        base = len(points)
        for dx in (-0.1, 0.0, 0.1):
            points += [(centre + [dx, -0.01, 0]).tolist(), (centre + [dx, 0.01, 0]).tolist()]
        counts += [4, 4]
        indices += [base, base + 2, base + 3, base + 1, base + 2, base + 4, base + 5, base + 3]
    points = np.asarray(points, dtype=np.float32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(indices))
    st = points[np.asarray(indices)][:, :2] * 0.1
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray.FromNumpy(st))
    needles = list(range(6, len(counts)))
    UsdGeom.Subset.CreateGeomSubset(mesh, "bark", UsdGeom.Tokens.face, Vt.IntArray(bark), "materialBind")
    UsdGeom.Subset.CreateGeomSubset(mesh, needle_subset, UsdGeom.Tokens.face, Vt.IntArray(needles), "materialBind")
    return mesh


def _needles(stage, path="/Tree", subset="needle_mat"):
    """Each needle left: (centre, length), from the needle subset's triangles."""
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    tris, _corners, face = fan_triangulate(mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get())
    faces = np.asarray(UsdGeom.Subset(stage.GetPrimAtPath(f"{path}/{subset}")).GetIndicesAttr().Get())
    tris = tris[np.isin(face, faces)]
    roots = pr._piece_roots(tris, len(points))
    out = []
    for root in np.unique(roots[tris[:, 0]]):
        p = points[np.unique(tris[roots[tris[:, 0]] == root])]
        out.append((p.mean(axis=0), np.ptp(p[:, 0])))
    return out


def _thin(scene, keep, **params):
    return scene.create.poly_reduce(prim_path="/Tree", reduce_mode=pr.MODE_THIN, keep_percent=keep, **params)


def test_a_quarter_of_the_needles_stay_and_the_trunk_stays_whole():
    with Scene() as scene:
        stage = scene.get_stage()
        _tree(stage)
        node = _thin(scene, 25)

        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Tree"))
        bark = UsdGeom.Subset(stage.GetPrimAtPath("/Tree/bark")).GetIndicesAttr().Get()
        assert len(bark) == 12, "the trunk's six quads, as triangles, all kept"
        kept = len(_needles(stage))
        assert 0.18 * N_NEEDLES < kept < 0.32 * N_NEEDLES
        n_tris = len(mesh.GetFaceVertexCountsAttr().Get())
        assert n_tris == 12 + 4 * kept
        st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        assert st.GetInterpolation() == UsdGeom.Tokens.vertex
        assert len(st.Get()) == len(mesh.GetPointsAttr().Get()), "the UVs come along"
        assert node.get_param("out_triangles").value == n_tris


def test_each_needle_kept_grows_about_its_own_centre():
    with Scene() as scene:
        stage = scene.get_stage()
        _tree(stage)
        before = {tuple(np.round(c, 4)): length for c, length in _needles(stage)}
        _thin(scene, 25)

        after = _needles(stage)
        assert after
        for centre, length in after:
            key = tuple(np.round(centre, 4))
            assert key in before, "a needle stays where it was"
            # 1 / sqrt(0.25): twice as long, four times the area, for a quarter of the needles.
            assert length == pytest.approx(2.0 * before[key], rel=1e-4)


def test_a_higher_share_keeps_every_needle_a_lower_one_kept():
    def centres(keep):
        with Scene() as scene:
            stage = scene.get_stage()
            _tree(stage)
            _thin(scene, keep)
            return {tuple(np.round(c, 4)) for c, _ in _needles(stage)}

    quarter, half = centres(25), centres(50)
    assert quarter < half, "dragging Keep % up adds needles rather than picking new ones"
    assert centres(25) == quarter, "the same every cook"


def test_foliage_words_that_name_nothing_leave_the_mesh_alone():
    with Scene() as scene:
        stage = scene.get_stage()
        _tree(stage, needle_subset="mat_b")
        node = _thin(scene, 25)

        assert len(UsdGeom.Mesh(stage.GetPrimAtPath("/Tree")).GetFaceVertexCountsAttr().Get()) == 6 + 2 * N_NEEDLES
        assert "check Foliage" in node.get_param("readout").value

        node.get_param("foliage").value = "mat_b"
        assert len(_needles(stage, subset="mat_b")) < 0.4 * N_NEEDLES


def test_a_mesh_named_for_foliage_thins_every_loose_piece():
    with Scene() as scene:
        stage = scene.get_stage()
        _tree(stage, path="/Tree/needles", needle_subset="mat_b")
        _thin(scene, 25)

        bark = UsdGeom.Subset(stage.GetPrimAtPath("/Tree/needles/bark")).GetIndicesAttr().Get()
        assert len(_needles(stage, "/Tree/needles", "mat_b")) < 0.4 * N_NEEDLES
        assert len(bark) in (0, 12), "the trunk is a piece like any other here: kept whole or not at all"


def test_the_mode_menu_shows_foliage_only_in_thin_pieces():
    with Scene() as scene:
        node = scene.create.poly_reduce()
        hidden = chunk.ChunkFlags.State.HIDDEN
        assert node.get_param("foliage").has_state(hidden)
        assert not node.get_param("aggressiveness").has_state(hidden)

        node.get_param("reduce_mode").value = pr.MODE_THIN
        assert not node.get_param("foliage").has_state(hidden)
        assert not node.get_param("keep_percent").has_state(hidden)
        assert node.get_param("aggressiveness").has_state(hidden), "decimation's knobs do nothing here"
        assert node.get_param("lock_boundary").has_state(hidden)


def test_thinning_needs_no_fast_simplification(monkeypatch):
    """Thin Pieces only drops pieces and grows the rest: it works without fast-simplification,
    which the other modes need."""
    with Scene() as scene:
        stage = scene.get_stage()
        _tree(stage)
        node = _thin(scene, 25)
        monkeypatch.setattr(node.get_chunk_module().module, "_HAS_SIMPLIFY", False)
        node.get_param("keep_percent").value = 50
        assert 0.4 * N_NEEDLES < len(_needles(stage)) < 0.6 * N_NEEDLES
        assert "not installed" not in node.get_param("readout").value
        node.get_param("reduce_mode").value = pr.MODE_PERCENT
        assert "not installed" in node.get_param("readout").value
