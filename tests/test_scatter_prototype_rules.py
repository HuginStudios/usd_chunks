"""Each Prototypes row of Scatter Points can carry rules of its own: fields, a slope band, its own
spacing, and rows above it to keep away from or stay near.

An island needed eight Scatter Points chunks, one per layer, each wired to its own slope or
height field, and no layer could see another. With the rules in the rows, one chunk does it.
"""
from __future__ import annotations

import importlib

import numpy as np
import pytest
from pxr import Usd, Sdf, UsdGeom, Vt

from usd_chunks import Scene, chunk

scatter = importlib.import_module("chunks.modelling.scatter_points")


def _grid(stage, n=41, width=40.0, field=None, name="inland"):
    """A flat n x n grid around the origin, Z up; *field* (of world x, y) painted as *name*."""
    UsdGeom.SetStageUpAxis(stage, "Z")
    mesh = UsdGeom.Mesh.Define(stage, "/ground")
    xs, ys = np.meshgrid(np.linspace(-width / 2, width / 2, n), np.linspace(-width / 2, width / 2, n))
    xs, ys = xs.ravel(), ys.ravel()
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.stack([xs, ys, 0 * xs], 1).astype(np.float32)))
    quads = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
    mesh.CreateFaceVertexCountsAttr([4] * len(quads))
    mesh.CreateFaceVertexIndicesAttr([v for q in quads for v in q])
    if field is not None:
        pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray,
                                                               UsdGeom.Tokens.vertex)
        pv.Set(Vt.FloatArray.FromNumpy(field(xs, ys).astype(np.float32)))
    return mesh


def _step(stage):
    """Flat ground for x < 0 and a 60 degree slope for x > 0, Z up."""
    UsdGeom.SetStageUpAxis(stage, "Z")
    mesh = UsdGeom.Mesh.Define(stage, "/ground")
    rise = 20.0 * np.tan(np.radians(60.0))
    mesh.CreatePointsAttr([(-20, -20, 0), (0, -20, 0), (0, 20, 0), (-20, 20, 0), (20, -20, rise), (20, 20, rise)])
    mesh.CreateFaceVertexCountsAttr([4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 5, 2])


def _library(stage):
    for name in ("rock", "grass"):
        UsdGeom.Cube.Define(stage, f"/lib/{name}").GetSizeAttr().Set(1.0)


def _scatter(scene, row_rules=True, **rows):
    """Scatter Points on /ground with rows rock (0) and grass (1), each instance at scale 1."""
    params = {"row_rules": row_rules, "prototypes.0.proto_path": "/lib/rock", "prototypes.1.proto_path": "/lib/grass"}
    params.update({f"prototypes.{k}": v for k, v in rows.items()})
    return scene.create.scatter_points(surface_prim="/ground", inst_path="/inst", max_count=400,
                                       auto_spacing=False, spacing=0.0, scale_min=1.0, scale_max=1.0,
                                       **params)


def _placed(stage):
    """Each row's instance positions: {0: (N, 3), 1: (M, 3)}."""
    inst = UsdGeom.PointInstancer(stage.GetPrimAtPath("/inst"))
    pos = np.asarray(inst.GetPositionsAttr().Get(), dtype=np.float64).reshape(-1, 3)
    idx = np.asarray(inst.GetProtoIndicesAttr().Get())
    return {k: pos[idx == k] for k in (0, 1)}


def _min_distance(a, b=None):
    """The smallest distance across the ground between points of *a* (and *b*, when given)."""
    a2 = a[:, :2]
    b2 = a2 if b is None else b[:, :2]
    d = np.linalg.norm(a2[:, None, :] - b2[None, :, :], axis=2)
    if b is None:
        d[np.diag_indices(len(a2))] = np.inf
    return float(d.min())


def test_a_row_lands_only_where_its_fields_are():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=lambda x, y: (x < 0).astype(float))
        _library(stage)
        _scatter(scene, **{"0.rule_fields": "inland"})

        placed = _placed(stage)
        assert len(placed[0]) > 50
        assert placed[0][:, 0].max() < 1.0, "rocks only where inland is 1"
        assert placed[1][:, 0].max() > 5.0, "grass, with no rules, anywhere"


def test_a_row_keeps_to_its_slope_band():
    with Scene() as scene:
        stage = scene.get_stage()
        _step(stage)
        _library(stage)
        _scatter(scene, **{"0.rule_slope_min": 40.0, "1.rule_slope_max": 20.0})

        placed = _placed(stage)
        assert len(placed[0]) and len(placed[1])
        assert placed[0][:, 0].min() > -1e-3, "rocks on the 60 degree face"
        assert placed[1][:, 0].max() < 1e-3, "grass on the flat"


def test_each_row_keeps_its_own_spacing():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        _scatter(scene, **{"0.rule_spacing": 5.0, "1.rule_spacing": 1.0})

        placed = _placed(stage)
        assert _min_distance(placed[0]) >= 5.0 - 1e-3
        assert _min_distance(placed[1]) >= 1.0 - 1e-3
        assert len(placed[1]) > 3 * len(placed[0]), "the wide row fills up first"


def test_a_row_keeps_away_from_a_row_above_it():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        _scatter(scene, **{"0.rule_spacing": 6.0, "1.rule_away": "/lib/rock", "1.rule_away_distance": 1.5})

        placed = _placed(stage)
        assert len(placed[0]) > 10 and len(placed[1]) > 10
        # Two unit cubes: half a footprint each, plus the gap.
        assert _min_distance(placed[1], placed[0]) >= 0.5 + 0.5 + 1.5 - 1e-3


def test_a_row_stays_near_a_row_above_it():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        _scatter(scene, **{"0.rule_spacing": 10.0, "1.rule_near": "/lib/rock", "1.rule_near_radius": 2.0})

        placed = _placed(stage)
        assert len(placed[1]) > 10
        near = np.linalg.norm(placed[1][:, None, :2] - placed[0][None, :, :2], axis=2).min(axis=1)
        assert near.max() <= 2.0 + 1e-3


def test_a_missing_field_places_none_of_that_row_and_says_why():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        made = _scatter(scene, **{"0.rule_fields": "nowhere"})

        placed = _placed(stage)
        assert len(placed[0]) == 0
        assert len(placed[1]) > 0
        assert "no nowhere field" in made.get_param("readout").value


def test_a_row_field_is_in_the_cook_cache_key():
    with Scene() as scene:
        stage = scene.get_stage()
        mesh = _grid(stage, field=lambda x, y: (x < 0).astype(float))
        _library(stage)
        made = _scatter(scene, **{"0.rule_fields": "inland"})

        before = scatter.cache_key(made)
        values = np.asarray(UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("inland").Get())
        UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("inland").Set(Vt.FloatArray.FromNumpy(1.0 - values))
        assert scatter.cache_key(made) != before


def test_consecutive_rows_with_the_same_rules_are_one_layer():
    """Two rock assets, each its own row, keep the layer's spacing from each other too."""
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        _scatter(scene, **{"0.rule_spacing": 4.0, "1.rule_spacing": 4.0})

        placed = _placed(stage)
        assert len(placed[0]) > 10 and len(placed[1]) > 10
        assert _min_distance(np.concatenate([placed[0], placed[1]])) >= 4.0 - 1e-3


def test_a_share_can_be_a_count_over_100():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        made = _scatter(scene, **{"0.proto_weight": 6000.0, "1.proto_weight": 2000.0})

        rows = made.get_param("prototypes")
        assert rows.get_indexed_param("proto_weight", 0).value == 6000.0
        placed = _placed(stage)
        assert len(placed[0]) == 3 * len(placed[1])


def test_with_rules_per_row_off_the_rules_are_ignored_and_the_readout_says_so():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=lambda x, y: (x < 0).astype(float))
        _library(stage)
        made = _scatter(scene, row_rules=False, **{"0.rule_fields": "inland"})

        assert _placed(stage)[0][:, 0].max() > 5.0, "rocks everywhere: the field rule is off"
        assert "Rules Per Row is off" in made.get_param("readout").value


def test_the_rule_params_show_only_while_rules_per_row_is_on():
    hidden = chunk.ChunkFlags.State.HIDDEN
    with Scene() as scene:
        _library(scene.get_stage())
        made = _scatter(scene, row_rules=False)
        rows = made.get_param("prototypes")
        assert all(rows.get_indexed_param("rule_spacing", i).has_state(hidden) for i in range(2))
        assert not rows.get_indexed_param("proto_scale", 0).has_state(hidden)

        scene.set(made, row_rules=True)
        assert not any(rows.get_indexed_param("rule_spacing", i).has_state(hidden) for i in range(2))


def test_rules_survive_a_save_and_reopen(tmp_path):
    from usd_chunks.chunk_script import Scene as ScriptScene

    inputs = Usd.Stage.CreateNew(str(tmp_path / "inputs.usda"))
    _grid(inputs, field=lambda x, y: (x < 0).astype(float))
    _library(inputs)
    inputs.GetRootLayer().Save()
    path = str(tmp_path / "rules.usda")
    with Scene() as scene:
        stage = scene.get_stage()
        stage.GetRootLayer().subLayerPaths.append(inputs.GetRootLayer().identifier)
        UsdGeom.SetStageUpAxis(stage, "Z")  # read from the root layer, not the sublayer
        _scatter(scene, **{"0.rule_fields": "inland", "0.rule_spacing": 3.0, "1.rule_away": "/lib/rock"})
        before = _placed(stage)
        scene.save(path)

    again = ScriptScene.open(path)
    try:
        made = again.get_chunk("ScatterPoints")
        rows = made.get_param("prototypes")
        assert made.get_param("row_rules").value is True
        assert rows.get_indexed_param("rule_fields", 0).value == "inland"
        assert rows.get_indexed_param("rule_spacing", 0).value == 3.0
        assert rows.get_indexed_param("rule_away", 1).value == "/lib/rock"
        assert not rows.get_indexed_param("rule_fields", 0).has_state(chunk.ChunkFlags.State.HIDDEN)
        after = _placed(again.get_stage())
        assert len(before[0]) > 10 and len(before[1]) > 10
        assert all(np.allclose(before[k], after[k]) for k in (0, 1)), "the same layout"
    finally:
        again.close()


def test_rows_in_different_passes_keep_the_chunk_spacing_from_each_other():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=lambda x, y: np.ones_like(x))
        _library(stage)
        # A field that allows everywhere: it only puts the rocks in a pass of their own.
        made = _scatter(scene, **{"0.rule_fields": "inland"})
        scene.set(made, auto_spacing=True, max_count=600)
        placed = _placed(stage)

        assert len(placed[0]) > 50 and len(placed[1]) > 50
        assert _min_distance(placed[1], placed[0]) >= 0.99, "grass not inside a rock: footprints apart"


def test_with_a_density_per_square_metre_a_row_gets_it_on_its_own_ground():
    with Scene() as scene:
        stage = scene.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        mesh = _grid(stage, n=61, width=60.0)
        pts = np.array(mesh.GetPointsAttr().Get())
        pts[:, 2] = np.where(pts[:, 0] > 0.0, pts[:, 0] * 1.5, 0.0)  # a flat half and a 56° half
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
        _library(stage)
        made = _scatter(scene, **{"0.rule_slope_min": 40.0, "1.rule_slope_max": 20.0})
        scene.set(made, density=0.2, max_count=100000)
        placed = _placed(stage)

        steep_area, flat_area = 30.0 * 60.0 / np.cos(np.arctan(1.5)), 30.0 * 60.0
        rocks, grass = len(placed[0]) / steep_area, len(placed[1]) / flat_area
        assert rocks == pytest.approx(0.1, rel=0.15), "half the density (its Mix), on the steep half"
        assert grass == pytest.approx(0.1, rel=0.15)


@pytest.mark.parametrize("sampling", ["Darts", "Tiles"])
def test_keep_away_is_edge_to_edge_whatever_the_row_spacing(sampling):
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        made = _scatter(scene, **{"0.rule_spacing": 6.0, "1.rule_away": "/lib/rock", "1.rule_away_distance": 0.0,
                                  "1.rule_spacing": 4.0})
        scene.set(made, sampling=sampling)
        placed = _placed(stage)
        assert len(placed[0]) > 10 and len(placed[1]) > 10
        assert _min_distance(placed[0]) >= 5.99, "the rocks' own Spacing"

        gap = _min_distance(placed[1], placed[0])
        assert 0.99 <= gap < 1.4, "a cube's half plus a cube's half, not the rocks' Spacing"


@pytest.mark.parametrize("sampling", ["Darts", "Tiles"])
@pytest.mark.parametrize("rule", ["keep_away", "between_passes"])
def test_instances_of_any_scale_never_overlap_an_earlier_row(sampling, rule):
    """With Spacing Follows Scale, a small instance's half spacing is smaller too; the reach
    has to shrink with it by the footprint, not by the spacing, or small grass sat inside
    rocks (a row Spacing wider than the footprint) and small rocks were kept too far off."""
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        rows = {"0.rule_spacing": 3.0, "1.rule_spacing": 6.0}
        if rule == "keep_away":
            rows.update({"1.rule_away": "/lib/rock", "1.rule_away_distance": 0.0})
        made = _scatter(scene, **rows)
        scene.set(made, sampling=sampling, scale_min=0.2, scale_max=1.0, size_spacing=True,
                  auto_spacing=rule == "between_passes", orient_mode="Up", rand_amount=0.0)
        inst = UsdGeom.PointInstancer(stage.GetPrimAtPath("/inst"))
        pos = np.asarray(inst.GetPositionsAttr().Get(), dtype=np.float64).reshape(-1, 3)
        idx = np.asarray(inst.GetProtoIndicesAttr().Get())
        scale = np.asarray(inst.GetScalesAttr().Get(), dtype=np.float64)[:, 0]
        rock, grass = idx == 0, idx == 1
        assert rock.sum() > 10 and grass.sum() > 10

        centres = np.linalg.norm(pos[grass][:, None, :2] - pos[rock][None, :, :2], axis=2)
        halves = 0.5 * (scale[grass][:, None] + scale[rock][None, :])
        assert (centres - halves).min() >= -1e-3, "a grass cube inside a rock cube"


def test_the_readout_says_when_keep_away_names_no_row():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        made = _scatter(scene, **{"1.rule_away": "rock"})
        assert "Keep Away From names no row" in made.get_param("readout").value


def test_the_readout_says_when_rules_cannot_apply():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        _library(stage)
        made = _scatter(scene, **{"0.rule_away": "/lib/grass"})
        assert "Keep Away From names a row placed after it" in made.get_param("readout").value

        scene.set(made, scatter_mode="Volume")
        assert "row rules apply to Surface scattering, not Volume" in made.get_param("readout").value


@pytest.mark.parametrize("how", ["emptied", "too steep"])
def test_a_surface_with_no_face_to_place_on_gets_nothing_not_the_preview_grid(how):
    """Reported: a Scatter on a mesh a Rock had emptied showed 49 instances, the 7 x 7 grid
    meant as a preview when no surface is set."""
    with Scene() as scene:
        stage = scene.get_stage()
        ground = _grid(stage)
        _library(stage)
        if how == "emptied":
            ground.GetFaceVertexCountsAttr().Set([])
            ground.GetFaceVertexIndicesAttr().Set([])
        made = _scatter(scene, row_rules=False)
        scene.set(made, max_count=49, **({"max_slope": -1.0} if how == "too steep" else {}))
        inst = UsdGeom.PointInstancer(stage.GetPrimAtPath("/inst"))
        assert len(inst.GetPositionsAttr().Get() or []) == 0
        note = "the surface has no faces" if how == "emptied" else "no face of the surface is left"
        assert note in made.get_param("readout").value


def test_a_row_on_steep_faces_fills_them_under_tiles_too():
    """Tiles reads the ground from above, so a cliff row (Slope Min 50) placed with it fitted
    a quarter of its count on the island scene: it is placed with Darts, as under Darts."""
    counts = {}
    for sampling in ("Darts", "Tiles"):
        with Scene() as scene:
            stage = scene.get_stage()
            _step(stage)
            _library(stage)
            made = _scatter(scene, **{"0.rule_slope_min": 50.0, "0.rule_spacing": 2.0, "0.proto_weight": 1.0,
                                      "1.proto_weight": 0.0})
            scene.set(made, sampling=sampling, max_count=300)
            counts[sampling] = len(UsdGeom.PointInstancer(stage.GetPrimAtPath("/inst")).GetPositionsAttr().Get())
    assert counts["Darts"] > 150
    assert counts["Tiles"] == counts["Darts"]
