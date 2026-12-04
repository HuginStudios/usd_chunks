"""Terrain moves ground points up by any 0..1 field, and shapes islands, shores and cliffs."""
from __future__ import annotations

import importlib
import types

import numpy as np
import pytest
from pxr import Gf, Sdf, UsdGeom, Vt

from usd_chunks import Scene, chunk_registry

pytest.importorskip("pyfastnoiselite")
terrain = importlib.import_module("chunks.modelling.terrain")


def _grid(stage, path="/ground", n=41, width=80.0, x0=-40.0, y0=-40.0, up="Z", field=None, name="shape"):
    """A flat n x n grid at height 0. *field* (a function of world x, y) is painted on it as *name*."""
    UsdGeom.SetStageUpAxis(stage, up)
    mesh = UsdGeom.Mesh.Define(stage, path)
    xs, ys = np.meshgrid(np.linspace(x0, x0 + width, n), np.linspace(y0, y0 + width, n))
    xs, ys = xs.ravel(), ys.ravel()
    pts = np.stack([xs, ys, np.zeros_like(xs)], 1) if up == "Z" else np.stack([xs, np.zeros_like(xs), ys], 1)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    quads = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
    mesh.CreateFaceVertexCountsAttr([4] * len(quads))
    mesh.CreateFaceVertexIndicesAttr([v for q in quads for v in q])
    if field is not None:
        pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray,
                                                               UsdGeom.Tokens.vertex)
        pv.Set(Vt.FloatArray.FromNumpy(field(xs, ys).astype(np.float32)))
    return mesh, xs, ys


def _heights(stage, path="/ground", up=2):
    return np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(), dtype=np.float64)[:, up]


def _ramp(x, y):
    return np.clip((x + 40.0) / 80.0, 0.0, 1.0)


def test_each_point_moves_up_by_height_times_the_field_from_midpoint():
    with Scene() as scene:
        stage = scene.get_stage()
        _, xs, _ = _grid(stage, field=_ramp)
        scene.create.terrain(prim_path="/ground", height=10.0, midpoint=0.5)

        expected = 10.0 * (_ramp(xs, 0) - 0.5) / 0.5
        assert np.allclose(_heights(stage), expected, atol=1e-4), "0 -> -10, 0.5 -> 0, 1 -> +10"


def test_midpoint_zero_only_raises():
    with Scene() as scene:
        stage = scene.get_stage()
        _, xs, _ = _grid(stage, field=_ramp)
        scene.create.terrain(prim_path="/ground", height=6.0, midpoint=0.0)

        assert np.allclose(_heights(stage), 6.0 * _ramp(xs, 0), atol=1e-4)
        assert _heights(stage).min() == pytest.approx(0.0, abs=1e-5)


def test_any_primvar_name_is_a_field():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=lambda x, y: np.full_like(x, 1.0), name="ridge_mask")
        scene.create.terrain(prim_path="/ground", field="ridge_mask", height=3.0, midpoint=0.0)

        assert np.allclose(_heights(stage), 3.0)


def test_without_the_field_nothing_moves_and_the_readout_says_why():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        made = scene.create.terrain(prim_path="/ground", field="missing", height=10.0)

        assert np.allclose(_heights(stage), 0.0)
        assert "no primvars:missing" in made.get_param("readout").value


def test_island_height_raises_an_island_from_a_flat_grid_with_no_field():
    with Scene() as scene:
        stage = scene.get_stage()
        _, xs, ys = _grid(stage, n=61, width=120.0, x0=-60.0, y0=-60.0)
        scene.create.terrain(prim_path="/ground", field="", island_height=20.0, island_radius=40.0,
                             coast_wobble=0.0)

        h = _heights(stage)
        r = np.hypot(xs, ys)
        assert h[np.argmin(r)] == pytest.approx(20.0, rel=0.05), "the summit at the origin"
        assert (h[r > 50.0] < 0.0).all(), "the sea floor past the coast"
        assert np.all(np.diff(h[np.argsort(r)][::40]) <= 1e-3), "falling away from the summit"


def test_shore_calm_keeps_the_relief_off_the_water_line():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=_ramp)
        scene.create.terrain(prim_path="/ground", height=10.0, shore_calm=5.0)

        assert np.allclose(_heights(stage), 0.0, atol=1e-5), "a flat grid at the water gets no relief"


def test_the_field_is_read_with_the_stage_up_axis_and_the_transform():
    with Scene() as scene:
        stage = scene.get_stage()
        mesh, xs, _ = _grid(stage, up="Y", field=_ramp)
        UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0, 5, 0))
        scene.create.terrain(prim_path="/ground", height=10.0, midpoint=0.0)

        assert np.allclose(_heights(stage, up=1), 10.0 * _ramp(xs, 0), atol=1e-4), "local heights, moved up Y"


def test_tiles_meet_without_a_seam():
    def wave(x, y):
        return 0.5 + 0.5 * np.sin(x / 9.0) * np.cos(y / 7.0)

    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, "/left", x0=-40.0, field=wave)
        _grid(stage, "/right", x0=40.0, field=wave)
        scene.create.terrain(prim_path="/left, /right", height=12.0, island_height=15.0, island_radius=60.0,
                             terrace_step=3.0, terrace_sharpness=0.9)

        left, right = _heights(stage, "/left").reshape(41, 41), _heights(stage, "/right").reshape(41, 41)
        assert np.allclose(left[:, -1], right[:, 0], atol=0.05)


def test_cliffs_step_the_ground_into_ledges():
    with Scene() as scene:
        stage = scene.get_stage()
        _, xs, _ = _grid(stage, n=161, field=_ramp)
        scene.create.terrain(prim_path="/ground", height=20.0, midpoint=0.0, terrace_step=4.0,
                             terrace_sharpness=0.95, terrace_breakup=0.0)

        h = _heights(stage)
        smooth = 20.0 * _ramp(xs, 0)
        on_ledge = np.abs(h / 4.0 - np.rint(h / 4.0)) < 0.1
        assert on_ledge.mean() > 0.6, "most of the slope sits on a ledge"
        assert np.abs(h - smooth).max() > 1.0, "the ramp is no longer a plain ramp"
        assert h.max() == pytest.approx(smooth.max(), abs=0.5), "the summit keeps its height"


def test_normals_and_extent_follow_the_new_shape():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=_ramp)
        scene.create.terrain(prim_path="/ground", height=10.0)

        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/ground"))
        normals = np.asarray(mesh.GetNormalsAttr().Get())
        assert normals[:, 0].mean() < -0.1, "tilted away from the rising side"
        assert np.asarray(mesh.GetExtentAttr().Get())[1][2] == pytest.approx(10.0, abs=1e-3)


@pytest.mark.parametrize("name", ["Cliff Island", "Crater Lagoon", "Sunken Crater", "Rolling Hills",
                                  "Mountain Range"])
def test_a_preset_fills_its_values_in_one_cook(name):
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=_ramp)
        made = scene.create.terrain(prim_path="/ground")
        module = chunk_registry.ChunkRegistry().get_chunk_module("terrain").module
        cooks = []
        inner = module.execute
        module.execute = lambda node: (cooks.append(1), inner(node))[1]
        try:
            made.get_param("preset").value = name
        finally:
            module.execute = inner
        for param, value in terrain.PRESETS[name].items():
            assert made.get_param(param).value == pytest.approx(value), param
        assert len(cooks) == 1
        made.get_param("height").value = 3.0
        assert made.get_param("preset").value == name, "an edit keeps the preset's other values"


def test_the_island_shape_is_remembered():
    a, b = np.random.default_rng(3).uniform(-50, 50, (2, 500))
    first = terrain.island(a, b, 40.0, 0.2, 7, beaches=2, beach_width=5.0)
    assert terrain.island(a.copy(), b.copy(), 40.0, 0.2, 7, beaches=2, beach_width=5.0) is first
    assert not first.flags.writeable


def test_a_preset_leaves_nothing_of_the_last_one():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=_ramp)
        direct = scene.create.terrain(prim_path="/ground", preset="Cliff Island")
        after = scene.create.terrain(prim_path="/ground", preset="Crater Lagoon")
        scene.set(after, preset="Cliff Island")
        for name in terrain._PRESET_PARAMS:
            assert after.get_param(name).value == direct.get_param(name).value, name


def test_picking_custom_and_then_the_same_preset_fills_it_again():
    with Scene() as scene:
        _grid(scene.get_stage(), field=_ramp)
        made = scene.create.terrain(prim_path="/ground", preset="Rolling Hills")
        scene.set(made, height=3.0)
        scene.set(made, preset="Custom")
        assert made.get_param("height").value == 3.0, "Custom changes nothing"
        scene.set(made, preset="Rolling Hills")
        assert made.get_param("height").value == 14.0


def test_new_normals_replace_primvars_normals_when_the_mesh_has_them():
    with Scene() as scene:
        stage = scene.get_stage()
        mesh, xs, _ = _grid(stage, field=_ramp)
        flat = Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * len(xs))
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray,
                                                UsdGeom.Tokens.vertex).Set(flat)
        scene.create.terrain(prim_path="/ground", height=10.0, midpoint=0.5)

        pv = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/ground")).GetPrimvar("normals")
        normals = np.asarray(pv.ComputeFlattened(), dtype=np.float64)
        assert normals[:, 0].mean() < -0.1, "tilted away from the rising ramp, not left flat"


def test_broken_faces_cook_instead_of_raising():
    with Scene() as scene:
        stage = scene.get_stage()
        mesh, xs, _ = _grid(stage, field=_ramp)
        mesh.GetFaceVertexCountsAttr().Set(list(mesh.GetFaceVertexCountsAttr().Get()) + [1])
        mesh.GetFaceVertexIndicesAttr().Set(list(mesh.GetFaceVertexIndicesAttr().Get()) + [0])
        made = scene.create.terrain(prim_path="/ground", height=10.0, terrace_step=2.0)
        assert "points on 1 mesh" in made.get_param("readout").value

        lines = UsdGeom.Mesh.Define(stage, "/lines")
        lines.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0)])
        lines.CreateFaceVertexCountsAttr([2])
        lines.CreateFaceVertexIndicesAttr([0, 1])
        scene.create.terrain(prim_path="/lines", height=1.0)


def test_dragging_height_does_not_fill_the_memo():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, n=81, width=260.0, x0=-130.0, y0=-130.0, field=lambda x, y: 0.5 + 0.4 * np.sin(x / 9.0))
        made = scene.create.terrain(prim_path="/ground", preset="Cliff Island")
        memo = chunk_registry.ChunkRegistry().get_chunk_module("terrain").module._MEMO
        kept = len(memo)
        assert kept, "the cook remembers the island"
        for h in (20.0, 21.0, 22.0):
            scene.set(made, height=h)
        assert len(memo) == kept


def test_a_terrace_drag_reads_the_uphill_probe_back(monkeypatch):
    """The probe's points move with Height, so it is not in the memo; a slider that leaves them
    where they are reads the last answer back instead of working the island out again."""
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, n=81, width=260.0, x0=-130.0, y0=-130.0, field=lambda x, y: 0.5 + 0.4 * np.sin(x / 9.0))
        made = scene.create.terrain(prim_path="/ground", preset="Cliff Island")
        module = chunk_registry.ChunkRegistry().get_chunk_module("terrain").module
        calls = []
        real = module._island_once
        monkeypatch.setattr(module, "_island_once", lambda *a: calls.append(1) or real(*a))

        for sharp in (0.5, 0.6, 0.7):
            scene.set(made, terrace_sharpness=sharp)
        assert calls == [], "the island and the probe both read back"

        scene.set(made, height=made.get_param("height").value + 1.0)
        assert calls, "a Height edit moves the probe's points: worked out again"


def test_a_missing_field_names_the_ones_the_mesh_has():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, field=lambda x, y: 0.5 + 0.0 * x, name="density")
        made = scene.create.terrain(prim_path="/ground", field="shape")
        assert "no primvars:shape on 1; it has density: set Field to one" in made.get_param("readout").value


def test_a_reopened_preset_keeps_the_edits_made_after_it(tmp_path):
    """A host panel can send the preset's notice again on open; the saved preset counts as
    applied, so it doesn't fill in over Seed."""
    path = str(tmp_path / "net.usda")
    with Scene() as scene:
        _grid(scene.get_stage())
        made = scene.create.terrain(prim_path="/ground", preset="Cliff Island")
        scene.set(made, seed=99)
        scene.save(path)

    again = Scene.open(path)
    try:
        made = again.get_chunks()[0]
        menu = made.get_param("preset")
        module = chunk_registry.ChunkRegistry().get_chunk_module("terrain").module
        module._apply_preset(menu, types.SimpleNamespace(data=menu), None)
        assert made.get_param("seed").value == 99
    finally:
        again.close()
