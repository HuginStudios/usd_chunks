"""Noise Field paints a 0..1 primvar and nothing else; its Fractal pattern is land and rock noise."""
from __future__ import annotations

import importlib
import importlib.util
import types

import numpy as np
import pytest
from pxr import Gf, Sdf, UsdGeom, UsdShade

from usd_chunks import Scene, chunk, chunk_registry

noise = importlib.import_module("chunks.modelling.noise_field")


def _grid(stage, path="/ground", n=24, width=40.0, x0=0.0, up="Z", lift=0.0):
    """A flat n x n grid *width* across, starting at x0 along X, *lift* up."""
    UsdGeom.SetStageUpAxis(stage, up)
    mesh = UsdGeom.Mesh.Define(stage, path)
    xs = np.linspace(x0, x0 + width, n)
    pts = [Gf.Vec3f(x, y, lift) if up == "Z" else Gf.Vec3f(x, lift, y) for y in np.linspace(0, width, n) for x in xs]
    mesh.CreatePointsAttr(pts)
    quads = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
    mesh.CreateFaceVertexCountsAttr([4] * len(quads))
    mesh.CreateFaceVertexIndicesAttr([v for q in quads for v in q])
    return mesh


def _values(stage, path="/ground", name="density"):
    return np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(path)).GetPrimvar(name).Get(), dtype=np.float64)


#: Fractal's noise: no wheel for Python 3.14 yet, where these tests skip.
needs_noise = pytest.mark.skipif(importlib.util.find_spec("pyfastnoiselite") is None,
                                 reason="pyfastnoiselite is not installed")
FRACTAL = dict(pattern="Fractal", size=20.0, octaves=6, roughness=0.5, warp=0.4, erosion=0.2, ridges=0.3, seed=5)


@needs_noise
def test_fractal_paints_the_primvar_and_changes_nothing_else():
    with Scene() as scene:
        stage = scene.get_stage()
        mesh = _grid(stage)
        material = UsdShade.Material.Define(stage, "/look")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        before = np.asarray(mesh.GetPointsAttr().Get())
        made = scene.create.noise_field(prim_path="/ground", primvar="shape", **FRACTAL)

        values = _values(stage, name="shape")
        assert len(values) == len(before) and values.std() > 0.02
        assert 0.0 < values.min() and values.max() < 1.0, "about 0..1"
        assert np.array_equal(np.asarray(mesh.GetPointsAttr().Get()), before), "no point moves"
        assert UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0].GetPath() == "/look"
        spec = made.get_edit_context().GetPrimAtPath("/ground")
        assert sorted(spec.properties.keys()) == ["primvars:shape"], "the chunk's layer holds the field only"


@needs_noise
def test_fractal_is_one_field_across_neighbouring_meshes():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, "/left", x0=0.0)
        _grid(stage, "/right", x0=40.0)
        scene.create.noise_field(prim_path="/left, /right", **FRACTAL)

        left, right = _values(stage, "/left").reshape(24, 24), _values(stage, "/right").reshape(24, 24)
        assert np.allclose(left[:, -1], right[:, 0]), "the shared edge gets one value"


@needs_noise
def test_ground_space_ignores_height_and_3d_does_not():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage, "/low")
        _grid(stage, "/high", lift=7.0)
        scene.create.noise_field(prim_path="/low, /high", primvar="ground", **FRACTAL)
        scene.create.noise_field(prim_path="/low, /high", primvar="solid", space="3D", **FRACTAL)

        assert np.array_equal(_values(stage, "/low", "ground"), _values(stage, "/high", "ground"))
        assert not np.allclose(_values(stage, "/low", "solid"), _values(stage, "/high", "solid"))


@needs_noise
def test_ground_space_follows_a_y_up_stage():
    with Scene() as scene:
        z_up = scene.get_stage()
        _grid(z_up, "/z")
        scene.create.noise_field(prim_path="/z", **FRACTAL)
        expected = _values(z_up, "/z")
    with Scene() as scene:
        y_up = scene.get_stage()
        _grid(y_up, "/y", up="Y")
        scene.create.noise_field(prim_path="/y", **FRACTAL)
        assert np.array_equal(_values(y_up, "/y"), expected), "the same ground plane, whichever axis is up"


@needs_noise
def test_fractal_settings_change_the_field():
    base = noise.fractal_once(np.array([[0.1, 1.3, 2.7], [0.4, -0.8, 5.1]]), 3, 6, 0.5)
    for change in (dict(seed=4), dict(octaves=3), dict(roughness=0.8), dict(warp=0.5), dict(erosion=0.4),
                   dict(ridges=0.6)):
        kw = dict(seed=3, octaves=6, roughness=0.5) | change
        other = noise.fractal_once(np.array([[0.1, 1.3, 2.7], [0.4, -0.8, 5.1]]), **kw)
        assert not np.allclose(base, other), change


@needs_noise
def test_fractal_is_remembered_and_read_only():
    coords = np.random.default_rng(2).uniform(-5, 5, (2, 1000))
    first = noise.fractal(coords, 9, 5, 0.5, 0.3)
    again = noise.fractal(coords.copy(), 9, 5, 0.5, 0.3)
    assert again is first and not first.flags.writeable
    assert np.array_equal(first, noise.fractal_once(coords, 9, 5, 0.5, 0.3))


def test_patches_is_still_the_default_pattern():
    with Scene() as scene:
        stage = scene.get_stage()
        mesh = _grid(stage)
        made = scene.create.noise_field(prim_path="/ground", size=6.0, threshold=0.5, softness=0.3, seed=2)

        assert made.get_param("pattern").value == "Patches"
        world = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        assert np.allclose(_values(stage), noise.field(world, size=6.0, threshold=0.5, softness=0.3, seed=2),
                           atol=1e-6)


@pytest.mark.parametrize("pattern", ["Patches", pytest.param("Fractal", marks=needs_noise)])
def test_only_geomsubsets_keeps_the_noise_to_those_faces(pattern):
    with Scene() as scene:
        stage = scene.get_stage()
        mesh = _grid(stage, n=4)
        subset = UsdGeom.Subset.Define(stage, "/ground/top")
        subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
        subset.CreateIndicesAttr([8])          # the last face: points 10, 11, 14, 15
        scene.create.noise_field(prim_path="/ground", subsets="top", pattern=pattern, size=3.0, threshold=0.0,
                                 softness=0.0)

        values = _values(stage)
        outside = np.delete(values, [10, 11, 14, 15])
        assert values[[10, 11, 14, 15]].min() > 0.0
        # Outside: bare for Patches, the middle for Fractal, which a shaper leaves where it is.
        assert np.all(outside == (0.5 if pattern == "Fractal" else 0.0))
        assert mesh.GetPrim().GetAttribute("primvars:density").GetTypeName() == Sdf.ValueTypeNames.FloatArray


@needs_noise
@pytest.mark.parametrize("name", ["Island Cliffs", "Rolling Hills", "Mountain Range"])
def test_a_preset_fills_its_values_and_they_stay_editable(name):
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        made = scene.create.noise_field(prim_path="/ground")
        made.get_param("preset").value = name
        for param, value in noise.PRESETS[name].items():
            expected = value if isinstance(value, str) else pytest.approx(value)
            assert made.get_param(param).value == expected, param
        assert _values(stage, name="density").std() > 0.0, "a preset keeps the Primvar it was given"
        made.get_param("seed").value = 99
        assert made.get_param("seed").value == 99 and made.get_param("preset").value == name


def test_custom_changes_nothing():
    with Scene() as scene:
        _grid(scene.get_stage())
        made = scene.create.noise_field(prim_path="/ground", size=3.5)
        made.get_param("preset").value = "Custom"
        assert made.get_param("size").value == pytest.approx(3.5) and made.get_param("pattern").value == "Patches"


@needs_noise
def test_picking_custom_and_then_the_same_preset_fills_it_again():
    with Scene() as scene:
        _grid(scene.get_stage())
        made = scene.create.noise_field(prim_path="/ground", preset="Island Cliffs")
        scene.set(made, seed=99)
        scene.set(made, preset="Custom")
        scene.set(made, preset="Island Cliffs")
        assert made.get_param("seed").value == 7


@needs_noise
def test_only_the_picked_pattern_settings_show():
    hidden = chunk.ChunkFlags.State.HIDDEN
    with Scene() as scene:
        _grid(scene.get_stage())
        made = scene.create.noise_field(prim_path="/ground")
        assert made.get_param("fractal_grp").has_state(hidden)
        assert not made.get_param("threshold").has_state(hidden)
        scene.set(made, pattern="Fractal")
        assert not made.get_param("fractal_grp").has_state(hidden)
        assert made.get_param("threshold").has_state(hidden)


@needs_noise
def test_a_seed_past_a_c_int_wraps_instead_of_raising():
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        scene.create.noise_field(prim_path="/ground", **dict(FRACTAL, seed=2**31 + 5))
        assert np.isfinite(_values(stage)).all()


def test_patches_paints_without_pyfastnoiselite(monkeypatch):
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        made = scene.create.noise_field(prim_path="/ground", size=3.0)
        module = made.get_chunk_module().module
        monkeypatch.setattr(module, "_fnl", None)
        monkeypatch.setattr(module.chunk, "require_packages", lambda node, packages: False)
        scene.set(made, seed=4)
        assert _values(stage).max() > 0.0, "Patches still paints"
        scene.set(made, pattern="Fractal")
        assert "needs pyfastnoiselite" in made.get_param("readout").value


@needs_noise
def test_a_reopened_preset_keeps_the_edits_made_after_it(tmp_path):
    """A host panel can send the preset's notice again on open; the saved preset counts as
    applied, so it doesn't fill in over Seed."""
    path = str(tmp_path / "net.usda")
    with Scene() as scene:
        _grid(scene.get_stage())
        made = scene.create.noise_field(prim_path="/ground", preset="Island Cliffs")
        scene.set(made, seed=99)
        scene.save(path)

    again = Scene.open(path)
    try:
        made = again.get_chunks()[0]
        menu = made.get_param("preset")
        module = chunk_registry.ChunkRegistry().get_chunk_module("noise_field").module
        module._apply_preset(menu, types.SimpleNamespace(data=menu), None)
        assert made.get_param("seed").value == 99
    finally:
        again.close()


def test_below_a_drag_the_last_values_hold_and_the_release_paints_in_full():
    """Working the noise out again over every point on each step of a drag above it was slow."""
    with Scene() as scene:
        stage = scene.get_stage()
        _grid(stage)
        lift = scene.create.transform(primpath_location="/ground", tx=0.0)
        scene.create.noise_field(lift, prim_path="/ground", size=6.0, threshold=0.5, softness=0.3, seed=2)
        before = _values(stage)
        lift.start_gizmo()
        scene.set(lift, tx=3.0)
        assert np.allclose(_values(stage), before), "a drag step worked the noise out again"
        lift.stop_gizmo()
        moved = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/ground")).GetPointsAttr().Get(), dtype=np.float64)
        moved[:, 0] += 3.0
        assert np.allclose(_values(stage), noise.field(moved, size=6.0, threshold=0.5, softness=0.3, seed=2),
                           atol=1e-6)
        assert not np.allclose(_values(stage), before)
