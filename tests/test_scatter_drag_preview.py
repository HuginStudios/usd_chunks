"""Below a drag, Scatter Points keeps its last layout on the ground as it is now.

Dragging the ground's height under an island scattered the island again on every drag step,
seconds each. The instances only have to stay on the ground while the drag lasts: each step
now drops the last full layout onto the ground as it is, and the release scatters in full.
"""
from __future__ import annotations

import numpy as np
import pytest
from chunk_stubs import register_stub_module
from pxr import Usd, UsdGeom, Vt

from usd_chunks import Scene, chunk, cook_cache

N, WIDTH = 41, 40.0
#: Steep enough (37 degrees) that a full scatter lays a different layout than on flat ground.
LIFT = 30.0


@pytest.fixture(autouse=True)
def _no_cook_cache(monkeypatch):
    """The previews are what is tested: with the cook cache on, a full cook of the lifted ground
    slow enough to be stored (a slow CI machine) was read back during the drag instead."""
    monkeypatch.setenv(cook_cache.ENV, "0")


def _main():
    c = chunk.Chunk("Ground")
    c.add_param(chunk.Slider("lift", min_value=0.0, max_value=50.0, default_value=0.0))
    return c


def _ground(node):
    """A grid rising `lift` across its width: z = lift * x / WIDTH."""
    lift = float(node.get_param("lift").value)
    xs = np.linspace(-WIDTH / 2, WIDTH / 2, N)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([x.ravel(), y.ravel(), lift * x.ravel() / WIDTH], axis=1)
    i, j = np.meshgrid(np.arange(N - 1), np.arange(N - 1), indexing="ij")
    a = (i * N + j).ravel()
    faces = np.stack([a, a + N, a + N + 1, a + 1], axis=1)
    mesh = UsdGeom.Mesh.Define(node.get_stage(), "/ground")
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 4, dtype=np.int32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))


def _stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/protos/rock")
    UsdGeom.Cube.Define(stage, "/protos/rock/geo")
    return stage


def _network(scene):
    ground = register_stub_module(main=_main, execute=_ground).load()[0]
    scene.add_chunk(ground)
    scene.cook(ground)
    s = scene.create.scatter_points(ground, surface_prim="/ground", inst_path="/inst", max_count=300,
                                    sampling="Tiles", auto_spacing=False, spacing=1.5,
                                    **{"prototypes.0.proto_path": "/protos/rock"})
    scene.set_output(s)
    scene.cook(s)
    return ground, s


def _placed(stage):
    return np.asarray(UsdGeom.PointInstancer(stage.GetPrimAtPath("/inst")).GetPositionsAttr().Get(), dtype=float)


def test_a_drag_below_keeps_the_layout_on_the_ground_and_the_release_scatters_in_full():
    fresh = _stage()
    with Scene(fresh) as scene:
        ground, _s = _network(scene)
        scene.set(ground, lift=LIFT)
        want = _placed(fresh)

    stage = _stage()
    with Scene(stage) as scene:
        ground, _s = _network(scene)
        before = _placed(stage)
        assert len(before) > 100
        assert len(want) != len(before) or not np.allclose(want[:, :2], before[:, :2]), "can't tell a preview"
        ground.start_gizmo()
        scene.set(ground, lift=LIFT)
        during = _placed(stage)
        # The same layout, on the lifted ground.
        np.testing.assert_allclose(during[:, :2], before[:, :2], atol=1e-4)
        np.testing.assert_allclose(during[:, 2], LIFT * during[:, 0] / WIDTH, atol=1e-3)

        ground.stop_gizmo()
        np.testing.assert_allclose(_placed(stage), want, atol=1e-5)


def test_a_drag_on_its_own_params_scatters_afresh():
    stage = _stage()
    with Scene(stage) as scene:
        _ground_chunk, s = _network(scene)
        before = len(_placed(stage))
        s.start_gizmo()
        scene.set(s, max_count=40)
        assert len(_placed(stage)) == 40 < before
        s.stop_gizmo()


def test_a_preview_is_not_kept_in_the_cook_cache(monkeypatch, tmp_path):
    # Scatter Points caches its cooks. A preview step slow enough to be stored (a real
    # island's takes well over the minimum) was kept under the full cook's key, and the
    # release then read the preview layout back instead of scattering in full.
    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv(cook_cache.ENV, "on")
    monkeypatch.setattr(cook_cache, "_MIN_COOK_S", 0.0)
    fresh = _stage()
    with Scene(fresh) as scene:
        ground, _scatter = _network(scene)
        scene.set(ground, lift=LIFT)
        want = _placed(fresh)
    for entry in (tmp_path / "cache").iterdir():
        entry.unlink()
    stage = _stage()
    with Scene(stage) as scene:
        ground, _scatter = _network(scene)
        ground.start_gizmo()
        scene.set(ground, lift=LIFT)
        ground.stop_gizmo()
        np.testing.assert_allclose(_placed(stage), want, atol=1e-5)
