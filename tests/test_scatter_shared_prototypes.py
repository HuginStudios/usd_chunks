"""Two Prototypes rows that name the same prim share one prototype prim.

A forest scatter had the same fir in two rows, one near the path and one further out, each with
its own rules. Each row got its own prototype prim, and Storm built the fir's meshes once per
prim: the trees cost twice the memory they needed (2.7 GB of RAM, 1.5 GB on the GPU in that
scene). The instancer now lists each prim once and every row's instances point at it.
"""
from __future__ import annotations

import numpy as np
import pytest
from pxr import UsdGeom

from usd_chunks import Scene


def _ground(stage):
    UsdGeom.SetStageUpAxis(stage, "Z")
    mesh = UsdGeom.Mesh.Define(stage, "/ground")
    mesh.CreatePointsAttr([(-20, -20, 0), (20, -20, 0), (20, 20, 0), (-20, 20, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])


def _library(stage):
    for name in ("fir", "rock"):
        UsdGeom.Cube.Define(stage, f"/lib/{name}").GetSizeAttr().Set(1.0)


def _scatter(scene, rows, **params):
    """Scatter Points on /ground with these (path, weight, scale) rows."""
    values = {"row_rules": True}
    for i, (path, weight, scale) in enumerate(rows):
        values.update({f"prototypes.{i}.proto_path": path, f"prototypes.{i}.proto_weight": weight,
                       f"prototypes.{i}.proto_scale": scale})
    values.update(params)
    return scene.create.scatter_points(surface_prim="/ground", inst_path="/inst", max_count=300,
                                       auto_spacing=False, spacing=0.0, scale_min=1.0, scale_max=1.0, **values)


def _instancer(stage, path="/inst"):
    inst = UsdGeom.PointInstancer(stage.GetPrimAtPath(path))
    targets = [str(t) for t in inst.GetPrototypesRel().GetTargets()]
    indices = np.asarray(inst.GetProtoIndicesAttr().Get())
    scales = np.asarray(inst.GetScalesAttr().Get(), dtype=np.float64)
    return targets, indices, scales


def test_two_rows_with_the_same_prim_share_one_prototype():
    with Scene() as scene:
        stage = scene.get_stage()
        _ground(stage)
        _library(stage)
        _scatter(scene, [("/lib/fir", 50, 1.0), ("/lib/rock", 20, 1.0), ("/lib/fir", 30, 2.0)])

        targets, indices, scales = _instancer(stage)
        assert targets == ["/inst/Prototypes/proto_0", "/inst/Prototypes/proto_1"], "the fir once, then the rock"
        assert not stage.GetPrimAtPath("/inst/Prototypes/proto_2"), "no third prim for the second fir row"
        assert len(indices) == 300 and set(indices.tolist()) == {0, 1}
        firs = scales[indices == 0, 0]
        # Both fir rows place firs, each at its own row's scale, through the one prototype.
        assert np.isclose(firs, 1.0).sum() > 50 and np.isclose(firs, 2.0).sum() > 30
        assert np.isclose(scales[indices == 1, 0], 1.0).all()


def test_rows_with_different_variants_keep_their_own_prototypes():
    with Scene() as scene:
        stage = scene.get_stage()
        _ground(stage)
        tree = UsdGeom.Xform.Define(stage, "/lib/tree").GetPrim()
        vset = tree.GetVariantSets().AddVariantSet("season")
        for name in ("summer", "winter"):
            vset.AddVariant(name)
            vset.SetVariantSelection(name)
            with vset.GetVariantEditContext():
                UsdGeom.Cube.Define(stage, f"/lib/tree/{name}")
        _scatter(scene, [("/lib/tree{season=summer}", 50, 1.0), ("/lib/tree{season=winter}", 50, 1.0)])

        targets, indices, _scales = _instancer(stage)
        assert len(targets) == 2, "a different variant selection is a different prototype"
        assert set(indices.tolist()) == {0, 1}


@pytest.mark.parametrize("mode", ["Bounds", "Full"])
def test_the_proxy_instancer_shares_the_same_way(mode):
    with Scene() as scene:
        stage = scene.get_stage()
        _ground(stage)
        _library(stage)
        _scatter(scene, [("/lib/fir", 50, 1.0), ("/lib/rock", 20, 1.0), ("/lib/fir", 30, 2.0)],
                 proxy_mode=mode, proxy_share=0.5)

        targets, indices, _scales = _instancer(stage, "/inst_proxy")
        assert len(targets) == 2
        assert set(indices.tolist()) <= {0, 1}
        if mode == "Bounds":
            # Each box is the size of the prototype it stands for: the fir's slot holds a fir box.
            assert stage.GetPrimAtPath(targets[0]).IsA(UsdGeom.Cube)
