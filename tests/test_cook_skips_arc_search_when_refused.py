"""A chunk the cook refuses anyway is not looked for through the stage's arcs first.

Whether a chunk's layer can be authored into is asked last: a layer outside the local stack
is looked for through every reference and payload on the stage, and a muted layer is never
local. A script that makes groups in a chain switches the view into each group, which blocks
and mutes the chain around it; a lazy Scene's export then tried each of those chunks at
every flush, and searched the stage for each -- 9,468 searches, the most of a 47 s build.
"""

from __future__ import annotations

from pxr import Usd, UsdGeom

from usd_chunks import Scene, layer_arcs


def _chain_with_groups(scene, n: int, groups: int):
    last = None
    for i in range(n):
        if i % (n // groups) == 0:
            group = scene.create.chunkgroup(*([last] if last else []), name=f"G{i}")
            with group:
                scene.set_output(scene.create.cube(prim_path=f"/W/g{i}"))
            last = group
        cube = scene.create.cube(*([last] if last else []), prim_path=f"/W/c{i}")
        last = scene.create.transform(cube, primpath_location=f"/W/c{i}", tx=float(i))
    scene.set_output(last)


def test_a_lazy_export_does_not_search_arcs_for_blocked_chunks(monkeypatch, tmp_path):
    searches = []
    search = layer_arcs.arc_edit_target
    monkeypatch.setattr(layer_arcs, "arc_edit_target", lambda stage, layer: searches.append(layer) or
                        search(stage, layer))
    with Scene(lazy=True) as scene:
        _chain_with_groups(scene, 12, 3)
        out = tmp_path / "out.usda"
        scene.export(str(out))
    assert searches == []

    stage = Usd.Stage.Open(str(out))
    for i in range(12):  # every chunk still cooked, in place
        prim = stage.GetPrimAtPath(f"/W/c{i}")
        assert prim, i
        world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        assert world.ExtractTranslation()[0] == float(i), i
