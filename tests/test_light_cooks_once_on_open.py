"""Opening a network cooks a Light, and the chunks below it, once, with its saved values.

A Light shows its prim's attributes as params it makes in its cook. A load restored their
saved values only after that cook, and then cooked the Light again, and with it every chunk
below it, which had read the light at its defaults.
"""
from __future__ import annotations

import collections

from pxr import UsdLux

from usd_chunks import Scene, chunk, chunk_cook, chunk_stage


def _counting(monkeypatch) -> collections.Counter:
    runs: collections.Counter = collections.Counter()
    cook_into = chunk_cook._cook_into

    def counted(chunk, stage, ctx, scratch, execute, *a, **k):
        def run(c, *aa, **kk):
            runs[c.name] += 1
            return execute(c, *aa, **kk)
        return cook_into(chunk, stage, ctx, scratch, run, *a, **k)

    monkeypatch.setattr(chunk_cook, "_cook_into", counted)
    return runs


def test_a_light_cooks_once_on_open_with_its_saved_values(tmp_path, monkeypatch) -> None:
    # The open cache would restore the saved result instead of cooking at all.
    monkeypatch.setenv("USD_CHUNKS_OPEN_CACHE", "0")
    path = str(tmp_path / "light.usda")
    with Scene.new(path=str(path)) as scene:
        # In one change block, as a script builds a network.
        with chunk.change_block():
            ground = scene.create.ground(prim_path="/World/ground")
            key = scene.create.rect_light(ground, primpath_location="/lights/key", intensity=500.0,
                                          width=3.0, name="Key")
            aim = scene.create.transform(key, primpath_location="/lights/key", rx=40.0, name="Aim")
        scene.set_output(aim)
        scene.save()

    # A host opening a file at startup loads it before the stage sync is initialized
    # (tests/test_keys_on_load.py): usdview does, and only then did the Light cook twice.
    monkeypatch.setattr(chunk_stage.ChunkStageSync(), "initialized", False)
    runs = _counting(monkeypatch)
    with Scene.open(path) as scene:
        light = UsdLux.RectLight(scene.get_stage().GetPrimAtPath("/lights/key"))
        assert light.GetIntensityAttr().Get() == 500.0
        assert light.GetWidthAttr().Get() == 3.0
        assert runs["Key"] == 1 and runs["Aim"] == 1, dict(runs)
        # Still bound to the light: an edit after the open reaches it.
        scene.set(scene.get_chunk("Key"), intensity=250.0)
        scene.commit()
        assert light.GetIntensityAttr().Get() == 250.0
