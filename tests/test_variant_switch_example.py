"""The variant_switch example opens showing its variants.

Its SetVariant was wired from AddVariants, beside the two References instead of after them, so
the network had two ends. An editor opening it gives it an Output on the first end
(engine.ensure_default_output), SetVariant's, and the References were never in view: the browser
editor showed an empty scene.
"""
from __future__ import annotations

import logging
from pathlib import Path

from usd_chunks import chunk_stage
from usd_chunks.chunk_script import Scene

EXAMPLE = Path(__file__).resolve().parents[1] / "chunkgroups" / "examples" / "variant_switch.usda"


def test_one_end_after_both_references(caplog):
    with caplog.at_level(logging.WARNING, logger="usd_chunks"), Scene.open(str(EXAMPLE)) as scene:
        stage = scene.get_stage()
        root = next(c for c in scene.get_chunks() if c.name == "chunks")

        assert [t.name for t in chunk_stage.exec_tails(stage, scene, root)] == ["SetVariant"]
        assert stage.GetPrimAtPath("/prim/geo/geo"), "variant B's asset is referenced in"
    assert "isn't wired above it" not in caplog.text
