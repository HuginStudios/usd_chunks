"""Groom Frizz chunk -- noise toward the tips of Groom Hair's strands, and a few loose strays.

Every strand is jostled by Frizz (a fraction of its length), growing from nothing at the root
to the most at the tip. Scraggle picks that share of strands as strays and frizzes them by
Stray Frizz instead: loose hairs that do not lie with their clump.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from usd_chunks import chunk

if "groom_core" not in sys.modules:  # the shared helpers, beside this file
    _spec = importlib.util.spec_from_file_location("groom_core", Path(__file__).with_name("groom_core.py"))
    sys.modules["groom_core"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["groom_core"])
core = sys.modules["groom_core"]


def _f(node, name):
    return float(node.get_param(name).value)


def execute(node):
    if _f(node, "frizz") <= 0 and (_f(node, "scraggle") <= 0 or _f(node, "stray_frizz") <= 0):
        node.get_param("readout").value = "off (Frizz 0)"
        return  # nothing to do: leave the strands as they come, without reading or writing them
    hairs = core.chosen(node)
    if not hairs:
        node.get_param("readout").value = "no hair"
        return
    strays = 0
    for h in hairs:
        rng = h.rng(node.get_param("seed").value)
        loose = rng.random(len(h.S)) < _f(node, "scraggle")
        h.set_points(core.frizz(rng, h.S, h.lengths, np.where(loose, _f(node, "stray_frizz"), _f(node, "frizz"))))
        strays += int(loose.sum())
    node.get_param("readout").value = f"{sum(len(h.S) for h in hairs):,} strands, {strays:,} strays"


def main():
    flags = chunk.ChunkFlags.ParamFlags.LABELED
    chunk_api = chunk.Chunk("Groom Frizz")
    chunk_api.add_params(core.layer_params(chunk, flags, layers=("undercoat", "main", "guard")))
    chunk_api.add_params([
        chunk.Slider("frizz", "Frizz", default_value=0.03, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="Noise toward the tip, as a fraction of the length."),
        chunk.Slider("scraggle", "Scraggle", default_value=0.0, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="Share of strands left loose as strays, frizzed by Stray Frizz instead."),
        chunk.Slider("stray_frizz", "Stray Frizz", default_value=0.3, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="How frizzy the strays are, a fraction of the length."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Frizzes Groom Hair's strands toward the tip, and leaves a share of them as loose strays.

        Wire it below Groom Hair or another groom operator; tick the layers it works on.
        """,
    )
