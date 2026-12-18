"""Groom Bend chunk -- bends whole clumps of Groom Hair sideways, in arcs or J hooks.

Each clump (from a Groom Clump above; without one, each strand) bends as one, sideways across
the surface, its tip Bend out (a fraction of its length). Which way and how far follow a smooth
field over the surface, so neighbouring clumps sweep together and partings open between
regions; Bend Direction leans them all to one side. Bend Tip moves the bend toward the tip: 2
an even arc, higher straight most of the way and hooking at the end (a J).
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
    if _f(node, "amount") <= 0:
        node.get_param("readout").value = "off (Bend 0)"
        return  # nothing to do: leave the strands as they come, without reading or writing them
    hairs = core.chosen(node)
    if not hairs:
        node.get_param("readout").value = "no hair"
        return
    for h in hairs:
        groups = h.clumps if h.clumps is not None else np.arange(len(h.S))
        h.set_points(core.bend(h.rng(node.get_param("seed").value), h.S, h.lengths, _f(node, "amount"), groups,
                               h.normals, jitter=_f(node, "variation"), power=_f(node, "bend_tip"),
                               bias=_f(node, "bend_dir")))
    node.get_param("readout").value = f"{sum(len(h.S) for h in hairs):,} strands"


def main():
    flags = chunk.ChunkFlags.ParamFlags.LABELED
    chunk_api = chunk.Chunk("Groom Bend")
    chunk_api.add_params(core.layer_params(chunk, flags))
    chunk_api.add_params([
        chunk.Slider("amount", "Bend", default_value=0.15, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="How far each clump's tip bends over sideways, a fraction of its length."),
        chunk.Slider("bend_tip", "Bend Tip", default_value=2.0, min_value=1.0, max_value=10.0, flags=flags,
                     tooltip="Where the clump bends: 2 an even arc along it, higher straight most of the way "
                             "and curving at the tip (a J)."),
        chunk.Slider("bend_dir", "Bend Direction", default_value=0.0, min_value=-1.0, max_value=1.0, flags=flags,
                     tooltip="Which way clumps bend: 0 either way by region (with partings between), toward "
                             "-1 or 1 most of them to one side."),
        chunk.Slider("variation", "Variation", default_value=0.5, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="How much each clump bends more or less than its neighbours."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Bends whole clumps of Groom Hair sideways, in arcs or J hooks, neighbours together.

        Wire it below a Groom Clump so each clump bends as one; tick the layers it works on.
        """,
    )
