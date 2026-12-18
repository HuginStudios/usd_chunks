"""Groom Clump chunk -- gathers Groom Hair's strands into clumps, as fur lies in locks.

Clump centres are spread over the roots (Voronoi cells, evened out by Voronoi Relax), or the
guides themselves (Clump To: guides). Each strand is pulled toward its clump's strand, the pull
rising from nothing at the root to Clump Pull at the tip (Clump Ramp); strands go to a
Wisp-wide cylinder round it rather than onto it (Wisp Chaos scatters them inside), so a clump
keeps its volume. Preserve Length then gives each strand back the length it grew with.

It records each strand's clump, so a Groom Bend or Groom Curl below moves a clump as one. Stack
two: big clumps (Clump Size 0.4), then small ones inside them (0.12, a lower pull).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

from pxr import Sdf

from usd_chunks import chunk

if "groom_core" not in sys.modules:  # the shared helpers, beside this file
    _spec = importlib.util.spec_from_file_location("groom_core", Path(__file__).with_name("groom_core.py"))
    sys.modules["groom_core"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["groom_core"])
core = sys.modules["groom_core"]


def _f(node, name):
    return float(node.get_param(name).value)


def _guide_strands(stage, path, points):
    guides = core.read_guides(stage, path) if path and Sdf.Path.IsValidPathString(path) else None
    if guides is None:
        return None
    _, groots, gshapes, glengths, _ = guides
    return groots[:, None] + core.resample(gshapes, points) * glengths[:, None, None]


def execute(node):
    stage = node.get_stage()
    if _f(node, "clump_size") <= 0 and node.get_param("clump_to").value != "guides" or _f(node, "clump_pull") <= 0:
        node.get_param("readout").value = "off"
        return  # nothing to do: leave the strands as they come, without reading or writing them
    hairs = core.chosen(node)
    if not hairs:
        node.get_param("readout").value = "no hair"
        return
    pull = _f(node, "clump_pull")
    threshold = _f(node, "threshold")
    total = 0
    for h in hairs:
        rng = h.rng(node.get_param("seed").value)
        centres = None
        if node.get_param("clump_to").value == "guides":
            centres = _guide_strands(stage, h.guides, h.S.shape[1])
        seg = core.segment_lengths(h.S)
        S, ids = core.clump(rng, h.S, h.roots, _f(node, "clump_size"), pull * (1 - _f(node, "clump_pull_var")), pull,
                            _f(node, "clump_ramp"), _f(node, "twist"), h.area, _f(node, "wisp"),
                            _f(node, "wisp_chaos"), threshold if threshold > 0 else math.inf,
                            int(node.get_param("clump_relax").value), ids=True, tight=_f(node, "clump_tight"),
                            falloff=_f(node, "clump_falloff"), centres=centres)
        if node.get_param("preserve_length").value:
            S = core.restore_length(S, seg)
        h.set_points(S)
        h.set_clumps(ids)
        total += len(set(ids.tolist()))
    node.get_param("readout").value = f"{total:,} clumps"


def main():
    flags = chunk.ChunkFlags.ParamFlags.LABELED
    chunk_api = chunk.Chunk("Groom Clump")
    chunk_api.add_params(core.layer_params(chunk, flags))
    chunk_api.add_params([
        chunk.Slider("clump_size", "Clump Size", default_value=0.4, min_value=0.0, max_value=20.0, flags=flags,
                     tooltip="About how far apart the clumps are, in scene units. 0: none."),
        chunk.Slider("clump_pull", "Clump Pull", default_value=0.93, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="How far tips are pulled into their clump (at most 0.95 is used)."),
        chunk.Menu("clump_to", "Clump To", menu_items=["strands", "guides"], default_value="strands", flags=flags,
                   tooltip="What clumps form round: strands spread by Clump Size, or the guide curves themselves "
                           "(combing a guide moves its clump)."),
        chunk.Slider("clump_falloff", "Clump Falloff", default_value=0.0, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="Strands further from their clump's centre are pulled less: softer clump edges. 0: all alike."),
        chunk.Checkbox("preserve_length", "Preserve Length", default_value=True, flags=flags,
                       tooltip="After clumping, each strand keeps the length it grew with rather than stretching "
                               "or shortening as it is pulled sideways."),
        chunk.Slider("clump_pull_var", "Clump Pull Variation", default_value=0.2, min_value=0.0, max_value=1.0,
                     flags=flags, tooltip="Each clump pulls by up to this much less than Clump Pull. 0: every "
                                          "clump closes to a point; higher, some stay open and flat."),
        chunk.Slider("clump_ramp", "Clump Ramp", default_value=0.6, min_value=0.1, max_value=4.0, flags=flags,
                     tooltip="The pull rises as t ** ramp along the strand: lower starts nearer the root."),
        chunk.Slider("clump_tight", "Clump Tightness", default_value=1.0, min_value=1.0, max_value=12.0,
                     flags=flags, tooltip="1: a clump's strands meet at the tip (V-shaped). Higher: they come "
                                          "together near the root, a lock (for curls and ringlets)."),
        chunk.Slider("twist", "Twist", default_value=0.15, min_value=-3.0, max_value=3.0, flags=flags,
                     tooltip="Turns a clump's strands make about it, root to tip."),
        chunk.Slider("wisp", "Wisp", default_value=0.04, min_value=0.0, max_value=5.0, flags=flags,
                     tooltip="Strands go to a cylinder this wide round the clump strand, not onto it."),
        chunk.Slider("wisp_chaos", "Wisp Chaos", default_value=0.6, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="0: strands on the wisp's surface. 1: scattered all through it."),
        chunk.Slider("threshold", "Threshold", default_value=0.0, min_value=0.0, max_value=20.0, flags=flags,
                     tooltip="Roots further than this from their clump stay loose. 0: every root is clumped."),
        chunk.Slider("clump_relax", "Voronoi Relax", default_value=2, min_value=0, max_value=10, is_int=True,
                     flags=flags, tooltip="Rounds of Lloyd relaxation of the clump centres: clumps of an even size, "
                                          "each the strands in its Voronoi cell. 0: random centres."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Gathers Groom Hair's strands into clumps (locks), pulled in toward the tip, length kept.

        Each strand is pulled toward its clump's strand, more toward the tip, into a wisp round
        it, keeping its length: fur lying in locks.

        Wire it below Groom Hair (or another groom operator); tick the layers it works on.
        Stack two for big clumps with small ones inside. A Groom Bend or Groom Curl below
        moves each clump as one.
        """,
    )
