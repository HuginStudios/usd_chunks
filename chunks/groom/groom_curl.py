"""Groom Curl chunk -- curls or waves Groom Hair's strands, lock by lock.

Each lock (a clump, from a Groom Clump above) winds round its own centre line as one, a helix
Curl wide (a fraction of its length) with Curl Turns turns, so it stays a ringlet rather than
splaying; Wave flattens the helix into a wave across the surface. Per Lock off curls each strand
on its own. Curl Breakaway lets that share of strands leave their lock's curl part way along
and curl on their own (period skipping, from the 2024 Curly-Cue paper). Curls need points: give
Groom Hair Segments, about six a turn.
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


def _curl(node, rng, S, lengths, groups, normals):
    return core.curl(rng, S, lengths, _f(node, "curl"), _f(node, "curl_turns"), _f(node, "curl_flat"),
                     jitter=_f(node, "curl_var"), groups=groups, normals=normals)


def curl_locks(node, rng, S, lengths, locks, normals):
    """Each lock curled as one (a ringlet). With Curl Breakaway, that share of strands follows its
    lock's curl only part of the way, from a point between a quarter and three quarters along
    it blending into a curl of its own: strays that still curl, so a lock is not a perfect
    machined spring."""
    locked = _curl(node, rng, S, lengths, locks, normals)
    rho = _f(node, "curl_breakaway")
    if rho <= 0 or locks is None:
        return locked
    own = _curl(node, rng, S, lengths, None, normals)
    away = rng.random(len(S)) < rho
    start = 0.25 + 0.5 * rng.random(len(S))
    t = np.linspace(0.0, 1.0, S.shape[1])
    w = np.clip((t[None, :] - start[:, None]) / 0.25, 0.0, 1.0)
    w = w * w * (3 - 2 * w) * away[:, None]
    return locked + (own - locked) * w[..., None]


def execute(node):
    if _f(node, "curl") <= 0 or _f(node, "curl_turns") <= 0:
        node.get_param("readout").value = "off (Curl 0)"
        return  # nothing to do: leave the strands as they come, without reading or writing them
    hairs = core.chosen(node)
    if not hairs:
        node.get_param("readout").value = "no hair"
        return
    for h in hairs:
        locks = h.clumps if node.get_param("per_lock").value else None
        h.set_points(curl_locks(node, h.rng(node.get_param("seed").value), h.S, h.lengths, locks, h.normals))
    node.get_param("readout").value = f"{sum(len(h.S) for h in hairs):,} strands"


def main():
    flags = chunk.ChunkFlags.ParamFlags.LABELED
    chunk_api = chunk.Chunk("Groom Curl")
    chunk_api.add_params(core.layer_params(chunk, flags))
    chunk_api.add_params([
        chunk.Slider("curl", "Curl", default_value=0.05, min_value=0.0, max_value=0.5, flags=flags,
                     tooltip="Each lock wound round its line, this radius as a fraction of its length. 0: straight."),
        chunk.Slider("curl_turns", "Curl Turns", default_value=2.0, min_value=0.0, max_value=12.0, flags=flags,
                     tooltip="Turns of the curl along a strand (give Groom Hair Segments: about 6 a turn)."),
        chunk.Slider("curl_var", "Curl Variation", default_value=0.3, min_value=0.0, max_value=0.9, flags=flags,
                     tooltip="How much curls differ, lock to lock: their turns and how wide they wind."),
        chunk.Slider("curl_flat", "Wave", default_value=0.0, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="0: a round curl (helix). 1: a flat wave across the surface."),
        chunk.Checkbox("per_lock", "Per Lock", default_value=True, flags=flags,
                       tooltip="Each clump (from a Groom Clump above) curls as one, a ringlet. Off: every "
                               "strand curls on its own."),
        chunk.Slider("curl_breakaway", "Curl Breakaway", default_value=0.0, min_value=0.0, max_value=1.0,
                     flags=flags, tooltip="Share of strands that leave their lock's curl part way along and "
                                          "curl on their own (Curly-Cue's period skipping). 0: locks curl as one."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Curls or waves Groom Hair's strands, each lock (clump) as one ringlet.

        Wire it below a Groom Clump; tick the layers it works on. Give Groom Hair Segments,
        about six a turn.
        """,
    )
