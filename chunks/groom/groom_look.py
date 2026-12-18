"""Groom Look chunk -- colours Groom Hair: MaterialX's chiang_hair_bsdf from melanin or a colour.

Darker at the root and lighter at the tip, in a few shades mixed strand by strand (the
undercoat in the darkest, guard hairs in the lightest), and in stripes or patches of a second
colour. Each layer is split into one BasisCurves prim a shade, bound to its hair material for a
final renderer (the all-purpose binding, which a renderer asking for the full one falls back to:
Aurora) and to its display colour for a viewport (the preview binding: Storm). Strands Groom Hair
thinned out for LOD and widened get rougher, a touch darker and see-through (LOD Soften, LOD
Transparency), so fewer strands read like full detail.

Changing the look cooks only this chunk: put it last, below the shaping operators.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, UsdShade, Vt

from usd_chunks import chunk

if "groom_core" not in sys.modules:  # the shared helpers, beside this file
    _spec = importlib.util.spec_from_file_location("groom_core", Path(__file__).with_name("groom_core.py"))
    sys.modules["groom_core"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["groom_core"])
core = sys.modules["groom_core"]

_COLOR_MODES = ["melanin", "colour"]


def _f(node, name):
    return float(node.get_param(name).value)


def soften(roughness, widen, amount):
    """Roughness for strands widened this much. A fat strand standing in for many thin ones
    would show one crisp highlight where the many showed a soft sheen; rougher, it reads the
    same, and the fur keeps its contrast across levels of detail."""
    return 1.0 - (1.0 - roughness) * max(widen, 1.0) ** (-0.25 * amount)


def dim(widen, amount, darkness):
    """How much to darken strands widened this much. Few strands shade each other less than
    many and, rougher, send more light back: measured on brown and black fur, about widen^0.07
    brighter, so this takes it back off. Light fur bounces light between hairs many times and
    the darkening compounds on each bounce, so it gets half as much (darkness 0 white, 1 black)."""
    return max(widen, 1.0) ** (-0.07 * amount * min(1.0, 0.5 + 1.2 * darkness))


def execute(node):
    stage = node.get_stage()
    location = node.get_param("hair").value
    hairs = core.chosen(node)
    if not hairs:
        node.get_param("readout").value = "no hair"
        return
    shades = max(1, int(node.get_param("shades").value))
    spread = _f(node, "shade_spread")
    scales = [1.0] if shades == 1 else list(np.linspace(1.0 - spread, 1.0 + spread, shades))
    colour_mode = node.get_param("color_mode").value == "colour"
    colour = np.asarray(node.get_param("color").value, float)
    # How much wider than full detail the strands are, on average over the fur.
    widen = float(np.mean(np.concatenate([h.widen for h in hairs])))
    amount = _f(node, "lod_soften")
    darkness = 1.0 - float(np.mean(colour)) if colour_mode else _f(node, "melanin")
    second = node.get_param("pattern").value != "none"
    palettes = [(_f(node, "melanin"), _f(node, "redness"), colour, "")]
    if second:
        palettes.append((_f(node, "melanin_2"), _f(node, "redness_2"),
                         np.asarray(node.get_param("color_2").value, float), "b"))
    looks, colors = [], []
    # A viewport (Storm: the preview binding) draws the display colour; a final renderer the hair
    # material (the all-purpose binding, which a renderer asking for the full one falls back to).
    display = core.ramp_material(stage, f"{location}/Looks/display")
    points = hairs[0].S.shape[1]
    for (melanin, redness, base, tag), k in ((pal, k) for pal in palettes for k in range(len(scales))):
        sc = scales[k]
        kw = dict(root_dark=_f(node, "root_dark"), tip_light=_f(node, "tip_light"),
                  longitudinal=soften(_f(node, "longitudinal"), widen, amount),
                  azimuthal=soften(_f(node, "azimuthal"), widen, amount), tint=dim(widen, amount, darkness),
                  opacity=max(widen, 1.0) ** -_f(node, "lod_transparency"))
        if colour_mode:
            kw["color"] = np.clip(base, 0.001, 1.0) ** sc  # a darker shade is a higher power
        else:
            kw.update(melanin=melanin * sc, redness=redness)
        looks.append(core.hair_material(stage, f"{location}/Looks/shade_{tag}{k}", **kw))
        # The same colour, root to tip, for a viewport that cannot shade hair.
        colors.append(core.strand_colors(points, **{a: kw[a] for a in (
            "melanin", "redness", "color", "root_dark", "tip_light", "azimuthal") if a in kw}))
    seed = int(node.get_param("seed").value)
    total = 0
    for h in hairs:
        rng = h.rng(seed + 1)
        S = h.S
        alt = core.pattern(seed + 7, S[:, 0], node.get_param("pattern").value, _f(node, "pattern_scale"),
                           _f(node, "pattern_warp"), _f(node, "pattern_share")) if second else np.zeros(len(S), bool)
        # The undercoat in the darkest shade, guard hairs in the lightest, the main coat mixed.
        if h.layer == "undercoat":
            group = np.full(len(S), len(scales) - 1)
        elif h.layer == "guard":
            group = np.zeros(len(S), int)
        else:
            group = rng.integers(0, len(scales), len(S))
        src = h.prim
        W = np.asarray(UsdGeom.BasisCurves(src).GetWidthsAttr().Get(), float).reshape(S.shape[:2])
        sides_pv = UsdGeom.PrimvarsAPI(src).GetPrimvar("aurora:curveSides")
        sides = int(sides_pv.Get()) if sides_pv and sides_pv.Get() is not None else 4
        purpose = UsdGeom.Imageable(src).GetPurposeAttr().Get()
        parent = src.GetPath().GetParentPath()
        name = src.GetName()
        # The shades replace the layer's one prim: it is switched off, its strands written again
        # split by shade, with everything an operator wired below still needs.
        src.SetActive(False)
        for p, (_, _, _, tag) in enumerate(palettes):
            for k in range(len(scales)):
                sel = (group == k) & (alt == (p == 1))
                if not np.any(sel):
                    continue
                i = p * len(scales) + k
                curves = core.write_hair(stage, str(parent.AppendChild(f"{name}_{tag}{k}")), h.layer, S[sel], W[sel],
                                         h.lengths[sel], h.normals[sel], h.widen[sel], h.area, h.guides, sides)
                curves.GetDisplayColorPrimvar().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(
                    np.broadcast_to(np.asarray(colors[i], np.float32)[None], (int(sel.sum()), points, 3)).reshape(-1, 3))))
                if h.clumps is not None:
                    curves.GetPrim().CreateAttribute("groom:clump", Sdf.ValueTypeNames.IntArray, custom=True).Set(
                        Vt.IntArray.FromNumpy(np.asarray(h.clumps[sel], np.int32)))
                if purpose and purpose != UsdGeom.Tokens.default_:
                    curves.CreatePurposeAttr(purpose)  # a preview's proxy, the full hair's render
                binding = UsdShade.MaterialBindingAPI.Apply(curves.GetPrim())
                # All-purpose, not only full: some renderers (Cycles) read only the all-purpose one.
                binding.Bind(looks[i])
                binding.Bind(display, materialPurpose=UsdShade.Tokens.preview)
        total += len(S)
    node.get_param("readout").value = f"{total:,} strands, {len(looks)} materials"


def main():
    flags = chunk.ChunkFlags.ParamFlags.LABELED
    glabel = chunk.ChunkFlags.GroupFlags.LABELED
    chunk_api = chunk.Chunk("Groom Look")
    chunk_api.add_params(core.layer_params(chunk, flags, layers=("undercoat", "main", "guard")))
    chunk_api.add_params([
        chunk.Menu("color_mode", "Colour From", menu_items=_COLOR_MODES, default_value="melanin", flags=flags,
                   tooltip="melanin: natural hair, from Melanin and Redness. colour: any colour."),
        chunk.Slider("melanin", "Melanin", default_value=0.42, min_value=0.0, max_value=1.0, flags=flags),
        chunk.Slider("redness", "Redness", default_value=0.65, min_value=0.0, max_value=1.0, flags=flags),
        chunk.ColorPicker("color", "Colour", default_value=(0.30, 0.31, 0.34), flags=flags,
                          tooltip="With Colour From = colour: the fur's colour."),
        chunk.Slider("root_dark", "Root Darkening", default_value=1.8, min_value=0.2, max_value=4.0, flags=flags),
        chunk.Slider("tip_light", "Tip Lightening", default_value=0.6, min_value=0.1, max_value=2.0, flags=flags,
                     tooltip="Below 1: lighter tips (frosted). Above 1: darker."),
        chunk.Slider("shades", "Shades", default_value=3, min_value=1, max_value=8, is_int=True, flags=flags,
                     tooltip="Slightly different shades mixed strand by strand."),
        chunk.Slider("shade_spread", "Shade Spread", default_value=0.2, min_value=0.0, max_value=0.8, flags=flags),
        chunk.Slider("longitudinal", "Roughness", default_value=0.35, min_value=0.0, max_value=1.0, flags=flags),
        chunk.Slider("azimuthal", "Azimuthal Roughness", default_value=0.6, min_value=0.0, max_value=1.0,
                     flags=flags),
    ])
    pattern = chunk.Group("pattern_grp", "Pattern", flags=glabel)
    pattern.add_params([
        chunk.Menu("pattern", "Pattern", menu_items=["none", "stripes", "patches"], default_value="none",
                   flags=flags, tooltip="Where the fur takes the second colour: in stripes or in patches."),
        chunk.Slider("pattern_scale", "Pattern Scale", default_value=2.0, min_value=0.01, max_value=100.0,
                     flags=flags, tooltip="Stripes this far apart, or patches about this big, in scene units."),
        chunk.Slider("pattern_warp", "Pattern Warp", default_value=0.5, min_value=0.0, max_value=3.0, flags=flags,
                     tooltip="How much the stripes bend and wander."),
        chunk.Slider("pattern_share", "Pattern Share", default_value=0.5, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="About this share of the fur in the second colour."),
        chunk.Slider("melanin_2", "Melanin 2", default_value=0.95, min_value=0.0, max_value=1.0, flags=flags),
        chunk.Slider("redness_2", "Redness 2", default_value=0.1, min_value=0.0, max_value=1.0, flags=flags),
        chunk.ColorPicker("color_2", "Colour 2", default_value=(0.05, 0.05, 0.05), flags=flags,
                          tooltip="With Colour From = colour and a pattern: the second colour."),
    ])
    lod = chunk.Group("lod_grp", "Level of Detail", flags=glabel)
    lod.add_params([
        chunk.Slider("lod_transparency", "LOD Transparency", default_value=0.3, min_value=0.0, max_value=1.0,
                     flags=flags, tooltip="How see-through strands Groom Hair widened for LOD get: opacity one "
                                          "over the widening to this power (0: opaque)."),
        chunk.Slider("lod_soften", "LOD Soften", default_value=1.0, min_value=0.0, max_value=3.0, flags=flags,
                     tooltip="Roughens the highlights and darkens a touch as strands widen, so fewer, fatter "
                             "strands keep the soft look and colour of full detail. 0: off."),
    ])
    chunk_api.add_params([pattern, lod, chunk.Label("readout", "", default_value="")])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MATERIALS,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Colours Groom Hair with a hair material: melanin or any colour, shades, stripes, patches.

        The material is MaterialX's chiang_hair_bsdf, from melanin or a colour: darker roots,
        lighter tips, a few shades, stripes or patches of a second colour.

        Wire it last, below the shaping operators: changing the look cooks only it. The viewport
        shows each strand's colour; a final renderer the hair material.
        """,
    )
