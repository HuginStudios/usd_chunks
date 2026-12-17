"""Groom Hair chunk -- dense fur or hair filled in from Groom Guides' guides, in layers.

Roots are spread evenly over the guides' surface at Density per square unit. Each strand takes
the shape of its nearest guides (inverse-distance weights) and their length, so everything the
guides are combed into, the hair follows. The strands come in layers, as a production groom's:

- Undercoat: short and fine; fills under the coat so partings read dark.
- Main coat: the bulk of the fur.
- Guard hairs: few, longer.

That is all this chunk does: straight strands that follow the guides. The look is built up by
the operators wired below it, each its own chunk so a change to one cooks only it and what is
below: Groom Clump, Groom Bend, Groom Curl, Groom Frizz, and Groom Look for the material. Stack
them in any order, and as often as you like (big clumps, then a curl, then small clumps).

Each layer is one BasisCurves prim under Location, black at the root to white at the tip until
a Groom Look colours it. Aurora draws curves as thin tubes (`aurora:curveSides`).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, UsdShade
from scipy.spatial import cKDTree

from usd_chunks import chunk

if "groom_core" not in sys.modules:  # the shared helpers, beside this file
    _spec = importlib.util.spec_from_file_location("groom_core", Path(__file__).with_name("groom_core.py"))
    sys.modules["groom_core"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["groom_core"])
core = sys.modules["groom_core"]

_LOD_MODES = ["full", "preview", "camera"]
#: However few strands are kept, none gets wider than this many times its width.
_MAX_WIDEN = 40.0
#: Each layer's width, a share of Width.
_LAYER_WIDTH = {"undercoat": 0.6, "main": 1.0, "guard": 0.8}

read_guides = core.read_guides


def lod_keep(node, stage, roots, rng):
    """Which roots to keep, and how much wider their strands get, for the level of detail.

    full: all of them. preview: Preview Fraction of them, everywhere. camera: all within LOD
    Distance of the camera, and beyond it a share falling as the area a patch covers on
    screen (distance squared), never below LOD Minimum. The kept strands widen by one over
    the share (up to 40 times), so the fur covers as much with far fewer strands; Groom Look
    makes them see-through, as the many thin strands they stand in for are. Each root draws
    its own number once, so as the camera moves, strands thin out or fill in where the share
    changes and the rest stay put."""
    mode = node.get_param("lod").value
    draw = rng.random(len(roots))
    if mode == "preview":
        share = np.full(len(roots), max(_f(node, "preview_fraction"), 1e-4))
    elif mode == "camera":
        eye = _camera_position(stage, node.get_param("lod_camera").value)
        if eye is None:
            return np.ones(len(roots), bool), np.ones(len(roots))
        near = max(_f(node, "lod_distance"), 1e-6)
        dist = np.linalg.norm(roots - eye, axis=1)
        share = np.clip((near / np.maximum(dist, near)) ** 2, max(_f(node, "lod_min"), 1e-4), 1.0)
    else:
        return np.ones(len(roots), bool), np.ones(len(roots))
    keep = draw < share
    return keep, np.minimum(1.0 / share, _MAX_WIDEN)


def _camera_position(stage, path):
    prim = stage.GetPrimAtPath(path) if path and Sdf.Path.IsValidPathString(path) else None
    if not prim or not prim.IsA(UsdGeom.Camera):
        return None
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    return np.array(m.ExtractTranslation(), float)


def _f(node, name):
    return float(node.get_param(name).value)


def grow(node, stage, full=None):
    """The hair: (surface area, [(layer, strands, widths, lengths, normals, widen, preview)]) or
    None, `preview` marking the strands in the Preview share. With `full` False, only those
    strands are grown (the rest are never made); True, all of them. By default: all of them
    when the render hair is to be grown too, else only the preview's."""
    guides = core.read_guides(stage, node.get_param("guides").value)
    if guides is None:
        return None
    surface, groots, gshapes, glengths, points = guides
    segments = int(node.get_param("segments").value)
    if segments > 0:
        points = segments + 1
    rng = np.random.default_rng(int(node.get_param("seed").value))
    tree = cKDTree(groots)
    area = surface.total_area
    density = _f(node, "density")
    under, guard = _f(node, "undercoat"), _f(node, "guard")
    width = _f(node, "width")
    t = np.linspace(0, 1, points)
    # Full width most of the way, then thinning to a fine point over the last Taper Length
    # (smoothstep), as a hair does; Taper is how fine the point gets (1: to nothing, 2% kept).
    start = 1.0 - _f(node, "taper_length")
    ramp = np.clip((t - start) / max(1.0 - start, 1e-6), 0.0, 1.0)
    taper = (1.0 - min(_f(node, "taper"), 0.98) * ramp * ramp * (3 - 2 * ramp))[None, :]
    # The guides at the hair's points a strand, once, in float32: interpolating 150,000
    # strands is then a few weighted sums of small arrays, with no resampling after.
    gshapes32 = core.resample(gshapes, points).astype(np.float32)
    scale = {"undercoat": _f(node, "undercoat_length"), "main": 1.0, "guard": _f(node, "guard_length")}
    preview = min(max(_f(node, "preview"), 0.0), 100.0) / 100.0
    if full is None:
        full = preview >= 1.0 or bool(node.get_param("render_hair").value)
    out = []
    for layer, frac in (("undercoat", under), ("main", max(0.0, 1.0 - under - guard)), ("guard", guard)):
        count = int(area * density * frac)
        if count < 1:
            continue
        roots, normals = surface.roots(rng, count)
        # Each root's length variation, drawn before any are left out, so a strand kept in a
        # preview is the very strand the full hair has there.
        vary = 1.0 + _f(node, "strand_length_var") * (rng.random(len(roots)) * 2 - 1)
        keep, widen = lod_keep(node, stage, roots, rng)
        # Preview: this share of the strands, as they are (not widened), drawn from a generator
        # of their own so the same ones stay as the share goes up or down.
        shown = np.random.default_rng([int(node.get_param("seed").value), 77, core.LAYERS.index(layer)]).random(len(roots)) < preview
        if not full:
            keep &= shown
        roots, normals, widen, vary, shown = roots[keep], normals[keep], widen[keep], vary[keep], shown[keep]
        if len(roots) == 0:
            continue
        # One lookup of the nearest guides for both the shape and the length.
        near = core.nearest_guides(tree, groots, roots)
        shapes = core.interpolate(tree, groots, gshapes32, roots, near=near)
        idx, w = near
        lengths = (glengths[idx] * w).sum(1) * vary
        lengths *= scale[layer]
        shapes *= lengths.astype(np.float32)[:, None, None]
        shapes += roots.astype(np.float32)[:, None]
        S = shapes
        W = np.broadcast_to(width * _LAYER_WIDTH[layer] * taper, S.shape[:2])
        out.append((layer, S, W * widen[:, None], lengths, normals, widen, shown))
    return area, out


def execute(node):
    location = node.get_param("primpath_location").value
    if not (location and Sdf.Path.IsValidPathString(location)):
        return
    stage = node.get_stage()
    grown = grow(node, stage)
    if grown is None:
        node.get_param("readout").value = "no guides (or their surface)"
        return
    area, layers = grown
    UsdGeom.Xform.Define(stage, location)
    # No colour yet: the strands show their black (root) to white (tip) display colour, until a
    # Groom Look below gives them a hair material.
    look = core.ramp_material(stage, f"{location}/Looks/ramp")
    sides = int(node.get_param("sides").value)
    guides = node.get_param("guides").value
    preview = _f(node, "preview")
    # Under 100%, with Render Hair: the full hair for a final render (render purpose: the Render
    # chunk draws it, usdview by default does not) and the preview share for the viewport
    # (proxy purpose: usdview draws it, a render leaves it out). Every operator below works on
    # both. Without Render Hair, only the preview share, drawn by both.
    split = preview < 100 and bool(node.get_param("render_hair").value)
    total = shown_total = 0
    for layer, S, W, lengths, normals, widen, shown in layers:
        parts = [(layer, slice(None), UsdGeom.Tokens.render if split else None)]
        if split:
            parts.append((f"{layer}_preview", shown, UsdGeom.Tokens.proxy))
        for name, sel, purpose in parts:
            curves = core.write_hair(stage, f"{location}/{name}", layer, S[sel], W[sel], lengths[sel], normals[sel],
                                     widen[sel], area, guides, sides)
            UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(look)
            if purpose:
                curves.CreatePurposeAttr(purpose)
        if split:
            UsdGeom.Imageable(stage.GetPrimAtPath(f"{location}/{layer}")).SetProxyPrim(
                stage.GetPrimAtPath(f"{location}/{layer}_preview"))
        total += len(S)
        shown_total += int(shown.sum())
    if preview >= 100:
        text = f"{total:,} strands"
    elif split:
        text = f"{shown_total:,} strands in the viewport ({preview:g}%), {total:,} to render"
    else:
        text = f"{total:,} strands ({preview:g}% preview; Render Hair off: renders show these too)"
    node.get_param("readout").value = text


def main():
    flags = chunk.ChunkFlags.ParamFlags.LABELED
    pick = flags | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION
    glabel = chunk.ChunkFlags.GroupFlags.LABELED
    chunk_api = chunk.Chunk("Groom Hair")
    chunk_api.add_params([
        chunk.LineEdit("guides", "Guides", default_value="/Groom/Guides", flags=pick,
                       tooltip="Groom Guides' Location: the hair follows these guides and grows on their surface."),
        chunk.LineEdit("primpath_location", "Location", default_value="/Groom/Hair", flags=flags),
        chunk.Slider("preview", "Preview %", default_value=100.0, min_value=0.1, max_value=100.0, flags=flags,
                     tooltip="Grow only this percentage of the strands, as they are: quick to dial in, every "
                             "node below cooks that much less. 100: every strand everywhere."),
        chunk.Checkbox("render_hair", "Render Hair", default_value=True, flags=flags,
                       tooltip="With Preview under 100: also grow the full hair, for final renders (USD render "
                               "purpose), while the viewport shows the preview share (proxy purpose). Off: only the "
                               "preview share, for the quickest cooks while dialing in; renders show it too."),
        chunk.Slider("seed", "Seed", default_value=0, min_value=0, max_value=10000, is_int=True, flags=flags),
        chunk.Slider("density", "Density", default_value=250.0, min_value=1.0, max_value=5000.0, flags=flags,
                     tooltip="Strands per square scene unit, all layers together."),
        chunk.Slider("width", "Width", default_value=0.012, min_value=0.0005, max_value=1.0, flags=flags,
                     tooltip="Strand width at the root, in scene units."),
        chunk.Slider("taper", "Taper", default_value=1.0, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="How fine the tips get: 1 to a point, 0 as wide as the root."),
        chunk.Slider("taper_length", "Taper Length", default_value=0.35, min_value=0.01, max_value=1.0, flags=flags,
                     tooltip="The last part of each strand that thins to the tip (1: all along it)."),
        chunk.Slider("strand_length_var", "Length Variation", default_value=0.25, min_value=0.0, max_value=0.9,
                     flags=flags, tooltip="Each strand this much longer or shorter, so clumps end in staggered "
                                          "points rather than cut straight."),
        chunk.Slider("segments", "Segments", default_value=0, min_value=0, max_value=64, is_int=True, flags=flags,
                     tooltip="Segments a strand. 0: as many as the guides. More for curls and waves."),
        chunk.Slider("sides", "Tube Sides", default_value=4, min_value=3, max_value=16, is_int=True, flags=flags,
                     tooltip="Sides of the tube Aurora draws each strand as: more is rounder and heavier."),
    ])
    lod = chunk.Group("lod_grp", "Level of Detail", flags=glabel)
    lod.add_params([
        chunk.Menu("lod", "LOD", menu_items=_LOD_MODES, default_value="full", flags=flags,
                   tooltip="full: every strand. preview: a fraction everywhere, for the viewport. camera: "
                           "fewer, wider strands further from the camera."),
        chunk.Slider("preview_fraction", "Preview Fraction", default_value=0.05, min_value=0.001, max_value=1.0,
                     flags=flags, tooltip="With LOD preview: the share of strands kept (wider, to cover the same)."),
        chunk.LineEdit("lod_camera", "Camera", default_value="/World/cam", flags=pick,
                       tooltip="With LOD camera: the camera distance is measured from."),
        chunk.Slider("lod_distance", "LOD Distance", default_value=30.0, min_value=0.01, max_value=10000.0,
                     flags=flags, tooltip="Full detail within this distance of the camera; beyond, the share "
                                          "falls with the distance squared."),
        chunk.Slider("lod_min", "LOD Minimum", default_value=0.02, min_value=0.001, max_value=1.0, flags=flags,
                     tooltip="The smallest share of strands kept, however far away."),
    ])
    layers = chunk.Group("layers_grp", "Layers", flags=glabel)
    layers.add_params([
        chunk.Slider("undercoat", "Undercoat", default_value=0.5, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="Fraction of strands in the short undercoat."),
        chunk.Slider("undercoat_length", "Undercoat Length", default_value=0.5, min_value=0.05, max_value=1.0,
                     flags=flags),
        chunk.Slider("guard", "Guard Hairs", default_value=0.02, min_value=0.0, max_value=0.5, flags=flags,
                     tooltip="Fraction of strands that are long guard hairs."),
        chunk.Slider("guard_length", "Guard Length", default_value=1.5, min_value=1.0, max_value=4.0, flags=flags),
    ])
    chunk_api.add_params([lod, layers, chunk.Label("readout", "", default_value="")])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Grows dense fur or hair from Groom Guides' guides: undercoat, main coat and guard hairs.

        The strands come in three layers: a short undercoat, the main coat and a few long guard
        hairs. Roots spread evenly at Density over the guides' surface; each strand follows its
        nearest guides. The strands come out straight along the guides: wire Groom Clump,
        Groom Bend, Groom Curl and Groom Frizz below to shape them, in any order, and Groom
        Look to colour them. One BasisCurves prim per layer under Location.
        """,
    )
