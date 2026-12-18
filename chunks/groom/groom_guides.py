"""Groom Guides chunk -- guide strands grown on a surface, styled by a few key guides you drag.

Guides are the sparse strands a groom is styled with: Groom Hair fills in the dense hair
between them. They grow evenly spaced over every mesh under Surface, out along the normal,
leaning and bending over along Flow (down, by default, as gravity combs fur; or away from a
point, as fur is combed out from a nose), with a little Curl.

Key Guides style them by hand. Each row is one key guide: a root on the surface and a tip,
each with a move handle in the viewport (a mid handle bends it). Guides within Influence of a
key's root take its shape, fully at the root and fading out by Influence; a guide keeps its
own length. Dragging a tip reshapes a whole patch of fur.

The guides are written as linear BasisCurves at Location, with `groom:surface`, `groom:length`
and the key guides recorded on the prim for Groom Hair to read.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade

from usd_chunks import chunk

if "groom_core" not in sys.modules:  # the shared helpers, beside this file
    _spec = importlib.util.spec_from_file_location("groom_core", Path(__file__).with_name("groom_core.py"))
    sys.modules["groom_core"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["groom_core"])
core = sys.modules["groom_core"]

KEYS = "key_guides"
_FIELDS = ("root_x", "root_y", "root_z", "tip_x", "tip_y", "tip_z", "mid_x", "mid_y", "mid_z")
_FLOWS = ["down", "away from point", "along normal"]


def _surface(node):
    path = node.get_param("surface").value
    stage = node.get_stage()
    prim = stage.GetPrimAtPath(path) if path and Sdf.Path.IsValidPathString(path) else None
    return core.Surface.from_prim(prim) if prim else None


def _up(stage):
    return np.array([0.0, 0.0, 1.0]) if UsdGeom.GetStageUpAxis(stage).upper() == "Z" else np.array([0.0, 1.0, 0.0])


def _all_rows(node):
    """Every Key Guides row, in order, as (root, tip, mid or None), or None for a row never set
    (all zero): a row just added, waiting for its root to be dragged onto the surface."""
    group = node.get_param(KEYS)
    out = []
    for i in range(group.size):
        v = [float(group.get_indexed_param(n, i).value) for n in _FIELDS]
        root, tip, mid = np.array(v[0:3]), np.array(v[3:6]), np.array(v[6:9])
        out.append(None if not np.any(root) and not np.any(tip) else (root, tip, mid if np.any(mid) else None))
    return out


def _rows(node):
    """The key guides that are set."""
    return [row for row in _all_rows(node) if row is not None]


def _set_row(node, i, root=None, tip=None, mid=None):
    group = node.get_param(KEYS)
    for name, value in (("root", root), ("tip", tip), ("mid", mid)):
        if value is None:
            continue
        for axis, c in zip("xyz", value):
            group.get_indexed_param(f"{name}_{axis}", i).value = float(c)


def _flow(node, stage, roots):
    mode = node.get_param("flow").value
    if mode == "away from point":
        point = np.array([float(node.get_param(f"flow_{a}").value) for a in "xyz"])
        return roots - point
    if mode == "along normal":
        return np.zeros_like(roots)
    return np.broadcast_to(-_up(stage), roots.shape)


def build(node):
    """The guides: (roots, normals, strands in world space) or None."""
    surface = _surface(node)
    if surface is None:
        return None
    stage = node.get_stage()
    rng = np.random.default_rng(int(node.get_param("seed").value))
    spacing = max(float(node.get_param("spacing").value), 1e-4)
    count = max(1, int(surface.total_area / spacing ** 2))
    relax = int(node.get_param("relax").value)
    # Centroidal Voronoi placement: each guide at the centre of its own cell, cells near one size.
    roots, normals = surface.voronoi_roots(rng, count, relax) if relax > 0 else surface.roots(rng, count)
    points = max(2, int(node.get_param("points").value))
    t = np.linspace(0, 1, points)
    flow = np.array(_flow(node, stage, roots), float)
    swirl = math.radians(float(node.get_param("flow_noise").value))
    if swirl > 0:
        # The flow turned about each root's normal by smooth noise: neighbours together, the coat
        # sweeping one way here and another there rather than combed straight.
        seed = int(node.get_param("seed").value) + 11
        angle = swirl * core.smooth_noise(seed, roots, float(node.get_param("flow_noise_scale").value))
        flow = core.turn_about(flow, normals, angle)
    shapes = core.guide_shapes(rng, normals, flow, float(node.get_param("lean").value),
                               float(node.get_param("curl").value), t)
    shapes = core.bend_toward_keys(shapes, roots, normals, _rows(node), float(node.get_param("influence").value))
    length = float(node.get_param("length").value)
    lengths = length * (1.0 + float(node.get_param("length_var").value) * (rng.random(len(roots)) * 2 - 1))
    return roots, normals, roots[:, None, :] + shapes * lengths[:, None, None]


def execute(node):
    location = node.get_param("primpath_location").value
    if not (location and Sdf.Path.IsValidPathString(location)):
        return
    stage = node.get_stage()
    built = build(node)
    if built is None:
        node.get_param("readout").value = "no surface"
        return
    roots, normals, strands = built
    width = float(node.get_param("length").value) * 0.02
    curves = core.write_curves(stage, location, strands, np.full(strands.shape[:2], width), sides=3)
    prim = curves.GetPrim()
    prim.CreateAttribute("groom:surface", Sdf.ValueTypeNames.String).Set(node.get_param("surface").value)
    prim.CreateAttribute("groom:length", Sdf.ValueTypeNames.Float).Set(float(node.get_param("length").value))
    prim.CreateAttribute("groom:spacing", Sdf.ValueTypeNames.Float).Set(float(node.get_param("spacing").value))
    # Black at the root to white at the tip, so which way each guide grows shows.
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(core.ramp_material(stage, f"{location}_looks/ramp"))
    # Guides are for styling, not for rendering: Groom Hair draws the hair.
    UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
    # A locator per key guide handle, for the gizmos to hang off; a row not yet placed waits
    # above the top of the fur, its root to be dragged down onto the surface.
    top = strands.reshape(-1, 3)[np.argmax(strands.reshape(-1, 3) @ _up(stage))]
    for i, row in enumerate(_all_rows(node)):
        if row is None:
            root = top + _up(stage) * float(node.get_param("length").value) * (1 + i)
            row = (root, root + _up(stage) * float(node.get_param("length").value), None)
        root, tip, mid = row
        for name, p in (("root", root), ("tip", tip), ("mid", mid if mid is not None else (root + tip) / 2)):
            xf = UsdGeom.Xform.Define(stage, f"{location}_keys/key_{i}/{name}")
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*p))
    node.get_param("readout").value = f"{len(roots)} guides, {len(_rows(node))} keys"


def gizmos(node):
    """A move handle on each key guide's root, tip and mid."""
    location = node.get_param("primpath_location").value
    if not location:
        return []
    out = []
    for i in range(node.get_param(KEYS).size):
        for name, label in (("tip", "Tip"), ("root", "Root"), ("mid", "Bend")):
            out.append(chunk.Gizmo(f"{name}_{i}", type="translate", label=f"Key {i} {label}",
                                   driver=[f"{KEYS}.{name}_{a}[{i}]" for a in "xyz"],
                                   anchor=f"{location}_keys/key_{i}/{name}", marker="cube"))
    return out


def gizmo_changed(node, gizmo, value):
    """A dragged root lands on the surface (its tip moves with it); a tip or bend goes where it is put."""
    name, _, index = gizmo.partition("_")
    if name not in ("root", "tip", "mid") or not index.isdigit():
        return False
    i = int(index)
    value = np.array(value, float)
    if name != "root":
        _set_row(node, i, **{name: value})
        return True
    surface = _surface(node)
    if surface is None:
        _set_row(node, i, root=value)
        return True
    root, normal = surface.closest(value)
    group = node.get_param(KEYS)
    old_root = np.array([float(group.get_indexed_param(f"root_{a}", i).value) for a in "xyz"])
    old_tip = np.array([float(group.get_indexed_param(f"tip_{a}", i).value) for a in "xyz"])
    if not np.any(old_tip) or not np.any(old_root):
        # A new key: standing out along the normal, a guide's length long.
        tip = root + normal * float(node.get_param("length").value)
    else:
        tip = old_tip + (root - old_root)
    _set_row(node, i, root=root, tip=tip)
    return True


def main():
    flags = chunk.ChunkFlags.ParamFlags.LABELED
    pick = flags | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION
    chunk_api = chunk.Chunk("Groom Guides")
    chunk_api.add_params([
        chunk.LineEdit("surface", "Surface", default_value="/Body", flags=pick,
                       tooltip="The prim the fur grows on: every mesh under it."),
        chunk.LineEdit("primpath_location", "Location", default_value="/Groom/Guides", flags=flags),
        chunk.Slider("seed", "Seed", default_value=0, min_value=0, max_value=10000, is_int=True, flags=flags),
        chunk.Slider("spacing", "Spacing", default_value=0.35, min_value=0.01, max_value=10.0, flags=flags,
                     tooltip="About how far apart the guides grow, in scene units."),
        chunk.Slider("relax", "Voronoi Relax", default_value=6, min_value=0, max_value=30, is_int=True, flags=flags,
                     tooltip="Rounds of Lloyd relaxation: each guide moves to the centre of its Voronoi cell, so "
                             "every guide styles a patch of about the same size. 0: just evenly spread."),
        chunk.Slider("length", "Length", default_value=1.0, min_value=0.01, max_value=50.0, flags=flags,
                     tooltip="Guide length, in scene units."),
        chunk.Slider("length_var", "Length Variation", default_value=0.2, min_value=0.0, max_value=1.0,
                     flags=flags, tooltip="Each guide's length within this fraction either way."),
        chunk.Slider("points", "Points", default_value=5, min_value=2, max_value=32, is_int=True, flags=flags,
                     tooltip="Points along each guide (and each hair Groom Hair makes from them)."),
        chunk.Slider("lean", "Lean", default_value=0.9, min_value=0.0, max_value=3.0, flags=flags,
                     tooltip="0: straight out from the surface. Higher: lying down along Flow."),
        chunk.Slider("curl", "Curl", default_value=0.1, min_value=0.0, max_value=1.0, flags=flags,
                     tooltip="A turn of helix about each guide, its radius this fraction of the length."),
        chunk.Menu("flow", "Flow", menu_items=_FLOWS, default_value="down", flags=flags,
                   tooltip="Which way the guides lie: down (the stage's), away from a point, or straight out."),
        chunk.Slider("flow_x", "Flow From X", default_value=0.0, min_value=-1000.0, max_value=1000.0, flags=flags),
        chunk.Slider("flow_y", "Flow From Y", default_value=0.0, min_value=-1000.0, max_value=1000.0, flags=flags),
        chunk.Slider("flow_z", "Flow From Z", default_value=0.0, min_value=-1000.0, max_value=1000.0, flags=flags),
        chunk.Slider("flow_noise", "Flow Variation", default_value=0.0, min_value=0.0, max_value=180.0, flags=flags,
                     tooltip="How far, in degrees, the flow turns about the surface from place to place: swirls "
                             "and sweeps rather than combed straight."),
        chunk.Slider("flow_noise_scale", "Variation Size", default_value=3.0, min_value=0.01, max_value=1000.0,
                     flags=flags, tooltip="About how big the swirls are, in scene units."),
        chunk.Slider("influence", "Influence", default_value=2.0, min_value=0.0, max_value=100.0, flags=flags,
                     tooltip="How far round a key guide's root the guides follow it."),
    ])
    keys = chunk.ListGroup(KEYS, "Key Guides")
    keys.add_params([chunk.Slider(n, n.replace("_", " ").title(), default_value=0.0, min_value=-1000.0,
                                  max_value=1000.0, flags=flags) for n in _FIELDS])
    chunk_api.add_params([keys, chunk.Label("readout", "", default_value="")])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Grows guide strands on a surface for a fur or hair groom, styled by key guides you drag.

        Guides grow evenly spaced over every mesh under Surface, out along the normal and
        leaning over along Flow (down, away from a point, or straight out), with Curl. Each
        Key Guides row is a hand-styled guide with move handles on its root, tip and bend:
        guides within Influence take its shape, so dragging one tip combs a patch of fur. A
        dragged root lands on the surface. Writes linear BasisCurves (guide purpose) at
        Location for Groom Hair to fill in.
        """,
    )
