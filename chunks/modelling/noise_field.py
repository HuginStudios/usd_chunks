"""Noise Field chunk -- a 0..1 noise primvar painted onto meshes, procedurally.

It writes a per-vertex float primvar that anything reading a field can use, and changes
nothing else: no point moves, and the material is only set aside while Show Field previews it. The primvar name is this chunk's own
param, so the wire from here to whatever reads it is visible and nothing is implied.

Two patterns:

* **Patches** -- soft blobs cut at **Threshold** with **Softness**: a Density Field for
  Scatter Points, dense where the noise is high, bare where it is low.
* **Fractal** -- OpenSimplex2 fBm (FastNoiseLite), the noise land and rock are made from:
  **Detail** octaves, each half the size of the last and **Roughness** as strong; **Warp**
  bends it by a slower noise so ridges meander; **Erosion** damps each octave where the ones
  before it are steep (Quilez's derivative fBm), so slopes come out smooth and streaked;
  **Ridges** folds it into sharp crests. About 0..1, 0.5 the middle. Read on the ground plane
  (across the up axis) for land, or in 3D for rock. A shaper chunk moves the points by it.

Both are read at each point's world position, so two meshes side by side get one continuous
field, and moving a mesh slides it through the noise. **Size** is the width of the biggest
feature, in scene units. **Only GeomSubsets** keeps the noise to those subsets' faces; every
other vertex gets 0 with Patches (bare) and 0.5 with Fractal (the middle: a shaper leaves it).

Fractal results are remembered between cooks under a hash of the points and the settings, so
a drag of another chunk's param downstream reads them back instead of working them out again.

Requires: pxr (OpenUSD), usd_chunks, numpy; pyfastnoiselite for Fractal only, asked for when
a Fractal cook first needs it (optional_requirements).
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import threading
from collections import OrderedDict

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt

from usd_chunks import chunk, chunk_core, chunk_stage, chunk_utils

try:  # Fractal only: Patches, and every network saved before Fractal, need nothing more
    from pyfastnoiselite import pyfastnoiselite as _fnl
except ImportError:
    _fnl = None

logger = logging.getLogger(__name__)
#: What Fractal takes: config()'s optional_requirements, spelled out there too.
_FRACTAL_PACKAGES = ("pyfastnoiselite>=0.0.7",)

PATCHES = "Patches"
FRACTAL = "Fractal"
GROUND = "Ground"
SPACE_3D = "3D"
#: Most octaves.
MAX_OCTAVES = 10
#: Step of the finite difference Erosion takes the slope of an octave with, in noise units.
_EPS = 1e-3


def _report(node, text: str) -> None:
    if (readout := node.get_param("readout")) is not None and readout.value != text:
        readout.value = text


#: Scatter Brush's paint colour: blue, since usdview highlights the selection in yellow.
_COLOUR = (0.15, 0.55, 1.0)

#: Each Noise Field's last full cook, by its layer identifier: (its settings, {mesh path:
#: values}). Below a drag, painted again instead of worked out afresh (see execute).
_LAST_COOK: dict = {}


def _own_settings(node) -> tuple:
    """Every param value of *node* but its readout: what its field depends on, beside the meshes."""
    return tuple((p.name, repr(p.value)) for p in chunk_core.iter_params_and_rows(node)
                 if p.name != "readout" and hasattr(p, "value"))


def _write_tint(out, mesh, values, colour):
    """Show the field: the surface's own colour moved toward *colour* by the field, and no
    material, since displayColor loses to any shader. Scatter Brush's Show Paint, for a field
    nothing paints. The layer is cleared on every cook, so unticking puts the look back.
    """
    base = mesh.GetDisplayColorAttr().Get()
    under = np.asarray(base, dtype=np.float64).reshape(-1, 3) if base else np.full((1, 3), 0.5)
    if len(under) != len(values):
        under = np.repeat(under[-1:], len(values), axis=0)
    tint = under + (colour - under) * np.clip(values, 0.0, 1.0)[:, None]
    display = UsdGeom.Gprim(out.GetPrim()).CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
    display.Set(Vt.Vec3fArray.FromNumpy(tint.astype(np.float32)))
    out.GetPrim().CreateRelationship("material:binding", False).SetTargets([])


def _hash(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def value_noise(p, seed=0):
    """Smooth value noise in 0..1 at (N, 3) points, one unit per lattice cell."""
    p = np.asarray(p, dtype=np.float64)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3.0 - 2.0 * f)
    out = np.zeros(len(p))
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1.0 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1.0 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1.0 - f[:, 2]
                out += wx * wy * wz * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def fbm(p, seed=0, octaves=3):
    """Fractal sum of value noise, normalised to 0..1."""
    total, amp, norm = np.zeros(len(p)), 1.0, 0.0
    for o in range(octaves):
        total += amp * value_noise(np.asarray(p) * (2.0 ** o), seed + o * 101)
        norm += amp
        amp *= 0.5
    return total / norm


def field(points, *, size, threshold, softness, seed, octaves=3):
    """The Patches pattern: 0..1 blobs at (N, 3) world points."""
    n = fbm(np.asarray(points) / max(size, 1e-9), seed, octaves)
    lo, hi = threshold - softness * 0.5, threshold + softness * 0.5
    t = np.clip((n - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


#: Fractal results, kept between cooks under a hash of their inputs: a drag of a param in a
#: chunk downstream recooks this one with the same points and settings, and it reads them back.
#: Least recently used go first once they pass _MEMO_MAX bytes. They are read-only: shared.
_MEMO: OrderedDict = OrderedDict()
_MEMO_LOCK = threading.Lock()
_MEMO_MAX = 256 * 1024 * 1024
_memo_bytes = 0


def _key(*parts) -> tuple:
    """A memo key: arrays by a hash of their bytes, everything else as it is."""
    out = []
    for part in parts:
        if isinstance(part, np.ndarray):
            x = np.ascontiguousarray(part)
            out.append((x.dtype.str, x.shape, hashlib.blake2b(x.data, digest_size=16).digest()))
        else:
            out.append(part)
    return tuple(out)


def _recall(key):
    with _MEMO_LOCK:
        value = _MEMO.get(key)
        if value is not None:
            _MEMO.move_to_end(key)
        return value


def _keep(key, value: np.ndarray) -> np.ndarray:
    global _memo_bytes
    value.flags.writeable = False
    with _MEMO_LOCK:
        if key not in _MEMO:
            _MEMO[key] = value
            _memo_bytes += value.nbytes
            while _memo_bytes > _MEMO_MAX and len(_MEMO) > 1:
                _memo_bytes -= _MEMO.popitem(last=False)[1].nbytes
    return value


def _ensure_fastnoise(node) -> bool:
    """Import pyfastnoiselite for a Fractal cook, asking to install it first if missing."""
    global _fnl
    if _fnl is not None:
        return True
    if not chunk.require_packages(node, _FRACTAL_PACKAGES):
        return False
    try:
        _fnl = importlib.import_module("pyfastnoiselite.pyfastnoiselite")
    except ImportError:
        logger.warning("pyfastnoiselite is installed but does not import; Fractal paints nothing")
        return False
    return True


def sampler(seed: int):
    """OpenSimplex2 noise, -1..1, at (D, N) coordinates in noise units (D is 2 or 3)."""
    # FastNoiseLite takes a C int: a seed past it wraps round instead of overflowing.
    gen = _fnl.FastNoiseLite((int(seed) + 2**31) % 2**32 - 2**31)
    gen.noise_type = _fnl.NoiseType.NoiseType_OpenSimplex2
    gen.frequency = 1.0

    def sample(coords: np.ndarray) -> np.ndarray:
        # FastNoiseLite takes float32; the coordinates were scaled in float64 first, so only the
        # noise-space position is rounded.
        return gen.gen_from_coords(np.ascontiguousarray(coords, dtype=np.float32)).astype(np.float64)

    return sample


def fractal(coords: np.ndarray, seed: int, octaves: int = 6, roughness: float = 0.5, warp: float = 0.0,
            erosion: float = 0.0, ridges: float = 0.0) -> np.ndarray:
    """fractal_once, remembered: see _MEMO."""
    key = _key(coords, int(seed), int(octaves), float(roughness), float(warp), float(erosion), float(ridges))
    hit = _recall(key)
    if hit is not None:
        return hit
    return _keep(key, fractal_once(coords, seed, octaves, roughness, warp, erosion, ridges))


def fractal_once(coords: np.ndarray, seed: int, octaves: int = 6, roughness: float = 0.5, warp: float = 0.0,
                 erosion: float = 0.0, ridges: float = 0.0) -> np.ndarray:
    """Fractal noise at (D, N) *coords* in units of the feature size, about -1..1.

    Pure function of its arguments: the same point always gets the same value, whatever else
    is sampled with it, which is what makes neighbouring meshes agree. *erosion* is the damping
    strength (Erosion 0..1 is passed in times four).
    """
    c = np.array(coords, dtype=np.float64)
    dims = len(c)
    if warp > 0.0:
        shifts = ((0.0, 0.0, 0.0), (17.3, -9.1, 5.7), (-4.2, 11.9, -13.6))
        bent = [sampler(seed + 101 * (k + 1))(c * 0.5 + np.array(shifts[k][:dims])[:, None]) for k in range(dims)]
        c = c + warp * np.stack(bent)
    sample = sampler(seed)
    total = np.zeros(c.shape[1])
    grad = np.zeros_like(c)
    amp, freq, norm = 1.0, 1.0, 0.0
    count = max(1, min(MAX_OCTAVES, int(octaves)))
    gain = 1.0
    for _ in range(count):   # summed as the octaves' amplitudes are, to the last bit
        norm += gain
        gain *= roughness
    offset = np.array([31.7, -47.3, 13.1][:dims])[:, None]
    for i in range(count):
        # Each octave gets its own offset so the octaves don't line up at the origin.
        oc = c * freq + offset * i
        n = sample(oc)
        if erosion > 0.0:
            # The octave's slope in the base's units, so the octaves add up as one surface's.
            # Taken before Ridges folds it: across a crest's fold the two samples straddle the
            # kink and read almost no slope, which left a thin line of undamped points on crests.
            for axis in range(dims):
                step = oc.copy()
                step[axis] += _EPS
                grad[axis] += amp * freq * (sample(step) - n) / _EPS
        if ridges > 0.0:
            n = (1.0 - ridges) * n + ridges * (1.0 - 2.0 * np.abs(n))
        if erosion > 0.0:
            n = n / (1.0 + erosion * (grad * grad).sum(axis=0))
        total += amp * n
        amp *= roughness
        freq *= 2.0
    return total / norm


def _coords(world: np.ndarray, size: float, space: str, up: int) -> np.ndarray:
    """(D, N) noise coordinates of (N, 3) world points: the ground plane's two axes, or all three."""
    axes = [0, 1, 2] if space == SPACE_3D else [a for a in (0, 1, 2) if a != up]
    return world[:, axes].T / size


def execute(node) -> None:
    stage = node.get_stage()
    layer = node.get_edit_context()
    if stage is None or layer is None:
        return
    if lreg := chunk.get_layer_manager():
        lreg.clear_layer(layer.identifier)
    is_f, is_i, is_s = chunk.is_param_t(float), chunk.is_param_t(int), chunk.is_param_t(str)
    paths = [p.strip() for p in node.get_param("prim_path", is_s).value.split(",") if p.strip()]
    name = node.get_param("primvar", is_s).value.strip() or "density"
    if not Sdf.Path.IsValidNamespacedIdentifier(name):
        # USD refuses the attribute, and the error would come out of the cook.
        _report(node, f"{name!r} is not a primvar name: use letters, digits and _, not starting with a digit")
        return
    subsets = {s.strip() for s in node.get_param("subsets", is_s).value.split(",") if s.strip()}
    if not paths:
        _report(node, "set the meshes to paint")
        return
    scene = node.get_scene()
    upstream = chunk_stage.get_upstream_stage(stage, scene, node) if scene is not None else stage
    size = max(1e-9, node.get_param("size", is_f).value)
    seed = node.get_param("seed", is_i).value
    pattern = node.get_param("pattern", is_s).value
    if pattern == FRACTAL and not _ensure_fastnoise(node):
        _report(node, "Fractal needs pyfastnoiselite -- install it when asked, or pip install pyfastnoiselite")
        return
    if pattern == FRACTAL:
        space = node.get_param("space", is_s).value
        up = 1 if UsdGeom.GetStageUpAxis(upstream).upper() == "Y" else 2
        knobs = dict(seed=seed, octaves=node.get_param("octaves", is_i).value,
                     roughness=float(np.clip(node.get_param("roughness", is_f).value, 0.0, 1.0)),
                     warp=max(0.0, node.get_param("warp", is_f).value),
                     erosion=max(0.0, node.get_param("erosion", is_f).value) * 4.0,
                     ridges=float(np.clip(node.get_param("ridges", is_f).value, 0.0, 1.0)))

        def paint(world):
            return 0.5 + 0.5 * fractal(_coords(world, size, space, up), **knobs)
    else:
        settings = dict(size=size, threshold=node.get_param("threshold", is_f).value,
                        softness=max(0.0, node.get_param("softness", is_f).value), seed=seed)

        def paint(world):
            return field(world, **settings)
    show = node.get_param("show_field", chunk.is_param_t(bool)).value
    colour = np.asarray(node.get_param("field_color").value or _COLOUR, dtype=np.float64) if show else None
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    painted, total, lit, lo, hi = 0, 0, 0.0, np.inf, -np.inf
    # Below a drag (the ground being reshaped above), each step worked the noise out again over
    # every point: over half a second on an island. The last full cook's values hold while the
    # settings and each mesh's size are the same; the release paints in full.
    own = _own_settings(node)
    cook_key = node.get_layer_identifier()
    last = _LAST_COOK.get(cook_key)
    kept = last[1] if last is not None and last[0] == own else None
    previewing = kept is not None and chunk.preview_cook(node)
    done = {}
    with Usd.EditContext(stage, chunk_utils.edit_target(stage, layer)):
        for path in paths:
            root = upstream.GetPrimAtPath(path)
            if not root:
                continue
            for prim in Usd.PrimRange(root):
                mesh = UsdGeom.Mesh(prim)
                if not mesh:
                    continue
                pts = mesh.GetPointsAttr().Get()
                if not pts:
                    continue
                values = kept.get(str(prim.GetPath())) if previewing else None
                if values is not None and len(values) == len(pts):
                    out = UsdGeom.PrimvarsAPI(stage.OverridePrim(prim.GetPath()))
                    pv = out.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(values.astype(np.float32)))
                    if colour is not None:
                        _write_tint(out, mesh, values, colour)
                    painted += 1
                    continue
                m = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
                world = np.asarray(pts, dtype=np.float64) @ m[:3, :3] + m[3, :3]
                values = paint(world)
                if subsets:
                    keep = np.zeros(len(pts), dtype=bool)
                    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
                    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
                    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
                    for sub in UsdGeom.Subset.GetAllGeomSubsets(mesh):
                        if sub.GetPrim().GetName() not in subsets:
                            continue
                        for face in sub.GetIndicesAttr().Get() or []:
                            keep[idx[starts[face]:starts[face] + counts[face]]] = True
                    values = np.where(keep, values, 0.5 if pattern == FRACTAL else 0.0)
                done[str(prim.GetPath())] = values
                out = UsdGeom.PrimvarsAPI(stage.OverridePrim(prim.GetPath()))
                pv = out.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                pv.Set(Vt.FloatArray.FromNumpy(values.astype(np.float32)))
                if colour is not None:
                    _write_tint(out, mesh, values, colour)
                painted += 1
                total += len(values)
                lit += float(values.sum())
                lo, hi = min(lo, float(values.min())), max(hi, float(values.max()))
    if not previewing:
        _LAST_COOK[cook_key] = (own, done)
    if not painted:
        _report(node, "no meshes found to paint")
        return
    if previewing:
        return  # the readout keeps the last full cook's
    where = f"primvars:{name} on {painted} mesh{'es' if painted != 1 else ''}"
    if pattern == FRACTAL:
        _report(node, f"{where} · {total:,} points · {lo:.2f} to {hi:.2f}")
    else:
        _report(node, f"{where} · {100.0 * lit / max(total, 1):.0f}% covered")


#: Tested looks for the Fractal pattern, sized in scene units. Island Cliffs suits an island
#: about 260 units across; Rolling Hills and Mountain Range are open land. The Primvar is left
#: as it is: a preset renaming it would cut off whatever reads the old name.
_FRACTAL = dict(pattern=FRACTAL, space=GROUND)
PRESETS = {
    "Custom": None,
    "Island Cliffs": dict(_FRACTAL, seed=7, size=45.0, octaves=8, roughness=0.47, warp=0.35, erosion=0.08,
                          ridges=0.55),
    "Rolling Hills": dict(_FRACTAL, seed=3, size=110.0, octaves=5, roughness=0.35, warp=0.2, erosion=0.0,
                          ridges=0.0),
    "Mountain Range": dict(_FRACTAL, seed=11, size=160.0, octaves=7, roughness=0.45, warp=0.2, erosion=0.0,
                           ridges=0.9),
}


def _apply_preset(owner, notice, sender):
    """Picking a preset fills the params; each stays editable afterwards."""
    menu = notice.data
    # Only a change of preset sets the params: the menu's notices also arrive when the chunk is
    # made or cooked, after a script's own values were set.
    if getattr(menu, "applied", None) == menu.value:
        return
    menu.applied = menu.value  # Custom too, so picking the same preset again re-applies it
    values = PRESETS.get(menu.value)
    if values is None:
        return
    node = menu.get_chunk()
    for name, value in values.items():
        node.get_param(name).value = value


def _on_pattern_changed(owner, notice, sender):
    """Show only the settings of the pattern picked."""
    node = owner.get_chunk()
    if node is None:
        return
    fractal_on = owner.value == FRACTAL
    for name, show in (("threshold", not fractal_on), ("softness", not fractal_on), ("fractal_grp", fractal_on)):
        if (param := node.get_param(name)) is not None:
            if show:
                param.unset_state(chunk.ChunkFlags.State.HIDDEN)
            else:
                param.set_state(chunk.ChunkFlags.State.HIDDEN)


def restore_params(node, prim) -> None:
    """On open, before the saved values are read back: the preset saved counts as applied.

    _apply_preset tells a pick from a repeat by what it last applied, which a reopened chunk
    has not seen; a host panel sending the menu's notice again would fill the preset in over
    the edits made after it.
    """
    menu = node.get_param("preset")
    attr = prim.GetAttribute("inputs:preset")
    if menu is not None and attr and attr.HasAuthoredValue():
        menu.applied = attr.Get()


def main() -> chunk.Chunk:
    chunk_api = chunk.Chunk("Noise Field")
    labeled = chunk.ChunkFlags.ParamFlags.LABELED
    gf = chunk.ChunkFlags.GroupFlags.COLLAPSABLE | chunk.ChunkFlags.GroupFlags.LABELED
    chunk_api.add_param(chunk.LineEdit(
        "prim_path", "Meshes", flags=labeled | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION,
        tooltip="Meshes (or parents of meshes) to paint. Comma-separate several.",
    ))
    chunk_api.add_param(chunk.LineEdit(
        "primvar", "Primvar", default_value="density", flags=labeled,
        tooltip="Name of the float primvar written. Wire it into a Scatter Points' Density Field, or "
        "the Field of a chunk that moves points by it.",
    ))
    chunk_api.add_param(chunk.LineEdit(
        "subsets", "Only GeomSubsets", flags=labeled,
        tooltip="Names of GeomSubsets that get the noise, comma separated; everything else is 0 (Patches) "
        "or 0.5, the middle (Fractal). Empty paints the whole mesh.",
    ))
    preset = chunk.Menu("preset", "Preset", menu_items=list(PRESETS), default_value="Custom", flags=labeled,
                        tooltip="A tested Fractal look: fills the params below, which stay editable.")
    preset.add_callback(_apply_preset, send_on_create=False)
    chunk_api.add_param(preset)
    pattern = chunk.Menu(
        "pattern", "Pattern", menu_items=[PATCHES, FRACTAL], default_value=PATCHES, flags=labeled,
        tooltip="Patches: soft blobs cut at Threshold, for scattering. Fractal: layered noise for land "
        "and rock, about 0..1 with 0.5 the middle (Ridges pulls it lower).",
    )
    pattern.add_callback(_on_pattern_changed, send_on_create=True)
    chunk_api.add_param(pattern)
    chunk_api.add_param(chunk.Spinbox("size", "Size", default_value=0.03,
                                      tooltip="Width of the biggest feature of the noise, in scene units."))
    chunk_api.add_param(chunk.Slider("threshold", "Threshold", min_value=0.0, max_value=1.0, default_value=0.5,
                                     tooltip="Patches: noise below this goes to 0. Higher = fewer, smaller "
                                     "clusters."))
    chunk_api.add_param(chunk.Slider("softness", "Softness", min_value=0.0, max_value=1.0, default_value=0.2,
                                     tooltip="Patches: how gradually the field fades out around the threshold."))
    chunk_api.add_param(chunk.Spinbox("seed", "Seed", default_value=0, is_int=True))
    look = chunk.Group("fractal_grp", "Fractal", icon="waves", flags=gf)
    look.add_params([
        chunk.Menu("space", "Space", menu_items=[GROUND, SPACE_3D], default_value=GROUND, flags=labeled,
                   tooltip="Ground: read across the up axis, so a point's height doesn't change its value "
                           "(land). 3D: read at the whole position (rock, overhangs)."),
        chunk.Slider("octaves", "Detail", default_value=6, min_value=1, max_value=MAX_OCTAVES, is_int=True,
                     flags=labeled, tooltip="Octaves of noise: each one adds features half the size of the last."),
        chunk.Slider("roughness", "Roughness", default_value=0.5, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="How strong each smaller octave is next to the one before (the gain)."),
        chunk.Slider("warp", "Warp", default_value=0.0, min_value=0.0, max_value=3.0, flags=labeled,
                     tooltip="Bend the noise by a slower noise first, so ridges and valleys meander."),
        chunk.Slider("erosion", "Erosion", default_value=0.0, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="Damp the small features where the larger ones are steep and keep them on flats "
                             "and crests: an eroded, streaked look once the field moves points."),
        chunk.Slider("ridges", "Ridges", default_value=0.0, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="Fold the noise into sharp crests: 0 rolling, 1 knife-edge ridges."),
    ])
    look.set_state(chunk.ChunkFlags.State.HIDDEN)
    chunk_api.add_param(look)
    display = chunk.Group("display_grp", "Display", icon="eye")
    display.add_param(chunk.ColorPicker(
        "field_color", "Field Color", default_value=_COLOUR,
        tooltip="What the field tints the surface toward, as Scatter Brush's Paint Color.",
    ))
    display.add_param(chunk.Checkbox(
        "show_field", "Show Field", default_value=False, flags=labeled,
        tooltip="Preview only: tint the surface by the field, as Scatter Brush's Show Paint does, with its "
        "material set aside so the tint is visible. Off, the material is untouched.",
    ))
    chunk_api.add_param(display)
    chunk_api.add_param(chunk.Label("readout", "nothing painted yet", default_value="nothing painted yet"))
    return chunk_api


def config() -> chunk.DefaultConfig:
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="waves",
        description="""
        Paints a 0..1 noise field on meshes: patches to scatter by, fractal noise for land, rock.

        Writes a float primvar (Primvar) on the meshes at Meshes and changes nothing else: no
        point moves, and the material is only set aside while Show Field previews the field. Read at world positions, so neighbouring meshes
        get one continuous field. Pattern Patches gives soft blobs cut at Threshold, a Density
        Field for Scatter Points. Pattern Fractal gives layered OpenSimplex2 noise, about 0..1
        with 0.5 the middle: Size is the width of the biggest feature, Detail the octaves,
        Roughness how strong the small ones are, Warp meanders it, Erosion streaks the slopes
        and Ridges folds it into crests. Space Ground reads it across the up axis (land), 3D
        at the whole position (rock), for a chunk that moves the points by a field. Preset
        fills in a tested look (it stays editable, and keeps Primvar): Island Cliffs for an
        island, Rolling Hills and Mountain Range for open land. Fractal needs pyfastnoiselite,
        asked for the first time it cooks.
        """,
        requirements=["numpy>=2,<3"],
        optional_requirements=["pyfastnoiselite>=0.0.7"],
    )
