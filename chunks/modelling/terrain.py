"""Terrain chunk -- moves ground points up by a field: hills, islands, cliffs and beaches.

The shaper half of mesh -> field -> shape. A field chunk (Noise Field's Fractal pattern, a
Height or Proximity Field, a painted mask) writes a 0..1 primvar on the ground; this chunk
reads it and moves each point along the stage's up axis by Height times how far the field is
from Midpoint. Any field works, so a curve's Proximity Field makes a ridge along the curve and
a painted mask lifts exactly where it was painted.

On top of the push it does what only land needs, all read at world positions so tiles join:

* **Island** raises a round island from a flat grid before the field's relief: leaning,
  stretched, on a shoulder, in benches, with a crater or a lagoon, and coves for beaches.
* **Follow the Shape** fades the relief to nothing at Water Level (Shore Calm), drops the sea
  floor away (Below Water) and gives high ground more relief (Grow With Height).
* **Cliffs** steps the ground above the beach into ledges with sheer walls between them. Only
  the broad shape is stepped, so the field's small bumps ride on the ledges instead of flipping
  single points a whole step: the broad shape is the field smoothed on a raster of the mesh.

Requires: pxr (OpenUSD), usd_chunks, numpy, scipy, pyfastnoiselite.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt
from pyfastnoiselite.pyfastnoiselite import FastNoiseLite, NoiseType
from scipy import ndimage

from usd_chunks import chunk, chunk_stage, chunk_utils

#: The longest side of the raster Cliffs smooths the field on, in cells.
MAX_RASTER = 2048


def _report(node, text: str) -> None:
    if (readout := node.get_param("readout")) is not None and readout.value != text:
        readout.value = text


#: Results of the pure functions below (the island's shape, the blocks, the smoothed field),
#: kept between cooks under a hash of their inputs: a drag of Height or a terrace slider changes
#: none of them, so the cook reads them back. Least recently used go first past _MEMO_MAX bytes.
#: They are read-only: shared.
_MEMO: OrderedDict = OrderedDict()
_MEMO_LOCK = threading.Lock()
_MEMO_MAX = 256 * 1024 * 1024
_memo_bytes = 0


def _key(*parts) -> tuple:
    out = []
    for part in parts:
        if isinstance(part, np.ndarray):
            x = np.ascontiguousarray(part)
            out.append((x.dtype.str, x.shape, hashlib.blake2b(x.data, digest_size=16).digest()))
        else:
            out.append(part)
    return tuple(out)


def _remembered(key, make):
    global _memo_bytes
    with _MEMO_LOCK:
        hit = _MEMO.get(key)
        if hit is not None:
            _MEMO.move_to_end(key)
            return hit
    value = make()
    value.flags.writeable = False
    with _MEMO_LOCK:
        if key not in _MEMO:
            _MEMO[key] = value
            _memo_bytes += value.nbytes
            while _memo_bytes > _MEMO_MAX and len(_MEMO) > 1:
                _memo_bytes -= _MEMO.popitem(last=False)[1].nbytes
    return value


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    if e1 <= e0:
        return (x >= e0).astype(np.float64)
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sampler(seed: int):
    gen = FastNoiseLite(int(seed))
    gen.noise_type = NoiseType.NoiseType_OpenSimplex2
    gen.frequency = 1.0

    def sample(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """-1..1 at (u, v) in noise units."""
        return gen.gen_from_coords(np.ascontiguousarray(np.stack([u, v]), dtype=np.float32)).astype(np.float64)

    return sample


def push(values: np.ndarray, midpoint: float) -> np.ndarray:
    """The field as a push of -1..1: 0 at *midpoint*, 1 at the far end of the field's 0..1 from it."""
    return (values - midpoint) / max(midpoint, 1.0 - midpoint, 1e-6)


def relief_weight(base: np.ndarray, water: float, shore: float, grow: float, top: float) -> np.ndarray:
    """0..1 per point: how much relief the shape below gets. Shore Calm fades it out down to
    the water line over *shore* units; Grow With Height scales it from (1 - grow) at the water
    to 1 at *top* units above it."""
    w = _smoothstep(water, water + shore, base) if shore > 0.0 else np.ones_like(base)
    if grow > 0.0 and top > 0.0:
        w = w * ((1.0 - grow) + grow * np.clip((base - water) / top, 0.0, 1.0))
    return w


def terraces(h: np.ndarray, water: float, step: float, sharpness: float, start: float,
             shift: np.ndarray | float = 0.0, min_soft: np.ndarray | float = 0.0) -> np.ndarray:
    """Step the ground above *start* into ledges *step* units tall: within each step the height
    eases from one ledge to the next over the middle (1 - sharpness) of it -- 1 is a sheer wall,
    0 no terraces. *shift* (in steps, per point) raises the ledges here and lowers them there,
    so the walls wander instead of ringing the hill. Below *start* (the beach) nothing changes,
    and the first step fades in over one step height so the shore doesn't end in a wall.
    *min_soft* (a share of the step, per point) keeps a wall at least that soft: on steep ground
    a sheer wall is thinner than the mesh, and its points flip to the ledge above one by one."""
    if step <= 0.0 or sharpness <= 0.0:
        return h
    above = (h - water) / step + shift
    k = np.floor(above)
    f = above - k
    soft = np.clip(np.maximum(1.0 - sharpness, min_soft), 1e-3, 1.0)
    f = np.clip((f - 0.5) / soft + 0.5, 0.0, 1.0)
    f = f * f * (3.0 - 2.0 * f)
    stepped = water + (k + f - shift) * step
    return h + (stepped - h) * _smoothstep(start, start + step, h)


def _spacing(flat: np.ndarray, counts: np.ndarray, indices: np.ndarray) -> float:
    """The mesh's typical edge length across the ground (the median of each face's first edge)."""
    if not len(counts) or counts.sum() != len(indices) or indices.max(initial=-1) >= len(flat):
        return 0.0
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])[counts >= 2]
    if not len(starts):
        return 0.0
    return float(np.median(np.linalg.norm(flat[indices[starts]] - flat[indices[starts + 1]], axis=1)))


def _hash01(i: np.ndarray, j: np.ndarray, seed: int) -> np.ndarray:
    """0..1 per integer cell (i, j): the same cell always gets the same number."""
    h = (i.astype(np.uint64) * np.uint64(0x9E3779B1) ^ j.astype(np.uint64) * np.uint64(0x85EBCA77)
         ^ np.uint64(seed * 0xC2B2AE3D & 0xFFFFFFFF))
    h ^= h >> np.uint64(15)
    h *= np.uint64(0x2C1B3C6D)
    h ^= h >> np.uint64(12)
    h *= np.uint64(0x297A2D39)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


def blocks(a: np.ndarray, b: np.ndarray, size: float, seed: int) -> np.ndarray:
    """0..1 per point, constant inside each block of a Voronoi pattern about *size* across and
    jumping at its edges: the rock's joints. A pure function of the position."""
    def make():
        u, v = np.asarray(a, dtype=np.float64) / size, np.asarray(b, dtype=np.float64) / size
        ci, cj = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        best = np.full(u.shape, np.inf)
        value = np.zeros(u.shape)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                i, j = ci + di, cj + dj
                # One seed point per cell, somewhere inside it.
                d = (i + _hash01(i, j, seed) - u) ** 2 + (j + _hash01(i, j, seed + 1) - v) ** 2
                closer = d < best
                best = np.where(closer, d, best)
                value = np.where(closer, _hash01(i, j, seed + 2), value)
        return value
    return _remembered(_key("blocks", a, b, float(size), int(seed)), make)


def vertex_normals(points: np.ndarray, counts, indices, left_handed: bool = False) -> np.ndarray:
    """Smooth per-point normals: the area-weighted mean of the faces round each point."""
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    normals = np.zeros_like(points)
    if len(counts) and counts.max() >= 3 and len(indices) == counts.sum() and indices.max(initial=-1) < len(points):
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        corners, faces = [], []
        for k in range(3, int(counts.max()) + 1):
            s = starts[counts >= k]
            a, b, c = points[indices[s]], points[indices[s + k - 2]], points[indices[s + k - 1]]
            face = np.cross(b - a, c - a)
            for corner in (indices[s], indices[s + k - 2], indices[s + k - 1]):
                corners.append(corner)
                faces.append(face)
        corner, face = np.concatenate(corners), np.concatenate(faces)
        for axis in range(3):
            normals[:, axis] = np.bincount(corner, weights=face[:, axis], minlength=len(points))
    if left_handed:
        normals = -normals
    length = np.linalg.norm(normals, axis=1)
    return normals / np.where(length > 0.0, length, 1.0)[:, None]


def island(a: np.ndarray, b: np.ndarray, radius: float, wobble: float, seed: int, lean: float = 0.0,
           angle: float = 0.0, stretch: float = 1.0, shoulder: float = 0.0, peak: float = 1.8,
           beaches: int = 0, beach_angle: float = 0.0, beach_spread: float = 60.0, beach_size: float = 30.0,
           beach_width: float = 0.0, levels: int = 0, level_walls: float = 0.7,
           level_cover: float = 1.0, crater: float = 0.0, crater_floor: float = -0.3,
           crater_rim: float = 0.1, crater_walls: float = 0.6) -> np.ndarray:
    """The island's base shape, in units of Island Height: 1 at the summit, 0 at the coast
    (Radius out, moved in and out by Coast Wobble), down to -0.5 out to sea. Remembered.

    Concave like a real island -- steep in the middle, easing out to a gentle beach -- with a
    slight slope left at the coast so the shore isn't one flat sheet at the water, and a shelf
    under the water before the sea floor drops away.

    *lean* (0..1) moves the summit from the world origin toward *angle* (degrees from the first
    axis) and brings the coast in on that side, so the island has a steep face there and a long
    slope away from it. *stretch* (1 or more) narrows it across that direction into a ridge.
    *shoulder* (0..1) adds a shelf round the coast that rises quickly to that share of the
    height, then climbs gently until the peak (steeper the higher *peak*) rises out of it.
    *beaches* coves, the first at *beach_angle* and each next *beach_spread* degrees further
    round, *beach_size* degrees across, push the land back from the water by up to
    *beach_width* units. *levels* lifts the land in broad benches (*level_walls* how steep,
    *level_cover* how much of the island). *crater* sinks a bowl that far across round the
    summit, its floor at *crater_floor* (below 0 the sea fills it), a *crater_rim* lip round it,
    *crater_walls* how steep its inner wall is."""
    args = (radius, wobble, seed, lean, angle, stretch, shoulder, peak, beaches, beach_angle, beach_spread,
            beach_size, beach_width, levels, level_walls, level_cover, crater, crater_floor, crater_rim, crater_walls)
    return _remembered(_key("island", a, b, *(float(x) for x in args)), lambda: _island_once(a, b, *args))


#: island_unkept's last answer, [key, value]: one, not the memo's many. Its points move with
#: Height, so each step of a drag would fill the memo with a result never asked for again; a
#: terrace or breakup drag leaves them where they are and reads this back.
_LAST_UNKEPT: list = [None, None]


def island_unkept(a: np.ndarray, b: np.ndarray, **shape) -> np.ndarray:
    """island() at points that move with every edit: only the last answer is remembered."""
    names = ("radius", "wobble", "seed", "lean", "angle", "stretch", "shoulder", "peak", "beaches",
             "beach_angle", "beach_spread", "beach_size", "beach_width", "levels", "level_walls",
             "level_cover", "crater", "crater_floor", "crater_rim", "crater_walls")
    defaults = island.__defaults__
    full = dict(zip(names[-len(defaults):], defaults, strict=True))
    full.update(shape)
    args = tuple(full[n] for n in names)
    key = _key("unkept", a, b, *(float(x) for x in args))
    with _MEMO_LOCK:
        if _LAST_UNKEPT[0] == key:
            return _LAST_UNKEPT[1]
    value = _island_once(a, b, *args)
    value.flags.writeable = False
    with _MEMO_LOCK:
        _LAST_UNKEPT[:] = [key, value]
    return value


def _island_once(a, b, radius, wobble, seed, lean, angle, stretch, shoulder, peak, beaches, beach_angle,
                 beach_spread, beach_size, beach_width, levels, level_walls, level_cover, crater, crater_floor,
                 crater_rim, crater_walls) -> np.ndarray:
    seed = int(seed)
    ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    along = a * ca + b * sa - lean * radius
    across = (-a * sa + b * ca) * max(stretch, 1e-3)
    # The distance from the summit to the coast, per direction: short toward the lean, long away.
    reach = radius * (1.0 - 0.9 * lean * np.cos(np.arctan2(across, along)))
    d = np.hypot(along, across) / np.maximum(reach, 1e-6)
    if wobble > 0.0:
        d = d * (1.0 + wobble * _sampler(seed + 303)(a / radius * 1.5, b / radius * 1.5))
    edge = 0.08  # the slope left at the coast, as a share of the height per radius
    t = np.clip(1.0 - d, 0.0, 1.0)
    if beaches > 0 and beach_width > 0.0:
        # In each cove the profile starts Beach Width further in; the strand before it keeps
        # only the gentle slope at the coast.
        da, db = a - lean * radius * ca, b - lean * radius * sa
        phi = np.degrees(np.arctan2(db, da))
        cove = np.zeros_like(t)
        half = max(beach_size, 1e-3) / 2.0
        for i in range(int(beaches)):
            off = np.abs((phi - beach_angle - i * beach_spread + 180.0) % 360.0 - 180.0)
            cove = np.maximum(cove, 1.0 - _smoothstep(0.4 * half, half, off))
        # Beach Width in the mesh's units: d grows about in step with the distance from the
        # summit along each ray, so d per unit is d / distance.
        w = np.clip(cove * beach_width * d / np.maximum(np.hypot(da, db), 1e-6), 0.0, 0.9)
        t = np.clip((t - w) / (1.0 - w), 0.0, 1.0)
    rise = t ** max(peak, 0.1)
    if shoulder > 0.0:
        shelf = 1.0 - (1.0 - np.clip(t / 0.4, 0.0, 1.0)) ** 1.3
        rise = np.maximum(rise, shoulder * (0.7 * shelf + 0.3 * t))
    if levels > 0:
        n = int(levels)
        # Where each bench's edge sits wanders by up to a third of a level; the heights don't.
        # Not at the coast: there it would pin a wide strip of land flat at the water.
        s = rise * n
        s = np.clip(s + 0.35 * _smoothstep(0.0, 1.0, s) * _sampler(seed + 404)(a / radius * 2.5, b / radius * 2.5),
                    0.0, n)
        whole = np.minimum(np.floor(s), n - 1)
        wall = float(np.clip(1.0 - level_walls, 0.05, 1.0))  # the wall's share of a level
        bench = (whole + _smoothstep(0.0, wall, s - whole)) / n
        # Shelves keep a little of the slope, so water still runs off them.
        stepped = 0.85 * bench + 0.15 * rise
        if level_cover < 1.0:
            m = 0.5 + 0.5 * _sampler(seed + 505)(a / radius * 1.2, b / radius * 1.2)
            # The threshold runs past both ends of m's 0..1, so Cover 0 steps nowhere and 1 everywhere.
            c = 1.24 * (1.0 - float(np.clip(level_cover, 0.0, 1.0))) - 0.12
            stepped = rise + (stepped - rise) * _smoothstep(c - 0.12, c + 0.12, m)
        rise = stepped
    if crater > 0.0:
        q = np.hypot(along, across) / (0.5 * crater)
        if wobble > 0.0:
            q = q * (1.0 + 0.5 * wobble * _sampler(seed + 606)(a / crater * 3.0, b / crater * 3.0))
        wall = 0.05 + 0.6 * (1.0 - float(np.clip(crater_walls, 0.0, 1.0)))
        lip = crater_rim * np.exp(-(((q - 1.0) / 0.35) ** 2))
        # Inside the rim the ground falls to the floor; the lip rides on the slope outside it.
        rise = crater_floor + (rise + lip - crater_floor) * _smoothstep(1.0 - wall, 1.0, q)
    land = (1.0 - edge) * rise + edge * (1.0 - d)
    sea = -edge * (d - 1.0) - 0.42 * _smoothstep(1.15, 1.8, d)
    return np.where(d <= 1.0, land, sea)


def broad(a: np.ndarray, b: np.ndarray, values: np.ndarray, cell: float, width: float):
    """The broad shape of a field read at points (a, b): a function giving it at any (a, b).

    The field is binned onto a raster of the points' footprint (*cell* across, empty cells
    taking their nearest neighbour), smoothed so the features much smaller than *width* go,
    and read back bilinearly. Remembered."""
    a0, b0 = float(a.min()), float(b.min())
    span = max(float(a.max()) - a0, float(b.max()) - b0, 1e-9)
    cell = max(cell, span / (MAX_RASTER - 1), 1e-9)
    nx = int(np.ceil((float(a.max()) - a0) / cell)) + 1
    ny = int(np.ceil((float(b.max()) - b0) / cell)) + 1

    def make():
        ia = np.clip(np.rint((a - a0) / cell).astype(np.int64), 0, nx - 1)
        ib = np.clip(np.rint((b - b0) / cell).astype(np.int64), 0, ny - 1)
        flat = ib * nx + ia
        total = np.bincount(flat, weights=values, minlength=nx * ny)
        count = np.bincount(flat, minlength=nx * ny)
        grid = (total / np.maximum(count, 1)).reshape(ny, nx)
        empty = (count == 0).reshape(ny, nx)
        if empty.any():
            near = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
            grid = grid[near[0], near[1]]
        # A narrow blur: features a third of *width* across keep half their height. Wider, it
        # also flattens the broad features the ledges should follow (the island's walls moved
        # off the cliff lines of the noise they came from); narrower, single points flip a whole
        # ledge where a small bump crosses it.
        return ndimage.gaussian_filter(grid, sigma=0.06 * width / cell, mode="nearest")

    smooth = _remembered(_key("broad", a, b, values, float(cell), float(width)), make)

    def read(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(smooth, [(qb - b0) / cell, (qa - a0) / cell], order=1, mode="nearest")

    return read


def _field_values(mesh: UsdGeom.Mesh, name: str, count: int) -> np.ndarray | None:
    """The field's per-point values on *mesh*, or None when it has none that fit its points."""
    pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar(name) if name else None
    if not pv or not pv.HasValue():
        return None
    values = np.asarray(pv.ComputeFlattened(), dtype=np.float64).reshape(-1)
    if len(values) == count:
        return values
    if len(values) == 1:
        return np.full(count, values[0])
    return None


def execute(node) -> None:
    stage = node.get_stage()
    layer = node.get_edit_context()
    if stage is None or layer is None:
        return
    is_f, is_i, is_s = chunk.is_param_t(float), chunk.is_param_t(int), chunk.is_param_t(str)
    paths = [p.strip() for p in node.get_param("prim_path", is_s).value.split(",") if p.strip()]
    if not paths:
        _report(node, "set the ground meshes")
        return
    name = node.get_param("field", is_s).value.strip()
    seed = node.get_param("seed", is_i).value
    height = node.get_param("height", is_f).value
    midpoint = float(np.clip(node.get_param("midpoint", is_f).value, 0.0, 1.0))
    water = node.get_param("water_level", is_f).value
    shore = max(0.0, node.get_param("shore_calm", is_f).value)
    grow = float(np.clip(node.get_param("grow_with_height", is_f).value, 0.0, 1.0))
    top = max(0.0, node.get_param("full_relief_at", is_f).value)
    dip = node.get_param("below_water", is_f).value
    island_h = node.get_param("island_height", is_f).value
    shape = dict(radius=max(1e-6, node.get_param("island_radius", is_f).value),
                 wobble=max(0.0, node.get_param("coast_wobble", is_f).value), seed=seed,
                 lean=float(np.clip(node.get_param("island_lean", is_f).value, 0.0, 0.95)),
                 angle=node.get_param("lean_angle", is_f).value,
                 stretch=max(1.0, node.get_param("island_stretch", is_f).value),
                 shoulder=float(np.clip(node.get_param("island_shoulder", is_f).value, 0.0, 1.0)),
                 peak=max(0.1, node.get_param("island_peak", is_f).value),
                 beaches=node.get_param("beaches", is_i).value,
                 beach_angle=node.get_param("beach_angle", is_f).value,
                 beach_spread=node.get_param("beach_spread", is_f).value,
                 beach_size=node.get_param("beach_size", is_f).value,
                 beach_width=max(0.0, node.get_param("beach_width", is_f).value),
                 levels=node.get_param("island_levels", is_i).value,
                 level_walls=node.get_param("level_walls", is_f).value,
                 level_cover=node.get_param("level_cover", is_f).value,
                 crater=max(0.0, node.get_param("crater", is_f).value),
                 crater_floor=node.get_param("crater_floor", is_f).value,
                 crater_rim=node.get_param("crater_rim", is_f).value,
                 crater_walls=node.get_param("crater_walls", is_f).value)
    step = max(0.0, node.get_param("terrace_step", is_f).value)
    sharp = float(np.clip(node.get_param("terrace_sharpness", is_f).value, 0.0, 1.0))
    breakup = max(0.0, node.get_param("terrace_breakup", is_f).value)
    breakup_size = max(0.1, node.get_param("breakup_size", is_f).value)
    fracture = max(0.0, node.get_param("terrace_fracture", is_f).value)
    fracture_size = max(0.1, node.get_param("fracture_size", is_f).value)
    min_slope = max(0.0, node.get_param("terrace_min_slope", is_f).value)

    scene = node.get_scene()
    upstream = chunk_stage.get_upstream_stage(stage, scene, node) if scene is not None else stage
    up = 1 if UsdGeom.GetStageUpAxis(upstream).upper() == "Y" else 2
    across = (0, 2) if up == 1 else (0, 1)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    # Every mesh first: Cliffs smooths the field on one raster across all of them, so tiles agree.
    grounds, missing, others = [], 0, set()
    for path in paths:
        root = upstream.GetPrimAtPath(path)
        if not root:
            continue
        for prim in Usd.PrimRange(root):
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get() if mesh else None
            if not pts:
                continue
            m = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            world = np.asarray(pts, dtype=np.float64) @ m[:3, :3] + m[3, :3]
            values = _field_values(mesh, name, len(world))
            if values is None:
                missing += 1
                others.update(pv.GetPrimvarName() for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars()
                              if pv.GetTypeName() == Sdf.ValueTypeNames.FloatArray
                              and pv.GetPrimvarName() != "displayOpacity")
            n = np.zeros(len(world)) if values is None else push(values, midpoint)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
            grounds.append((prim, mesh, m, world, n, counts, indices))
    if not grounds:
        _report(node, "no meshes found")
        return

    def base_at(qa, qb, flat, keep=True):
        if not island_h:
            return flat
        return flat + island_h * (island(qa, qb, **shape) if keep else island_unkept(qa, qb, **shape))

    smooth = None
    peak_h = water
    if step > 0.0:
        everything = np.concatenate([g[3] for g in grounds])
        spacing = min((s for g in grounds if (s := _spacing(g[3][:, across], g[5], g[6])) > 0.0), default=step)
        smooth = broad(everything[:, across[0]], everything[:, across[1]], np.concatenate([g[4] for g in grounds]),
                       spacing, step)

    def coarse_at(qa, qb, q):
        """The broad ground at (qa, qb) over base *q* there: only the field's features at least
        a step wide."""
        return q + height * smooth(qa, qb) * relief_weight(q, water, shore, grow, top)

    if smooth is not None:
        # The summit's height, over all the meshes: the terraces fade out over the top two steps.
        peak_h = max(float(coarse_at(g[3][:, across[0]], g[3][:, across[1]],
                                     base_at(g[3][:, across[0]], g[3][:, across[1]], g[3][:, up])).max())
                     for g in grounds)
    meshes, points, lo, hi = 0, 0, np.inf, -np.inf
    with Usd.EditContext(stage, chunk_utils.edit_target(stage, layer)):
        for prim, mesh, m, world, n, counts, indices in grounds:
            a, b, flat = world[:, across[0]], world[:, across[1]], world[:, up].copy()
            base = base_at(a, b, flat)
            h = base + height * n * relief_weight(base, water, shore, grow, top)
            # Below the water the ground sinks by up to Below Water, gently (over four times that
            # depth), so the sea floor falls away from the shore instead of lying at the waterline.
            under = _smoothstep(0.0, max(shore, 4.0 * dip, 1e-6), water - base)
            stepped = h
            if smooth is not None:
                spacing = _spacing(world[:, across], counts, indices)
                # Neighbours read the island's base where they are, and this mesh's own height
                # under it, so a point gets the same slope on any tile.
                coarse = coarse_at(a, b, base)
                e = max(step * 0.25, 1e-3)
                east, west = coarse_at(a + e, b, base_at(a + e, b, flat)), coarse_at(a - e, b, base_at(a - e, b, flat))
                north, south = coarse_at(a, b + e, base_at(a, b + e, flat)), coarse_at(a, b - e, base_at(a, b - e, flat))
                da, db = east - west, north - south
                rise = np.hypot(da, db) / (2.0 * e)
                shift = 0.0
                if breakup > 0.0:
                    shift = breakup * _sampler(seed + 505)(a / breakup_size, b / breakup_size)
                if fracture > 0.0:
                    shift = shift + fracture * blocks(a, b, fracture_size, seed + 707)
                # Each wall eases over at least two of the mesh's cells sideways: sharper than
                # that, a wall on steep ground is thinner than the mesh can show.
                ledges = terraces(coarse, water, step, sharp, water + shore, shift,
                                  min_soft=2.0 * spacing * rise / step)
                # A ledge is raised only as high as the hill really rises above it: read the
                # ground uphill, as far as half a step climbs at this slope. On a crest nothing is
                # higher, and raising it would leave a column standing.
                toward = np.hypot(da, db)
                toward = np.where(toward > 0.0, toward, 1.0)
                reach = np.clip(0.5 * step / np.maximum(rise, 1e-6), e, 2.0 * step)
                ua, ub = a + da / toward * reach, b + db / toward * reach
                # Where it reads moves with Height, so it is worked out each time, not
                # remembered: kept, every drag would add another copy of the island.
                uphill = coarse_at(ua, ub, base_at(ua, ub, flat, keep=False))
                stepped = np.minimum(ledges, np.maximum(coarse, uphill)) + (h - coarse)
                # The summit keeps its own shape: cut down to a ledge all round, its tip would
                # stand alone as a thin spire.
                stepped = stepped + (h - stepped) * _smoothstep(peak_h - 2.0 * step, peak_h - step, coarse)
                if min_slope > 0.0:
                    slope = np.degrees(np.arctan(rise))
                    stepped = h + (stepped - h) * _smoothstep(min_slope - 5.0, min_slope + 5.0, slope)
            world[:, up] = stepped - dip * under
            inv = np.linalg.inv(m)
            moved = world @ inv[:3, :3] + inv[3, :3]
            out = UsdGeom.Mesh(stage.OverridePrim(prim.GetPath()))
            vt = Vt.Vec3fArray.FromNumpy(moved.astype(np.float32))
            out.CreatePointsAttr().Set(vt)
            out.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(vt))
            # Smooth normals of the new shape: the old ones would light the hills as if flat, and
            # a material reading the normal needs them authored in Storm.
            normals = Vt.Vec3fArray.FromNumpy(vertex_normals(
                moved, counts, indices, mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
            ).astype(np.float32))
            pv_normals = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("normals")
            if pv_normals and pv_normals.HasAuthoredValue():
                # primvars:normals wins over the normals attribute: write the new ones there.
                pv = UsdGeom.PrimvarsAPI(out).CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray,
                                                            UsdGeom.Tokens.vertex)
                pv.Set(normals)
                pv.BlockIndices()
            else:
                out.CreateNormalsAttr().Set(normals)
                out.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            meshes += 1
            points += len(world)
            lo, hi = min(lo, float(world[:, up].min())), max(hi, float(world[:, up].max()))
    text = f"{points:,} points on {meshes} mesh{'es' if meshes != 1 else ''} · height {lo:.1f} to {hi:.1f}"
    if missing:
        if not name:
            text += " · no Field set"
        elif others:
            text += f" · no primvars:{name} on {missing}; it has {', '.join(sorted(others))}: set Field to one"
        else:
            text += f" · no primvars:{name} on {missing}: set Field to a field chunk's Primvar"
    _report(node, text)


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
    chunk_api = chunk.Chunk("Terrain")
    labeled = chunk.ChunkFlags.ParamFlags.LABELED
    gf = chunk.ChunkFlags.GroupFlags.COLLAPSABLE | chunk.ChunkFlags.GroupFlags.LABELED
    preset = chunk.Menu("preset", "Preset", menu_items=list(PRESETS), default_value="Custom", flags=labeled,
                        tooltip="A tested look: fills the params below, which stay editable. Pair it with Noise "
                                "Field's preset of the same land. The islands are sized for a grid about 260 "
                                "units across.")
    preset.add_callback(_apply_preset, send_on_create=False)
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Meshes", flags=labeled | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION,
                       tooltip="The ground: meshes, or prims with meshes under them (tiles). Comma-separate "
                               "several."),
        chunk.LineEdit("field", "Field", default_value="shape", flags=labeled,
                       tooltip="The 0..1 primvar that moves the points: a field chunk's Primvar (Noise Field, "
                               "Height Field, Proximity Field, a painted mask)."),
        preset,
        chunk.Slider("height", "Height", default_value=8.0, min_value=0.0, max_value=200.0, flags=labeled,
                     tooltip="How far the field moves points, in scene units: the push where the field is "
                             "furthest from Midpoint."),
        chunk.Slider("midpoint", "Midpoint", default_value=0.5, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="The field value that doesn't move a point. Above it points go up, below it down. "
                             "0.5 for noise, 0 to only raise (a mask)."),
        chunk.Slider("seed", "Seed", default_value=0, min_value=0, max_value=1000, is_int=True, flags=labeled,
                     tooltip="Another coast, benches and ledge pattern from the same settings."),
    ])
    isle = chunk.Group("island_grp", "Island", icon="waves", flags=gf)
    isle.add_params([
        chunk.Slider("island_height", "Island Height", default_value=0.0, min_value=0.0, max_value=200.0,
                     flags=labeled, tooltip="Raise a round island at the world origin this high under the field's "
                                            "relief. 0: keep the ground's own shape."),
        chunk.Slider("island_radius", "Island Radius", default_value=40.0, min_value=1.0, max_value=5000.0,
                     flags=labeled, tooltip="Distance from the origin to the coast, in scene units."),
        chunk.Slider("coast_wobble", "Coast Wobble", default_value=0.3, min_value=0.0, max_value=1.0,
                     flags=labeled, tooltip="How much the coastline wanders in and out: bays and headlands."),
        chunk.Slider("island_lean", "Lean", default_value=0.0, min_value=0.0, max_value=0.95, flags=labeled,
                     tooltip="Move the summit toward Lean Angle and bring the coast in on that side: a steep "
                             "face there, a long slope away from it. 0: the summit in the middle."),
        chunk.Slider("lean_angle", "Lean Angle", default_value=0.0, min_value=-180.0, max_value=180.0,
                     flags=labeled, tooltip="Which way the island leans, in degrees round the up axis."),
        chunk.Slider("island_stretch", "Stretch", default_value=1.0, min_value=1.0, max_value=4.0, flags=labeled,
                     tooltip="Narrow the island across the lean into a ridge: 1 round, 2 twice as long as wide."),
        chunk.Slider("island_shoulder", "Shoulder", default_value=0.0, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="A shelf round the coast that rises quickly to this share of the height, then gently, "
                             "until the peak rises out of it: woods below, rock above. 0: one slope."),
        chunk.Slider("island_peak", "Peak", default_value=1.8, min_value=0.5, max_value=6.0, flags=labeled,
                     tooltip="How the slope steepens toward the summit: 1 a straight cone, more a steep peak on "
                             "wide foothills."),
        chunk.Slider("island_levels", "Levels", default_value=0, min_value=0, max_value=6, is_int=True,
                     flags=labeled, tooltip="Lift the land in this many broad benches, each a rock wall then a "
                                            "near-flat shelf, the top a plateau. 0: one smooth slope."),
        chunk.Slider("level_walls", "Level Walls", default_value=0.7, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="How steep the walls between the levels are: 0 a slope, 1 sheer."),
        chunk.Slider("level_cover", "Level Cover", default_value=1.0, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="How much of the island is stepped into levels; the rest keeps the smooth slope."),
        chunk.Slider("crater", "Crater", default_value=0.0, min_value=0.0, max_value=1000.0, flags=labeled,
                     tooltip="Sink a bowl this wide round the summit, in scene units: a crater, a sinkhole, or "
                             "with its floor below the water a lagoon in a ring island. 0: none."),
        chunk.Slider("crater_floor", "Crater Floor", default_value=-0.3, min_value=-1.0, max_value=1.0,
                     flags=labeled, tooltip="How high the crater's floor is, as a share of Island Height. Below 0 "
                                            "the sea fills it."),
        chunk.Slider("crater_rim", "Crater Rim", default_value=0.1, min_value=0.0, max_value=0.5, flags=labeled,
                     tooltip="A lip round the crater's edge, as a share of Island Height."),
        chunk.Slider("crater_walls", "Crater Walls", default_value=0.6, min_value=0.0, max_value=1.0,
                     flags=labeled, tooltip="How steep the crater's inner wall is: 0 a gentle bowl, 1 a sheer pit."),
        chunk.Slider("beaches", "Beaches", default_value=0, min_value=0, max_value=8, is_int=True, flags=labeled,
                     tooltip="Coves where the land stands back from the water, leaving a sand strand. 0: none."),
        chunk.Slider("beach_angle", "Beach Angle", default_value=0.0, min_value=-180.0, max_value=180.0,
                     flags=labeled, tooltip="Where the first cove is, in degrees round the up axis from the summit."),
        chunk.Slider("beach_spread", "Beach Spread", default_value=60.0, min_value=0.0, max_value=180.0,
                     flags=labeled, tooltip="Degrees round the coast from one cove to the next."),
        chunk.Slider("beach_size", "Beach Size", default_value=30.0, min_value=1.0, max_value=180.0,
                     flags=labeled, tooltip="How wide each cove is, in degrees round the coast."),
        chunk.Slider("beach_width", "Beach Width", default_value=12.0, min_value=0.0, max_value=100.0,
                     flags=labeled, tooltip="How far the land stands back from the water in a cove, in scene "
                                            "units: the depth of the strand."),
    ])
    follow = chunk.Group("shape_grp", "Follow the Shape", icon="waves", flags=gf)
    follow.add_params([
        chunk.Slider("water_level", "Water Level", default_value=0.0, min_value=-100.0, max_value=100.0,
                     flags=labeled, tooltip="Height of the water line, in scene units."),
        chunk.Slider("shore_calm", "Shore Calm", default_value=0.0, min_value=0.0, max_value=50.0, flags=labeled,
                     tooltip="Fade the field's relief out over this many units down to the water, so beaches "
                             "stay flat. 0: relief everywhere."),
        chunk.Slider("below_water", "Below Water", default_value=0.0, min_value=0.0, max_value=50.0,
                     flags=labeled, tooltip="How far ground under the water drops further, so the sea floor "
                                            "falls away from the shore."),
        chunk.Slider("grow_with_height", "Grow With Height", default_value=0.0, min_value=0.0, max_value=1.0,
                     flags=labeled, tooltip="Give high ground more relief than low ground: 0 the same "
                                            "everywhere, 1 none at the water and full at Full Relief At."),
        chunk.Slider("full_relief_at", "Full Relief At", default_value=20.0, min_value=0.0, max_value=500.0,
                     flags=labeled, tooltip="Height above the water where Grow With Height reaches full "
                                            "relief, in scene units."),
    ])
    cliffs = chunk.Group("cliff_grp", "Cliffs", icon="waves", flags=gf)
    cliffs.add_params([
        chunk.Slider("terrace_step", "Terrace Step", default_value=0.0, min_value=0.0, max_value=100.0,
                     flags=labeled, tooltip="Step the ground above the beach into ledges this tall, with rock walls "
                                            "between them: cliffs and crags. 0: no terraces."),
        chunk.Slider("terrace_sharpness", "Sharpness", default_value=0.8, min_value=0.0, max_value=1.0,
                     flags=labeled, tooltip="How sheer the walls between ledges are: 1 vertical, 0 no step."),
        chunk.Slider("terrace_breakup", "Break Up", default_value=0.5, min_value=0.0, max_value=2.0,
                     flags=labeled, tooltip="Raise the ledges in some places and lower them in others (a slow "
                                            "noise, in steps), so the cliffs wander instead of ringing the hill."),
        chunk.Slider("breakup_size", "Break Up Size", default_value=60.0, min_value=1.0, max_value=2000.0,
                     flags=labeled, tooltip="How wide the raised and lowered stretches of ledge are, in scene "
                                            "units."),
        chunk.Slider("terrace_fracture", "Fracture", default_value=0.0, min_value=0.0, max_value=2.0,
                     flags=labeled, tooltip="Split the rock into blocks and set each block's ledges at its own "
                                            "height (up to this many steps), so walls and ledges break at the "
                                            "joints instead of running round the hill. 0: no blocks."),
        chunk.Slider("fracture_size", "Block Size", default_value=20.0, min_value=0.5, max_value=500.0,
                     flags=labeled, tooltip="How wide the Fracture blocks are, in scene units."),
        chunk.Slider("terrace_min_slope", "Only Steeper Than", default_value=0.0, min_value=0.0, max_value=80.0,
                     flags=labeled, tooltip="Terrace only ground steeper than this many degrees, so gentle "
                                            "ground stays smooth and the steep ground turns to ledges and walls. "
                                            "0: everywhere."),
    ])
    chunk_api.add_param(isle)
    chunk_api.add_param(follow)
    chunk_api.add_param(cliffs)
    chunk_api.add_param(chunk.Label("readout", "nothing moved yet", default_value="nothing moved yet"))
    return chunk_api


#: Tested looks. The islands are the arch demo's island and its two crater variants, sized for a
#: grid about 260 units across with 500 or more divisions (the island's radius is 104), over
#: Noise Field's Island Cliffs. Rolling Hills and Mountain Range are open land, over Noise
#: Field's presets of the same name.
_CLIFF = dict(seed=7, height=24.0, midpoint=0.5, island_height=50.0, island_radius=104.0, coast_wobble=0.15,
              island_lean=0.5, lean_angle=140.0, island_stretch=1.35, island_shoulder=0.3, island_peak=1.6,
              island_levels=3, level_walls=0.85, level_cover=0.55, shore_calm=2.5, below_water=4.0,
              grow_with_height=1.0, full_relief_at=50.0, terrace_step=10.0, terrace_sharpness=0.9,
              terrace_breakup=0.6, breakup_size=67.5, terrace_fracture=1.0, fracture_size=20.0,
              terrace_min_slope=30.0, beaches=3, beach_angle=-75.0, beach_spread=50.0, beach_size=28.0,
              beach_width=9.0)
_LAND = dict(midpoint=0.5, island_height=0.0, shore_calm=0.0, below_water=0.0, grow_with_height=0.0,
             terrace_step=0.0)
PRESETS = {
    "Custom": None,
    "Cliff Island": _CLIFF,
    "Crater Lagoon": dict(_CLIFF, island_lean=0.0, island_stretch=1.0, island_height=32.0, island_peak=1.0,
                          island_levels=0, crater=130.0, crater_floor=-0.35, crater_rim=0.2, crater_walls=0.6,
                          beaches=0),
    "Sunken Crater": dict(_CLIFF, island_height=38.0, island_peak=1.0, island_lean=0.15, island_stretch=1.1,
                          island_shoulder=0.2, island_levels=0, beaches=0, height=12.0, crater=50.0,
                          crater_floor=-0.9, crater_rim=0.08, crater_walls=1.0),
    "Rolling Hills": dict(_LAND, height=14.0),
    "Mountain Range": dict(_LAND, height=60.0),
}


#: Every param a preset sets. A preset leaves none of them as the last preset set it: the
#: ones it doesn't name go back to their defaults.
_PRESET_PARAMS = sorted({name for values in PRESETS.values() if values for name in values} | {"water_level"})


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
    for name in _PRESET_PARAMS:
        param = node.get_param(name)
        param.value = values[name] if name in values else param.default_value


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="waves",
        description="""
        Moves ground up by a field: hills, islands with beaches and craters, terraced cliffs.

        Reads a 0..1 primvar (Field) on the meshes at Meshes, written by a field chunk such as
        Noise Field (Fractal), and moves each point along the up axis by Height times how far
        the field is from Midpoint (0.5 for noise, 0 to only raise). Everything is read at
        world positions, so tiles join without seams. Island raises a round island from a flat
        grid under the relief: leaning, stretched, on a shoulder, in benches, with a crater or
        lagoon and coves for beaches. Follow the Shape keeps the relief off the shore (Shore
        Calm), drops the sea floor (Below Water) and gives high ground more relief. Cliffs
        steps the ground above the beach into ledges with sheer walls, the field's small bumps
        riding on them. Preset fills a tested look (it stays editable): Cliff Island, Crater
        Lagoon and Sunken Crater for a grid about 260 units across, over Noise Field's Island
        Cliffs; Rolling Hills and Mountain Range over Noise Field's presets of the same name.
        """,
        requirements=["numpy>=2,<3", "scipy>=1.11,<2", "pyfastnoiselite>=0.0.7"],
    )
