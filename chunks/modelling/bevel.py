"""Bevel chunk: rounds or chamfers the edges of a mesh, with a width and a number of segments.

Each bevelled edge is replaced by a strip Segments faces wide, Width in from the edge on
both faces, curved round the old edge (one segment is a flat chamfer). Where bevelled edges
meet, a patch fills the corner; where a bevelled edge ends at an edge that isn't bevelled,
the strip's end is cut into the face beside it, as a chamfered box corner is.

Which edges: the Group (an edge group or selection text; empty means every edge), of those
only the ones running Along an axis if one is picked (the upright edges of a box, Along Y,
round it in plan: a rectangle with round corners), and only the ones sharper than Angle. An edge on an open border is never bevelled, nor
one at a point whose faces aren't one fan (two fans touching at the point, or an edge of three
faces): the faces round it couldn't be rebuilt without holes, so the readout counts them instead.

One Width serves the whole mesh: where it doesn't fit (an edge beside a bevelled point shorter
than it, or a long thin triangle beside a bevelled edge, as a Profile Solid's caps and a
Boolean's cuts have) it is narrowed for every edge, and the readout and the log say to what.

Writes the strips and corner patches as a face group ('bevel_faces'). UVs and primvars are
blended from the faces the new points come from.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]


def bevel_edges(topo, points, picked, angle, report=None, current=None):
    """The edges to bevel: picked, between two faces, sharper than `angle` degrees, not at a
    tangled point (see tangled_points), and not at a point with an edge of no length.

    One edge of no length (two points in one place: a face of no area beside it) made the
    width clamp zero, and the whole Bevel did nothing. `current` is where the points are now
    (the angle is measured on `points`, the rest shape). `report`, a dict, gets "tangled" and
    "short": how many edges were left alone for each.
    """
    normals = topo.face_normals(points)
    order = np.argsort(topo.corner_edge, kind="stable")
    at = np.searchsorted(topo.corner_edge[order], np.arange(len(topo.edges)))
    two = topo.edge_face_count == 2
    first = np.full(len(topo.edges), -1, dtype=np.int64)
    second = np.full(len(topo.edges), -1, dtype=np.int64)
    first[two] = topo.corner_face[order[at[two]]]
    second[two] = topo.corner_face[order[at[two] + 1]]
    cos = np.einsum("ij,ij->i", normals[np.maximum(first, 0)], normals[np.maximum(second, 0)])
    sharp = cos < np.cos(np.radians(angle)) + 1e-9
    edges = picked & two & sharp
    tangled = tangled_points(topo)
    at_tangled = edges & (tangled[topo.edges[:, 0]] | tangled[topo.edges[:, 1]])
    shape = np.asarray(points if current is None else current, dtype=np.float64)
    length = np.linalg.norm(shape[topo.edges[:, 0]] - shape[topo.edges[:, 1]], axis=1)
    size = float(np.ptp(shape, axis=0).max()) if len(shape) else 0.0
    stuck = np.zeros(topo.n_points, dtype=bool)
    stuck[topo.edges[length <= 1e-7 * max(size, 1e-12)].reshape(-1)] = True
    at_stuck = edges & ~at_tangled & (stuck[topo.edges[:, 0]] | stuck[topo.edges[:, 1]])
    if report is not None:
        report["tangled"] = int(at_tangled.sum())
        report["short"] = int(at_stuck.sum())
    return edges & ~at_tangled & ~at_stuck


AXES = ["Any", "X", "Y", "Z"]
#: How far off the axis an edge may run and still count as along it.
ALONG_DEGREES = 10.0


def edges_along(topo, points, axis):
    """Which edges run along `axis` ('X', 'Y' or 'Z'; 'Any' is every edge), within ALONG_DEGREES.

    Measured on `points`, the rest shape, in the mesh's own axes: a Bend or a Move Points
    below doesn't change which edges a box's upright ones are.
    """
    if axis not in ("X", "Y", "Z"):
        return np.ones(len(topo.edges), dtype=bool)
    d = np.asarray(points, dtype=np.float64)[topo.edges[:, 1]] - np.asarray(points, dtype=np.float64)[topo.edges[:, 0]]
    length = np.linalg.norm(d, axis=1)
    k = "XYZ".index(axis)
    return np.abs(d[:, k]) >= np.cos(np.radians(ALONG_DEGREES)) * np.maximum(length, 1e-30)


def tangled_points(topo):
    """Points whose faces aren't one fan: on an edge of more than two faces, or with corners that a
    walk round the point, face to face across their shared edges, never reaches (two fans of
    faces touching at the point only). Bevel rebuilds the faces round a point it bevels from
    that walk, so at such a point it left holes."""
    n = topo.n_points
    bad = np.zeros(n, dtype=bool)
    bad[topo.edges[topo.edge_face_count > 2].reshape(-1)] = True
    count = np.bincount(topo.indices, minlength=n)
    first = np.full(n, -1, dtype=np.int64)
    first[topo.indices[::-1]] = np.arange(topo.n_corners)[::-1]
    pts = np.flatnonzero(count > 0)
    start = first[pts]
    here = start.copy()
    steps = np.zeros(len(pts), dtype=np.int64)
    walking = np.ones(len(pts), dtype=bool)
    for k in range(1, int(count.max(initial=0)) + 2):
        idx = np.flatnonzero(walking)
        if not len(idx):
            break
        nxt = topo.twin[topo.prev_corner[here[idx]]]
        border = nxt < 0  # an open fan: walked as before, from its edge
        walking[idx[border]] = False
        go = idx[~border]
        here[go] = nxt[~border]
        back = here[go] == start[go]
        steps[go[back]] = k
        walking[go[back]] = False
    lost = walking | ((steps > 0) & (steps != count[pts]))
    bad[pts[lost]] = True
    return bad


# A corner turning by less than this (sine of the angle, about 0.06 degrees) is straight: a point
# partway along an edge. A Boolean's points are 32-bit, so its straight corners are off by a hair,
# and taken as real corners that sharp they clamped every bevel to nothing.
STRAIGHT = 1e-3


def _corner_shape(topo, points, corners):
    """For each corner: the unit vectors to the next and previous points, their lengths, and
    the sine of the angle between them."""
    idx = topo.indices
    here = points[idx[corners]]
    to_next = points[idx[topo.next_corner[corners]]] - here
    to_prev = points[idx[topo.prev_corner[corners]]] - here
    len_next = np.linalg.norm(to_next, axis=1)
    len_prev = np.linalg.norm(to_prev, axis=1)
    unit_next = to_next / np.where(len_next > 0, len_next, 1.0)[:, None]
    unit_prev = to_prev / np.where(len_prev > 0, len_prev, 1.0)[:, None]
    sin = np.linalg.norm(np.cross(unit_next, unit_prev), axis=1)
    return unit_next, unit_prev, len_next, len_prev, sin


def _flip_limit(topo, points, corners, bn, bp, unit_next, unit_prev, sin):
    """The widest bevel before an edge of a face turns round, as its corners move in.

    The 0.45 clamp keeps each corner within its own edges, but where every edge of a small
    face is bevelled its corners move in from all sides: a triangle turns inside out once
    Width passes the circle that fits in it (on a sphere's pole, a fold at every triangle).
    Each corner moves Width times a direction (both edges, or along the one kept whole); an
    edge between two moving corners turns round when Width reaches its length squared over
    how fast its corners close on each other along it. Kept to 0.9 of that.
    """
    moving = (bn | bp) & (sin >= STRAIGHT)
    inv = np.zeros_like(sin)
    inv[moving] = 1.0 / sin[moving]
    pace = np.where((bn & bp)[:, None], unit_next + unit_prev, np.where(bn[:, None], unit_prev, unit_next))
    velocity = np.zeros((topo.n_corners, 3))
    velocity[corners] = pace * inv[:, None]
    nxt = topo.next_corner
    involved = np.zeros(topo.n_corners, dtype=bool)
    involved[corners[moving]] = True
    involved |= involved[topo.prev_corner]  # the edge ending at a moving corner too
    c = np.flatnonzero(involved)
    edge = points[topo.indices[nxt[c]]] - points[topo.indices[c]]
    closing = np.einsum("ij,ij->i", velocity[nxt[c]] - velocity[c], edge)
    turning = closing < -1e-12
    if not turning.any():
        return np.inf
    return float(0.9 * (np.einsum("ij,ij->i", edge, edge)[turning] / -closing[turning]).min())


def _overlap_limit(bn, bp, len_next, len_prev, sin):
    """The widest bevel that keeps every moved corner within its face.

    A corner moves Width / sin(angle) along its edges, so on a thin face (a Boolean leaves
    many) a width that fits a cube's edge makes corners cross each other and the face fold.
    Each corner may go at most 0.45 of the way along an edge, as a clamp on Width for all.
    Per corner at a bevelled point: whether the edge after it and the one before it are
    bevelled, their lengths, and the sine of the angle between them.
    """
    counts = (bn | bp) & (sin >= STRAIGHT)
    reach = np.where(bn & bp, np.minimum(len_next, len_prev), np.where(bn, len_prev, len_next))
    return float((0.45 * sin * reach)[counts].min()) if counts.any() else np.inf


class _Points:
    """New points as weighted blends of old ones, made once per key."""

    def __init__(self, n_old):
        self.n_old = n_old
        self.blends = []
        self.keys = {}

    def make(self, key, blend):
        if key in self.keys:
            return self.keys[key]
        pid = self.n_old + len(self.blends)
        self.blends.append(blend)
        self.keys[key] = pid
        return pid

    def blend_of(self, pid):
        return {pid: 1.0} if pid < self.n_old else self.blends[pid - self.n_old]

    def map(self):
        sizes = np.fromiter((len(b) for b in self.blends), dtype=np.int64, count=len(self.blends))
        total = int(sizes.sum())
        rows = np.concatenate([np.arange(self.n_old), np.repeat(self.n_old + np.arange(len(self.blends)), sizes)])
        cols = np.concatenate([np.arange(self.n_old),
                               np.fromiter((k for b in self.blends for k in b), dtype=np.int64, count=total)])
        weights = np.concatenate([np.ones(self.n_old),
                                  np.fromiter((w for b in self.blends for w in b.values()), dtype=np.float64,
                                              count=total)])
        return mesh_edit.Map(self.n_old + len(self.blends), rows, cols, weights)


def _mix(*parts):
    out = {}
    for weight, blend in parts:
        for k, v in blend.items():
            out[k] = out.get(k, 0.0) + weight * v
    return out


def _arc_weights(a, k, b, segments, samples=512):
    """Blend weights (of a, k, b) for the segments - 1 points across a rounded edge.

    The profile runs from `a` to `b`, tangent there to the lines towards `k` (the control
    point on the old edge). It is a rational quadratic Bezier with k weighted sin(angle akb / 2):
    where |ka| = |kb|, as on a box, that is exactly the circle touching both faces, radius
    Width * tan of half the turn, not the fuller plain quadratic, so a fillet is the size it
    says. (Unequal sides have no such circle; there it is the matching conic.) The points are
    spaced by arc length, equal angles on a circle. Each weight triple sums to one, so the
    points stay blends of the old ones and follow the mesh as it moves.
    """
    a, k, b = (np.asarray(x, dtype=np.float64) for x in (a, k, b))
    ka, kb = a - k, b - k
    la, lb = float(np.linalg.norm(ka)), float(np.linalg.norm(kb))
    if la < 1e-12 or lb < 1e-12:
        return [(1 - j / segments, 0.0, j / segments) for j in range(1, segments)]
    cos_k = float(np.clip(np.dot(ka, kb) / (la * lb), -1.0, 1.0))
    w = float(np.sqrt(max(0.0, (1.0 - cos_k) / 2.0)))  # sin(angle / 2)

    def weights(s):
        q = np.stack([(1 - s) ** 2, 2 * s * (1 - s) * w, s * s], axis=-1)
        return q / q.sum(axis=-1, keepdims=True)

    s = np.linspace(0.0, 1.0, samples)
    curve = weights(s) @ np.stack([a, k, b])
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    at = np.interp(np.arange(1, segments) / segments * run[-1], run, s)
    return [tuple(float(x) for x in weights(si)) for si in at]


def bevel(topo, points, edges, width, segments, report=None):
    """The Edit that bevels `edges` (bool per edge) by `width` with `segments` rows.

    The width is one for the whole mesh, kept small enough for its shortest edge beside a
    bevelled point and its thinnest face. `report`, a dict, gets "width" (the width used) and
    "limit" (what held it back: "edge", "thin" or "flip"; None when Width fit).
    """
    segments = max(int(segments), 1)
    asked = float(width)
    if report is not None:
        report["width"], report["limit"] = asked, None
    nxt, prv, idx = topo.next_corner, topo.prev_corner, topo.indices
    cedge = topo.corner_edge
    touched = np.zeros(topo.n_points, dtype=bool)
    touched[topo.edges[edges].reshape(-1)] = True
    if not touched.any():
        return None
    lengths = np.linalg.norm(points[topo.edges[:, 0]] - points[topo.edges[:, 1]], axis=1)
    # The strips run across the faces beside a bevelled edge, along the edges that meet it: those
    # bound the width, not the bevelled edge's own length (a leg's 26 mm end edge can take an 18 mm
    # round across its 45 mm face). The overlap and flip limits below catch the rest.
    near = (touched[topo.edges[:, 0]] | touched[topo.edges[:, 1]]) & ~edges
    if near.any():
        width = min(float(width), 0.45 * float(lengths[near].min()))
    limit = "edge" if width < asked else None

    at_point = np.flatnonzero(touched[idx])  # the corners at a bevelled point
    unit_next, unit_prev, len_next, len_prev, sin = _corner_shape(topo, points, at_point)
    bevelled_next, bevelled_prev = edges[cedge[at_point]], edges[cedge[prv[at_point]]]
    thin = _overlap_limit(bevelled_next, bevelled_prev, len_next, len_prev, sin)
    flip = _flip_limit(topo, points, at_point, bevelled_next, bevelled_prev, unit_next, unit_prev, sin)
    if thin < width:
        width, limit = thin, "thin"
    if flip < width:
        width, limit = flip, "flip"
    if report is not None:
        report["width"], report["limit"] = width, limit
    if width <= 0:
        return None
    shape = dict(zip(at_point.tolist(), zip(len_next.tolist(), len_prev.tolist(), unit_next)))

    made = _Points(topo.n_points)
    corner_pt = idx.copy()  # each corner's new point
    corner_blend = {}  # corner -> {corner: weight}, for face-corner values

    # 1. Where each corner at a bevelled point goes, and the slides along edges kept whole.
    slides = {}  # (edge, point) -> [distances]
    plan = {}
    for c, bn, bp, len_next, len_prev, sin in zip(at_point.tolist(), bevelled_next.tolist(),
                                                   bevelled_prev.tolist(), len_next.tolist(), len_prev.tolist(),
                                                   sin.tolist()):
        straight = sin < STRAIGHT
        if straight and not (bn or bp):
            continue
        if straight and bn and bp:
            # A point partway along a bevelled straight edge (a cut put it there): its corner
            # moves straight into the face, Width from the line.
            plan[c] = ("into", width)
            continue
        # On a straight line a bevel can't meet the next edge at Width from itself, so it
        # ends by sliding Width along it.
        s = width if straight else width / sin
        if bn and bp:
            plan[c] = ("both", min(s, 0.45 * len_next), min(s, 0.45 * len_prev))
        elif bn or bp:
            along = prv[c] if bn else nxt[c]
            limit = len_prev if bn else len_next
            key = (int(cedge[prv[c]] if bn else cedge[c]), int(idx[c]))
            slides.setdefault(key, []).append(min(s, 0.45 * limit))
            plan[c] = ("slide", key, along)
    slide_pt = {}
    for (e, v), dists in slides.items():
        a, b = topo.edges[e]
        u = b if a == v else a
        t = float(np.mean(dists)) / max(lengths[e], 1e-12)
        slide_pt[(e, v)] = made.make(("slide", e, v), {v: 1.0 - t, int(u): t})
    for c, step in plan.items():
        v = int(idx[c])
        if step[0] == "both":
            a = step[1] / max(shape[c][0], 1e-12)
            b = step[2] / max(shape[c][1], 1e-12)
            corner_pt[c] = made.make(("corner", c), {v: 1.0 - a - b, int(idx[nxt[c]]): a, int(idx[prv[c]]): b})
            corner_blend[c] = {int(c): 1.0 - a - b, int(nxt[c]): a, int(prv[c]): b}
        elif step[0] == "into":
            # Towards the middle of the face, as far as makes Width from the line.
            face = int(topo.corner_face[c])
            corners = topo.face_corners(face)
            middle = points[idx[corners]].mean(axis=0)
            d_next = shape[c][2]
            away = (middle - points[v]) - d_next * np.dot(middle - points[v], d_next)
            far = float(np.linalg.norm(away))
            t = min(step[1] / far, 0.45) if far > 1e-12 else 0.0
            share = t / len(corners)
            corner_pt[c] = made.make(("corner", c), _mix((1.0 - t, {v: 1.0}),
                                                        *((share, {int(idx[k]): 1.0}) for k in corners)))
            corner_blend[c] = _mix((1.0 - t, {int(c): 1.0}), *((share, {int(k): 1.0}) for k in corners))
        else:
            _tag, key, along = step
            corner_pt[c] = slide_pt[key]
            t = made.blend_of(slide_pt[key]).get(int(idx[along]), 0.0)
            corner_blend[c] = {int(c): 1.0 - t, int(along): t}

    # 2. The curved profile across each bevelled edge, at each of its ends.
    twin = topo.twin
    profiles = {}  # (edge, point) -> point ids from the first face's side to the second's
    for h in np.flatnonzero(edges[cedge]):
        t_h = twin[h]
        if t_h < 0 or h > t_h:
            continue  # once per edge, from its lower half-edge
        e = int(cedge[h])
        for v, c1, c2 in ((int(idx[h]), h, nxt[t_h]), (int(idx[nxt[h]]), nxt[h], t_h)):
            p1, p2 = int(corner_pt[c1]), int(corner_pt[c2])
            chain = [p1]
            if segments > 1:
                a, b = topo.edges[e]
                u = int(b if a == v else a)
                d = points[u] - points[v]
                mid = (_position(made, points, p1) + _position(made, points, p2)) * 0.5
                t = float(np.clip(np.dot(mid - points[v], d) / max(np.dot(d, d), 1e-30), 0.0, 1.0))
                control = {v: 1.0 - t, u: t}
                for j, (w1, wc, w2) in enumerate(_arc_weights(_position(made, points, p1), points[v] + t * d,
                                                              _position(made, points, p2), segments), start=1):
                    blend = _mix((w1, made.blend_of(p1)), (wc, control), (w2, made.blend_of(p2)))
                    # Keyed by its two ends, not the edge: where a bevel runs straight on
                    # through a point (round a rim), both edges' strips share one profile.
                    key = ("profile", v, p1, p2, j) if p1 <= p2 else ("profile", v, p2, p1, segments - j)
                    chain.append(made.make(key, blend))
            chain.append(p2)
            profiles[(e, v)] = (int(topo.corner_face[h]), chain, int(h))

    # 3. Faces: the old ones with their corners moved, the strips, and the corner patches.
    absorb = {}  # corner -> replacement run of (point, blend)
    patches = []
    for v in np.flatnonzero(touched):
        ring = _ring(topo, int(v))
        if ring is None:
            continue
        run = []
        for i, c in enumerate(ring):
            run.append((int(corner_pt[c]), {int(c): 1.0}, int(c)))
            between = int(cedge[prv[c]])
            if edges[between] and (between, int(v)) in profiles:
                first_face, chain, _h = profiles[(between, int(v))]
                inner = chain[1:-1] if topo.corner_face[c] == first_face else chain[-2:0:-1]
                run.extend((p, {int(c): 1.0}, int(c)) for p in inner)
        run = _dedupe(run)
        still = [c for c in ring if corner_pt[c] == v]
        if len(still) == 1 and len(ring) == 3:
            # Where three faces meet, the bevel's end lies in the third face's plane: cut it
            # in there, as a chamfered box corner is. With more faces round the point it
            # would bend out of that face, so it gets a patch of its own instead.
            absorb[still[0]] = run
        elif len(run) >= 3:
            patches.append((int(v), run, {int(corner_pt[c]) for c in ring}))

    # The faces round a bevelled point, rebuilt one by one, then the new faces. The others are
    # copied as they are at the end: on a big mesh they are most of it.
    counts, indices, corner_rows, face_src, born = [], [], [], [], []

    def emit(entries, src, is_new):
        counts.append(len(entries))
        indices.extend(p for p, _b, _c in entries)
        corner_rows.append([b for _p, b, _c in entries])
        face_src.append(src)
        born.append(is_new)

    face_changed = np.zeros(topo.n_faces, dtype=bool)
    face_changed[topo.corner_face[touched[idx]]] = True
    changed = np.flatnonzero(face_changed)
    for f in changed:
        entries = []
        for c in topo.face_corners(f):
            v = int(idx[c])
            if c in absorb:
                path = _oriented(absorb[c], slide_pt, int(cedge[prv[c]]), v)
                entries.extend((p, {int(c): 1.0}, int(c)) for p, _b, _c in path)
                continue
            if corner_pt[c] == v:
                s_in = slide_pt.get((int(cedge[prv[c]]), v))
                if s_in is not None:
                    entries.append((s_in, _edge_blend(made, s_in, c, prv[c], idx), int(c)))
                entries.append((v, {int(c): 1.0}, int(c)))
                s_out = slide_pt.get((int(cedge[c]), v))
                if s_out is not None:
                    entries.append((s_out, _edge_blend(made, s_out, c, nxt[c], idx), int(c)))
            else:
                entries.append((int(corner_pt[c]), corner_blend.get(int(c), {int(c): 1.0}), int(c)))
        emit(_dedupe(entries), f, False)

    strips = []
    for (e, v), (first_face, chain, h) in profiles.items():
        a, b = topo.edges[e]
        if v != a:
            continue
        other = profiles.get((e, int(b)))
        if other is None:
            continue
        start, end = (chain, other[1]) if idx[h] == a else (other[1], chain)
        for j in range(len(start) - 1):
            src_corner = int(h)
            quad = [(start[j], {src_corner: 1.0}, src_corner), (start[j + 1], {src_corner: 1.0}, src_corner),
                    (end[j + 1], {src_corner: 1.0}, src_corner), (end[j], {src_corner: 1.0}, src_corner)]
            strips.append(len(counts))
            emit(quad, first_face, True)
    # The half-edges of every face so far: a patch is wound to meet them the other way.
    existing, start = set(), 0
    for n in counts:
        face = indices[start:start + n]
        start += n
        existing.update(zip(face, face[1:] + face[:1]))
    for v, run, corner_points in patches:
        run = _wind_like(run, topo, points, made, existing)
        src = int(topo.corner_face[run[0][2]])
        # A patch bends round the old point, so as one polygon it can be concave and a
        # renderer's fan would fold over. Three or four rounded sides are filled with a grid
        # that follows them; anything else is a fan of triangles round the old point when it
        # is in the patch, or round a new point in the middle.
        at = next((i for i, entry in enumerate(run) if entry[0] == v), None)
        if at is None and len(run) <= 4:
            strips.append(len(counts))
            emit(run, src, True)
            continue
        grid = _grid_fill(run, corner_points, segments, made, ("grid", v)) if at is None else None
        if grid is not None:
            for face in grid:
                strips.append(len(counts))
                emit(face, src, True)
            continue
        if at is None:
            middle = made.make(("middle", v), _mix(*((1.0 / len(run), made.blend_of(p)) for p, _b, _c in run)))
            hub, ring_run = (middle, run[0][1], run[0][2]), run
        else:
            hub, ring_run = run[at], run[at + 1:] + run[:at]
        closed = at is None
        for i in range(len(ring_run) - (0 if closed else 1)):
            a, b = ring_run[i], ring_run[(i + 1) % len(ring_run)]
            if a[0] == hub[0] or b[0] == hub[0]:
                # The old point is in the outline more than once when untouched faces round it
                # are split by bevels: each part is fanned on its own, not across it.
                continue
            strips.append(len(counts))
            emit([hub, a, b], src, True)

    # The old faces in their order (changed or copied), then the new ones.
    point_map = made.map()
    n_faces, n_changed = topo.n_faces, len(changed)
    built = np.asarray(counts, dtype=np.int64)
    sizes = topo.counts.copy()
    sizes[changed] = built[:n_changed]
    sizes = np.concatenate([sizes, built[n_changed:]])
    first = np.cumsum(sizes) - sizes
    built_faces = np.concatenate([changed, n_faces + np.arange(len(built) - n_changed)])
    built_at = (np.repeat(first[built_faces], built) + np.arange(int(built.sum()))
                - np.repeat(np.cumsum(built) - built, built))
    copied = np.flatnonzero(~face_changed[topo.corner_face])
    copied_at = first[topo.corner_face[copied]] + copied - topo.start[topo.corner_face[copied]]
    out = np.empty(int(sizes.sum()), dtype=np.int64)
    out[built_at] = np.asarray(indices, dtype=np.int64)
    out[copied_at] = idx[copied]
    per_corner = [len(b) for poly in corner_rows for b in poly]
    rows = np.concatenate([copied_at, np.repeat(built_at, per_corner)])
    cols = np.concatenate([copied, np.fromiter((k for poly in corner_rows for b in poly for k in b), dtype=np.int64,
                                               count=sum(per_corner))])
    weights = np.concatenate([np.ones(len(copied)), np.fromiter(
        (w for poly in corner_rows for b in poly for w in b.values()), dtype=np.float64, count=sum(per_corner))])
    edit = mesh_edit.Edit(
        counts=sizes,
        indices=out,
        points=point_map.apply(points),
        point_map=point_map,
        corner_map=mesh_edit.Map(len(out), rows, cols, weights),
        face_src=np.concatenate([np.arange(n_faces), np.asarray(face_src[n_changed:], dtype=np.int64)]),
        groups={"bevel_faces": mesh_edit.Group(mesh_edit.FACE, n_faces - n_changed + np.asarray(strips, dtype=np.int64))},
        born=np.concatenate([np.zeros(n_faces, dtype=bool), np.asarray(born[n_changed:], dtype=bool)]),
    )
    return mesh_edit.drop_unused_points(edit)


def _position(made, points, pid):
    blend = made.blend_of(pid)
    return sum(points[k] * w for k, w in blend.items())


def _edge_blend(made, pid, c, other, idx):
    t = made.blend_of(pid).get(int(idx[other]), 0.0)
    return {int(c): 1.0 - t, int(other): t}


def _ring(topo, v):
    """The corners round point v, in order across the faces' shared edges; None on a border.

    However many faces meet there: a Profile Solid's cap is triangulated with long fans, and
    one of its outline points can be the corner of a hundred triangles. (A cap of 64 or more
    was left out here, and the bevel left a hole round that point.)
    """
    at = np.flatnonzero(topo.indices == v)
    start = int(at[0])
    ring = [start]
    c = start
    while True:
        across = topo.twin[topo.prev_corner[c]]
        if across < 0:
            return None
        c = int(across)
        if c == start:
            return ring
        if len(ring) >= len(at):
            return None  # walked past every corner there without coming back: not one fan
        ring.append(c)


def _dedupe(run):
    """The run without repeats: a point twice in a row, or out and straight back (A, B, A)."""
    out = []
    for entry in run:
        if not out or out[-1][0] != entry[0]:
            out.append(entry)
    while len(out) > 1 and out[0][0] == out[-1][0]:
        out.pop()
    changed = True
    while changed and len(out) >= 3:
        changed = False
        for i in range(len(out)):
            if out[i - 2][0] == out[i][0]:  # out[i - 1] is a spike: go there and come back
                drop = {(i - 1) % len(out), i % len(out)}
                out = [entry for k, entry in enumerate(out) if k not in drop]
                changed = True
                break
    return out


def _oriented(run, slide_pt, e_in, v):
    """A corner run that replaces point v in a face, without v, starting from the incoming edge's side."""
    at = next((i for i, entry in enumerate(run) if entry[0] == v), None)
    path = run[at + 1 :] + run[:at] if at is not None else run
    s_in = slide_pt.get((e_in, v))
    if path and s_in is not None and path[0][0] != s_in:
        path = path[::-1]
    return path


def _wind_like(run, topo, points, made, existing=()):
    """The patch wound the same way as the faces round it.

    Decided by the edges it shares with them, which each face must run the other way. The
    normals are only the fallback: on a tapered or bent corner the faces round a point can
    face far apart, and their sum pointed a patch inward, leaving every edge of it open.
    """
    ids = [p for p, _b, _c in run]
    forward = list(zip(ids, ids[1:] + ids[:1]))
    same = sum(edge in existing for edge in forward)
    opposite = sum((b, a) in existing for a, b in forward)
    if same != opposite:
        return run if opposite > same else run[::-1]
    pts = np.array([_position(made, points, p) for p in ids])
    normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    for i in range(2, len(pts) - 1):
        normal = normal + np.cross(pts[i] - pts[0], pts[i + 1] - pts[0])
    around = topo.face_normals(points)[[int(topo.corner_face[c]) for _p, _b, c in run]].sum(axis=0)
    return run if np.dot(normal, around) >= 0 else run[::-1]


def _grid_fill(run, corner_points, n, made, key):
    """A corner patch of three or four rounded sides, filled with a grid that follows them.

    A fan from one middle point folds where the patch is long and thin: where an outward
    bevel (a post's upright edge) runs down into inward ones (its foot), the patch narrows
    to a point between them, and the middle sat far from it. A grid row runs across the
    patch, so its faces stay as wide as the patch is there.

    Args:
        run: The patch outline, (point, corner blend, corner) per entry, wound like the mesh.
        corner_points: The point ids that are corners of the faces round the old point; they
            split the outline into its sides.
        n: Segments: points per side, less one. Every side must have that many.
        made: The new points, to add the grid's inner points to.
        key: Unique per patch, for the inner points' keys.

    Returns:
        The faces, each a list of entries (quads for four sides, triangles for three), or
        None when the outline isn't three or four sides of n segments.
    """
    if n < 2:
        return None
    at = [i for i, (p, _b, _c) in enumerate(run) if p in corner_points]
    if len(at) not in (3, 4) or len(run) != len(at) * n:
        return None
    run = run[at[0]:] + run[:at[0]]
    if any((i - at[0]) % n for i in at):
        return None
    sides = len(at)

    def entry(weights):
        """The grid point that is `weights` ({outline index: weight}) of the outline."""
        summed = {}
        for i, w in weights.items():
            summed[i % len(run)] = summed.get(i % len(run), 0.0) + w
        weights = {i: w for i, w in summed.items() if abs(w) > 1e-12}
        if len(weights) == 1 and abs(next(iter(weights.values())) - 1.0) < 1e-12:
            return run[next(iter(weights))]
        ordered = sorted(weights.items())
        pid = made.make((*key, tuple((i, round(w, 9)) for i, w in ordered)),
                        _mix(*((w, made.blend_of(run[i][0])) for i, w in ordered)))
        return pid, _mix(*((w, run[i][1]) for i, w in ordered)), run[ordered[0][0]][2]

    def along(side, t):
        """The weights of the point fraction t along a side, between its outline points."""
        k = min(int(np.floor(t * n)), n - 1)
        f = t * n - k
        return {side * n + k: 1.0 - f, side * n + k + 1: f}

    def add(*parts):
        out = {}
        for weight, weights in parts:
            for i, w in weights.items():
                out[i] = out.get(i, 0.0) + weight * w
        return out

    if sides == 4:
        # A Coons patch: each side's curve blended in across the grid, less the corners' share.
        def at_grid(i, j):
            if j == 0:
                return {i: 1.0}
            if i == n:
                return {n + j: 1.0}
            if j == n:
                return {3 * n - i: 1.0}
            if i == 0:
                return {4 * n - j: 1.0}
            u, v = i / n, j / n
            return add((1 - v, {i: 1.0}), (v, {3 * n - i: 1.0}), (1 - u, {4 * n - j: 1.0}), (u, {n + j: 1.0}),
                       (-(1 - u) * (1 - v), {0: 1.0}), (-u * (1 - v), {n: 1.0}), (-u * v, {2 * n: 1.0}),
                       (-(1 - u) * v, {3 * n: 1.0}))

        grid = {(i, j): entry(at_grid(i, j)) for i in range(n + 1) for j in range(n + 1)}
        return [[grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]] for i in range(n) for j in range(n)]

    # Three sides: points (a, b, c), a + b + c = n, a the closeness to corner 0 and so on.
    corners = ({0: 1.0}, {n: 1.0}, {2 * n: 1.0})

    def row(a, b, c, k):
        """The point as a row across from corner k: a line between two sides, bent like the third."""
        weights = (a, b, c)[k:] + (a, b, c)[:k]  # this corner's share first
        near, mid, far = weights
        width = n - near
        u = far / width
        # The ends of the row, on the two sides that leave corner k.
        start = {(k * n + n - near) % (3 * n): 1.0}
        end = {((k + 2) * n + near) % (3 * n): 1.0}
        opposite = (k + 1) % 3
        bend = add((1.0, along(opposite, u)), (-(1 - u), corners[opposite]),
                   (-u, corners[(opposite + 1) % 3]))
        return add((1 - u, start), (u, end), (width / n, bend))

    def at_tri(a, b, c):
        if c == 0:
            return {b: 1.0}
        if a == 0:
            return {n + c: 1.0}
        if b == 0:
            return {2 * n + a: 1.0}
        return add(*((1.0 / 3.0, row(a, b, c, k)) for k in range(3)))

    grid = {(a, b, n - a - b): entry(at_tri(a, b, n - a - b)) for a in range(n + 1) for b in range(n + 1 - a)}
    faces = []
    for a in range(n):
        for b in range(n - a):
            c = n - 1 - a - b
            faces.append([grid[a + 1, b, c], grid[a, b + 1, c], grid[a, b, c + 1]])
            if c > 0:
                faces.append([grid[a, b + 1, c], grid[a + 1, b, c], grid[a + 1, b + 1, c - 1]])
    return faces


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    name = mesh_edit.valid_group_name(node.get_param("face_group").value) or "bevel_faces"
    notes = []
    for mesh in meshes:
        try:
            picked = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.EDGE, empty_is_all=True)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        along = node.get_param("along").value
        picked = picked & edges_along(mesh.topo, mesh.rest, along)
        report = {}
        edges = bevel_edges(mesh.topo, mesh.rest, picked, float(node.get_param("angle").value), report,
                            current=mesh.points)
        left = []
        if report.get("tangled"):
            n = report["tangled"]
            left.append(f"{n} edge{'' if n == 1 else 's'} left alone: the faces round "
                        f"{'its' if n == 1 else 'their'} points aren't one fan (a mesh that isn't manifold)")
        if report.get("short"):
            n = report["short"]
            left.append(f"{n} edge{'' if n == 1 else 's'} left alone: {'it meets' if n == 1 else 'they meet'} "
                        f"an edge of no length (a face of no area beside {'it' if n == 1 else 'them'})")
        tangled = "; ".join(left)
        if tangled:
            mesh_edit.logger.warning("%s on %s: %s", node.name, mesh.path, tangled)
        asked = float(node.get_param("width").value)
        clamp = {}
        edit = bevel(mesh.topo, mesh.points, edges, asked, int(node.get_param("segments").value),
                     clamp) if edges.any() else None
        if edit is None:
            what = "no edges to bevel" if along not in ("X", "Y", "Z") else f"no edges along {along} to bevel"
            notes.append(mesh_edit.warn(node, mesh, what + (f" ({tangled})" if tangled else "")))
            continue
        edit.groups = {name: edit.groups["bevel_faces"]}
        mesh_edit.author_edit(stage, mesh, edit)
        clamped = _clamp_note(asked, clamp)
        if clamped:
            mesh_edit.logger.warning("%s on %s: %s", node.name, mesh.path, clamped)
        notes.append(f"bevelled {mesh_edit.describe(edges, mesh_edit.EDGE)}" + (f"; {tangled}" if tangled else "")
                     + (f"; {clamped}" if clamped else ""))
    readout.value = "; ".join(notes)


_WHY = {
    "edge": "an edge beside a bevelled point is shorter than it",
    "thin": "a face beside a bevelled edge is too thin for it (long thin triangles, as a Profile Solid's "
            "caps and a Boolean's cuts have)",
    "flip": "a small face would turn inside out",
}


def _clamp_note(asked, clamp):
    """What to say when Width didn't fit and the bevel was made narrower; '' when it fit.

    One width serves the whole mesh, so one short edge (a Boolean's cut passing a hair from a
    point leaves some) narrows every bevel on it.
    """
    used, why = clamp.get("width", asked), clamp.get("limit")
    if why is None or used >= asked * 0.999:
        return ""
    return (f"Width {asked:.4g} narrowed to {used:.3g}: {_WHY[why]}. One width serves every edge: bevel the "
            "edges there in a Group of their own to keep the rest wide")


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Bevel")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="The edges to bevel: an edge group or selection text ('edges 3/7').\n"
                               "Faces mean their edges. Empty: every edge sharp enough for Angle."),
        chunk.Menu("along", "Along", menu_items=AXES, default_value="Any",
                   tooltip="Only the edges that run along this axis of the mesh (within 10 degrees).\n"
                           "Y on a box: its upright edges, so it is rounded in plan, a rectangle with\n"
                           "round corners. With Group 'top' and X: the top's long edges only."),
        chunk.Slider("width", "Width", default_value=0.05, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="How far in from the edge the bevel starts, on each face."),
        chunk.Slider("segments", "Segments", default_value=3, min_value=1, max_value=16, is_int=True,
                     flags=_LABELED, tooltip="Rows across the bevel. 1 is a flat chamfer; more is rounder."),
        chunk.Slider("angle", "Angle", default_value=30.0, min_value=0.0, max_value=180.0, flags=_LABELED,
                     tooltip="Only edges whose faces meet at more than this many degrees are bevelled."),
        chunk.LineEdit("face_group", "Face Group", default_value="bevel_faces", flags=_LABELED,
                       tooltip="The group the bevel's new faces are written to."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        waits_for_wiring=True,
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3"],
        description="""
        Bevels mesh edges: round or chamfer them with a width and a number of segments.

        Each bevelled edge becomes a strip Width in from it on both faces, Segments rows
        wide and curved round the old edge (1 is a flat chamfer). Corners where bevelled
        edges meet get a patch; a bevel that ends at an edge that isn't bevelled is cut
        into the face beside it.

        Group picks the edges (empty: all), Along keeps those that run along one axis
        (Y: a box's upright edges, so its corners round in plan), and only edges sharper than Angle are
        bevelled; open borders never are, nor edges at a point whose faces aren't one
        fan (a mesh that isn't manifold; the readout counts them). One Width serves every
        edge: where it doesn't fit (a short edge, or a long thin triangle as Profile Solid
        caps and Boolean cuts have) it is narrowed everywhere and the readout says so; bevel
        those edges in a Group of their own. Writes the new faces to Face Group
        ('bevel_faces'). UVs and primvars are blended from where the new points come from.
        """,
    )
