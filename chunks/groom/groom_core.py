"""Shared helpers for the groom chunks (Groom Guides, Groom Hair): roots spread over a mesh,
guides, render hair interpolated from them, clumps, frizz and the hair material.

Everything here is numpy over whole arrays of strands: a strand is a row of `points` positions
from root to tip, so a set of them is an array (count, points, 3).
"""

from __future__ import annotations

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree

#: The plastic number: the R2 low-discrepancy sequence steps by its powers.
_R2 = 1.32471795724474602596


# ---------------------------------------------------------------------------------------------
# The surface


class Surface:
    """The triangles of every mesh under a prim, in world space, with smooth vertex normals."""

    def __init__(self, v0, v1, v2, n0, n1, n2):
        self.v0, self.v1, self.v2 = v0, v1, v2
        self.n0, self.n1, self.n2 = n0, n1, n2
        self.area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    @property
    def total_area(self) -> float:
        return float(self.area.sum())

    def __len__(self):
        return len(self.v0)

    @classmethod
    def from_prim(cls, prim: Usd.Prim, time=Usd.TimeCode.Default()) -> Surface | None:
        parts = []
        for p in Usd.PrimRange(prim):
            if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility(time) == UsdGeom.Tokens.invisible:
                continue
            mesh = UsdGeom.Mesh(p)
            pts = mesh.GetPointsAttr().Get(time)
            counts = mesh.GetFaceVertexCountsAttr().Get(time)
            indices = mesh.GetFaceVertexIndicesAttr().Get(time)
            if not pts or not counts or not indices:
                continue
            m = np.array(mesh.ComputeLocalToWorldTransform(time), float)
            pts = np.asarray(pts, float) @ m[:3, :3] + m[3, :3]
            counts = np.asarray(counts, int)
            indices = np.asarray(indices, int)
            # Fans: face f's corners start at starts[f]; triangle (0, k, k + 1) for k in 1..n-2.
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            fan = np.repeat(starts, np.maximum(counts - 2, 0))
            k = np.arange(len(fan)) - np.repeat(np.cumsum(np.maximum(counts - 2, 0)) - np.maximum(counts - 2, 0),
                                                np.maximum(counts - 2, 0)) + 1
            tri = np.stack([indices[fan], indices[fan + k], indices[fan + k + 1]], 1)
            v0, v1, v2 = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)  # area-weighted face normals
            if UsdGeom.Mesh(p).GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                fn = -fn
            vn = np.zeros_like(pts)
            for c in range(3):
                np.add.at(vn, tri[:, c], fn)
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
            parts.append((v0, v1, v2, vn[tri[:, 0]], vn[tri[:, 1]], vn[tri[:, 2]]))
        if not parts:
            return None
        return cls(*(np.concatenate([part[i] for part in parts]) for i in range(6)))

    def roots(self, rng, count: int):
        """`count` points spread evenly: each triangle its share by area (the remainder carried
        on, so none is lost), placed in it along the R2 sequence from a random start, so there
        are no clusters and no bald patches. Returns (points, normals)."""
        if count <= 0 or len(self) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        edges = np.floor(np.cumsum(self.area / self.area.sum() * count) + rng.random()).astype(int)
        per = np.diff(np.concatenate([[0], edges]))
        pick = np.repeat(np.arange(len(self)), per)
        j = np.arange(len(pick)) - np.repeat(np.cumsum(per) - per, per)
        start = rng.random((len(self), 2))[pick]
        u = (start[:, 0] + (j + 1) / _R2) % 1.0
        v = (start[:, 1] + (j + 1) / (_R2 * _R2)) % 1.0
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        w = 1 - u - v
        p = self.v0[pick] * w[:, None] + self.v1[pick] * u[:, None] + self.v2[pick] * v[:, None]
        n = self.n0[pick] * w[:, None] + self.n1[pick] * u[:, None] + self.n2[pick] * v[:, None]
        return p, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def voronoi_roots(self, rng, count: int, iterations: int = 6, samples_per: int = 24):
        """`count` points in a centroidal Voronoi arrangement over the surface: Lloyd's
        relaxation on a dense even sampling (`samples_per` samples a point). Each round, every
        sample goes to its nearest point (the point's Voronoi cell, on the surface) and every
        point moves to the sample nearest its cell's centroid -- so it stays on the surface.
        The cells come out close to the same size. Returns (points, normals)."""
        samples, snormals = self.roots(rng, count * samples_per)
        if count <= 0 or len(samples) == 0:
            return samples[:0], snormals[:0]
        idx = rng.choice(len(samples), min(count, len(samples)), replace=False)
        sample_tree = cKDTree(samples)
        for _ in range(iterations):
            _, cell = cKDTree(samples[idx]).query(samples, workers=-1)
            sums = np.zeros((len(idx), 3))
            np.add.at(sums, cell, samples)
            n = np.bincount(cell, minlength=len(idx))
            filled = n > 0
            centroid = sums[filled] / n[filled, None]
            _, idx_new = sample_tree.query(centroid, workers=-1)
            idx = idx.copy()
            idx[filled] = idx_new
            idx = np.unique(idx)  # two cells collapsing onto one sample keep one point
        return samples[idx], snormals[idx]

    def closest(self, point) -> tuple[np.ndarray, np.ndarray]:
        """The nearest point on the surface to `point`, and the smooth normal there."""
        q = np.asarray(point, float)
        # Nearest by triangle centroid first, then the exact point on the few nearest triangles.
        c = (self.v0 + self.v1 + self.v2) / 3.0
        near = np.argsort(((c - q) ** 2).sum(1))[:16]
        best = None
        for i in near:
            p, (u, v, w) = _closest_on_triangle(q, self.v0[i], self.v1[i], self.v2[i])
            d = float(((p - q) ** 2).sum())
            if best is None or d < best[0]:
                n = self.n0[i] * u + self.n1[i] * v + self.n2[i] * w
                best = (d, p, n / max(np.linalg.norm(n), 1e-12))
        return best[1], best[2]


def _closest_on_triangle(p, a, b, c):
    """Ericson's closest point on a triangle: the point and its barycentrics (for a, b, c)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a, (1.0, 0.0, 0.0)
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b, (0.0, 1.0, 0.0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        t = d1 / (d1 - d3)
        return a + t * ab, (1 - t, t, 0.0)
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c, (0.0, 0.0, 1.0)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        t = d2 / (d2 - d6)
        return a + t * ac, (1 - t, 0.0, t)
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + t * (c - b), (0.0, 1 - t, t)
    den = 1.0 / (va + vb + vc)
    v, w = vb * den, vc * den
    return a + ab * v + ac * w, (1 - v - w, v, w)


# ---------------------------------------------------------------------------------------------
# Guides


def surface_flow(n, flow):
    """The flow direction laid onto the surface at each root (zero where it is along the normal)."""
    f = np.broadcast_to(np.asarray(flow, float), n.shape)
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
    tang = f - n * (n * f).sum(1, keepdims=True)
    tn = np.linalg.norm(tang, axis=1, keepdims=True)
    return np.where(tn > 1e-4, tang / np.maximum(tn, 1e-4), 0)


def smooth_noise(seed, P, scale, waves=4):
    """Smooth noise in [-1, 1] over points P: a few sine waves in random directions, about
    `scale` across."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(waves, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    v = sum(np.sin(P @ di * 2 * math.pi / max(scale, 1e-6) + rng.random() * 6.3) for di in d)
    return np.clip(v / math.sqrt(waves / 2), -1.0, 1.0)


def turn_about(v, n, angle):
    """Vectors v turned by `angle` (radians, per row) about the unit normals n (Rodrigues)."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return v * c + np.cross(n, v) * s + n * (n * v).sum(1, keepdims=True) * (1 - c)


def guide_shapes(rng, n, flow, lean, curl, t, jitter=0.15):
    """Guides of unit length, relative to their roots: out along the normal, leaning and bending
    over along the flow, a little jitter, and `curl` (a helix radius, as a fraction of the
    length) about the strand. Returns (count, points, 3)."""
    count = len(n)
    tang = surface_flow(n, flow)
    j = rng.normal(0, jitter, (count, 3))
    j -= n * (j * n).sum(1, keepdims=True)
    d = n + lean * (tang + j)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    bend = (tang + j) * lean * 0.6
    S = d[:, None, :] * t[None, :, None] + bend[:, None, :] * (t ** 2)[None, :, None]
    if curl > 0:
        side = np.cross(d, n)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        up = np.cross(side, d)
        ang = rng.random(count)[:, None] * 2 * math.pi + 2 * math.pi * t[None, :]
        rad = curl * t[None, :]
        S = S + (np.cos(ang) * rad)[..., None] * side[:, None] + (np.sin(ang) * rad)[..., None] * up[:, None]
    return S


def bend_toward_keys(shapes, roots, normals, keys, radius):
    """Guides near a key guide take its shape: each key is (root, tip[, mid]) in world space;
    within `radius` of its root a guide's unit shape blends toward the key's (its own length
    kept), fully at the root and fading out by `radius` (smoothstep). Several keys blend by
    their weights. Returns new shapes."""
    if not keys or radius <= 0:
        return shapes
    t = np.linspace(0, 1, shapes.shape[1])
    total_w = np.zeros(len(roots))
    acc = np.zeros_like(shapes)
    for key in keys:
        root, tip = np.asarray(key[0], float), np.asarray(key[1], float)
        mid = np.asarray(key[2], float) if len(key) > 2 and key[2] is not None else (root + tip) / 2
        # The key's curve: a quadratic Bezier through root, mid (as control) and tip, unit length.
        ctrl = 2 * mid - 0.5 * (root + tip)
        curve = ((1 - t) ** 2)[:, None] * root + (2 * (1 - t) * t)[:, None] * ctrl + (t ** 2)[:, None] * tip
        shape = curve - root
        length = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
        if length < 1e-9:
            continue
        shape = shape / length
        d = np.linalg.norm(roots - root, axis=1)
        x = np.clip(1 - d / radius, 0, 1)
        w = x * x * (3 - 2 * x)
        acc += w[:, None, None] * shape[None]
        total_w += w
    blend = np.clip(total_w, 0, 1)[:, None, None]
    keyed = acc / np.maximum(total_w, 1e-9)[:, None, None]
    # Keep each guide on its own side of the surface: lift a keyed shape that would dip under.
    out = shapes * (1 - blend) + keyed * blend
    below = (out * normals[:, None, :]).sum(2)
    out -= np.minimum(below, 0)[..., None] * normals[:, None, :]
    return out


def nearest_guides(tree, guide_roots, roots, k=3):
    """Each root's `k` nearest guides and their inverse-distance-squared weights (summing to 1)."""
    k = min(k, len(guide_roots))
    dist, idx = tree.query(roots, k=k, workers=-1)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    w = 1.0 / np.maximum(dist, 1e-6) ** 2
    w /= w.sum(1, keepdims=True)
    return idx, w


def interpolate(tree, guide_roots, guide_shapes_, roots, k=3, near=None):
    """Unit shapes for `roots` from their `k` nearest guides, inverse-distance-squared weights
    (scattered data interpolation). `near`: nearest_guides' (idx, w), if already found."""
    idx, w = near if near is not None else nearest_guides(tree, guide_roots, roots, k)
    out = guide_shapes_[idx[:, 0]] * w[:, 0, None, None].astype(guide_shapes_.dtype)
    for j in range(1, idx.shape[1]):
        out += guide_shapes_[idx[:, j]] * w[:, j, None, None].astype(guide_shapes_.dtype)
    return out


# ---------------------------------------------------------------------------------------------
# Hair operators


def relaxed_centres(rng, roots, count, iterations=3):
    """`count` of the roots as clump centres in a centroidal Voronoi arrangement: Lloyd's
    relaxation over the roots themselves, each centre moving to the root nearest its cell's
    centroid. Clumps come out much the same size instead of random big and small."""
    idx = rng.choice(len(roots), count, replace=False)
    root_tree = cKDTree(roots)
    # The cells' centroids from a sample of the roots, at most 20 a centre and 20,000 in all:
    # as good a centroid, for a fraction of the lookups on dense fur.
    size = min(len(roots), max(20 * count, 20000))
    sample = roots if size == len(roots) else roots[rng.choice(len(roots), size, replace=False)]
    for _ in range(iterations):
        _, cell = cKDTree(roots[idx]).query(sample, workers=-1)
        n = np.bincount(cell, minlength=len(idx))
        sums = np.stack([np.bincount(cell, weights=sample[:, a], minlength=len(idx)) for a in range(3)], 1)
        filled = n > 0
        _, moved = root_tree.query(sums[filled] / n[filled, None], workers=-1)
        idx = idx.copy()
        idx[filled] = moved
        idx = np.unique(idx)
    return idx


def clump(rng, S, roots, spacing, pull_min, pull_max, ramp, twist, area, wisp=0.0, chaos=0.0,
          threshold=math.inf, relax=0, ids=False, tight=1.0, falloff=0.0, centres=None):
    """Pull strands toward their clump's strand. Clump centres are spread over the roots and
    each strand goes to its nearest; the pull rises from 0 at the root to the clump's amount at
    the tip (t ** ramp), each clump its own amount in [pull_min, pull_max] (never past 0.95:
    tips meeting at one point stall ray tracing, and no real clump closes); the strand's offset
    from the clump turns about it by `twist` turns along the length.

    With `wisp` a strand goes to a cylinder of that radius round the clump strand rather than
    onto it, so a clump keeps its volume; `chaos` (0-1) scatters strands inside the wisp. Roots
    further than `threshold` from their clump strand are left unclumped, the loose hairs between
    tufts. `tight` above 1 brings a clump's strands together nearer the root (a lock, for
    ringlets) rather than only at the tip (a V).
    `falloff` (0-1) pulls a strand less the further its root is from its clump's: soft clump
    edges rather than every strand pulled alike. `centres`, strands (n, points, 3), are the
    clump strands to use (the guides, say) instead of strands picked from S.
    With `ids`, also each strand's clump."""
    count, points = S.shape[:2]
    if count == 0 or spacing <= 0:
        return (S, np.arange(count)) if ids else S
    t = np.linspace(0, 1, points)
    if centres is not None and len(centres):
        # Given clump strands: each strand joins the one whose root is nearest its own.
        nclump = len(centres)
        _, which = cKDTree(centres[:, 0]).query(roots, workers=-1)
        src, gidx = np.asarray(centres, S.dtype), which
    else:
        nclump = int(np.clip(area / (spacing ** 2), 1, count))
        # Each strand joins the clump whose Voronoi cell its root is in (its nearest centre);
        # `relax` rounds of Lloyd's relaxation even the cells out.
        picks = relaxed_centres(rng, roots, nclump, relax) if relax > 0 else rng.choice(count, nclump, replace=False)
        nclump = len(picks)
        _, which = cKDTree(roots[picks]).query(roots, workers=-1)
        src, gidx = S, picks[which]
    pull = (pull_min + (pull_max - pull_min) * rng.random(nclump))[which]
    pull = np.minimum(pull, 0.95)
    # Tips never meet at one point (that stalls ray tracing): at least a hair-thin wisp round
    # the clump strand, a hundredth of the clump spacing.
    if wisp <= 0:
        wisp, chaos = 0.01 * spacing, max(chaos, 0.5)
    root_off = (S[:, 0] - src[gidx, 0]).astype(np.float64)
    dist = np.linalg.norm(root_off, axis=1)
    pull = np.where(dist > threshold, 0.0, pull)
    if falloff > 0:
        # A Voronoi cell reaches about 0.6 of the spacing from its centre.
        pull = pull * np.clip(1.0 - falloff * dist / (0.6 * spacing), 0.0, 1.0)
    # The strand's offset from its clump strand: the root's, turned by the twist (which keeps
    # its length), shrinking to nothing at the tip as (1 - t) ** tight; inside a wisp it keeps
    # min(|offset|, the strand's wisp radius) of it, growing toward the tip. Both scale the same
    # offset, so it is one coefficient per strand and point.
    keep = np.minimum(dist, wisp * (1.0 - chaos * rng.random(count))) / np.maximum(dist, 1e-9)
    dt = S.dtype if S.dtype in (np.float32, np.float64) else np.float64
    w = ((t ** ramp)[None, :] * pull[:, None]).astype(dt)
    # The offset's weight at each point, w * coef, with coef as above.
    A = (((1 - t) ** tight)[None, :] + keep[:, None] * t[None, :]).astype(dt)
    A *= w
    # Twisting turns the offset about the clump strand's axis: o_par + cos o_perp + sin o_cross
    # along it (untwisted, the offset itself: the cos term alone, with o_perp the whole offset).
    if twist:
        axis = src[gidx, -1].astype(np.float64) - src[gidx, 0]
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
        o_par = (root_off * axis).sum(1, keepdims=True) * axis
        o_perp = root_off - o_par
        o_cross = np.cross(axis, o_perp)
        ang = 2 * math.pi * twist * t
        basis = np.stack([np.ones(points), np.cos(ang), np.sin(ang)]).astype(dt)  # (3, points)
        V = np.stack([o_par, o_perp, o_cross], 2).astype(dt)  # (count, xyz, basis)
    else:
        basis = np.ones((1, points), dt)
        V = root_off[:, :, None].astype(dt)
    # out = S + w (guide - S) + A offset, worked component-major (xyz, count, points): numpy
    # is fast on long rows and slow broadcasting down a 3-wide last axis (several times so).
    Sc = np.ascontiguousarray(S.transpose(2, 0, 1), dtype=dt)
    out = np.ascontiguousarray(src.transpose(2, 0, 1), dtype=dt)[:, gidx] if src is not S else Sc[:, gidx]
    out -= Sc
    out *= w
    out += Sc
    for k in range(3):
        offset = V[:, k] @ basis  # (count, points): one small matrix product a component
        offset *= A
        out[k] += offset
    out = np.ascontiguousarray(out.transpose(1, 2, 0))
    return (out, which) if ids else out


def segment_lengths(S):
    """(count, points - 1) lengths of each strand's segments."""
    d = np.diff(S, axis=1)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.sqrt(x * x + y * y + z * z)


def restore_length(S, seg, iterations=4):
    """Strands with segment lengths `seg` again (from segment_lengths before an edit), roots and
    tips where the edit put them: clumping pulls points sideways and so stretches or shortens a
    strand; this gives it back its length. Rebuilt by FABRIK: tip pinned to where clumping put it,
    walk back to the root at the old lengths; root pinned to the skin, walk out to the tip; a
    few rounds. Spare length bows the strand on its way rather than pushing its tip past the
    clump's point, which fanned every clump's end out like a broom."""
    # Point- and component-major (points, 3, count): each step along the strands is plain
    # vector maths on contiguous rows of every strand's x, y and z, done in place.
    dt = S.dtype if S.dtype in (np.float32, np.float64) else np.float64
    P = np.ascontiguousarray(S.transpose(1, 2, 0), dtype=dt)
    L = np.ascontiguousarray(seg.T, dtype=dt)
    root, tip = P[0].copy(), P[-1].copy()
    n = P.shape[0]
    r = np.empty(P.shape[2], dt)
    tmp = np.empty(P.shape[2], dt)

    def toward(a, b, length):
        """a moved, in place, to `length` from b along the line from b to a."""
        a -= b
        np.multiply(a[0], a[0], out=r)
        np.multiply(a[1], a[1], out=tmp)
        np.add(r, tmp, out=r)
        np.multiply(a[2], a[2], out=tmp)
        np.add(r, tmp, out=r)
        np.sqrt(r, out=r)
        np.maximum(r, 1e-12, out=r)
        np.divide(length, r, out=r)
        a *= r
        a += b

    for _ in range(iterations):
        P[-1] = tip
        for i in range(n - 2, -1, -1):
            toward(P[i], P[i + 1], L[i])
        P[0] = root
        for i in range(1, n):
            toward(P[i], P[i - 1], L[i - 1])
    return np.ascontiguousarray(P.transpose(2, 0, 1)).astype(S.dtype, copy=False)


def resample(shapes, points):
    """Strands (count, p, 3) at `points` points each, evenly in the parameter (for curls,
    which need more points than the guides have)."""
    count, p = shapes.shape[:2]
    if points == p or points < 2:
        return shapes
    src, dst = np.linspace(0, 1, p), np.linspace(0, 1, points)
    i = np.clip(np.searchsorted(src, dst, side="right") - 1, 0, p - 2)
    f = ((dst - src[i]) / (src[i + 1] - src[i]))[None, :, None]
    return shapes[:, i] * (1 - f) + shapes[:, i + 1] * f


def group_sum(values, groups, ngroups):
    """values (n, ...) summed by group (ints 0..ngroups-1): (ngroups, ...). Sorted and summed
    in runs, ten times quicker than np.add.at on strands."""
    order = np.argsort(groups, kind="stable")
    g = groups[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    out = np.zeros((ngroups, *values.shape[1:]), np.float64)
    out[g[starts]] = np.add.reduceat(np.asarray(values, np.float64)[order], starts, axis=0)
    return out


def curl(rng, S, lengths, radius, turns, flat=0.0, jitter=0.3, groups=None, normals=None):
    """Each strand wound round its root-to-tip line: a helix of `radius` (a fraction of its
    length) and `turns` turns, or with `flat` 1 a wave in one plane. It eases in from the root
    and the strand draws in along its line toward its length, as a curl does, but to no less
    than half of it (a ringlet stretches). Each its own phase and, by `jitter`, a little more or
    fewer turns and a wider or narrower curl. With `groups` (a clump id a strand) a clump curls as one: the curl is worked
    out on the clump's centre line and every strand in it moves the same, so a lock stays a
    tight ringlet rather than each strand drawing back to its own root and the lock splaying.
    With `normals` (the surface's at each root) a wave swings side to side across the
    surface, where it shows, rather than in a random plane, often straight at the viewer."""
    if radius <= 0 or turns <= 0 or len(S) == 0:
        return S
    count, points = S.shape[:2]
    groups = np.arange(count) if groups is None else np.asarray(groups)
    _, groups = np.unique(groups, return_inverse=True)
    ngroups = groups.max() + 1
    # Each group's centre line and length (for one strand a group, the strand itself).
    sizes = np.bincount(groups, minlength=ngroups).astype(float)
    C = group_sum(S, groups, ngroups) / sizes[:, None, None]
    L = np.bincount(groups, weights=lengths, minlength=ngroups) / sizes
    t = np.linspace(0, 1, points)
    axis = C[:, -1] - C[:, 0]
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
    if normals is not None:
        N = group_sum(normals, groups, ngroups)
        side = np.cross(axis, N)
        # A round curl still starts anywhere round its line; only a flat wave keeps to the surface.
        u = np.where(flat >= 0.5, side, np.cross(axis, rng.normal(size=(ngroups, 3))))
    else:
        u = np.cross(axis, rng.normal(size=(ngroups, 3)))
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    v = np.cross(axis, u)
    n = turns * (1 + jitter * (rng.random(ngroups) * 2 - 1))
    ang = 2 * math.pi * n[:, None] * t[None] + rng.random(ngroups)[:, None] * 2 * math.pi
    rad = radius * (1 + jitter * (rng.random(ngroups) * 2 - 1))
    r = (rad * L)[:, None] * np.minimum(t / 0.15, 1.0)[None]
    off = r[..., None] * (np.cos(ang)[..., None] * u[:, None] + (1 - flat) * np.sin(ang)[..., None] * v[:, None])
    # A coil of radius r and n turns along a length L is sqrt(1 + (2 pi r n / L)^2) times longer.
    shrink = np.maximum(1.0 / np.sqrt(1.0 + (2 * math.pi * rad * n * (1 - 0.5 * flat)) ** 2), 0.5)
    drawn = C[:, :1] + (C - C[:, :1]) * shrink[:, None, None]
    return S + (drawn + off - C)[groups]


def bend(rng, S, lengths, amount, groups, normals, jitter=0.5, power=2.0, bias=0.0):
    """Each clump bent as one, sideways across the surface: an arc from the root, its tip
    `amount` (a fraction of the clump's length) to one side. Which side and how far follow a
    smooth field over the surface, about two and a half clump lengths across, so neighbours bend together
    and the coat sweeps one way here and the other there rather than criss-crossing; each
    clump by a little more or less (`jitter`). The offset grows as t ** `power` along the
    clump: 2 an even arc, higher straight most of the way and curving at the tip. `bias`
    (-1 to 1) leans the field to one side: 0 either way, so neighbouring regions turn
    apart and leave partings; toward 1 or -1 most clumps hook the same way. The clump's centre line is bent and every strand in it
    moves the same, so the clump keeps its shape; it draws in along its line to about keep
    its length."""
    if amount <= 0 or len(S) == 0:
        return S
    count, points = S.shape[:2]
    _, groups = np.unique(np.asarray(groups), return_inverse=True)
    ngroups = groups.max() + 1
    sizes = np.bincount(groups, minlength=ngroups).astype(float)
    C = group_sum(S, groups, ngroups) / sizes[:, None, None]
    N = group_sum(normals, groups, ngroups)
    L = np.bincount(groups, weights=lengths, minlength=ngroups) / sizes
    axis = C[:, -1] - C[:, 0]
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
    side = np.cross(axis, N)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    t = np.linspace(0, 1, points)
    # Smooth noise over the clump roots: a few waves in random directions, ~2.5 clump lengths across.
    scale = 2.5 * max(float(np.mean(L)), 1e-6)
    dirs = rng.normal(size=(3, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    field = sum(np.sin(C[:, 0] @ d * 2 * math.pi / scale + rng.random() * 6.3) for d in dirs) / 1.5
    bias = float(np.clip(bias, -1.0, 1.0))
    field = np.clip(bias + (1.0 - abs(bias)) * field, -1.0, 1.0)
    a = amount * field * (1 + jitter * 0.5 * (rng.random(ngroups) * 2 - 1))
    off = (a * L)[:, None, None] * (t ** max(power, 1.0))[None, :, None] * side[:, None, :]
    # A parabola reaching a sideways from a line L long is about L * (1 + (4/3)(a/L)^2) long.
    shrink = 1.0 / (1.0 + (4.0 / 3.0) * a ** 2)
    drawn = C[:, :1] + (C - C[:, :1]) * shrink[:, None, None]
    return S + (drawn + off - C)[groups]


def pattern(seed, roots, kind, scale, warp, share):
    """Which roots take the second colour: `stripes` (bands `scale` apart across x, bent by
    `warp`) or `patches` (blobs about `scale` across); `share` of them, about."""
    if kind not in ("stripes", "patches") or len(roots) == 0 or share <= 0:
        return np.zeros(len(roots), bool)
    rng = np.random.default_rng(seed)
    scale = max(scale, 1e-6)
    # Smooth noise: a few waves in random directions at a couple of frequencies.
    dirs = rng.normal(size=(8, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    freq = np.repeat([1.0, 1.9, 3.7, 6.1], 2)
    noise = sum(np.sin(roots @ d * 2 * math.pi * f / (scale * 2) + rng.random() * 6.3) / f
                for d, f in zip(dirs, freq))
    if kind == "stripes":
        # Bent by the slow waves only: smooth bands that wander, not blotches.
        slow = sum(np.sin(roots @ d * 2 * math.pi / (scale * 4) + rng.random() * 6.3) for d in dirs[:3])
        value = np.sin(roots[:, 0] * 2 * math.pi / scale + warp * 1.5 * slow)
    else:
        value = noise
    return value > np.quantile(value, 1.0 - min(share, 1.0))


def frizz(rng, S, lengths, amount):
    """Noise growing toward the tip, `amount` as a fraction of each strand's length."""
    t = np.linspace(0, 1, S.shape[1])
    amount = np.broadcast_to(np.asarray(amount, float), lengths.shape)
    dt = S.dtype if S.dtype in (np.float32, np.float64) else np.float64
    noise = rng.standard_normal(S.shape, dtype=dt)
    noise *= ((amount * lengths * 0.5)[:, None] * (t ** 2)[None, :]).astype(dt)[..., None]
    noise += S
    return noise


# ---------------------------------------------------------------------------------------------
# Hair on the stage, from chunk to chunk
#
# Groom Hair writes one BasisCurves prim a layer (undercoat, main, guard) under its Location;
# the chunks wired below it (Groom Clump, Bend, Curl, Frizz) each read those prims back, change
# the strands and author new points over them in their own layer. So a change to one of them
# cooks it and what is below it, never the hair growing above. The prims carry what the
# operators need besides the points, as custom attributes (not primvars, so no renderer gets
# them): the layer, each strand's grown length and surface normal at the root, how much LOD
# widened it, the clump each is in (once a Groom Clump has run), the surface's area and the
# guides' path.

LAYERS = ("undercoat", "main", "guard")


def read_guides(stage, path):
    """(surface, guide roots, unit shapes, lengths, points a strand) from Groom Guides' curves."""
    prim = stage.GetPrimAtPath(path) if path and Sdf.Path.IsValidPathString(path) else None
    if not prim or not prim.IsA(UsdGeom.BasisCurves):
        return None
    curves = UsdGeom.BasisCurves(prim)
    counts = np.asarray(curves.GetCurveVertexCountsAttr().Get() or [], int)
    pts = curves.GetPointsAttr().Get()
    if len(counts) == 0 or not pts or np.any(counts != counts[0]):
        return None
    m = np.array(curves.ComputeLocalToWorldTransform(0), float)
    G = (np.asarray(pts, float) @ m[:3, :3] + m[3, :3]).reshape(len(counts), counts[0], 3)
    attr = prim.GetAttribute("groom:surface")
    surf_path = attr.Get() if attr else None
    surf_prim = stage.GetPrimAtPath(surf_path) if surf_path and Sdf.Path.IsValidPathString(surf_path) else None
    surface = Surface.from_prim(surf_prim) if surf_prim else None
    if surface is None:
        return None
    lengths = np.linalg.norm(np.diff(G, axis=1), axis=2).sum(1)
    shapes = (G - G[:, :1]) / np.maximum(lengths, 1e-9)[:, None, None]
    return surface, G[:, 0], shapes, lengths, counts[0]


def extent(points):
    """A Vt extent of (n, 3) points: numpy's min and max, much quicker than ComputeExtent."""
    if len(points) == 0:
        return Vt.Vec3fArray(2)
    # Reduced over wide rows of several points at once: a reduction down a 3-wide column is
    # ten times slower.
    m = next(k for k in (64, 32, 16, 8, 4, 2, 1) if len(points) % k == 0)
    wide = np.ascontiguousarray(points).reshape(-1, 3 * m)
    lo, hi = wide.min(0).reshape(m, 3).min(0), wide.max(0).reshape(m, 3).max(0)
    return Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])


def _attr(prim, name, kind, value):
    prim.CreateAttribute(name, kind, custom=True).Set(value)


class Hair:
    """One layer's strands as Groom Hair (and whatever ran after it) left them on the stage."""

    def __init__(self, prim):
        self.prim = prim
        self.layer = prim.GetAttribute("groom:layer").Get()
        c = UsdGeom.BasisCurves(prim)
        counts = np.asarray(c.GetCurveVertexCountsAttr().Get() or [], int)
        # float32, as USD keeps them: half the memory traffic for every operator.
        pts = np.asarray(c.GetPointsAttr().Get() or [], np.float32)
        self.S = pts.reshape(len(counts), counts[0] if len(counts) else 0, 3)
        n = len(counts)
        self.lengths = self._get("groom:length", n, None)
        if self.lengths is None:
            self.lengths = segment_lengths(self.S).sum(1)
        self.normals = self._get("groom:normal", n, None)
        if self.normals is None:
            d = self.S[:, -1] - self.S[:, 0] if n else np.zeros((0, 3))
            self.normals = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        self.widen = self._get("groom:widen", n, np.ones(n))
        self.clumps = self._get("groom:clump", n, None)
        a = prim.GetAttribute("groom:area")
        self.area = float(a.Get()) if a and a.Get() is not None else 1.0
        g = prim.GetAttribute("groom:guides")
        self.guides = g.Get() if g else ""

    def _get(self, name, n, default):
        a = self.prim.GetAttribute(name)
        v = a.Get() if a else None
        if v is None or len(v) != n:
            return default
        return np.asarray(v, float if not name.endswith("clump") else int)

    @property
    def roots(self):
        return self.S[:, 0]

    def rng(self, seed):
        """A generator of its own for this layer: the same seed draws differently per layer."""
        return np.random.default_rng([int(seed), LAYERS.index(self.layer) if self.layer in LAYERS else 9])

    def set_points(self, S):
        """The strands' new points, over the prim, in the cooking chunk's layer."""
        c = UsdGeom.BasisCurves(self.prim)
        flat = np.ascontiguousarray(S.reshape(-1, 3), np.float32)
        c.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(flat))
        c.GetExtentAttr().Set(extent(flat))
        self.S = S

    def set_clumps(self, ids):
        _attr(self.prim, "groom:clump", Sdf.ValueTypeNames.IntArray, Vt.IntArray.FromNumpy(np.asarray(ids, np.int32)))
        self.clumps = np.asarray(ids)


def write_hair(stage, path, layer, S, widths, lengths, normals, widen, area, guides, sides):
    """One layer of hair for the operators below to read (see Hair)."""
    c = write_curves(stage, path, S, widths, sides=sides)
    prim = c.GetPrim()
    _attr(prim, "groom:layer", Sdf.ValueTypeNames.String, layer)
    _attr(prim, "groom:length", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray.FromNumpy(lengths.astype(np.float32)))
    _attr(prim, "groom:normal", Sdf.ValueTypeNames.Float3Array,
          Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)))
    _attr(prim, "groom:widen", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray.FromNumpy(widen.astype(np.float32)))
    _attr(prim, "groom:area", Sdf.ValueTypeNames.Float, float(area))
    _attr(prim, "groom:guides", Sdf.ValueTypeNames.String, guides)
    return c


def hair_under(stage, path, layers=LAYERS):
    """Every layer of hair under `path` (Groom Hair's Location) in `layers`, as Hair."""
    root = stage.GetPrimAtPath(path) if path and Sdf.Path.IsValidPathString(path) else None
    if not root:
        return []
    out = []
    for prim in Usd.PrimRange(root):
        a = prim.GetAttribute("groom:layer") if prim.IsA(UsdGeom.BasisCurves) else None
        if a and a.Get() in layers:
            h = Hair(prim)
            if len(h.S):
                out.append(h)
    return out


def layer_params(chunk, flags, layers=("main",)):
    """The params every hair operator starts with: the hair it works on, which layers, a seed."""
    pick = flags | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION
    names = {"undercoat": "Undercoat", "main": "Main Coat", "guard": "Guard Hairs"}
    return [
        chunk.LineEdit("hair", "Hair", default_value="/Groom/Hair", flags=pick,
                       tooltip="Groom Hair's Location: the strands this works on."),
        *[chunk.Checkbox(f"layer_{k}", v, default_value=k in layers, flags=flags,
                         tooltip=f"Work on the {v.lower()}.") for k, v in names.items()],
        chunk.Slider("seed", "Seed", default_value=0, min_value=0, max_value=10000, is_int=True, flags=flags),
    ]


def chosen(node):
    """The hair an operator node works on: its Hair path, in the layers ticked."""
    layers = [k for k in LAYERS if node.get_param(f"layer_{k}").value]
    return hair_under(node.get_stage(), node.get_param("hair").value, layers)


# ---------------------------------------------------------------------------------------------
# Writing


def write_curves(stage, path, strands, widths, sides=4, colors=None):
    """Linear BasisCurves at `path`: `strands` (count, points, 3), `widths` (count, points).
    `colors` (points, 3), root to tip, is every strand's displayColor; by default it runs black
    at the root to white at the tip (even to the eye: the display brightens linear greys), for
    `ramp_material`: which way the strands grow, at a glance."""
    count, points = strands.shape[:2]
    c = UsdGeom.BasisCurves.Define(stage, path)
    c.CreateTypeAttr(UsdGeom.Tokens.linear)
    flat = np.ascontiguousarray(strands.reshape(-1, 3), np.float32)
    pts = Vt.Vec3fArray.FromNumpy(flat)
    c.CreatePointsAttr(pts)
    c.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(count, points, np.int32)))
    c.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(widths.reshape(-1), np.float32)))
    c.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    c.CreateExtentAttr(extent(flat))
    if colors is None:
        colors = np.repeat((np.linspace(0.0, 1.0, points) ** 2.2)[:, None], 3, axis=1)
    ramp = np.broadcast_to(np.asarray(colors, np.float32)[None], (count, points, 3))
    c.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(ramp.reshape(-1, 3))))
    UsdGeom.PrimvarsAPI(c.GetPrim()).CreatePrimvar(
        "aurora:curveSides", Sdf.ValueTypeNames.Int, UsdGeom.Tokens.constant).Set(int(sides))
    return c


#: MaterialX's deon_hair_absorption_from_melanin defaults, as colours.
_EUMELANIN = np.array([0.657704, 0.498077, 0.254107])
_PHEOMELANIN = np.array([0.829444, 0.67032, 0.349938])


def _chiang_scale(azimuthal):
    """The factor between a colour's log and the root of its absorption: the 2016 fit from the
    paper behind chiang_hair_bsdf."""
    b = azimuthal
    return 5.969 - 0.215 * b + 2.532 * b**2 - 10.73 * b**3 + 5.574 * b**4 + 0.245 * b**5


def melanin_color(melanin, redness, azimuthal=0.6):
    """About the colour hair of this melanin shows (for a viewport): MaterialX's absorption from
    melanin, then the colour chiang_hair_absorption_from_color would take to it."""
    m = -np.log(max(1.0 - min(melanin, 0.99), 1e-4))
    sigma = np.maximum(m * (1 - redness) * -np.log(_EUMELANIN) + m * redness * -np.log(_PHEOMELANIN), 0.0)
    return np.exp(-np.sqrt(sigma) * _chiang_scale(azimuthal))


def strand_colors(points, *, melanin=0.4, redness=0.5, color=None, root_dark=1.0, tip_light=1.0, azimuthal=0.6):
    """(points, 3) display colours root to tip for `hair_material`'s settings: its root and tip
    colours mixed along the strand as the material mixes them."""
    t = np.linspace(0.0, 1.0, points)[:, None]
    if color is not None:
        base = np.clip(np.asarray(color, float), 0.001, 1.0)
        root, tip = base**root_dark, base**tip_light
    else:
        root = melanin_color(melanin * root_dark, redness, azimuthal)
        tip = melanin_color(melanin * tip_light, redness, azimuthal)
    return root * (1 - t) + tip * t


def ramp_material(stage, path):
    """A matte material showing the curves' displayColor (write_curves' black to white ramp) for
    strands with no colour yet. Without one, a viewport lights bare curves with a hair highlight
    that washes the ramp out to white."""
    m = UsdShade.Material.Define(stage, path)
    reader = UsdShade.Shader.Define(stage, f"{path}/displayColor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    s = UsdShade.Shader.Define(stage, f"{path}/surface")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Color3f))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    s.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    s.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    m.CreateSurfaceOutput().ConnectToSource(s.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return m


def hair_material(stage, path, *, melanin=0.4, redness=0.5, color=None, root_dark=1.0, tip_light=1.0,
                  longitudinal=0.3, azimuthal=0.5, cuticle_deg=3.0, tint=1.0, opacity=1.0):
    """MaterialX's chiang_hair_bsdf: absorption from melanin (d'Eon) or from a colour, darker at
    the root and lighter at the tip (`root_dark`, `tip_light` scale the melanin, or are powers of
    the colour) along the curve's v (Aurora's tubes run v from root 0 to tip 1). `tint` scales every lobe; below 1, `opacity` lets light through."""
    m = UsdShade.Material.Define(stage, path)
    b = UsdShade.Shader.Define(stage, f"{path}/bsdf")
    b.CreateIdAttr("ND_chiang_hair_bsdf")
    graded = root_dark != 1.0 or tip_light != 1.0
    along = None
    if graded:
        tc = UsdShade.Shader.Define(stage, f"{path}/st")
        tc.CreateIdAttr("ND_texcoord_vector2")
        sep = UsdShade.Shader.Define(stage, f"{path}/along")
        sep.CreateIdAttr("ND_separate2_vector2")
        sep.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(tc.CreateOutput("out", Sdf.ValueTypeNames.Float2))
        along = sep.CreateOutput("outy", Sdf.ValueTypeNames.Float)
    if color is not None:
        base = np.clip(np.asarray(color, float), 0.001, 1.0)
        absorb = UsdShade.Shader.Define(stage, f"{path}/from_color")
        absorb.CreateIdAttr("ND_chiang_hair_absorption_from_color")
        if graded:
            mix = UsdShade.Shader.Define(stage, f"{path}/gradient")
            mix.CreateIdAttr("ND_mix_color3")
            mix.CreateInput("bg", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(base ** root_dark).tolist()))
            mix.CreateInput("fg", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(base ** tip_light).tolist()))
            mix.CreateInput("mix", Sdf.ValueTypeNames.Float).ConnectToSource(along)
            absorb.CreateInput("color", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                mix.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
        else:
            absorb.CreateInput("color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*base.tolist()))
        absorb.CreateInput("azimuthal_roughness", Sdf.ValueTypeNames.Float).Set(azimuthal)
    else:
        absorb = UsdShade.Shader.Define(stage, f"{path}/melanin")
        absorb.CreateIdAttr("ND_deon_hair_absorption_from_melanin")
        absorb.CreateInput("melanin_redness", Sdf.ValueTypeNames.Float).Set(redness)
        if graded:
            mix = UsdShade.Shader.Define(stage, f"{path}/gradient")
            mix.CreateIdAttr("ND_mix_float")
            mix.CreateInput("bg", Sdf.ValueTypeNames.Float).Set(min(melanin * root_dark, 0.99))
            mix.CreateInput("fg", Sdf.ValueTypeNames.Float).Set(min(melanin * tip_light, 0.99))
            mix.CreateInput("mix", Sdf.ValueTypeNames.Float).ConnectToSource(along)
            absorb.CreateInput("melanin_concentration", Sdf.ValueTypeNames.Float).ConnectToSource(
                mix.CreateOutput("out", Sdf.ValueTypeNames.Float))
        else:
            absorb.CreateInput("melanin_concentration", Sdf.ValueTypeNames.Float).Set(min(melanin, 0.99))
    b.CreateInput("absorption_coefficient", Sdf.ValueTypeNames.Vector3f).ConnectToSource(
        absorb.CreateOutput("absorption", Sdf.ValueTypeNames.Vector3f))
    r = UsdShade.Shader.Define(stage, f"{path}/roughness")
    r.CreateIdAttr("ND_chiang_hair_roughness")
    r.CreateInput("longitudinal", Sdf.ValueTypeNames.Float).Set(longitudinal)
    r.CreateInput("azimuthal", Sdf.ValueTypeNames.Float).Set(azimuthal)
    for lobe in ("R", "TT", "TRT"):
        b.CreateInput(f"roughness_{lobe}", Sdf.ValueTypeNames.Float2).ConnectToSource(
            r.CreateOutput(f"roughness_{lobe}", Sdf.ValueTypeNames.Float2))
    if tint != 1.0:
        for lobe in ("R", "TT", "TRT"):
            b.CreateInput(f"tint_{lobe}", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(tint, tint, tint))
    b.CreateInput("cuticle_angle", Sdf.ValueTypeNames.Float).Set(0.5 + math.radians(cuticle_deg) / math.pi)
    s = UsdShade.Shader.Define(stage, f"{path}/surface")
    s.CreateIdAttr("ND_surface")
    if opacity < 1.0:
        s.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    s.CreateInput("bsdf", Sdf.ValueTypeNames.Token).ConnectToSource(b.CreateOutput("out", Sdf.ValueTypeNames.Token))
    m.CreateSurfaceOutput("mtlx").ConnectToSource(s.CreateOutput("out", Sdf.ValueTypeNames.Token))
    return m
