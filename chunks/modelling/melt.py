"""Melt chunk -- melt solid things into each other and into the ground, with a soft fillet.

Rocks scattered on a terrain sit on it, or cut into it with a hard line. Melt joins them the
way a signed distance field does: each part (a mesh, or one instance of a scatter) becomes a
distance field, parts that come within Blend of each other are joined by a smooth minimum
(a soft union), and the result is joined the same way to the Ground over Ground Blend. Only
where two things meet does the shape change: the rocks keep their detail, and the seam gets
a fillet.

Parts that touch are melted in groups. Each group gets its own voxel box, so a whole island
is never voxelized at once. A group becomes one mesh under Output, and its parts are taken
out of the scene: an instance is dropped from its PointInstancer, a mesh is hidden. The
Ground is not changed: the new mesh holds the rock and its fillet, and its edge sinks just
under the ground.

Keep Parts is for things with a look of their own, such as trees and scanned rocks: they stay as
they are, and only the fillet is made, the ground rising round each foot and diving under its
surface. Only the foot is read, so a tree's leaves don't matter.

A Blend Primvar goes on the new meshes: 1 on the rock, 0 where it reaches the ground, in
between across the fillet, for a material to mix rock into ground by. The Ground's material
is bound to the new meshes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

from usd_chunks import chunk, chunk_stage, chunk_utils, mesh_math, surface_samples

try:
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    _HAS_DEPS = True
except ImportError:  # pragma: no cover - only on a machine without the wheels
    ndimage = coo_matrix = connected_components = cKDTree = marching_cubes = None
    _HAS_DEPS = False

if "solid_field" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("solid_field", Path(__file__).with_name("solid_field.py"))
    sys.modules["solid_field"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["solid_field"])
solid = sys.modules["solid_field"]

#: Stands in for "far from every part" in a distance array.
_FAR = 1.0e6
#: A group's grid is searched for its surface in blocks of this many voxels, one size at a time.
_BLOCKS = (8, 4, 2)
#: How much faster than a true distance a part's grid may change, read between its nodes.
_SLACK = 1.2
#: Groups melted at once: each holds a voxel box, so memory sets the limit, not the cores.
_WORKERS = min(4, os.cpu_count() or 1)
#: A group melts in tiles this many voxels a side, on the world's grid: a rock moved in a clump
#: of hundreds melts again only the tiles it reaches, and a big clump's tiles are shared out
#: between the threads. (64 a side was slower to melt whole, 256 no quicker than 128.)
_TILE = 128
#: The ground's heights are worked out in squares of this many grid points a side, each once,
#: and read from there by every tile over it.
_SQUARE = 64
#: Most voxels of room a part's own distance grid gets round it, per side.
_MAX_PAD = 48
#: Per-instance attributes of a PointInstancer, filtered when instances are melted.
_PER_INSTANCE = ("protoIndices", "positions", "orientations", "orientationsf", "scales", "velocities",
                 "angularVelocities", "accelerations", "ids")
#: Per Melt node (its layer): the distance grids and groups the last cook built, so a cook
#: that moves one rock only melts that rock's group again.
_MEMO: dict[str, dict] = {}


def smin(a, b, k):
    """The soft union of two distances, blended over *k* (the plain minimum at 0)."""
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def _digest(*arrays) -> str:
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes() if isinstance(a, np.ndarray) else repr(a).encode())
    return h.hexdigest()


def _triangles(mesh: UsdGeom.Mesh, to_space: np.ndarray):
    """A mesh's triangles in a space, wound counter-clockwise: `(points, tris)`, or None."""
    pts, counts = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts or not indices:
        return None
    p = np.asarray(pts, dtype=np.float64) @ to_space[:3, :3] + to_space[3, :3]
    tris, _corners, _face = mesh_math.fan_triangulate(counts, indices)
    if not len(tris):
        return None
    flipped = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
    if flipped != (np.linalg.det(to_space[:3, :3]) < 0.0):
        tris = tris[:, ::-1]
    return p, np.asarray(tris, dtype=np.int64)


def _soup(meshes):
    """`[(points, tris)]` as one `(points, tris)`, or None when empty."""
    meshes = [m for m in meshes if m is not None]
    if not meshes:
        return None
    offsets = np.cumsum([0] + [len(p) for p, _t in meshes[:-1]])
    return (np.concatenate([p for p, _t in meshes]),
            np.concatenate([t + o for (_p, t), o in zip(meshes, offsets, strict=True)]))


def _drawn(prim) -> bool:
    """A mesh that renders: visible, and not a guide or proxy."""
    img = UsdGeom.Imageable(prim)
    return img.ComputeVisibility() != UsdGeom.Tokens.invisible and img.ComputePurpose() in (
        UsdGeom.Tokens.default_, UsdGeom.Tokens.render)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _apply(points: np.ndarray, m: np.ndarray, t: np.ndarray) -> list:
    """(3, N) points through a row-vector 3x3 matrix and a move, an array per axis, without BLAS.

    `@` goes to OpenBLAS, and OpenBLAS called from several threads at once (the groups
    melting) hung or crashed the process on Windows.
    """
    x, y, z = points
    return [x * m[0, k] + y * m[1, k] + z * m[2, k] + t[k] for k in range(3)]


@dataclass
class _Source:
    """One shape's signed distance on a grid in its own space."""

    key: str
    values: np.ndarray
    lo: np.ndarray
    voxel: float
    box_lo: np.ndarray
    box_hi: np.ndarray

    def distance(self, at: list) -> np.ndarray:
        """Distance at points in the grid's own steps, an array per axis; past the grid, a
        bound through its edge."""
        d = ndimage.map_coordinates(self.values, at, order=1, mode="nearest")
        past = None
        for g, n in zip(at, self.values.shape, strict=True):
            if g.min() < 0.0 or g.max() > n - 1:
                over = np.maximum(np.maximum(-g, g - (n - 1)), 0.0) ** 2
                past = over if past is None else past + over
        return d if past is None else d + np.sqrt(past) * self.voxel


def _build_foot(points, tris, pieces, up, top, resolution, room) -> _Source | None:
    """The distance grid of the foot of a shape, up to *top*: Resolution voxels across the foot."""
    kept, piece, count = pieces
    foot = solid.foot_distance(points, tris[kept], piece, count, up, top, max(int(resolution), 8), room)
    if foot is None:
        return None
    values, lo, voxel, box_lo, box_hi = foot
    return _Source("", ndimage.gaussian_filter(values, sigma=0.6).astype(np.float32), lo, voxel, box_lo, box_hi)


def _build_source(points, tris, resolution, room) -> _Source | None:
    """The distance grid of a shape: Resolution voxels across it, *room* units round it."""
    used = points[np.unique(tris)]
    box_lo, box_hi = used.min(axis=0), used.max(axis=0)
    voxel = max(float((box_hi - box_lo).max()), 1e-9) / max(int(resolution), 8)
    face_n = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    face_n /= np.maximum(np.linalg.norm(face_n, axis=1, keepdims=True), 1e-12)
    pad = min(int(np.ceil(room / voxel)) + solid.BAND + 1, _MAX_PAD)
    d = solid.distance_field(points, tris, face_n, voxel, pad)
    if d is None:
        return None
    values = ndimage.gaussian_filter(d.values, sigma=0.6).astype(np.float32)
    return _Source("", values, d.lo, voxel, box_lo, box_hi)


@dataclass
class _Part:
    """One thing to melt: a shape placed in the world."""

    source: int
    matrix: np.ndarray  # local to world, row vectors
    label: str  # "/path" for a mesh, "/path[i]" for an instance
    instancer: str = ""
    index: int = -1

    def __post_init__(self):
        self.inv = np.linalg.inv(self.matrix[:3, :3])
        self.scale = abs(float(np.linalg.det(self.matrix[:3, :3]))) ** (1.0 / 3.0)
        # A squashed part's distance is out by its squash: how much faster than the distance
        # moved it can change, and how much slower.
        sizes = np.linalg.svd(self.matrix[:3, :3], compute_uv=False)
        self.fastest = max(1.0, self.scale / max(float(sizes[-1]), 1e-12))
        self.slowest = min(1.0, self.scale / max(float(sizes[0]), 1e-12))
        self.centre, self.radius = np.zeros(3), 0.0

    def place(self, source: _Source) -> None:
        """Work out the part's bounding sphere in the world from its shape's box."""
        corners = np.array([[x, y, z] for x in (source.box_lo[0], source.box_hi[0])
                            for y in (source.box_lo[1], source.box_hi[1])
                            for z in (source.box_lo[2], source.box_hi[2])])
        world = corners @ self.matrix[:3, :3] + self.matrix[3, :3]
        # World to the steps of the shape's grid. Worked out here, not per call: BLAS may not
        # run on the groups' threads (see _apply).
        self.to_grid = self.inv / source.voxel
        self.at_grid = -(self.matrix[3, :3] @ self.inv + source.lo) / source.voxel
        self.centre = world.mean(axis=0)
        self.radius = float(np.linalg.norm(world - self.centre, axis=1).max())

    def distance(self, points: np.ndarray, source: _Source) -> np.ndarray:
        """Distance at *points*, (3, N): an array per axis, which numpy picks from far faster
        than from rows."""
        return source.distance(_apply(points, self.to_grid, self.at_grid)) * self.scale


def _height_map(points, tris, axes, lo, step, shape, grid=None, count=1):
    """The height of a triangle mesh over a grid on two axes: NaN where it has no face.

    Args:
        points: The points, already turned so `axes` are the ground plane and the third is up.
        tris: The triangles.
        axes: `(a, b, up)`: the two ground axes and the up axis, as indices.
        lo: The grid's corner on the two ground axes; or with *grid*, each triangle's grid's.
        step: The grid spacing.
        shape: The grid's size.
        grid: Several grids at once (*count* of them): which one each triangle is over.
        count: How many grids.

    Returns:
        The heights, `shape` (or `(count, *shape)` with *grid*): the highest face over each point.
    """
    a, b, up = axes
    many = grid is not None
    heights = np.full((count, *shape), np.nan)
    grid = np.zeros(len(tris), dtype=np.int64) if grid is None else grid
    corners = points[tris]
    uv = (corners[:, :, [a, b]] - np.reshape(lo, (-1, 1, 2))) / step
    first = np.clip(np.floor(uv.min(axis=1)).astype(np.int64), 0, np.array(shape) - 1)
    last = np.clip(np.ceil(uv.max(axis=1)).astype(np.int64), 0, np.array(shape) - 1)
    span = last - first + 1
    # Triangles of one size together, so each batch tries the same cells round each.
    for size in np.unique(span, axis=0):
        batch = np.nonzero((span == size).all(axis=1))[0]
        offs = np.indices(size).reshape(2, -1).T
        for c in range(0, len(batch), max(1, 2_000_000 // len(offs))):
            t = batch[c:c + max(1, 2_000_000 // len(offs))]
            cells = first[t, None, :] + offs[None]
            q = cells.astype(np.float64)
            p0, p1, p2 = uv[t, 0, None], uv[t, 1, None], uv[t, 2, None]
            d = (p1[..., 1] - p2[..., 1]) * (p0[..., 0] - p2[..., 0]) + (p2[..., 0] - p1[..., 0]) * (
                p0[..., 1] - p2[..., 1])
            d = np.where(np.abs(d) < 1e-12, np.nan, d)
            w0 = ((p1[..., 1] - p2[..., 1]) * (q[..., 0] - p2[..., 0])
                  + (p2[..., 0] - p1[..., 0]) * (q[..., 1] - p2[..., 1])) / d
            w1 = ((p2[..., 1] - p0[..., 1]) * (q[..., 0] - p2[..., 0])
                  + (p0[..., 0] - p2[..., 0]) * (q[..., 1] - p2[..., 1])) / d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
            h = (w0 * corners[t, 0, None, up] + w1 * corners[t, 1, None, up] + w2 * corners[t, 2, None, up])
            hit = np.nonzero(inside)
            # Where two faces cover a point (meshes that overlap), the top one: written in
            # turn, which one won hung on the box, and two tiles saw different ground.
            np.fmax.at(heights, (grid[t][hit[0]], cells[hit][:, 0], cells[hit][:, 1]), h[hit])
    return heights if many else heights[0]


class _Ground:
    """The ground as a signed distance: + above it, - below."""

    def __init__(self, points, tris, up):
        self.points, self.tris = points, tris
        corners = points[tris]
        self.tri_lo, self.tri_hi = corners.min(axis=1), corners.max(axis=1)
        n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        if float((n @ up).sum()) < 0.0:  # wound facing down: turn it over
            n = -n
        self.normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.up = int(np.argmax(up))
        self.centres = corners.mean(axis=1)
        self.tri_radius = float(np.linalg.norm(corners - self.centres[:, None], axis=2).max())
        self.key = _digest(points, tris)
        self.side = [k for k in range(3) if k != self.up]
        self._trees = {}
        self._squares: dict[float, tuple] = {}
        self._point_normals = None
        self._lock = threading.Lock()

    def _tree(self, flat: bool):
        """A search tree of the triangles' centres, from above (*flat*) or in 3D; built once."""
        if flat not in self._trees:
            self._trees[flat] = cKDTree(self.centres[:, self.side] if flat else self.centres)
        return self._trees[flat]

    def top(self, at, radius):
        """How high the ground is within *radius* of each point, seen from above."""
        tree = self._tree(True)
        near = tree.query_ball_point(at[:, self.side], radius, workers=-1)
        _d, nearest = tree.query(at[:, self.side], workers=-1)
        return np.array([self.tri_hi[n if n else [one], self.up].max()
                         for n, one in zip(near, nearest, strict=True)])

    def near(self, centres, reach):
        """Whether the ground comes within *reach* of each point."""
        return self._tree(False).query(centres, workers=-1)[0] <= reach + self.tri_radius

    def _grid(self, voxel):
        """The ground on the world's grid at *voxel*, in squares of `_SQUARE` points a side:
        `(squares, first, last, triangles, heights)`, the squares any triangle is over (coded,
        sorted), where each one's triangles start and end in *triangles*, and the heights worked
        out so far, by square. Kept for the last few voxels: final, Draft, dragged."""
        with self._lock:
            grid = self._squares.get(voxel)
            if grid is None:
                while len(self._squares) >= 3:
                    self._squares.pop(next(iter(self._squares)))
                lo = np.floor(self.tri_lo[:, self.side] / voxel).astype(np.int64) // _SQUARE
                hi = np.ceil(self.tri_hi[:, self.side] / voxel).astype(np.int64) // _SQUARE
                wide = hi - lo + 1
                count = wide[:, 0] * wide[:, 1]
                tri = np.repeat(np.arange(len(lo)), count)
                k = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
                code = _code(lo[tri, 0] + k // wide[tri, 1], lo[tri, 1] + k % wide[tri, 1])
                order = np.argsort(code, kind="stable")
                squares, first = np.unique(code[order], return_index=True)
                grid = self._squares[voxel] = (squares, first, np.append(first[1:], len(order)), tri[order], {})
        return grid

    def _listed(self, voxel, first, last):
        """The triangles listed over the squares *first* to *last* (index pairs)."""
        squares, starts, ends, tris, _heights = self._grid(voxel)
        i, j = np.meshgrid(np.arange(first[0], last[0] + 1), np.arange(first[1], last[1] + 1), indexing="ij")
        code = _code(i.ravel(), j.ravel())
        at = np.minimum(np.searchsorted(squares, code), len(squares) - 1)
        at = at[squares[at] == code]
        if len(at) == 1:
            return tris[starts[at[0]]:ends[at[0]]]
        return np.unique(np.concatenate([tris[starts[a]:ends[a]] for a in at])) if len(at) else at

    def _over(self, lo, hi, voxel):
        """The triangles over a box, seen from above: its height doesn't matter."""
        side = self.side
        sel = self._listed(voxel, np.floor(lo[side] / voxel).astype(np.int64) // _SQUARE,
                           np.ceil(hi[side] / voxel).astype(np.int64) // _SQUARE)
        return sel[(self.tri_hi[sel][:, side] >= lo[side]).all(axis=1)
                   & (self.tri_lo[sel][:, side] <= hi[side]).all(axis=1)]

    def steep(self, lo, hi, voxel) -> bool:
        """Whether a face over the box is a wall or an overhang: the ground there is no height map."""
        sel = self._over(lo, hi, voxel)
        return bool(len(sel)) and not bool((self.normals[sel, self.up] > 0.02).all())

    def fill(self, wanted, voxel) -> None:
        """Work out the heights of the squares *wanted* (index pairs) that aren't yet: all in one
        go, which is many times quicker than one by one (and lets other threads run)."""
        squares, starts, ends, tris, store = self._grid(voxel)
        todo = sorted({w for w in wanted if w not in store})
        if not todo:
            return
        at = np.minimum(np.searchsorted(squares, _code(*np.array(todo).T)), max(len(squares) - 1, 0))
        listed = [(w, a) for w, a in zip(todo, at, strict=True) if len(squares) and squares[a] == _code(*w)]
        for w in set(todo) - {w for w, _a in listed}:
            store[w] = np.full((_SQUARE, _SQUARE), np.nan)
        if not listed:
            return
        sel = np.concatenate([tris[starts[a]:ends[a]] for _w, a in listed])
        grid = np.repeat(np.arange(len(listed)), [ends[a] - starts[a] for _w, a in listed])
        lo = np.array([w for w, _a in listed], dtype=np.int64) * _SQUARE * voxel
        heights = _height_map(self.points, self.tris[sel], (*self.side, self.up), lo[grid], voxel,
                              (_SQUARE, _SQUARE), grid, len(listed))
        for k, (w, _a) in enumerate(listed):
            store[w] = heights[k]

    def _square(self, at, voxel):
        """The heights of one square of the world's grid, *at* its index: NaN where the ground
        has no face. Worked out once."""
        store = self._grid(voxel)[4]
        if at not in store:
            self.fill([at], voxel)
        return store[at]

    def _samples(self, sel, voxel):
        """Points over the triangles *sel*, about solid.SAMPLES_PER_VOXEL per voxel edge, plus
        their corners: `(samples, the ground's normal at each)`. Drawn per triangle from its
        index, so a triangle gets the same points in any box, and a corner is one point, with
        the normal of all the faces round it: which of its faces' copies a search found first
        hung on the box. So a tile's edge is the same surface in the tiles on both sides of it."""
        a, b, c = (self.points[self.tris[sel, k]] for k in range(3))
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        step = voxel / solid.SAMPLES_PER_VOXEL
        per = np.maximum(1, np.ceil(area / (step * step) * 2.0)).astype(np.int64)
        at = np.repeat(np.arange(len(sel)), per)
        k = np.arange(len(at)) - np.repeat(np.cumsum(per) - per, per)
        r1, r2 = np.sqrt(_unit_hash(sel[at], k, 1)), _unit_hash(sel[at], k, 2)
        w = np.stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2], axis=1)
        samples = w[:, :1] * a[at] + w[:, 1:2] * b[at] + w[:, 2:] * c[at]
        if self._point_normals is None:
            around = np.zeros(self.points.shape)
            for k in range(3):
                np.add.at(around, self.tris[:, k], self.normals)
            self._point_normals = _unit(around)
        corners = np.unique(self.tris[sel])
        return (np.concatenate([samples, self.points[corners]]),
                np.concatenate([self.normals[sel][at], self._point_normals[corners]]))

    def squares(self, lo, hi, voxel) -> list:
        """The squares (index pairs) the ground's heights over a box are read from."""
        first = np.floor(lo[self.side] / voxel).astype(np.int64) // _SQUARE
        last = np.ceil(hi[self.side] / voxel).astype(np.int64) // _SQUARE
        return [(int(i), int(j)) for i in range(first[0], last[0] + 1) for j in range(first[1], last[1] + 1)]

    def heights(self, first, last, voxel) -> np.ndarray:
        """The ground's heights at the world grid's points *first* to *last* (index pairs across
        the up axis), NaN where it has no face: pieced from its squares."""
        out = np.empty(tuple(last - first + 1))
        for i in range(first[0] // _SQUARE, last[0] // _SQUARE + 1):
            for j in range(first[1] // _SQUARE, last[1] // _SQUARE + 1):
                corner = np.array([i, j]) * _SQUARE
                a, b = np.maximum(first, corner), np.minimum(last + 1, corner + _SQUARE)
                out[a[0] - first[0]:b[0] - first[0], a[1] - first[1]:b[1] - first[1]] = \
                    self._square((i, j), voxel)[a[0] - corner[0]:b[0] - corner[0], a[1] - corner[1]:b[1] - corner[1]]
        return out

    def patch(self, lo, hi, voxel, flat=None, reach=None):
        """`(distance, border)`, two functions of points in a box; `(None, None)` with no ground there.

        *border* is how far a point is from where the ground ends, seen from above, or None
        when it doesn't: the distance jumps there.

        Ground with no overhang there (a terrain) is a height map, read across its slope;
        other ground is measured to its nearest surface point, slower far from it. *flat*
        says which, for a box of a group whose other boxes must read the ground the same way;
        None decides from the box. Past *reach* from the ground, its distance is just that far.
        """
        if flat is None:
            flat = not self.steep(lo, hi, voxel)
        if flat:
            a, b = self.side
            # On the world's grid, and a point found on it the same way in any box: a tile's
            # edge is then the same surface in both tiles.
            first = np.floor(lo[self.side] / voxel).astype(np.int64)
            last = np.ceil(hi[self.side] / voxel).astype(np.int64)
            shape = tuple(last - first + 1)
            heights = self.heights(first, last, voxel)
            empty = np.isnan(heights)
            if empty.all():
                return None, None
            slope = _slope(heights, voxel)

            def distance(p):
                h, rise = _bilinear((heights, slope), p[:, [a, b]] / voxel - first)
                d = (p[:, self.up] - h) / rise
                return np.where(np.isnan(d), _FAR, d)

            if not empty.any():
                return distance, None
            away = (ndimage.distance_transform_edt(empty) + ndimage.distance_transform_edt(~empty)) * voxel

            def border(p):
                at = np.rint(p[:, [a, b]] / voxel).astype(np.int64) - first
                return away[tuple(np.clip(at, 0, np.array(shape) - 1).T)]

            return distance, border
        sel = self._over(lo, hi, voxel)
        if not len(sel):
            return None, None
        samples, normals = self._samples(sel, voxel)
        tree = cKDTree(samples)

        def distance(p):
            far, near = tree.query(p, workers=-1)
            d = np.einsum("ij,ij->i", p - samples[near], normals[near])
            # Far from the ground, its nearest point is one the box may not hold, and the
            # distance across that point's face can be anything up to how far it is: past
            # *reach*, how far it is. Then two boxes agree on every point they share.
            return d if reach is None else np.where(far < reach, d, np.copysign(far, d))

        return distance, None


def _bilinear(grids, at):
    """Each grid (2D, one shape) read at points *at* (N, 2) in grid steps, mixing its four
    nearest values (a NaN among them gives NaN); points off the grid read its edge."""
    shape = np.array(grids[0].shape)
    at = np.clip(at, 0.0, shape - 1)
    first = np.minimum(at.astype(np.int64), np.maximum(shape - 2, 0))
    t = at - first
    i = first[:, 0] * shape[1] + first[:, 1]
    di, dj = (shape[0] > 1) * shape[1], int(shape[1] > 1)
    u, v = t[:, 0], t[:, 1]
    out = []
    for grid in grids:
        flat = grid.reshape(-1)
        low = flat.take(i) * (1.0 - v) + flat.take(i + dj) * v
        high = flat.take(i + di) * (1.0 - v) + flat.take(i + di + dj) * v
        out.append(low * (1.0 - u) + high * u)
    return out


def _unit_hash(i, k, salt) -> np.ndarray:
    """A number in [0, 1) for each pair *i*, *k*: the same for the same pair, whatever else is
    drawn with it (splitmix64)."""
    x = (np.asarray(i, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
         ^ (np.asarray(k, dtype=np.uint64) * np.uint64(0xD1B54A32D192ED03) + np.uint64(salt)))
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _code(i, j):
    """A square's index pair as one number, in the order of the pairs."""
    return ((np.asarray(i, dtype=np.int64) + (1 << 31)) << 32) | (np.asarray(j, dtype=np.int64) + (1 << 31))


def _slope(heights, voxel) -> np.ndarray:
    """How much longer than flat a height map is, per point: its slope, as `sqrt(1 + gradient²)`.

    The gradient of a point with a hole next to it is read on its other side alone, and 0 at a
    hole: no point's slope depends on more than its neighbours, so any box round it agrees.
    """
    total = np.ones(heights.shape)
    for axis in range(2):
        ahead = np.full(heights.shape, np.nan)
        behind = np.full(heights.shape, np.nan)
        cut = [slice(None)] * 2
        cut[axis] = slice(None, -1)
        rest = [slice(None)] * 2
        rest[axis] = slice(1, None)
        ahead[tuple(cut)] = heights[tuple(rest)] - heights[tuple(cut)]
        behind[tuple(rest)] = ahead[tuple(cut)]
        g = np.where(np.isnan(ahead), behind, np.where(np.isnan(behind), ahead, 0.5 * (ahead + behind)))
        g = np.nan_to_num(g / voxel, nan=0.0)
        total += g * g
    return np.sqrt(total)


def _limit(voxel, blend, ground_blend) -> float:
    """How close a part must be to change the melted surface: past it, the soft union of the
    parts (and of them and the ground) is decided by something nearer."""
    return 1.25 * (blend + ground_blend) + 2.0 * voxel


def _tiles(members, parts, voxel, blend, ground_blend, up=None) -> list:
    """The tiles a group's surface can reach, and the parts that reach each: `[(tile, members)]`,
    a tile as its index on the world's grid of _TILE voxels, the parts in the group's order.
    Over a ground (*up* its up axis) a tile is a column, as deep as the group: its ground is read once.
    """
    limit = _limit(voxel, blend, ground_blend)
    span = _TILE * voxel
    found: dict[tuple, list] = {}
    for m in members:
        reach = parts[m].radius + limit / parts[m].slowest
        first = np.floor((parts[m].centre - reach) / span).astype(np.int64)
        last = np.floor((parts[m].centre + reach) / span).astype(np.int64)
        if up is not None:
            first[up] = last[up] = 0
        for tile in np.ndindex(*(last - first + 1)):
            found.setdefault(tuple(int(t) for t in first + tile), []).append(m)
    return sorted(found.items())


def _tile_box(members, parts, ground, voxel, limit, tile):
    """The box a tile's surface can be in, in voxels from the world's origin and in whole blocks,
    `(first, last)`; or None. Over a ground a tile is a column, unbounded up and down. Tile None
    is the whole group."""
    centres = np.array([parts[m].centre for m in members])
    reach = np.array([[parts[m].radius + limit / parts[m].slowest] for m in members])
    if tile is None:
        corner, end = np.full(3, -(1 << 40)), np.full(3, 1 << 40)
    else:
        corner = np.asarray(tile, dtype=np.int64) * _TILE
        end = corner + _TILE
        if ground is not None:
            corner[ground.up], end[ground.up] = -(1 << 40), 1 << 40
    first = np.maximum(np.floor((centres - reach).min(axis=0) / (voxel * _BLOCKS[0])).astype(np.int64) * _BLOCKS[0],
                       corner)
    last = np.minimum(np.ceil((centres + reach).max(axis=0) / voxel).astype(np.int64), end)
    return None if (last <= first).any() else (first, last)


def _flat(ground, members, parts, voxel, blend, ground_blend) -> bool:
    """Whether the ground under a group is a height map, with no wall or overhang: decided for
    the whole group, so its tiles read the ground one way and meet."""
    if ground is None:
        return True
    limit = _limit(voxel, blend, ground_blend)
    box = _tile_box(members, parts, ground, voxel, limit, None)
    return box is None or not ground.steep(box[0] * voxel - limit, box[1] * voxel + limit, voxel)


def _melt_tile(members, parts, sources, ground, voxel, blend, ground_blend, keep, tile, flat=None):
    """One tile of a group's surface (tile None: all of it), before the specks and the fillet
    are cut away (_assemble):
    `(points in voxels from the world's origin, triangles, union distance, ground distance)`,
    the distances at each point and None without a ground; or None.

    The tile's box is cut into blocks of 8 voxels a side. Each is measured at its centre, and
    the ones the surface can cross are cut into 4, then 2. Only the grid points of the last
    ones are worked out. A part is dropped from a block as soon as it can't change it there.
    Blocks and grid points are on the world's grid, so a tile's edge is the next one's.
    """
    sink = 0.5 * voxel  # the new surface's edge goes this far under the ground: no flicker
    bury = 1.25 * voxel if keep else 0.0  # and its other edge this far into the kept parts
    limit = _limit(voxel, blend, ground_blend)
    centres = np.array([parts[m].centre for m in members])
    reach = np.array([[parts[m].radius + limit / parts[m].slowest] for m in members])
    box = _tile_box(members, parts, ground, voxel, limit, tile)
    if box is None:
        return None
    g_lo, g_hi = box
    lo, hi = g_lo * voxel, g_hi * voxel
    patch, border = ground.patch(lo - limit, hi + limit, voxel, flat, limit) if ground is not None else (None, None)
    fastest = np.array([parts[m].fastest for m in members])

    def fields(p, reached):
        """`(each part's distance, the parts' union, the ground or None, the melted distance)`.

        Args:
            p: The points, (3, N).
            reached: Per part, the indices of the points it is measured at.
        """
        pd, each = np.full(p.shape[1], _FAR), []
        for m, sel in zip(members, reached, strict=True):
            d = parts[m].distance(p.take(sel, axis=1), sources[parts[m].source]) if len(sel) else np.zeros(0)
            pd[sel] = smin(pd.take(sel), d, blend)
            each.append(d)
        pd += bury
        gd = patch(p.T) + sink if patch is not None else None
        return each, pd, gd, pd if gd is None else smin(pd, gd, ground_blend)

    step = _BLOCKS[0] * voxel
    dims = -(-(g_hi - g_lo) // _BLOCKS[0])
    cells = np.indices(dims).reshape(3, -1).T
    first = np.clip(np.floor((centres - reach - lo) / step).astype(np.int64), 0, dims - 1)
    last = np.clip(np.floor((centres + reach - lo) / step).astype(np.int64), 0, dims - 1)
    reached = [np.ravel_multi_index(np.ix_(*[np.arange(f, e + 1) for f, e in zip(u, v, strict=True)]), dims).ravel()
               for u, v in zip(first, last, strict=True)]
    for size in _BLOCKS:
        # A distance changes by no more than the distance moved, so a block whose centre is
        # further than its corners from the surface holds none of it.
        half = _SLACK * 0.5 * np.sqrt(3.0) * size * voxel
        middle = lo + (cells + 0.5) * (size * voxel)
        each, pd, gd, f = fields(np.ascontiguousarray(middle.T), reached)
        most = half * fastest.max()
        need = np.abs(f) <= most
        if border is not None:
            need |= border(middle) <= half + 2.0 * voxel
        if gd is not None:
            # Past the fillet the surface is the ground itself, which the ground draws: skip it.
            need &= pd - most <= ground_blend + 4.0 * voxel
            if keep:
                need &= gd - most <= ground_blend + 4.0 * voxel
        if not need.any():
            return None
        place = np.cumsum(need) - 1
        reached = [place[sel[need[sel] & (d - half * fast < limit)
                             & (d - half * fast < pd[sel] + most + 1.25 * blend)]]
                   for sel, d, fast in zip(reached, each, fastest, strict=True)]
        cells = cells[need]
        if size != _BLOCKS[-1]:
            cells = (cells[:, None] * 2 + np.indices((2, 2, 2)).reshape(3, -1).T).reshape(-1, 3)
            reached = [(sel[:, None] * 8 + np.arange(8)).ravel() for sel in reached]

    # The grid points of the blocks left, each once however many blocks share it.
    # On a grid no bigger than they need: marching_cubes looks at every cell of it.
    size = _BLOCKS[-1]
    first = cells.min(axis=0)
    cells = cells - first
    origin = g_lo + first * size
    shape = tuple((cells.max(axis=0) + 1) * size + 1)
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    corner = (cells * size) @ strides
    nodes = corner[:, None] + np.indices((size + 1,) * 3).reshape(3, -1).T @ strides
    on = np.zeros(shape, dtype=bool)
    on.reshape(-1)[nodes] = True
    ids = np.flatnonzero(on)
    place = np.zeros(on.size, dtype=np.int32)
    place[ids] = np.arange(len(ids))
    at_nodes = []
    for sel in reached:
        mine = np.zeros(len(ids), dtype=bool)
        mine[place[nodes[sel]]] = True
        at_nodes.append(np.flatnonzero(mine))
    # Whole voxels from the world's origin, times the voxel: a point on a tile's edge is the
    # same number in both tiles.
    _each, pd, gd, f = fields((origin[:, None] + np.stack(np.unravel_index(ids, shape))) * voxel, at_nodes)
    if not f.min() < 0.0 < f.max():
        return None
    values = np.zeros(shape, dtype=np.float32)
    values.reshape(-1)[ids] = -f
    # marching_cubes asks the mask about a cube at its far corner.
    on[:] = False
    on.reshape(-1)[(corner[:, None] + (np.indices((size,) * 3).reshape(3, -1).T + 1) @ strides)] = True
    try:
        verts, faces, _n, _v = marching_cubes(values, 0.0, mask=on, allow_degenerate=False)
    except RuntimeError:  # no cube crosses the surface: inside on one block, outside on another
        return None
    del values, on
    if not len(faces):
        return None
    faces = np.ascontiguousarray(faces[:, ::-1], dtype=np.int32)
    verts = verts.astype(np.float64)
    if ground is None:
        return verts + origin, faces, None, None
    # A point is on the edge between two grid points: the distances there, mixed.
    a = np.floor(verts + 1e-3)
    b = np.ceil(verts - 1e-3)
    t = np.clip((verts - a).max(axis=1), 0.0, 1.0)
    a, b = place[a.astype(np.int64) @ strides], place[b.astype(np.int64) @ strides]
    # A tile the ground doesn't reach, of a group it does: far from it.
    near_ground = (np.full(len(verts), _FAR) if gd is None else gd[a] + (gd[b] - gd[a]) * t).astype(np.float32)
    return verts + origin, faces, (pd[a] + (pd[b] - pd[a]) * t).astype(np.float32), near_ground


def _assemble(pieces, voxel, ground_blend, keep):
    """A group's tiles as one surface: `(points, triangles, blend weight per point)` in the
    world, or None. The points two tiles share are welded, then the specks go and, with a
    ground, what is past the fillet: the ground draws that itself.
    With *keep* only the fillet is left: past it the surface is the parts, which draw themselves.
    """
    pieces = [p for p in pieces if p is not None]
    if not pieces:
        return None
    offsets = np.cumsum([0] + [len(p[0]) for p in pieces[:-1]])
    verts = np.concatenate([p[0] for p in pieces])
    faces = np.concatenate([p[1].astype(np.int64) + o for p, o in zip(pieces, offsets, strict=True)])
    near = None if pieces[0][2] is None else [np.concatenate([p[k] for p in pieces]).astype(np.float64)
                                              for k in (2, 3)]
    if len(pieces) > 1:
        # A point on a tile's face is in both tiles: one of them is kept. Each tile placed it
        # from its own corner in float32, so the two can be a hair apart: welded by distance.
        edge = np.flatnonzero((np.abs(verts - np.round(verts / _TILE) * _TILE) < 1e-6).any(axis=1))
        pairs = cKDTree(verts[edge]).query_pairs(1e-3, output_type="ndarray")
        _n, label = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                                    shape=(len(edge), len(edge))), directed=False)
        keep_one = np.full(label.max() + 1 if len(label) else 0, len(edge))
        np.minimum.at(keep_one, label, np.arange(len(edge)))
        remap = np.arange(len(verts))
        remap[edge] = edge[keep_one[label]]
        faces = remap[faces]
        # Two corners of a triangle welded into one: a grid point right on the surface.
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        used, faces = np.unique(faces, return_inverse=True)
        faces = faces.reshape(-1, 3)
        verts = verts[used]
        near = None if near is None else [a[used] for a in near]
    # From the group's corner, as before tiles: a cut piece's sign is read about it.
    base = np.floor(verts.min(axis=0))
    verts, faces, _dropped, near = solid.drop_specks(verts - base, faces, also=near or [])
    near = near or None
    verts = (verts + base) * voxel
    if near is None:
        return verts, faces, np.ones(len(verts))
    pd, gd = near
    # Past the fillet the surface is the ground itself, sunk: the ground draws it.
    faces = faces[(pd[faces] <= ground_blend + 2.0 * voxel).any(axis=1)]
    if keep:
        faces = faces[(gd[faces] <= ground_blend + 2.0 * voxel).any(axis=1)]
    if not len(faces):
        return None
    weight = np.clip(0.5 + 0.5 * (gd - pd) / max(ground_blend, 1e-9), 0.0, 1.0)
    used, faces = np.unique(faces, return_inverse=True)
    return verts[used], faces.reshape(-1, 3), weight[used]


def _melt_group(members, parts, sources, ground, voxel, blend, ground_blend, keep=False, melted=None):
    """One group's surface: `(points, triangles, blend weight per point)` in the world, or None.
    With *keep* only the fillet: past it the surface is the parts, which draw themselves.

    Melted in one box, or with *melted* (`{tile: piece}`) tile by tile, those tiles taken as they are.
    """
    flat = _flat(ground, members, parts, voxel, blend, ground_blend)
    if not melted:
        return _assemble([_melt_tile(members, parts, sources, ground, voxel, blend, ground_blend, keep, None, flat)],
                         voxel, ground_blend, keep)
    pieces = [melted[tile] if tile in melted
              else _melt_tile(mine, parts, sources, ground, voxel, blend, ground_blend, keep, tile, flat)
              for tile, mine in _tiles(members, parts, voxel, blend, ground_blend,
                                       ground.up if ground is not None else None)]
    return _assemble(pieces, voxel, ground_blend, keep)


class _Shapes:
    """Shapes read off the stage, kept between cooks while their meshes are the same.

    A shape is meshes in one space; its signature is each mesh's place in that space and a
    checksum of its arrays (surface_samples.checksum: an unchanged array is known by its
    address), so a cook that moved no rock reads none of them again.
    """

    def __init__(self, memo: dict):
        self.last, self.kept = memo.get("shapes", {}), {}
        self.last_arrays, self.arrays = memo.get("shape_arrays", {}), {}
        memo["shapes"], memo["shape_arrays"] = self.kept, self.arrays

    def read(self, meshes):
        """`(geometry, key)` of meshes `[(UsdGeom.Mesh, to_space)]`, or `(None, "")`."""
        sig = tuple((str(m.GetPath()), space.tobytes(), m.GetOrientationAttr().Get(), *[
            surface_samples.checksum(attr.Get(), self.last_arrays, self.arrays)
            for attr in (m.GetPointsAttr(), m.GetFaceVertexCountsAttr(), m.GetFaceVertexIndicesAttr())])
            for m, space in meshes)
        hit = self.kept.get(sig) or self.last.get(sig)
        if hit is None:
            geometry = _soup([_triangles(m, space) for m, space in meshes])
            hit = (geometry, _digest(*geometry) if geometry is not None else "")
        self.kept[sig] = hit
        return hit


def _gather(upstream, paths, notes, memo):
    """`(shapes, names, parts)`: each shape's `(points, tris)` in its own space and the prim it
    came from, and the parts that place them -- every mesh under *paths*, and every instance of
    every PointInstancer."""
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    shapes, names, index, parts = [], [], {}, []
    reader = _Shapes(memo)

    def shape_for(meshes, path):
        geometry, key = reader.read(meshes)
        if geometry is None:
            return -1
        if key not in index:
            index[key] = len(shapes)
            shapes.append(geometry)
            names.append(str(path))
        return index[key]

    for path in paths:
        root = upstream.GetPrimAtPath(path)
        if not root:
            notes.append(f"{path} not found")
            continue
        it = iter(Usd.PrimRange(root))
        for prim in it:
            if prim.IsA(UsdGeom.PointInstancer):
                it.PruneChildren()
                parts += _instancer_parts(UsdGeom.PointInstancer(prim), xcache, shape_for)
            elif prim.IsA(UsdGeom.Mesh) and _drawn(prim):
                s = shape_for([(UsdGeom.Mesh(prim), np.eye(4))], prim.GetPath())
                if s >= 0:
                    matrix = np.asarray(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
                    parts.append(_Part(s, matrix, str(prim.GetPath())))
    return shapes, names, parts


def _source_name(proto) -> str:
    """What a prototype is a copy of: a scatter makes its own, named proto_0 and on."""
    return next((s.path.name for s in proto.GetPrimStack() if s.path.name and s.path.name != proto.GetName()),
                str(proto.GetPath()))


def _instancer_parts(instancer, xcache, shape_for):
    """A part for each drawn instance of a PointInstancer whose prototype has meshes."""
    proto_paths = instancer.GetPrototypesRel().GetForwardedTargets()
    proto_indices = instancer.GetProtoIndicesAttr().Get()
    if not proto_paths or not proto_indices:
        return []
    stage = instancer.GetPrim().GetStage()
    protos = []
    for proto_path in proto_paths:
        proto = stage.GetPrimAtPath(proto_path)
        if not proto:
            protos.append(-1)
            continue
        meshes = []
        for prim in Usd.PrimRange(proto, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputePurpose() in (
                    UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                rel, _reset = xcache.ComputeRelativeTransform(prim, proto)
                meshes.append((UsdGeom.Mesh(prim), np.asarray(rel, dtype=np.float64)))
        protos.append(shape_for(meshes, _source_name(proto)))
    time = Usd.TimeCode.Default()
    xforms = instancer.ComputeInstanceTransformsAtTime(time, time, UsdGeom.PointInstancer.IncludeProtoXform,
                                                       UsdGeom.PointInstancer.IgnoreMask)
    mask = instancer.ComputeMaskAtTime(time)
    hidden = set(instancer.GetInvisibleIdsAttr().Get(time) or ())
    ids = instancer.GetIdsAttr().Get(time)
    world = np.asarray(xcache.GetLocalToWorldTransform(instancer.GetPrim()), dtype=np.float64)
    path = str(instancer.GetPath())
    parts = []
    for i, (p, xf) in enumerate(zip(proto_indices, xforms, strict=False)):
        if not 0 <= p < len(protos) or protos[p] < 0 or (mask and not mask[i]):
            continue
        if hidden and (ids[i] if ids is not None and i < len(ids) else i) in hidden:
            continue
        parts.append(_Part(protos[p], np.asarray(xf, dtype=np.float64) @ world, f"{path}[{i}]", path, i))
    return parts


def _stepped(value: float, ratio: float, rounding) -> float:
    """*value* moved to a power of *ratio*, so what is built for it outlives a small change."""
    return float(ratio ** rounding(np.log(value) / np.log(ratio) - 1e-9)) if value > 0.0 else 0.0


def _sources(shapes, names, parts, resolution, room, memo, notes):
    """Each shape's distance grid (None when it has no solid), with *room* world units round it
    at the smallest scale it is placed at; and what to keep of this cook for the next one's
    *memo*. Why a shape can't be read goes in *notes*."""
    smallest = np.full(len(shapes), np.inf)
    for p in parts:
        smallest[p.source] = min(smallest[p.source], p.scale)
    out, kept = [], {}
    for s, (points, tris) in enumerate(shapes):
        local_room = room / max(smallest[s], 1e-9) if np.isfinite(smallest[s]) else 0.0
        # In steps, so a drag of a blend or of the scatter's scales seldom builds a grid anew.
        local_room = _stepped(local_room, 1.5, np.ceil)
        shape = _digest(points, tris)
        key = _digest(shape, int(resolution), round(local_room, 6))
        # Why a shape can't be read is kept too, and for any resolution: it took seconds to find out.
        why, src = memo.get(shape), memo.get(key)
        if src is None and why is None:
            try:
                src = _build_source(points, tris, resolution, local_room)
            except solid.NotSolidError as e:
                why = str(e)
        if why is not None:
            kept[shape] = why
            notes.append(f"can't melt {names[s]}: {why}")
        elif src is not None:
            src.key, kept[key] = key, src
        out.append(src)
    return out, kept


def _feet(shapes, parts, resolution, ground, ground_blend, memo):
    """Each shape's distance grid round its foot, for Keep Parts, and what to keep for the next
    cook (as _sources): read as high as the ground's fillet reaches on any part of that shape."""
    out, kept = [], {}
    for s, (points, tris) in enumerate(shapes):
        mine = [p for p in parts if p.source == s]
        shape = _digest("pieces", points, tris)
        pieces = memo.get(shape) or solid.mesh_pieces(points, tris)[:3]
        if not mine or not len(pieces[0]):
            out.append(None)
            continue
        kept[shape] = pieces
        # The shape's own up: the axis nearest the world's, read back through its placement.
        world_up = np.eye(3)[ground.up]
        axis = np.mean([world_up @ p.inv / np.linalg.norm(world_up @ p.inv) for p in mine], axis=0)
        up = int(np.argmax(np.abs(axis)))
        if axis[up] < 0.0:  # upside down: read it mirrored would be wrong, so leave it alone
            out.append(None)
            continue
        height = points[:, up]
        bottom = float(height.min())
        foot = points[height <= bottom + 0.05 * max(float(np.ptp(height)), 1e-9)]
        middle, radius = foot.mean(axis=0), float(np.linalg.norm(foot - foot.mean(axis=0), axis=1).max())
        at = np.array([middle @ p.matrix[:3, :3] + p.matrix[3, :3] for p in mine])
        scale = np.array([p.scale for p in mine])
        rise = (ground.top(at, radius * scale.max()) - at[:, ground.up] + 1.25 * ground_blend) / scale
        # In steps, as _sources: a drag of the blend seldom builds a foot anew.
        top = middle[up] + _stepped(max(float(rise.max()), 1e-6), 1.25, np.ceil)
        room = _stepped(1.25 * ground_blend / max(float(scale.min()), 1e-9), 1.5, np.ceil)
        key = _digest(shape, "foot", int(resolution), up, round(top, 6), round(room, 6))
        src = memo.get(key) or _build_foot(points, tris, pieces, up, top, resolution, room)
        if src is not None:
            src.key, kept[key] = key, src
        out.append(src)
    return out, kept


def _material_of(prim) -> Sdf.Path | None:
    """The material bound to a prim or to the nearest of its parents, as a path.

    Read off the binding, not with ComputeBoundMaterial: the stage a cook reads holds only
    the prims Melt names, so the material prim is not on it, and that finds nothing.
    """
    while prim and not prim.IsPseudoRoot():
        rel = UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel()
        targets = rel.GetTargets() if rel else []
        if targets:
            return targets[0]
        prim = prim.GetParent()
    return None


def _ground(upstream, path, notes, memo):
    """`(the Ground, its first mesh)`, or `(None, None)`. The last cook's Ground while its meshes,
    their places and the up axis are the same: building one for a big terrain cost a third of
    a cook that changed nothing.

    Args:
        upstream: The stage the cook reads.
        path: Ground, as typed.
        notes: What went wrong, for the readout.
        memo: The node's memo; its "ground" is `(signature, Ground, arrays signed)`.
    """
    if not path:
        return None, None
    root = upstream.GetPrimAtPath(path)
    if not root:
        notes.append(f"ground {path} not found")
        return None, None
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meshes = [(prim, np.asarray(xcache.GetLocalToWorldTransform(prim), dtype=np.float64))
              for prim in Usd.PrimRange(root) if prim.IsA(UsdGeom.Mesh) and _drawn(prim)]
    up_axis = UsdGeom.GetStageUpAxis(upstream)
    last_sig, last, last_arrays = memo.get("ground", (None, None, {}))
    signed: dict = {}
    sig = [up_axis]
    for prim, world in meshes:
        mesh = UsdGeom.Mesh(prim)
        sig.append((str(prim.GetPath()), world.tobytes(), mesh.GetOrientationAttr().Get(), *[
            surface_samples.checksum(attr.Get(), last_arrays, signed)
            for attr in (mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr())]))
    first = meshes[0][0] if meshes else None
    if last is not None and sig == last_sig:
        memo["ground"] = (sig, last, signed)
        return last, first
    geometry = _soup([_triangles(UsdGeom.Mesh(prim), world) for prim, world in meshes])
    if geometry is None:
        memo.pop("ground", None)
        notes.append("the ground has no faces")
        return None, None
    up = np.array([0.0, 0.0, 1.0]) if up_axis == UsdGeom.Tokens.z else np.array([0.0, 1.0, 0.0])
    ground = _Ground(*geometry, up)
    memo["ground"] = (sig, ground, signed)
    return ground, first


def _groups(parts, blend, ground_blend, ground, lone):
    """The groups of parts to melt together, each a list of part indices."""
    centres = np.array([p.centre for p in parts])
    radii = np.array([p.radius for p in parts])
    n = len(parts)
    pairs = cKDTree(centres).query_pairs(2.0 * radii.max() + blend, output_type="ndarray")
    if len(pairs):
        gap = np.linalg.norm(centres[pairs[:, 0]] - centres[pairs[:, 1]], axis=1)
        pairs = pairs[gap < radii[pairs[:, 0]] + radii[pairs[:, 1]] + blend]
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    touching = ground.near(centres, radii + ground_blend) if ground is not None and lone else np.zeros(n, bool)
    groups = [[] for _ in range(count)]
    for i, g in enumerate(label):
        groups[g].append(i)
    return [g for g in groups if len(g) > 1 or touching[g[0]]]


def _drop_instances(stage, upstream, path, gone):
    """Take the instances in *gone* out of the PointInstancer at *path*, in this layer."""
    src = UsdGeom.PointInstancer(upstream.GetPrimAtPath(path))
    n = len(src.GetProtoIndicesAttr().Get() or ())
    keep = np.ones(n, dtype=bool)
    keep[sorted(gone)] = False
    out = stage.OverridePrim(path)
    for name in _PER_INSTANCE:
        attr = src.GetPrim().GetAttribute(name)
        value = attr.Get() if attr and attr.HasValue() else None
        if value is not None and len(value) == n:
            out.CreateAttribute(name, attr.GetTypeName()).Set(type(value)([v for v, k in zip(value, keep, strict=True)
                                                                           if k]))
    if not src.GetIdsAttr().HasValue():
        # Without ids, these name instances by their place, which moves.
        new_place = np.cumsum(keep) - 1
        for name in ("invisibleIds", "inactiveIds"):
            attr = src.GetPrim().GetAttribute(name)
            if attr and attr.HasValue():
                left = [int(new_place[i]) for i in attr.Get() if 0 <= i < n and keep[i]]
                out.CreateAttribute(name, attr.GetTypeName()).Set(Vt.Int64Array(left))
    for pv in UsdGeom.PrimvarsAPI(src.GetPrim()).GetPrimvarsWithValues():
        if pv.GetInterpolation() not in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
            continue
        target = UsdGeom.PrimvarsAPI(out).CreatePrimvar(pv.GetPrimvarName(), pv.GetTypeName())
        if pv.IsIndexed():
            indices = pv.GetIndices()
            if len(indices) == n:
                target.SetIndices(Vt.IntArray([v for v, k in zip(indices, keep, strict=True) if k]))
            continue
        value, size = pv.Get(), max(pv.GetElementSize(), 1)
        if value is not None and len(value) == n * size:
            target.Set(type(value)([v for j, v in enumerate(value) if keep[j // size]]))


def _report(node, text: str) -> None:
    if (readout := node.get_param("readout")) is not None and readout.value != text:
        readout.value = text


def execute(node) -> None:
    stage = node.get_stage()
    layer = node.get_edit_context()
    if stage is None or layer is None:
        return
    if not _HAS_DEPS:
        _report(node, "needs scipy and scikit-image -- pip install scipy scikit-image")
        return
    is_f, is_i, is_s, is_b = (chunk.is_param_t(t) for t in (float, int, str, bool))
    paths = [p.strip() for p in node.get_param("prim_path", is_s).value.split(",") if p.strip()]
    if not paths:
        _report(node, "set the parts")
        return
    ground_path = node.get_param("ground", is_s).value.strip()
    out_path = node.get_param("output", is_s).value.strip()
    blend = max(0.0, node.get_param("blend", is_f).value)
    ground_blend = max(0.0, node.get_param("ground_blend", is_f).value)
    resolution = node.get_param("resolution", is_i).value
    draft = node.get_param("draft", is_b).value
    if draft:
        # Half the voxels across: an eighth of the grid, about a fifth of the time.
        resolution = max(int(resolution) // 2, 8)
    lone = node.get_param("lone", is_b).value
    keep = node.get_param("keep", is_b).value
    primvar = node.get_param("primvar", is_s).value.strip()

    scene = node.get_scene()
    upstream = chunk_stage.get_upstream_stage(stage, scene, node) if scene is not None else stage
    memo = _MEMO.setdefault(node.get_layer_identifier(), {})
    # Draft and final melts are kept apart: turning Draft off finds the final meshes as they
    # were, and melts again only the tiles whose parts moved meanwhile.
    kept = memo.setdefault("draft" if draft else "final", {"sources": {}, "groups": {}, "rough": {}})
    notes = []
    ground, ground_prim = _ground(upstream, ground_path, notes, memo)
    room = max(blend, ground_blend)
    shapes, names, parts = _gather(upstream, paths, notes, memo)
    if not keep:
        sources, kept["sources"] = _sources(shapes, names, parts, resolution, room, kept["sources"], notes)
    elif ground is not None:
        sources, kept["sources"] = _feet(shapes, parts, resolution, ground, ground_blend, kept["sources"])
    else:
        _report(node, "; ".join(["Keep Parts raises the ground round the parts: set the Ground", *notes[:2]]))
        return
    parts = [p for p in parts if sources[p.source] is not None]
    if not parts:
        _report(node, "; ".join(["nothing to melt", *notes[:2]]))
        return
    for p in parts:
        p.place(sources[p.source])
    sizes = np.array([sources[p.source].voxel * max(int(resolution), 8) * p.scale for p in parts])
    # The typical size in steps of a tenth: a rock more or less leaves the other groups as they were.
    voxel = _stepped(float(np.median(sizes)), 1.1, np.round) / max(int(resolution), 8)
    groups = _groups(parts, blend, ground_blend, ground, lone)

    ground_key = ground.key if ground is not None else ""

    def placed(members):
        return [(sources[parts[m].source].key, parts[m].matrix.tobytes()) for m in members]

    keys = [_digest(voxel, blend, ground_blend, keep, ground_key, *placed(members)) for members in groups]
    # While something is dragged, the groups it changes are rough, and only they: twice the
    # voxel for a few rocks, three times when most of the scatter moves.
    preview = chunk.preview_cook(node)
    moved = sum(len(members) for key, members in zip(keys, groups, strict=True) if key not in kept["groups"])
    rough = 3.0 if moved > 0.5 * len(parts) else 2.0

    # What each group takes: its result from before, or a melt at this voxel. A group melts
    # tile by tile, and a tile none of whose parts moved is the one from before.
    known = {**kept.get("tiles", {}), **kept.get("rough_tiles", {})}
    up = ground.up if ground is not None else None
    layout, jobs, want = {}, {}, []
    for key, members in zip(keys, groups, strict=True):
        if key in kept["groups"] or (preview and key in kept["rough"]):
            want.append(None)
            continue
        size = rough * voxel if preview else voxel
        want.append(size)
        flat = _flat(ground, members, parts, size, blend, ground_blend)
        layout[key] = []
        for tile, mine in _tiles(members, parts, size, blend, ground_blend, up):
            # A tile all the group's parts reach changes with any of them: not worth keeping.
            tile_key = (_digest(size, blend, ground_blend, keep, ground_key, flat, tile, *placed(mine))
                        if len(mine) < len(members) else None)
            layout[key].append((tile, tile_key))
            if tile_key not in known:
                jobs[tile_key or (key, tile)] = (mine, size, tile, flat)

    # The ground's heights the melts read, worked out first in a few big batches: one by one,
    # on the threads, they took longer than the melts.
    wanted: dict[float, set] = {}
    for mine, size, tile, flat in jobs.values() if ground is not None else ():
        limit = _limit(size, blend, ground_blend)
        if flat and (box := _tile_box(mine, parts, ground, size, limit, tile)) is not None:
            wanted.setdefault(size, set()).update(ground.squares(box[0] * size - limit, box[1] * size + limit, size))
    batches = [(size, batch) for size, all_of in wanted.items()
               for batch in np.array_split(np.array(sorted(all_of)), min(len(all_of), 2 * _WORKERS))]

    def fill(batch):
        size, squares = batch
        ground.fill([(int(i), int(j)) for i, j in squares], size)

    def melt(job):
        mine, size, tile, flat = jobs[job]
        return job, _melt_tile(mine, parts, sources, ground, size, blend, ground_blend, keep, tile, flat)

    def assemble(n):
        key, size = keys[n], want[n]
        if size is None:
            return key, kept["groups"].get(key, kept["rough"].get(key))
        result = _assemble([known[tile_key or (key, tile)] for tile, tile_key in layout[key]], size, ground_blend,
                           keep)
        return key, None if result is None else (*result, solid.vertex_normals(*result[:2]))

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        list(pool.map(fill, batches))
        # Most parts first, so the threads finish together.
        known.update(pool.map(melt, sorted(jobs, key=lambda k: -len(jobs[k][0]))))
        order = sorted(range(len(groups)), key=lambda n: -len(groups[n]))
        assembled = dict(zip(order, pool.map(assemble, order), strict=True))
    results = [assembled[n] for n in range(len(groups))]
    # Keep only what this cook used, and through a drag the full groups and tiles from before
    # it: the release melts again only what the drag changed.
    layout = {key: layout.get(key, kept.get("layout", {}).get(key, [])) for key in keys}
    if preview:
        kept["rough"] = {k: r for k, r in results if k not in kept["groups"]}
        kept["rough_tiles"] = {t: known[t] for k in kept["rough"] for _tile, t in layout[k] if t in known and t}
    else:
        kept["groups"], kept["rough"] = dict(results), {}
        kept["tiles"] = {t: known[t] for k in keys for _tile, t in layout[k] if t in known and t}
        kept["rough_tiles"] = {}
    kept["layout"] = layout

    if not out_path:
        out_path = str(Sdf.Path(parts[0].label.split("[")[0]).GetParentPath().AppendChild("melted"))
    with Usd.EditContext(stage, chunk_utils.edit_target(stage, layer)):
        root = UsdGeom.Xform.Define(stage, out_path)
        parent_world = np.asarray(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(
            root.GetPrim()), dtype=np.float64)
        to_local = np.linalg.inv(parent_world)
        triangles, melted, dropped = 0, 0, {}
        # A group's arrays as USD takes them, kept with the result they came from (which keeps
        # its id) for as long as the next cook uses it: converting six million triangles again
        # cost a cook that changed nothing a fifth of its time.
        place = to_local.tobytes()
        last_vt, kept["vt"] = kept.get("vt", {}), {}
        for n, (members, (_key, result)) in enumerate(zip(groups, results, strict=True)):
            if result is None:
                continue
            verts, faces, weight, normals = result
            arrays = last_vt.get((id(result), place))
            if arrays is None:
                local = verts @ to_local[:3, :3] + to_local[3, :3]
                vt = Vt.Vec3fArray.FromNumpy(local.astype(np.float32))
                arrays = (result, vt, Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)),
                          Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)),
                          UsdGeom.PointBased.ComputeExtent(vt),
                          Vt.Vec3fArray.FromNumpy(_unit(normals @ parent_world[:3, :3].T).astype(np.float32)),
                          Vt.FloatArray.FromNumpy(weight.astype(np.float32)))
            kept["vt"][(id(result), place)] = arrays
            _result, vt, counts, indices, extent, normals_vt, weight_vt = arrays
            mesh = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild(f"melt_{n:03d}"))
            mesh.CreatePointsAttr(vt)
            mesh.CreateFaceVertexCountsAttr(counts)
            mesh.CreateFaceVertexIndicesAttr(indices)
            mesh.CreateExtentAttr(extent)
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateNormalsAttr(normals_vt)
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            if primvar:
                UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
                    primvar, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(weight_vt)
            # Which parts went in, so a tool can find them from a click on the melted mesh.
            mesh.GetPrim().CreateAttribute("melt:parts", Sdf.ValueTypeNames.StringArray, custom=True).Set(
                [parts[m].label for m in members])
            triangles += len(faces)
            melted += len(members)
            for m in members if not keep else ():
                if parts[m].instancer:
                    dropped.setdefault(parts[m].instancer, set()).add(parts[m].index)
                else:
                    UsdGeom.Imageable(stage.OverridePrim(parts[m].label)).CreateVisibilityAttr().Set(
                        UsdGeom.Tokens.invisible)
        for instancer, gone in dropped.items():
            _drop_instances(stage, upstream, instancer, gone)
        material = _material_of(ground_prim)
        if material is not None:
            UsdShade.MaterialBindingAPI.Apply(root.GetPrim())
            root.GetPrim().CreateRelationship(UsdShade.Tokens.materialBinding, False).SetTargets([material])

    meshes = sum(r is not None for _k, r in results)
    done = "kept, the ground raised round them in" if keep else "melted into"
    text = (f"{melted} of {len(parts)} parts {done} {meshes} mesh{'es' if meshes != 1 else ''}, "
            f"{triangles:,} triangles; voxel {voxel:.3g}{' (draft)' if draft else ''}")
    _report(node, "; ".join([text, *notes[:2]]))


def main() -> chunk.Chunk:
    chunk_api = chunk.Chunk("Melt")
    flags = chunk.ChunkFlags.ParamFlags
    labeled = flags.LABELED
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Parts", flags=labeled | flags.PRIM_SELECTION,
                       tooltip="What to melt: scatters (PointInstancers) of solid things such as rocks, and\n"
                               "meshes, or prims with them under. Each instance and each mesh is one part.\n"
                               "Comma-separate several."),
        chunk.LineEdit("ground", "Ground", flags=labeled | flags.PRIM_SELECTION,
                       tooltip="The ground the parts melt into, with a fillet. It is not changed: the melted\n"
                               "mesh covers the fillet. Empty: parts only melt into each other."),
        chunk.LineEdit("output", "Output", flags=labeled | flags.PRIM_PATHS,
                       tooltip="Where the melted meshes go, one per group of parts that touch.\n"
                               "Empty: 'melted' beside the first part."),
        chunk.Slider("blend", "Blend", default_value=0.2, min_value=0.0, max_value=5.0, flags=labeled,
                     tooltip="How far apart, in scene units, two parts start to melt together, and how wide\n"
                             "the fillet between them is. 0: a plain union, a hard crease."),
        chunk.Slider("ground_blend", "Ground Blend", default_value=0.3, min_value=0.0, max_value=5.0,
                     flags=labeled,
                     tooltip="How wide the fillet into the Ground is, in scene units. 0: a hard line."),
        chunk.Slider("resolution", "Resolution", default_value=32, min_value=8, max_value=256, is_int=True,
                     flags=labeled,
                     tooltip="Voxels across a typical part: the detail the melted surface keeps. Doubling\n"
                             "it is about four times the triangles and two to four times the time."),
        chunk.Checkbox("draft", "Draft", default_value=False,
                       tooltip="Melt at half the Resolution: several times faster, with softer detail, for\n"
                               "laying the scene out. Turn it off for the final meshes."),
        chunk.Checkbox("lone", "Lone Parts", default_value=True,
                       tooltip="Melt a part that touches no other part into the Ground too. Off: it stays\n"
                               "as it was, an instance stays an instance."),
        chunk.Checkbox("keep", "Keep Parts", default_value=False,
                       tooltip="Leave the parts as they are and only raise the ground round them, over Ground\n"
                               "Blend: for things with a look of their own, such as trees and scanned rocks.\n"
                               "Only the foot of each part is read, so a tree's leaves don't matter.\n"
                               "Resolution is then across the foot."),
        chunk.LineEdit("primvar", "Blend Primvar", default_value="melt", flags=labeled,
                       tooltip="A float primvar on the melted meshes: 1 on the parts, 0 where they reach\n"
                               "the Ground, in between across the fillet. Mix rock into ground by it.\n"
                               "Empty: none."),
        chunk.Label("readout", "nothing melted yet", default_value="nothing melted yet"),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="merge",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2", "scikit-image>=0.22,<1"],
        description=(
            "Melts rocks into each other and into the ground: soft fillets where solid things meet.\n"
            "\n"
            "Point Parts [prim_path] at a scatter of rocks (or at meshes) and Ground [ground] at\n"
            "the terrain. Each part becomes a signed distance field; parts closer than Blend\n"
            "[blend] melt together with a smooth minimum, and into the ground over Ground Blend\n"
            "[ground_blend]. The rocks keep their shape, down to the detail Resolution\n"
            "[resolution] holds (voxels across a typical part); Draft [draft] melts at half of it,\n"
            "several times faster, while you lay the scene out. Each group of touching parts\n"
            "becomes one mesh under Output [output], and its parts leave the scene (an instance\n"
            "is dropped from its PointInstancer, a mesh is hidden). The ground is not changed;\n"
            "the new mesh's edge sinks just under it, and the ground's material is bound to it.\n"
            "Blend Primvar [primvar] is 1 on the rock and 0 on the ground, for a material to mix\n"
            "by. Melted meshes have no UVs: shade them by position (triplanar, Terrain\n"
            "Material). Lone Parts [lone] off leaves a rock that touches nothing alone.\n"
            "Keep Parts [keep] is for trees and scanned rocks: they stay as they are, with their\n"
            "own materials, and only the ground rises round the foot of each."
        ),
    )
