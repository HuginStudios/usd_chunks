"""Solid helpers for Rock and Melt: a mesh as a signed distance on a voxel grid.

Inside is where the mesh winds round a point (its winding number), so pieces that overlap make
one solid, a piece wound inward or a small gap reads right, and a hollow stays hollow. An open
mesh has no inside: it reads as a sheet.

Not a chunk: chunks load it from beside them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from scipy import fft, ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    HAS_SCIPY = True
except ImportError:  # pragma: no cover - only on a machine without the wheels
    fft = ndimage = cKDTree = coo_matrix = connected_components = None
    HAS_SCIPY = False

#: Surface samples per voxel edge: two keeps every voxel the surface passes through occupied,
#: so the fill can tell inside from out.
SAMPLES_PER_VOXEL = 2.0
#: Voxels past the push kept exact, and empty voxels round the grid's edge.
BAND = 3
#: Pieces of a new surface with fewer points than this are specks left by the voxels, dropped.
SPECK = 64
#: The most inside-or-outside tests (loose pieces times triangles) to turn pieces the right way
#: round: about 20 seconds. A tree's needles ask for a thousand times more, and 273 GB.
MAX_TESTS = 100_000_000


class NotSolidError(ValueError):
    """A mesh of so many loose pieces that it can't be read as a solid: leaves, needles, hair."""


def weld(points: np.ndarray, tol: float) -> np.ndarray:
    """Each point's weld id: points within *tol* of one another share one."""
    n = len(points)
    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray") if n else np.zeros((0, 2), np.int64)
    if not len(pairs):
        return np.arange(n)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def mesh_pieces(points: np.ndarray, tris: np.ndarray):
    """The mesh's triangles that have an area, cut into the pieces they connect into.

    Returns `(kept, piece, count, closed)`: the kept triangles' indices into *tris*, each one's
    piece, how many pieces, and whether every edge is used an even number of times once points
    at the same place are welded (closed: a seam split for UVs, or two cubes meeting at an
    edge, still are).
    """
    size = float(np.ptp(points, axis=0).max()) if len(points) else 0.0
    w = weld(points, max(size * 1e-6, 1e-12))[tris]
    kept = np.nonzero((w[:, 0] != w[:, 1]) & (w[:, 1] != w[:, 2]) & (w[:, 0] != w[:, 2]))[0]
    w = w[kept]
    if not len(w):
        return kept, np.zeros(0, np.int64), 0, False
    edges = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    closed = bool((counts % 2 == 0).all())
    # Pieces: triangles joined through the points they share.
    n = int(w.max()) + 1
    graph = coo_matrix((np.ones(len(w) * 2), (np.r_[w[:, 0], w[:, 1]], np.r_[w[:, 1], w[:, 2]])), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    used, piece = np.unique(label[w[:, 0]], return_inverse=True)
    return kept, piece.reshape(-1), len(used), closed


def winding_numbers(queries: np.ndarray, points: np.ndarray, tris: np.ndarray, piece=None, count=1):
    """How many times the triangles wind round each query point, `(Q, count)`: per piece when
    *piece* gives each triangle's, summed otherwise.

    About 1 inside a closed surface facing out, -1 inside one facing in, 0 outside; a small gap
    or an overlap only nudges it. The solid angle each triangle spans (Van Oosterom and
    Strackee), over 4 pi.
    """
    out = np.zeros((len(queries), count))
    if not len(queries) or not len(tris):
        return out
    a0, b0, c0 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    order = None
    if piece is not None:
        order = np.argsort(piece, kind="stable")
        a0, b0, c0, sorted_piece = a0[order], b0[order], c0[order], piece[order]
        starts = np.searchsorted(sorted_piece, np.arange(count))
        present = np.unique(sorted_piece)
    step = max(1, int(1_000_000 // len(tris)))
    for s in range(0, len(queries), step):
        q = queries[s:s + step, None, :]
        a, b, c = a0[None] - q, b0[None] - q, c0[None] - q
        la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
        det = np.einsum("qti,qti->qt", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("qti,qti->qt", a, b) * lc + np.einsum("qti,qti->qt", a, c) * lb
               + np.einsum("qti,qti->qt", b, c) * la)
        each = np.arctan2(det, den) / (2.0 * np.pi)
        if piece is None:
            out[s:s + step, 0] = each.sum(axis=1)
        else:
            sums = np.add.reduceat(each, starts[present], axis=1)
            out[s:s + step][:, present] = sums
    return out


def oriented_normals(points, tris, face_n, piece, count, sign=1.0):
    """*face_n* with each piece turned to face out of the solid.

    A piece wound inward, or mirrored, is turned by its own signed volume -- unless another
    piece winds round it: then it is a hollow's wall, whose normals rightly face into the hollow.
    """
    if not count:
        return face_n
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    volume = sign * np.bincount(piece, weights=np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0, minlength=count)
    inward = np.nonzero(volume < 0.0)[0]
    if not len(inward):
        return face_n
    if len(inward) * len(tris) > MAX_TESTS:
        raise NotSolidError(f"it is {count:,} loose pieces (leaves, needles?), not a solid thing like a rock")
    centre = np.stack([np.bincount(piece, weights=(a + b + c)[:, k] / 3.0, minlength=count) for k in range(3)], 1)
    centre /= np.maximum(np.bincount(piece, minlength=count), 1)[:, None]
    per_piece = winding_numbers(centre[inward], points, tris, piece, count)
    others = per_piece.sum(axis=1) - per_piece[np.arange(len(inward)), inward]
    flip = np.zeros(count, dtype=bool)
    flip[inward[np.abs(others) < 0.5]] = True
    return np.where(flip[piece][:, None], -face_n, face_n)


def drop_specks(verts: np.ndarray, faces: np.ndarray, keep_near=None, also=None):
    """The surface without specks, and how many went. *faces* face out. With *also*, arrays of
    one value per point, those too, kept with their points: `(verts, faces, dropped, also)`.

    A speck is a piece of fewer than SPECK points. One facing in -- a bubble in the solid,
    where two pieces cross -- always goes. One facing out goes when *keep_near* is given (the
    middle of each piece of the old mesh), unless it is the nearest piece to one of those: so
    what a push leaves floating goes, and a pebble beside a boulder stays.
    """
    n = len(verts)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    count, label = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)),
                                        directed=False)
    if count == 1:
        return (verts, faces, 0) if also is None else (verts, faces, 0, list(also))
    sizes = np.bincount(label, minlength=count)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    volume = np.bincount(label[faces[:, 0]], weights=np.einsum("ij,ij->i", a, np.cross(b, c)), minlength=count)
    small = sizes < min(SPECK, int(sizes.max()))
    if keep_near is None:
        keep = ~(small & (volume < 0.0))
    else:
        keep = ~small
        if len(keep_near):
            _d, nearest = cKDTree(verts).query(keep_near, workers=-1)
            keep[label[nearest]] = True
        keep &= ~(small & (volume < 0.0))
    if keep.all():
        return (verts, faces, 0) if also is None else (verts, faces, 0, list(also))
    kept_v = keep[label]
    remap = np.cumsum(kept_v) - 1
    kept_f = kept_v[faces[:, 0]]
    out = verts[kept_v], remap[faces[kept_f]], int(count - keep.sum())
    return out if also is None else (*out, [a[kept_v] for a in also])


def sample_surface(points, tris, voxel):
    """Points over the triangles, about SAMPLES_PER_VOXEL per voxel edge, plus the corners:
    `(samples, triangle of each, barycentrics of each)`. Seeded: the same mesh, the same
    samples."""
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    step = voxel / SAMPLES_PER_VOXEL
    per_tri = np.maximum(1, np.ceil(area / (step * step) * 2.0)).astype(np.int64)
    tri = np.repeat(np.arange(len(tris)), per_tri)
    rng = np.random.default_rng(0)
    r1, r2 = np.sqrt(rng.random(len(tri))), rng.random(len(tri))
    bary = np.stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2], axis=1)
    samples = bary[:, :1] * a[tri] + bary[:, 1:2] * b[tri] + bary[:, 2:] * c[tri]
    # The corners too, so a sharp corner is sampled exactly.
    samples = np.concatenate([samples, a, b, c])
    tri = np.concatenate([tri, *(np.arange(len(tris)),) * 3])
    eye = np.eye(3)
    bary = np.concatenate([bary, np.repeat(eye[:1], len(tris), 0), np.repeat(eye[1:2], len(tris), 0),
                           np.repeat(eye[2:], len(tris), 0)])
    return samples, tri, bary


def piece_centres(points, tris, piece, count):
    """The middle of each piece of the mesh (the mean of its triangles' corners)."""
    corners = points[tris].mean(axis=1)
    sums = np.stack([np.bincount(piece, weights=corners[:, k], minlength=count) for k in range(3)], 1)
    return sums / np.maximum(np.bincount(piece, minlength=count), 1)[:, None]


def inside_regions(shell, points, tris, lo, voxel):
    """`(inside, buried)`: the voxels clear of the shell that are in the solid, and the shell's
    own voxels with nothing but solid round them.

    Each region the shell closes off is inside when the mesh winds round it -- by its winding
    number, so a piece facing in, a gap, or two pieces overlapping still read right, and a
    hollow (one surface facing in, inside one facing out) winds round zero times and stays
    hollow. The region round the grid's edge is outside.
    """
    none = np.zeros(shell.shape, dtype=bool)
    label, count = ndimage.label(~shell)
    if count < 2:
        return none, none
    border = np.unique(np.concatenate([label[0].ravel(), label[-1].ravel(), label[:, 0].ravel(),
                                       label[:, -1].ravel(), label[:, :, 0].ravel(), label[:, :, -1].ravel()]))
    # One voxel of each region: any is clear of the surface, and the winding number is exact.
    ids, first = np.unique(label.ravel(), return_index=True)
    probe = np.stack(np.unravel_index(first, shell.shape), axis=1) * voxel + lo
    winds = np.abs(winding_numbers(probe, points, tris)[:, 0]) >= 0.5
    is_in = np.zeros(count + 1, dtype=bool)
    is_in[ids] = winds
    is_in[0] = False
    is_in[border] = False
    if not is_in.any():
        return none, none
    inside = is_in[label]
    outside = (label > 0) & ~inside
    reach = ndimage.generate_binary_structure(3, 3)
    buried = shell & ndimage.binary_dilation(inside, reach, iterations=2) \
        & ~ndimage.binary_dilation(outside, reach, iterations=2)
    return inside, buried


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Smooth per-point normals of a triangle mesh: the area-weighted mean round each point."""
    face = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    normals = np.zeros_like(points)
    for k in range(3):
        for axis in range(3):
            normals[:, axis] += np.bincount(tris[:, k], weights=face[:, axis], minlength=len(points))
    length = np.linalg.norm(normals, axis=1)
    return normals / np.where(length > 0.0, length, 1.0)[:, None]


def winding_grid(middles, areas, lo, step, shape):
    """The winding number at every node of a grid at once, from triangles as dipoles: their
    middles and their area normals, (T, 3). Good from about two steps off the surface.

    Each triangle's share is its area normal against the same falloff wherever it is, so the sum
    is a convolution: milliseconds with an FFT, where asking node by node takes minutes.
    """
    cells = np.rint((middles - lo) / step).astype(np.int64)
    on = ((cells >= 0) & (cells < np.array(shape))).all(axis=1)
    flat = np.ravel_multi_index(cells[on].T, shape)
    size = [fft.next_fast_len(2 * n, real=True) for n in shape]
    away = np.meshgrid(*[np.fft.fftfreq(n, 1.0 / n) * step for n in size], indexing="ij", sparse=True)
    fall = -1.0 / (4.0 * np.pi * (sum(a * a for a in away) + (0.5 * step) ** 2) ** 1.5)
    total = 0.0
    for k in range(3):
        dipoles = np.bincount(flat, weights=areas[on, k], minlength=int(np.prod(shape))).reshape(shape)
        total = total + fft.rfftn(dipoles, size, workers=-1) * fft.rfftn(away[k] * fall, size, workers=-1)
    return fft.irfftn(total, size, workers=-1)[tuple(slice(n) for n in shape)]


def foot_distance(points, tris, piece, count, up, top, voxels, pad):
    """The signed distance round the foot of a mesh, read up to *top* along *up*: a tree's trunk
    and roots, however many leaves hang above them.

    Only the pieces that start below *top* count, and of those only the ones at least a tenth as
    wide there as the widest. The mesh may be open underneath, as a trunk and most scanned rocks
    are: inside is where it winds round a point at least half way.

    Args:
        points: The mesh's points, (N, 3).
        tris: Its triangles that have an area (mesh_pieces' kept), (T, 3).
        piece: The piece each triangle is in.
        count: How many pieces there are.
        up: The axis that is up, as an index.
        top: How high to read.
        voxels: Voxels across the foot, seen from above.
        pad: Room round the foot, in the mesh's units.

    Returns:
        `(values, lo, voxel, box_lo, box_hi)`: the distances, the grid's corner, its voxel and the
        foot's box; or None when nothing starts below *top*.
    """
    height = points[tris][:, :, up]
    low = height.min(axis=1) < top
    if not low.any():
        return None
    side = [k for k in range(3) if k != up]
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    corners, of = points[tris[low]], piece[low]
    np.minimum.at(lo, of, corners.min(axis=1))
    np.maximum.at(hi, of, corners.max(axis=1))
    width = np.where(np.isfinite(lo[:, 0]), (hi - lo)[:, side].max(axis=1), 0.0)
    if not width.max() > 0.0:
        return None
    wide = width >= 0.1 * width.max()
    box_lo, box_hi = lo[wide].min(axis=0), hi[wide].max(axis=0)
    box_hi[up] = min(box_hi[up], top)
    voxel = float(width.max()) / voxels
    # Each piece's own signed volume, about its own middle, says which way it is wound.
    whole = np.nonzero(wide[piece])[0]
    a, b, c = (points[tris[whole, k]] for k in range(3))
    n = np.maximum(np.bincount(piece[whole], minlength=count), 1)
    mid = np.stack([np.bincount(piece[whole], weights=(a + b + c)[:, k] / 3.0, minlength=count) / n
                    for k in range(3)], 1)[piece[whole]]
    volume = np.bincount(piece[whole], weights=np.einsum("ij,ij->i", a - mid, np.cross(b - mid, c - mid)),
                         minlength=count)
    area = 0.5 * np.cross(b - a, c - a)
    area[volume[piece[whole]] < 0.0] *= -1.0
    near = height[whole].min(axis=1) < top + pad
    f_tris = tris[whole[near]]
    face = area[near] / np.maximum(np.linalg.norm(area[near], axis=1, keepdims=True), 1e-18)
    samples, tri, _bary = sample_surface(points, f_tris, voxel)
    grid_lo = box_lo - pad
    shape = tuple(np.ceil((box_hi + pad - grid_lo) / voxel).astype(np.int64) + 1)
    inside = ((samples >= grid_lo) & (samples <= grid_lo + (np.array(shape) - 1) * voxel)).all(axis=1)
    samples, normals = samples[inside], face[tri[inside]]
    cells = np.ravel_multi_index(np.rint((samples - grid_lo) / voxel).astype(np.int64).T, shape)
    occupied = np.zeros(shape, dtype=bool)
    occupied.reshape(-1)[cells] = True
    # Far from the surface, whole voxels will do, and the winding number says the side. Read
    # higher than the grid, or the cut at its top would count as an opening too.
    values = ndimage.distance_transform_edt(~occupied)
    coarse = 2.0 * voxel
    tall = np.array(shape) // 2 + 2
    tall[up] += int(float(width.max()) / coarse)
    winds = winding_grid((a + b + c) / 3.0, area, grid_lo, coarse, tuple(tall))
    winds = ndimage.map_coordinates(winds, np.indices(shape).reshape(3, -1) * 0.5, order=1).reshape(shape)
    close = np.nonzero(values <= 2.0)
    values = np.where(winds >= 0.5, -values, values) * voxel
    # Near it, the nearest samples. Several: one triangle's own normal says the wrong side past a
    # sharp edge.
    nodes = grid_lo + np.stack(close, axis=1) * voxel
    dist, at = cKDTree(samples).query(nodes, k=min(6, len(samples)), workers=-1)
    dist, at = dist.reshape(len(nodes), -1), at.reshape(len(nodes), -1)
    facing = np.einsum("ij,ij->i", nodes - samples[at].mean(axis=1), normals[at].sum(axis=1))
    values[close] = np.where(facing < 0.0, -dist[:, 0], dist[:, 0])
    return values, grid_lo, voxel, box_lo, box_hi


@dataclass
class Distance:
    """A mesh's signed distance on a voxel grid (+ outside, - inside), and the surface samples
    it was measured from.

    `idx` are the voxels near the surface (within the reach plus BAND voxels), `near` the
    sample nearest each of them. `kept`, `piece` and `count` say which of the mesh's triangles
    were used and the pieces they make; `tri` and `bary` place each sample on them.
    """

    values: np.ndarray
    lo: np.ndarray
    closed: bool
    kept: np.ndarray
    k_tris: np.ndarray
    piece: np.ndarray
    count: int
    samples: np.ndarray
    tri: np.ndarray
    bary: np.ndarray
    idx: tuple
    near: np.ndarray


def distance_field(points, tris, face_n, voxel, pad, reach=0.0, sign=1.0):
    """The signed distance round a mesh on a voxel grid, or None when it has no surface.

    Args:
        points: The mesh's points, (N, 3).
        tris: Its triangles, (T, 3) indices into points.
        face_n: Each triangle's unit normal, facing the way its winding says.
        voxel: The voxel size.
        pad: Voxels of room round the mesh.
        reach: How far past the surface the distance must be exact (a push's size).
        sign: -1 when the mesh is left-handed.

    Returns:
        A Distance, or None.

    Raises:
        NotSolidError: The mesh is too many loose pieces to have an inside.
    """
    kept, piece, count, closed = mesh_pieces(points, tris)
    if not len(kept):
        return None
    k_tris = tris[kept]
    normals = oriented_normals(points, k_tris, face_n[kept], piece, count, sign)
    samples, tri, bary = sample_surface(points, k_tris, voxel)
    lo = samples.min(axis=0) - pad * voxel
    shape = tuple(np.ceil((samples.max(axis=0) - samples.min(axis=0)) / voxel).astype(np.int64) + 1 + 2 * pad)
    cells = np.rint((samples - lo) / voxel).astype(np.int64)
    occupied = np.zeros(shape, dtype=bool)
    occupied[cells[:, 0], cells[:, 1], cells[:, 2]] = True
    # Random samples can miss a voxel the surface only clips, and a region would leak out
    # through the gap: the shell is one voxel thicker.
    shell = ndimage.binary_dilation(occupied)
    inside, buried = inside_regions(shell, points, k_tris, lo, voxel)
    closed = closed or bool(inside.any())
    if buried.any():
        # Walls with the solid on both sides -- where two pieces overlap, or a piece sits in
        # another -- are not surface: their samples go, so they neither pull the distance nor
        # turn a voxel round.
        live = ~buried[cells[:, 0], cells[:, 1], cells[:, 2]]
        samples, tri, bary, cells = samples[live], tri[live], bary[live], cells[live]
        if not len(samples):
            return None
        occupied = np.zeros(shape, dtype=bool)
        occupied[cells[:, 0], cells[:, 1], cells[:, 2]] = True
    solid = inside | buried
    surface = shell & ~buried

    # Far from the surface, the distance in whole voxels is enough: no push reaches there.
    rough, nearest_cell = ndimage.distance_transform_edt(~occupied, return_indices=True)
    rough *= voxel
    band = rough <= reach + BAND * voxel
    idx = np.nonzero(band)
    centres = lo + np.stack(idx, axis=1) * voxel
    # Each occupied voxel's own sample, the one nearest its centre. In the band, a voxel's
    # nearest sample is taken to be its nearest occupied voxel's: off by a little sideways,
    # which barely changes the distance once it is more than a voxel or two.
    flat = np.ravel_multi_index(cells.T, shape)
    off = np.einsum("ij,ij->i", samples - (lo + cells * voxel), samples - (lo + cells * voxel))
    order = np.lexsort((off, flat))
    cell_ids, first = np.unique(flat[order], return_index=True)
    own = order[first]
    near = own[np.searchsorted(cell_ids, np.ravel_multi_index(nearest_cell[(slice(None), *idx)], shape))]
    del nearest_cell
    dist = np.linalg.norm(centres - samples[near], axis=1)
    # Next to the surface, where it decides where the surface goes, the exact nearest sample.
    close = np.nonzero(rough[idx] <= 1.5 * voxel)[0]
    dist[close], near[close] = cKDTree(samples).query(centres[close], workers=-1)
    # The side: from the regions for voxels clear of the surface, by the nearest sample's
    # normal on it (the regions can't say which side of a voxel the surface crosses).
    side = np.where(solid[idx], -1.0, 1.0)
    on = surface[idx]
    facing = np.einsum("ij,ij->i", centres[on] - samples[near[on]], normals[tri[near[on]]])
    side[on] = np.where(facing < 0.0, -1.0, 1.0)
    if not closed:
        # An open mesh has no inside: it is pushed as a sheet, as thick as the push.
        side[:] = 1.0
        dist = dist - max(reach, voxel)
    values = np.where(solid, -rough, rough).astype(np.float64)
    values[idx] = side * dist
    return Distance(values, lo, closed, kept, k_tris, piece, count, samples, tri, bary, idx, near)
