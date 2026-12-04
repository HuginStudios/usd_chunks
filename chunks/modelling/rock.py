"""Rock chunk -- push a closed mesh out along its surface by any 0..1 field, as a solid.

The shaper half of mesh -> field -> shape for things that are not ground: a boulder, a sea
stack, an arch. Terrain moves points up; a rock has no up, so the push is along the surface,
and a push along the normals folds a mesh through itself in every hollow and leaves it
inside-out where two pushes meet. So Rock works on the solid instead:

1. **Signed distance** on a voxel grid: how far each voxel is outside (+) or inside (-) the
   mesh, from dense samples of its surface (exact near it). Inside is where the mesh winds
   round a point (its winding number), so pieces that overlap make one solid, a piece wound
   inward or a small gap reads right, and a hollow stays hollow.
2. **Push**: the distance is lowered by Height times the field's distance from Midpoint,
   read at the nearest surface sample, so the surface moves out where the field is high and
   in where it is low.
3. **Marching cubes** turns the pushed distance back into a mesh: one closed surface,
   whatever the push did -- bulges that meet merge, a thin part pushed in vanishes.

The new surface replaces the mesh's own (points, faces, normals), at the same path. The field
comes along onto the new points, and so does every per-point primvar; a per-corner one (UVs)
can't, so it is blocked: shade a rock with world-space mapping (triplanar).

Detail follows Resolution (voxels across the mesh's longest side), not the mesh: a cube of
twelve triangles becomes a rounded rock of thousands. A field painted on a coarse mesh is
coarse, though: paint it on a subdivided one.
"""
from __future__ import annotations

import logging

import numpy as np
from pxr import Usd, UsdGeom, Vt

from usd_chunks import chunk, chunk_stage, chunk_utils, mesh_math

try:
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    _HAS_DEPS = True
except ImportError:  # pragma: no cover - only on a machine without the wheels
    ndimage = cKDTree = marching_cubes = coo_matrix = connected_components = None
    _HAS_DEPS = False

logger = logging.getLogger(__name__)

#: Surface samples per voxel edge: two keeps every voxel the surface passes through occupied,
#: so the fill can tell inside from out.
_SAMPLES_PER_VOXEL = 2.0
#: Voxels past the push kept exact, and empty voxels round the grid's edge.
_BAND = 3
#: Pieces of the new surface with fewer points than this are specks left by the voxels, dropped.
_SPECK = 64
#: Attributes of the old mesh that count its points or faces: blocked, or they'd be read
#: against the new ones (holes punched in random faces, velocities on the wrong points).
_STALE = ("holeIndices", "velocities", "accelerations", "creaseIndices", "creaseLengths",
          "creaseSharpnesses", "cornerIndices", "cornerSharpnesses")


def _report(node, text: str) -> None:
    if (readout := node.get_param("readout")) is not None and readout.value != text:
        readout.value = text


def push(values: np.ndarray, midpoint: float) -> np.ndarray:
    """-1..1 per value: how far it is from *midpoint*, as a share of the furthest it could be."""
    return (values - midpoint) / max(midpoint, 1.0 - midpoint, 1e-6)


def _per_corner(mesh: UsdGeom.Mesh, name: str, n_points: int, corners: np.ndarray, tris: np.ndarray):
    """A primvar's numeric values at each triangle corner, (T, 3, K), or None when it has none
    that fit: vertex, varying and constant ones by point, faceVarying ones by corner."""
    pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar(name)
    if not pv or not pv.HasValue():
        return None
    try:
        values = np.asarray(pv.ComputeFlattened(), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    values = values.reshape(len(values), -1)
    interp = pv.GetInterpolation()
    if interp == UsdGeom.Tokens.constant or len(values) == 1:
        return np.broadcast_to(values[0], (len(tris), 3, values.shape[1]))
    if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(values) == n_points:
        return values[tris]
    if interp == UsdGeom.Tokens.faceVarying and len(values) > corners.max(initial=-1):
        return values[corners]
    return None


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


def _oriented(points, tris, face_n, piece, count, sign=1.0):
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
    centre = np.stack([np.bincount(piece, weights=(a + b + c)[:, k] / 3.0, minlength=count) for k in range(3)], 1)
    centre /= np.maximum(np.bincount(piece, minlength=count), 1)[:, None]
    per_piece = winding_numbers(centre[inward], points, tris, piece, count)
    others = per_piece.sum(axis=1) - per_piece[np.arange(len(inward)), inward]
    flip = np.zeros(count, dtype=bool)
    flip[inward[np.abs(others) < 0.5]] = True
    return np.where(flip[piece][:, None], -face_n, face_n)


def _drop_specks(verts: np.ndarray, faces: np.ndarray, keep_near=None):
    """The surface without specks, and how many went. *faces* face out.

    A speck is a piece of fewer than _SPECK points. One facing in -- a bubble in the solid,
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
        return verts, faces, 0
    sizes = np.bincount(label, minlength=count)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    volume = np.bincount(label[faces[:, 0]], weights=np.einsum("ij,ij->i", a, np.cross(b, c)), minlength=count)
    small = sizes < min(_SPECK, int(sizes.max()))
    if keep_near is None:
        keep = ~(small & (volume < 0.0))
    else:
        keep = ~small
        if len(keep_near):
            _d, nearest = cKDTree(verts).query(keep_near, workers=-1)
            keep[label[nearest]] = True
        keep &= ~(small & (volume < 0.0))
    if keep.all():
        return verts, faces, 0
    kept_v = keep[label]
    remap = np.cumsum(kept_v) - 1
    kept_f = kept_v[faces[:, 0]]
    return verts[kept_v], remap[faces[kept_f]], int(count - keep.sum())


def sample_surface(points, tris, voxel):
    """Points over the triangles, about _SAMPLES_PER_VOXEL per voxel edge, plus the corners:
    `(samples, triangle of each, barycentrics of each)`. Seeded: the same mesh, the same
    samples."""
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    step = voxel / _SAMPLES_PER_VOXEL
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


def build(points, tris, face_n, voxel, corner_push=None, height=0.0, smooth=0.6, sign=1.0):
    """The pushed solid's surface, or None when nothing is left: `(points, triangles, the old
    triangle and barycentrics nearest each new point, whether the mesh was closed, specks
    dropped)`.

    *face_n* is each old triangle's normal (unit, facing the way its winding says; *sign* -1
    when the mesh is left-handed), *corner_push* the -1..1 push at each triangle corner (T, 3),
    or None for none.
    """
    kept, piece, count, closed = mesh_pieces(points, tris)
    if not len(kept):
        return None
    k_tris = tris[kept]
    normals = _oriented(points, k_tris, face_n[kept], piece, count, sign)
    samples, tri, bary = sample_surface(points, k_tris, voxel)
    reach = abs(height)
    pad = int(np.ceil(reach / voxel)) + _BAND + int(np.ceil(3.0 * smooth)) + 1
    lo = samples.min(axis=0) - pad * voxel
    shape = tuple(np.ceil((samples.max(axis=0) - samples.min(axis=0)) / voxel).astype(np.int64) + 1 + 2 * pad)
    cells = np.rint((samples - lo) / voxel).astype(np.int64)
    occupied = np.zeros(shape, dtype=bool)
    occupied[cells[:, 0], cells[:, 1], cells[:, 2]] = True
    # Random samples can miss a voxel the surface only clips, and a region would leak out
    # through the gap: the shell is one voxel thicker.
    shell = ndimage.binary_dilation(occupied)
    inside, buried = _inside(shell, points, k_tris, lo, voxel)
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
    field = None if corner_push is None else np.einsum("ij,ij->i", corner_push[kept][tri], bary)
    solid = inside | buried
    surface = shell & ~buried

    # Far from the surface, the distance in whole voxels is enough: no push reaches there.
    rough, nearest_cell = ndimage.distance_transform_edt(~occupied, return_indices=True)
    rough *= voxel
    band = rough <= reach + _BAND * voxel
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
        dist = dist - max(abs(height), voxel)
    values = np.where(solid, -rough, rough).astype(np.float64)
    values[idx] = side * dist
    if field is not None and height:
        values[idx] -= height * field[near]
    if smooth > 0.0:
        values = ndimage.gaussian_filter(values, sigma=smooth)
    if not (values.min() < 0.0 < values.max()):
        return None
    verts, faces, _n, _v = marching_cubes(-values, 0.0, spacing=(voxel,) * 3, allow_degenerate=False)
    if not len(faces):
        return None
    out = verts.astype(np.float64) + lo
    # Specks are what a push leaves floating; a piece of the mesh's own, however small, stays.
    # marching_cubes winds a positive-inside field's faces inward; USD wants them
    # counter-clockwise seen from outside.
    faces = np.ascontiguousarray(faces[:, ::-1], dtype=np.int64)
    pushed = field is not None and bool(height)
    out, faces, dropped = _drop_specks(out, faces, _piece_centres(points, k_tris, piece, count) if pushed else None)
    _d, which = cKDTree(samples).query(out, workers=-1)
    return out, faces, kept[tri[which]], bary[which], closed, dropped


def _piece_centres(points, tris, piece, count):
    """The middle of each piece of the mesh (the mean of its triangles' corners)."""
    corners = points[tris].mean(axis=1)
    sums = np.stack([np.bincount(piece, weights=corners[:, k], minlength=count) for k in range(3)], 1)
    return sums / np.maximum(np.bincount(piece, minlength=count), 1)[:, None]


def _inside(shell, points, tris, lo, voxel):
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


def _reshape(stage, prim, upstream_mesh, name, height, midpoint, resolution, smooth):
    """Rebuild one mesh. Returns (points written, note)."""
    pts = upstream_mesh.GetPointsAttr().Get()
    counts = upstream_mesh.GetFaceVertexCountsAttr().Get()
    indices = upstream_mesh.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts or not indices:
        return 0, "no faces"
    m = np.array(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim), dtype=np.float64)
    world = mesh_math.world_points(prim, pts)
    tris, corners, _face = mesh_math.fan_triangulate(counts, indices)
    if not len(tris):
        return 0, "no faces"
    sign = -1.0 if upstream_mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded else 1.0
    face_n = sign * np.cross(world[tris[:, 1]] - world[tris[:, 0]], world[tris[:, 2]] - world[tris[:, 0]])
    face_n /= np.maximum(np.linalg.norm(face_n, axis=1, keepdims=True), 1e-12)

    field = None
    note = ""
    values = _per_corner(upstream_mesh, name, len(pts), corners, tris) if name else None
    if name and values is None:
        note = f"no primvars:{name}"
    if values is None:
        height = 0.0
    # Resolution voxels across the mesh, whatever Height is, so a Height drag doesn't change
    # the detail -- until the push passes a quarter of the mesh's size: then the voxel widens,
    # so the grid stays at most 1.5 times Resolution across instead of growing without end.
    longest = max(float(np.ptp(world, axis=0).max()), 1e-6)
    res = max(int(resolution), 8)
    voxel = max(longest / res, (longest + 2.0 * abs(height)) / (1.5 * res))
    if values is not None:
        field = push(np.clip(values[..., 0], 0.0, 1.0), midpoint)
    built = build(world, tris, face_n, voxel, field, height, smooth, sign)
    out = UsdGeom.Mesh(stage.OverridePrim(prim.GetPath()))
    if built is None:
        # Nothing left: an empty mesh, not the old one showing through, and nothing of the old
        # one's left on it.
        out.CreatePointsAttr().Set(Vt.Vec3fArray())
        out.CreateFaceVertexCountsAttr().Set(Vt.IntArray())
        out.CreateFaceVertexIndicesAttr().Set(Vt.IntArray())
        out.CreateExtentAttr().Block()
        out.CreateNormalsAttr().Block()
        _block_old(stage, prim, upstream_mesh, out)
        for pv in UsdGeom.PrimvarsAPI(upstream_mesh.GetPrim()).GetPrimvarsWithValues():
            target = UsdGeom.PrimvarsAPI(out.GetPrim()).CreatePrimvar(pv.GetPrimvarName(), pv.GetTypeName())
            target.GetAttr().Block()
            if pv.IsIndexed():
                target.CreateIndicesAttr().Block()
        if field is None or not height:
            return 0, f"nothing left: thinner than about two voxels ({2.0 * voxel:.3g}), raise Resolution"
        return 0, "nothing left: the push took the whole mesh in"
    out_world, faces, which_tri, which_bary, closed, dropped = built
    if not closed and not note:
        note = "open mesh: pushed as a sheet"
    if dropped:
        note = "; ".join(n for n in (note, f"{dropped} speck{'s' if dropped != 1 else ''} dropped") if n)

    inv = np.linalg.inv(m)
    local = out_world @ inv[:3, :3] + inv[3, :3]
    vt = Vt.Vec3fArray.FromNumpy(local.astype(np.float32))
    out.CreatePointsAttr().Set(vt)
    out.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    out.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    out.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(vt))
    out.CreateOrientationAttr().Set(UsdGeom.Tokens.rightHanded)
    out.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    out.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(vertex_normals(local, faces).astype(np.float32)))
    out.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    _block_old(stage, prim, upstream_mesh, out)

    # Primvars onto the new points: each is read at the old surface point nearest a new one.
    api = UsdGeom.PrimvarsAPI(out.GetPrim())
    for pv in UsdGeom.PrimvarsAPI(upstream_mesh.GetPrim()).GetPrimvarsWithValues():
        pname = pv.GetPrimvarName()
        target = api.GetPrimvar(pname) or api.CreatePrimvar(pname, pv.GetTypeName())
        carried = None if pname == "normals" else _per_corner(upstream_mesh, pname, len(pts), corners, tris)
        # By corner (UVs) a value jumps at seams, so it can't be blended across one; the field
        # is one number everywhere, so it comes along whatever its interpolation.
        by_corner = pv.GetInterpolation() == UsdGeom.Tokens.faceVarying and pname != name
        if carried is None or by_corner or pv.GetInterpolation() == UsdGeom.Tokens.uniform:
            # By face or by corner, from faces that are gone: blocked, not left mismatched.
            target.GetAttr().Block()
            if target.GetIndicesAttr():
                target.GetIndicesAttr().Block()
            continue
        if pv.GetInterpolation() == UsdGeom.Tokens.constant:
            continue
        if np.asarray(pv.Get()).dtype.kind in "iub":
            # Ids and flags: the nearest corner's, not a number between two of them.
            blended = carried[which_tri, np.argmax(which_bary, axis=1)]
        else:
            blended = np.einsum("ij,ijk->ik", which_bary, carried[which_tri])
        type_name = pv.GetTypeName()
        try:
            value = type_name.type.pythonClass.FromNumpy(
                blended.reshape(-1) if blended.shape[1] == 1 else blended.astype(np.float32))
        except (AttributeError, TypeError, ValueError):
            target.GetAttr().Block()
            continue
        target.Set(value)
        target.SetInterpolation(UsdGeom.Tokens.vertex)
        if pv.IsIndexed():
            target.GetIndicesAttr().Block()
    return len(local), note


def _block_old(stage, prim, upstream_mesh, out) -> None:
    """Block what counts the old mesh's points or faces, and turn its GeomSubsets off: a
    subset names faces that are gone."""
    for attr_name in _STALE:
        if (attr := upstream_mesh.GetPrim().GetAttribute(attr_name)) and attr.HasAuthoredValue():
            out.GetPrim().GetAttribute(attr_name).Block()
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
        stage.OverridePrim(subset.GetPath()).SetActive(False)


def execute(node) -> None:
    stage = node.get_stage()
    layer = node.get_edit_context()
    if stage is None or layer is None:
        return
    if not _HAS_DEPS:
        _report(node, "needs scipy and scikit-image -- pip install scipy scikit-image")
        return
    is_f, is_i, is_s = chunk.is_param_t(float), chunk.is_param_t(int), chunk.is_param_t(str)
    paths = [p.strip() for p in node.get_param("prim_path", is_s).value.split(",") if p.strip()]
    if not paths:
        _report(node, "set the meshes")
        return
    name = node.get_param("field", is_s).value.strip()
    height = node.get_param("height", is_f).value
    midpoint = float(np.clip(node.get_param("midpoint", is_f).value, 0.0, 1.0))
    resolution = node.get_param("resolution", is_i).value
    smooth = max(0.0, node.get_param("smooth", is_f).value)

    scene = node.get_scene()
    upstream = chunk_stage.get_upstream_stage(stage, scene, node) if scene is not None else stage
    meshes, points, notes = 0, 0, []
    with Usd.EditContext(stage, chunk_utils.edit_target(stage, layer)):
        for path in paths:
            root = upstream.GetPrimAtPath(path)
            if not root:
                notes.append(f"{path} not found")
                continue
            for prim in Usd.PrimRange(root):
                mesh = UsdGeom.Mesh(prim)
                if not mesh:
                    continue
                written, note = _reshape(stage, prim, mesh, name, height, midpoint, resolution, smooth)
                if note:
                    notes.append(f"{prim.GetName()}: {note}")
                if written:
                    meshes += 1
                    points += written
    text = f"{meshes} mesh{'es' if meshes != 1 else ''}, {points:,} points"
    _report(node, "; ".join([text, *notes[:3]]))


def main() -> chunk.Chunk:
    chunk_api = chunk.Chunk("Rock")
    labeled = chunk.ChunkFlags.ParamFlags.LABELED
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Meshes", flags=labeled | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION,
                       tooltip="Closed meshes to shape, or prims with meshes under them. Each is rebuilt in "
                               "place. Comma-separate several."),
        chunk.LineEdit("field", "Field", default_value="shape", flags=labeled,
                       tooltip="The 0..1 primvar that pushes the surface: a field chunk's Primvar (Noise Field "
                               "in 3D space, Proximity Field, a painted mask). Values past 0..1 are held to it. "
                               "Empty: only rebuild the solid."),
        chunk.Slider("height", "Height", default_value=1.0, min_value=-20.0, max_value=20.0, flags=labeled,
                     tooltip="How far the field pushes the surface out, in scene units, where it is furthest "
                             "from Midpoint. Negative pushes in."),
        chunk.Slider("midpoint", "Midpoint", default_value=0.5, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="The field value that doesn't move the surface. Above it the surface goes out, "
                             "below it in. 0.5 for noise, 0 to only push out (a mask)."),
        chunk.Slider("resolution", "Resolution", default_value=128, min_value=16, max_value=384, is_int=True,
                     flags=labeled,
                     tooltip="Voxels across the mesh's longest side: the detail the rebuilt surface can "
                             "hold. Doubling it is about eight times the work and memory: 128 takes a "
                             "couple of seconds, 384 about half a minute and 5 GB."),
        chunk.Slider("smooth", "Smooth", default_value=0.6, min_value=0.0, max_value=3.0, flags=labeled,
                     tooltip="Blur, in voxels, that takes the voxel steps out of the surface. 0 keeps every "
                             "step."),
        chunk.Label("readout", "nothing shaped yet", default_value="nothing shaped yet"),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="sphere",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2", "scikit-image>=0.22,<1"],
        description=(
            "Shapes rocks, boulders, sea stacks and arches: pushes a mesh's surface by any 0..1 field.\n"
            "\n"
            "Any closed mesh in, a field chunk paints a value on it (Noise Field in 3D space), and Rock\n"
            "pushes the surface out by Height [height] where the field is over Midpoint [midpoint]\n"
            "and in where it is under. It works on the solid, not the points: the mesh becomes a\n"
            "signed distance field, the push changes the distance, and marching cubes rebuilds one\n"
            "closed surface. So bulges that meet merge, overhangs are fine, and nothing folds\n"
            "through itself; a thin part pushed in vanishes.\n"
            "\n"
            "Resolution [resolution] sets the detail, in voxels across the mesh. The new surface\n"
            "keeps the field and the per-point primvars; UVs are gone (shade with triplanar\n"
            "mapping), and GeomSubsets are turned off, so bind materials to the whole mesh. An\n"
            "arch is a tube mesh along a curve, then Noise Field, then Rock."
        ),
    )
