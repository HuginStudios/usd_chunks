"""SDF Sculpt chunk: fuse shapes into one mesh, as signed distance fields added, cut away and blended.

Build the form out of shapes: USD's own Cube, Sphere, Cylinder, Cone and Capsule (the Shape
chunk), or any closed mesh (Mesh, an import), and place them as you would anything, with
Transform chunks and the viewport's handle. Point Shapes at them (a prim with shapes under it,
or the shapes themselves). Each becomes a signed distance field, and the fields are joined in
the order of the Shapes list, each by its Op: Add (a union), Subtract (carved out of what the
rows above made) or Intersect (only where both are). Blend rounds each join over that distance:
a fillet, a soft groove, a rounded cut.

A Shape-chunk shape's field is exact, from its formula: a sphere is round to the last cell,
a cube's edges are crisp, and a Transform's scale stretches it (a sphere scaled in Y is an
ellipsoid). So is a Superellipsoid's and a sharp-edged Profile Solid's: each leaves its formula on
its mesh, and while the mesh is as it was made the sculpt uses that, not its triangles. A mesh's field is its exact distance to its triangles near its surface, and which
side a cell is on is found by flooding the outside in from the grid's edge: a mesh must be
closed to have an inside, and one that isn't is skipped and said so.

The list fills itself: a shape found under Shapes gets a row, Add, and keeps its Op and Blend
while it stays; a shape that goes loses its row. The list follows the shapes' order under
Shapes, so move one up or down there to move it in the stack.

Only the result is a mesh (marching cubes): at Resolution cells along its longest side while
you work, at Final Resolution with Detail on Final, for an export. It is closed triangles with
smooth normals. With Remove Shapes on, the shapes fused are deactivated, so only the fused
mesh goes on down the network; turn it off to see and move them in the viewport.

When every shape fused is a Shape-chunk shape or a Superellipsoid, the mesh carries the field itself as a note
(customData `sdf:field`, see field_note), so a renderer can draw the exact surface instead of
the triangles.
"""

from __future__ import annotations

import json
import logging
import zlib

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt

from usd_chunks import chunk

try:
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    _HAS_DEPS = True
except ImportError:  # pragma: no cover - only on a machine without the wheels
    ndimage = cKDTree = marching_cubes = None
    _HAS_DEPS = False

logger = logging.getLogger(f"usd_chunks.{__name__}")

LIST = "shapes"
OPS = ["Add", "Subtract", "Intersect"]
DETAILS = ["Preview", "Final"]
_COLUMNS = ("mesh", "op", "blend")
#: The shape prims with a formula of their own (the Shape chunk's, less Plane: it has no inside).
IMPLICIT = ("Cube", "Sphere", "Cylinder", "Cone", "Capsule")
#: The note Profile Solid leaves on its mesh: the exact prism it is (see profile_solid.prism_data).
PRISM_KEY = "sdf:prism"
#: The note Superellipsoid leaves on its mesh: the exact superellipsoid it is (see superellipsoid.shape_data).
SUPER_KEY = "sdf:superellipsoid"
#: The shapes with a formula: the shape prims and a Superellipsoid's mesh.
FORMULA = (*IMPLICIT, "Superellipsoid")
#: The note this chunk leaves on its mesh: the field it meshed (see field_note).
FIELD_KEY = "sdf:field"
#: Voxels past which a field is not built (about 1.3 GB of float32 working memory).
MAX_VOXELS = 400 ** 3
#: Points evaluated at once, to keep one shape's temporaries small.
_BATCH = 1 << 20
#: A mesh's cells nearer its surface than this many voxels (past its Blend) get the exact distance.
EXACT_BAND = 1.5
#: Triangles, nearest by their middles, searched for each such cell's closest point.
NEAREST_TRIS = 12
#: Distance given to cells outside a shape's own reach: far from it.
_FAR = 1.0e6

# The last result, {id(chunk): (key, result)}.
_CACHE: dict = {}


# -- joining fields --------------------------------------------------------------


def smooth_union(a, b, k):
    """min(a, b), rounded over k (a polynomial smooth minimum): a fillet where they meet."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def smooth_subtract(a, b, k):
    """`a` with `b` carved out, the cut's edge rounded over k."""
    if k <= 0:
        return np.maximum(a, -b)
    h = np.clip(0.5 - 0.5 * (a + b) / k, 0.0, 1.0)
    return a + (-b - a) * h + k * h * (1.0 - h)


def smooth_intersect(a, b, k):
    """max(a, b), rounded over k: only where both are, its edges soft."""
    if k <= 0:
        return np.maximum(a, b)
    h = np.clip(0.5 - 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h + k * h * (1.0 - h)


_JOIN = {"Add": smooth_union, "Subtract": smooth_subtract, "Intersect": smooth_intersect}


# -- the shapes' formulas ------------------------------------------------------------
# Each takes points in the shape's own frame (unscaled; its axis along Y) and its sizes there.


def sdf_polygon(p, loops):
    """Signed distance in 2D from points p (n, 2) to the region inside the loops (even-odd: holes work)."""
    best = np.full(len(p), np.inf)
    inside = np.zeros(len(p), dtype=bool)
    for loop in loops:
        a, b = loop, np.roll(loop, -1, axis=0)
        e = b - a
        ee = np.maximum((e * e).sum(axis=1), 1e-30)
        step = max(1, _BATCH // max(len(a), 1))
        for s0 in range(0, len(p), step):
            q = p[s0:s0 + step, None, :]
            w = q - a[None]
            h = np.clip((w * e[None]).sum(axis=2) / ee[None], 0.0, 1.0)
            d = w - e[None] * h[..., None]
            best[s0:s0 + step] = np.minimum(best[s0:s0 + step], (d * d).sum(axis=2).min(axis=1))
            y = q[..., 1]
            cross = (a[None, :, 1] > y) != (b[None, :, 1] > y)
            x_at = a[None, :, 0] + (y - a[None, :, 1]) * e[None, :, 0] / np.where(e[None, :, 1] == 0, 1e-30, e[None, :, 1])
            inside[s0:s0 + step] ^= (np.count_nonzero(cross & (q[..., 0] < x_at), axis=1) % 2).astype(bool)
    return np.where(inside, -1.0, 1.0) * np.sqrt(best)


def sdf_prism(q, loops, uvw, lo, hi):
    """An outline pushed along axis w from lo to hi: exact (Quilez's extrusion)."""
    u, v, w = uvw
    d2 = sdf_polygon(q[:, [u, v]], loops)
    dz = np.abs(q[:, w] - (lo + hi) / 2.0) - (hi - lo) / 2.0
    return np.hypot(np.maximum(d2, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(d2, dz), 0.0)


def _length(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def sdf_sphere(q, radii):
    if np.allclose(radii, radii[0]):
        return _length(q) - radii[0]
    # An ellipsoid (a sphere scaled unevenly): exact on its surface, a close bound off it.
    k0 = _length(q / radii)
    k1 = _length(q / (radii * radii))
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)


def sdf_box(q, half):
    d = np.abs(q) - half
    return _length(np.maximum(d, 0.0)) + np.minimum(d.max(axis=-1), 0.0)


def sdf_cylinder(q, radius, half_height):
    d = np.stack([np.hypot(q[:, 0], q[:, 2]) - radius, np.abs(q[:, 1]) - half_height], axis=-1)
    return np.minimum(d.max(axis=-1), 0.0) + _length(np.maximum(d, 0.0))


def sdf_capsule(q, radius, half_length):
    p = q.copy()
    p[:, 1] -= np.clip(p[:, 1], -half_length, half_length)
    return _length(p) - radius


def sdf_cone(q, radius, half_height):
    """USD's Cone: its base (radius) at -half_height, its point at +half_height (Inigo Quilez's capped cone)."""
    r1, r2, h = radius, 0.0, half_height
    qx, qy = np.hypot(q[:, 0], q[:, 2]), q[:, 1]
    k2x, k2y = r2 - r1, 2.0 * h
    ca_x = qx - np.minimum(qx, np.where(qy < 0.0, r1, r2))
    ca_y = np.abs(qy) - h
    t = np.clip(((r2 - qx) * k2x + (h - qy) * k2y) / (k2x * k2x + k2y * k2y), 0.0, 1.0)
    cb_x = qx - r2 + k2x * t
    cb_y = qy - h + k2y * t
    s = np.where((cb_x < 0.0) & (ca_y < 0.0), -1.0, 1.0)
    return s * np.sqrt(np.minimum(ca_x * ca_x + ca_y * ca_y, cb_x * cb_x + cb_y * cb_y))


def superellipsoid_gauge(q, size, ew, ns):
    """g(q): below 1 inside, 1 on the surface, and g(t q) = t g(q). Poles on Y, Size its half extents.

    ((|x/sx|^(2/ew) + |z/sz|^(2/ew))^(ew/ns) + |y/sy|^(2/ns))^(ns/2), worked as ratios of the
    largest part so that no power overflows (an exponent of 0.01 raises to the 200th).
    """
    a = np.abs(q) / size
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    m = np.maximum(x, z)
    mm = np.maximum(m, 1e-30)
    h = m * ((x / mm) ** (2.0 / ew) + (z / mm) ** (2.0 / ew)) ** (ew / 2.0)   # round the poles
    top = np.maximum(h, y)
    tt = np.maximum(top, 1e-30)
    return top * ((h / tt) ** (2.0 / ns) + (y / tt) ** (2.0 / ns)) ** (ns / 2.0)


def sdf_superellipsoid(q, size, ew, ns):
    """A superellipsoid's distance: (g - 1) / |grad g|, exact on its surface and a close bound
    near it (g as superellipsoid_gauge; never more than the distance along the line to the middle)."""
    size = np.asarray(size, dtype=np.float64)
    h = 1e-4 * float(size.min())
    g = superellipsoid_gauge(q, size, ew, ns)
    grad = np.empty_like(q)
    for i in range(3):
        step = q.copy()
        step[:, i] += h
        grad[:, i] = (superellipsoid_gauge(step, size, ew, ns) - g) / h
    return (g - 1.0) / np.maximum(_length(grad), 1e-12)


#: Axis to Y: the order to read a point's coordinates in so the shape's axis is the second.
_TO_Y = {"X": [1, 0, 2], "Y": [0, 1, 2], "Z": [0, 2, 1]}


# -- reading the shapes ----------------------------------------------------------------


def _paths(text):
    return [p.strip() for p in (text or "").replace(";", ",").split(",") if p.strip()]


def _is_shape(prim):
    return prim.IsA(UsdGeom.Mesh) or prim.GetTypeName() in IMPLICIT


def find_shapes(stage, text, out_path=None, ours=()):
    """The shapes named by Shapes, in order: each path's shape, or the shapes under it.

    Invisible ones are left out, and so is the sculpt's own output. Inactive ones are left
    out too, except those this chunk deactivated (Remove Shapes), named in `ours` (its rows'
    shapes): it reads them through. Leaving them out would empty the list on the next cook,
    and lose each row's Op and Blend.
    """
    ours = {str(p) for p in ours}
    found = []
    for path in _paths(text):
        if not Sdf.Path.IsValidPathString(path):
            continue
        root = stage.GetPrimAtPath(path)
        if not root or not (root.IsActive() or path in ours):
            continue
        for prim in Usd.PrimRange(root, Usd.PrimAllPrimsPredicate):
            if not prim.IsActive() and str(prim.GetPath()) not in ours:
                continue
            if not _is_shape(prim) or (out_path is not None and prim.GetPath() == out_path):
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if prim.GetPath() not in found:
                found.append(prim.GetPath())
    return found


def _to_sculpt(stage, prim, out_path, cache):
    """The prim's matrix into the sculpt's space (its output's parent), Gf row vectors, as numpy."""
    to_world = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    parent = out_path.GetParentPath() if out_path is not None else Sdf.Path.absoluteRootPath
    parent_prim = stage.GetPrimAtPath(parent)
    if parent_prim and not parent.IsAbsoluteRootPath():
        return to_world @ np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(parent_prim), dtype=np.float64))
    return to_world


def read_shape(stage, path, out_path, cache):
    """A shape as a dict, in the sculpt's space, or None when it is not one.

    Implicit shapes: kind, rot (3x3, rows the shape's axes), t, scale (per axis) and their
    sizes. Meshes: kind 'Mesh', points and triangles.
    """
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    m = _to_sculpt(stage, prim, out_path, cache)
    kind = prim.GetTypeName()
    if kind in IMPLICIT:
        a = m[:3, :3]
        scale = np.linalg.norm(a, axis=1)
        rot = a / np.maximum(scale[:, None], 1e-12)
        shape = {"kind": kind, "rot": rot, "t": m[3, :3].copy(), "scale": scale}
        if kind == "Cube":
            shape["size"] = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
        else:
            api = getattr(UsdGeom, kind)(prim)
            shape["radius"] = float(api.GetRadiusAttr().Get() or 1.0)
            if kind != "Sphere":
                shape["height"] = float(api.GetHeightAttr().Get() or 2.0)
                shape["axis"] = str(api.GetAxisAttr().Get() or "Y")
        return shape
    mesh = UsdGeom.Mesh(prim)
    raw = mesh.GetPointsAttr().Get() or []
    points = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
    prism = _prism(prim, raw, m, points)
    if prism is not None:
        return prism
    formula = _superellipsoid(prim, raw, m)
    if formula is not None:
        return formula
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    if not len(points) or not len(counts) or counts.sum() != len(indices):
        return None
    points = points @ m[:3, :3] + m[3, :3]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris = [np.stack([np.full(c - 2, indices[s]), indices[s + 1:s + c - 1], indices[s + 2:s + c]], axis=1)
            for s, c in zip(starts, counts) if c >= 3]
    if not tris:
        return None
    return {"kind": "Mesh", "points": points, "tris": np.concatenate(tris)}


def _prism(prim, raw, m, points):
    """A Profile Solid's mesh as its exact prism, or None: when it has no prism note, when the mesh was
    changed since it was made, or when it is stretched unevenly (no longer a prism's exact distance)."""
    data = prim.GetCustomDataByKey(PRISM_KEY)
    if not data or not len(points):
        return None
    try:
        if int(data["check"]) != zlib.crc32(np.ascontiguousarray(raw, dtype=np.float32).tobytes()):
            return None
        counts = [int(c) for c in data["counts"]]
        flat = np.asarray(data["loops"], dtype=np.float64).reshape(-1, 2)
        place = np.asarray(data["rotation"], dtype=np.float64).reshape(3, 3)   # column vectors
        move = np.asarray(data["translate"], dtype=np.float64)
        uvw, lo, hi = [int(a) for a in data["uvw"]], float(data["lo"]), float(data["hi"])
    except (KeyError, TypeError, ValueError):
        return None
    if sum(counts) != len(flat) or sorted(uvw) != [0, 1, 2]:
        return None
    # Built point b -> sculpt space: (b @ place.T + move) @ m3 + mt = b @ L + T. Each row of L is where a
    # built axis goes; stretched along its own axes (rows at right angles) it is still a prism, the
    # stretch put into the outline and the depth. Sheared, it is not: read as triangles.
    lin = place.T @ m[:3, :3]
    scale = np.linalg.norm(lin, axis=1)
    if scale.min() <= 1e-12:
        return None
    rot = lin / scale[:, None]
    if np.abs(rot @ rot.T - np.eye(3)).max() > 1e-6:
        return None
    u, v, w = uvw
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    loops = [flat[a:a + c] * scale[[u, v]] for a, c in zip(starts, counts) if c >= 3]
    return {"kind": "Prism", "rot": rot, "t": move @ m[:3, :3] + m[3, :3], "scale": 1.0,
            "loops": loops, "uvw": uvw, "lo": lo * scale[w], "hi": hi * scale[w],
            "points": points @ m[:3, :3] + m[3, :3]}


def _superellipsoid(prim, raw, m):
    """A Superellipsoid's mesh as its formula, or None: when it has no note, was changed since it
    was made, or is sheared (stretched along its own axes it is still one, its Size stretched)."""
    data = prim.GetCustomDataByKey(SUPER_KEY)
    if not data or not len(raw):
        return None
    try:
        if int(data["check"]) != zlib.crc32(np.ascontiguousarray(raw, dtype=np.float32).tobytes()):
            return None
        size = np.asarray(data["size"], dtype=np.float64).reshape(3)
        ew, ns = float(data["ew"]), float(data["ns"])
        place = np.asarray(data["rotation"], dtype=np.float64).reshape(3, 3)   # column vectors
        move = np.asarray(data["translate"], dtype=np.float64).reshape(3)
    except (KeyError, TypeError, ValueError):
        return None
    if size.min() <= 0 or min(ew, ns) <= 0:
        return None
    lin = place.T @ m[:3, :3]   # each row: where a built axis goes in the sculpt
    scale = np.linalg.norm(lin, axis=1)
    if scale.min() <= 1e-12:
        return None
    rot = lin / scale[:, None]
    if np.abs(rot @ rot.T - np.eye(3)).max() > 1e-6:
        return None
    return {"kind": "Superellipsoid", "rot": rot, "t": move @ m[:3, :3] + m[3, :3], "scale": scale,
            "size": size.tolist(), "ew": ew, "ns": ns}


def _implicit_local(shape):
    """(formula, its sizes, axis order): the shape's sizes in its own frame, scale applied."""
    kind, s = shape["kind"], shape["scale"]
    if kind == "Prism":
        args = (shape["loops"], shape["uvw"], shape["lo"], shape["hi"])
        return (lambda q: s * sdf_prism(q / s, *args)), [0, 1, 2]
    if kind == "Cube":
        return (lambda q: sdf_box(q, shape["size"] / 2.0 * s)), [0, 1, 2]
    if kind == "Sphere":
        return (lambda q: sdf_sphere(q, shape["radius"] * s)), [0, 1, 2]
    if kind == "Superellipsoid":
        size = np.asarray(shape["size"]) * s
        return (lambda q: sdf_superellipsoid(q, size, shape["ew"], shape["ns"])), [0, 1, 2]
    order = _TO_Y.get(shape["axis"], _TO_Y["Y"])
    sy = s[order]
    radius = shape["radius"] * float(np.sqrt(sy[0] * sy[2]))    # an unevenly scaled round: its mean radius
    half = shape["height"] / 2.0 * sy[1]
    if kind == "Cylinder":
        return (lambda q: sdf_cylinder(q, radius, half)), order
    if kind == "Capsule":
        return (lambda q: sdf_capsule(q, radius, half)), order
    return (lambda q: sdf_cone(q, radius, half)), order


def shape_bounds(shape):
    """(lo, hi) of the shape in the sculpt's space."""
    if shape["kind"] in ("Mesh", "Prism"):
        return shape["points"].min(axis=0), shape["points"].max(axis=0)
    kind, s = shape["kind"], shape["scale"]
    if kind == "Cube":
        e = shape["size"] / 2.0 * s
    elif kind == "Sphere":
        e = shape["radius"] * s
    elif kind == "Superellipsoid":
        e = np.asarray(shape["size"]) * s
    else:
        r, h = shape["radius"], shape["height"] / 2.0
        local = np.array([r, h + (r if kind == "Capsule" else 0.0), r])
        order = _TO_Y.get(shape["axis"], _TO_Y["Y"])
        e = np.empty(3)
        e[order] = local
        e = e * s
    corners = np.array([[x, y, z] for x in (-e[0], e[0]) for y in (-e[1], e[1]) for z in (-e[2], e[2])])
    placed = corners @ shape["rot"] + shape["t"]
    return placed.min(axis=0), placed.max(axis=0)


# -- a shape's field on the sculpt's grid -----------------------------------------------


def _region(shape, k, lo, voxel, dims):
    """(a0, a1): the grid cells the shape can change -- its box, padded by its Blend -- or None."""
    b_lo, b_hi = shape_bounds(shape)
    a0 = np.maximum(np.floor((b_lo - k - lo) / voxel).astype(int) - 2, 0)
    a1 = np.minimum(np.ceil((b_hi + k - lo) / voxel).astype(int) + 3, dims)
    return (a0, a1) if np.all(a1 > a0) else None


def _prism_on_axes(shape, lo, voxel, a0, a1):
    """A prism lying along the grid's axes on cells a0..a1: its outline's distance once per column
    down its depth, not once per cell. None when it lies across them."""
    rot = shape["rot"]
    axis = np.abs(rot).argmax(axis=1)                 # the grid axis each built axis runs along
    if sorted(axis) != [0, 1, 2] or np.abs(np.abs(rot[np.arange(3), axis]) - 1).max() > 1e-9:
        return None
    u, v, w = shape["uvw"]
    sign = np.sign(rot[np.arange(3), axis])
    # Built coordinate i along its grid axis: (grid - t) . rot[i] = sign * (grid[axis] - t[axis]).
    along = [sign[i] * (lo[axis[i]] + np.arange(a0[axis[i]], a1[axis[i]]) * voxel - shape["t"][axis[i]])
             for i in range(3)]
    gu, gv = np.meshgrid(along[u], along[v], indexing="ij")
    d2 = sdf_polygon(np.stack([gu.ravel(), gv.ravel()], axis=1), shape["loops"]).reshape(gu.shape)
    dz = np.abs(along[w] - (shape["lo"] + shape["hi"]) / 2.0) - (shape["hi"] - shape["lo"]) / 2.0
    d2, dz = d2[:, :, None], dz[None, None, :]
    d = np.hypot(np.maximum(d2, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(d2, dz), 0.0)
    # (u, v, w) order -> the grid's (x, y, z).
    return np.transpose(d, np.argsort([axis[u], axis[v], axis[w]])).astype(np.float32)


def implicit_field(shape, lo, voxel, a0, a1):
    """The shape's signed distance on the grid cells a0..a1, by its formula, a slab at a time."""
    if shape["kind"] == "Prism":
        fast = _prism_on_axes(shape, lo, voxel, a0, a1)
        if fast is not None:
            return fast
    formula, order = _implicit_local(shape)
    ys = lo[1] + np.arange(a0[1], a1[1]) * voxel
    zs = lo[2] + np.arange(a0[2], a1[2]) * voxel
    yz = np.stack(np.meshgrid(ys, zs, indexing="ij"), axis=-1).reshape(-1, 2)
    out = np.empty(tuple(a1 - a0), dtype=np.float32)
    slab = max(1, _BATCH // max(len(yz), 1))
    rot, t = shape["rot"].T, shape["t"]
    for x0 in range(a0[0], a1[0], slab):
        xs = lo[0] + np.arange(x0, min(x0 + slab, a1[0])) * voxel
        p = np.empty((len(xs), len(yz), 3))
        p[:, :, 0] = xs[:, None]
        p[:, :, 1:] = yz[None]
        q = (p.reshape(-1, 3) - t) @ rot
        out[x0 - a0[0]:x0 - a0[0] + len(xs)] = formula(q[:, order]).reshape(len(xs), *out.shape[1:])
    return out


def _pseudo_normals(points, tris):
    """Face, edge and vertex normals for telling a closest point's side (Baerentzen and Aanaes)."""
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    face = np.cross(b - a, c - a)
    face /= np.maximum(_length(face)[:, None], 1e-20)
    vert = np.zeros_like(points)
    for i, (p, q, r) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
        u, v = q - p, r - p
        angle = np.arccos(np.clip(np.einsum("ij,ij->i", u, v) / np.maximum(_length(u) * _length(v), 1e-20), -1, 1))
        np.add.at(vert, tris[:, i], face * angle[:, None])
    pairs = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    keys, inverse = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
    edge = np.zeros((len(keys), 3))
    np.add.at(edge, inverse.reshape(-1), np.concatenate([face, face, face]))
    edge_of = inverse.reshape(3, -1).T          # tri -> its edges ab, bc, ca
    return face, edge, edge_of, vert


def _closest_on(a, b, c, p):
    """Barycentric coordinates of the closest point on each triangle (a[i], b[i], c[i]) to p[i]."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(np.abs(denom) > 1e-30, vb / denom, 0.0)
        w = np.where(np.abs(denom) > 1e-30, vc / denom, 0.0)
        out = np.stack([1 - v - w, v, w], axis=1)
        t_ab = np.clip(d1 / np.where(d1 - d3 != 0, d1 - d3, 1), 0, 1)
        t_ac = np.clip(d2 / np.where(d2 - d6 != 0, d2 - d6, 1), 0, 1)
        t_bc = np.clip((d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1), 0, 1)
    zero = np.zeros(len(a))
    regions = [
        ((d1 <= 0) & (d2 <= 0), lambda m: np.tile([1.0, 0.0, 0.0], (m.sum(), 1))),
        ((d3 >= 0) & (d4 <= d3), lambda m: np.tile([0.0, 1.0, 0.0], (m.sum(), 1))),
        ((d6 >= 0) & (d5 <= d6), lambda m: np.tile([0.0, 0.0, 1.0], (m.sum(), 1))),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), lambda m: np.stack([1 - t_ab[m], t_ab[m], zero[m]], axis=1)),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), lambda m: np.stack([1 - t_ac[m], zero[m], t_ac[m]], axis=1)),
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), lambda m: np.stack([zero[m], 1 - t_bc[m], t_bc[m]], axis=1)),
    ]
    done = np.zeros(len(a), dtype=bool)
    for mask, value in regions:
        m = mask & ~done
        if m.any():
            out[m] = value(m)
        done |= m
    return out


def _sites(a, b, c, spacing):
    """(points, triangle of each): where to look a triangle up from. A short triangle by its
    middle; a long one also by points across it, `spacing` apart, so a long thin face (a
    superellipsoid's flat side, a CAD panel) is found from anywhere along it, not only near
    its middle, which may be far from the part nearest a query."""
    sites, owner = [(a + b + c) / 3.0], [np.arange(len(a))]
    longest = np.maximum.reduce([_length(b - a), _length(c - b), _length(a - c)])
    steps = np.clip(np.ceil(longest / spacing).astype(int), 1, 64)
    for n in np.unique(steps[steps > 1]):
        sel = np.flatnonzero(steps == n)
        u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (u + v) <= n
        u, v = (u[keep] / n)[None, :, None], (v[keep] / n)[None, :, None]
        pts = a[sel, None] * (1 - u - v) + b[sel, None] * u + c[sel, None] * v
        sites.append(pts.reshape(-1, 3))
        owner.append(np.repeat(sel, u.shape[1]))
    return np.concatenate(sites), np.concatenate(owner)


def mesh_distance(points, tris, query, normals, spacing=None):
    """Each query point's signed distance to the mesh: exact, among the triangles nearest it.

    The triangles nearest are found by their middles and, with a `spacing`, by points across
    the long ones, that far apart (see _sites).

    The side is the pseudo-normal's at the closest point: the face's inside a triangle, the
    two faces' on an edge, the angle-weighted faces' at a corner -- right for a closed mesh.
    """
    face, edge, edge_of, vert = normals
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    if spacing:
        sites, owner = _sites(a, b, c, spacing)
    else:
        sites, owner = (a + b + c) / 3.0, np.arange(len(tris))
    k = min(NEAREST_TRIS, len(sites))
    _d, near = cKDTree(sites).query(query, k=k)
    near = owner[np.asarray(near).reshape(len(query), k)]
    best = np.full(len(query), np.inf)
    best_tri = np.zeros(len(query), dtype=np.int64)
    best_bary = np.zeros((len(query), 3))
    for j in range(k):
        t = near[:, j]
        bary = _closest_on(a[t], b[t], c[t], query)
        on = bary[:, :1] * a[t] + bary[:, 1:2] * b[t] + bary[:, 2:] * c[t]
        d = _length(on - query)
        better = d < best
        best[better], best_tri[better], best_bary[better] = d[better], t[better], bary[better]
    t, bary = best_tri, best_bary
    on = bary[:, :1] * a[t] + bary[:, 1:2] * b[t] + bary[:, 2:] * c[t]
    zero = bary < 1e-9
    n = face[t].copy()
    one_zero = zero.sum(axis=1) == 1
    if one_zero.any():   # on an edge: the one opposite the zero corner
        which = np.argmax(zero[one_zero], axis=1)            # 0 -> bc, 1 -> ca, 2 -> ab
        n[one_zero] = edge[edge_of[t[one_zero], (which + 1) % 3]]
    two_zero = zero.sum(axis=1) == 2
    if two_zero.any():   # at a corner
        corner = np.argmax(~zero[two_zero], axis=1)
        n[two_zero] = vert[tris[t[two_zero], corner]]
    side = np.einsum("ij,ij->i", query - on, n)
    return np.where(side < 0.0, -best, best)


def mesh_field(shape, lo, voxel, dims, reach):
    """(a0, a1, values): a mesh's signed distance on the grid cells a0..a1, or None when it
    has no inside (it is open).

    Exact within `reach` of its surface. Further out, the distance to the nearest exact cell
    plus that cell's own, and the side by flooding: what the outside reaches from the grid's
    edge without crossing the surface is outside, the rest inside.
    """
    points, tris = shape["points"], shape["tris"]
    normals = _pseudo_normals(points, tris)
    if not is_closed(points, tris):
        return None
    # Its own grid, on the sculpt's lattice but round the whole mesh: clipped to the sculpt's,
    # a mesh bigger than the form would have its inside reach the edge, and flood as outside.
    lo_m, hi_m = points.min(axis=0) - reach - 2 * voxel, points.max(axis=0) + reach + 2 * voxel
    i0 = np.floor((lo_m - lo) / voxel).astype(int)
    i1 = np.ceil((hi_m - lo) / voxel).astype(int) + 1
    sub = i1 - i0
    sub_lo = lo + i0 * voxel
    # Cells near the surface: those it passes through (points sampled on it, half a voxel
    # apart), grown by its reach.
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    longest = np.maximum.reduce([_length(b - a), _length(c - b), _length(a - c)])
    steps = np.clip(np.ceil(longest / (0.5 * voxel)).astype(int), 1, 256)
    occupied = np.zeros(tuple(sub), dtype=bool)
    for n in np.unique(steps):
        sel = np.flatnonzero(steps == n)
        u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (u + v) <= n
        u, v = (u[keep] / n)[None, :, None], (v[keep] / n)[None, :, None]
        for start in range(0, len(sel), max(1, _BATCH // len(u[0]))):
            part = sel[start:start + max(1, _BATCH // len(u[0]))]
            pts = (a[part, None] * (1 - u - v) + b[part, None] * u + c[part, None] * v).reshape(-1, 3)
            cell = np.rint((pts - sub_lo) / voxel).astype(np.int64)
            occupied[cell[:, 0], cell[:, 1], cell[:, 2]] = True
    grow = int(np.ceil(reach / voxel))
    band = ndimage.binary_dilation(occupied, structure=ndimage.generate_binary_structure(3, 1), iterations=grow)
    grid = sub_lo + np.argwhere(band) * voxel
    values = np.full(tuple(sub), np.inf)
    # Long faces looked up from points two cells apart: as flat as one cell apart (a squarish
    # superellipsoid's side to 2 mm), at about half the extra cost; three cells misses again.
    values[band] = mesh_distance(points, tris, grid, normals, spacing=2 * voxel)
    # The side of the rest by flooding: regions of cells off the surface, touching the edge or not.
    labels, count = ndimage.label(~band)
    edge_labels = np.unique(np.concatenate([labels[[0, -1], :, :].ravel(), labels[:, [0, -1], :].ravel(),
                                            labels[:, :, [0, -1]].ravel()]))
    outside = np.isin(labels, edge_labels[edge_labels > 0])
    inside = (labels > 0) & ~outside
    # A mesh wound inside out says the surface's outside is in: the flood decides.
    touching = ndimage.binary_dilation(outside) & band
    if touching.any() and np.median(values[touching]) < 0:
        values = -values
    far, nearest = ndimage.distance_transform_edt(~band, return_indices=True)
    off = ~band
    near_vals = np.abs(values[tuple(n[off] for n in nearest)])
    values[off] = np.where(inside[off], -1.0, 1.0) * (far[off] * voxel + near_vals)
    a0, a1 = np.maximum(i0, 0), np.minimum(i1, dims)
    if not np.all(a1 > a0):
        return a0, a1, np.zeros((0, 0, 0), dtype=np.float32)
    return a0, a1, values[a0[0] - i0[0]:a1[0] - i0[0], a0[1] - i0[1]:a1[1] - i0[1],
                          a0[2] - i0[2]:a1[2] - i0[2]].astype(np.float32)


def is_closed(points, tris):
    """Whether the mesh is closed: every edge, once its duplicate points are welded, has two faces."""
    size = float(np.ptp(points, axis=0).max()) or 1.0
    keys = np.round(points / (size * 1e-7)).astype(np.int64)
    _u, weld = np.unique(keys, axis=0, return_inverse=True)
    t = weld.reshape(-1)[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    if not len(t):
        return False
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _e, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


# -- fusing ------------------------------------------------------------------------------


def _orient(verts, faces):
    """Faces wound outward (positive volume), and smooth area-weighted vertex normals."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        faces = faces[:, ::-1]
        b, c = c, b
    cross = np.cross(b - a, c - a)
    normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normals, faces[:, k], cross)
    normals /= np.maximum(_length(normals)[:, None], 1e-20)
    return np.ascontiguousarray(faces), normals


def grid_of(shapes, rows, resolution):
    """(lo, hi, voxel, dims, capped): the grid the shapes are fused on, round the added shapes'
    box padded by the largest Blend and three cells; None with nothing added."""
    adds = [s for s, r in zip(shapes, rows) if s is not None and r["op"] == "Add"]
    if not adds:
        return None
    boxes = [shape_bounds(s) for s in adds]
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    blend = max((max(float(r["blend"]), 0.0) for r in rows), default=0.0)
    size = float((hi - lo).max()) or 1.0
    voxel = size / max(int(resolution), 4)
    lo = lo - blend - 3 * voxel
    hi = hi + blend + 3 * voxel
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    capped = int(np.prod(dims)) > MAX_VOXELS
    if capped:
        voxel *= (np.prod(dims) / MAX_VOXELS) ** (1.0 / 3.0)
        dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    return lo, hi, voxel, dims, capped


def field_note(shapes, rows, used, resolution, points):
    """The field the mesh was made from, as JSON, for a renderer to draw it exactly; None when a
    shape fused has no formula (a mesh, a prism).

    In the mesh's own space: lo and hi (the box the field is meshed in: there is no surface
    outside it), voxel (its cell: the mesh lies within half of one of the surface), check (the
    CRC-32 of the mesh's points as float32: a mesh changed since no longer matches) and shapes,
    in the order they are joined, each as read_shape gives it (kind, rot: rows its axes, t,
    scale, and its sizes) with its row's op and blend. The joins and formulas are this
    module's: smooth_union, smooth_subtract and smooth_intersect, sdf_box, sdf_sphere,
    sdf_cylinder, sdf_capsule, sdf_cone and sdf_superellipsoid (size: its three half extents, ew and
    ns its exponents), a round's radius scaled by its mean (_implicit_local).
    """
    picked = [(shapes[i], rows[i]) for i in used]
    if not picked or any(s is None or s["kind"] not in FORMULA for s, _ in picked):
        return None
    grid = grid_of(shapes, rows, resolution)
    if grid is None:
        return None
    lo, hi, voxel, _dims, _capped = grid
    out = []
    for shape, row in picked:
        item = {"kind": shape["kind"], "rot": shape["rot"].reshape(-1).tolist(), "t": shape["t"].tolist(),
                "scale": np.asarray(shape["scale"], dtype=np.float64).tolist(),
                "op": row["op"], "blend": max(float(row["blend"]), 0.0)}
        for key in ("size", "radius", "height", "axis", "ew", "ns"):
            if key in shape:
                item[key] = shape[key]
        out.append(item)
    check = zlib.crc32(np.ascontiguousarray(points, dtype=np.float32).tobytes())
    return json.dumps({"lo": lo.tolist(), "hi": hi.tolist(), "voxel": float(voxel), "check": check, "shapes": out})


def fuse(shapes, rows, resolution):
    """(verts, faces, normals, notes, used) of the shapes joined by their rows' ops.

    shapes[i] is row i's shape as read_shape gives it (or None); verts is None when there is
    no surface. `used` are the rows whose shape went into the result.
    """
    notes, used = [], []
    grid = grid_of(shapes, rows, resolution)
    if grid is None:
        return None, None, None, ["add a shape under Shapes"], used
    lo, hi, voxel, dims, capped = grid
    if capped:
        notes.append(f"resolution capped at {int(dims.max())} cells")
    # Every cell starts far from everything; each shape changes only the cells it can reach
    # (its box padded by its Blend), so a small shape costs little on a big form.
    volume = np.full(tuple(dims), _FAR, dtype=np.float32)
    started = False
    for i, (shape, row) in enumerate(zip(shapes, rows)):
        name = Sdf.Path(row["mesh"]).name if row["mesh"] else f"row {i}"
        if shape is None:
            notes.append(f"{name}: skipped, not a shape")
            continue
        if not started and row["op"] != "Add":
            notes.append(f"{name}: skipped, nothing above to {row['op'].lower()}")
            continue
        k = max(float(row["blend"]), 0.0)
        if shape["kind"] == "Mesh":
            got = mesh_field(shape, lo, voxel, dims, reach=k + EXACT_BAND * voxel)
            if got is None:
                notes.append(f"{name}: skipped, not closed (no inside)")
                continue
            a0, a1, d = got
        else:
            region = _region(shape, k, lo, voxel, dims)
            a0, a1 = region if region is not None else (np.zeros(3, int), np.zeros(3, int))
            d = implicit_field(shape, lo, voxel, a0, a1) if region is not None else None
        sl = tuple(slice(int(x0), int(x1)) for x0, x1 in zip(a0, a1))
        if row["op"] == "Intersect":
            # Only where both are: everything outside this shape's reach goes.
            kept = volume[sl].copy() if d is not None else None
            volume.fill(_FAR)
            if d is not None and d.size:
                volume[sl] = smooth_intersect(kept, d, k)
        elif d is not None and d.size:
            volume[sl] = _JOIN[row["op"]](volume[sl], d, k)
        started = True
        used.append(i)
    np.nan_to_num(volume, copy=False, nan=_FAR, posinf=_FAR, neginf=-_FAR)   # a degenerate shape: no surface of its own
    if not started or volume.min() >= 0 or volume.max() <= 0:
        return None, None, None, notes + ["no surface: everything is cut away"], used
    try:
        verts, faces, _n, _v = marching_cubes(volume, 0.0, spacing=(voxel, voxel, voxel), allow_degenerate=False)
    except RuntimeError:   # skimage finds no crossing (a surface only touching the grid's cells)
        return None, None, None, notes + ["no surface: everything is cut away"], used
    verts = verts.astype(np.float64) + lo
    faces, normals = _orient(verts, faces.astype(np.int64))
    return verts, faces, normals, notes, used


# -- the chunk ---------------------------------------------------------------------------


def _rows(node):
    return node.get_param(LIST, chunk.is_inst(chunk.ListGroup))


def _cell(node, name, i):
    return _rows(node).get_indexed_param(name, i)


def _row(node, i):
    return {n: _cell(node, n, i).value for n in _COLUMNS}


def _out_path(node):
    text = (node.get_param("prim_path").value or "").strip()
    if not text or not Sdf.Path.IsValidPathString(text) or not Sdf.Path(text).IsAbsolutePath():
        return None
    return Sdf.Path(text)


def sync_rows(node, found):
    """One row per shape, in their order: a row kept for a shape still there, a new one Add."""
    rows = _rows(node)
    current = [_row(node, i) for i in range(rows.size)]
    wanted = [str(p) for p in found]
    if [r["mesh"] for r in current] == wanted:
        return
    by_path = {r["mesh"]: r for r in current}
    blend = float(node.get_param("blend").value)
    with chunk.change_block():
        rows.size = len(wanted)
        for i, path in enumerate(wanted):
            old = by_path.get(path, {"op": "Add", "blend": blend})
            _cell(node, "mesh", i).value = path
            _cell(node, "op", i).value = old["op"]
            _cell(node, "blend", i).value = float(old["blend"])


def _key_of(shape):
    if shape is None:
        return 0
    if shape["kind"] in ("Mesh", "Prism"):
        tag = zlib.crc32(np.ascontiguousarray(shape["points"]).tobytes())
        return zlib.crc32(np.ascontiguousarray(shape.get("tris", np.zeros(0))).tobytes(), tag)
    return hash(repr({k: (v.round(9).tolist() if isinstance(v, np.ndarray) else v) for k, v in shape.items()}))


def _result(node, stage, out_path, found):
    rows = [_row(node, i) for i in range(_rows(node).size)]
    final = node.get_param("detail").value == "Final"
    resolution = int(node.get_param("final_resolution" if final else "resolution").value)
    cache = UsdGeom.XformCache()
    by_path = {str(p): read_shape(stage, p, out_path, cache) for p in found}
    shapes = [by_path.get(r["mesh"]) for r in rows]
    key = (repr(rows), resolution, tuple(_key_of(s) for s in shapes))
    cached = _CACHE.get(id(node))
    if cached is not None and cached[0] == key:
        return cached[1]
    result = fuse(shapes, rows, resolution)
    verts, used = result[0], result[4]
    note = field_note(shapes, rows, used, resolution, verts) if verts is not None else None
    result = (*result, note)
    _CACHE[id(node)] = (key, result)
    return result


def _write_mesh(stage, out_path, verts, faces, normals):
    for parent in reversed(out_path.GetPrefixes()[:-1]):
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Xform.Define(stage, parent)
    mesh = UsdGeom.Mesh.Define(stage, out_path)
    if verts is None:
        mesh.GetPointsAttr().Set(Vt.Vec3fArray())
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray())
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray())
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray())
        return
    vt = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, dtype=np.float32))
    mesh.GetPointsAttr().Set(vt)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.reshape(-1), dtype=np.int32)))
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(vt))


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    if not _HAS_DEPS:
        readout.value = "needs scipy and scikit-image"
        logger.warning("SDF Sculpt %s: %s", node.name, readout.value)
        return
    out_path = _out_path(node)
    if out_path is None:
        readout.value = "give the sculpt a valid prim path, e.g. /sculpt"
        return
    stage = node.get_stage()
    ours = [_cell(node, "mesh", i).value for i in range(_rows(node).size)]
    found = find_shapes(stage, node.get_param("shapes_path").value, out_path, ours)
    sync_rows(node, found)
    verts, faces, normals, notes, used, note = _result(node, stage, out_path, found)
    _write_mesh(stage, out_path, verts, faces, normals)
    prim = stage.GetPrimAtPath(out_path)
    if note:
        prim.SetCustomDataByKey(FIELD_KEY, note)
    elif prim.HasCustomDataKey(FIELD_KEY):
        prim.ClearCustomDataByKey(FIELD_KEY)
    if node.get_param("remove").value:
        for i in used:
            stage.OverridePrim(_row(node, i)["mesh"]).SetActive(False)
    done = [f"{len(faces)} triangles ({node.get_param('detail').value.lower()}) at {out_path}"] if verts is not None else []
    readout.value = "; ".join(notes + done) or "point Shapes at shapes"


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    flags = chunk.ChunkFlags.ParamFlags
    chunk_api = chunk.Chunk("SDF Sculpt")
    shapes = chunk.ListGroup(LIST, "Shapes List",
                             tooltip="One row per shape under Shapes, joined in order to what the rows above made.\n"
                                     "Filled in from the shapes found; set each one's Op and Blend.")
    shapes.add_params([
        chunk.LineEdit("mesh", "Shape", tooltip="The shape this row joins in. Filled in from Shapes."),
        chunk.Menu("op", "Op", menu_items=OPS, default_value="Add",
                   tooltip="Add: joined on. Subtract: carved out of what is above.\n"
                           "Intersect: only where it and what is above both are."),
        chunk.Slider("blend", "Blend", default_value=0.1, min_value=0.0, max_value=2.0,
                     tooltip="How far the join is rounded: a fillet, a soft groove, a rounded cut. 0: sharp."),
    ])
    shapes.size = 0
    chunk_api.add_params([
        chunk.LineEdit("shapes_path", "Shapes", default_value="/sculpt_shapes", flags=_LABELED | flags.PRIM_SELECTION,
                       tooltip="The shapes to fuse: a prim with shapes under it (Shape's Cube, Sphere, Cylinder,\n"
                               "Cone, Capsule, or meshes), or the shapes. Comma-separate several.\n"
                               "Their order there is the order they are joined in."),
        chunk.LineEdit("prim_path", "Prim Path", default_value="/sculpt", flags=_LABELED,
                       tooltip="The fused mesh to make, e.g. /Creature/body."),
        chunk.Checkbox("remove", "Remove Shapes", default_value=True,
                       tooltip="Deactivate the shapes fused, so only the fused mesh goes on downstream.\n"
                               "Off: they stay, to see and move in the viewport."),
        chunk.Slider("blend", "New Blend", default_value=0.1, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="The Blend a new row starts with."),
        chunk.Menu("detail", "Detail", menu_items=DETAILS, default_value="Preview", flags=_LABELED,
                   tooltip="Preview: meshed at Resolution, quick to change.\n"
                           "Final: meshed at Final Resolution, for an export or a render."),
        chunk.Slider("resolution", "Resolution", default_value=64, min_value=8, max_value=256, is_int=True,
                     flags=_LABELED, tooltip="Preview: cells along the form's longest side."),
        chunk.Slider("final_resolution", "Final Resolution", default_value=200, min_value=16, max_value=400,
                     is_int=True, flags=_LABELED, tooltip="Final: cells along the form's longest side."),
        shapes,
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="merge",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2", "scikit-image>=0.22,<1"],
        description="""
        Fuses shapes into one mesh: each a signed distance field, added, subtracted or
        intersected in turn, with a Blend rounding each join, then meshed once.

        Build the form from Shape's Cube, Sphere, Cylinder, Cone and Capsule (exact fields) or
        any closed mesh, placed with Transform chunks, and point Shapes at them. The list fills
        itself, one row per shape in their order: set each row's Op (Add, Subtract, Intersect)
        and Blend. Meshed at Resolution while you work, at Final Resolution with Detail on
        Final. Remove Shapes (on) takes the shapes fused out, so only the fused mesh goes on.
        """,
    )
