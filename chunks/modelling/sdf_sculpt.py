"""SDF Sculpt chunk: fuse shapes into one mesh, as signed distance fields added, cut away and blended.

The quick way is the sculpt's own shapes: + Cube, + Sphere, + Superellipsoid, + Cylinder,
+ Cone, + Torus, + Curve each add a row to the Shapes List, a shape with no chunk or prim of
its own. Each row is the shape's Form, its Translate, Rotate and Scale (a Scale of 1 is a shape
one unit across), how it joins (Op, Blend, Blend Mode: a smooth fillet or a flat chamfer), and
what is done to it: Bevel rounds its edges, Thickness hollows it to a shell that deep, Inflate
grows it, Mirror X/Y/Z adds its mirror image across the sculpt's own axes. A Curve is a tube
along a cubic Bezier (Curve: its four points, in the shape's own frame), Radius at its start
and Radius End at its end; a Torus's tube is Radius thick. The row being edited (Edit Shape,
-1 the last) has a transform handle in the viewport; the part of the mesh each shape made
lights under the mouse, and a click on it edits that shape. Name a row (ear, mug) to know
it by; each row folds to one line, its name first. While a handle is dragged the mesh is
rough (DRAG_RESOLUTION, no Reduce), to keep up; it is meshed in full when it is let go.

Shapes from the stage work too, as rows of Form Mesh:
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

A shape found under Shapes gets a Mesh row, Add, at the end of the list, and keeps its Op,
Blend and the rest while it stays; a shape that goes loses its row. A Mesh row's Translate,
Rotate and Scale move the shape on from where it stands, about its middle.

Only the result is a mesh (marching cubes): at Resolution cells along its longest side while
you work, at Final Resolution with Detail on Final, for an export. Its points are then put on
the true surface (snap_to_surface), and Reduce takes up to that share of its triangles away,
flat sides first (quadric-error decimation, as Poly Reduce), as much as keeps it within a
cell (REDUCE_TOLERANCE) of that surface: a flat side is a few big triangles, a curve keeps
its detail. It is closed triangles with smooth
normals. With Remove Shapes on, the shapes fused are deactivated, so only the fused
mesh goes on down the network; turn it off to see and move them in the viewport.

When every shape fused has a formula (the sculpt's own shapes, a Shape-chunk shape, a
Superellipsoid), the mesh carries the field itself as a note
(customData `sdf:field`, see field_note), so a renderer can draw the exact surface instead of
the triangles.
"""

from __future__ import annotations

import json
import logging
import zlib

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt

from usd_chunks import chunk
from usd_chunks.gizmo import runtime as chunk_gizmo

try:
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    _HAS_DEPS = True
except ImportError:  # pragma: no cover - only on a machine without the wheels
    ndimage = cKDTree = marching_cubes = None
    _HAS_DEPS = False

try:
    import fast_simplification
except ImportError:  # pragma: no cover - Reduce then says so, and the mesh stays as meshed
    fast_simplification = None

logger = logging.getLogger(f"usd_chunks.{__name__}")

LIST = "shapes"
OPS = ["Add", "Subtract", "Intersect"]
DETAILS = ["Preview", "Final"]
#: What a row is: a shape of the sculpt's own, or Mesh, a shape on the stage (the Shape column).
FORMS = ["Mesh", "Cube", "Sphere", "Superellipsoid", "Cylinder", "Cone", "Torus", "Curve"]
#: How a join is rounded: a round fillet, or a flat 45-degree chamfer.
BLEND_MODES = ["Smooth", "Chamfer"]
_TRANSLATE = ("tx", "ty", "tz")
_ROTATE = ("rx", "ry", "rz")
_SCALE = ("sx", "sy", "sz")
_MIRROR = ("mirror_x", "mirror_y", "mirror_z")
_COLUMNS = ("name", "form", "on", "material", "color", "mesh", "op", "blend", "blend_mode", *_TRANSLATE, *_ROTATE, *_SCALE,
            "ew", "ns", "radius", "radius_end", "curve", "bevel", "shell", "inflate", *_MIRROR)
#: How the parts' materials come out: face subsets of the one mesh, or a mesh each.
PARTS = ["Subsets", "Meshes"]
#: The subsets' family: what UsdShade binds a material to a subset by.
MATERIAL_FAMILY = "materialBind"
#: A row's Colour before it is given one: it then says nothing about the faces' colour.
DEFAULT_COLOR = (0.7, 0.7, 0.7)
#: Faces no row with a Material or a Colour is nearest to, as a subset or mesh name.
REST = "rest"
#: A new Curve: an S in the shape's own frame, from its foot to its top.
CURVE = "0,-0.5,0  0.35,-0.15,0  -0.35,0.15,0  0,0.5,0"
#: Cells along the longest side while a handle is dragged (chunk.preview_cook): a third of
#: Resolution at most, and no Reduce, so the mesh keeps up with the mouse. Full on release.
DRAG_RESOLUTION = 56
#: Segments a Curve is followed along (its tube's distance: to the nearest of them).
CURVE_SEGMENTS = 24
#: The shape prims with a formula of their own (the Shape chunk's, less Plane: it has no inside).
IMPLICIT = ("Cube", "Sphere", "Cylinder", "Cone", "Capsule")
#: Shapes a Bevel rounds: those with edges, shrunk by it and grown back round.
BEVELLED = ("Cube", "Sphere", "Superellipsoid", "Cylinder", "Cone")
#: The note Profile Solid leaves on its mesh: the exact prism it is (see profile_solid.prism_data).
PRISM_KEY = "sdf:prism"
#: The note Superellipsoid leaves on its mesh: the exact superellipsoid it is (see superellipsoid.shape_data).
SUPER_KEY = "sdf:superellipsoid"
#: The shapes with a formula: the shape prims, a Superellipsoid's mesh, and the sculpt's own.
FORMULA = (*IMPLICIT, "Superellipsoid", "Torus", "Curve")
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
    # Weighted, not b + (a - b) h: with b _FAR that keeps a whole, where float32 would round it
    # to a sixteenth (a far cell next to a shape's own).
    return h * a + (1.0 - h) * b - k * h * (1.0 - h)


def smooth_subtract(a, b, k):
    """`a` with `b` carved out, the cut's edge rounded over k."""
    if k <= 0:
        return np.maximum(a, -b)
    h = np.clip(0.5 - 0.5 * (a + b) / k, 0.0, 1.0)
    return (1.0 - h) * a - h * b + k * h * (1.0 - h)          # weighted: see smooth_union


def smooth_intersect(a, b, k):
    """max(a, b), rounded over k: only where both are, its edges soft."""
    if k <= 0:
        return np.maximum(a, b)
    h = np.clip(0.5 - 0.5 * (b - a) / k, 0.0, 1.0)
    return h * a + (1.0 - h) * b + k * h * (1.0 - h)          # weighted: see smooth_union


_HALF = float(np.sqrt(0.5))


def chamfer_union(a, b, k):
    """min(a, b), the meeting cut flat at 45 degrees over k (hg_sdf's fOpUnionChamfer)."""
    if k <= 0:
        return np.minimum(a, b)
    return np.minimum(np.minimum(a, b), (a + b - k) * _HALF)


def chamfer_intersect(a, b, k):
    """max(a, b), its edges cut flat over k."""
    if k <= 0:
        return np.maximum(a, b)
    return np.maximum(np.maximum(a, b), (a + b + k) * _HALF)


def chamfer_subtract(a, b, k):
    """`a` with `b` carved out, the cut's edge chamfered over k."""
    return chamfer_intersect(a, -b, k)


_JOIN = {"Add": smooth_union, "Subtract": smooth_subtract, "Intersect": smooth_intersect}
_CHAMFER = {"Add": chamfer_union, "Subtract": chamfer_subtract, "Intersect": chamfer_intersect}


def join_of(row):
    """The row's join: its Op, rounded as its Blend Mode says."""
    return (_CHAMFER if row.get("blend_mode") == "Chamfer" else _JOIN)[row["op"]]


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


def sdf_torus(q, ring, radius):
    """A ring round Y: its tube's middle `ring` from the axis, the tube `radius` thick."""
    return np.hypot(np.hypot(q[:, 0], q[:, 2]) - ring, q[:, 1]) - radius


def bezier(ctrl, t):
    """Points on the cubic Bezier through ctrl (4 x 3) at parameters t."""
    t = np.asarray(t, dtype=np.float64)[:, None]
    u = 1.0 - t
    return u * u * u * ctrl[0] + 3 * u * u * t * ctrl[1] + 3 * u * t * t * ctrl[2] + t * t * t * ctrl[3]


#: Points a bin of sdf_tube holds, about: a bin is skipped by every piece that cannot be nearest.
TUBE_BIN = 512


def _to_pieces(q, a, e):
    """(distance, h): q's (n x 3) distance to each straight piece a + h e, h in 0..1 (n x pieces)."""
    d = q[:, None, :] - a[None, :, :]
    h = np.clip(np.einsum("npk,pk->np", d, e) / np.maximum(np.einsum("pk,pk->p", e, e), 1e-30), 0.0, 1.0)
    v = d - h[:, :, None] * e[None, :, :]
    return np.sqrt(np.einsum("npk,npk->np", v, v)), h


def sdf_tube(q, ctrl, r0, r1, segments=CURVE_SEGMENTS):
    """A tube along the cubic Bezier ctrl, r0 thick at its start and r1 at its end: the distance
    to the nearest of `segments` straight pieces of it, less the radius there.

    Many points are put in bins, and a piece is worked out only in the bins where it can be the
    nearest (its distance from the bin's middle, less the bin's half diagonal and its radius,
    under the most any piece can be there): a long cable lying across its box costs the cells
    near it, not the box's. The same answer as working out every piece everywhere."""
    knots = bezier(ctrl, np.linspace(0.0, 1.0, segments + 1))
    a, e = knots[:-1], np.diff(knots, axis=0)
    ends = r0 + (r1 - r0) * np.arange(segments + 1) / segments
    best = np.full(len(q), np.inf)
    if len(q) < 4 * TUBE_BIN:
        everywhere = np.arange(len(q))
        todo = [everywhere] * segments
    else:
        lo, hi = q.min(axis=0), q.max(axis=0)
        size = max(float(np.prod(np.maximum(hi - lo, 1e-9)) * TUBE_BIN / len(q)) ** (1.0 / 3.0), 1e-9)
        span = np.floor((hi - lo) / size).astype(np.int64) + 1
        cells = np.minimum(np.floor((q - lo) / size).astype(np.int64), span - 1)
        which = (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]        # every bin, empty ones too
        bins = np.stack(np.unravel_index(np.arange(int(np.prod(span))), tuple(span)), axis=1)
        dist, _h = _to_pieces(lo + (bins + 0.5) * size, a, e)
        half = size * np.sqrt(3.0) / 2.0
        r_min, r_max = np.minimum(ends[:-1], ends[1:]), np.maximum(ends[:-1], ends[1:])
        most = (dist + half - r_min).min(axis=1)                      # every point in the bin is at most this
        can = dist - half - r_max <= most[:, None]                     # bins x pieces: may be the nearest there
        todo = [np.flatnonzero(can[which, i]) for i in range(segments)]
    for i in range(segments):
        at = todo[i]
        if not len(at):
            continue
        here = q[at]
        h = np.clip(((here - a[i]) @ e[i]) / max(float(e[i] @ e[i]), 1e-30), 0.0, 1.0)
        r = r0 + (r1 - r0) * (i + h) / segments
        best[at] = np.minimum(best[at], _length(here - a[i] - h[:, None] * e[i]) - r)
    return best


def parse_curve(text):
    """A Curve's four points from its text ('x,y,z  x,y,z  x,y,z  x,y,z'); the default S if it
    does not read as four."""
    try:
        values = [float(v) for v in (text or "").replace(",", " ").split()]
    except ValueError:
        values = []
    if len(values) != 12:
        values = [float(v) for v in CURVE.replace(",", " ").split()]
    return np.asarray(values, dtype=np.float64).reshape(4, 3)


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


def row_matrix(row, pivot=(0.0, 0.0, 0.0)):
    """A row's Translate, Rotate and Scale about `pivot`, as transform.py composes them (scale,
    rotate X then Y then Z, then move), as a numpy 4x4 in Gf's row-vector convention."""
    t = Gf.Vec3d(*(float(row[n]) for n in _TRANSLATE))
    r = [float(row[n]) for n in _ROTATE]
    s = Gf.Vec3d(*(float(row[n]) for n in _SCALE))
    p = Gf.Vec3d(*(float(v) for v in pivot))
    turn = (Gf.Rotation(Gf.Vec3d(1, 0, 0), r[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), r[1])
            * Gf.Rotation(Gf.Vec3d(0, 0, 1), r[2]))
    m = (Gf.Matrix4d().SetTranslate(-p) * Gf.Matrix4d().SetScale(s) * Gf.Matrix4d().SetRotate(turn)
         * Gf.Matrix4d().SetTranslate(p) * Gf.Matrix4d().SetTranslate(t))
    return np.asarray(m, dtype=np.float64)


def _is_still(row):
    """Whether a row's Translate, Rotate and Scale leave a shape where it is."""
    return (all(float(row[n]) == 0.0 for n in (*_TRANSLATE, *_ROTATE))
            and all(float(row[n]) == 1.0 for n in _SCALE))


def row_shape(row):
    """A row of the sculpt's own (any Form but Mesh) as a shape, as read_shape gives one: one
    unit across at a Scale of 1, its middle at its Translate."""
    m = row_matrix(row)
    a = m[:3, :3]
    scale = np.maximum(np.linalg.norm(a, axis=1), 1e-9)
    shape = {"kind": row["form"], "rot": a / scale[:, None], "t": m[3, :3].copy(), "scale": scale}
    form = row["form"]
    if form == "Cube":
        shape["size"] = 1.0
    elif form == "Sphere":
        shape["radius"] = 0.5
    elif form == "Superellipsoid":
        shape.update(size=[0.5, 0.5, 0.5], ew=max(float(row["ew"]), 0.02), ns=max(float(row["ns"]), 0.02))
    elif form in ("Cylinder", "Cone"):
        shape.update(radius=0.5, height=1.0, axis="Y")
    elif form == "Torus":
        radius = min(max(float(row["radius"]), 1e-4), 0.5)
        shape.update(radius=radius, ring=0.5 - radius)
    elif form == "Curve":
        shape.update(ctrl=parse_curve(row["curve"]), r0=max(float(row["radius"]), 1e-4),
                     r1=max(float(row["radius_end"]), 1e-4))
    else:
        return None
    return shape


def _local_box(shape):
    """(lo, hi): a formula shape's box in its own frame, Scale applied."""
    kind, s = shape["kind"], np.asarray(shape["scale"], dtype=np.float64)
    if kind == "Curve":
        c, r = shape["ctrl"] * s, max(shape["r0"], shape["r1"]) * float(np.cbrt(np.prod(s)))
        return c.min(axis=0) - r, c.max(axis=0) + r
    if kind == "Cube":
        e = shape["size"] / 2.0 * s
    elif kind == "Sphere":
        e = shape["radius"] * s
    elif kind == "Superellipsoid":
        e = np.asarray(shape["size"]) * s
    elif kind == "Torus":
        out = shape["ring"] + shape["radius"]
        e = np.array([out, shape["radius"], out]) * s
    else:
        r, h = shape["radius"], shape["height"] / 2.0
        local = np.array([r, h + (r if kind == "Capsule" else 0.0), r])
        order = _TO_Y.get(shape["axis"], _TO_Y["Y"])
        e = np.empty(3)
        e[order] = local
        e = e * s
    return -e, e


def bevel(shape, amount):
    """The shape with its edges rounded over `amount`: shrunk by it each way, then grown back
    round (its distance less `amount`). Unchanged for shapes with no edges to round."""
    if amount <= 0 or shape is None or shape["kind"] not in BEVELLED:
        return shape
    _lo, half = _local_box(shape)
    factor = np.maximum(half - amount, 1e-4 * np.maximum(half, 1e-9)) / np.maximum(half, 1e-12)
    return {**shape, "scale": np.asarray(shape["scale"], dtype=np.float64) * factor, "bevel": float(amount)}


def mirrored(shape):
    """The shape and its mirror images across the sculpt's axes its Mirror names: each a
    reflection of the last (X, then those and Y, then those and Z)."""
    out = [shape]
    for axis, on in enumerate(shape.get("mirror") or ()):
        if not on:
            continue
        flip = np.ones(3)
        flip[axis] = -1.0
        more = []
        for s in out:
            copy = {**s, "rot": s["rot"] * flip[None, :], "t": s["t"] * flip}
            if "points" in s:
                copy["points"] = s["points"] * flip
            more.append(copy)
        out += more
    return out


def read_shape(stage, path, out_path, cache, extra=None):
    """A shape as a dict, in the sculpt's space, or None when it is not one.

    Implicit shapes: kind, rot (3x3, rows the shape's axes), t, scale (per axis) and their
    sizes. Meshes: kind 'Mesh', points and triangles. `extra`, a numpy 4x4, moves it on
    within the sculpt's space (a Mesh row's Translate, Rotate and Scale).
    """
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    m = _to_sculpt(stage, prim, out_path, cache)
    if extra is not None:
        m = m @ extra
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
    """(formula, axis order): the shape's distance in its own frame, scale applied, less its Bevel."""
    formula, order = _implicit_raw(shape)
    amount = float(shape.get("bevel", 0.0))
    if amount > 0:
        return (lambda q: formula(q) - amount), order
    return formula, order


def _implicit_raw(shape):
    kind, s = shape["kind"], shape["scale"]
    if kind == "Torus":
        # Scaled unevenly, a bound: the distance in its unscaled frame times its least scale.
        s3 = np.asarray(s, dtype=np.float64)
        return (lambda q: sdf_torus(q / s3, shape["ring"], shape["radius"]) * float(s3.min())), [0, 1, 2]
    if kind == "Curve":
        s3 = np.asarray(s, dtype=np.float64)
        ctrl, mean = shape["ctrl"] * s3, float(np.cbrt(np.prod(s3)))
        return (lambda q: sdf_tube(q, ctrl, shape["r0"] * mean, shape["r1"] * mean)), [0, 1, 2]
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


def _bounds_one(shape):
    if shape["kind"] in ("Mesh", "Prism"):
        return shape["points"].min(axis=0), shape["points"].max(axis=0)
    lo, hi = _local_box(shape)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    placed = corners @ shape["rot"] + shape["t"]
    return placed.min(axis=0), placed.max(axis=0)


def shape_bounds(shape):
    """(lo, hi) of the shape in the sculpt's space: its mirror images too, grown by its Bevel
    (it was shrunk by it) and its Inflate."""
    boxes = [_bounds_one(s) for s in mirrored(shape)]
    pad = float(shape.get("bevel", 0.0)) + max(float(shape.get("inflate", 0.0)), 0.0)
    return np.min([b[0] for b in boxes], axis=0) - pad, np.max([b[1] for b in boxes], axis=0) + pad


def finish(d, shape):
    """A shape's distance with its Inflate (grown by it) and Thickness (hollowed to a shell that
    deep, its outside where it was) done to it."""
    inflate, shell = float(shape.get("inflate", 0.0)), float(shape.get("shell", 0.0))
    if inflate:
        d = d - inflate
    if shell > 0:
        d = np.maximum(d, -d - shell)
    return d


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


def implicit_field(shape, lo, voxel, a0, a1, reach=None):
    """The shape's signed distance on the grid cells a0..a1, by its formula, a slab at a time;
    the nearest of it and its mirror images.

    With reach (a length: the Blend and a few cells), each mirror image is worked out only
    within reach of its own box, and the cells past it are left _FAR: the box of a pair of
    cups holds the gap between them, where neither changes anything."""
    copies = mirrored(shape)
    if reach is None or len(copies) == 1:
        out = None
        for one in copies:
            d = _implicit_one(one, lo, voxel, a0, a1)
            out = d if out is None else np.minimum(out, d)
        return out
    out = np.full(tuple(a1 - a0), _FAR, dtype=np.float32)
    pad = reach + float(shape.get("bevel", 0.0)) + max(float(shape.get("inflate", 0.0)), 0.0)
    for one in copies:
        b_lo, b_hi = _bounds_one(one)
        b0 = np.maximum(np.floor((b_lo - pad - lo) / voxel).astype(int), a0)
        b1 = np.minimum(np.ceil((b_hi + pad - lo) / voxel).astype(int) + 1, a1)
        if np.any(b1 <= b0):
            continue
        sl = tuple(slice(int(x0 - y0), int(x1 - y0)) for x0, x1, y0 in zip(b0, b1, a0))
        out[sl] = np.minimum(out[sl], _implicit_one(one, lo, voxel, b0, b1))
    return out


def _implicit_one(shape, lo, voxel, a0, a1):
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


def _extent(shapes, rows):
    """(lo, hi): the box the result can fill, or (None, None) when it is empty. Adds grow it;
    an Intersect shrinks it to that shape's box, as nothing outside it is kept -- a lamp
    intersected last with a whole car's silhouettes gets cells round the lamp only."""
    lo = hi = None
    for shape, row in zip(shapes, rows):
        if shape is None or not row.get("on", True) or row["op"] == "Subtract" or (lo is None and row["op"] != "Add"):
            continue
        b_lo, b_hi = shape_bounds(shape)
        if row["op"] == "Add":
            lo = b_lo if lo is None else np.minimum(lo, b_lo)
            hi = b_hi if hi is None else np.maximum(hi, b_hi)
        else:
            lo, hi = np.maximum(lo, b_lo), np.minimum(hi, b_hi)
            if np.any(hi <= lo):
                return None, None
    return lo, hi


def grid_of(shapes, rows, resolution):
    """(lo, hi, voxel, dims, capped): the grid the shapes are fused on, round the box the result
    can fill (_extent) padded by the largest Blend and three cells; None when it is empty."""
    lo, hi = _extent(shapes, rows)
    if lo is None:
        return None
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
    module's: smooth_union, smooth_subtract and smooth_intersect (chamfer_* when chamfer),
    sdf_box, sdf_sphere, sdf_cylinder, sdf_capsule, sdf_cone, sdf_superellipsoid (size: its three
    half extents, ew and ns its exponents), sdf_torus (ring, radius) and sdf_tube (ctrl: four
    points, r0, r1), a round's radius scaled by its mean (_implicit_local). Then, when there: less
    bevel; mirror (per axis: the nearest of it and its reflections across the sculpt's axes,
    see mirrored); less inflate; shell (max(d, -d - shell)), see finish.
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
                "op": row["op"], "blend": max(float(row["blend"]), 0.0),
                "chamfer": row.get("blend_mode") == "Chamfer"}
        for key in ("size", "radius", "height", "axis", "ew", "ns", "ring", "r0", "r1", "bevel", "shell", "inflate"):
            if key in shape:
                item[key] = shape[key]
        if "ctrl" in shape:
            item["ctrl"] = np.asarray(shape["ctrl"], dtype=np.float64).reshape(-1).tolist()
        if any(shape.get("mirror") or ()):
            item["mirror"] = [bool(v) for v in shape["mirror"]]
        out.append(item)
    check = zlib.crc32(np.ascontiguousarray(points, dtype=np.float32).tobytes())
    return json.dumps({"lo": lo.tolist(), "hi": hi.tolist(), "voxel": float(voxel), "check": check, "shapes": out})


def fuse(shapes, rows, resolution, reduce=0.0):
    """(verts, faces, normals, notes, used) of the shapes joined by their rows' ops.

    shapes[i] is row i's shape as read_shape gives it (or None); verts is None when there is
    no surface. `used` are the rows whose shape went into the result.
    """
    notes, used = [], []
    if not any(s is not None and r["op"] == "Add" and r.get("on", True) for s, r in zip(shapes, rows)):
        return None, None, None, ["add a shape: + Cube, + Sphere, ... or one under Shapes"], used
    grid = grid_of(shapes, rows, resolution)
    if grid is None:
        return None, None, None, ["no surface: everything is cut away"], used
    lo, hi, voxel, dims, capped = grid
    if capped:
        notes.append(f"resolution capped at {int(dims.max())} cells")
    # Every cell starts far from everything; each shape changes only the cells it can reach
    # (its box padded by its Blend), so a small shape costs little on a big form.
    volume = np.full(tuple(dims), _FAR, dtype=np.float32)
    started = False
    for i, (shape, row) in enumerate(zip(shapes, rows)):
        if not row.get("on", True):
            continue
        name = row_name(row, i)
        if shape is None:
            notes.append(f"{name}: skipped, not a shape")
            continue
        if not started and row["op"] != "Add":
            notes.append(f"{name}: skipped, nothing above to {row['op'].lower()}")
            continue
        k = max(float(row["blend"]), 0.0)
        if shape["kind"] == "Mesh":
            grow = max(float(shape.get("inflate", 0.0)), 0.0) + max(float(shape.get("shell", 0.0)), 0.0)
            got = mesh_field(shape, lo, voxel, dims, reach=k + grow + EXACT_BAND * voxel)
            if got is None:
                notes.append(f"{name}: skipped, not closed (no inside)")
                continue
            a0, a1, d = got
        else:
            region = _region(shape, k, lo, voxel, dims)
            a0, a1 = region if region is not None else (np.zeros(3, int), np.zeros(3, int))
            d = implicit_field(shape, lo, voxel, a0, a1, k + 3 * voxel) if region is not None else None
        if d is not None and d.size:
            d = finish(d, shape)
        sl = tuple(slice(int(x0), int(x1)) for x0, x1 in zip(a0, a1))
        join = join_of(row)
        if row["op"] == "Intersect":
            # Only where both are: everything outside this shape's reach goes.
            kept = volume[sl].copy() if d is not None else None
            volume.fill(_FAR)
            if d is not None and d.size:
                volume[sl] = join(kept, d, k)
        elif d is not None and d.size:
            volume[sl] = join(volume[sl], d, k)
        started = True
        used.append(i)
    np.nan_to_num(volume, copy=False, nan=_FAR, posinf=_FAR, neginf=-_FAR)   # a degenerate shape: no surface of its own
    if not started or volume.min() >= 0 or volume.max() <= 0:
        return None, None, None, notes + ["no surface: everything is cut away"], used
    try:
        verts, faces, field_n, _v = marching_cubes(volume, 0.0, spacing=(voxel, voxel, voxel), allow_degenerate=False)
    except RuntimeError:   # skimage finds no crossing (a surface only touching the grid's cells)
        return None, None, None, notes + ["no surface: everything is cut away"], used
    verts = verts.astype(np.float64) + lo
    faces, normals = _orient(verts, faces.astype(np.int64))
    normals = _field_normals(field_n, normals)
    if reduce > 0:
        verts = snap_to_surface(verts, shapes, rows, voxel)
        exact = field_at(verts[:1], shapes, rows) is not None

        def near(points, tris):
            limit = REDUCE_TOLERANCE * voxel
            reach = SNAP_REACH * voxel
            return (np.abs(field_at(points, shapes, rows, reach)).max() <= limit
                    and np.abs(field_at(points[tris].mean(axis=1), shapes, rows, reach)).max() <= limit)

        less, fewer, area_n, said = reduce_mesh(verts, faces, reduce, near if exact else None)
        if said:
            notes.append(said)
        if area_n is not None:
            verts, faces = less, fewer
            if exact:   # a collapse puts its point where the planes it joins cross: back on the surface
                verts = snap_to_surface(verts, shapes, rows, voxel)
            normals = _field_normals(_gradient_at(volume, (verts - lo) / voxel), area_n)
    return verts, faces, normals, notes, used


def field_at(points, shapes, rows, reach=None):
    """The fused field at points, from the shapes' formulas joined as fuse joins them (not the
    grid's interpolation of it); None when a shape fused has no formula (a triangle mesh).

    With reach (a length), a shape is worked out only at the points within reach of its box
    grown by its Blend, as fuse fills only the cells it can change: beyond that an Add or a
    Subtract leaves the field as it is. Far cheaper on a mesh's points, each near a few shapes
    only; an Intersect, which clears everything outside it, is worked out everywhere."""
    value = np.full(len(points), _FAR)
    started = False
    for shape, row in zip(shapes, rows):
        if shape is None or not row.get("on", True) or (not started and row["op"] != "Add"):
            continue
        if shape["kind"] == "Mesh":
            return None
        k = max(float(row["blend"]), 0.0)
        at = slice(None)
        if reach is not None and row["op"] != "Intersect":
            b_lo, b_hi = shape_bounds(shape)
            pad = k + reach
            at = np.flatnonzero(np.all((points >= b_lo - pad) & (points <= b_hi + pad), axis=1))
            started = True
            if not len(at):
                continue
        here = points[at]
        d = None
        for one in mirrored(shape):
            formula, order = _implicit_local(one)
            got = formula(((here - one["t"]) @ one["rot"].T)[:, order])
            d = got if d is None else np.minimum(d, got)
        value[at] = join_of(row)(value[at], finish(d, shape), k)
        started = True
    return value if started else None


#: Newton steps snap_to_surface takes, each at most this share of a cell.
SNAP_STEPS = 3
_SNAP_LIMIT = 0.5
#: How near (in cells) a shape's box a point must be for field_at to work the shape out there
#: when snapping: past the cells fuse fills for it (two), and the steps the snap takes.
SNAP_REACH = 4.0
#: A step shorter than this share of a cell leaves a point snapped: it takes no more.
SNAP_DONE = 1e-4


def snap_to_surface(verts, shapes, rows, voxel):
    """The meshed points moved onto the fused surface itself (Newton steps along the formulas'
    gradient, each at most half a cell): marching cubes leaves a flat side rippled by its
    cells, and a flat side made flat is one a Reduce takes down to a few triangles at no cost.
    As they were when a shape has no formula.

    Each shape is worked out only near its box (field_at's reach), and the field and its six
    nudges for the gradient in one call a step."""
    if field_at(verts[:1], shapes, rows) is None:
        return verts
    p = verts.copy()
    n = len(p)
    h = 1e-3 * voxel
    nudge = np.concatenate([np.zeros((1, 3)), h * np.eye(3), -h * np.eye(3)])
    reach = SNAP_REACH * voxel
    cap = _SNAP_LIMIT * voxel
    still = np.arange(n)            # the points not on the surface yet
    for _step in range(SNAP_STEPS):
        here = p[still]
        m = len(here)
        both = field_at((here[None, :, :] + nudge[:, None, :]).reshape(-1, 3), shapes, rows, reach).reshape(7, m)
        f = both[0]
        grad = ((both[1:4] - both[4:7]) / (2 * h)).T
        g2 = np.einsum("ij,ij->i", grad, grad)
        move = (f / np.maximum(g2, 1e-12))[:, None] * grad
        move *= np.minimum(1.0, cap / np.maximum(_length(move), 1e-30))[:, None]
        move[g2 <= 1e-12] = 0.0
        p[still] = here - move
        # Where the step left was tiny the point is on it: the next steps go to the rest only.
        still = still[_length(move) > SNAP_DONE * voxel]
        if not len(still):
            break
    return p


def _gradient_at(volume, cells):
    """The field's gradient at points given in grid cells (fractional), by central differences
    of its trilinear interpolation: the normals of points marching cubes did not put there."""
    grad = np.empty_like(cells)
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = 0.5
        up = ndimage.map_coordinates(volume, (cells + step).T, order=1, mode="nearest")
        down = ndimage.map_coordinates(volume, (cells - step).T, order=1, mode="nearest")
        grad[:, axis] = up - down
    return grad


def _field_normals(field_n, area_n):
    """The field's own gradient as the normals: smooth on a glossy surface, where normals averaged
    from marching cubes' triangles show the grid's steps. Turned outward (as the triangles face);
    the triangles' own where the gradient vanishes."""
    n = np.asarray(field_n, dtype=np.float64)
    length = _length(n)
    good = length > 1e-12
    n[good] /= length[good, None]
    if np.einsum("ij,ij->i", n[good], area_n[good]).sum() < 0:
        n = -n
    n[~good] = area_n[~good]
    return n


# -- the chunk ---------------------------------------------------------------------------

# The dots to click a shape by: a handle type usd_chunks may not have yet. Without it, Edit
# Shape picks the row the handle is on.
try:
    from usd_chunks.gizmo.types import GIZMO_TYPES as _GIZMO_TYPES

    _HAS_POINTS_HANDLE = "points" in _GIZMO_TYPES
except ImportError:  # pragma: no cover - an older usd_chunks
    _HAS_POINTS_HANDLE = False

# The row's move at the start of a handle drag, {id(chunk): Gf.Matrix4d}.
_DRAG_START: dict = {}


def _rows(node):
    return node.get_param(LIST, chunk.is_inst(chunk.ListGroup))


def _cell(node, name, i):
    return _rows(node).get_indexed_param(name, i)


def _row(node, i):
    return {n: _cell(node, n, i).value for n in _COLUMNS}


def _set_row(node, i, values):
    for name, value in values.items():
        cell = _cell(node, name, i)
        if cell.value != value:
            cell.value = value


def row_name(row, i):
    """A row's shape in a word or two: its Name, else its Form and number, or its Mesh's name."""
    if (row.get("name") or "").strip():
        return row["name"].strip()
    if row["form"] == "Mesh":
        return Sdf.Path(row["mesh"]).name if row["mesh"] and Sdf.Path.IsValidPathString(row["mesh"]) else f"row {i}"
    return f"{row['form']} {i}"


def _defaults(node, form):
    """A new row of `form`: at the sculpt's middle, one unit across, Add, the New Blend."""
    return {"name": "", "form": form, "on": True, "material": "", "color": DEFAULT_COLOR, "mesh": "", "op": "Add", "blend": float(node.get_param("blend").value),
            "blend_mode": "Smooth", **{n: 0.0 for n in (*_TRANSLATE, *_ROTATE)}, **{n: 1.0 for n in _SCALE},
            "ew": 0.3, "ns": 0.3, "radius": 0.15 if form == "Torus" else 0.1, "radius_end": 0.1, "curve": CURVE,
            "bevel": 0.0, "shell": 0.0, "inflate": 0.0, **{n: False for n in _MIRROR}}


def _out_path(node):
    text = (node.get_param("prim_path").value or "").strip()
    if not text or not Sdf.Path.IsValidPathString(text) or not Sdf.Path(text).IsAbsolutePath():
        return None
    return Sdf.Path(text)


def sync_rows(node, found):
    """A Mesh row for each shape found under Shapes: kept, with its settings, while the shape is
    there; a new one, Add, at the end. The sculpt's own rows stay as they are."""
    rows = _rows(node)
    current = [_row(node, i) for i in range(rows.size)]
    wanted = [str(p) for p in found]
    keep = [(i, r) for i, r in enumerate(current) if r["form"] != "Mesh" or not r["mesh"] or r["mesh"] in wanted]
    have = {r["mesh"] for _i, r in keep if r["form"] == "Mesh"}
    new = [p for p in wanted if p not in have]
    if len(keep) == len(current) and not new:
        return
    with chunk.change_block():
        rows.size = len(keep) + len(new)
        for j, (i, r) in enumerate(keep):
            if i != j:
                _set_row(node, j, r)
        for j, path in enumerate(new, start=len(keep)):
            _set_row(node, j, {**_defaults(node, "Mesh"), "mesh": path})


def _key_of(shape):
    if shape is None:
        return 0
    if shape["kind"] in ("Mesh", "Prism"):
        tag = zlib.crc32(np.ascontiguousarray(shape["points"]).tobytes())
        return zlib.crc32(np.ascontiguousarray(shape.get("tris", np.zeros(0))).tobytes(), tag)
    return hash(repr({k: (v.round(9).tolist() if isinstance(v, np.ndarray) else v) for k, v in shape.items()}))


def _mesh_pivot(base):
    """Where a Mesh row turns and scales about: the middle of its shape's box."""
    lo, hi = _bounds_one(base)
    return (lo + hi) / 2.0


def shape_of(stage, row, out_path, cache, by_path):
    """A row's shape, as read_shape gives one, with its Bevel, Thickness, Inflate and Mirror; None
    when it has none (a Mesh row whose shape is gone or is not one)."""
    if row["form"] == "Mesh":
        base = by_path.get(row["mesh"])
        if base is None or _is_still(row):
            shape = base
        else:
            shape = read_shape(stage, row["mesh"], out_path, cache, extra=row_matrix(row, _mesh_pivot(base)))
    else:
        shape = row_shape(row)
    if shape is None:
        return None
    shape = bevel(shape, float(row["bevel"]))
    shape = {**shape, "shell": max(float(row["shell"]), 0.0), "inflate": float(row["inflate"])}
    if shape["kind"] != "Mesh":   # a triangle mesh's mirror image would overlap it: not one closed mesh
        shape["mirror"] = [bool(row[n]) for n in _MIRROR]
    return shape


def shape_distance(shape, points):
    """How far points are from a shape's surface (unsigned), its Bevel, Mirror, Inflate and
    Thickness done; a triangle mesh's by its nearest point."""
    if shape["kind"] == "Mesh":
        return np.abs(cKDTree(shape["points"]).query(points)[0] - float(shape.get("inflate", 0.0)))
    best = None
    for one in mirrored(shape):
        formula, order = _implicit_local(one)
        d = formula(((points - one["t"]) @ one["rot"].T)[:, order])
        best = d if best is None else np.minimum(best, d)
    return np.abs(finish(best, shape))


def owners(shapes, rows, verts, faces):
    """The row each triangle is the surface of: the shape it lies nearest, by its middle -- an
    added shape's skin, a subtracted one's cut. -1 where no shape is on."""
    middles = verts[faces].mean(axis=1)
    best = np.full(len(faces), np.inf)
    out = np.full(len(faces), -1, dtype=np.int64)
    for i, (shape, row) in enumerate(zip(shapes, rows)):
        if shape is None or not row.get("on", True):
            continue
        d = shape_distance(shape, middles)
        nearer = d < best
        best[nearer], out[nearer] = d[nearer], i
    return out


def _dressed(row):
    """Whether a row says what its faces are: a Material, or a Colour of its own."""
    color = tuple(round(float(c), 4) for c in (row.get("color") or DEFAULT_COLOR))
    return bool((row.get("material") or "").strip()) or color != DEFAULT_COLOR


def dress(shapes, rows, verts, faces):
    """The row each triangle takes its Material and Colour from: the nearest shape with one
    (owners), so a cut or a groove with neither is its neighbour's. -1 with none at all."""
    return owners([s if _dressed(r) else None for s, r in zip(shapes, rows)], rows, verts, faces)


def _part_name(row):
    return Tf.MakeValidIdentifier((row.get("material") or "").strip()) if (row.get("material") or "").strip() else ""


def _colors(rows, whose):
    table = np.asarray([tuple(r.get("color") or DEFAULT_COLOR) for r in rows] + [DEFAULT_COLOR], dtype=np.float32)
    return table[np.where(whose >= 0, whose, len(rows))]


def write_parts(stage, out_path, verts, faces, normals, rows, whose, mode):
    """The parts the rows' Materials make: face subsets (family materialBind) of the mesh at
    out_path, named for them, or (Meshes) a mesh each under out_path, an Xform; a face no
    Material is nearest to goes in REST. Each face is coloured its row's Colour
    (primvars:displayColor), so the parts show before any material is bound."""
    names = [_part_name(r) for r in rows] + [""]
    face_names = np.asarray(names, dtype=object)[np.where(whose >= 0, whose, len(rows))]
    colors = _colors(rows, whose)
    groups = {}
    for i, name in enumerate(face_names):
        groups.setdefault(name, []).append(i)
    if mode == "Meshes":
        for parent in reversed(out_path.GetPrefixes()[:-1]):
            if not stage.GetPrimAtPath(parent):
                UsdGeom.Xform.Define(stage, parent)
        UsdGeom.Xform.Define(stage, out_path)
        for name, picked in groups.items():
            picked = np.asarray(picked)
            used, local = np.unique(faces[picked], return_inverse=True)
            child = out_path.AppendChild(name or REST)
            _write_mesh(stage, child, verts[used], local.reshape(-1, 3), normals[used])
            _color_faces(UsdGeom.Mesh(stage.GetPrimAtPath(child)), colors[picked])
        return len(groups)
    _write_mesh(stage, out_path, verts, faces, normals)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(out_path))
    _color_faces(mesh, colors)
    count = 0
    for name, picked in groups.items():
        if not name:
            continue
        UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, Vt.IntArray(picked), MATERIAL_FAMILY,
                                        UsdGeom.Tokens.nonOverlapping)
        count += 1
    if count:
        UsdGeom.Subset.SetFamilyType(mesh, MATERIAL_FAMILY, UsdGeom.Tokens.nonOverlapping)
    return count


def _color_faces(mesh, colors):
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                                                     UsdGeom.Tokens.uniform)
    primvar.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors, dtype=np.float32)))


def _result(node, stage, out_path, found):
    rows = [_row(node, i) for i in range(_rows(node).size)]
    final = node.get_param("detail").value == "Final"
    resolution = int(node.get_param("final_resolution" if final else "resolution").value)
    amount = float(node.get_param("reduce").value)
    if chunk.preview_cook(node):   # a handle is dragged: rough, and cooked in full on release
        resolution, amount = min(resolution, max(DRAG_RESOLUTION, resolution // 3)), 0.0
    cache = UsdGeom.XformCache()
    by_path = {str(p): read_shape(stage, p, out_path, cache) for p in found}
    shapes = [shape_of(stage, r, out_path, cache, by_path) if r["on"] else None for r in rows]
    key = (repr(rows), resolution, amount, tuple(_key_of(s) for s in shapes))
    cached = _CACHE.get(id(node))
    if cached is not None and cached[0] == key:
        return cached[1]
    result = fuse(shapes, rows, resolution, reduce=amount)
    verts, used = result[0], result[4]
    note = field_note(shapes, rows, used, resolution, verts) if verts is not None else None
    result = (*result, note)
    _CACHE[id(node)] = (key, result, {"shapes": shapes, "rows": rows})
    return result


def is_manifold(faces):
    """Whether every edge has two triangles: a collapse across a sharp crease can pinch two
    sheets together on one edge, and then the mesh is closed no longer."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _u, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(len(counts)) and bool(np.all(counts == 2))


def unpinch(points, faces):
    """(points, faces) with each pinch undone: where two sheets of the surface touch on one edge
    (an edge of four triangles), the edge's points are split, one for each sheet, by the fans
    of triangles round them that hold together through edges of two. None when one is left."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    keys, counts = np.unique(edges, axis=0, return_counts=True)
    bad = keys[counts != 2]
    if not len(bad):
        return points, faces
    good = {tuple(k) for k in keys[counts == 2].tolist()}
    points, faces = list(map(tuple, points)), faces.copy()
    for v in np.unique(bad):
        around = np.flatnonzero((faces == v).any(axis=1))
        parent = {int(f): int(f) for f in around}

        def root(f):
            while parent[f] != f:
                parent[f] = parent[parent[f]]
                f = parent[f]
            return f

        by_edge = {}
        for f in around:
            for w in faces[f]:
                if w != v and tuple(sorted((int(v), int(w)))) in good:
                    by_edge.setdefault(int(w), []).append(int(f))
        for pair in by_edge.values():
            if len(pair) == 2:
                parent[root(pair[0])] = root(pair[1])
        groups = {}
        for f in around:
            groups.setdefault(root(int(f)), []).append(int(f))
        for members in list(groups.values())[1:]:     # the first keeps the point; the rest a copy each
            points.append(points[v])
            for f in members:
                faces[f][faces[f] == v] = len(points) - 1
    points = np.asarray(points, dtype=np.float64)
    return (points, faces) if is_manifold(faces) else None


#: Shares tried below Reduce, from the most, when a try pinches the mesh or strays from the surface.
_REDUCE_TRIES = (0.0, 0.03, 0.05, 0.1, 0.15, 0.25, 0.4)
#: How far a reduced mesh may stray from the true surface, in cells (when the shapes have formulas).
REDUCE_TOLERANCE = 1.0


def reduce_mesh(verts, faces, amount, near=None):
    """(verts, faces, normals, note) with up to `amount` of the triangles taken away by
    quadric-error edge collapses (fast_simplification, as Poly Reduce): flat sides first, down
    to a few big triangles, curves and edges last. Unchanged with an amount of 0, or without
    the library.

    Each try is checked: it must stay closed (a collapse across a sharp crease or a thin part
    can pinch it, an edge of four triangles: unpinch splits it) and, given `near(points, triangles)`, near the true surface.
    The first that is, from the most, is kept; with none, the mesh as it was.
    """
    if amount <= 0 or verts is None or len(faces) < 64:
        return verts, faces, None, None
    if fast_simplification is None:
        return verts, faces, None, "Reduce: needs fast-simplification"
    points = np.ascontiguousarray(verts, dtype=np.float64)
    tris = np.ascontiguousarray(faces, dtype=np.int64).astype(np.int32)
    for less in _REDUCE_TRIES:
        share = min(amount, 0.99) - less
        if share <= 0:
            break
        out, got = fast_simplification.simplify(points, tris, target_reduction=float(share), agg=7.0)
        got = np.asarray(got, dtype=np.int64)
        out = np.asarray(out, dtype=np.float64)
        if len(got) >= 4 and not is_manifold(got):
            fixed = unpinch(out, got)
            if fixed is None:
                continue
            out, got = fixed
        if len(got) >= 4 and (near is None or near(out, got)):
            got, normals = _orient(out, got)
            return out, got, normals, None
    return verts, faces, None, "Reduce: left as meshed, reducing pinched it or strayed from the surface"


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


def _row_label(row, i) -> str:
    """A row in one line, for its folded header: '2  Sphere 2  Subtract  smooth 0.1'."""
    text = f"{i}  {row_name(row, i)}  {row['op']}"
    if float(row["blend"]) > 0:
        text += f"  {row['blend_mode'].lower()} {float(row['blend']):.2g}"
    return text if row["on"] else text + "  (off)"


def _label_rows(node) -> None:
    rows = _rows(node)
    for i, group in enumerate(getattr(rows, "proxy_params", ())[: rows.size]):
        label = _row_label(_row(node, i), i)
        if group.label != label:
            group.label = label


def _relabel(owner, notice, sender):
    _label_rows(owner)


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
    ours = [_cell(node, "mesh", i).value for i in range(_rows(node).size) if _cell(node, "form", i).value == "Mesh"]
    found = find_shapes(stage, node.get_param("shapes_path").value, out_path, ours)
    sync_rows(node, found)
    _label_rows(node)
    verts, faces, normals, notes, used, note = _result(node, stage, out_path, found)
    rows = [_row(node, i) for i in range(_rows(node).size)]
    mode = node.get_param("parts").value
    parts = 0
    if verts is not None and any(_dressed(r) and r["on"] for r in rows):
        extra = _CACHE[id(node)][2]
        if "dress" not in extra:
            extra["dress"] = dress(extra["shapes"], extra["rows"], verts, faces)
        parts = write_parts(stage, out_path, verts, faces, normals, rows, extra["dress"], mode)
        if mode == "Meshes":
            note = None    # the field is the whole form's, and no one mesh is it
    else:
        _write_mesh(stage, out_path, verts, faces, normals)
    if parts:
        notes = [*notes, f"{parts} {'meshes' if mode == 'Meshes' else 'material subsets'}"]
    prim = stage.GetPrimAtPath(out_path)
    if note:
        prim.SetCustomDataByKey(FIELD_KEY, note)
    elif prim.HasCustomDataKey(FIELD_KEY):
        prim.ClearCustomDataByKey(FIELD_KEY)
    if node.get_param("remove").value:
        for i in used:
            row = _row(node, i)
            if row["form"] == "Mesh":
                stage.OverridePrim(row["mesh"]).SetActive(False)
    done = [f"{len(faces)} triangles ({node.get_param('detail').value.lower()}) at {out_path}"] if verts is not None else []
    readout.value = "; ".join(notes + done) or "add a shape: + Cube, + Sphere, ..."


# -- the viewport: a dot on each shape, a handle on the one being edited -----------------


def _active(node):
    """The row the viewport edits: Edit Shape, or the last one when it is -1 (or past the end)."""
    n = _rows(node).size
    if not n:
        return None
    i = int(node.get_param("active").value)
    return n - 1 if i < 0 or i >= n else i


def _handle_row(gizmo):
    """The row a handle is for: 'move_3' is row 3's; the dots, 'pick', no row's."""
    try:
        kind, i = gizmo.rsplit("_", 1)
        return kind, int(i)
    except ValueError:
        return gizmo, None


def _pivot(node, i):
    """Where row i turns and scales about, before its own move: its Mesh's middle, else the
    sculpt's origin (a shape of the sculpt's own is built about it, then moved). None: no shape."""
    row = _row(node, i)
    if row["form"] != "Mesh":
        return (0.0, 0.0, 0.0)
    out_path = _out_path(node)
    if not row["mesh"] or out_path is None or not Sdf.Path.IsValidPathString(row["mesh"]):
        return None
    base = read_shape(node.get_stage(), row["mesh"], out_path, UsdGeom.XformCache())
    return None if base is None else tuple(float(v) for v in _mesh_pivot(base))


def _gf_matrix(row, pivot):
    return Gf.Matrix4d(row_matrix(row, pivot).tolist())


def _middle(node, i):
    """Where row i's shape is: its pivot, moved by its Translate."""
    pivot = _pivot(node, i)
    if pivot is None:
        return None
    row = _row(node, i)
    return tuple(float(p) + float(row[n]) for p, n in zip(pivot, _TRANSLATE))


def gizmos(node):
    """A dot on each shape, to click it into Edit Shape, and a transform handle on that one."""
    i = _active(node)
    if i is None:
        return []
    out = []
    if _HAS_POINTS_HANDLE:
        out.append(chunk.Gizmo("pick", type="points", label="Shapes", anchor="prim_path", driver=["active"],
                               editmode="onChunkSelection"))
    out.append(chunk.Gizmo(f"move_{i}", type="transform", label=row_name(_row(node, i), i), anchor="prim_path",
                           driver=[f"{LIST}.{n}[{i}]" for n in (*_TRANSLATE, *_ROTATE, *_SCALE)]))
    return out


def gizmo_points(node, gizmo):
    """The dots: one at each row's shape, in the sculpt's space (its mesh's own)."""
    if gizmo != "pick":
        return None
    middles = [_middle(node, i) for i in range(_rows(node).size)]
    return np.asarray([m if m is not None else (0.0, 0.0, 0.0) for m in middles], dtype=np.float64).reshape(-1, 3)


def gizmo_elements(node, gizmo):
    """What each dot stands for: the part of the mesh its shape made, lit whole under the mouse
    and when picked, and picked by a click anywhere on it."""
    if gizmo != "pick":
        return None
    held = _CACHE.get(id(node))
    if held is None or held[1][0] is None:
        return None
    verts, faces = held[1][0], held[1][1]
    extra = held[2]
    if "owners" not in extra:
        extra["owners"] = owners(extra["shapes"], extra["rows"], verts, faces)
    whose = extra["owners"]
    keep = whose >= 0
    return "faces", verts, np.full(int(keep.sum()), 3), faces[keep].reshape(-1), whose[keep]


def gizmo_picked(node, gizmo):
    """The dot lit: the shape being edited."""
    if gizmo != "pick":
        return None
    i = _active(node)
    return [] if i is None else [i]


def gizmo_offset(node, gizmo):
    """A shape's handle sits at its middle."""
    kind, i = _handle_row(gizmo)
    if kind != "move" or i is None or i >= _rows(node).size:
        return None
    return _middle(node, i)


def _drag_started(owner, notice, sender):
    i = _active(owner)
    if i is not None:
        pivot = _pivot(owner, i)
        if pivot is not None:
            _DRAG_START[id(owner)] = _gf_matrix(_row(owner, i), pivot)


def _drag_finished(owner, notice, sender):
    _DRAG_START.pop(id(owner), None)


def gizmo_changed(node, gizmo, value):
    """A dot clicked: its shape goes into Edit Shape. The handle: turned into the row's
    Translate, Rotate and Scale."""
    kind, i = _handle_row(gizmo)
    if kind == "pick":
        text = value[0] if isinstance(value, (list, tuple)) else value
        ids = [j for j in chunk_gizmo.parse_points(str(text)) if 0 <= j < _rows(node).size]
        if ids:
            node.get_param("active").value = ids[-1]
        return True
    if kind != "move" or i is None or i >= _rows(node).size:
        return False
    pivot = _pivot(node, i)
    out_path = _out_path(node)
    if pivot is None or out_path is None:
        return False
    prim = node.get_stage().GetPrimAtPath(out_path)
    local = UsdGeom.Xformable(prim).GetLocalTransformation() if prim else Gf.Matrix4d(1.0)
    change = Gf.Matrix4d(value) * local.GetInverse()
    start = _DRAG_START.get(id(node)) or _gf_matrix(_row(node, i), pivot)
    parts = chunk_gizmo.decompose(start * change, pivot=pivot)
    with chunk.change_block():
        for names, part in ((_TRANSLATE, "translate"), (_ROTATE, "rotate"), (_SCALE, "scale")):
            for name, component in zip(names, parts[part]):
                _cell(node, name, i).value = float(component)
    return True


# -- adding and taking away shapes ---------------------------------------------------------


def _adder(form):
    def add(owner, notice, sender):
        rows = _rows(owner)
        with chunk.change_block():
            rows.size = rows.size + 1
            _set_row(owner, rows.size - 1, _defaults(owner, form))
            owner.get_param("active").value = -1
    return add


#: The shapes a button adds.
ADDABLE = [f for f in FORMS if f != "Mesh"]
_ADD = {form: _adder(form) for form in ADDABLE}


def _remove_shape(owner, notice, sender):
    """Take the row being edited away (a Mesh row comes back while its shape is under Shapes:
    turn it off instead)."""
    i = _active(owner)
    if i is None:
        return
    rows = _rows(owner)
    with chunk.change_block():
        for j in range(i, rows.size - 1):
            _set_row(owner, j, _row(owner, j + 1))
        rows.size = rows.size - 1
        owner.get_param("active").value = -1


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED

#: What the node says about the viewport.
HOW = ("+ a shape, then move it with its handle (W move, E rotate, R scale)\n"
       "Click a shape on the mesh to edit it; name it in its row")


def main():
    flags = chunk.ChunkFlags.ParamFlags
    groups = chunk.ChunkFlags.GroupFlags
    chunk_api = chunk.Chunk("SDF Sculpt")
    buttons = {form: chunk.Button(f"add_{form.lower()}", f"+ {form}") for form in ADDABLE}
    remove = chunk.Button("remove_shape", "Remove Shape",
                          tooltip="Take the shape being edited (Edit Shape) out of the list.")
    fold = getattr(groups, "FOLD_ROWS", groups.NONE)
    shapes = chunk.ListGroup(LIST, "Shapes List",
                             tooltip="One shape per row, joined in order to what the rows above made.\n"
                                     "+ buttons add the sculpt's own; shapes under Shapes come in as Mesh rows.",
                             flags=groups.LABELED | groups.FRAMED | groups.LIST | groups.COLLAPSABLE | fold)
    columns = [
        chunk.LineEdit("name", "Name", tooltip="What the shape is: ear, mug, handle. Its row's header and its handle say it.\n"
                                                "Empty: its Form and number."),
        chunk.LineEdit("material", "Material",
                       tooltip="What the shape is made of: plastic, rubber, cord. The faces nearest it go in a\n"
                               "face subset of that name (or a mesh, Materials As Meshes) to bind a material to.\n"
                               "Empty: its faces are its neighbour's (a cut, a groove)."),
        chunk.ColorPicker("color", "Colour", default_value=DEFAULT_COLOR,
                          tooltip="The colour its faces show in the viewport (displayColor), before a material."),
        chunk.Menu("form", "Form", menu_items=FORMS, default_value="Mesh",
                   tooltip="The shape. Mesh: the shape on the stage that Mesh names (found under Shapes)."),
        chunk.Checkbox("on", "On", default_value=True, tooltip="Off: left out, as if it were not there."),
        chunk.LineEdit("mesh", "Mesh", tooltip="Form Mesh: the shape on the stage this row joins in. Filled in from Shapes."),
        chunk.Menu("op", "Op", menu_items=OPS, default_value="Add",
                   tooltip="Add: joined on. Subtract: carved out of what is above.\n"
                           "Intersect: only where it and what is above both are."),
        chunk.Slider("blend", "Blend", default_value=0.1, min_value=0.0, max_value=2.0,
                     tooltip="How far the join is rounded: a fillet, a soft groove, a rounded cut. 0: sharp."),
        chunk.Menu("blend_mode", "Blend Mode", menu_items=BLEND_MODES, default_value="Smooth",
                   tooltip="Smooth: a round fillet. Chamfer: a flat 45-degree cut."),
    ]
    for names, default, lo, hi in ((_TRANSLATE, 0.0, -100.0, 100.0), (_ROTATE, 0.0, -180.0, 180.0),
                                   (_SCALE, 1.0, 0.0, 100.0)):
        columns += [chunk.Slider(n, n.upper(), default_value=default, min_value=lo, max_value=hi) for n in names]
    columns += [
        chunk.Slider("ew", "Squareness Around", default_value=0.3, min_value=0.02, max_value=4.0,
                     tooltip="Superellipsoid: its round across (0 a square, 1 round, 2 a diamond)."),
        chunk.Slider("ns", "Squareness Up", default_value=0.3, min_value=0.02, max_value=4.0,
                     tooltip="Superellipsoid: its round from top to bottom."),
        chunk.Slider("radius", "Radius", default_value=0.1, min_value=0.0, max_value=1.0,
                     tooltip="Torus: its tube's radius. Curve: the tube's radius at its start."),
        chunk.Slider("radius_end", "Radius End", default_value=0.1, min_value=0.0, max_value=1.0,
                     tooltip="Curve: the tube's radius at its end."),
        chunk.LineEdit("curve", "Curve", default_value=CURVE,
                       tooltip="Curve: the Bezier's four points 'x,y,z  x,y,z  x,y,z  x,y,z', in the shape's own\n"
                               "frame (a Scale of 1: one unit across). It starts at the first, ends at the last."),
        chunk.Slider("bevel", "Bevel", default_value=0.0, min_value=0.0, max_value=1.0,
                     tooltip="Rounds the shape's edges over this distance (Cube, Cylinder, Cone, ...)."),
        chunk.Slider("shell", "Thickness", default_value=0.0, min_value=0.0, max_value=1.0,
                     tooltip="Hollows the shape to a shell this thick, its outside where it was. 0: solid.\n"
                             "Subtract a shape from it to see in."),
        chunk.Slider("inflate", "Inflate", default_value=0.0, min_value=-1.0, max_value=1.0,
                     tooltip="Grows the shape by this distance all round (negative shrinks it)."),
        *(chunk.Checkbox(n, f"Mirror {n[-1].upper()}", default_value=False,
                         tooltip="Also its mirror image across the sculpt's own axis (its middle plane).")
          for n in _MIRROR),
    ]
    shapes.add_params(columns)
    shapes.size = 0
    if fold:
        shapes.set_state(chunk.ChunkFlags.State.COLLAPSED)
    chunk_api.add_params([
        chunk.LineEdit("shapes_path", "Shapes", default_value="/sculpt_shapes", flags=_LABELED | flags.PRIM_SELECTION,
                       tooltip="Shapes on the stage to fuse too: a prim with shapes under it (Shape's Cube, Sphere,\n"
                               "Cylinder, Cone, Capsule, or meshes), or the shapes. Comma-separate several.\n"
                               "Each comes in as a Mesh row."),
        chunk.LineEdit("prim_path", "Prim Path", default_value="/sculpt", flags=_LABELED,
                       tooltip="The fused mesh to make, e.g. /Creature/body."),
        chunk.Checkbox("remove", "Remove Shapes", default_value=True,
                       tooltip="Deactivate the stage's shapes fused, so only the fused mesh goes on downstream.\n"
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
        chunk.Slider("reduce", "Reduce", default_value=0.95, min_value=0.0, max_value=0.98, flags=_LABELED,
                     tooltip="At most this share of the meshed triangles is taken away, flat sides first (as\n"
                             "Poly Reduce), and only as much as keeps the mesh within a cell of the true surface.\n"
                             "0: every cell's triangles."),
        chunk.Menu("parts", "Materials As", menu_items=PARTS, default_value="Subsets", flags=_LABELED,
                   tooltip="Subsets: one mesh, a face subset per Material (bind each with Bind Material).\n"
                           "Meshes: a mesh per Material under Prim Path."),
        chunk.Slider("active", "Edit Shape", default_value=-1, min_value=-1, max_value=500, is_int=True,
                     flags=_LABELED, tooltip="The row the viewport's handle moves. -1: the last one."),
        chunk.Label("how", "", default_value=HOW),
        *buttons.values(), remove, shapes,
        chunk.Label("readout", "", default_value=""),
    ])
    for form, button in buttons.items():
        chunk_api.add_callback(_ADD[form], sender=button)
    chunk_api.add_callback(_remove_shape, sender=remove)
    chunk_api.add_callback(_relabel, sender=shapes, notice_alias=chunk.ChunkNoticeAlias.GROUP_CHANGED)
    chunk_api.add_callback(_drag_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_drag_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="merge",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2", "scikit-image>=0.22,<1", "fast-simplification>=0.2,<1"],
        description="""
        Sculpts a form from shapes fused into one mesh: each a signed distance field, added,
        subtracted or intersected in turn, each join rounded (Smooth) or cut flat (Chamfer)
        over its Blend, then meshed once.

        The quick way: + Cube, + Sphere, + Superellipsoid, + Cylinder, + Cone, + Torus, + Curve
        add the sculpt's own shapes, one row each, with no chunks or prims of their own. Move
        the one being edited (Edit Shape, -1 the last) with its transform handle; click a
        shape on the mesh to edit it, and Name it (ear, mug). Each row has its Translate, Rotate, Scale (1: one unit
        across), Bevel (round edges), Thickness (hollow it), Inflate, Mirror X/Y/Z. A Curve is
        a tube along a Bezier (Curve: four points; Radius, Radius End).

        Agents and scripts write the rows: shapes=[{"form": "Superellipsoid", "sx": 2, "sy": 1,
        "sz": 1.2, "ew": 0.3, "ns": 0.3}, {"form": "Sphere", "op": "Subtract", "ty": 0.5,
        "blend": 0.05}, {"form": "Curve", "curve": "0,0,0 0,1,0 1,1,0 1,2,0", "radius": 0.1,
        "mirror_x": true}].

        Shapes on the stage work too: Shape's Cube, Sphere, Cylinder, Cone and Capsule, a
        Superellipsoid, a Profile Solid (exact fields) or any closed mesh, under Shapes, come
        in as Mesh rows. Meshed at Resolution while you work, at Final Resolution with Detail
        on Final. Remove Shapes (on) takes the stage's shapes fused out.
        """,
    )
