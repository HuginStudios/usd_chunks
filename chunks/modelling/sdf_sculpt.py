"""SDF Sculpt chunk: fuse shapes into one mesh, as signed distance fields added, cut away and blended.

The quick way is the sculpt's own shapes: + Cube, + Sphere, + Superellipsoid, + Cylinder,
+ Cone, + Torus, + Curve, + Revolve, + Outline, + Text each add a row to the Shapes List, a shape with no chunk or prim of
its own. Each row is the shape's Form, its Translate, Rotate and Scale (a Scale of 1 is a shape
one unit across), how it joins (Op, Blend, Blend Mode: a smooth fillet or a flat chamfer), and
what is done to it: Bevel rounds its edges, Thickness hollows it to a shell that deep, Inflate
grows it, Mirror X/Y/Z adds its mirror image across the sculpt's own axes, and an Array
(Count copies Step apart, each turned Turn degrees about Turn Axis through Pivot; Count 2 rows of
those Step 2 apart) repeats it: pulls along a cabinet, a ring of legs, a grid of tiles, one
row each. Deform bends the shape itself, along its own Y axis: Twist and Bend (degrees over its
height), Taper (its top narrower), Elongate X/Y/Z (stretched, its rounds kept) and Noise (bumps
Noise Size across, the surface moved up to Noise in and out). Blend Mode Groove cuts a round
channel Blend wide along the seam instead of a fillet; Avoid names rows a Blend keeps off.
Rows one after another with the same Group are fused on their own, then joined as one by the
first's Op and Blend: a handle subtracted whole, a bolt and its washer added as one. An Extrude row
is a region, not a solid: where the surface above passes through its shape, the surface
moves along its normal by Distance (out, or in when negative) -- a slab across a tube makes a
ring that follows the tube, a box on a face a raised panel or a recess; Blend 0 gives a sharp
step, more a soft one. A Curve is a tube
along a cubic Bezier (Curve: its four points, in the shape's own frame), Radius at its start
and Radius End at its end, or a radius on each point ('x,y,z,r') to swell and pinch it; a Torus's tube is Radius thick.
A Revolve spins a profile round its Y axis (Curve: 'r,y' points, distance from the axis and
height, smooth through them, a point given twice a corner): a closed profile a solid, an open
one a wall Radius each side of it -- a pot, a bowl, a vase, a knob, a lampshade. An Outline is a
flat shape pushed through (Curve: 'x,y,r' corners in X and Y, straight between them, each corner
rounded r; Scale Z its depth; loops split by '|', holes inside): a shell's plan, a bracket, a
window. Text is words the same way (Curve: the words, Font: a font file, capitals 1 tall at
Scale 1, Scale Z deep): embossed with Add, engraved with Subtract. Bevel rounds an Outline's or a
Text's face edges and keeps its outline. The row being edited (Edit Shape,
-1 the last) has a transform handle in the viewport; the part of the mesh each shape made
lights under the mouse, and a click on it edits that shape; Ctrl+C there copies it and
Ctrl+V pastes the copy after it, following the mouse until a click. Name a row (ear, mug) to know
it by; each row folds to one line, its name first. While a handle is dragged the mesh is
rough (DRAG_RESOLUTION), to keep up; it is meshed in full when it is let go.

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
you work, at Final Resolution with Detail on Final, for an export. It is closed triangles with
smooth normals, every cell's: for fewer, wire a Poly Reduce below. With Remove Shapes on,
the shapes fused are deactivated, so only the fused
mesh goes on down the network; turn it off to see and move them in the viewport.

When every shape fused has a formula (the sculpt's own shapes, a Shape-chunk shape, a
Superellipsoid), the mesh carries the field itself as a note
(customData `sdf:field`, see field_note), so a renderer can draw the exact surface instead of
the triangles.
"""

from __future__ import annotations

import json
import logging
import os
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

logger = logging.getLogger(f"usd_chunks.{__name__}")

LIST = "shapes"
OPS = ["Add", "Subtract", "Intersect", "Extrude"]
DETAILS = ["Preview", "Final"]
#: What a row is: a shape of the sculpt's own, or Mesh, a shape on the stage (the Shape column).
FORMS = ["Mesh", "Cube", "Sphere", "Superellipsoid", "Cylinder", "Cone", "Torus", "Curve", "Revolve", "Outline",
         "Text"]
#: How a join is rounded: a round fillet, a flat 45-degree chamfer, or a groove: a round channel
#: Blend wide cut along the seam, where the two surfaces meet (a panel line).
BLEND_MODES = ["Smooth", "Chamfer", "Groove"]
_TRANSLATE = ("tx", "ty", "tz")
_ROTATE = ("rx", "ry", "rz")
_SCALE = ("sx", "sy", "sz")
_MIRROR = ("mirror_x", "mirror_y", "mirror_z")
_STEP = ("step_x", "step_y", "step_z")
_STEP2 = ("step2_x", "step2_y", "step2_z")
_PIVOT = ("pivot_x", "pivot_y", "pivot_z")
_ARRAY = ("count", *_STEP, "turn", "turn_axis", *_PIVOT, "count2", *_STEP2)
#: The axes an Array's Turn can spin its copies about.
TURN_AXES = ["X", "Y", "Z"]
_ELONGATE = ("elongate_x", "elongate_y", "elongate_z")
_DEFORM = ("twist", "bend", "taper", *_ELONGATE, "noise", "noise_size")
_COLUMNS = ("name", "form", "on", "group", "material", "color", "mesh", "op", "blend", "blend_mode", "avoid",
            *_TRANSLATE, *_ROTATE, *_SCALE, "ew", "ns", "radius", "radius_end", "curve", "font", "bevel", "shell", "inflate",
            "distance", *_MIRROR, *_ARRAY, *_DEFORM)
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
#: A new Revolve row's profile (radius, height): a vase, open at the top, its wall Radius thick.
PROFILE = "0,-0.5  0.3,-0.5  0.3,-0.5  0.42,-0.15  0.16,0.3  0.24,0.5"
#: Points worked out along each span of a Revolve's profile, smoothed through its points.
PROFILE_STEPS = 12
#: A new Outline row's outline ('x,y,r': a corner, rounded r): a plate, its corners rounded.
OUTLINE = "-0.5,-0.3,0.08  0.5,-0.3,0.08  0.5,0.3,0.08  -0.5,0.3,0.08"
#: A new Text row's words.
TEXT = "Text"
#: Segments a quarter circle of an Outline's rounded corner, or of a letter's curve, is followed by.
ARC_STEPS = 12
#: The most copies an Array makes of one row.
MAX_COPIES = 1024
#: Cells along the longest side while a handle is dragged (chunk.preview_cook): a third of
#: Resolution at most, so the mesh keeps up with the mouse. Full on release.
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
FORMULA = (*IMPLICIT, "Superellipsoid", "Torus", "Curve", "Revolve", "Outline")
#: The note this chunk leaves on its mesh: the field it meshed (see field_note).
FIELD_KEY = "sdf:field"
#: Voxels past which a field is not built (about 1.3 GB of float32 working memory).
MAX_VOXELS = 400 ** 3
#: Grid points past which a sculpt of formula shapes only is fused sparsely (fuse_sparse): its
#: field worked out by an octree only at the cells near its surface, so its cells can be far finer.
SPARSE_FROM = 160 ** 3
#: The most cells along a sparse grid's side, and the most cells near the surface it works out.
MAX_SPARSE_DIM = 4096
MAX_SPARSE_CELLS = 40_000_000
#: How the surface is meshed: marching cubes, or dual contouring (sharp edges kept).
SURFACES = ["Smooth", "Sharp"]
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


def _sharp(k):
    """Whether a Blend is none at all: a number at most 0. A Blend per cell (an array: an Avoid
    fades it) is never taken as none: its 0s are a hair, a sharp join there."""
    return np.ndim(k) == 0 and k <= 0


def _per_cell(k):
    return np.maximum(k, 1e-9) if np.ndim(k) else k


def smooth_union(a, b, k):
    """min(a, b), rounded over k (a polynomial smooth minimum): a fillet where they meet."""
    if _sharp(k):
        return np.minimum(a, b)
    k = _per_cell(k)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    # Weighted, not b + (a - b) h: with b _FAR that keeps a whole, where float32 would round it
    # to a sixteenth (a far cell next to a shape's own).
    return h * a + (1.0 - h) * b - k * h * (1.0 - h)


def smooth_subtract(a, b, k):
    """`a` with `b` carved out, the cut's edge rounded over k."""
    if _sharp(k):
        return np.maximum(a, -b)
    k = _per_cell(k)
    h = np.clip(0.5 - 0.5 * (a + b) / k, 0.0, 1.0)
    return (1.0 - h) * a - h * b + k * h * (1.0 - h)          # weighted: see smooth_union


def smooth_intersect(a, b, k):
    """max(a, b), rounded over k: only where both are, its edges soft."""
    if _sharp(k):
        return np.maximum(a, b)
    k = _per_cell(k)
    h = np.clip(0.5 - 0.5 * (b - a) / k, 0.0, 1.0)
    return h * a + (1.0 - h) * b + k * h * (1.0 - h)          # weighted: see smooth_union


_HALF = float(np.sqrt(0.5))


def chamfer_union(a, b, k):
    """min(a, b), the meeting cut flat at 45 degrees over k (hg_sdf's fOpUnionChamfer)."""
    if _sharp(k):
        return np.minimum(a, b)
    return np.minimum(np.minimum(a, b), (a + b - k) * _HALF)


def chamfer_intersect(a, b, k):
    """max(a, b), its edges cut flat over k."""
    if _sharp(k):
        return np.maximum(a, b)
    return np.maximum(np.maximum(a, b), (a + b + k) * _HALF)


def chamfer_subtract(a, b, k):
    """`a` with `b` carved out, the cut's edge chamfered over k."""
    return chamfer_intersect(a, -b, k)


def groove_cut(d, a, b, k):
    """d, the sharp join of a and b, with a round channel k wide cut along their seam: where both
    surfaces are within k of a cell (the seam's distance, near it: the length of (a, b))."""
    if _sharp(k):
        return d
    return np.maximum(d, k - np.hypot(a, b))


def groove_union(a, b, k):
    """min(a, b), a channel k wide along the line where they meet: a panel line, a seam."""
    return groove_cut(np.minimum(a, b), a, b, k)


def groove_subtract(a, b, k):
    """`a` with `b` carved out, a channel k wide round the cut's rim."""
    return groove_cut(np.maximum(a, -b), a, b, k)


def groove_intersect(a, b, k):
    """max(a, b), a channel k wide along its edges."""
    return groove_cut(np.maximum(a, b), a, b, k)


_JOIN = {"Add": smooth_union, "Subtract": smooth_subtract, "Intersect": smooth_intersect}
_CHAMFER = {"Add": chamfer_union, "Subtract": chamfer_subtract, "Intersect": chamfer_intersect}
_GROOVE = {"Add": groove_union, "Subtract": groove_subtract, "Intersect": groove_intersect}
_MODES = {"Smooth": _JOIN, "Chamfer": _CHAMFER, "Groove": _GROOVE}


def extrude_mask(d, k):
    """How much of an Extrude's Distance a cell takes, from the region shape's distance d: all
    inside, none outside, a hard step at its surface (Blend 0: the surface pushed out or in
    there stands up as a sharp wall), or eased over k across it."""
    if k <= 0:
        return (d <= 0).astype(np.float32)
    t = np.clip(0.5 - d / k, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _push(row):
    """How far an Extrude row can move the surface (its Distance's size); 0 for any other op."""
    return abs(float(row.get("distance", 0.0))) if row["op"] == "Extrude" and row.get("on", True) else 0.0


def join_of(row):
    """The row's join: its Op, rounded as its Blend Mode says."""
    return _MODES.get(row.get("blend_mode"), _JOIN)[row["op"]]


# -- the shapes' formulas ------------------------------------------------------------
# Each takes points in the shape's own frame (unscaled; its axis along Y) and its sizes there.


#: Points from which sdf_polygon measures a loop by bins (profile_distance), not every edge.
POLYGON_BINNED = 4096


def sdf_polygon(p, loops):
    """Signed distance in 2D from points p (n, 2) to the region inside the loops (even-odd: holes work).

    Many points: each loop by profile_distance, which measures an edge only from the bins where it
    can be nearest, and tells inside by the nearest edge's side (a loop is simple); a point is
    inside when it is inside an odd number of loops. Few: every edge, by crossings."""
    if len(p) >= POLYGON_BINNED:
        best = np.full(len(p), np.inf)
        inside = np.zeros(len(p), dtype=bool)
        for loop in sorted(loops, key=len, reverse=True):
            lo, hi = loop.min(axis=0), loop.max(axis=0)
            gap = np.maximum(np.maximum(lo - p, p - hi), 0.0)
            idx = np.flatnonzero((gap * gap).sum(axis=1) < best * best)
            if not len(idx):
                continue
            d, ins = profile_distance(p[idx], loop, True, axis=False)
            best[idx] = np.minimum(best[idx], d)
            inside[idx] ^= ins
        return np.where(inside, -1.0, 1.0) * best
    return _sdf_polygon_edges(p, loops)


def _sdf_polygon_edges(p, loops):
    """sdf_polygon by every edge of every loop near enough, inside by crossings.

    A loop is measured only from the points it can be nearest to (its box nearer than the best
    so far), and its crossings counted only for the points in its box: a point outside a closed
    loop's box crosses it an even number of times. The letters of a word cost a few each."""
    best = np.full(len(p), np.inf)
    inside = np.zeros(len(p), dtype=bool)
    for loop in sorted(loops, key=len, reverse=True):
        a, b = loop, np.roll(loop, -1, axis=0)
        e = b - a
        ee = np.maximum((e * e).sum(axis=1), 1e-30)
        lo, hi = loop.min(axis=0), loop.max(axis=0)
        gap = np.maximum(np.maximum(lo - p, p - hi), 0.0)
        idx = np.flatnonzero((gap * gap).sum(axis=1) < best)
        step = max(1, _BATCH // max(len(a), 1))
        for s0 in range(0, len(idx), step):
            at = idx[s0:s0 + step]
            q = p[at, None, :]
            w = q - a[None]
            h = np.clip((w * e[None]).sum(axis=2) / ee[None], 0.0, 1.0)
            d = w - e[None] * h[..., None]
            best[at] = np.minimum(best[at], (d * d).sum(axis=2).min(axis=1))
            box = np.all((q[:, 0, :] >= lo) & (q[:, 0, :] <= hi), axis=1)
            if not box.any():
                continue
            qb = q[box]
            y = qb[..., 1]
            cross = (a[None, :, 1] > y) != (b[None, :, 1] > y)
            x_at = a[None, :, 0] + (y - a[None, :, 1]) * e[None, :, 0] / np.where(e[None, :, 1] == 0, 1e-30, e[None, :, 1])
            inside[at[box]] ^= (np.count_nonzero(cross & (qb[..., 0] < x_at), axis=1) % 2).astype(bool)
    return np.where(inside, -1.0, 1.0) * np.sqrt(best)


def sdf_prism(q, loops, uvw, lo, hi, rim=0.0):
    """An outline pushed along axis w from lo to hi: exact (Quilez's extrusion). rim rounds the
    edges round its two faces by that radius, its outline kept."""
    u, v, w = uvw
    d2 = sdf_polygon(q[:, [u, v]], loops)
    dz = np.abs(q[:, w] - (lo + hi) / 2.0) - (hi - lo) / 2.0
    return extrusion(d2, dz, rim)


def extrusion(d2, dz, rim=0.0):
    """The solid an outline (its 2D distance d2) makes between two faces (dz: the distance past
    them along the push), the edges round the faces rounded by rim."""
    d2, dz = d2 + rim, dz + rim
    return np.hypot(np.maximum(d2, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(d2, dz), 0.0) - rim


def parse_outline(text):
    """An Outline's corners from its text, 'x,y,r  x,y,r  ...' (r, how round the corner is, may be
    left off: sharp), at least three; several loops split by '|' (a loop inside another is a hole).
    [(points (n, 2), radii (n,))], the default plate's when it reads as none."""
    out = []
    for part in (text or "").split("|"):
        pts, radii = [], []
        for tok in part.split():
            try:
                vals = [float(v) for v in tok.split(",") if v.strip()]
            except ValueError:
                vals = []
            if len(vals) in (2, 3):
                pts.append(vals[:2])
                radii.append(max(vals[2], 0.0) if len(vals) == 3 else 0.0)
        if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
            pts, radii = pts[:-1], radii[:-1]
        if len(pts) >= 3:
            out.append((np.asarray(pts, dtype=np.float64), np.asarray(radii, dtype=np.float64)))
    return out or parse_outline(OUTLINE)


def round_corners(pts, radii, steps=ARC_STEPS):
    """The loop through pts with each corner rounded by an arc of its radius (tangent to both
    edges; made smaller where the edges are too short for it, each taking at most half of one)."""
    n = len(pts)
    out = []
    for i in range(n):
        p, prev, nxt = pts[i], pts[i - 1], pts[(i + 1) % n]
        r = radii[i]
        u1, u2 = prev - p, nxt - p
        l1, l2 = np.linalg.norm(u1), np.linalg.norm(u2)
        if r <= 0 or l1 < 1e-12 or l2 < 1e-12:
            out.append(p[None])
            continue
        u1, u2 = u1 / l1, u2 / l2
        half = np.arccos(np.clip(u1 @ u2, -1.0, 1.0)) / 2.0
        if half < 1e-6 or half > np.pi / 2 - 1e-6:
            out.append(p[None])
            continue
        tan_len = min(r / np.tan(half), l1 / 2.0, l2 / 2.0)
        r = tan_len * np.tan(half)
        centre = p + (u1 + u2) / np.linalg.norm(u1 + u2) * (r / np.sin(half))
        a0 = np.arctan2(*(p + u1 * tan_len - centre)[::-1])
        a1 = np.arctan2(*(p + u2 * tan_len - centre)[::-1])
        sweep = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        k = max(2, int(np.ceil(abs(sweep) / (np.pi / 2) * steps)))
        ang = a0 + sweep * np.linspace(0.0, 1.0, k + 1)
        out.append(centre + r * np.stack([np.cos(ang), np.sin(ang)], axis=1))
    return np.concatenate(out)


_FONTS: dict = {}


def default_font():
    """A font file to write Text with when a row names none: DejaVu Sans (it comes with
    matplotlib), else a system sans; None when there is none."""
    try:
        import matplotlib
        from pathlib import Path
        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if path.is_file():
            return str(path)
    except ImportError:
        pass
    from pathlib import Path
    for path in ("C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if Path(path).is_file():
            return path
    return None


def text_loops(text, font=""):
    """(loops, width, height): the words' letters as outline loops, in a frame where the font's
    capital letters are 1 tall, the words centred on the middle of a capital; their box's width
    and height. Curves are followed by short straight pieces. ([], 0, 0) with no font or words."""
    path = (font or "").strip() or default_font()
    key = (path, text)
    if key in _FONTS:
        return _FONTS[key]
    if not path or not (text or "").strip():
        return [], 0.0, 0.0
    from fontTools.pens.basePen import BasePen
    from fontTools.ttLib import TTFont

    if path not in _FONTS:
        _FONTS[path] = TTFont(path, lazy=True)
    tt = _FONTS[path]
    os2 = tt["OS/2"] if "OS/2" in tt else None
    cap = float(getattr(os2, "sCapHeight", 0) or 0) or 0.7 * tt["head"].unitsPerEm
    cmap, glyphs, hmtx = tt.getBestCmap(), tt.getGlyphSet(), tt["hmtx"]

    class Flatten(BasePen):
        def __init__(self):
            super().__init__(glyphs)
            self.loops, self.cur, self.at = [], [], (0.0, 0.0)

        def _moveTo(self, pt):
            self._close()
            self.cur, self.at = [pt], pt

        def _lineTo(self, pt):
            self.cur.append(pt)
            self.at = pt

        def _curveToOne(self, p1, p2, p3):
            p0 = np.asarray(self.at, dtype=np.float64)
            t = np.linspace(0.0, 1.0, ARC_STEPS + 1)[1:, None]
            c = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * np.asarray(p1) + 3 * (1 - t) * t * t * np.asarray(p2)
                 + t ** 3 * np.asarray(p3))
            self.cur += [tuple(v) for v in c]
            self.at = p3

        def _qCurveToOne(self, p1, p2):
            p0 = np.asarray(self.at, dtype=np.float64)
            t = np.linspace(0.0, 1.0, ARC_STEPS // 2 + 1)[1:, None]
            c = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * np.asarray(p1) + t * t * np.asarray(p2)
            self.cur += [tuple(v) for v in c]
            self.at = p2

        def _closePath(self):
            self._close()

        def _endPath(self):
            self._close()

        def _close(self):
            if len(self.cur) >= 3:
                loop = np.asarray(self.cur, dtype=np.float64)
                if np.allclose(loop[0], loop[-1]):
                    loop = loop[:-1]
                if len(loop) >= 3:
                    self.loops.append(loop)
            self.cur = []

    loops, x = [], 0.0
    for ch in text:
        name = cmap.get(ord(ch)) if cmap else None
        if name is None:
            name = ".notdef" if ch.strip() else None
        if name is None:            # a space with no glyph: a quarter of a line
            x += 0.25 * tt["head"].unitsPerEm
            continue
        pen = Flatten()
        glyphs[name].draw(pen)
        pen._close()
        loops += [loop + (x, 0.0) for loop in pen.loops]
        x += hmtx[name][0]
    if not loops:
        _FONTS[key] = ([], 0.0, 0.0)
        return _FONTS[key]
    allp = np.concatenate(loops)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    middle = np.array([(lo[0] + hi[0]) / 2.0, cap / 2.0])
    loops = [(loop - middle) / cap for loop in loops]
    out = (loops, float((hi[0] - lo[0]) / cap), float((hi[1] - lo[1]) / cap))
    _FONTS[key] = out
    return out


def _length(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def _turned(q, m):
    """q @ m for rows of points and a 3x3, without BLAS: the fuse's threads all work out shapes'
    fields at once, and OpenBLAS's own threads can deadlock when several call its matrix product
    together (on Windows: the cook waits forever)."""
    return q[..., 0:1] * m[0] + q[..., 1:2] * m[1] + q[..., 2:3] * m[2]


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


def _to_pieces(q, a, e):
    """(distance, h): q's (n x 3) distance to each straight piece a + h e, h in 0..1 (n x pieces)."""
    d = q[:, None, :] - a[None, :, :]
    h = np.clip(np.einsum("npk,pk->np", d, e) / np.maximum(np.einsum("pk,pk->p", e, e), 1e-30), 0.0, 1.0)
    v = d - h[:, :, None] * e[None, :, :]
    return np.sqrt(np.einsum("npk,npk->np", v, v)), h


def tube_radii(r0, r1, radii=None, segments=CURVE_SEGMENTS):
    """The tube's radius at each of its `segments` + 1 knots: by the Bezier of `radii` (one per
    control point, eased along as the points are: it swells or pinches between them) when
    given, else from r0 to r1 evenly."""
    t = np.linspace(0.0, 1.0, segments + 1)
    if radii is None:
        return r0 + (r1 - r0) * t
    r = np.asarray(radii, dtype=np.float64)
    u = 1.0 - t
    return u * u * u * r[0] + 3 * u * u * t * r[1] + 3 * u * t * t * r[2] + t * t * t * r[3]


def sdf_round_cone(q, a, b, ra, rb):
    """The exact distance to a round cone: a ball of radius ra at a and one of rb at b, and the
    cone tangent to both between (Inigo Quilez's sdRoundCone). Where one ball holds the other
    it is that ball."""
    ba = b - a
    l2 = float(ba @ ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    pa = q - a
    if l2 < 1e-30 or a2 <= 0.0:              # no cone between: the bigger ball (or both)
        return np.minimum(_length(pa) - ra, _length(q - b) - rb)
    il2 = 1.0 / l2
    y = np.einsum("ij,j->i", pa, ba)                # not @: BLAS (see _turned)
    z = y - l2
    w = pa * l2 - y[:, None] * ba
    x2 = np.einsum("ij,ij->i", w, w)
    y2, z2 = y * y * l2, z * z * l2
    k = np.sign(rr) * rr * rr * x2
    side = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra
    return np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - rb,
                    np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - ra, side))


def sdf_tube(q, ctrl, r0, r1, segments=CURVE_SEGMENTS, radii=None):
    """A tube along the cubic Bezier ctrl, r0 thick at its start and r1 at its end (or by
    `radii`, one per control point: tube_radii): the distance to the nearest of `segments`
    straight pieces of it, each a round cone from its knot's radius to the next one's
    (sdf_round_cone): the exact surface round two balls, so a steep taper joins smoothly where
    a radius taken at the nearest point of the axis would step at every knot.

    Each point works out only the pieces that can be its nearest. A piece's round cone holds the
    capsule of its smaller radius and is held by the capsule of its larger one, so its distance
    is between the distance to its axis less either radius: a piece whose least is more than
    another piece's most is never nearest. Points are put in bins half a piece long (only the
    bins that hold some), and that is worked out at each bin's middle, less its half diagonal:
    the same for points packed in a box, strewn in a sparse grid's blocks or along a line. The
    same answer as working out every piece everywhere."""
    knots = bezier(ctrl, np.linspace(0.0, 1.0, segments + 1))
    a, e = knots[:-1], np.diff(knots, axis=0)
    ends = tube_radii(r0, r1, radii, segments)
    r_min, r_max = np.minimum(ends[:-1], ends[1:]), np.maximum(ends[:-1], ends[1:])
    best = np.full(len(q), np.inf)
    if not len(q):
        return best
    lo, hi = q.min(axis=0), q.max(axis=0)
    piece = float(np.mean(_length(e)))
    size = max(piece / 2.0, float(np.max(hi - lo)) / 1024.0, 1e-9)
    cells = np.floor((q - lo) / size).astype(np.int64)
    span = cells.max(axis=0) + 1
    keys = (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]
    used, which = np.unique(keys, return_inverse=True)
    which = which.reshape(-1)
    middle = lo + (np.stack(np.unravel_index(used, tuple(span)), axis=1) + 0.5) * size
    dist, _h = _to_pieces(middle, a, e)
    half = size * np.sqrt(3.0) / 2.0
    most = (dist + half - r_min).min(axis=1)                      # every point in the bin is at most this
    can = dist - half - r_max <= most[:, None]                     # bins x pieces: may be the nearest there
    by_bin = np.argsort(which, kind="stable")
    starts = np.searchsorted(which[by_bin], np.arange(len(used) + 1))
    for i in range(segments):
        bins = np.flatnonzero(can[:, i])
        if not len(bins):
            continue
        at = np.concatenate([by_bin[starts[b]:starts[b + 1]] for b in bins]) if len(bins) < 64 else \
            np.flatnonzero(can[which, i])
        best[at] = np.minimum(best[at], sdf_round_cone(q[at], a[i], a[i] + e[i], ends[i], ends[i + 1]))
    return best


def parse_curve(text):
    """(points, radii): a Curve's four points from its text, 'x,y,z  x,y,z  x,y,z  x,y,z', and
    with a fourth number on every point ('x,y,z,r') its tube's radius there, else None for
    radii. The default S if it reads as neither."""
    try:
        values = [float(v) for v in (text or "").replace(",", " ").split()]
    except ValueError:
        values = []
    if len(values) == 16:
        both = np.asarray(values, dtype=np.float64).reshape(4, 4)
        return both[:, :3].copy(), np.maximum(both[:, 3], 1e-4)
    if len(values) != 12:
        values = [float(v) for v in CURVE.replace(",", " ").split()]
    return np.asarray(values, dtype=np.float64).reshape(4, 3), None


def parse_profile(text):
    """(points, closed): a Revolve's profile from its text, 'r,y  r,y  ...', at least two points,
    radius from the axis and height; closed when its last point is its first. The default vase
    when it reads as none (or is a Curve's text)."""
    try:
        values = [float(v) for v in (text or "").replace(",", " ").split()]
    except ValueError:
        values = []
    if len(values) < 4 or len(values) % 2 or (text or "").strip() == CURVE:
        values = [float(v) for v in PROFILE.replace(",", " ").split()]
    pts = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    pts[:, 0] = np.maximum(pts[:, 0], 0.0)
    closed = len(pts) > 2 and np.allclose(pts[0], pts[-1])
    return (pts[:-1] if closed else pts), bool(closed)


def smooth_profile(pts, closed, steps=PROFILE_STEPS):
    """The profile smoothed through its points (Catmull-Rom), `steps` points a span; a point
    given twice is a corner. A closed one wraps round, its first point not repeated."""
    n = len(pts)
    if n < 3 and not closed:
        return pts.copy()
    idx = np.arange(n)
    spans = n if closed else n - 1
    out = []
    t = np.linspace(0.0, 1.0, steps, endpoint=False)[:, None]
    for i in range(spans):
        i1, i2 = i, (i + 1) % n
        i0 = (i - 1) % n if closed else max(i - 1, 0)
        i3 = (i + 2) % n if closed else min(i + 2, n - 1)
        p0, p1, p2, p3 = pts[idx[i0]], pts[idx[i1]], pts[idx[i2]], pts[idx[i3]]
        if np.allclose(p1, p2):
            continue
        m1, m2 = (p2 - p0) / 2.0, (p3 - p1) / 2.0
        h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
        h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
        out.append(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2)
    if not closed:
        out.append(pts[-1:])
    line = np.concatenate(out) if out else pts.copy()
    line[:, 0] = np.maximum(line[:, 0], 0.0)
    return line


#: Points a profile_distance bin holds, about: a small bin measures only the edges near it.
PROFILE_BIN = 64
#: (point, edge) pairs profile_distance measures at once: small enough to stay in the cache.
PROFILE_PAIRS = 1 << 16


def profile_distance(p, line, closed, axis=True):
    """(distance, inside) of 2D points p (n, 2) from the profile `line` (m, 2): an open polyline,
    or closed, a loop whose edges along x = 0 bound it but are no surface (a profile spun round
    that axis). inside: for a closed one, the side of the nearest edge, or at a corner of the
    sum of its two edges' outward normals -- exact for a simple outline, and it needs only the
    edges near, not every edge's crossing; None for an open one. axis=False: every edge is
    surface (an Outline's loop, not a profile spun round x = 0).

    Many points are put in bins, and an edge is measured only in the bins where it can be the
    nearest (as sdf_tube): a thin pot's cells near its wall cost the few edges near them."""
    a = line
    b = np.roll(line, -1, axis=0) if closed else line[1:]
    a = a if closed else line[:-1]
    e = b - a
    ee = np.maximum((e * e).sum(axis=1), 1e-30)
    axis_edge = ((np.abs(a[:, 0]) < 1e-9) & (np.abs(b[:, 0]) < 1e-9) if closed and axis
                 else np.zeros(len(a), bool))
    live = np.flatnonzero(~axis_edge)
    n = len(p)
    if n < 4 * PROFILE_BIN or len(live) <= 4:
        which = np.zeros(n, dtype=np.int64)
        can = np.ones((1, len(live)), dtype=bool)
    else:
        lo, hi = p.min(axis=0), p.max(axis=0)
        size = max(float(np.prod(np.maximum(hi - lo, 1e-9)) * PROFILE_BIN / n) ** 0.5, 1e-9)
        span = np.floor((hi - lo) / size).astype(np.int64) + 1
        cells = np.minimum(np.floor((p - lo) / size).astype(np.int64), span - 1)
        which = cells[:, 0] * span[1] + cells[:, 1]
        mid = lo + (np.stack(np.unravel_index(np.arange(int(np.prod(span))), tuple(span)), axis=1) + 0.5) * size
        w = mid[:, None, :] - a[None, live]
        h = np.clip((w * e[None, live]).sum(axis=2) / ee[None, live], 0.0, 1.0)
        dist = np.linalg.norm(w - e[None, live] * h[..., None], axis=2)
        half = size * np.sqrt(2.0) / 2.0
        most = (dist + half).min(axis=1)
        can = dist - half <= most[:, None]
    # Each bin's candidate edges, one after another (bin_start: where a bin's begin).
    b_idx, b_edge = np.nonzero(can)
    b_edge = live[b_edge]
    per_bin = np.bincount(b_idx, minlength=len(can))
    bin_start = np.concatenate([[0], np.cumsum(per_bin)[:-1]])
    best = np.full(n, np.inf)
    seg = np.zeros(n, dtype=np.int64)
    h_at = np.zeros(n)
    # Every (point, candidate edge) pair measured at once, in blocks of points, each point's nearest kept.
    count = per_bin[which]
    step = max(1, PROFILE_PAIRS // max(int(count.max(initial=1)), 1))
    for s0 in range(0, n, step):
        pts = np.arange(s0, min(s0 + step, n))
        c = count[pts]
        if not c.sum():
            continue
        first = np.concatenate([[0], np.cumsum(c)[:-1]])
        owner = np.repeat(np.arange(len(pts)), c)
        k = np.arange(int(c.sum())) - first[owner]
        edge = b_edge[bin_start[which[pts]][owner] + k]
        wv = p[pts][owner] - a[edge]
        hv = np.clip((wv * e[edge]).sum(axis=1) / ee[edge], 0.0, 1.0)
        dv = wv - hv[:, None] * e[edge]
        dv = np.sqrt((dv * dv).sum(axis=1))
        has = c > 0
        low = np.minimum.reduceat(dv, first[has])
        mins = np.full(len(pts), np.inf)
        mins[has] = low
        at = np.where(dv == mins[owner], np.arange(len(dv)), len(dv))
        pick = np.minimum.reduceat(at, first[has])
        got = pts[has]
        best[got], seg[got], h_at[got] = low, edge[pick], hv[pick]
    if not closed:
        return best, None
    area = float((a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]).sum())
    out_n = np.stack([e[:, 1], -e[:, 0]], axis=1) / np.sqrt(ee)[:, None]
    if area < 0:
        out_n = -out_n
    corner_n = out_n + np.roll(out_n, 1, axis=0)                 # at a[i]: edges i-1 and i
    at_start, at_end = h_at <= 0.0, h_at >= 1.0
    normal = out_n[seg]
    normal[at_start] = corner_n[seg[at_start]]
    normal[at_end] = corner_n[(seg[at_end] + 1) % len(a)]
    near = a[seg] + h_at[:, None] * e[seg]
    return best, ((p - near) * normal).sum(axis=1) < 0.0


def sdf_revolve(q, line, closed, radius):
    """The profile `line` (radius from Y, height) spun round the Y axis: exact. Closed, the solid
    it bounds; open, a wall `radius` round the line (a bowl, a vase, a lampshade)."""
    rz = np.stack([np.hypot(q[:, 0], q[:, 2]), q[:, 1]], axis=1)
    d, inside = profile_distance(rz, line, closed)
    if closed:
        return np.where(inside, -d, d)
    return d - radius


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
        ctrl, radii = parse_curve(row["curve"])
        shape.update(ctrl=ctrl, r0=max(float(row["radius"]), 1e-4), r1=max(float(row["radius_end"]), 1e-4))
        if radii is not None:
            shape.update(radii=radii.tolist(), r0=float(radii[0]), r1=float(radii[3]))
    elif form == "Revolve":
        pts, closed = parse_profile(row["curve"])
        shape.update(profile=smooth_profile(pts, closed), closed=closed, radius=max(float(row["radius"]), 1e-4))
    elif form in ("Outline", "Text"):
        # Scale X and Y stretch the outline (its corners' rounds kept round), Scale Z is its depth:
        # put into the outline, so its distance stays exact.
        if form == "Outline":
            loops = [round_corners(pts * scale[:2], radii) for pts, radii in parse_outline(row["curve"])]
        else:
            loops = [loop * scale[:2] for loop in text_loops(row["curve"], row.get("font", ""))[0]]
            if not loops:
                return None
        counts = [len(loop) for loop in loops]
        shape.update(kind="Outline", scale=np.ones(3), outline=np.concatenate(loops), counts=counts,
                     lo=-scale[2] / 2.0, hi=scale[2] / 2.0)
    else:
        return None
    return shape


def outline_loops(shape):
    """An Outline shape's loops: its outline split by its counts."""
    return np.split(np.asarray(shape["outline"]).reshape(-1, 2), np.cumsum(shape["counts"])[:-1])


def _local_box(shape):
    """(lo, hi): a formula shape's box in its own frame, Scale applied, and its Deform (it can
    only grow it: see deformed_box)."""
    lo, hi = _plain_box(shape)
    spec = shape.get("deform")
    if not spec:
        return lo, hi
    order = _order(shape)
    lo_f, hi_f = deformed_box(lo[order], hi[order], spec)
    out_lo, out_hi = np.empty(3), np.empty(3)
    out_lo[order], out_hi[order] = lo_f, hi_f
    return out_lo, out_hi


def _order(shape):
    """Which of the shape's own axes its formula takes as x, y (its axis) and z."""
    return _TO_Y.get(shape.get("axis") or "Y", _TO_Y["Y"])


def _plain_box(shape):
    kind, s = shape["kind"], np.asarray(shape["scale"], dtype=np.float64)
    if kind == "Curve":
        c, r = shape["ctrl"] * s, float(np.max(tube_radii(shape["r0"], shape["r1"], shape.get("radii")))) * float(np.cbrt(np.prod(s)))
        return c.min(axis=0) - r, c.max(axis=0) + r
    if kind == "Revolve":
        line, pad = shape["profile"], (0.0 if shape["closed"] else shape["radius"])
        out = float(line[:, 0].max()) + pad
        return (np.array([-out, line[:, 1].min() - pad, -out]) * s,
                np.array([out, line[:, 1].max() + pad, out]) * s)
    if kind == "Outline":
        pts = np.asarray(shape["outline"]).reshape(-1, 2)
        return (np.array([*pts.min(axis=0), shape["lo"]]), np.array([*pts.max(axis=0), shape["hi"]]))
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
    if amount <= 0 or shape is None:
        return shape
    if shape["kind"] == "Outline":
        # Its outline is kept (its corners have their own rounds): the edges round its faces round.
        return {**shape, "rim": float(min(amount, (shape["hi"] - shape["lo"]) / 2.0 * 0.999))}
    if shape["kind"] not in BEVELLED:
        return shape
    _lo, half = _local_box(shape)
    factor = np.maximum(half - amount, 1e-4 * np.maximum(half, 1e-9)) / np.maximum(half, 1e-12)
    return {**shape, "scale": np.asarray(shape["scale"], dtype=np.float64) * factor, "bevel": float(amount)}


def _turn(degrees, axis="Y"):
    """A right-handed turn about the sculpt's X, Y or Z axis, as a 3x3 for row vectors (p @ m)."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
    if axis == "Z":
        return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _turn_y(degrees):
    """A turn about the sculpt's Y axis (_turn)."""
    return _turn(degrees, "Y")


def arrayed(shape):
    """The shape and its Array's copies: Count along Step, each turned Turn degrees more about
    the axis Turn Axis names (X, Y or Z: the sculpt's), through Pivot (moved, then turned: a ring,
    a spiral, spokes round a hub), and that row Count 2 times along Step 2 (a grid)."""
    spec = shape.get("array")
    if not spec:
        return [shape]
    out = []
    step, step2 = np.asarray(spec["step"], dtype=np.float64), np.asarray(spec["step2"], dtype=np.float64)
    pivot = np.asarray(spec.get("pivot", (0.0, 0.0, 0.0)), dtype=np.float64)
    for j in range(spec["count2"]):
        for i in range(spec["count"]):
            m = _turn(i * spec["turn"], spec.get("axis", "Y"))
            off = i * step + j * step2
            copy = {**shape, "rot": _turned(shape["rot"], m), "t": _turned(shape["t"] + off - pivot, m) + pivot}
            if "points" in shape:
                copy["points"] = _turned(shape["points"] + off - pivot, m) + pivot
            out.append(copy)
    return out


def copies(shape):
    """Every copy of the shape that is drawn: its Array's, then their mirror images."""
    return [m for a in arrayed(shape) for m in mirrored(a)]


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
        raw = formula
        formula = lambda q: raw(q) - amount     # noqa: E731
    spec = shape.get("deform")
    if spec:
        return deformed(formula, spec), order
    return formula, order


def _implicit_raw(shape):
    kind, s = shape["kind"], shape["scale"]
    if kind == "Torus":
        # Scaled unevenly, a bound: the distance in its unscaled frame times its least scale.
        s3 = np.asarray(s, dtype=np.float64)
        return (lambda q: sdf_torus(q / s3, shape["ring"], shape["radius"]) * float(s3.min())), [0, 1, 2]
    if kind == "Revolve":
        # Like a torus: scaled unevenly, a bound.
        s3 = np.asarray(s, dtype=np.float64)
        return (lambda q: sdf_revolve(q / s3, shape["profile"], shape["closed"], shape["radius"])
                * float(s3.min())), [0, 1, 2]
    if kind == "Curve":
        s3 = np.asarray(s, dtype=np.float64)
        ctrl, mean = shape["ctrl"] * s3, float(np.cbrt(np.prod(s3)))
        radii = None if shape.get("radii") is None else np.asarray(shape["radii"]) * mean
        return (lambda q: sdf_tube(q, ctrl, shape["r0"] * mean, shape["r1"] * mean, radii=radii)), [0, 1, 2]
    if kind == "Prism":
        args = (shape["loops"], shape["uvw"], shape["lo"], shape["hi"])
        return (lambda q: s * sdf_prism(q / s, *args)), [0, 1, 2]
    if kind == "Outline":
        args = (outline_loops(shape), (0, 1, 2), shape["lo"], shape["hi"], float(shape.get("rim", 0.0)))
        return (lambda q: sdf_prism(q, *args)), [0, 1, 2]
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
    placed = _turned(corners, shape["rot"]) + shape["t"]
    return placed.min(axis=0), placed.max(axis=0)


def shape_bounds(shape):
    """(lo, hi) of the shape in the sculpt's space: its mirror images too, grown by its Bevel
    (it was shrunk by it) and its Inflate."""
    boxes = [_bounds_one(s) for s in copies(shape)]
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


# -- deforming a shape ---------------------------------------------------------------------
# A row's Twist, Bend, Taper, Elongate and Noise. All but Noise move the points a shape is
# measured at (the inverse of the deformation, in its formula's frame: Y its axis, sculpt units,
# about its middle), so the shape's own formula gives the distance. Bent, twisted or tapered, a
# distance is stretched: it is shrunk by `lip` (and a taper's width there) to stay a bound.

#: Octaves of a row's Noise (value noise, each half as big and half as strong as the last).
NOISE_OCTAVES = 3
_NOISE_SHIFT = np.array([19.19, 7.31, 13.73])
_U32 = 0xFFFFFFFF


def _hash3(ix, iy, iz):
    """A uint32 from three uint32 lattice coordinates (a multiply-xorshift mix; the same in WGSL)."""
    h = (ix * np.uint32(0x8DA6B343)) ^ (iy * np.uint32(0xD8163841)) ^ (iz * np.uint32(0xCB1AB31F))
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x7FEB352D)
    h ^= h >> np.uint32(15)
    h *= np.uint32(0x846CA68B)
    h ^= h >> np.uint32(16)
    return h


def value_noise(p):
    """Smooth noise in -1..1 at points p (n, 3): a random value at each whole-numbered lattice
    point (_hash3 of its coordinates as uint32, two's complement: its top 24 bits / 2^24, to
    -1..1), blended across each cell with the quintic 6t^5 - 15t^4 + 10t^3."""
    f = np.floor(p)
    i = f.astype(np.int64)
    u = p - f
    w = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    out = np.zeros(len(p))
    for dx in (0, 1):
        ix = ((i[:, 0] + dx) & _U32).astype(np.uint32)
        wx = w[:, 0] if dx else 1.0 - w[:, 0]
        for dy in (0, 1):
            iy = ((i[:, 1] + dy) & _U32).astype(np.uint32)
            wy = w[:, 1] if dy else 1.0 - w[:, 1]
            for dz in (0, 1):
                iz = ((i[:, 2] + dz) & _U32).astype(np.uint32)
                wz = w[:, 2] if dz else 1.0 - w[:, 2]
                v = (_hash3(ix, iy, iz) >> np.uint32(8)).astype(np.float64) * (2.0 / 16777216.0) - 1.0
                out += wx * wy * wz * v
    return out


def fbm(p):
    """NOISE_OCTAVES of value_noise, octave o at p * 2^o + o * _NOISE_SHIFT weighted 0.5^o, over
    their weights' sum: -1..1, its features about 1 across."""
    out, total = np.zeros(len(p)), 0.0
    for o in range(NOISE_OCTAVES):
        a = 0.5 ** o
        out += a * value_noise(p * (2.0 ** o) + o * _NOISE_SHIFT)
        total += a
    return out / total


def deform_of(row, shape):
    """A row's Deform, worked out for its shape (before its Bevel), or None when it has none.

    elongate: half of Elongate X/Y/Z (the shape is cut at its middle and its halves moved that
    far apart, the gap filled with its cross-section). taper: per unit up Y, the width's change
    (Taper is how much narrower its top is than its middle, and wider its bottom). twist and bend:
    radians per unit up Y (Twist and Bend are degrees over its height), about its middle; a bend
    curves its Y axis towards +X (negative: -X). noise: Noise, how far the surface moves at most;
    noise_size: Noise Size, its bumps' size. lip: what a distance is shrunk by to stay a bound."""
    twist, bend, taper = (float(row.get(n, 0.0) or 0.0) for n in ("twist", "bend", "taper"))
    grow = np.array([max(float(row.get(n, 0.0) or 0.0), 0.0) for n in _ELONGATE]) / 2.0
    noise = max(float(row.get("noise", 0.0) or 0.0), 0.0)
    if not (twist or bend or taper or grow.any() or noise):
        return None
    order = _order(shape)
    lo, hi = _plain_box(shape)
    lo, hi = lo[order] - grow, hi[order] + grow
    half = max(float(max(abs(lo[1]), abs(hi[1]))), 1e-6)
    spec = {"elongate": grow.tolist(), "taper": taper / half, "twist": np.radians(twist) / (2.0 * half),
            "bend": np.radians(bend) / (2.0 * half), "noise": noise,
            "noise_size": max(float(row.get("noise_size", 0.1) or 0.1), 1e-4)}
    widest = max(1.0 - spec["taper"] * lo[1], 1.0 - spec["taper"] * hi[1], 1.0)
    r = float(np.hypot(max(abs(lo[0]), abs(hi[0])), max(abs(lo[2]), abs(hi[2])))) * widest
    lip = 1.0 / np.sqrt(1.0 + (spec["twist"] * r) ** 2) / np.sqrt(1.0 + (spec["taper"] * r) ** 2)
    lip *= max(1.0 - abs(spec["bend"]) * r, 0.25)
    spec["lip"] = float(lip)
    return spec


def deform_points(q, spec):
    """(points, width): q (n, 3, the formula's frame) moved back to where the undeformed shape is
    measured -- unbent, untwisted, untapered, unelongated, in that order -- and the taper's width
    at each (1 when none)."""
    q = np.array(q, dtype=np.float64)
    kb = spec["bend"]
    if kb:
        # The axis bends round a centre R = 1/|kb| out along X; a point's angle round it is how far up
        # the axis it was, its distance from it how far across.
        sign = 1.0 if kb > 0 else -1.0
        r_c = 1.0 / abs(kb)
        x, y = q[:, 0] * sign, q[:, 1]
        q[:, 0] = (r_c - np.hypot(r_c - x, y)) * sign
        q[:, 1] = r_c * np.arctan2(y, r_c - x)
    kt = spec["twist"]
    if kt:
        a = kt * q[:, 1]
        c, s = np.cos(a), np.sin(a)
        x, z = q[:, 0].copy(), q[:, 2].copy()
        q[:, 0], q[:, 2] = x * c + z * s, z * c - x * s
    width = np.ones(len(q))
    if spec["taper"]:
        width = np.maximum(1.0 - spec["taper"] * q[:, 1], 0.05)
        q[:, 0] /= width
        q[:, 2] /= width
    grow = np.asarray(spec["elongate"])
    if grow.any():
        q = q - np.clip(q, -grow, grow)
    return q, width


def deformed(formula, spec):
    """The formula's distance, deformed by spec (deform_of): measured at deform_points, times the
    width there and lip, plus Noise * fbm(the point / Noise Size) -- only within 3 Noise of the
    surface: further, the noise would not change which side a cell is on."""
    def field(q):
        moved, width = deform_points(q, spec)
        d = formula(moved) * width * spec["lip"]
        amp = spec["noise"]
        if amp > 0:
            near = np.abs(d) < 3.0 * amp
            if near.any():
                d = np.asarray(d, dtype=np.float64).copy()
                d[near] += amp * fbm(np.asarray(q)[near] / spec["noise_size"])
        return d
    return field


def deformed_box(lo, hi, spec):
    """(lo, hi): a box in a formula's frame grown to hold the shape deformed by spec."""
    lo, hi = np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)
    grow = np.asarray(spec["elongate"])
    lo, hi = lo - grow, hi + grow
    if spec["taper"]:
        widest = max(1.0 - spec["taper"] * lo[1], 1.0 - spec["taper"] * hi[1], 0.05)
        lo[[0, 2]] *= widest
        hi[[0, 2]] *= widest
    if spec["twist"]:
        r = float(np.hypot(max(abs(lo[0]), abs(hi[0])), max(abs(lo[2]), abs(hi[2]))))
        lo[[0, 2]], hi[[0, 2]] = -r, r
    if spec["bend"]:
        # A point's way along the bent axis is no longer than it was, nor its way across.
        r = float(max(abs(lo[1]), abs(hi[1])) + max(abs(lo[0]), abs(hi[0])))
        lo[[0, 1]], hi[[0, 1]] = -r, r
    return lo - spec["noise"], hi + spec["noise"]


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
    if shape.get("deform"):
        return None
    rot = shape["rot"]
    axis = np.abs(rot).argmax(axis=1)                 # the grid axis each built axis runs along
    if sorted(axis) != [0, 1, 2] or np.abs(np.abs(rot[np.arange(3), axis]) - 1).max() > 1e-9:
        return None
    u, v, w = shape.get("uvw", (0, 1, 2))
    sign = np.sign(rot[np.arange(3), axis])
    # Built coordinate i along its grid axis: (grid - t) . rot[i] = sign * (grid[axis] - t[axis]).
    along = [sign[i] * (lo[axis[i]] + np.arange(a0[axis[i]], a1[axis[i]]) * voxel - shape["t"][axis[i]])
             for i in range(3)]
    gu, gv = np.meshgrid(along[u], along[v], indexing="ij")
    loops = shape["loops"] if "loops" in shape else outline_loops(shape)
    d2 = sdf_polygon(np.stack([gu.ravel(), gv.ravel()], axis=1), loops).reshape(gu.shape)
    dz = np.abs(along[w] - (shape["lo"] + shape["hi"]) / 2.0) - (shape["hi"] - shape["lo"]) / 2.0
    d = extrusion(d2[:, :, None], dz[None, None, :], float(shape.get("rim", 0.0)))
    # (u, v, w) order -> the grid's (x, y, z).
    return np.transpose(d, np.argsort([axis[u], axis[v], axis[w]])).astype(np.float32)


def implicit_field(shape, lo, voxel, a0, a1, reach=None):
    """The shape's signed distance on the grid cells a0..a1, by its formula, a slab at a time;
    the nearest of it and its copies (Array, Mirror).

    With reach (a length: the Blend and a few cells), each copy is worked out only
    within reach of its own box, and the cells past it are left _FAR: the box of a pair of
    cups holds the gap between them, where neither changes anything."""
    every = copies(shape)
    band = None if reach is None else (reach + max(float(shape.get("shell", 0.0)), 0.0)
                                       + abs(float(shape.get("inflate", 0.0))))
    if reach is None or len(every) == 1:
        out = None
        for one in every:
            d = _implicit_one(one, lo, voxel, a0, a1, band)
            out = d if out is None else np.minimum(out, d)
        return out
    out = np.full(tuple(a1 - a0), _FAR, dtype=np.float32)
    pad = reach + float(shape.get("bevel", 0.0)) + max(float(shape.get("inflate", 0.0)), 0.0)
    for one in every:
        b_lo, b_hi = _bounds_one(one)
        b0 = np.maximum(np.floor((b_lo - pad - lo) / voxel).astype(int), a0)
        b1 = np.minimum(np.ceil((b_hi + pad - lo) / voxel).astype(int) + 1, a1)
        if np.any(b1 <= b0):
            continue
        sl = tuple(slice(int(x0 - y0), int(x1 - y0)) for x0, x1, y0 in zip(b0, b1, a0))
        out[sl] = np.minimum(out[sl], _implicit_one(one, lo, voxel, b0, b1, band))
    return out


#: Shapes slow to work out, done first on every BLOCK-th cell (_banded).
BANDED = ("Revolve",)
BLOCK = 4


def _at(shape, formula, order, pts):
    return formula(_turned(pts - shape["t"], shape["rot"].T)[:, order])


def _banded(shape, lo, voxel, a0, a1, band):
    """A slow shape's distance on cells a0..a1, exact within `band` of its surface: worked out on
    every BLOCK-th cell first, then a block of cells whose corners are all on one side and more
    than `band` away (less the block's size: a distance changes no faster than the length moved)
    gets that bound, with its side, and only the other blocks are worked out cell by cell. Past
    `band` nothing reads the value but its side and that it is past it."""
    formula, order = _implicit_local(shape)
    n = a1 - a0
    nb = -(-n // BLOCK)
    axes = [lo[i] + (a0[i] + BLOCK * np.arange(nb[i] + 1)) * voxel for i in range(3)]
    corners = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    c = _at(shape, formula, order, corners).reshape(*(nb + 1))
    views = [c[x:x + nb[0], y:y + nb[1], z:z + nb[2]] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    least = np.min([np.abs(v) for v in views], axis=0)
    outside = np.all([v > 0 for v in views], axis=0)
    inside = np.all([v < 0 for v in views], axis=0)
    bound = least - BLOCK * np.sqrt(3.0) * voxel
    far = (bound > band) & (outside | inside)
    fill = np.where(inside, -bound, bound).astype(np.float32)
    out = np.repeat(np.repeat(np.repeat(fill, BLOCK, 0), BLOCK, 1), BLOCK, 2)[:n[0], :n[1], :n[2]]
    near = ~np.repeat(np.repeat(np.repeat(far, BLOCK, 0), BLOCK, 1), BLOCK, 2)[:n[0], :n[1], :n[2]]
    idx = np.argwhere(near)
    for s0 in range(0, len(idx), _BATCH):
        part = idx[s0:s0 + _BATCH]
        out[part[:, 0], part[:, 1], part[:, 2]] = _at(shape, formula, order, lo + (a0 + part) * voxel)
    return out


def _implicit_one(shape, lo, voxel, a0, a1, band=None):
    if band is not None and shape["kind"] in BANDED and np.all(a1 - a0 >= 2 * BLOCK):
        return _banded(shape, lo, voxel, a0, a1, band)
    if shape["kind"] in ("Prism", "Outline"):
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
        q = _turned(p.reshape(-1, 3) - t, rot)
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


def runs(rows):
    """The rows in the order they are joined, as runs of row indices: a row alone, or a Group --
    rows one after another with the same Group (off rows between them skipped). Off rows are in
    none. Two runs of one Group apart are two groups."""
    out, key = [], ""
    for i, row in enumerate(rows):
        if not row.get("on", True):
            continue
        group = (row.get("group") or "").strip()
        if group and out and group == key:
            out[-1].append(i)
        else:
            out.append([i])
        key = group
    return out


def _extent(shapes, rows):
    """(lo, hi): the box the result can fill, or (None, None) when it is empty. Adds grow it;
    an Intersect shrinks it to that shape's box, as nothing outside it is kept -- a lamp
    intersected last with a whole car's silhouettes gets cells round the lamp only. A group
    counts as one shape, the box of its first row and the rows it adds, joined by its first
    row's Op."""
    lo = hi = None
    for run in runs(rows):
        op = rows[run[0]]["op"]
        boxes = [shape_bounds(shapes[i]) for i in run
                 if shapes[i] is not None and (i == run[0] or rows[i]["op"] == "Add")]
        if not boxes or op in ("Subtract", "Extrude") or (lo is None and op != "Add"):
            continue
        b_lo, b_hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
        if op == "Add":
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
    blend = max((max(float(r["blend"]), 0.0) + _push(r) for r in rows), default=0.0)
    size = float((hi - lo).max()) or 1.0
    voxel = size / max(int(resolution), 4)
    lo = lo - blend - 3 * voxel
    hi = hi + blend + 3 * voxel
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    if sparse_ok(shapes, rows):
        # Fused sparsely when big: only its longest side is held to MAX_SPARSE_DIM.
        capped = int(dims.max()) > MAX_SPARSE_DIM
        if capped:
            voxel *= dims.max() / MAX_SPARSE_DIM
    else:
        capped = int(np.prod(dims)) > MAX_VOXELS
        if capped:
            voxel *= (np.prod(dims) / MAX_VOXELS) ** (1.0 / 3.0)
    if capped:
        dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    return lo, hi, voxel, dims, capped


def sparse_ok(shapes, rows):
    """Whether the rows on are all shapes with a formula (no triangle mesh): a field that can be
    worked out at any point, so fused sparsely when big (fuse_sparse)."""
    return all(s is not None and s["kind"] != "Mesh" for s, r in zip(shapes, rows) if r.get("on", True))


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
    points, r0, r1, and radii when it has one per point: see tube_radii; each piece a round
    cone, sdf_round_cone), sdf_revolve (profile: (r, y) pairs, already smoothed; closed: the
    solid it bounds, else a wall radius round it; scaled unevenly a bound, as a torus),
    Outline (outline: its loops' (x, y) points one after another, counts: each loop's length,
    even-odd; pushed along z from lo to hi, its face edges rounded by rim: sdf_prism), a
    round's radius scaled by its mean (_implicit_local). Then, when there: less
    bevel; array (count, step, turn, axis, pivot, count2, step2: the nearest of its copies, see
    arrayed; turns right-handed about the sculpt's axis named, through pivot),
    and of those mirror (per axis: the nearest of it and its reflections across the sculpt's
    axes, see mirrored); less inflate; shell (max(d, -d - shell)), see finish. An Extrude shape
    is a region: the field so far less distance * extrude_mask(its d, blend), not a join.

    mode is the Blend Mode (Smooth, Chamfer, Groove: groove_union and the rest; chamfer stays,
    true for Chamfer). deform, when there (deform_of: elongate, taper, twist, bend, noise,
    noise_size, lip): the formula, before less bevel, is measured at deform_points of the point
    and times the width there and lip, then plus noise * fbm(the point / noise_size) (see
    deformed; value_noise's hash is _hash3, on uint32). group, when there: shapes with the same
    group, one after another, are joined on their own first -- the first of them starts it, as an
    Add with no blend -- and that field joined to the field so far by the first's op, blend and
    mode (runs). avoid, when there: the places in shapes of the shapes the blend fades away from:
    the join's blend at a point is blend * fade(the nearest of their distances / blend), fade
    smoothstep: t = clamp(x, 0, 1), t * t * (3 - 2 t)
    (avoided_blend; each such distance with its bevel, array, mirror, inflate and shell).
    """
    picked = [(shapes[i], rows[i]) for i in used]
    if not picked or any(s is None or s["kind"] not in FORMULA for s, _ in picked):
        return None
    grid = grid_of(shapes, rows, resolution)
    if grid is None:
        return None
    lo, hi, voxel, _dims, _capped = grid
    at = {i: n for n, i in enumerate(used)}        # row -> its place in the note
    group_of = {}
    for g, run in enumerate(r for r in runs(rows) if len(r) > 1):
        for i in run:
            group_of[i] = g
    out = []
    for i, (shape, row) in zip(used, picked):
        mode = row.get("blend_mode") if row.get("blend_mode") in BLEND_MODES else "Smooth"
        item = {"kind": shape["kind"], "rot": shape["rot"].reshape(-1).tolist(), "t": shape["t"].tolist(),
                "scale": np.asarray(shape["scale"], dtype=np.float64).tolist(),
                "op": row["op"], "blend": max(float(row["blend"]), 0.0),
                "distance": float(row.get("distance", 0.0)) if row["op"] == "Extrude" else 0.0,
                "chamfer": mode == "Chamfer", "mode": mode}
        if i in group_of:
            item["group"] = group_of[i]
        avoid = [at[j] for j in sorted(at) if j != i and row_name(rows[j], j) in avoid_names(row)]
        if avoid:
            item["avoid"] = avoid
        if shape.get("deform"):
            item["deform"] = {k: (list(v) if isinstance(v, (list, tuple)) else float(v))
                              for k, v in shape["deform"].items()}
        for key in ("size", "radius", "height", "axis", "ew", "ns", "ring", "r0", "r1", "radii", "bevel", "shell", "inflate",
                    "closed", "array",
                    "counts", "lo", "hi", "rim"):
            if key in shape:
                item[key] = shape[key]
        if "profile" in shape:
            item["profile"] = np.asarray(shape["profile"], dtype=np.float64).reshape(-1).tolist()
        if "ctrl" in shape:
            item["ctrl"] = np.asarray(shape["ctrl"], dtype=np.float64).reshape(-1).tolist()
        if "outline" in shape:
            item["outline"] = np.asarray(shape["outline"], dtype=np.float64).reshape(-1).tolist()
        if any(shape.get("mirror") or ()):
            item["mirror"] = [bool(v) for v in shape["mirror"]]
        out.append(item)
    check = zlib.crc32(np.ascontiguousarray(points, dtype=np.float32).tobytes())
    return json.dumps({"lo": lo.tolist(), "hi": hi.tolist(), "voxel": float(voxel), "check": check, "shapes": out})


def fade(t):
    """0 at t <= 0, 1 at t >= 1, smooth between (smoothstep): how much of its Blend a join keeps at
    t Blends from a row it avoids -- eased, so the fillet thins out without a crease."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def avoid_names(row):
    """The rows a row's Avoid names (comma-separated Names, as row_name gives them)."""
    return {n.strip() for n in (row.get("avoid") or "").split(",") if n.strip()}


def avoided_blend(shapes, rows, i, row, k, lo, voxel, a0, a1, notes=None):
    """Row i's Blend on cells a0..a1: k, faded to nothing near the rows its Avoid names -- k times
    fade(their distance / k), nothing inside them -- so it rounds onto the rest but meets
    them sharp: a fin filleted onto a body and not into the seam crossing it. A number when it
    avoids none."""
    names = avoid_names(row)
    if not names or k <= 0:
        return k
    near = None
    for j, (shape, other) in enumerate(zip(shapes, rows)):
        if j == i or shape is None or not other.get("on", True) or row_name(other, j) not in names:
            continue
        if shape["kind"] == "Mesh":
            if notes is not None:
                notes.append(f"{row_name(row, i)}: can't avoid {row_name(other, j)}, a mesh")
            continue
        d = finish(implicit_field(shape, lo, voxel, a0, a1), shape)
        near = d if near is None else np.minimum(near, d)
    if near is None:
        return k
    return (k * fade(near / k)).astype(np.float32)


def note_shape(item):
    """A shape of a field note's (field_note), as shape_field takes one."""
    shape = {**item, "rot": np.asarray(item["rot"], dtype=np.float64).reshape(3, 3),
             "t": np.asarray(item["t"], dtype=np.float64), "scale": np.asarray(item["scale"], dtype=np.float64)}
    if "profile" in item:
        shape["profile"] = np.asarray(item["profile"], dtype=np.float64).reshape(-1, 2)
    if "ctrl" in item:
        shape["ctrl"] = np.asarray(item["ctrl"], dtype=np.float64).reshape(-1, 3)
    if "outline" in item:
        shape["outline"] = np.asarray(item["outline"], dtype=np.float64).reshape(-1, 2)
    return shape


def note_distance(note, points):
    """The field a note (field_note, parsed) describes, at points (n, 3): what a renderer draws,
    worked out from the note alone -- the reference for one."""
    items = note["shapes"]
    fields = [shape_field(note_shape(s), points) for s in items]

    def joined(acc, j, d):
        s = items[j]
        k = float(s["blend"])
        if s["op"] == "Extrude":
            return acc - float(s.get("distance", 0.0)) * extrude_mask(d, k)
        if s.get("avoid") and k > 0:
            k = k * fade(np.min([fields[a] for a in s["avoid"]], axis=0) / k)
        mode = s.get("mode") or ("Chamfer" if s.get("chamfer") else "Smooth")
        return _MODES[mode][s["op"]](acc, d, k)

    out = np.full(len(points), _FAR)
    i = 0
    while i < len(items):
        if "group" not in items[i]:
            out = joined(out, i, fields[i])
            i += 1
            continue
        j = i + 1
        while j < len(items) and items[j].get("group") == items[i]["group"]:
            j += 1
        group = fields[i]
        for m in range(i + 1, j):
            group = joined(group, m, fields[m])
        out = joined(out, i, group)
        i = j
    return out


def fuse_volume(shapes, rows, lo, voxel, dims, notes, used):
    """(volume, started): the shapes' field joined by their rows' ops on the grid of dims cells
    from lo, voxel apart, and whether anything was added. Notes what it skips; `used` gets the
    rows that went in."""
    # Every cell starts far from everything; each shape changes only the cells it can reach
    # (its box padded by its Blend), so a small shape costs little on a big form.
    volume = np.full(tuple(dims), _FAR, dtype=np.float32)
    started = False
    # How far out a shape's field must be true: its own Blend, and the widest of the rows
    # below it, which round onto what is there by theirs -- a body blended into wide hips
    # needs the body's distance that far out, or the hips' fillet is cut off flat.
    blends = [max(float(r["blend"]), 0.0) + _push(r) if r.get("on", True) else 0.0 for r in rows]
    later = np.maximum.accumulate(blends[::-1])[::-1] if blends else []

    def field(i, reach):
        """(a0, a1, d): row i's distance on the cells it can change, or None when it is skipped."""
        shape, row = shapes[i], rows[i]
        if shape is None:
            notes.append(f"{row_name(row, i)}: skipped, not a shape")
            return None
        if shape["kind"] == "Mesh":
            grow = max(float(shape.get("inflate", 0.0)), 0.0) + max(float(shape.get("shell", 0.0)), 0.0)
            got = mesh_field(shape, lo, voxel, dims, reach=reach + grow + EXACT_BAND * voxel)
            if got is None:
                notes.append(f"{row_name(row, i)}: skipped, not closed (no inside)")
                return None
            a0, a1, d = got
        else:
            region = _region(shape, reach, lo, voxel, dims)
            a0, a1 = region if region is not None else (np.zeros(3, int), np.zeros(3, int))
            d = implicit_field(shape, lo, voxel, a0, a1, reach + 3 * voxel) if region is not None else None
        if d is not None and d.size:
            d = finish(d, shape)
        return a0, a1, d

    def join_in(target, i, row, a0, a1, d, at=None):
        """Row i's distance d on cells a0..a1 joined into target by row's Op and Blend (faded by its Avoid).
        `at`: the grid cell target's first cell is (a group's box); the grid's own when None."""
        k = max(float(row["blend"]), 0.0)
        base = np.zeros(3, int) if at is None else np.asarray(at)
        sl = tuple(slice(int(x0 - b), int(x1 - b)) for x0, x1, b in zip(a0, a1, base))
        if row["op"] == "Extrude":
            # The surface inside the region moves along its normal by Distance: out, or in
            # when negative. A distance field's normal step is a shift of its value.
            if d is not None and d.size:
                target[sl] -= np.float32(float(row.get("distance", 0.0))) * extrude_mask(d, k)
            return
        if d is not None and d.size:
            k = avoided_blend(shapes, rows, i, row, k, lo, voxel, a0, a1, notes)
        join = join_of(row)
        if row["op"] == "Intersect":
            # Only where both are: everything outside this shape's reach goes.
            kept = target[sl].copy() if d is not None else None
            target.fill(_FAR)
            if d is not None and d.size:
                target[sl] = join(kept, d, k)
        elif d is not None and d.size:
            target[sl] = join(target[sl], d, k)

    for run in runs(rows):
        first = rows[run[0]]
        if not started and first["op"] != "Add":
            if shapes[run[0]] is not None:
                notes.append(f"{row_name(first, run[0])}: skipped, nothing above to {first['op'].lower()}")
            else:
                notes.append(f"{row_name(first, run[0])}: skipped, not a shape")
            continue
        if len(run) == 1:
            got = field(run[0], float(later[run[0]]))
            if got is None:
                continue
            join_in(volume, run[0], first, *got)
            started = True
            used.append(run[0])
            continue
        # A group: its rows fused on their own first (its first row starts it), then joined to
        # what is above as one, by its first row's Op, Blend, Blend Mode and Avoid. Fused in the
        # box of its rows' cells only: past them its field is far.
        members, begun = [], False
        for i in run:
            row = rows[i] if i != run[0] else {**first, "op": "Add", "blend": 0.0, "avoid": ""}
            if not begun and row["op"] != "Add":
                notes.append(f"{row_name(rows[i], i)}: skipped, nothing above in its group to {row['op'].lower()}")
                continue
            got = field(i, max(float(later[i]), blends[run[0]]))
            if got is None:
                continue
            members.append((i, row, got))
            begun = begun or row["op"] != "Extrude"
        if not begun:
            continue
        boxes = [(a0, a1) for _i, _r, (a0, a1, d) in members if d is not None and np.all(a1 > a0)]
        if not boxes:
            continue
        g0, g1 = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
        group = np.full(tuple(g1 - g0), _FAR, dtype=np.float32)
        for i, row, (a0, a1, d) in members:
            a0, a1 = np.maximum(a0, g0), np.minimum(a1, g1)      # an Intersect's own cells: within the box
            if d is not None and d.shape != tuple(a1 - a0):
                continue
            join_in(group, i, row, a0, a1, d, at=g0)
            used.append(i)
        join_in(volume, run[0], first, g0, g1, group)
        started = True
    np.nan_to_num(volume, copy=False, nan=_FAR, posinf=_FAR, neginf=-_FAR)   # a degenerate shape: no surface of its own
    return volume, started


#: The eight children of an octree cell, by their offset in the finer level's cells.
_OCTANTS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.int64)
#: Cells along the longest side of the octree's first level.
OCTREE_TOP = 64
#: Cells a side of a tile the leaves are meshed in (a power of two).
OCTREE_TILE = 32
#: Tiles meshed at once.
_TILE_BATCH = 128
#: Cells past a cell's half diagonal the octree keeps it within: the surface's cells are leaves
#: at any margin (their corners the field); the margin is how far round them is too, for the
#: normals marching cubes takes from the points next to them -- the rest give their cell's
#: middle, a cell's half diagonal off at most.
OCTREE_MARGIN = 1.5


def _distinct(idx, stamp):
    """idx without repeats (in no order), by a scratch array as long as the points."""
    stamp[idx] = np.arange(len(idx))
    return idx[stamp[idx] == np.arange(len(idx))]


def _shape_near(shape, points, pad, buckets, scratch=None, stamp=None):
    """(idx, d): a shape's distance at the points within pad of it (each once), its
    copies' nearest, finished. A bucket of points farther from a copy than its half diagonal
    and the pad takes the distance at its middle: every point in it is that far out (or in)
    too -- a distance changes no faster than the way moved -- and no join can tell it from its
    true distance there."""
    grow = pad + float(shape.get("bevel", 0.0)) + max(float(shape.get("inflate", 0.0)), 0.0) \
        + max(float(shape.get("shell", 0.0)), 0.0)
    half = np.sqrt(3.0) * buckets.size / 2.0
    noise = 3.0 * float(shape.get("deform", {}).get("noise", 0.0))     # noise is not a distance's slope
    got_i, got_d = [], []
    for one in copies(shape):
        b_lo, b_hi = _bounds_one(one)
        cubes, starts, ends = buckets.within(b_lo - grow, b_hi + grow)
        if not len(cubes):
            continue
        formula, order = _implicit_local(one)
        rot, t = one["rot"].T, one["t"]
        at_middle = np.asarray(formula(_turned(cubes - t, rot)[:, order]), dtype=np.float32)
        far = np.abs(at_middle) > half + grow + noise
        if far.any():
            got_i.append(buckets.take(starts[far], ends[far]))
            got_d.append(np.repeat(at_middle[far], ends[far] - starts[far]))
        idx = buckets.take(starts[~far], ends[~far])
        if len(idx):
            got_i.append(idx)
            got_d.append(np.asarray(formula(_turned(points[idx] - t, rot)[:, order]), dtype=np.float32))
    if not got_i:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    if len(got_i) == 1:
        idx, d = got_i[0], got_d[0]
    else:                                                 # copies overlapping: the nearest
        if scratch is None:
            scratch = np.full(len(points), _FAR, dtype=np.float32)
        if stamp is None:
            stamp = np.zeros(len(points), dtype=np.int64)
        for i, d in zip(got_i, got_d):
            scratch[i] = np.minimum(scratch[i], d)
        idx = _distinct(np.concatenate(got_i), stamp)
        d = scratch[idx].copy()
        scratch[idx] = _FAR                               # left clean for the next shape
    return idx, finish(d, shape).astype(np.float32)


#: Points below which fuse_points works on one thread; above, a slab of them a thread.
THREAD_MIN = 1 << 16
#: Threads fuse_points uses: SDF_THREADS, else the machine's cores (at most 16).
THREADS = int(os.environ.get("SDF_THREADS", "0")) or min(os.cpu_count() or 1, 16)
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=THREADS, thread_name_prefix="sdf_sculpt")
    return _POOL


def fuse_points(shapes, rows, points, voxel, bucket, notes, used, extra=0.0):
    """_fuse_points on threads: the points split into runs in their order (each a slab of space,
    as the callers list them, so each run's buckets stay small), each run fused on its own --
    a point's field needs nothing from any other point -- and put back together. numpy lets go
    of Python's lock in its array work, so the runs really run at once. The notes and the rows
    used are the first run's: every run reads the same rows."""
    n = len(points)
    parts = min(THREADS, n // THREAD_MIN)
    if parts < 2:
        return _fuse_points(shapes, rows, points, voxel, bucket, notes, used, extra)
    cuts = np.linspace(0, n, parts + 1).astype(np.int64)
    logs = [(notes, used)] + [([], []) for _ in range(parts - 1)]
    jobs = [_pool().submit(_fuse_points, shapes, rows, points[a:b], voxel, bucket, *logs[k], extra)
            for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))]
    got = [j.result() for j in jobs]
    return (np.concatenate([g[0] for g in got]), any(g[1] for g in got),
            np.concatenate([g[2] for g in got]))


def _fuse_points(shapes, rows, points, voxel, bucket, notes, used, extra=0.0):
    """(field, started, slack): the rows joined at points (n x 3) as fuse_volume joins them on its grid
    -- each row only at the points within its reach, by its Op, Blend, Blend Mode and Avoid,
    groups fused first -- for formula shapes. `bucket`: how big the cubes points are sorted in
    to find a shape's are. `extra`: how much farther out each shape's distance must be true (an
    octree cell's half diagonal and margin: a cell whose middle is past a shape's window can
    still hold it). `slack`: how much nearer the surface can be than the field says at each
    point, by the Extrudes and Noise that reach it (neither moves at a distance's slope)."""
    n = len(points)
    field = np.full(n, _FAR, dtype=np.float32)
    slack = np.zeros(n, dtype=np.float32)
    every = np.arange(n)
    started = False
    if not n:
        return field, started, slack
    buckets = _Buckets(points, bucket)
    scratch = np.full(n, _FAR, dtype=np.float32)
    stamp = np.zeros(n, dtype=np.int64)
    blends = [max(float(r["blend"]), 0.0) + _push(r) if r.get("on", True) else 0.0 for r in rows]
    later = np.maximum.accumulate(blends[::-1])[::-1] if blends else []
    group_at = np.full(n, -1, dtype=np.int64)          # a group's place for each point, while it fuses

    def shape_at(i, reach):
        if shapes[i] is None:
            notes.append(f"{row_name(rows[i], i)}: skipped, not a shape")
            return None
        ids, d = _shape_near(shapes[i], points, reach + 3 * voxel + extra, buckets, scratch, stamp)
        noise = float(shapes[i].get("deform", {}).get("noise", 0.0))
        if noise and len(ids):
            slack[ids] += np.float32(3.0 * noise)
        return ids, d

    def join_in(target, tids, i, row, ids, d):
        """Row i's distance d at points ids joined into target (its entries the points tids)."""
        k = max(float(row["blend"]), 0.0)
        if tids is every:
            pos = ids
        else:                                             # a group: tids's places, by group_at
            pos = group_at[ids]
            keep = pos >= 0
            ids, d, pos = ids[keep], d[keep], pos[keep]
        if row["op"] == "Extrude":
            if len(ids):
                push = np.float32(float(row.get("distance", 0.0)))
                target[pos] -= push * extrude_mask(d, k)
                slack[ids] += abs(push)
            return
        if len(ids) and avoid_names(row) and k > 0:
            near = None
            for j, (other_shape, other) in enumerate(zip(shapes, rows)):
                if j == i or other_shape is None or not other.get("on", True) or row_name(other, j) not in avoid_names(row):
                    continue
                o_ids, o_d = _shape_near(other_shape, points, k + 3 * voxel + extra, buckets, scratch, stamp)
                scratch[o_ids] = o_d
                o = scratch[ids].copy()
                scratch[o_ids] = _FAR
                near = o if near is None else np.minimum(near, o)
            if near is not None:
                k = (k * fade(near / k)).astype(np.float32)
        join = join_of(row)
        if row["op"] == "Intersect":
            kept = target[pos].copy()
            target.fill(_FAR)
            if len(ids):
                target[pos] = join(kept, d, k)
        elif len(ids):
            target[pos] = join(target[pos], d, k)

    for run in runs(rows):
        first = rows[run[0]]
        if not started and first["op"] != "Add":
            notes.append(f"{row_name(first, run[0])}: skipped, nothing above to {first['op'].lower()}")
            continue
        if len(run) == 1:
            got = shape_at(run[0], float(later[run[0]]))
            if got is None:
                continue
            join_in(field, every, run[0], first, *got)
            started = True
            used.append(run[0])
            continue
        members, begun = [], False
        for i in run:
            row = rows[i] if i != run[0] else {**first, "op": "Add", "blend": 0.0, "avoid": ""}
            if not begun and row["op"] != "Add":
                notes.append(f"{row_name(rows[i], i)}: skipped, nothing above in its group to {row['op'].lower()}")
                continue
            got = shape_at(i, max(float(later[i]), blends[run[0]]))
            if got is None:
                continue
            members.append((i, row, got))
            begun = begun or row["op"] != "Extrude"
        if not begun:
            continue
        gids = _distinct(np.concatenate([g[0] for _i, _r, g in members]), stamp)
        group_at[gids] = np.arange(len(gids))
        group = np.full(len(gids), _FAR, dtype=np.float32)
        for i, row, (ids, d) in members:
            join_in(group, gids, i, row, ids, d)
            used.append(i)
        group_at[gids] = -1
        join_in(field, every, run[0], first, gids, group)
        started = True
    np.nan_to_num(field, copy=False, nan=_FAR, posinf=_FAR, neginf=-_FAR)
    return field, started, slack


def _margin(shapes, rows, voxel):
    """How much nearer than its half diagonal the surface may seem from a cell's middle: a few
    cells (marching cubes' normals look one past the cells the surface is in), the widest Noise
    and Extrude (neither moves a distance at a distance's slope)."""
    on = [(s, r) for s, r in zip(shapes, rows) if s is not None and r.get("on", True)]
    noise = max((float(s.get("deform", {}).get("noise", 0.0)) for s, _r in on), default=0.0)
    pushed = max((abs(float(r.get("distance", 0.0))) for _s, r in on if r["op"] == "Extrude"), default=0.0)
    return 3.0 * voxel + noise + pushed


def fuse_sparse(shapes, rows, lo, voxel, dims, notes, used, sharp=False, simplify=0.0):
    """fuse's result worked out sparsely, for a big grid of formula shapes, by an octree: the
    field at the middles of a few big cells; a cell farther from the surface than its half
    diagonal holds none of it (a distance changes no faster than the way moved) and stops
    there, one way or the other, the rest split in eight and so on down to the grid's own
    cells. Only the corners of the cells left at the bottom (the leaves) get the field; the
    other points take the side their cell stopped on. Then marching cubes a tile at a time,
    and the vertices the tiles share welded: the dense grid's surface, at the cost of its skin."""
    cells = np.maximum(np.asarray(dims, dtype=np.int64) - 1, 1)        # the grid's cells a side
    top = max(0, int(np.ceil(np.log2(max(int(cells.max()), 1) / OCTREE_TOP))))
    margin, pushed = OCTREE_MARGIN * voxel, _margin(shapes, rows, voxel) - 3.0 * voxel
    n_top = -(-cells // (1 << top))
    cand = np.indices(tuple(n_top)).reshape(3, -1).T.astype(np.int64)
    levels = []                                               # (level, cells, side): what each level saw
    first = True
    leaves = None
    for level in range(top, -1, -1):
        size = voxel * (1 << level)
        reach = np.sqrt(3.0) / 2.0 * size + margin
        d, started, slack = fuse_points(shapes, rows, lo + (cand + 0.5) * size, voxel, max(8 * size, 16 * voxel),
                                        notes if first else [], used if first else [], extra=reach + pushed)
        if first and not started:
            return None, None, None, notes + ["no surface: everything is cut away"], used
        first = False
        keep = np.abs(d) < reach + slack
        levels.append((level, cand, np.clip(d, -4.0 * size, 4.0 * size).astype(np.float32)))
        if level == 0:
            leaves = cand[keep]
            break
        kids = (cand[keep][:, None, :] * 2 + _OCTANTS[None]).reshape(-1, 3)
        cand = kids[np.all(kids < -(-cells // (1 << (level - 1))), axis=1)]
        if len(cand) > MAX_SPARSE_CELLS:
            notes.append(f"too fine: {len(cand)} cells near the surface (at most {MAX_SPARSE_CELLS}); "
                         "lower Final Resolution")
            return None, None, None, notes, used
    if leaves is None or not len(leaves):
        return None, None, None, notes + ["no surface: everything is cut away"], used
    if sharp:
        got = _mesh_leaves(shapes, rows, leaves, levels, cells, lo, voxel, corners_only=True)
        if got is None:
            return None, None, None, notes + ["no surface: everything is cut away"], used
        verts, faces, normals = _dual_contour(shapes, rows, *got, lo, voxel, dims, simplify)
        if not len(faces):
            return None, None, None, notes + ["no surface: everything is cut away"], used
        return verts, faces, normals, notes, used
    verts, faces, field_n = _mesh_leaves(shapes, rows, leaves, levels, cells, lo, voxel)
    if verts is None:
        return None, None, None, notes + ["no surface: everything is cut away"], used
    faces, normals = _orient(verts, faces)
    normals = _field_normals(field_n, normals)
    return verts, faces, normals, notes, used


def _mesh_leaves(shapes, rows, leaves, levels, cells, lo, voxel, corners_only=False):
    """(verts, faces, normals): marching cubes on the tiles (OCTREE_TILE cells a side) that hold
    leaves -- each point the field where it is a leaf's corner, else the side its cell stopped
    on (finest first) far out -- then the vertices on the tiles' faces welded. A tile's leaf
    corners are found by marking them in it, so a corner on a face two tiles share is worked out
    by both (the same number): no sorting of every corner to find each once.

    corners_only: (cells, values) instead -- the leaves the surface crosses and their eight
    corners' field (for dual contouring), or None."""
    T = OCTREE_TILE
    shift = int(np.log2(T))
    n_tiles = -(-cells // T)
    tile_of = leaves >> shift
    lkey = (tile_of[:, 0] * n_tiles[1] + tile_of[:, 1]) * n_tiles[2] + tile_of[:, 2]
    by = np.argsort(lkey, kind="stable")
    lkey, leaf_local = lkey[by], (leaves & (T - 1))[by]
    tkey, l_start = np.unique(lkey, return_index=True)                 # tiles, ascending
    l_start = np.append(l_start, len(lkey))
    tiles = np.stack(np.unravel_index(tkey, tuple(n_tiles)), axis=1).astype(np.int64)
    # Each tile's leaf corners (slot, local point), tile by tile.
    c_slot, c_loc = [], []
    for b0 in range(0, len(tiles), _TILE_BATCH):
        b1 = min(b0 + _TILE_BATCH, len(tiles))
        mark = np.zeros((b1 - b0, T + 1, T + 1, T + 1), dtype=bool)
        a, z = l_start[b0], l_start[b1]
        slot = np.repeat(np.arange(b1 - b0), np.diff(l_start[b0:b1 + 1]))
        loc = leaf_local[a:z]
        for o in _OCTANTS:
            mark[slot, loc[:, 0] + o[0], loc[:, 1] + o[1], loc[:, 2] + o[2]] = True
        got = np.argwhere(mark)
        c_slot.append(got[:, 0] + b0)
        c_loc.append(got[:, 1:])
    c_slot, c_loc = np.concatenate(c_slot), np.concatenate(c_loc)
    points = lo + (tiles[c_slot] * T + c_loc) * voxel
    values, _s, _slack = fuse_points(shapes, rows, points, voxel, 16 * voxel, [], [])
    values[values == 0.0] = np.float32(1e-6 * voxel)
    c_start = np.searchsorted(c_slot, np.arange(len(tiles) + 1))
    # Each level's cells by the tile they are in (the levels finer than a tile only).
    fine = []
    for level, cand, side in levels:
        if (1 << level) >= T:
            continue
        up = shift - level
        t = cand >> up
        key = (t[:, 0] * n_tiles[1] + t[:, 1]) * n_tiles[2] + t[:, 2]
        slot = np.minimum(np.searchsorted(tkey, key), len(tkey) - 1)
        hit = tkey[slot] == key
        by = np.argsort(slot[hit], kind="stable")
        fine.append((level, slot[hit][by], (cand[hit] - (t[hit] << up))[by], side[hit][by]))
    all_v, all_f, all_n, all_face, count = [], [], [], [], 0
    for b0 in range(0, len(tiles), _TILE_BATCH):
        b1 = min(b0 + _TILE_BATCH, len(tiles))
        nt = b1 - b0
        side = np.full((nt, T, T, T), np.float32(4.0 * T * voxel))
        for level, slot, loc, sd in fine:                         # coarse to fine: the finer say last
            a, z = np.searchsorted(slot, [b0, b1])
            m = T >> level
            arr = np.full((nt, m, m, m), np.nan, dtype=np.float32)
            arr[slot[a:z] - b0, loc[a:z, 0], loc[a:z, 1], loc[a:z, 2]] = sd[a:z]
            if level:
                r = 1 << level
                arr = arr.repeat(r, 1).repeat(r, 2).repeat(r, 3)
            side = np.where(np.isnan(arr), side, arr)
        side[side == 0.0] = np.float32(1e-6 * voxel)
        vol = np.pad(side, ((0, 0), (0, 1), (0, 1), (0, 1)), mode="edge")
        a, z = c_start[b0], c_start[b1]
        vol[c_slot[a:z] - b0, c_loc[a:z, 0], c_loc[a:z, 1], c_loc[a:z, 2]] = values[a:z]
        if corners_only:
            la, lz = l_start[b0], l_start[b1]
            slot = np.repeat(np.arange(nt), np.diff(l_start[b0:b1 + 1]))
            loc = leaf_local[la:lz]
            cv = np.stack([vol[slot, loc[:, 0] + o[0], loc[:, 1] + o[1], loc[:, 2] + o[2]] for o in _OCTANTS], axis=1)
            crossed = (cv.min(axis=1) < 0) & (cv.max(axis=1) > 0)
            all_v.append(tiles[b0 + slot[crossed]] * T + loc[crossed])
            all_f.append(cv[crossed])
            continue
        for j in range(nt):
            tile = tiles[b0 + j]
            size = np.minimum(T, cells - tile * T) + 1
            v = vol[j, :size[0], :size[1], :size[2]]
            if v.min() >= 0 or v.max() <= 0:
                continue
            try:
                pv, pf, pn, _ = marching_cubes(v, 0.0, spacing=(1.0, 1.0, 1.0), allow_degenerate=False)
            except RuntimeError:
                continue
            on_face = np.any((pv <= 1e-6) | (pv >= T - 1e-6), axis=1)
            all_v.append(pv + tile * T)                            # in cells, from lo
            all_f.append(pf + count)
            all_n.append(pn)
            all_face.append(on_face)
            count += len(pv)
    if corners_only:
        if not all_v or not sum(map(len, all_v)):
            return None
        return np.concatenate(all_v), np.concatenate(all_f)
    if not all_v:
        return None, None, None
    cellv = np.concatenate(all_v).astype(np.float64)
    faces = np.concatenate(all_f).astype(np.int64)
    normals = np.concatenate(all_n).astype(np.float64)
    on_face = np.concatenate(all_face)
    # Weld the vertices on tiles' faces: both tiles work them out from the same two values.
    index = np.arange(len(cellv))
    shared = np.flatnonzero(on_face)
    if len(shared):
        q = np.round(cellv[shared] * 64.0).astype(np.int64)        # a 64th of a cell: one number
        m = q.min(axis=0)
        q -= m
        dim = q.max(axis=0) + 1
        key = (q[:, 0] * dim[1] + q[:, 1]) * dim[2] + q[:, 2]
        _u, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        index[shared] = shared[first][inverse.reshape(-1)]
        np.add.at(normals, index[shared], normals[shared] * (index[shared] != shared)[:, None])
    keep_v = index == np.arange(len(cellv))
    renum = np.cumsum(keep_v) - 1
    faces = renum[index[faces]]
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return lo + cellv[keep_v] * voxel, faces[good], normals[keep_v]


# -- dual contouring -----------------------------------------------------------------------
# Sharp: a vertex in each cell the surface crosses, where the planes through its crossings
# (each the field's own normal there) meet best -- on the edge or corner when the cell holds
# one -- and a quad round each grid edge the surface crosses, of its four cells' vertices.

#: A cell's twelve edges: (lower corner, upper corner, axis), corners as _OCTANTS numbers them.
_EDGES = np.array([(a, a + 4, 0) for a in (0, 1, 2, 3)] + [(a, a + 2, 1) for a in (0, 1, 4, 5)]
                  + [(a, a + 1, 2) for a in (0, 2, 4, 6)], dtype=np.int64)
#: The four cells round a grid edge from p along each axis, wound so the quad faces +axis.
_ROUND = np.array([[[0, 0, 0], [0, -1, 0], [0, -1, -1], [0, 0, -1]],
                   [[0, 0, 0], [0, 0, -1], [-1, 0, -1], [-1, 0, 0]],
                   [[0, 0, 0], [-1, 0, 0], [-1, -1, 0], [0, -1, 0]]], dtype=np.int64)
#: A tetrahedron's corners, for a field's gradient from four values (no centre needed).
_TETRA = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], dtype=np.float64)
#: How flat a QEF's second direction must be, of its first, to be taken (a looser one is noise).
QEF_FLAT = 0.02
#: How far past its cell's walls a vertex may go (in cells), to a corner just over them.
QEF_REACH = 0.5
#: How strong a cell's second normal direction must be, of its first, for its vertex to be on
#: a crease: its faces then take their own side's normal, not the field's.
CREASE = 0.2
#: Faces at a crease vertex smoothed together when their normals are within this (degrees).
CREASE_ANGLE = 40.0
#: Sharp's Simplify: cells merged up to 2 ** this a side (an octree tile's size).
MERGE_LEVELS = 5
#: Normals in a merged block within this of their mean (degrees): one sheet, flat enough.
MERGE_CONE = 30.0


def field_gradient(shapes, rows, points, voxel):
    """The fused field's unit gradient at points, by four values a hundredth of a cell round each."""
    h = 0.01 * voxel
    probe = (points[:, None, :] + h * _TETRA[None]).reshape(-1, 3)
    f, _s, _slack = fuse_points(shapes, rows, probe, voxel, 16 * voxel, [], [])
    g = np.einsum("nk,kj->nj", f.reshape(-1, 4).astype(np.float64), _TETRA) / (4.0 * h)
    return g / np.maximum(_length(g)[:, None], 1e-20)


def _sums(columns, owner, n):
    """(n, k): each owner's (0..n-1) sum of each of the k columns (1-D, one value a row): a
    bincount a column, which reads each once -- np.add.at, or gathering the rows into one
    matrix by owner, moves many times the memory for the same sums."""
    return np.stack([np.bincount(owner, weights=c, minlength=n) for c in columns], axis=1)


#: A symmetric 3x3's six entries (xx xy xz yy yz zz), and their places in the full nine.
_SYM_A, _SYM_B = np.array([0, 0, 0, 1, 1, 2]), np.array([0, 1, 2, 1, 2, 2])
_SYM_FULL = np.array([0, 1, 2, 1, 3, 4, 2, 4, 5])


def _qef(points, normals, owner, n, lo_cell):
    """Each cell's vertex: least squares of the planes (point, normal) its crossings give, from
    their mean, directions the planes hardly fix left at the mean; kept near its cell. Also how
    strong each cell's second normal direction is, of its first."""
    count = np.bincount(owner, minlength=n).astype(np.float64)
    mass = np.zeros((n, 3))
    np.add.at(mass, owner, points)
    mass /= np.maximum(count, 1)[:, None]
    ata = np.zeros((n, 3, 3))
    np.add.at(ata, owner, normals[:, :, None] * normals[:, None, :])
    off = np.einsum("ij,ij->i", normals, points - mass[owner])
    atb = np.zeros((n, 3))
    np.add.at(atb, owner, normals * off[:, None])
    w, v = np.linalg.eigh(ata)                                    # ascending
    top = np.maximum(w[:, 2:3], 1e-30)
    inv = np.where(w > QEF_FLAT * top, 1.0 / np.maximum(w, 1e-30), 0.0)
    x = mass + np.einsum("nij,nj,nkj,nk->ni", v, inv, v, atb)
    x = np.clip(x, lo_cell - QEF_REACH, lo_cell + 1.0 + QEF_REACH)
    return x, w[:, 1] / top[:, 0]


def _corner_pieces():
    """(piece, count): for each of a cell's 256 inside/outside patterns, the piece of surface each
    inside corner's crossings make (-1 outside), and how many: inside corners joined along the
    cube's edges are one piece; two that only touch across a face's diagonal are two (the
    choice its neighbour makes too, from the same face, so the pieces meet up)."""
    piece = np.full((256, 8), -1, dtype=np.int64)
    count = np.zeros(256, dtype=np.int64)
    links = [(int(a), int(b)) for a, b, _x in _EDGES]
    for config in range(256):
        inside = [(config >> k) & 1 for k in range(8)]
        label = list(range(8))

        def root(k):
            while label[k] != k:
                k = label[k]
            return k
        for a, b in links:
            if inside[a] and inside[b]:
                label[root(a)] = root(b)
        roots = sorted({root(k) for k in range(8) if inside[k]})
        for k in range(8):
            if inside[k]:
                piece[config, k] = roots.index(root(k))
        count[config] = len(roots)
    return piece, count


_PIECE, _PIECES = _corner_pieces()
#: Each axis's cell edge from a lower corner: _EDGE_OF[axis, corner] is its number in _EDGES.
_EDGE_OF = np.full((3, 8), -1, dtype=np.int64)
for _k, (_a, _b, _x) in enumerate(_EDGES):
    _EDGE_OF[_x, _a] = _k


def _dual_contour(shapes, rows, cells, values, lo, voxel, dims, simplify=0.0):
    """(verts, faces, normals) by dual contouring the cells (n x 3, in grid cells) the surface
    crosses, their eight corners' field values (n x 8). A vertex for each piece of surface in a
    cell (_corner_pieces): two sheets through one cell stay two. simplify: merge blocks of cells
    on flat parts into one vertex while it stays this many cells from their crossings' planes."""
    order = np.argsort(_cell_key(cells, dims))
    cells, values = cells[order], values[order]
    ckey = _cell_key(cells, dims)
    config = ((values < 0) * (1 << np.arange(8))).sum(axis=1)
    first_v = np.concatenate([[0], np.cumsum(_PIECES[config])])
    n = int(first_v[-1])                                           # vertices: pieces of cells
    va, vb = values[:, _EDGES[:, 0]], values[:, _EDGES[:, 1]]
    ci, ei = np.nonzero((va < 0) != (vb < 0))
    a, b = va[ci, ei].astype(np.float64), vb[ci, ei].astype(np.float64)
    t = a / (a - b)
    start = cells[ci] + _OCTANTS[_EDGES[ei, 0]]
    axis = _EDGES[ei, 2]
    at = start.astype(np.float64)
    at[np.arange(len(at)), axis] += t
    inside_corner = np.where(a < 0, _EDGES[ei, 0], _EDGES[ei, 1])
    owner = first_v[ci] + _PIECE[config[ci], inside_corner]        # each crossing's vertex
    v_cell = np.repeat(np.arange(len(cells)), _PIECES[config])
    # Each crossing's normal once (an edge is in four cells).
    ekey = _cell_key(start, dims) * 3 + axis
    _u, first, inverse = np.unique(ekey, return_index=True, return_inverse=True)
    normal = field_gradient(shapes, rows, lo + at[first] * voxel, voxel)[inverse.reshape(-1)]
    vert, second = _qef(at, normal, owner, n, cells[v_cell].astype(np.float64))
    smooth = np.zeros((n, 3))
    np.add.at(smooth, owner, normal)
    smooth /= np.maximum(_length(smooth)[:, None], 1e-20)
    crease = second > CREASE
    vid = np.arange(n)
    if simplify > 0:
        vid, vert, smooth, crease = _merge_flat(cells[v_cell], at, normal, owner, vert, smooth, crease, dims,
                                                simplify)
    # A quad round each crossed edge whose lower end is a cell's first corner: in each of the four
    # cells, the vertex of the piece that edge is in.
    own = _OCTANTS[_EDGES[ei, 0]].sum(axis=1) == 0
    e_cell, e_axis = cells[ci[own]], axis[own]
    inside = va[ci[own], ei[own]] < 0                              # inside at the lower end: faces +axis
    quad_cells = e_cell[:, None, :] + _ROUND[e_axis]               # (m, 4, 3)
    qkey = _cell_key(quad_cells.reshape(-1, 3), dims)
    pos = np.minimum(np.searchsorted(ckey, qkey), len(ckey) - 1).reshape(-1, 4)
    found = (ckey[pos.reshape(-1)] == qkey).reshape(-1, 4).all(axis=1)
    pos, e_axis, inside, quad_cells, e_cell = pos[found], e_axis[found], inside[found], quad_cells[found], e_cell[found]
    lower = (e_cell[:, None, :] - quad_cells)                      # the edge's lower end in each cell
    corner = (lower[:, :, 0] * 4 + lower[:, :, 1] * 2 + lower[:, :, 2])
    upper = corner + np.array([4, 2, 1])[e_axis][:, None]
    in_corner = np.where(inside[:, None], corner, upper)
    quads = first_v[pos] + _PIECE[config[pos], in_corner]
    flip = ~inside
    quads[flip] = quads[flip][:, ::-1]
    # Two triangles each, split along the shorter diagonal.
    p = vert[vid[quads]]
    short = _length(p[:, 0] - p[:, 2]) <= _length(p[:, 1] - p[:, 3])
    tris = np.concatenate([np.where(short[:, None], quads[:, [0, 1, 2]], quads[:, [0, 1, 3]]),
                           np.where(short[:, None], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])])
    cell_tris = tris
    for _round in range(8):
        tris = vid[cell_tris]
        tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
        if simplify <= 0:
            break
        # A merge can fold two triangles onto each other, back to back: both go.
        _u, inverse, counts = np.unique(np.sort(tris, axis=1), axis=0, return_inverse=True, return_counts=True)
        tris = tris[counts[inverse.reshape(-1)] == 1]
        # An edge more than two faces share: the merged vertices at its ends are taken apart again.
        half = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        key = half[:, 0].astype(np.int64) * len(vert) + half[:, 1]
        _k, counts = np.unique(key, return_counts=True)
        bad = _k[counts > 1]
        if not len(bad):
            break
        apart = np.unique(np.concatenate([bad // len(vert), bad % len(vert)]))
        apart = apart[apart >= n]                                   # merged ones only
        if not len(apart):
            break
        undo = np.isin(vid, apart)
        vid[undo] = np.arange(n)[undo]
    if simplify > 0:
        used, tris = np.unique(tris, return_inverse=True)
        tris = tris.reshape(-1, 3)
        vert, smooth, crease = vert[used], smooth[used], crease[used]
    return _crease_split(lo + vert * voxel, tris, smooth, crease)


def _merge_flat(cells, at, normal, ci, vert, smooth, crease, dims, tolerance):
    """(vid, verts, smooth, crease): blocks of 2, 4, ... cells a side merged into one vertex, a level
    at a time, while every block below merged too, their crossings' normals are within MERGE_CONE
    of their mean and the planes through them meet within `tolerance` cells (RMS) of one point in
    the block: a flat face's cells, not an edge's or a thin wall's two sides. vid: each cell's vertex.

    The crossings' sums are taken once a cell, and each level's from the level below's blocks (a
    quarter as many or so), not from every crossing again; only a block that could merge (all of
    it merged below, more than one cell) is solved."""
    n = len(cells)
    vid = np.arange(n)
    verts, smooth_l, crease_l = [vert], [smooth], [crease]
    count = n
    proj = np.einsum("ij,ij->i", normal, at)
    # Sums a block needs, by column: nn (6), n * proj (3), proj ** 2, at (3), n (3), crossings, cells.
    columns = ([normal[:, i] * normal[:, j] for i, j in zip(_SYM_A, _SYM_B)] + [normal[:, k] * proj for k in range(3)]
               + [proj * proj] + list(at.T) + list(normal.T) + [np.ones(len(at))])
    sums = np.concatenate([_sums(columns, ci, n), np.ones((n, 1))], axis=1)
    coords = np.asarray(cells, dtype=np.int64)                     # each block below's, in its level's cells
    v_block = np.arange(n)                                         # each cell's block, a level at a time
    ok_below = np.ones(n, dtype=bool)                              # each block below: merged (or one cell)
    cos_cone = np.cos(np.radians(MERGE_CONE))
    for level in range(1, MERGE_LEVELS + 1):
        _u, first, inv = np.unique(_cell_key(coords >> 1, dims), return_index=True, return_inverse=True)
        inv = inv.reshape(-1)                                      # each block below's block
        m = len(_u)
        sums = _sums(np.ascontiguousarray(sums.T), inv, m)
        coords = (coords >> 1)[first]
        v_block = inv[v_block]
        all_ok = np.bincount(inv, weights=(~ok_below).astype(np.float64), minlength=m) == 0
        many = sums[:, 17] > 1
        merge = np.zeros(m, dtype=bool)
        cand = np.flatnonzero(all_ok & many)
        mean = np.zeros((m, 3))
        x = np.zeros((m, 3))
        if len(cand):
            s_ = sums[cand]
            cnt = s_[:, 16]
            a = s_[:, _SYM_FULL].reshape(-1, 3, 3)
            b, c = s_[:, 6:9], s_[:, 9]
            mass = s_[:, 10:13] / np.maximum(cnt, 1)[:, None]
            mean_c = s_[:, 13:16] / np.maximum(_length(s_[:, 13:16])[:, None], 1e-20)
            w, v = np.linalg.eigh(a)
            top = np.maximum(w[:, 2:3], 1e-30)
            winv = np.where(w > QEF_FLAT * top, 1.0 / np.maximum(w, 1e-30), 0.0)
            x_c = mass + np.einsum("nij,nj,nkj,nk->ni", v, winv, v, b - np.einsum("nij,nj->ni", a, mass))
            corner = (coords[cand] << level).astype(np.float64)
            inside = np.all((x_c >= corner) & (x_c <= corner + (1 << level)), axis=1)   # its own point, unclamped
            err = np.einsum("ni,nij,nj->n", x_c, a, x_c) - 2 * np.einsum("ni,ni->n", x_c, b) + c
            rms = np.sqrt(np.maximum(err, 0.0) / np.maximum(cnt, 1))
            mean[cand], x[cand] = mean_c, x_c
            # Wide: a crossing in the block whose normal is past the cone round the mean.
            e = v_block[ci]
            looked = np.zeros(m, dtype=bool)
            looked[cand[inside & (rms < tolerance)]] = True
            sel = np.flatnonzero(looked[e])
            wide = np.zeros(m, dtype=bool)
            if len(sel):
                off = np.einsum("ij,ij->i", normal[sel], mean[e[sel]]) < cos_cone
                wide[np.unique(e[sel][off])] = True
            merge = looked & ~wide
        alone = all_ok & ~many                                     # one cell: as good as merged
        if not merge.any() and not alone.any():
            break
        new_id = np.full(m, -1)
        new_id[merge] = count + np.arange(merge.sum())
        count += int(merge.sum())
        verts.append(x[merge])
        smooth_l.append(mean[merge])
        crease_l.append(np.zeros(int(merge.sum()), dtype=bool))
        took = merge[v_block]
        vid[took] = new_id[v_block[took]]
        ok_below = merge | alone
    return vid, np.concatenate(verts), np.concatenate(smooth_l), np.concatenate(crease_l)


def _cell_key(c, dims):
    c = np.asarray(c, dtype=np.int64) + 1                          # a cell below the grid's first: 0
    span = np.asarray(dims, dtype=np.int64) + 2
    return (c[..., 0] * span[1] + c[..., 1]) * span[2] + c[..., 2]


def _crease_split(verts, tris, smooth, crease):
    """(verts, faces, normals): a vertex on a crease split in one per side, each its side's faces'
    normal (those within CREASE_ANGLE of each other); the rest the field's normal."""
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    unit = fn / np.maximum(_length(fn)[:, None], 1e-30)
    corner_v = tris.reshape(-1)
    corner_f = np.repeat(np.arange(len(tris)), 3)
    sharp = crease[corner_v]
    normal = smooth[corner_v].copy()
    if sharp.any():
        # Pairs of corners at the same crease vertex: each takes the faces near its own side.
        sel = np.flatnonzero(sharp)
        by = sel[np.argsort(corner_v[sel], kind="stable")]
        vv = corner_v[by]
        starts = np.flatnonzero(np.r_[True, vv[1:] != vv[:-1]])
        sizes = np.diff(np.r_[starts, len(vv)])
        group = np.repeat(np.arange(len(starts)), sizes)
        rank = np.arange(len(vv)) - np.repeat(starts, sizes)
        left = np.repeat(np.arange(len(vv)), sizes[group])
        right = np.repeat(starts[group], sizes[group]) + (np.arange(len(left)) - np.repeat(np.cumsum(sizes[group]) - sizes[group], sizes[group]))
        fa, fb = corner_f[by[left]], corner_f[by[right]]
        near = np.einsum("ij,ij->i", unit[fa], unit[fb]) > np.cos(np.radians(CREASE_ANGLE))
        acc = np.zeros((len(vv), 3))
        np.add.at(acc, left[near], fn[fb[near]])
        normal[by] = acc / np.maximum(_length(acc)[:, None], 1e-30)
        del rank
    # One vertex per (vertex, normal): the smooth ones stay one.
    q = np.round(normal * 1000.0).astype(np.int64) + 1024
    key = np.where(sharp, ((corner_v.astype(np.int64) * 2048 + q[:, 0]) * 2048 + q[:, 1]) * 2048 + q[:, 2],
                   corner_v.astype(np.int64) * 2048 ** 3)
    _u, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    out_n = normal[first]
    out_n /= np.maximum(_length(out_n)[:, None], 1e-30)
    return verts[corner_v[first]], inverse.reshape(-1, 3), out_n


def fuse(shapes, rows, resolution, sharp=False, simplify=0.0):
    """(verts, faces, normals, notes, used) of the shapes joined by their rows' ops.

    shapes[i] is row i's shape as read_shape gives it (or None); verts is None when there is
    no surface. `used` are the rows whose shape went into the result. `sharp`: by dual
    contouring (its edges and corners where the shapes' are), for formula shapes only;
    `simplify` merges its cells on flat parts (see _merge_flat).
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
    if sharp and not sparse_ok(shapes, rows):
        notes.append("Sharp needs formula shapes only (a Mesh row): smooth instead")
        sharp = False
    if sharp or (sparse_ok(shapes, rows) and int(np.prod(dims)) > SPARSE_FROM):
        return fuse_sparse(shapes, rows, lo, voxel, dims, notes, used, sharp, simplify)
    volume, started = fuse_volume(shapes, rows, lo, voxel, dims, notes, used)
    if not started or volume.min() >= 0 or volume.max() <= 0:
        return None, None, None, notes + ["no surface: everything is cut away"], used
    try:
        # A cell exactly on the surface (a profile's corner on the grid) is put a hair outside: left at
        # 0, marching cubes can join it into both sides and leave an edge four faces share.
        volume[volume == 0.0] = np.float32(1e-6 * voxel)
        verts, faces, field_n, _v = marching_cubes(volume, 0.0, spacing=(voxel, voxel, voxel), allow_degenerate=False)
    except RuntimeError:   # skimage finds no crossing (a surface only touching the grid's cells)
        return None, None, None, notes + ["no surface: everything is cut away"], used
    verts = verts.astype(np.float64) + lo
    faces, normals = _orient(verts, faces.astype(np.int64))
    normals = _field_normals(field_n, normals)
    return verts, faces, normals, notes, used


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


def _row(node, i, names=_COLUMNS, rows=None):
    """Row i's cells by name (only `names`): the list looked up once, not once a cell."""
    rows = _rows(node) if rows is None else rows
    return {n: rows.get_indexed_param(n, i).value for n in names}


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
            "ew": 0.3, "ns": 0.3, "radius": {"Torus": 0.15, "Revolve": 0.03}.get(form, 0.1), "radius_end": 0.1,
            "curve": {"Revolve": PROFILE, "Outline": OUTLINE, "Text": TEXT}.get(form, CURVE), "font": "",
            "bevel": 0.0, "shell": 0.0, "inflate": 0.0, "distance": 0.05, **{n: False for n in _MIRROR},
            "count": 1, **{n: 0.0 for n in _STEP}, "turn": 0.0, "turn_axis": "Y", **{n: 0.0 for n in _PIVOT},
            "count2": 1, **{n: 0.0 for n in _STEP2},
            "group": "", "avoid": "", "twist": 0.0, "bend": 0.0, "taper": 0.0, **{n: 0.0 for n in _ELONGATE},
            "noise": 0.0, "noise_size": 0.1}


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
    spec = deform_of(row, shape) if shape["kind"] in FORMULA else None
    shape = bevel(shape, float(row["bevel"]))
    if spec:
        shape = {**shape, "deform": spec}
    shape = {**shape, "shell": max(float(row["shell"]), 0.0), "inflate": float(row["inflate"])}
    if shape["kind"] != "Mesh":   # a triangle mesh's mirror image would overlap it: not one closed mesh
        shape["mirror"] = [bool(row[n]) for n in _MIRROR]
        spec = array_of(row)
        if spec:
            shape["array"] = spec
    return shape


def array_of(row):
    """A row's Array (count, step, turn, count2, step2), None for one copy. At most MAX_COPIES."""
    count, count2 = max(int(row.get("count", 1) or 1), 1), max(int(row.get("count2", 1) or 1), 1)
    if count * count2 == 1:
        return None
    if count * count2 > MAX_COPIES:
        count2 = max(MAX_COPIES // count, 1)
        count = min(count, MAX_COPIES)
    axis = row.get("turn_axis") if row.get("turn_axis") in TURN_AXES else "Y"
    return {"count": count, "step": [float(row.get(n, 0.0)) for n in _STEP], "turn": float(row.get("turn", 0.0)),
            "axis": axis, "pivot": [float(row.get(n, 0.0) or 0.0) for n in _PIVOT],
            "count2": count2, "step2": [float(row.get(n, 0.0)) for n in _STEP2]}


class _Buckets:
    """Points sorted into cubes `size` a side, to find the ones in a box without looking at all."""

    def __init__(self, points, size):
        self.lo, self.size = points.min(axis=0), float(size)
        cell = np.floor((points - self.lo) / self.size).astype(np.int64)
        self.dims = cell.max(axis=0) + 1
        key = (cell[:, 0] * self.dims[1] + cell[:, 1]) * self.dims[2] + cell[:, 2]
        self.order = np.argsort(key, kind="stable")
        self.keys = key[self.order]

    def within(self, box_lo, box_hi):
        """(cubes, starts, ends): the cubes the box touches that hold points (their middles),
        and where their points are in `order`."""
        i0 = np.maximum(np.floor((np.asarray(box_lo) - self.lo) / self.size).astype(np.int64), 0)
        i1 = np.minimum(np.floor((np.asarray(box_hi) - self.lo) / self.size).astype(np.int64), self.dims - 1)
        none = np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        if np.any(i1 < i0):
            return none
        grid = np.stack(np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(i0, i1)), indexing="ij"), -1).reshape(-1, 3)
        key = (grid[:, 0] * self.dims[1] + grid[:, 1]) * self.dims[2] + grid[:, 2]
        a = np.searchsorted(self.keys, key)
        b = np.searchsorted(self.keys, key, side="right")
        keep = b > a
        if not keep.any():
            return none
        return self.lo + (grid[keep] + 0.5) * self.size, a[keep], b[keep]

    def take(self, starts, ends):
        """The indices of the points from `starts` to `ends` in `order`."""
        lengths = ends - starts
        total = int(lengths.sum()) if len(starts) else 0
        if not total:
            return np.zeros(0, dtype=np.int64)
        # Each run starts..ends laid end to end: a running count, shifted per run to its start.
        before = np.cumsum(lengths) - lengths
        return self.order[np.arange(total) + np.repeat(starts - before, lengths)]


def shape_field(shape, points, pad=None, buckets=None):
    """A shape's signed distance at points, its Bevel, Mirror, Inflate and Thickness done; a
    triangle mesh's distance to its nearest point (unsigned).

    With pad, each copy is measured only at the points within pad of its box (found by
    buckets), the rest _FAR: an array of a thousand chain links measured at every vertex of a
    bicycle is mostly far."""
    if shape["kind"] == "Mesh":
        return cKDTree(shape["points"]).query(points)[0] - float(shape.get("inflate", 0.0))
    every = copies(shape)
    if pad is None:
        best = None
        for one in every:
            formula, order = _implicit_local(one)
            d = formula(_turned(points - one["t"], one["rot"].T)[:, order])
            best = d if best is None else np.minimum(best, d)
        return finish(best, shape)
    if buckets is None:
        buckets = _Buckets(points, max(pad, 1e-6))
    grow = pad + float(shape.get("bevel", 0.0)) + abs(float(shape.get("inflate", 0.0))) \
        + max(float(shape.get("shell", 0.0)), 0.0)
    best = np.full(len(points), _FAR, dtype=np.float64)
    half = np.sqrt(3.0) * buckets.size / 2.0
    noise = 3.0 * float(shape.get("deform", {}).get("noise", 0.0))
    for one in every:
        b_lo, b_hi = _bounds_one(one)
        cubes, starts, ends = buckets.within(b_lo - grow, b_hi + grow)
        if not len(cubes):
            continue
        formula, order = _implicit_local(one)
        rot, t = one["rot"].T, one["t"]
        # A cube far from the copy: its points take its middle's distance (see _shape_near).
        at_middle = formula(_turned(cubes - t, rot)[:, order])
        far = np.abs(at_middle) > half + grow + noise
        if far.any():
            idx = buckets.take(starts[far], ends[far])
            fill = np.repeat(at_middle[far], ends[far] - starts[far])
            best[idx] = np.minimum(best[idx], fill)
        idx = buckets.take(starts[~far], ends[~far])
        if len(idx):
            d = formula(_turned(points[idx] - t, rot)[:, order])
            best[idx] = np.minimum(best[idx], d)
    return finish(best, shape)


def _dress_pad(shapes, rows, verts):
    """How far from its shapes a face can be and still need their true distance to be dressed:
    the widest Blend, Extrude and Noise, and a few cells."""
    on = [(s, r) for s, r in zip(shapes, rows) if s is not None and r.get("on", True)]
    blend = max((max(float(r["blend"]), 0.0) + _push(r) for _s, r in on), default=0.0)
    pushed = max((abs(float(r.get("distance", 0.0))) for _s, r in on if r["op"] == "Extrude"), default=0.0)
    noise = max((float(s.get("deform", {}).get("noise", 0.0)) for s, _r in on), default=0.0)
    span = float(np.max(verts.max(axis=0) - verts.min(axis=0))) if len(verts) else 1.0
    return blend + pushed + noise + span / 200.0


def shape_distance(shape, points):
    """How far points are from a shape's surface (unsigned): shape_field's size."""
    return np.abs(shape_field(shape, points))


def owners(shapes, rows, verts, faces):
    """The row each triangle is the surface of: the shape it lies nearest, by its middle -- an
    added shape's skin, a subtracted one's cut. -1 where no shape is on."""
    middles = verts[faces].mean(axis=1)
    best = np.full(len(faces), np.inf)
    out = np.full(len(faces), -1, dtype=np.int64)
    pad = _dress_pad(shapes, rows, verts) if len(middles) else None
    buckets = _Buckets(middles, pad) if pad else None
    for i, (shape, row) in enumerate(zip(shapes, rows)):
        if shape is None or not row.get("on", True):
            continue
        d = np.abs(shape_field(shape, middles, pad, buckets))
        nearer = d < best
        best[nearer], out[nearer] = d[nearer], i
    return out


def _dressed(row):
    """Whether a row says what its faces are: a Material, or a Colour of its own."""
    color = tuple(round(float(c), 4) for c in (row.get("color") or DEFAULT_COLOR))
    return bool((row.get("material") or "").strip()) or color != DEFAULT_COLOR


def _look(row):
    return (row.get("material") or "").strip(), tuple(round(float(c), 4) for c in (row.get("color") or DEFAULT_COLOR))


def dress(shapes, rows, verts, faces):
    """The row each triangle takes its Material and Colour from; -1 with none at all.

    The added rows of one look (Material and Colour) are joined as fuse joins them, Blends
    and all, and a triangle is the look whose joined surface it lies nearest: a body of
    shapes blended round over a wide Blend is its own skin, which stands out from each shape
    by up to a quarter of the Blend -- by single shapes, a small eye under it would take the
    faces round it. A dressed cut is its own; one with neither is its neighbour's."""
    middles = verts[faces].mean(axis=1)
    pad = _dress_pad(shapes, rows, verts) if len(middles) else None
    buckets = _Buckets(middles, pad) if pad else None
    looks = {}                                  # key -> [first row, joined field]
    for i, (shape, row) in enumerate(zip(shapes, rows)):
        if shape is None or not row.get("on", True) or not _dressed(row):
            continue
        if row["op"] == "Extrude":
            continue                            # painted over the rest below
        d = shape_field(shape, middles, pad, buckets)
        key = _look(row) if row["op"] == "Add" else ("cut", i)
        if key in looks:
            looks[key][1] = join_of(row)(looks[key][1], d, max(float(row["blend"]), 0.0))
        else:
            looks[key] = [i, d]
    out = np.full(len(faces), -1, dtype=np.int64)
    if looks:
        firsts = np.array([v[0] for v in looks.values()])
        out = firsts[np.argmin(np.abs(np.stack([v[1] for v in looks.values()])), axis=0)]
    for i, (shape, row) in enumerate(zip(shapes, rows)):
        if shape is not None and row.get("on", True) and row["op"] == "Extrude" and _dressed(row):
            out[shape_field(shape, middles, pad, buckets) <= max(float(row["blend"]), 0.0) / 2 + 1e-6] = i
    return out


def _part_name(row):
    return Tf.MakeValidIdentifier((row.get("material") or "").strip()) if (row.get("material") or "").strip() else ""


def _colors(rows, whose):
    table = np.asarray([tuple(r.get("color") or DEFAULT_COLOR) for r in rows] + [DEFAULT_COLOR], dtype=np.float32)
    return table[np.where(whose >= 0, whose, len(rows))]


def write_parts(stage, out_path, verts, faces, normals, rows, whose, mode):
    """The parts the rows' Materials make: face subsets (family materialBind) of the mesh at
    out_path, named for them, or (Meshes) a mesh each under out_path, an Xform; a face no
    Material is nearest to goes in REST. Each face is coloured its row's Colour
    (primvars:displayColor), so the parts show before any material is bound. When every face
    has the one Material, the mesh has no subset: its material binds to the mesh itself."""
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
    if len(groups) == 1:
        return 0    # every face one Material: a subset of them all says nothing; bind it to the mesh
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
    if chunk.preview_cook(node):   # a handle is dragged: rough, and cooked in full on release
        resolution = min(resolution, max(DRAG_RESOLUTION, resolution // 3))
    cache = UsdGeom.XformCache()
    by_path = {str(p): read_shape(stage, p, out_path, cache) for p in found}
    shapes = [shape_of(stage, r, out_path, cache, by_path) if r["on"] else None for r in rows]
    sharp = node.get_param("surface").value == "Sharp"
    simplify = float(node.get_param("simplify").value) if sharp else 0.0
    key = (repr(rows), resolution, sharp, simplify, tuple(_key_of(s) for s in shapes))
    cached = _CACHE.get(id(node))
    if cached is not None and cached[0] == key:
        return cached[1]
    result = fuse(shapes, rows, resolution, sharp, simplify)
    verts, used = result[0], result[4]
    note = field_note(shapes, rows, used, resolution, verts) if verts is not None else None
    result = (*result, note)
    _CACHE[id(node)] = (key, result, {"shapes": shapes, "rows": rows})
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


def _row_label(row, i) -> str:
    """A row in one line, for its folded header: '2  Sphere 2  Subtract  smooth 0.1', its Group
    first in brackets when it has one: '3  [handle] Torus 3  Add'."""
    group = (row.get("group") or "").strip()
    text = f"{i}  {f'[{group}] ' if group else ''}{row_name(row, i)}  {row['op']}"
    if float(row["blend"]) > 0:
        text += f"  {row['blend_mode'].lower()} {float(row['blend']):.2g}"
    return text if row["on"] else text + "  (off)"


#: What a row's folded label shows: only these are read to label it.
_LABEL_COLUMNS = ("name", "form", "mesh", "on", "group", "op", "blend", "blend_mode")
# Sculpts being labelled: a label set sends a change, which would label them again inside it.
_LABELLING: set = set()


def _label_rows(node) -> None:
    if id(node) in _LABELLING:
        return
    _LABELLING.add(id(node))
    try:
        rows = _rows(node)
        for i, group in enumerate(getattr(rows, "proxy_params", ())[: rows.size]):
            label = _row_label(_row(node, i, _LABEL_COLUMNS, rows), i)
            if group.label != label:
                group.label = label
    finally:
        _LABELLING.discard(id(node))


def _stable_key(shape):
    """_key_of, the same between processes (hash() of a str is salted per process): for the disk cache."""
    if shape is None or shape["kind"] in ("Mesh", "Prism"):
        return _key_of(shape)
    return zlib.crc32(repr({k: (v.round(9).tolist() if isinstance(v, np.ndarray) else v)
                            for k, v in shape.items()}).encode())


def cache_key(node):
    """What the cook cache keys a sculpt on beyond its params: the shapes it reads from the stage.

    Shapes (shapes_path) and Mesh rows read prims, and every shape is placed in the sculpt's
    space, its output's parent: their geometry and transforms are inputs the params can't
    show. None while a handle is dragged: that cook is a rough preview, which must not be
    stored under the full cook's key, nor read one back.

    Labels the rows too: asked before every cook, a read-back's as well, which runs no
    execute, and the rows' folded labels are the editor's, not the cook's.
    """
    _label_rows(node)
    if chunk.preview_cook(node):
        return None
    out_path = _out_path(node)
    stage = node.get_stage()
    if out_path is None or stage is None:
        return ()
    rows = [_row(node, i) for i in range(_rows(node).size)]
    ours = [r["mesh"] for r in rows if r["form"] == "Mesh"]
    found = find_shapes(stage, node.get_param("shapes_path").value, out_path, ours)
    if not found and not ours:
        return ()      # the sculpt's own shapes only: its params say everything
    cache = UsdGeom.XformCache()
    by_path = {str(p): read_shape(stage, p, out_path, cache) for p in found}
    shapes = [shape_of(stage, r, out_path, cache, by_path) if r["on"] else None for r in rows]
    return ([str(p) for p in found], [_stable_key(sh) for sh in shapes])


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


def _stage_mesh(node):
    """(verts, triangles) of the mesh the sculpt last wrote, its parts' meshes together; None
    when there is none."""
    out_path, stage = _out_path(node), node.get_stage()
    prim = stage.GetPrimAtPath(out_path) if out_path is not None and stage is not None else None
    if not prim:
        return None
    verts, tris, at = [], [], 0
    for p in Usd.PrimRange(prim):
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts = np.asarray(m.GetPointsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
        counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
        idx = np.asarray(m.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
        if not len(pts) or not len(counts):
            continue
        if np.all(counts == 3):
            tri = idx.reshape(-1, 3)
        else:                                  # fans, for a mesh with other faces
            start = np.concatenate([[0], np.cumsum(counts)[:-1]])
            tri = np.array([(idx[s0], idx[s0 + k], idx[s0 + k + 1])
                            for s0, c in zip(start, counts) for k in range(1, c - 1)], dtype=np.int64).reshape(-1, 3)
        verts.append(pts)
        tris.append(tri + at)
        at += len(pts)
    if not verts:
        return None
    return np.concatenate(verts), np.concatenate(tris)


def _held(node):
    """The last fuse this process made for the sculpt, while it is still the mesh on the stage;
    else that mesh and the rows' shapes, read from the stage: a cook read back from the cook
    cache runs no fuse, and what an earlier fuse held is not its mesh."""
    held = _CACHE.get(id(node))
    mesh = _stage_mesh(node)
    if mesh is None:
        return held
    verts, faces = mesh
    if (held is not None and held[1][0] is not None and len(held[1][0]) == len(verts)
            and len(held[1][1]) == len(faces)
            and np.allclose(np.asarray(held[1][0], dtype=np.float64).sum(axis=0), verts.sum(axis=0), atol=1e-3)):
        return held
    out_path, stage = _out_path(node), node.get_stage()
    rows = [_row(node, i) for i in range(_rows(node).size)]
    ours = [r["mesh"] for r in rows if r["form"] == "Mesh"]
    found = find_shapes(stage, node.get_param("shapes_path").value, out_path, ours)
    cache = UsdGeom.XformCache()
    by_path = {str(p): read_shape(stage, p, out_path, cache) for p in found}
    shapes = [shape_of(stage, r, out_path, cache, by_path) if r["on"] else None for r in rows]
    # No key: the next cook's _result fuses, as it would have.
    held = (None, (verts, faces), {"shapes": shapes, "rows": rows})
    _CACHE[id(node)] = held
    return held


def gizmo_elements(node, gizmo):
    """What each dot stands for: the part of the mesh its shape made, lit whole under the mouse
    and when picked, and picked by a click anywhere on it."""
    if gizmo != "pick":
        return None
    held = _held(node)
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


# -- copy and paste ----------------------------------------------------------------------

#: The keys the dots answer: Ctrl+C copies the shape being edited, Ctrl+V pastes it.
KEYS = ["CTRL+C", "CTRL+V"]

# The row last copied, any sculpt's: a shape copied in one pastes into another.
_CLIPBOARD: dict = {}
# A paste whose place the mouse is still choosing, {id(chunk): (its row, Edit Shape before)}.
_PASTING: dict = {}


def gizmo_keys(node, gizmo):
    return KEYS if gizmo == "pick" else []


def copy_shape(node, i):
    """Row i on the clipboard. False for a Mesh row: its shape is the stage's, not the row's."""
    row = _row(node, i)
    if row["form"] == "Mesh":
        return False
    _CLIPBOARD.clear()
    _CLIPBOARD.update(row)
    return True


def paste_shape(node, after=None):
    """The clipboard's shape as a new row after row `after` (the end when None), named as a
    copy and made the one being edited. Its row, or None with nothing copied."""
    if not _CLIPBOARD:
        return None
    rows = _rows(node)
    at = rows.size if after is None else min(int(after) + 1, rows.size)
    row = dict(_CLIPBOARD)
    if row.get("name"):
        row["name"] = f"{row['name']} copy"
    with chunk.change_block():
        rows.size = rows.size + 1
        for j in range(rows.size - 1, at, -1):
            _set_row(node, j, _row(node, j - 1))
        _set_row(node, at, row)
        node.get_param("active").value = at
    return at


def _take_out(node, i):
    rows = _rows(node)
    with chunk.change_block():
        for j in range(i, rows.size - 1):
            _set_row(node, j, _row(node, j + 1))
        rows.size = rows.size - 1


def gizmo_key(node, gizmo, key):
    """Ctrl+C over the dots copies the shape being edited; Ctrl+V pastes it after it, and the
    copy follows the mouse until a click (Esc: no paste), as Blender's duplicate."""
    if gizmo != "pick":
        return None
    i = _active(node)
    if key == "CTRL+C":
        if i is not None and not copy_shape(node, i):
            logger.info("A Mesh row's shape is on the stage: copy it there (it comes in as its own row).")
        return None
    if key != "CTRL+V":
        return None
    before = int(node.get_param("active").value)
    at = paste_shape(node, i)
    if at is None:
        return None
    _PASTING[id(node)] = (at, before)
    start = tuple(float(_CLIPBOARD[n]) for n in _TRANSLATE)
    return {"kind": "move", "params": [f"{LIST}.{n}[{at}]" for n in _TRANSLATE], "start": start,
            "origin": _middle(node, at) or start, "label": "Paste"}


def gizmo_key_done(node, gizmo, key, accepted):
    """A paste let go with Esc or a right click goes again."""
    pasting = _PASTING.pop(id(node), None)
    if pasting is None or accepted:
        return
    at, before = pasting
    if at < _rows(node).size:
        _take_out(node, at)
    node.get_param("active").value = before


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
    with chunk.change_block():
        _take_out(owner, i)
        owner.get_param("active").value = -1


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED

#: What the node says about the viewport.
HOW = ("+ a shape, then move it with its handle (W move, E rotate, R scale)\n"
       "Click a shape on the mesh to edit it; name it in its row\n"
       "Ctrl+C copies it, Ctrl+V pastes the copy (it follows the mouse; click to place, Esc: no paste)")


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
        chunk.LineEdit("group", "Group",
                       tooltip="Rows one after another with the same Group are fused on their own first, then joined\n"
                               "as one by the first's Op, Blend and Blend Mode: a handle (a cylinder and the torus\n"
                               "blended onto it) subtracted as one, a hole with its countersink. Empty: none."),
        chunk.LineEdit("mesh", "Mesh", tooltip="Form Mesh: the shape on the stage this row joins in. Filled in from Shapes."),
        chunk.Menu("op", "Op", menu_items=OPS, default_value="Add",
                   tooltip="Add: joined on. Subtract: carved out of what is above.\n"
                           "Intersect: only where it and what is above both are.\n"
                           "Extrude: a region: the surface above, where it is inside this shape, moves along\n"
                           "its normal by Distance (out; in when negative). Blend 0 gives a sharp step."),
        chunk.Slider("blend", "Blend", default_value=0.1, min_value=0.0, max_value=2.0,
                     tooltip="How far the join is rounded: a fillet, a soft groove, a rounded cut. 0: sharp."),
        chunk.Menu("blend_mode", "Blend Mode", menu_items=BLEND_MODES, default_value="Smooth",
                   tooltip="Smooth: a round fillet. Chamfer: a flat 45-degree cut.\n"
                           "Groove: a round channel Blend wide cut along the seam where they meet (a panel line)."),
        chunk.LineEdit("avoid", "Avoid",
                       tooltip="Names of rows (comma-separated) this one's Blend keeps off: it rounds onto the rest\n"
                               "but meets them sharp -- a fin filleted onto the body, not into the seam across it."),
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
                     tooltip="Torus: its tube's radius. Curve: the tube's radius at its start.\n"
                             "Revolve with an open profile: half its wall's thickness."),
        chunk.Slider("radius_end", "Radius End", default_value=0.1, min_value=0.0, max_value=1.0,
                     tooltip="Curve: the tube's radius at its end."),
        chunk.LineEdit("curve", "Curve", default_value=CURVE,
                       tooltip="Curve: the Bezier's four points 'x,y,z  x,y,z  x,y,z  x,y,z', in the shape's own\n"
                               "frame (a Scale of 1: one unit across). It starts at the first, ends at the last.\n"
                               "A radius on every point, 'x,y,z,r', sets the tube's thickness there instead of\n"
                               "Radius and Radius End: it swells and pinches smoothly between them.\n"
                               "Revolve: its profile 'r,y  r,y  ...' (distance from the Y axis, height), spun round\n"
                               "Y; smooth through its points, a point given twice a corner. Ending where it starts:\n"
                               "a solid; open: a wall Radius each side of it (a bowl, a vase, a lampshade).\n"
                               "Outline: its corners 'x,y,r  x,y,r  ...' in X and Y (r: how round that corner is;\n"
                               "0 or left off, sharp), straight between them, pushed Scale Z deep along Z; loops\n"
                               "split by '|', one inside another a hole. Text: the words, capitals 1 tall at Scale 1,\n"
                               "centred, Scale Z deep."),
        chunk.LineEdit("font", "Font", default_value="",
                       tooltip="Text: a .ttf or .otf font file. Empty: DejaVu Sans."),
        chunk.Slider("bevel", "Bevel", default_value=0.0, min_value=0.0, max_value=1.0,
                     tooltip="Rounds the shape's edges over this distance (Cube, Cylinder, Cone, ...).\n"
                             "Outline and Text: the edges round their faces; the outline is kept."),
        chunk.Slider("shell", "Thickness", default_value=0.0, min_value=0.0, max_value=1.0,
                     tooltip="Hollows the shape to a shell this thick, its outside where it was. 0: solid.\n"
                             "Subtract a shape from it to see in."),
        chunk.Slider("inflate", "Inflate", default_value=0.0, min_value=-1.0, max_value=1.0,
                     tooltip="Grows the shape by this distance all round (negative shrinks it)."),
        chunk.Slider("distance", "Distance", default_value=0.05, min_value=-1.0, max_value=1.0,
                     tooltip="Extrude: how far the surface inside this shape moves along its normal\n"
                             "(negative: in, a groove). Blend eases the step at the shape's edge."),
        *(chunk.Checkbox(n, f"Mirror {n[-1].upper()}", default_value=False,
                         tooltip="Also its mirror image across the sculpt's own axis (its middle plane).")
          for n in _MIRROR),
        chunk.Slider("count", "Count", default_value=1, min_value=1, max_value=64, is_int=True,
                     tooltip="Array: this many copies of the shape, each Step on from the last (and turned Turn\n"
                             "about Turn Axis through Pivot): door pulls, knobs, slats, a ring of legs, spokes. 1: just it."),
        *(chunk.Slider(n, f"Step {n[-1].upper()}", default_value=0.0, min_value=-10.0, max_value=10.0,
                       tooltip="Array: how far each copy is from the last, in the sculpt's space.") for n in _STEP),
        chunk.Menu("turn_axis", "Turn Axis", menu_items=TURN_AXES, default_value="Y",
                   tooltip="Array: the sculpt's axis Turn spins the copies about (through Pivot): Y for a ring\n"
                           "of legs standing up, Z for spokes in a wheel facing you, X for one facing sideways."),
        *(chunk.Slider(n, f"Pivot {n[-1].upper()}", default_value=0.0, min_value=-100.0, max_value=100.0,
                       tooltip="Array: the point Turn spins the copies round, in the sculpt's space (a wheel's hub).")
          for n in _PIVOT),
        chunk.Slider("turn", "Turn", default_value=0.0, min_value=-180.0, max_value=180.0,
                     tooltip="Array: degrees each copy is turned on from the last, about Turn Axis through\n"
                             "Pivot: 4 copies at 90 make a ring. With a Step too, a spiral."),
        chunk.Slider("count2", "Count 2", default_value=1, min_value=1, max_value=64, is_int=True,
                     tooltip="Array: that row of copies this many times, Step 2 apart: a grid (tiles, keys, burners)."),
        *(chunk.Slider(n, f"Step 2 {n[-1].upper()}", default_value=0.0, min_value=-10.0, max_value=10.0,
                       tooltip="Array: how far each row of copies is from the last.") for n in _STEP2),
        chunk.Slider("twist", "Twist", default_value=0.0, min_value=-720.0, max_value=720.0,
                     tooltip="Deform: degrees the shape turns about its own Y axis from its bottom to its top\n"
                             "(a twisted column, a drill bit, a horn)."),
        chunk.Slider("bend", "Bend", default_value=0.0, min_value=-360.0, max_value=360.0,
                     tooltip="Deform: degrees its Y axis curves through from bottom to top, towards its +X\n"
                             "(negative: -X), about its middle: a bent pipe, a banana, a tusk."),
        chunk.Slider("taper", "Taper", default_value=0.0, min_value=-1.0, max_value=1.0,
                     tooltip="Deform: how much narrower its top is than its middle (and its bottom wider):\n"
                             "0.5 halves the top. Negative: wider at the top."),
        *(chunk.Slider(n, f"Elongate {n[-1].upper()}", default_value=0.0, min_value=0.0, max_value=10.0,
                       tooltip="Deform: stretches the shape this much along its own axis without stretching\n"
                               "its rounds: a sphere becomes a capsule, a bevelled cube keeps its bevel.")
          for n in _ELONGATE),
        chunk.Slider("noise", "Noise", default_value=0.0, min_value=0.0, max_value=0.5,
                     tooltip="Deform: moves the surface in and out by up to this much, in smooth bumps:\n"
                             "stone, bark, a cast or worn look. 0: none."),
        chunk.Slider("noise_size", "Noise Size", default_value=0.1, min_value=0.001, max_value=5.0,
                     tooltip="Deform: how big Noise's bumps are (finer ones on top, smaller and fainter)."),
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
        chunk.Slider("final_resolution", "Final Resolution", default_value=200, min_value=16, max_value=2000,
                     is_int=True, flags=_LABELED, tooltip="Final: cells along the form's longest side."),
        chunk.Menu("surface", "Surface", menu_items=SURFACES, default_value="Smooth", flags=_LABELED,
                   tooltip="Smooth: marching cubes, every edge rounded a little.\n"
                           "Sharp: dual contouring -- the shapes' own edges and corners kept sharp "
                           "(formula shapes only)."),
        chunk.Slider("simplify", "Simplify", default_value=0.05, min_value=0.0, max_value=0.5, flags=_LABELED,
                     tooltip="Sharp: cells on flat parts merged into bigger triangles while the surface "
                             "stays within this many cells. 0: every cell its own vertex."),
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
    # No relabel on each change of the list: the cook every change brings labels the rows once
    # (execute), where a callback per cell set relabelled every row each time -- a script
    # writing 69 rows spent 90 s there.
    chunk_api.add_callback(_drag_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_drag_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="merge",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2", "scikit-image>=0.22,<1", "fast-simplification>=0.2,<1",
                      "fonttools>=4.40,<5"],
        # A Final cook of a big model takes minutes: keep it on disk (cache_key adds the shapes it reads).
        cache_cook=True,
        description="""
        Sculpts a form from shapes fused into one mesh: each a signed distance field, added,
        subtracted or intersected in turn, each join rounded (Smooth) or cut flat (Chamfer)
        over its Blend, then meshed once.

        The quick way: + Cube, + Sphere, + Superellipsoid, + Cylinder, + Cone, + Torus, + Curve,
        + Revolve, + Outline, + Text add the sculpt's own shapes, one row each, with no chunks or prims of their own. Move
        the one being edited (Edit Shape, -1 the last) with its transform handle; click a
        shape on the mesh to edit it, and Name it (ear, mug). Each row has its Translate, Rotate, Scale (1: one unit
        across), Bevel (round edges), Thickness (hollow it), Inflate, Mirror X/Y/Z, and an
        Array (Count, Step X/Y/Z, Turn about Turn Axis through Pivot X/Y/Z; Count 2, Step 2 X/Y/Z
        for a grid), a Deform
        (Twist, Bend, Taper, Elongate X/Y/Z, Noise and Noise Size), Blend Mode Smooth, Chamfer
        or Groove (a channel along the seam), Avoid (rows its Blend keeps off) and Group (rows
        with one Group fused first, then joined as one by the first's Op). A Curve is
        a tube along a Bezier (Curve: four points; Radius, Radius End). A Revolve spins a
        profile round Y (Curve: 'r,y' points; closed: solid, open: a wall Radius thick). An
        Outline pushes a flat outline Scale Z deep (Curve: 'x,y,r' corners, r rounding each;
        '|' splits loops, holes inside); Text pushes words (Curve: the words, Font: a file).

        Agents and scripts write the rows: shapes=[{"form": "Superellipsoid", "sx": 2, "sy": 1,
        "sz": 1.2, "ew": 0.3, "ns": 0.3}, {"form": "Sphere", "op": "Subtract", "ty": 0.5,
        "blend": 0.05}, {"form": "Curve", "curve": "0,0,0 0,1,0 1,1,0 1,2,0", "radius": 0.1,
        "mirror_x": true}, {"form": "Cube", "sx": 0.2, "sy": 0.03, "sz": 0.03, "count": 6,
        "step_x": 0.6}, {"form": "Revolve", "curve": "0,0 0.4,0.05 0.5,0.3", "radius": 0.01},
        {"form": "Outline", "curve": "-1,0,0.1 1,0,0.1 0.7,0.5,0.2 -0.7,0.5,0.2", "sz": 0.1, "bevel": 0.01},
        {"form": "Text", "curve": "HELLO", "sx": 0.1, "sy": 0.1, "sz": 0.01, "op": "Subtract"},
        {"form": "Cylinder", "sx": 0.2, "sz": 0.2, "bend": 90, "twist": 45}, {"form": "Cube",
        "group": "knob", "op": "Subtract"}, {"form": "Sphere", "group": "knob", "ty": 0.5},
        {"form": "Cube", "blend_mode": "Groove", "blend": 0.02, "name": "lid"},
        {"form": "Sphere", "blend": 0.1, "avoid": "lid"}].

        Shapes on the stage work too: Shape's Cube, Sphere, Cylinder, Cone and Capsule, a
        Superellipsoid, a Profile Solid (exact fields) or any closed mesh, under Shapes, come
        in as Mesh rows. Meshed at Resolution while you work, at Final Resolution with Detail
        on Final. Remove Shapes (on) takes the stage's shapes fused out.
        """,
    )
