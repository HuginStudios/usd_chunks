"""Knife Cut chunk: draw a line across a mesh in the viewport and slice the faces under it.

Draw with the brush (B): the stroke becomes a line on the mesh, kept in the Line param as
points on the mesh at rest, so it saves with the scene and one stroke is one undo step. Each
straight part of the line cuts like a knife held upright to the surface: faces it crosses
are split in two, and the faces next to them get the new points too, so nothing cracks.
The line is followed across the surface as one run of edges, however short its parts: new
points go on edges only, so a bend that falls inside a face is cut straight across that face.

Only faces that face the same way as the surface under the line are cut, so a cut across
the top of a box leaves its bottom alone; Cut Through cuts them all. New points are made
between old ones, so UVs and primvars carry across and an animated mesh is cut the same on
every frame.

From a script, Cut Along picks where the line comes from:

- **Line**: the Line text, `x y z; x y z; ...` in the mesh's space (one line per row), each
  point moved onto the nearest spot on the mesh. Two points make a straight cut; many points
  follow a curve. A line that ends where it starts is a closed loop (a door outline).
- **Curve**: a curve prim (a BasisCurves from Sweep's guide, a Rope, Inline USD): its points,
  moved onto the nearest spot on the mesh, are the line; one line per strand.
- **Plane**: a flat cut through Plane Point across Plane Normal, through every face it
  crosses, all the way round (a level roof line, a straight split).

Writes the new edges as an edge group ('cut_edges') for the chunks below. Side Group also
writes the faces on one side of the cut as a face group (Side: the Smaller or Larger part, or
Left or Right of the line): a door panel inside its outline, the roof above its line. Then
Separate with that group splits the mesh in two along the cut, or Separate's Split Along
takes whole sides from a rough pick. For a door gap (a groove round the panel): Inset the
door's Side Group (Mode Region) by the gap's width, then Extrude its 'inset_border' ring in by
the gap's depth. Or cut the outline twice, a few millimetres apart (Side Groups 'door_out' and
'door_in'), and Extrude 'door_out ^door_in' in.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

# A stroke in progress: {id(chunk): [world points]}.
_STROKES: dict = {}


# -- the line as text -----------------------------------------------------------------


def parse_lines(text):
    """[(n, 3) points] from the Line text: one line per row, points split by ';'."""
    lines = []
    for row in (text or "").splitlines():
        try:
            pts = [[float(v) for v in p.split()] for p in row.split(";") if p.strip()]
        except ValueError:
            continue
        pts = np.asarray(pts, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 2:
            lines.append(pts)
    return lines


def format_line(points):
    rounded = np.round(np.asarray(points, dtype=np.float64), 6) + 0.0
    return "; ".join(" ".join(f"{v:.6g}" for v in p) for p in rounded)


def simplify(points, tolerance):
    """Douglas-Peucker: the fewest points that stay within `tolerance` of the stroke."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) <= 2:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    length = np.dot(ab, ab)
    rel = points - a
    t = np.clip(rel @ ab / length, 0, 1) if length > 0 else np.zeros(len(points))
    dist = np.linalg.norm(rel - t[:, None] * ab, axis=1)
    k = int(np.argmax(dist))
    if dist[k] <= tolerance:
        return np.stack([a, b])
    return np.concatenate([simplify(points[: k + 1], tolerance)[:-1], simplify(points[k:], tolerance)])


# -- cutting --------------------------------------------------------------------------


def _surface_normal(topo, rest, point):
    tris, face_of_tri = mesh_edit.fan_triangles(topo)
    tri, _bary, _dist = mesh_edit.closest_on_triangles(rest, tris, point[None, :])
    return topo.face_normals(rest)[face_of_tri[tri[0]]]


def _up(topo, rest, a, b):
    """Which way the knife is held for the segment a-b: out of the surface under it.

    The surface under the middle of the segment decides; its ends only lean it, so a line that
    starts just off an edge of a box isn't turned by the side it starts near.
    """
    return mesh_edit.unit(2.0 * _surface_normal(topo, rest, (a + b) * 0.5)
                          + _surface_normal(topo, rest, a) + _surface_normal(topo, rest, b))


def cut_segment(topo, rest, a, b, through, size):
    """Split the faces the segment a-b crosses. Returns (EdgeCuts, shaped faces, new edge pairs) or None.

    Cut Through: every face under the segment, the far side too, cut along its plane.
    """
    up = _up(topo, rest, a, b)
    along = b - a
    length = float(np.linalg.norm(along))
    plane = mesh_edit.unit(np.cross(along, up))
    if length < 1e-9 or not np.any(plane):
        return None
    # Points this close to the cut count as on it, so a hair of difference in a value (a param saved
    # as a 32-bit float, say) never decides whether a sliver face is made.
    eps = 1e-5 * size
    d = (rest - a) @ plane
    d[np.abs(d) < eps] = 0.0

    corner_d = d[topo.indices]
    pos = mesh_edit.sum_by(topo.corner_face, (corner_d > 0).astype(float), topo.n_faces) > 0
    neg = mesh_edit.sum_by(topo.corner_face, (corner_d < 0).astype(float), topo.n_faces) > 0
    zero = mesh_edit.sum_by(topo.corner_face, (corner_d == 0).astype(float), topo.n_faces) > 0
    crossed = (pos & neg) | (zero & (pos | neg))
    if not through:
        crossed &= topo.face_normals(rest) @ up > 0.05
    if not crossed.any():
        return None

    # Where each crossed face meets the plane, to keep only the faces under the segment.
    ea, eb = topo.indices, topo.indices[topo.next_corner]
    hit = (d[ea] * d[eb] < 0) & crossed[topo.corner_face]
    t = np.where(hit, d[ea] / np.where(hit, d[ea] - d[eb], 1.0), 0.0)
    x = rest[ea] + (rest[eb] - rest[ea]) * t[:, None]
    on_plane = (d[ea] == 0) & crossed[topo.corner_face]
    x = np.where(on_plane[:, None], rest[ea], x)
    touch = hit | on_plane
    u = (x - a) @ along / (length * length)
    height = np.abs((x - a) @ up)
    reach = np.inf if through else max(0.6 * length, 0.02 * size)
    inside = touch & (u > -0.02) & (u < 1.02) & (height < reach)
    under = mesh_edit.sum_by(topo.corner_face, inside.astype(float), topo.n_faces) > 0
    faces = np.flatnonzero(crossed & under)
    if not len(faces):
        return None
    return _split(topo, rest, d, faces)


def cut_plane(topo, rest, origin, normal, size):
    """Split every face the plane through `origin` across `normal` crosses (like cut_segment)."""
    normal = mesh_edit.unit(np.asarray(normal, dtype=np.float64)[None, :])[0]
    if not np.any(normal):
        return None
    eps = 1e-5 * size
    d = (rest - np.asarray(origin, dtype=np.float64)) @ normal
    d[np.abs(d) < eps] = 0.0
    corner_d = d[topo.indices]
    pos = mesh_edit.sum_by(topo.corner_face, (corner_d > 0).astype(float), topo.n_faces) > 0
    neg = mesh_edit.sum_by(topo.corner_face, (corner_d < 0).astype(float), topo.n_faces) > 0
    zero = mesh_edit.sum_by(topo.corner_face, (corner_d == 0).astype(float), topo.n_faces) > 0
    faces = np.flatnonzero((pos & neg) | (zero & (pos | neg)))
    return _split(topo, rest, d, faces) if len(faces) else None


def _split(topo, rest, d, faces):
    """Split `faces` where the signed distance `d` (one per point) crosses 0."""
    if not len(faces):
        return None
    chosen = np.zeros(topo.n_faces, dtype=bool)
    chosen[faces] = True
    ea, eb = topo.indices, topo.indices[topo.next_corner]
    hit = (d[ea] * d[eb] < 0) & chosen[topo.corner_face]
    cuts = mesh_edit.EdgeCuts(topo, rest)
    cut_points = set()
    for c in np.flatnonzero(hit):
        e = topo.corner_edge[c]
        lo, hi = topo.edges[e]
        t_lo = d[lo] / (d[lo] - d[hi])
        cut_points.add(cuts.add(e, t_lo))
    shaped, pairs = {}, []
    for f in faces.tolist():
        loop = cuts.loop(f)
        at = [i for i, entry in enumerate(loop) if entry[0] in cut_points or (entry[3] == 0.0 and d[entry[0]] == 0.0)]
        if len(at) != 2:
            continue
        i, j = at
        if j - i == 1 or (i == 0 and j == len(loop) - 1):
            continue  # already an edge
        shaped[f] = mesh_edit.split_loop(loop, i, j)
        pairs.append((loop[i][0], loop[j][0]))
    if not shaped:
        return None
    return cuts, shaped, pairs


# -- tracing a line over the surface --------------------------------------------------


def _crossings(topo, rest, a, b, size, facing_cut, ends):
    """Where the segment a-b's knife plane crosses the mesh's edges and points, near the segment.

    Returns [(param, point key, faces)]: param is how far along the segment (0 at a, 1 at b),
    the key is ('e', edge, t from its low point) or ('p', point). `ends` = (open start, open
    end): an open end reaches a little past itself, and on to the next crossing beyond, so
    the face the line ends in is cut right across (as a single stroke always has been).
    """
    up = _up(topo, rest, a, b)
    along = b - a
    length = float(np.linalg.norm(along))
    plane = mesh_edit.unit(np.cross(along, up))
    if length < 1e-9 or not np.any(plane):
        return [], up
    d = (rest - a) @ plane
    d[np.abs(d) < 1e-5 * size] = 0.0
    facing = topo.face_normals(rest) @ up > 0.05 if facing_cut else np.ones(topo.n_faces, dtype=bool)

    lo, hi = topo.edges[:, 0], topo.edges[:, 1]
    edge_ok = np.zeros(len(topo.edges), dtype=bool)
    np.logical_or.at(edge_ok, topo.corner_edge, facing[topo.corner_face])
    point_ok = np.zeros(topo.n_points, dtype=bool)
    np.logical_or.at(point_ok, topo.indices, facing[topo.corner_face])
    edges = np.flatnonzero((d[lo] * d[hi] < 0) & edge_ok)
    t = d[lo[edges]] / (d[lo[edges]] - d[hi[edges]])
    xe = rest[lo[edges]] + (rest[hi[edges]] - rest[lo[edges]]) * t[:, None]
    points = np.flatnonzero((d == 0) & point_ok)
    xp = rest[points]
    x = np.concatenate([xe, xp])
    u = (x - a) @ along / (length * length)
    near = np.abs((x - a) @ up) < max(0.6 * length, 0.02 * size)
    keys = [("e", int(e), float(tt)) for e, tt in zip(edges.tolist(), t.tolist())] + [("p", int(v), 0.0)
                                                                                     for v in points.tolist()]
    lo_u = -0.02 if ends[0] else 0.0
    hi_u = 1.02 if ends[1] else 1.0
    keep = near & (u >= lo_u) & (u <= hi_u)
    picked = list(np.flatnonzero(keep))
    if ends[0] and np.any(near & (u < lo_u)):
        picked.append(int(np.flatnonzero(near & (u < lo_u))[np.argmax(u[near & (u < lo_u)])]))
    if ends[1] and np.any(near & (u > hi_u)):
        picked.append(int(np.flatnonzero(near & (u > hi_u))[np.argmin(u[near & (u > hi_u)])]))
    return [(float(u[k]), keys[k], facing, x[k]) for k in picked], up


def trace_line(topo, rest, line, size, facing_cut=True):
    """Cut one polyline into the mesh as one run of edges. Returns (EdgeCuts, shaped faces, pairs) or None.

    Each straight part's knife plane gives the points where the line crosses an edge; walked in
    order along the line, each one is joined to the next across the face they share. A line
    that ends where it started is closed. Parts shorter than a face, and corners inside a face,
    join up there with no gap; no face is cut past the line's own ends but the ones it ends in.
    """
    closed = len(line) > 2 and np.linalg.norm(line[0] - line[-1]) < 1e-6 * size
    n = len(line) - 1
    found = []
    for i in range(n):
        ends = (not closed and i == 0, not closed and i == n - 1)
        hits, _up_dir = _crossings(topo, rest, line[i], line[i + 1], size, facing_cut, ends)
        # A crossing belongs to the part of the line it is nearest: where the line turns, the two
        # parts' planes both cross the edges by the corner, and only one of them may cut there.
        nearby = [k % n for k in (i - 1, i + 1) if closed or 0 <= k < n]
        for u, key, facing, x in hits:
            own = _to_segment(x, line[i], line[i + 1])
            if all(own <= _to_segment(x, line[k], line[k + 1]) + 1e-9 * size for k in nearby):
                found.append((i + u, key, facing))
    if not found:
        return None
    found.sort(key=lambda item: item[0])
    run = []  # (key, facing), one per crossing, repeats dropped
    for _param, key, facing in found:
        if run and _same(run[-1][0], key):
            continue
        run.append((key, facing))
    if closed and len(run) > 2 and _same(run[0][0], run[-1][0]):
        run.pop()

    faces_of_edge, faces_of_point = _incidence(topo)

    def faces(key):
        return faces_of_edge[key[1]] if key[0] == "e" else faces_of_point[key[1]]

    cuts = mesh_edit.EdgeCuts(topo, rest)

    def point(key):
        return cuts.add(key[1], key[2]) if key[0] == "e" else key[1]

    chords = {}  # face -> [(point, point)]
    pairs = []
    steps = list(zip(run[:-1], run[1:])) + ([(run[-1], run[0])] if closed and len(run) > 2 else [])
    for (ka, _fa), (kb, fb) in steps:
        common = [f for f in faces(ka) & faces(kb) if fb[f]]
        if not common:
            continue  # the line left the faces it may cut (round a corner it can't follow)
        pa, pb = point(ka), point(kb)
        if pa == pb:
            continue
        if len(common) > 1:
            pairs.append((pa, pb))  # both on one edge, between two faces: the run goes along it
            continue
        chords.setdefault(min(common), []).append((pa, pb))

    shaped = {}
    for f, face_chords in chords.items():
        pieces = [cuts.loop(f)]
        for pa, pb in face_chords:
            for k, piece in enumerate(pieces):
                ids = [entry[0] for entry in piece]
                if pa not in ids or pb not in ids:
                    continue
                i, j = sorted((ids.index(pa), ids.index(pb)))
                pairs.append((pa, pb))
                if j - i > 1 and not (i == 0 and j == len(piece) - 1):
                    pieces[k:k + 1] = mesh_edit.split_loop(piece, i, j)
                break
        if len(pieces) > 1:
            shaped[f] = pieces
    if not shaped and not pairs:
        return None
    return cuts, shaped, pairs


def _to_segment(x, a, b):
    ab = b - a
    t = np.clip((x - a) @ ab / max(float(ab @ ab), 1e-18), 0.0, 1.0)
    return float(np.linalg.norm(x - (a + t * ab)))


def onto_surface(topo, rest, line):
    """The line's points moved onto the nearest spot on the mesh (at rest)."""
    tris, _face_of_tri = mesh_edit.fan_triangles(topo)
    if not len(tris):
        return line
    tri, bary, _dist = mesh_edit.closest_on_triangles(rest, tris, np.asarray(line, dtype=np.float64))
    return np.einsum("ij,ijk->ik", bary, rest[tris[tri]])


def _same(a, b):
    if a[0] != b[0] or a[1] != b[1]:
        return False
    return a[0] == "p" or abs(a[2] - b[2]) < 1e-6


def _incidence(topo):
    """[set of faces] for each edge and for each point."""
    faces_of_edge = [set() for _ in range(len(topo.edges))]
    faces_of_point = [set() for _ in range(topo.n_points)]
    for e, p, f in zip(topo.corner_edge.tolist(), topo.indices.tolist(), topo.corner_face.tolist()):
        faces_of_edge[e].add(f)
        faces_of_point[p].add(f)
    return faces_of_edge, faces_of_point


def _compact(m):
    """The map with its repeated (row, source) entries added up and zero weights dropped.

    Each cut's corner map has two entries per corner; chained cut after cut without this they
    double every time (a 40-point line asked for gigabytes).
    """
    if not len(m.rows):
        return m
    width = int(m.cols.max()) + 1
    keys, inverse = np.unique(m.rows * width + m.cols, return_inverse=True)
    weights = np.bincount(inverse.reshape(-1), weights=m.weights)
    keep = np.abs(weights) > 1e-12
    return mesh_edit.Map(m.n, (keys // width)[keep], (keys % width)[keep], weights[keep])


def _carry_pairs(pairs, topo, cuts):
    """Earlier cut edges still as edges after a later cut put new points on them."""
    if not pairs:
        return pairs
    out = []
    for (p, q), e in zip(pairs, topo.edge_keys(pairs).tolist()):
        on = cuts.by_edge.get(int(e)) if e >= 0 else None
        if not on:
            out.append((p, q))
            continue
        between = [pid for _t, pid in sorted(on, reverse=bool(p != topo.edges[e, 0]))]
        run = [p, *between, q]
        out.extend(zip(run[:-1], run[1:]))
    return out


def regions(topo, cut_pairs):
    """A region number per face: faces joined across every edge but the cut ones."""
    edge_cut = np.zeros(len(topo.edges), dtype=bool)
    ids = topo.edge_keys(cut_pairs) if len(cut_pairs) else np.zeros(0, dtype=np.int64)
    edge_cut[ids[ids >= 0]] = True
    corner_cut = edge_cut[topo.corner_edge]
    # A cut edge is a separate item on each side, so it never joins the faces either side of it.
    item = np.where(corner_cut, len(topo.edges) + np.arange(topo.n_corners), topo.corner_edge)
    label = mesh_edit._regions(len(topo.edges) + topo.n_corners, item, topo.corner_face)
    return label[item[topo.start]]


def side_faces(topo, points, cut_pairs, side, segments=None, plane_normal=None):
    """A face mask for one side of the cut (Smaller, Larger, Left or Right), or None if it has no sides.

    Left and Right: the region of the faces to the left (right) of the line, seen from outside
    the surface: inside a loop drawn anticlockwise. For a plane, Left is the side its Normal
    points to. Smaller and Larger: by area, among the regions the cut touches.
    """
    region = regions(topo, cut_pairs)
    n_regions = int(region.max()) + 1 if len(region) else 0
    if n_regions < 2:
        return None
    ids = topo.edge_keys(cut_pairs)
    on_cut = np.zeros(len(topo.edges), dtype=bool)
    on_cut[ids[ids >= 0]] = True
    cut_corners = np.flatnonzero(on_cut[topo.corner_edge])
    # The regions along the cut. Where two parts of a line meet they overshoot each other a
    # little and fence off slivers; the main sides run along most of the cut.
    along_cut = np.bincount(region[topo.corner_face[cut_corners]], minlength=n_regions)
    beside = np.flatnonzero(along_cut >= 0.25 * along_cut.max())
    if len(beside) < 2:
        return None
    if side in ("Smaller", "Larger"):
        area = mesh_edit.sum_by(region, np.linalg.norm(topo.face_normals(points, normalise=False), axis=1),
                                n_regions)
        largest = beside[np.argmax(area[beside])]
        return region == largest if side == "Larger" else np.isin(region, beside[beside != largest])
    # Left/Right: each face on the cut votes for its region by the side of the line it lies on.
    centres = topo.face_centres(points)
    mids = 0.5 * (points[topo.indices[cut_corners]] + points[topo.indices[topo.next_corner[cut_corners]]])
    if plane_normal is not None:
        left = np.broadcast_to(np.asarray(plane_normal, dtype=np.float64), mids.shape)
    else:
        a = np.array([s[0] for s in segments])
        b = np.array([s[1] for s in segments])
        up = np.array([s[2] for s in segments])
        ab = b - a
        t = np.clip(np.einsum("ijk,jk->ij", mids[:, None, :] - a[None], ab) / np.maximum((ab * ab).sum(1), 1e-18),
                    0.0, 1.0)
        dist = np.linalg.norm(mids[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2)
        k = np.argmin(dist, axis=1)
        left = np.cross(up[k], ab[k])
    score = np.sign(np.einsum("ij,ij->i", centres[topo.corner_face[cut_corners]] - mids, left))
    vote = np.bincount(region[topo.corner_face[cut_corners]], weights=score, minlength=n_regions)
    pick = beside[vote[beside] > 0] if side == "Left" else beside[vote[beside] < 0]
    return np.isin(region, pick)


def knife(mesh, lines, through, plane=None):
    """The Edit for cutting `mesh` along `lines` (rest-space polylines), or None if nothing was cut.

    With `plane` ((point, normal) at rest), that plane cuts every face it crosses instead.
    Returns (edit, number of faces split, [(a, b, up)] for each straight part of the lines).
    """
    rest = mesh.rest
    size = float(np.linalg.norm(rest.max(axis=0) - rest.min(axis=0))) or 1.0
    topo = mesh.topo
    total = None
    pairs = []
    segments = []
    n_cut = 0
    if plane is not None:
        steps = [("plane", None)]
    elif through:
        steps = [("segment", (a, b)) for line in lines for a, b in zip(line[:-1], line[1:])]
    else:
        steps = [("line", line) for line in lines]
    for line in lines:
        segments.extend((a, b, _up(topo, rest, a, b)) for a, b in zip(line[:-1], line[1:]))
    for kind, item in steps:
        current_rest = rest if total is None else total.point_map.apply(rest)
        current_topo = topo if total is None else total.topo
        if kind == "plane":
            found = cut_plane(current_topo, current_rest, plane[0], plane[1], size)
        elif kind == "segment":
            found = cut_segment(current_topo, current_rest, item[0], item[1], through, size)
        else:
            found = trace_line(current_topo, current_rest, onto_surface(current_topo, current_rest, item), size)
        if found is None:
            continue
        cuts, shaped, new_pairs = found
        n_cut += len(shaped)
        pairs = _carry_pairs(pairs, current_topo, cuts) + new_pairs
        step = cuts.edit(shaped)
        step.point_map, step.corner_map = _compact(step.point_map), _compact(step.corner_map)
        step.points = step.place(total.points if total is not None else mesh.points)
        total = step if total is None else mesh_edit.chain(total, step)
        total.point_map, total.corner_map = _compact(total.point_map), _compact(total.corner_map)
    if total is None:
        return None
    total.points = (total.place or total.point_map.apply)(mesh.points)
    pairs = np.unique(np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1), axis=0)
    total.groups = {"cut_edges": mesh_edit.Group(mesh_edit.EDGE, pairs)}
    return total, n_cut, segments


def curve_lines(prim, mesh):
    """Lines on the mesh at rest from a curve prim: one per strand, each point moved onto the surface nearest it."""
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.PointBased):
        return []
    pts = np.asarray(UsdGeom.PointBased(prim).GetPointsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
    if not len(pts):
        return []
    counts = list(UsdGeom.Curves(prim).GetCurveVertexCountsAttr().Get() or []) if prim.IsA(UsdGeom.Curves) \
        else [len(pts)]
    closed = prim.IsA(UsdGeom.BasisCurves) and UsdGeom.BasisCurves(prim).GetWrapAttr().Get() == "periodic"
    m = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    world = pts @ m[:3, :3] + m[3, :3]
    lines, start = [], 0
    for n in counts:
        strand = world[start:start + int(n)]
        start += int(n)
        if len(strand) < 2:
            continue
        if closed:
            strand = np.concatenate([strand, strand[:1]])
        lines.append(mesh_edit.surface_to_rest(mesh, strand))
    return lines


def _vec(node, name):
    return np.array([float(v) for v in node.get_param(name).value], dtype=np.float64)


def execute(node: chunk.Chunk) -> None:
    upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    along = node.get_param("cut_along").value
    plane = (_vec(node, "plane_point"), _vec(node, "plane_normal")) if along == "Plane" else None
    if plane is not None and not np.any(plane[1]):
        readout.value = "give the plane a Normal"
        return
    curve_text = (node.get_param("curve_path").value or "").strip()
    if along == "Curve" and not curve_text:
        readout.value = "pick a curve to cut along (Curve)"
        return
    lines = parse_lines(node.get_param("line").value) if along == "Line" else []
    if along == "Line" and not lines:
        readout.value = "draw a line across the mesh with the brush (B)"
        return
    stage = node.get_stage()
    name = mesh_edit.valid_group_name(node.get_param("edge_group").value) or "cut_edges"
    side_name = mesh_edit.valid_group_name(node.get_param("side_group").value or "")
    side = node.get_param("side").value
    notes = []
    for mesh in meshes:
        if along == "Curve":
            curve = upstream.GetPrimAtPath(curve_text) if Sdf.Path.IsValidPathString(curve_text) else None
            lines = curve_lines(curve, mesh)
            if not lines:
                notes.append(mesh_edit.warn(node, mesh, f"'{curve_text}' is not a curve with two points or more"))
                continue
        result = knife(mesh, lines, bool(node.get_param("through").value), plane)
        if result is None:
            notes.append(mesh_edit.warn(node, mesh, "the line crosses no faces"))
            continue
        edit, n, segments = result
        edit.groups = {name: edit.groups["cut_edges"]}
        note = f"cut {n} face{'' if n == 1 else 's'}"
        if side_name:
            rest = (edit.place or edit.point_map.apply)(mesh.rest)
            mask = side_faces(edit.topo, rest, edit.groups[name].indices, side, segments,
                              plane[1] if plane is not None else None)
            if mask is None:
                notes.append(mesh_edit.warn(node, mesh, "the cut has no sides: close the line, or run it from edge "
                                                        "to edge of the mesh"))
                mask = np.zeros(edit.topo.n_faces, dtype=bool)
            else:
                note += f", {int(mask.sum())} faces in '{side_name}'"
            edit.groups[side_name] = mesh_edit.Group(mesh_edit.FACE, np.flatnonzero(mask))
        mesh_edit.author_edit(stage, mesh, edit)
        notes.append(note)
    readout.value = "; ".join(notes)


# -- drawing in the viewport ----------------------------------------------------------


def gizmo_stroke(node, gizmo, samples):
    if gizmo != "knife":
        return False
    pts = [[float(s[0][0]), float(s[0][1]), float(s[0][2])] for s in samples]
    _STROKES.setdefault(id(node), []).extend(pts)
    return bool(pts)


def _stroke_started(owner, notice, sender):
    _STROKES[id(owner)] = []


def _stroke_finished(owner, notice, sender):
    """Turn the stroke into a line on the mesh at rest, written once."""
    world = _STROKES.pop(id(owner), [])
    if len(world) < 2:
        return
    _upstream, meshes = mesh_edit.upstream_meshes(owner)
    if not meshes:
        return
    rest = mesh_edit.surface_to_rest(meshes[0], world)
    length = float(np.sum(np.linalg.norm(np.diff(rest, axis=0), axis=1)))
    if length <= 0:
        return
    line = format_line(simplify(rest, 0.03 * length))
    old = (owner.get_param("line").value or "").strip()
    add = owner.get_param("stroke_mode").value == "Add" and old
    owner.get_param("line").value = f"{old}\n{line}" if add else line


def _clear(owner, notice, sender):
    owner.get_param("line").value = ""


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED
CUT_ALONG = ["Line", "Curve", "Plane"]
SIDES = ["Smaller", "Larger", "Left", "Right"]


def main():
    chunk_api = chunk.Chunk("Knife Cut")
    clear = chunk.Button("clear", "Clear")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.Menu("cut_along", "Cut Along", menu_items=CUT_ALONG, default_value="Line",
                   tooltip="Line: the Line below (drawn with the brush, or typed by a script).\n"
                           "Curve: a curve prim's points, moved onto the mesh (a roof line, a door outline).\n"
                           "Plane: a flat cut through Plane Point across Plane Normal, all the way round."),
        chunk.TextEdit("line", "Line", rows=2,
                       tooltip="Points on the mesh at rest, 'x y z; x y z', one line per row.\n"
                               "Drawing with the brush (B) fills it in."),
        chunk.Menu("stroke_mode", "Stroke", menu_items=["Replace", "Add"], default_value="Replace",
                   tooltip="Replace: a new stroke is the whole line. Add: it is one more line."),
        chunk.LineEdit("curve_path", "Curve", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION,
                       tooltip="Cut Along Curve: a curve prim (BasisCurves; one line per strand, a periodic\n"
                               "curve closed). Each point is moved onto the nearest spot on the mesh."),
        chunk.Vector("plane_point", "Plane Point", param=chunk.Slider(), length=3, suffixes="XYZ",
                     default_value=(0.0, 0.0, 0.0), tooltip="Cut Along Plane: a point on the plane, in the mesh's space."),
        chunk.Vector("plane_normal", "Plane Normal", param=chunk.Slider(), length=3, suffixes="XYZ",
                     default_value=(0.0, 1.0, 0.0),
                     tooltip="Cut Along Plane: the way the plane faces (0 1 0: a level cut)."),
        chunk.Checkbox("through", "Cut Through", default_value=False,
                       tooltip="Also cut the faces on the far side, facing away from the line."),
        chunk.LineEdit("edge_group", "Edge Group", default_value="cut_edges", flags=_LABELED,
                       tooltip="The group the new edges are written to."),
        chunk.LineEdit("side_group", "Side Group", flags=_LABELED,
                       tooltip="Also write the faces on one side of the cut as this face group (a door\n"
                               "panel inside its outline, a roof above its line), for Separate, Extrude or\n"
                               "a material. Empty: none. The cut must close or run edge to edge."),
        chunk.Menu("side", "Side", menu_items=SIDES, default_value="Smaller",
                   tooltip="Which side goes in Side Group. Smaller / Larger: by area (inside a door\n"
                           "outline: Smaller). Left / Right: of the line seen from outside the surface\n"
                           "(inside a loop drawn anticlockwise: Left); for a Plane, Left is where Normal points."),
        chunk.Label("readout", "", default_value=""),
        clear,
    ])
    chunk_api.add_callback(_clear, sender=clear)
    chunk_api.add_callback(_stroke_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_stroke_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="ruler",
        requirements=["numpy>=2,<3"],
        gizmos=[chunk.Gizmo("knife", type="brush", label="Knife", anchor="prim_path", driver=("line",))],
        description="""
        Cuts new edges into a mesh along a line you draw in the viewport, like a knife.

        Draw across the mesh with the brush (B). The faces under the line are split in
        two, and their neighbours get the new points too, so nothing cracks. Only faces
        facing the same way as the surface under the line are cut; Cut Through cuts the
        far side as well. One stroke is one undo step and saves with the scene.

        The line is kept as points on the mesh at rest, so an animated mesh is cut the
        same on every frame. UVs and primvars carry across. Writes the new edges to Edge
        Group ('cut_edges') for the chunks below.

        From a script: Cut Along Line (typed points, closed when it ends where it
        starts), Curve (a curve prim, moved onto the mesh) or Plane (a flat cut all the
        way round). Side Group writes the faces on one side of the cut (Side: Smaller,
        Larger, Left, Right), for Separate (split in two along the line), or Inset then
        Extrude its border ring in (a groove round a door panel).
        """,
    )
