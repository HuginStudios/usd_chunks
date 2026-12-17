"""Snap to Surface chunk: moves a mesh's points onto another mesh's surface, each on its own or as one piece.

A deck plank laid on a hull, a rudder hung against the stern, a rope's end pinned to a post:
Snap to Surface places them from the surface itself, so they follow when that surface changes, instead
of from numbers worked out once in a script.

- **Onto**: the surface to snap to: one mesh, or several (`/car/shell, /car/roof`, a glob such
  as `/car/body/*`, or a prim with meshes under it). Several are one surface: a point goes to the
  nearest of them, or the first it hits along Direction. A path that holds no mesh is named in
  the readout; the others are still used.
- **Method**: Nearest moves to the closest point of the surface. Along Direction casts a ray
  from each point along Direction (in world space) and moves to where it first hits; with
  Both Ways it takes the nearer hit either way.
- **Mode**: Each Point moves every point of the group onto the surface, so the group takes
  the surface's shape. With Keep Thickness, points straight across the part's thickness from
  each other (a plank's top and bottom, a pane's two faces) move together, by as much as the
  one nearest the surface: the plank bends to a curved deck and stays a plank, whatever the
  direction it is snapped in. "Across the thickness" follows the part's own normals, so it
  needs the part's faces to have points opposite each other (a box, an extruded or
  thickened sheet); a point with nothing opposite it lands on the surface on its own, and
  the readout counts those. Whole Group moves the group as one piece, by just enough that
  its nearest point (or the first to hit, along Direction) touches the surface: a rudder
  brought up against the hull without bending it.
- **Turn to Surface** (Whole Group): also turns the group so its Up axis (in world space, as
  it stands before the snap) follows the surface's normal where it touches: a bolt stood
  square on a curved hull, a badge laid on a curved wing. It turns the shortest way, so
  nothing spins about the normal.
- **Offset** keeps that far off the surface, out along its normal (negative: in).
- **Max Distance** leaves points whose surface is further than this (0: no limit).
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from usd_chunks import chunk, chunk_utils

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]
logger = logging.getLogger(__name__)

METHODS = ["Nearest", "Along Direction"]
MODES = ["Each Point", "Whole Group"]
_BATCH = 4096  # queries at a time, so the candidate pairs stay in hand on a big mesh


class _Index:
    """Triangle centres sorted into size classes, a tree for each.

    A triangle can only hold a point within `reach` of a query if its centre is within reach
    plus its own size. Searching each class with its own largest size, rather than the mesh's,
    keeps a few big triangles (a floor under small parts, slivers at a sphere's poles) from
    widening every search.
    """

    def __init__(self, centres, radius):
        self.centres, self.radius = centres, radius
        typical = max(float(np.median(radius)), 1e-12)
        level = np.clip(np.floor(np.log2(np.maximum(radius, 1e-30) / typical)), -1, 6).astype(np.int64)
        self.classes = [(ids, cKDTree(centres[ids]), float(radius[ids].max()))
                        for ids in (np.flatnonzero(level == lv) for lv in np.unique(level))]

    def nearest_centre(self, queries):
        return np.min([tree.query(queries)[0] for _ids, tree, _r in self.classes], axis=0)

    def pairs(self, queries, reach):
        """(query, triangle) pairs whose triangle may hold a point within `reach` of the query."""
        q_parts, t_parts = [], []
        for ids, tree, biggest in self.classes:
            found = tree.query_ball_point(queries, r=np.asarray(reach) + biggest + 1e-12)
            sizes = np.fromiter((len(f) for f in found), dtype=np.int64, count=len(found))
            if sizes.sum():
                q_parts.append(np.repeat(np.arange(len(queries)), sizes))
                t_parts.append(ids[np.concatenate([np.asarray(f, dtype=np.int64) for f in found if len(f)])])
        if not q_parts:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        qi, ti = np.concatenate(q_parts), np.concatenate(t_parts)
        # Each triangle by its own size, not its class's largest.
        near = np.linalg.norm(queries[qi] - self.centres[ti], axis=1) <= np.asarray(reach)[qi] + self.radius[ti] + 1e-12
        return qi[near], ti[near]


def _first_per_query(q, key, n):
    """For each query 0..n-1, the index into q of its smallest key (-1 where it has none)."""
    out = np.full(n, -1, dtype=np.int64)
    if not len(q):
        return out
    order = np.lexsort((key, q))
    first = np.ones(len(order), dtype=bool)
    first[1:] = q[order][1:] != q[order][:-1]
    out[q[order][first]] = order[first]
    return out


def nearest(points, tris, queries):
    """(hit points, triangle ids, distances) of the closest surface point to each query."""
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    centres = (a + b + c) / 3.0
    radius = np.max([np.linalg.norm(v - centres, axis=1) for v in (a, b, c)], axis=0)
    hit = np.zeros((len(queries), 3))
    tri = np.full(len(queries), -1, dtype=np.int64)
    dist = np.full(len(queries), np.inf)
    index = _Index(centres, radius)
    for lo in range(0, len(queries), _BATCH):
        q = queries[lo : lo + _BATCH]
        # A centre is on its triangle, so the nearest centre bounds how far to look.
        qi, ti = index.pairs(q, index.nearest_centre(q))
        if not len(qi):
            continue
        bary = mesh_edit._closest_bary(a[ti], b[ti], c[ti], q[qi])
        p = bary[:, :1] * a[ti] + bary[:, 1:2] * b[ti] + bary[:, 2:] * c[ti]
        d = np.linalg.norm(p - q[qi], axis=1)
        pick = _first_per_query(qi, d, len(q))
        ok = pick >= 0
        hit[lo : lo + len(q)][ok] = p[pick[ok]]
        tri[lo : lo + len(q)][ok] = ti[pick[ok]]
        dist[lo : lo + len(q)][ok] = d[pick[ok]]
    return hit, tri, dist


def cast(points, tris, origins, direction, both_ways=False):
    """(distances along `direction`, triangle ids) of each ray's hit; inf and -1 for a miss.

    Forward hits only, the first along the ray; with `both_ways`, the nearer hit either way
    (a negative distance for one behind).
    """
    d = mesh_edit.unit(np.asarray(direction, dtype=np.float64).reshape(1, 3))[0]
    other = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = mesh_edit.unit(np.cross(d, other).reshape(1, 3))[0]
    e2 = np.cross(d, e1)
    flat = np.stack([e1, e2], axis=1)  # into the plane across the rays
    a, b, c = (points[tris[:, k]] for k in range(3))
    a2, b2, c2 = a @ flat, b @ flat, c @ flat
    depth = np.stack([a @ d, b @ d, c @ d], axis=1)
    centres = (a2 + b2 + c2) / 3.0
    radius = np.max([np.linalg.norm(v - centres, axis=1) for v in (a2, b2, c2)], axis=0)
    o2, od = origins @ flat, origins @ d
    index = _Index(centres, radius)
    t_out = np.full(len(origins), np.inf)
    tri_out = np.full(len(origins), -1, dtype=np.int64)
    for lo in range(0, len(origins), _BATCH):
        q2, qd = o2[lo : lo + _BATCH], od[lo : lo + _BATCH]
        qi, ti = index.pairs(q2, np.zeros(len(q2)))
        if not len(qi):
            continue
        v0, v1, v2 = b2[ti] - a2[ti], c2[ti] - a2[ti], q2[qi] - a2[ti]
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            # A triangle seen edge-on along the ray has no area across it: den 0, u and v NaN.
            t = (1 - u - v) * depth[ti, 0] + u * depth[ti, 1] + v * depth[ti, 2] - qd[qi]
            eps = 1e-9
            inside = (np.abs(den) > 1e-18) & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
        ok = inside & (np.isfinite(t)) & (both_ways | (t >= -1e-9))
        qi, ti, t = qi[ok], ti[ok], t[ok]
        pick = _first_per_query(qi, np.abs(t) if both_ways else t, len(q2))
        got = pick >= 0
        t_out[lo : lo + len(q2)][got] = t[pick[got]]
        tri_out[lo : lo + len(q2)][got] = ti[pick[got]]
    return t_out, tri_out


def _tri_normals(points, tris):
    a, b, c = (points[tris[:, k]] for k in range(3))
    return mesh_edit.unit(np.cross(b - a, c - a))


def _point_normals(points, tris):
    """Each point's normal: its faces' normals weighted by their angle at it (zero for a point on no face).

    By angle rather than area, so how the faces were split into triangles doesn't tip it: a box's
    corner gets the same normal whichever way its quads were split.
    """
    corners = [points[tris[:, k]] for k in range(3)]
    face = mesh_edit.unit(np.cross(corners[1] - corners[0], corners[2] - corners[0]))
    out = np.zeros((len(points), 3))
    for k in range(3):
        e1 = mesh_edit.unit(corners[(k + 1) % 3] - corners[k])
        e2 = mesh_edit.unit(corners[(k + 2) % 3] - corners[k])
        angle = np.arccos(np.clip(np.einsum("ij,ij->i", e1, e2), -1.0, 1.0))
        np.add.at(out, tris[:, k], face * angle[:, None])
    return out


def _rotation(a, b):
    """The shortest turn taking unit vector `a` to unit vector `b`, for column vectors (R @ a = b)."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -1.0 + 1e-12:  # opposite: half a turn about any axis square to `a`
        other = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = mesh_edit.unit(np.cross(a, other).reshape(1, 3))[0]
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def across_thickness(points, normals):
    """(a label for each point, how many found nothing opposite): points straight across the part's
    thickness from each other share a label.

    Two points are opposite when their normals face away from each other (more than 60 degrees
    apart) and the line between them runs along the difference of those normals: a box's top and
    bottom corner, a pane's two faces, wherever the part is bent. The difference rather than
    either normal, because a point on a rim has a normal tipped towards the rim's side faces,
    the same way on both faces.
    """
    n = len(points)
    if n < 2:
        return np.arange(n), n
    has = np.linalg.norm(normals, axis=1) > 0
    unit = np.zeros_like(normals)
    unit[has] = mesh_edit.unit(normals[has])
    tol = max(float(np.ptp(points, axis=0).max()), 1e-9) * 1e-6
    # Opposite points are no further apart than the part is thick; for a bent part, than the bend is deep.
    centred = points - points.mean(axis=0)
    thin = np.linalg.svd(centred, full_matrices=False)[2][-1]
    reach = float(np.ptp(centred @ thin)) * 1.01 + 10 * tol
    k = min(n, 64)
    _dist, near = cKDTree(points).query(points, k=k, distance_upper_bound=reach)
    i = np.repeat(np.arange(n), k)
    j = near.reshape(-1)
    keep = (j < n) & (j != i)
    i, j = i[keep], j[keep]
    both = has[i] & has[j]
    i, j = i[both], j[both]
    axis = unit[i] - unit[j]
    size = np.linalg.norm(axis, axis=1)
    apart = size > 1.0
    i, j, axis = i[apart], j[apart], axis[apart] / size[apart, None]
    d = points[j] - points[i]
    along = np.einsum("ij,ij->i", d, axis)  # negative: j is behind i, as it should be
    across = np.linalg.norm(d - along[:, None] * axis, axis=1)
    ok = (along < -tol) & (across <= 0.1 * np.abs(along) + tol)
    i, j = i[ok], j[ok]
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _count, label = connected_components(graph, directed=False)
    alone = int(np.count_nonzero(np.bincount(label)[label] == 1))
    return label, alone


def _hits(q, surface_points, tris, method, direction, both_ways, max_distance):
    """(hit points, triangle ids, reached, key: how soon each touches, inf if not) for points `q`."""
    if method == "Along Direction":
        d = mesh_edit.unit(np.asarray(direction, dtype=np.float64).reshape(1, 3))[0]
        t, tri = cast(surface_points, tris, q, d, both_ways)
        reached = tri >= 0
        if max_distance > 0:
            reached &= np.abs(t) <= max_distance
        hit = q + np.where(reached, t, 0.0)[:, None] * d
        key = np.where(reached, np.abs(t) if both_ways else t, np.inf)
    else:
        hit, tri, dist = nearest(surface_points, tris, q)
        reached = tri >= 0
        if max_distance > 0:
            reached &= dist <= max_distance
        key = np.where(reached, dist, np.inf)
    return hit, tri, reached, key


def _smooth_normal(surface_points, tris, point_normals, tri, at):
    """The surface's normal at `at` on triangle `tri`, blended from its corners' normals."""
    a, b, c = (surface_points[tris[tri : tri + 1, k]] for k in range(3))
    bary = mesh_edit._closest_bary(a, b, c, np.asarray(at, dtype=np.float64).reshape(1, 3))[0]
    n = bary @ point_normals[tris[tri]]
    if np.linalg.norm(n) < 1e-12:
        return _tri_normals(surface_points, tris[tri : tri + 1])[0]
    return n / np.linalg.norm(n)


def snap(points, mask, surface_points, tris, method="Nearest", mode="Each Point", direction=(0.0, -1.0, 0.0),
         both_ways=False, offset=0.0, max_distance=0.0, keep_thickness=False, part_tris=None, align_up=None,
         report=None):
    """(moved points, how many of the group reached the surface). Everything in one space.

    `part_tris`: the snapped mesh's own triangles, for Keep Thickness to tell which points are
    across its thickness from each other (without them, across its thinnest direction).
    `align_up`: with Whole Group, the group's up axis, turned to follow the surface's normal where
    it touches. `report`, a dict, gets what the readout needs: "alone" (Keep Thickness points with
    nothing opposite) and "turned" (degrees, Turn to Surface).
    """
    out = np.asarray(points, dtype=np.float64).copy()
    report = {} if report is None else report
    ids = np.flatnonzero(mask)
    if not len(ids) or not len(tris):
        return out, 0
    q = out[ids]
    normals = _tri_normals(surface_points, tris)
    look = dict(method=method, direction=direction, both_ways=both_ways, max_distance=max_distance)
    hit, tri, reached, key = _hits(q, surface_points, tris, **look)
    if not reached.any():
        return out, 0
    if mode == "Whole Group" and align_up is not None and np.linalg.norm(align_up) > 0:
        up = mesh_edit.unit(np.asarray(align_up, dtype=np.float64).reshape(1, 3))[0]
        centre = q.mean(axis=0)
        # The normal where the group's centre meets the surface: under a bolt's foot, not at the corner
        # of it that happens to touch first. The centre stays put as the group turns about it.
        c_hit, c_tri, c_reached, _key = _hits(centre[None], surface_points, tris, **dict(look, max_distance=0.0))
        first = int(np.argmin(key))
        at, on = (c_hit[0], int(c_tri[0])) if c_reached[0] else (hit[first], int(tri[first]))
        normal = _smooth_normal(surface_points, tris, _point_normals(surface_points, tris), on, at)
        turn = _rotation(up, normal)
        turned = centre + (q - centre) @ turn.T
        seat = look
        if method != "Along Direction" and (centre - at) @ normal > 0:
            # Nearest, from outside: seat it straight down the normal, so it doesn't slide off square.
            seat = dict(look, method="Along Direction", direction=-normal, both_ways=False)
        t_hit, t_tri, t_reached, t_key = _hits(turned, surface_points, tris, **seat)
        if not t_reached.any() and seat is not look:
            t_hit, t_tri, t_reached, t_key = _hits(turned, surface_points, tris, **look)
        if t_reached.any():
            hit, tri, reached, key = t_hit, t_tri, t_reached, t_key
            report["turned"] = float(np.degrees(np.arccos(np.clip(up @ normal, -1.0, 1.0))))
        else:  # turned, it would miss the surface: move it unturned
            turned = q
            report["turned"] = None
        q = turned
    lifted = hit + normals[np.maximum(tri, 0)] * float(offset)
    if mode == "Whole Group":
        first = int(np.argmin(key))  # the point that touches first
        out[ids] = q + (lifted[first] - q[first])
    elif keep_thickness:
        # Points across the part's thickness from each other move as one, by the nearest one's move.
        if part_tris is not None and len(part_tris):
            part_normals = _point_normals(out, np.asarray(part_tris))[ids]
        else:
            centred = q - q.mean(axis=0)
            thin = np.linalg.svd(centred, full_matrices=False)[2][-1]
            part_normals = np.outer(np.sign(centred @ thin), thin)
        label, report["alone"] = across_thickness(q, part_normals)
        got = np.flatnonzero(reached)
        lead = _first_per_query(label[got], key[got], int(label.max()) + 1)
        has_lead = lead[label] >= 0
        lead_point = got[np.maximum(lead[label], 0)]
        move = lifted[lead_point] - q[lead_point]
        q[has_lead] = q[has_lead] + move[has_lead]
        out[ids] = q
    else:
        q[reached] = lifted[reached]
        out[ids] = q
    return out, int(reached.sum())


def _space(cache, prim):
    return np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)


def _targets(upstream, text):
    """(paths of the meshes to snap onto, what in `text` gave none), from Onto's text.

    Paths are split on commas and spaces. A glob (`*`, `?`) or collection (`%name`) is expanded;
    a prim that isn't a mesh brings the meshes under it.
    """
    paths, problems = [], []
    for word in text.replace(",", " ").split():
        if any(ch in word for ch in "*?%"):
            found = chunk_utils.resolve_prim_paths(upstream, word)
        elif Sdf.Path.IsValidPathString(word) and word.startswith("/"):
            found = [word]
        else:
            problems.append(f"'{word}' isn't a prim path")
            continue
        meshes = []
        for path in found:
            prim = upstream.GetPrimAtPath(path)
            if prim and prim.IsValid():
                meshes += [str(p.GetPath()) for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
        if not meshes:
            problems.append(f"no mesh at '{word}'")
        paths += [p for p in meshes if p not in paths]
    return paths, problems


def _surface(upstream, paths, mesh_prim, time):
    """(points in the snapped mesh's own space, triangles) of the meshes at `paths`, as one surface.

    None when none of them is a mesh with faces.
    """
    cache = UsdGeom.XformCache(time)
    to_mesh = np.linalg.inv(_space(cache, mesh_prim))
    all_pts, all_tris, base = [], [], 0
    for path in paths:
        prim = upstream.GetPrimAtPath(path)
        surface = mesh_edit.read_mesh(prim) if prim and prim.IsValid() else None
        if surface is None:
            continue
        to_local = _space(cache, prim) @ to_mesh
        pts = surface.points_at(time)
        all_pts.append(pts @ to_local[:3, :3] + to_local[3, :3])
        tris, _face = mesh_edit.fan_triangles(surface.topo)
        all_tris.append(tris + base)
        base += len(pts)
    if not all_pts:
        return None
    return np.concatenate(all_pts), np.concatenate(all_tris)


def _direction(node, mesh_prim, names=("dx", "dy", "dz")):
    """The world-space vector in params `names`, in the mesh's own space."""
    world = np.array([float(node.get_param(n).value) for n in names])
    inverse = np.linalg.inv(_space(UsdGeom.XformCache(Usd.TimeCode.Default()), mesh_prim))
    return world @ inverse[:3, :3]


def _names(paths):
    names = [Sdf.Path(p).name for p in paths]
    return ", ".join(names) if len(names) <= 3 else f"{len(names)} surfaces"


def execute(node: chunk.Chunk) -> None:
    upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    text = (node.get_param("target").value or "").strip()
    if not text:
        readout.value = "pick a surface to snap onto (Onto)"
        return
    targets, problems = _targets(upstream, text)
    if not targets:
        readout.value = (f"{problems[0]} to snap onto" if len(problems) == 1
                         else "nothing to snap onto: " + "; ".join(problems))
        return
    stage = node.get_stage()
    settings = dict(
        method=node.get_param("method").value, mode=node.get_param("mode").value,
        both_ways=bool(node.get_param("both_ways").value), offset=float(node.get_param("offset").value),
        max_distance=float(node.get_param("max_distance").value),
        keep_thickness=bool(node.get_param("keep_thickness").value),
    )
    align = settings["mode"] == "Whole Group" and bool(node.get_param("align").value)
    notes = []
    for mesh in meshes:
        onto = [p for p in targets if Sdf.Path(p) != mesh.path]
        if not onto:
            notes.append(mesh_edit.warn(node, mesh, "can't snap a mesh onto itself"))
            continue
        if len(onto) < len(targets):
            notes.append(f"left {mesh.prim.GetName()} out of Onto: can't snap a mesh onto itself")
        try:
            mask = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.POINT, empty_is_all=True)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not mask.any():
            notes.append(mesh_edit.warn(node, mesh, f"'{node.get_param('group').value}' has no points"))
            continue
        direction = _direction(node, mesh.prim)
        up = _direction(node, mesh.prim, ("ux", "uy", "uz")) if align else None
        part_tris = mesh_edit.fan_triangles(mesh.topo)[0] if settings["keep_thickness"] else None
        ref = mesh_edit.reference_time(UsdGeom.Mesh(mesh.prim).GetPointsAttr())
        by_time = {ref: mesh.points}
        for time in mesh.times:
            by_time[time] = mesh.points_at(time)
        moved, reached, surface, report = {}, None, None, {}
        for time, pts in by_time.items():  # the reference shape first
            code = time if isinstance(time, Usd.TimeCode) else Usd.TimeCode(time)
            surface = _surface(upstream, onto, mesh.prim, code)
            if surface is None:
                break
            moved[time], got = snap(pts, mask, *surface, direction=direction, part_tris=part_tris, align_up=up,
                                    report=report if reached is None else {}, **settings)
            reached = got if reached is None else reached
        if surface is None:
            notes.append(mesh_edit.warn(node, mesh, f"no mesh at '{text}' to snap onto"))
            continue
        if not reached:
            notes.append(mesh_edit.warn(node, mesh, "nothing reached the surface"))
            continue
        mesh_edit.author_points(stage, mesh, moved)
        total = int(mask.sum())
        if settings["mode"] == "Whole Group":
            turned = ""
            if "turned" in report:
                turned = (f", turned {report['turned']:.1f} deg to its normal" if report["turned"] is not None
                          else ", not turned: turned, it would miss the surface")
            notes.append(f"moved {mesh_edit.describe(mask, mesh_edit.POINT)} onto {_names(onto)}{turned}")
        else:
            missed = f" ({total - reached} missed)" if reached < total else ""
            note = f"snapped {reached} of {total} points onto {_names(onto)}{missed}"
            if settings["keep_thickness"] and report.get("alone"):
                note += f"; {report['alone']} had nothing across the thickness and kept none"
            notes.append(note)
    for problem in problems:  # named in Onto but not used: say so, never leave it out quietly
        logger.warning("%s: %s", getattr(node, "name", node), problem)
    readout.value = "; ".join(notes + problems)


def _shown(owner, notice=None, sender=None):
    """Direction and Both Ways for Along Direction; Turn to Surface for Whole Group, its Up when on."""
    along = owner.get_param("method").value == "Along Direction"
    whole = owner.get_param("mode").value == "Whole Group"
    turn = whole and bool(owner.get_param("align").value)
    hidden = chunk.ChunkFlags.State.HIDDEN
    for names, show in ((("dx", "dy", "dz", "both_ways"), along), (("align",), whole), (("ux", "uy", "uz"), turn)):
        for name in names:
            param = owner.get_param(name)
            param.unset_state(hidden) if show else param.set_state(hidden)


_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED


def main():
    chunk_api = chunk.Chunk("Snap to Surface")
    method = chunk.Menu("method", "Method", menu_items=METHODS, default_value="Nearest",
                        tooltip="Nearest: the closest point of the surface.\n"
                                "Along Direction: where a ray from each point along Direction hits.")
    mode = chunk.Menu("mode", "Mode", menu_items=MODES, default_value="Each Point",
                      tooltip="Each Point: every point lands on the surface and the group takes its shape.\n"
                              "Whole Group: the group moves as one, until its first point touches.")
    align = chunk.Checkbox("align", "Turn to Surface", default_value=False,
                           tooltip="Whole Group: also turn the group so its Up axis follows the surface's\n"
                                   "normal where it touches (a bolt square to a curved hull). The shortest\n"
                                   "turn: nothing spins about the normal.")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="The mesh whose points move."),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="The points to snap: a group or selection text. Empty: the whole mesh."),
        chunk.LineEdit("target", "Onto", flags=_LABELED | _PF.PRIM_PATHS,
                       tooltip="The surface to snap onto: a mesh, or several (comma-separated, a glob, or a\n"
                               "prim with meshes under it), used together as one surface."),
        method,
        mode,
        chunk.Checkbox("keep_thickness", "Keep Thickness", default_value=False,
                       tooltip="Each Point: points straight across the part's thickness from each other\n"
                               "(a plank's top and bottom) move together, by the nearest one's move, so a\n"
                               "plank bends and stays a plank, whatever the direction. Needs points\n"
                               "opposite each other on the part's two faces."),
        chunk.Slider("dx", "Direction X", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED),
        chunk.Slider("dy", "Direction Y", default_value=-1.0, min_value=-1.0, max_value=1.0, flags=_LABELED,
                     tooltip="The ray's direction, in world space: down by default, to drop onto a deck."),
        chunk.Slider("dz", "Direction Z", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED),
        chunk.Checkbox("both_ways", "Both Ways", default_value=False,
                       tooltip="Take the nearer hit in front of or behind each point."),
        align,
        chunk.Slider("ux", "Up X", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED),
        chunk.Slider("uy", "Up Y", default_value=1.0, min_value=-1.0, max_value=1.0, flags=_LABELED,
                     tooltip="The group's up axis, in world space as it stands before the snap:\n"
                             "turned to follow the surface's normal. Y by default."),
        chunk.Slider("uz", "Up Z", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED),
        chunk.Slider("offset", "Offset", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED,
                     tooltip="Stay this far off the surface, out along its normal (negative: in)."),
        chunk.Slider("max_distance", "Max Distance", default_value=0.0, min_value=0.0, max_value=100.0,
                     flags=_LABELED, tooltip="Leave points whose surface is further than this. 0: no limit."),
        chunk.Label("readout", "", default_value=""),
    ])
    for name in ("dx", "dy", "dz", "both_ways", "align", "ux", "uy", "uz"):
        chunk_api.get_param(name).set_state(chunk.ChunkFlags.State.HIDDEN)
    for sender in (method, mode, align):
        chunk_api.add_callback(_shown, sender=sender)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="pivot",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Snaps a mesh's points onto another mesh: nearest point or along a ray, each or as one.

        Onto is the surface: one mesh or several, used together. Nearest moves to its closest
        point; Along Direction casts a ray along Direction (world space) and moves to the first
        hit (Both Ways: either way). Each Point lays every point on the surface (Keep Thickness:
        a plank bends to a curved deck and stays a plank, snapped in any direction); Whole Group
        moves the group as one until its first point touches (a rudder against a hull), and with
        Turn to Surface also turns its Up axis to the surface's normal (a bolt on a curved hull).
        Offset keeps off the surface along its normal; Max Distance leaves points further than
        that. Follows the surface when it changes.
        """,
    )
