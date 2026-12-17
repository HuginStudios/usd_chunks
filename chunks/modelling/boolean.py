"""Boolean chunk: union, difference or intersection of a mesh with another mesh (manifold3d).

The Cutter is moved into the mesh's own space, both are made solid with manifold3d, and the
result replaces the mesh. The faces that came from the Cutter (the walls of a hole, say) are
written as a group, 'cut_faces', for the chunks below: a material, a UV Project, an Extrude.

The Cutter can be several meshes: a list, a pattern (/Rack/peg*), or a group prim, for every
mesh under it. They act as one solid, their union, in one Boolean: four pegs joined on, or a
row of holes cut, is one chunk, not one per cutter. A pattern that also matches the mesh
itself leaves it out.

Faces the Boolean didn't touch come through as they were (quads stay quads), and so does a
cut face that is still one convex piece. A face cut into a hole, or left concave, is split into
convex pieces: mostly quads, with triangles where its triangles don't pair up.
Points and face-corner values (UVs) on the mesh's own surface are blended from the triangle
each new point lies on, so UVs carry across. The Cutter's faces
get no UVs of their own. Both meshes must be closed; an open one is reported and left as is.
Hide Cutter turns the cutter's visibility off in this chunk's layer.

manifold3d works in 32-bit floats and can leave two points a hair apart (or in one place)
where a cutter's edge passes one of the mesh's points: edges shorter than a hundred-thousandth
of the mesh's size are closed up, and the faces that leaves with no area dropped, so a Bevel
below has no edge of no length to stop at.

A cutter that doesn't touch the mesh (none of it ends up in the result) leaves the mesh as it
was and the cutter visible, and the readout and the log say where both are.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from usd_chunks import chunk, chunk_utils
from usd_chunks.mesh_math import fan_triangulate

try:
    import manifold3d as _mf
except ImportError:  # pragma: no cover - a machine without the wheel
    _mf = None

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

logger = logging.getLogger(__name__)

OPERATIONS = ["Difference", "Union", "Intersect"]


def _solid(points, tris, first_id=0):
    """A closed manifold from triangles, welded by position; None if it isn't closed.

    Each triangle's face id is `first_id` plus its index, and the result's triangles carry the
    id of the triangle they came from. (Not as_original(): that regroups the ids by plane, and
    they no longer name a triangle.)
    """
    mesh = _mf.Mesh(vert_properties=np.ascontiguousarray(points, dtype=np.float32),
                    tri_verts=np.ascontiguousarray(tris, dtype=np.uint32),
                    face_id=np.arange(first_id, first_id + len(tris), dtype=np.uint32))
    mesh.merge()
    solid = _mf.Manifold(mesh)
    if solid.status() != _mf.Error.NoError or solid.is_empty():
        return None
    return solid


def _signed_volume(points, tris):
    p = points[tris]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)


def _outward(points, tris):
    """Triangles wound so the solid's volume is positive (manifold wants them facing out)."""
    return tris[:, ::-1] if _signed_volume(points, tris) < 0 else tris


def _barycentric(p, a, b, c):
    """Barycentric weights of points p in triangles (a, b, c), all (n, 3)."""
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = np.where(np.abs(d00 * d11 - d01 * d01) > 1e-30, d00 * d11 - d01 * d01, 1.0)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    out = np.clip(np.stack([1.0 - v - w, v, w], axis=1), 0.0, 1.0)
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def _convex(p):
    """Whether the polygon `p` (n, 3) is convex and not flat-out degenerate; straight corners are fine."""
    n = len(p)
    normal = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    size = float(np.linalg.norm(normal))
    if size < 1e-12:
        return False
    before = p - np.roll(p, 1, axis=0)
    after = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    if (lengths < 1e-20).any() or n < 3:
        return False
    turn = np.einsum("ij,j->i", np.cross(before, after), normal / size) / lengths
    return bool((turn > -1e-4).all())  # manifold3d gives float32 points: a straight corner is off by a hair


def _outline(group, tris):
    """The one boundary loop of triangles `group` as (points, triangle corners), or None.

    None when the triangles don't make one piece with one outline: a face cut into two, or
    with a hole in it, or pinched at a point.
    """
    edges = {}
    for t in group:
        for k in range(3):
            edges[(int(tris[t, k]), int(tris[t, (k + 1) % 3]))] = int(t) * 3 + k
    boundary = [(a, b, row) for (a, b), row in edges.items() if (b, a) not in edges]
    step = {a: (b, row) for a, b, row in boundary}
    if len(step) != len(boundary):
        return None  # two boundary edges leave one point: pinched
    start = boundary[0][0]
    loop, rows, at = [], [], start
    for _ in range(len(boundary)):
        nxt, row = step[at]
        loop.append(at)
        rows.append(row)
        at = nxt
        if at == start:
            break
    if at != start or len(loop) != len(boundary):
        return None  # more than one loop: a hole, or two pieces
    return loop, rows


def _pieces(group, tris):
    """The triangles of `group` split into pieces that share edges (lists of triangle ids)."""
    parent = {int(t): int(t) for t in group}

    def root(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    seen = {}
    for t in group:
        t = int(t)
        for k in range(3):
            a, b = int(tris[t, k]), int(tris[t, (k + 1) % 3])
            key = (min(a, b), max(a, b))
            if key in seen:
                parent[root(t)] = root(seen[key])
            else:
                seen[key] = t
    out = {}
    for t in group:
        out.setdefault(root(int(t)), []).append(int(t))
    return list(out.values())


def _convex_parts(piece, tris, points):
    """The triangles of one piece joined into as few convex polygons as a greedy pass finds.

    For a face the cut left with a hole in it, or concave: one polygon can't hold it, but
    pairs and runs of its triangles can be one each. Two polygons that share an edge are
    joined when the result is still convex, longest shared edge first, which gives wide
    faces rather than slivers (round a hole, one quad per edge of it, out to the border).

    Returns:
        (points, triangle corners, first triangle) per polygon, wound like the triangles.
    """
    loops = {int(t): ([int(v) for v in tris[t]], [int(t) * 3 + k for k in range(3)]) for t in piece}
    owner = {}
    for t, (loop, _rows) in loops.items():
        for k in range(3):
            owner[(loop[k], loop[(k + 1) % 3])] = t
    shared = [(a, b) for (a, b) in owner if a < b and (b, a) in owner]
    shared.sort(key=lambda e: -float(np.linalg.norm(points[e[0]] - points[e[1]])))
    for a, b in shared:
        p, q = owner[(a, b)], owner[(b, a)]
        if p == q:
            continue
        loop_p, rows_p = loops[p]
        loop_q, rows_q = loops[q]
        i = next((k for k in range(len(loop_p)) if loop_p[k] == a and loop_p[(k + 1) % len(loop_p)] == b), None)
        j = next((k for k in range(len(loop_q)) if loop_q[k] == b and loop_q[(k + 1) % len(loop_q)] == a), None)
        if i is None or j is None:
            continue
        # Round p from b to a, then round q from a to b, without the edge between them.
        path_p = list(range(i + 1, len(loop_p))) + list(range(i + 1))
        path_q = list(range(j + 1, len(loop_q))) + list(range(j + 1))
        loop = [loop_p[k] for k in path_p] + [loop_q[k] for k in path_q[1:-1]]
        rows = [rows_p[k] for k in path_p] + [rows_q[k] for k in path_q[1:-1]]
        if len(set(loop)) != len(loop) or not _convex(points[loop]):
            continue  # they share more than this edge, or the join would be concave
        loops[p] = (loop, rows)
        del loops[q]
        for k in range(len(loop)):
            owner[(loop[k], loop[(k + 1) % len(loop)])] = p
    return [(loop, rows, int(t)) for t, (loop, rows) in loops.items()]


def _drop_straight_points(faces, points):
    """Take out points that sit partway along a straight edge in both faces that use them.

    Merging a face's triangles keeps every point on its outline, and where the Boolean's cut
    crossed the old triangles' diagonals that leaves points partway along straight edges. One
    used by exactly two faces, on a straight line in both and between the same two points, can
    go from both and the mesh stays closed: they then share the longer edge.
    """
    users = {}
    for f, (loop, _rows, _tri) in enumerate(faces):
        for i, v in enumerate(loop):
            users.setdefault(v, []).append((f, i))
    gone = set()
    for v, where in users.items():
        if len(where) != 2:
            continue
        sides = []
        for f, i in where:
            loop = faces[f][0]
            if len(loop) <= 3:
                break
            prev, nxt = loop[i - 1], loop[(i + 1) % len(loop)]
            a, b = points[v] - points[prev], points[nxt] - points[v]
            la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if la < 1e-12 or lb < 1e-12 or np.linalg.norm(np.cross(a, b)) > 1e-4 * la * lb or np.dot(a, b) <= 0:
                break
            sides.append((prev, nxt))
        else:
            (p0, n0), (p1, n1) = sides
            if p0 == n1 and n0 == p1:  # the two faces run along the same edge, opposite ways
                gone.add(v)
    if not gone:
        return faces
    out = []
    for loop, rows, tri in faces:
        kept = [(v, r) for v, r in zip(loop, rows) if v not in gone]
        if len(kept) < 3:
            kept = list(zip(loop, rows))
        out.append(([v for v, _ in kept], [r for _, r in kept], tri))
    return out


def _untouched(mesh, tris_a, from_corner, tri_face_a, flipped, points, tris, source_tri, from_a):
    """The mesh's faces the Boolean didn't touch, as they were, without looking at each one.

    A face is untouched when each of its triangles came out once, at the same three places.
    On a big mesh most faces are, and putting each back together one by one took seconds.

    Returns:
        (faces as merge_faces lists them, bool per output triangle: part of one of them).
    """
    rows = np.flatnonzero(from_a)
    src = source_tri[rows]
    once = np.bincount(src, minlength=len(tris_a))[src] == 1
    before = mesh.points[tris_a[src]]
    after = points[tris[rows]]
    tolerance = 1e-6 * max(float(np.ptp(mesh.points, axis=0).max()), 1e-12) if len(mesh.points) else 0.0
    turn = np.full(len(rows), -1, dtype=np.int64)
    for r in range(3):  # manifold3d may start a triangle at another corner
        same = np.all(np.abs(np.roll(after, -r, axis=1) - before) <= tolerance, axis=(1, 2))
        turn = np.where((turn < 0) & same, r, turn)
    intact = once & (turn >= 0)
    topo = mesh.topo
    whole = np.bincount(tri_face_a[src[intact]], minlength=topo.n_faces) == np.bincount(tri_face_a,
                                                                                       minlength=topo.n_faces)
    whole &= topo.counts >= 3
    keep = intact & whole[tri_face_a[src]]
    k, s, r = rows[keep], src[keep], turn[keep]
    point_of = np.full(topo.n_points, -1, dtype=np.int64)
    corner_row = np.full(topo.n_corners, -1, dtype=np.int64)
    first_tri = np.full(topo.n_faces, np.iinfo(np.int64).max, dtype=np.int64)
    for j in range(3):
        at = (j + r) % 3
        point_of[tris_a[s, j]] = tris[k, at]
        corner_row[from_corner[s, j]] = k * 3 + at
    np.minimum.at(first_tri, tri_face_a[s], k)
    faces = []
    for f in np.flatnonzero(whole):
        corners = topo.face_corners(f)
        if flipped:
            corners = corners[::-1]
        faces.append((point_of[topo.indices[corners]].tolist(), corner_row[corners].tolist(), int(first_tri[f])))
    done = np.zeros(len(tris), dtype=bool)
    done[k] = True
    return faces, done


def merge_faces(edit, keys, whole=(), done=None):
    """`edit` (all triangles) with the triangles from each input face put back into one polygon.

    `keys` says which input face each triangle came from. A face that came through whole, or
    cut but still one convex piece, is one polygon again; a face cut into a hole, or left
    concave, is joined into as few convex polygons as its triangles allow, and a face cut in
    two is done piece by piece. Points left partway along straight edges, and points inside a
    merged face, go. `whole` are faces already made (as `_untouched` gives them), and `done`
    marks their triangles.
    """
    tris = edit.indices.reshape(-1, 3)
    todo = np.flatnonzero(~done) if done is not None else np.arange(len(tris))
    order = todo[np.argsort(keys[todo], kind="stable")]
    starts = np.flatnonzero(np.r_[True, keys[order][1:] != keys[order][:-1]]) if len(order) else np.zeros(1, int)
    faces = list(whole)  # (points, triangle corners, first triangle) per new face
    for group in np.split(order, starts[1:]) if len(order) else ():
        # A face the cut split in two (a post's side, above and below the box it goes through)
        # is merged piece by piece.
        for piece in _pieces(group, tris):
            found = _outline(piece, tris) if len(piece) > 1 else None
            if found is not None and _convex(edit.points[found[0]]):
                faces.append((found[0], found[1], int(min(piece))))
                continue
            faces.extend(_convex_parts(piece, tris, edit.points))
    faces = _drop_straight_points(faces, edit.points)
    # In the order of the triangles they start with, so the result reads like the input.
    faces.sort(key=lambda face: face[2])
    counts = np.asarray([len(loop) for loop, _rows, _tri in faces], dtype=np.int64)
    indices = np.asarray([v for loop, _rows, _tri in faces for v in loop], dtype=np.int64)
    rows = np.asarray([r for _loop, rows, _tri in faces for r in rows], dtype=np.int64)
    face_tri = np.asarray([tri for _loop, _rows, tri in faces], dtype=np.int64)
    born = edit.born[face_tri] if edit.born is not None else None
    groups_out = {}
    for name, group in edit.groups.items():
        member = np.zeros(len(tris), dtype=bool)
        member[np.asarray(group.indices, dtype=np.int64)] = True
        groups_out[name] = mesh_edit.Group(group.element, np.flatnonzero(member[face_tri]), group.family)
    merged = mesh_edit.Edit(
        counts=counts,
        indices=indices,
        points=edit.points,
        point_map=edit.point_map,
        corner_map=edit.corner_map.select(rows),
        face_src=edit.face_src[face_tri],
        groups=groups_out,
        place=edit.place,
        born=born,
    )
    return mesh_edit.drop_unused_points(merged)


#: Edges shorter than this share of the mesh's size are closed up after the Boolean. manifold3d
#: works in 32-bit floats: where a cutter's edge passes through (or a hair from) one of the mesh's
#: points it keeps two points there, a fraction of a micron apart on a 7 cm gear, and the faces
#: beside them have no area. A Bevel below clamped its width to them, or left their edges alone.
WELD = 1e-5


def weld_short_edges(edit, tolerance):
    """`edit` with every edge shorter than `tolerance` closed up, and the faces that leaves
    without area dropped.

    The two ends of a short edge become one point (chains of them, one point for all); a
    face that then repeats a point loses the repeat, and one left with fewer than three
    points goes. Its neighbours then meet each other directly, so the mesh stays closed.

    Returns:
        (the new Edit, how many points were joined into others, how many faces went).
    """
    counts = np.asarray(edit.counts, dtype=np.int64)
    indices = np.asarray(edit.indices, dtype=np.int64)
    if not len(counts) or tolerance <= 0:
        return edit, 0, 0
    starts = np.cumsum(counts) - counts
    nxt = np.arange(len(indices)) + 1
    nxt[starts + counts - 1] = starts
    a, b = indices, indices[nxt]
    short = np.linalg.norm(edit.points[a] - edit.points[b], axis=1) <= tolerance
    short &= a != b
    if not short.any():
        return edit, 0, 0
    parent = np.arange(len(edit.points))

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for u, v in zip(a[short].tolist(), b[short].tolist()):
        ru, rv = root(u), root(v)
        if ru != rv:
            parent[max(ru, rv)] = min(ru, rv)
    rep = np.array([root(v) for v in range(len(parent))], dtype=np.int64)
    joined = int(np.count_nonzero(rep != np.arange(len(rep))))
    moved = rep[indices]
    new_counts, new_rows, kept_faces = [], [], []
    for f, (s, n) in enumerate(zip(starts.tolist(), counts.tolist())):
        loop = [(int(moved[s + k]), s + k) for k in range(n)]
        out = []
        for entry in loop:
            if not out or out[-1][0] != entry[0]:
                out.append(entry)
        while len(out) > 1 and out[0][0] == out[-1][0]:
            out.pop()
        changed = True
        while changed and len(out) >= 3:
            changed = False
            for i in range(len(out)):
                if out[i - 2][0] == out[i][0]:  # out and straight back: a spike with no area
                    drop = {(i - 1) % len(out), i % len(out)}
                    out = [e for k, e in enumerate(out) if k not in drop]
                    changed = True
                    break
        if len(out) < 3:
            continue
        kept_faces.append(f)
        new_counts.append(len(out))
        new_rows.extend(r for _v, r in out)
    rows = np.asarray(new_rows, dtype=np.int64)
    kept_faces = np.asarray(kept_faces, dtype=np.int64)
    face_id = np.full(len(counts), -1, dtype=np.int64)
    face_id[kept_faces] = np.arange(len(kept_faces))
    groups = {}
    for name, group in edit.groups.items():
        if group.element == mesh_edit.FACE:
            ids = face_id[np.asarray(group.indices, dtype=np.int64)]
            groups[name] = mesh_edit.Group(group.element, ids[ids >= 0], group.family)
        else:
            groups[name] = group
    welded = mesh_edit.Edit(
        counts=np.asarray(new_counts, dtype=np.int64),
        indices=moved[rows],
        points=edit.points,
        point_map=edit.point_map,
        corner_map=edit.corner_map.select(rows),
        face_src=np.asarray(edit.face_src)[kept_faces],
        groups=groups,
        place=edit.place,
        keeps_normals=edit.keeps_normals,
        holes=edit.holes,
        born=np.asarray(edit.born)[kept_faces] if edit.born is not None else None,
    )
    return mesh_edit.drop_unused_points(welded), joined, len(counts) - len(kept_faces)


def _cutter_solid(cutters, first_id):
    """The cutters as one solid (their union), and the cutter face each of their triangles is from.

    Each cutter's triangles are numbered after the ones before it, from `first_id`, so one id
    says which cutter and which triangle; its faces likewise after the cutters' before it.
    Returns (solid, triangle -> face) or a problem string naming the cutter that isn't closed.
    """
    solids, tri_faces, faces_before = [], [], 0
    for points, topo, path in cutters:
        tris, tri_face = mesh_edit.fan_triangles(topo)
        solid = _solid(points, _outward(points, tris), first_id=first_id)
        if solid is None:
            del solids
            return f"the cutter {path} isn't closed, so it has no inside"
        solids.append(solid)
        tri_faces.append(np.asarray(tri_face, dtype=np.int64) + faces_before)
        first_id += len(tris)
        faces_before += topo.n_faces
    solid = solids[0] if len(solids) == 1 else _mf.Manifold.batch_boolean(solids, _mf.OpType.Add)
    del solids
    return solid, np.concatenate(tri_faces)


def boolean(mesh, cutters, operation):
    """The Edit for `operation` of `mesh` with the cutters, or a problem string.

    Args:
        mesh: The MeshIn to change.
        cutters: [(points in the mesh's space, topology, path)], one or more; they act as one
            solid, their union.
        operation: "Union", "Difference" or "Intersect".
    """
    tris_a, from_corner, tri_face_a = (np.asarray(x, dtype=np.int64)
                                       for x in fan_triangulate(mesh.topo.counts, mesh.topo.indices))
    flipped = _signed_volume(mesh.points, tris_a) < 0
    if flipped:
        tris_a, from_corner = tris_a[:, ::-1], from_corner[:, ::-1]
    solid_a = _solid(mesh.points, tris_a)
    if solid_a is None:
        return "the mesh isn't closed, so it has no inside"
    # The cutters' triangles are numbered after the mesh's: one id says which mesh and which triangle.
    found = _cutter_solid(cutters, first_id=len(tris_a))
    if isinstance(found, str):
        del solid_a
        return found
    solid_b, tri_face_b = found
    result = {"Union": solid_a + solid_b, "Difference": solid_a - solid_b, "Intersect": solid_a ^ solid_b}[operation]
    out = result.to_mesh()
    points = np.asarray(out.vert_properties, dtype=np.float64)[:, :3]
    tris = np.asarray(out.tri_verts, dtype=np.int64).reshape(-1, 3)
    del result, solid_a, solid_b, found  # manifold3d reports solids alive at exit as leaks
    if not len(tris):
        return {"Difference": "the cutter takes the whole mesh away, so nothing would be left",
                "Intersect": "the cutter doesn't overlap the mesh, so Intersect would leave nothing",
                }.get(operation, "nothing would be left") + "; the mesh is left as it was"

    face_id = np.asarray(out.face_id, dtype=np.int64)
    from_a = face_id < len(tris_a)
    source_tri = np.where(from_a, face_id, face_id - len(tris_a))  # a triangle of the mesh, or of the cutter

    # Each corner of a triangle from the mesh, blended from the corners of the triangle it lies on.
    src = source_tri[from_a]
    a_pts = mesh.points[tris_a[src]]
    corner_cols, corner_w, point_cols, point_w = [], [], [], []
    for k in range(3):
        bary = _barycentric(points[tris[from_a, k]], a_pts[:, 0], a_pts[:, 1], a_pts[:, 2])
        corner_cols.append(from_corner[src])
        corner_w.append(bary)
        point_cols.append(tris_a[src])
        point_w.append(bary)
    n = len(tris)
    rows_a = np.flatnonzero(from_a)
    corner_rows = np.concatenate([np.repeat(rows_a * 3 + k, 3) for k in range(3)])
    corner_map = mesh_edit.Map(n * 3, corner_rows, np.concatenate([c.reshape(-1) for c in corner_cols]),
                               np.concatenate([w.reshape(-1) for w in corner_w]))

    # Points: blended the same way, from the first mesh triangle each point is found on.
    point_src_tri = np.full(len(points), -1, dtype=np.int64)
    point_bary = np.zeros((len(points), 3))
    for k in range(3):
        ids = tris[from_a, k]
        point_src_tri[ids] = src
        point_bary[ids] = point_w[k]
    on_a = np.flatnonzero(point_src_tri >= 0)
    point_map = mesh_edit.Map(len(points), np.repeat(on_a, 3), tris_a[point_src_tri[on_a]].reshape(-1),
                              point_bary[on_a].reshape(-1))
    fixed = np.where((point_src_tri < 0)[:, None], points, 0.0)  # cutter points don't follow the mesh

    face_src = np.full(n, -1, dtype=np.int64)
    face_src[from_a] = tri_face_a[src]
    cut = np.flatnonzero(~from_a)
    edit = mesh_edit.Edit(
        counts=np.full(n, 3, dtype=np.int64),
        indices=tris.reshape(-1),
        points=points,
        point_map=point_map,
        corner_map=corner_map,
        face_src=face_src,
        groups={"cut_faces": mesh_edit.Group(mesh_edit.FACE, cut)},
        place=lambda pts: point_map.apply(pts) + fixed,
        born=~from_a,
    )
    # Which input face each triangle came from: the mesh's faces, then the cutter's after them.
    keys = np.where(from_a, face_src, mesh.topo.n_faces + tri_face_b[np.where(from_a, 0, source_tri)])
    whole, done = _untouched(mesh, tris_a, from_corner, tri_face_a, flipped, points, tris, source_tri, from_a)
    merged = merge_faces(edit, keys, whole, done)
    size = float(np.ptp(merged.points, axis=0).max()) if len(merged.points) else 0.0
    return weld_short_edges(merged, WELD * size)[0]


def _cutter_meshes(node, upstream):
    """Every mesh the Cutter names: the meshes it lists or matches, and the meshes under a group it names."""
    param = node.get_param("cutter")
    paths = chunk_utils.target_paths(param) if param is not None and param.value else []
    found, seen = [], set()
    for path in paths:
        prim = upstream.GetPrimAtPath(path)
        if not prim:
            continue
        for p in Usd.PrimRange(prim):
            if p.IsA(UsdGeom.Mesh) and p.GetPath() not in seen:
                seen.add(p.GetPath())
                found.append(p)
    return found


def _cutters(prims, mesh):
    """[(points in the mesh's space, topology, path)] for the cutter prims, leaving out the mesh itself."""
    cache = UsdGeom.XformCache()
    to_mesh = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(mesh.prim), dtype=np.float64))
    out = []
    for prim in prims:
        if prim.GetPath() == mesh.prim.GetPath():
            continue
        cutter = mesh_edit.read_mesh(prim)
        if cutter is None:
            continue
        m = np.asarray(cache.GetLocalToWorldTransform(cutter.prim), dtype=np.float64) @ to_mesh
        out.append((cutter.points @ m[:3, :3] + m[3, :3], cutter.topo, cutter.path))
    return out


def _missed(mesh, cutters, operation):
    """What to say when none of the cutter is in the result, with where both are."""

    def box(points):
        lo, hi = points.min(axis=0), points.max(axis=0)
        return "(" + ", ".join(f"{a:.3g}..{b:.3g}" for a, b in zip(lo, hi)) + ")"

    where = np.concatenate([points for points, _topo, _path in cutters])
    which = "the cutter" if len(cutters) == 1 else f"the {len(cutters)} cutters"
    bounds = f"{which} spans x, y, z {box(where)} and the mesh {box(mesh.points)}, in the mesh's space"
    if operation == "Union":
        return (f"{which} lies inside the mesh, so the Union adds nothing ({bounds}). Mesh left as it was, "
                "cutter left visible")
    if operation == "Intersect":
        return f"the mesh lies inside {which}, so Intersect keeps it whole ({bounds}). Mesh left as it was"
    return (f"{which} doesn't touch the mesh, so nothing was cut ({bounds}). Mesh left as it was and the cutter "
            "left visible: move it into the mesh. (Transforms on one prim add up: a second Transform moves it "
            "on from the first.)")


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    if _mf is None:
        readout.value = "manifold3d is not installed: pip install manifold3d"
        return
    upstream, meshes = mesh_edit.upstream_meshes(node)
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    name = mesh_edit.valid_group_name(node.get_param("cut_group").value) or "cut_faces"
    notes = []
    cutter_prims = _cutter_meshes(node, upstream)
    for mesh in meshes:
        cutters = _cutters(cutter_prims, mesh)
        if not cutters:
            itself = any(p.GetPath() == mesh.prim.GetPath() for p in cutter_prims)
            notes.append(mesh_edit.warn(node, mesh, "the cutter is the mesh itself" if itself else "pick a cutter mesh"))
            continue
        result = boolean(mesh, cutters, node.get_param("operation").value)
        if isinstance(result, str):
            notes.append(result)
            logger.warning("Boolean on %s: %s", mesh.path, result)
            continue
        if not len(result.groups["cut_faces"].indices):
            # Nothing of the cutter is in the result: almost always a cutter in the wrong place.
            notes.append(mesh_edit.warn(node, mesh, _missed(mesh, cutters, node.get_param("operation").value)))
            continue
        result.groups = {name: result.groups["cut_faces"]}
        mesh_edit.author_edit(stage, mesh, result)
        if node.get_param("hide_cutter").value:
            for _points, _topo, path in cutters:
                UsdGeom.Imageable(stage.OverridePrim(path)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        tris = int((result.counts == 3).sum())
        source = "the cutter" if len(cutters) == 1 else f"{len(cutters)} cutters"
        notes.append(f"{len(result.counts)} faces ({tris} triangles), {len(result.groups[name].indices)} from {source}")
    readout.value = "; ".join(notes)


_PF = chunk.ChunkFlags.ParamFlags


def main():
    chunk_api = chunk.Chunk("Boolean")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_PF.LABELED | _PF.PRIM_SELECTION,
                       tooltip="The mesh to change."),
        chunk.LineEdit("cutter", "Cutter", flags=_PF.LABELED | _PF.PRIM_SELECTION,
                       tooltip="The mesh to add, take away or keep the overlap with.\n"
                               "Several act as one, their union: a list (/a, /b), a pattern (/Rack/peg*),\n"
                               "or a group, for every mesh under it."),
        chunk.Menu("operation", "Operation", menu_items=OPERATIONS, default_value="Difference",
                   tooltip="Difference: take the Cutter away. Union: join them.\nIntersect: keep only where they overlap."),
        chunk.Checkbox("hide_cutter", "Hide Cutter", default_value=True,
                       tooltip="Turn the cutter's visibility off, so only the result shows."),
        chunk.LineEdit("cut_group", "Cut Group", default_value="cut_faces", flags=_PF.LABELED,
                       tooltip="The group the faces from the cutter are written to."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="merge",
        requirements=["numpy>=2,<3", "manifold3d>=3,<4"],
        description="""
        Boolean of two meshes: union, difference (cut a hole) or intersect, with manifold3d.

        The Cutter is moved into the mesh's space and the result replaces the mesh. The Cutter
        can be several meshes (a list, a pattern, or a group for every mesh under it): they act
        as one, their union, so four pegs are joined on in one Boolean. Faces
        it didn't touch keep their shape (quads stay quads); a face cut into a hole is
        split into convex pieces, mostly quads. The faces that came from the Cutter (a hole's walls) are written to
        Cut Group ('cut_faces') for the chunks below. UVs on the mesh's own surface carry
        across; the cutter's faces get none. Both meshes must be closed. Hide Cutter turns
        the cutter's visibility off. Points left a hair apart by the cut are joined into
        one. A cutter that misses the mesh is reported with both bounding boxes, and the
        mesh is left as it was with the cutter visible.
        """,
    )
