"""Bridge chunk: joins two groups of faces with a tube, taking the faces out.

Pick two patches of faces (two faces on a mug's side, the ends of two arms) and Bridge takes
them out and joins their outlines with rows of quads: a handle, a strut, a tunnel through a
block. Each patch must be one piece with one outline. The faces of a patch don't need to be
flat or the same size.

Outlines with different numbers of edges are lofted: a square end to a round one, a stem's
end to a hull's. The rows between take the larger outline's points, and the row against the
smaller end fans its edges out to them with triangles, so the tube's sides stay quads.

Which point of one outline meets which of the other is worked out so the tube twists least;
Twist turns it further, one point at a time. Segments sets how many rows of quads. Curve bows
the tube out along the patches' facing, as a handle bows out from a mug: 0 is straight, 1 is
about a half circle, less than 0 reaches in (a tunnel). A tube thicker than its bend folds on
the inside, as a real one would: give it more Curve, or pick its ends further apart.

Writes the tube's faces as a group ('bridge'). UVs and primvars on the tube are blended from
the two patches' outlines, end to end.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]
Map = mesh_edit.Map


class BridgeError(ValueError):
    pass


def outline(topo, mask):
    """The one outline of the faces in `mask`, as the corners along it, wound like the faces.

    Raises:
        BridgeError: The faces are not one piece with one outline (or there are none).
    """
    corners = np.flatnonzero(mask[topo.corner_face])
    twin = topo.twin[corners]
    across = np.where(twin >= 0, mask[topo.corner_face[np.maximum(twin, 0)]], False)
    edge = corners[~across]
    if not len(edge):
        raise BridgeError("has no outline (a closed piece)")
    start = {}
    for c in edge.tolist():
        a = int(topo.indices[c])
        if a in start:
            raise BridgeError("is pinched: two outlines meet at a point")
        start[a] = c
    first = edge[0]
    loop = [int(first)]
    while True:
        b = int(topo.indices[topo.next_corner[loop[-1]]])
        c = start.get(b)
        if c is None:
            raise BridgeError("has an outline that doesn't close")
        if c == first:
            break
        loop.append(int(c))
        if len(loop) > len(edge):
            raise BridgeError("has an outline that doesn't close")
    if len(loop) != len(edge):
        raise BridgeError("is more than one piece, or has a hole")
    return np.asarray(loop, dtype=np.int64)


def _unit(v):
    length = float(np.linalg.norm(v))
    return v / length if length > 1e-12 else np.zeros(3)


def _turn(u, v):
    """The rotation that turns direction u onto v, the shortest way (a 3 x 3 matrix)."""
    axis = np.cross(u, v)
    sin, cos = float(np.linalg.norm(axis)), float(np.dot(u, v))
    if sin < 1e-12:
        if cos > 0:
            return np.eye(3)
        # Opposite: half a turn about any line across u.
        other = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        k = _unit(np.cross(u, other))
        return 2.0 * np.outer(k, k) - np.eye(3)
    k = axis / sin
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + sin * cross + (1.0 - cos) * cross @ cross


def _line(topo, points, mask_a, mask_b, pa, pb, curve):
    """The tube's middle line: (its centre at t, its direction at t), t the share of its length.

    A cubic Bezier from one end's middle to the other's. Curve sets how far its handles reach
    out along each end's facing, as a share of the distance between the ends (1: about a half
    circle; less than 0 reaches in, as a tunnel does). At 0 it is straight. With a reach, the
    tube leaves each end square on, so it never lies back along the faces beside it. Rows are
    spaced evenly along the line's length, not bunched where it turns.
    """
    ca, cb = points[pa].mean(axis=0), points[pb].mean(axis=0)
    normals = topo.face_normals(points, normalise=False)
    na, nb = _unit(normals[mask_a].sum(axis=0)), _unit(normals[mask_b].sum(axis=0))
    chord = cb - ca
    reach = curve * float(np.linalg.norm(chord)) * 2.0 / 3.0
    p0, p1, p2, p3 = ca, ca + reach * na, cb + reach * nb, cb

    def at(u):
        u = np.asarray(u, dtype=np.float64)[..., None]
        return (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * p3

    samples = np.linspace(0.0, 1.0, 257)
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(at(samples), axis=0), axis=1))])

    def param(t):
        return float(np.interp(t * run[-1], run, samples)) if run[-1] > 0 else t

    def middle(t):
        return at(param(t))

    def direction(t):
        u = param(t)
        slope = 3 * (1 - u) ** 2 * (p1 - p0) + 6 * (1 - u) * u * (p2 - p1) + 3 * u ** 2 * (p3 - p2)
        straight = _unit(chord) if np.linalg.norm(chord) > 1e-12 else na
        return _unit(slope) if np.linalg.norm(slope) > 1e-9 * max(float(np.linalg.norm(chord)), 1e-12) else straight

    return middle, direction


def _arc(ring):
    """Where each point of a closed outline sits along it, as a share of its length from point 0."""
    seg = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
    total = float(seg.sum())
    if total <= 1e-12:
        return np.arange(len(ring)) / len(ring)
    return np.concatenate([[0.0], np.cumsum(seg)[:-1]]) / total


def _on(params, at):
    """(i0, i1, f) for each share in `at`: the outline edge from point i0 to i1 it falls on, f along it."""
    n = len(params)
    ext = np.append(params, 1.0)
    i0 = np.clip(np.searchsorted(ext, at, side="right") - 1, 0, n - 1)
    f = np.clip((at - ext[i0]) / np.maximum(ext[i0 + 1] - ext[i0], 1e-12), 0.0, 1.0)
    return i0, (i0 + 1) % n, f


def _sample(ring, params, at):
    i0, i1, f = _on(params, at)
    return ring[i0] * (1.0 - f)[:, None] + ring[i1] * f[:, None]


def _strip(lo, hi, eps=1e-6):
    """Faces between two closed rows of points at shares `lo` and `hi` along them (both from 0).

    Walks both rows together: a quad where both rows step to the same share, else a triangle
    on the row whose next point comes first. Each face is a list of (row, point) with row 0
    for `lo` and 1 for `hi`, wound lo i -> lo i+1 -> hi j+1 -> hi j as the quads are.
    """
    nl, nh = len(lo), len(hi)
    i = j = 0
    faces = []
    while i < nl or j < nh:
        next_lo = lo[i + 1] if i + 1 < nl else 1.0
        next_hi = hi[j + 1] if j + 1 < nh else 1.0
        if i < nl and j < nh and abs(next_lo - next_hi) < eps:
            faces.append([(0, i), (0, (i + 1) % nl), (1, (j + 1) % nh), (1, j)])
            i, j = i + 1, j + 1
        elif j >= nh or (i < nl and next_lo < next_hi):
            faces.append([(0, i), (0, (i + 1) % nl), (1, j % nh)])
            i += 1
        else:
            faces.append([(0, i % nl), (1, (j + 1) % nh), (1, j)])
            j += 1
    return faces


def _loft(topo, points, mask_a, mask_b, loop_a, loop_b, segments, twist, curve):
    """The Edit joining two outlines with different numbers of edges (see the module docstring)."""
    idx = topo.indices
    pa = idx[loop_a]
    na, nb = len(loop_a), len(loop_b)
    # Which point of B meets A's first, B walked the other way round (its faces face the other
    # way): the one whose outline, by share of its length, lies closest to A's carried to B.
    _middle, direction = _line(topo, points, mask_a, mask_b, pa, idx[loop_b], curve)
    carried = (points[pa] - points[pa].mean(axis=0)) @ _turn(direction(0.0), direction(1.0)).T
    probe = np.arange(64) / 64.0
    a_probe = _sample(carried, _arc(points[pa]), probe)
    centre_b = points[idx[loop_b]].mean(axis=0)
    scores = []
    for start in range(nb):
        ring = points[idx[loop_b[(start - np.arange(nb)) % nb]]]
        scores.append(float(np.sum((a_probe - _sample(ring - centre_b, _arc(ring), probe)) ** 2)))
    start = (int(np.argmin(scores)) + int(twist)) % nb
    order_b = loop_b[(start - np.arange(nb)) % nb]
    pb = idx[order_b]

    s_a, s_b = _arc(points[pa]), _arc(points[pb])
    shares = s_b if nb > na else s_a  # the rows between take the larger outline's points
    n = len(shares)
    ia0, ia1, fa = _on(s_a, shares)
    ib0, ib1, fb = _on(s_b, shares)
    n_old = topo.n_points
    rows = [s_a] + [shares] * (segments - 1) + [s_b]
    ts = np.arange(segments + 1) / segments

    # Every row point, as old points and old corners with weights: an outline point is itself;
    # a point between is A's and B's outlines at its share, blended by how far along it is.
    def weights(r, k, ends_a, ends_b):
        if r == 0:
            return [ends_a[k]], [1.0]
        if r == segments:
            return [ends_b[k]], [1.0]
        t = ts[r]
        return ([ends_a[ia0[k]], ends_a[ia1[k]], ends_b[ib0[k]], ends_b[ib1[k]]],
                [(1 - t) * (1 - fa[k]), (1 - t) * fa[k], t * (1 - fb[k]), t * fb[k]])

    def point_id(r, k):
        if r == 0:
            return int(pa[k])
        if r == segments:
            return int(pb[k])
        return n_old + (r - 1) * n + k

    def place(pts):
        pts = np.asarray(pts, dtype=np.float64)
        if segments == 1:
            return pts
        a, b = pts[pa], pts[pb]
        middle, direction = _line(topo, pts, mask_a, mask_b, pa, pb, curve)
        start_dir, end_dir = direction(0.0), direction(1.0)
        ring_a = a[ia0] * (1 - fa)[:, None] + a[ia1] * fa[:, None] - a.mean(axis=0)
        ring_b = b[ib0] * (1 - fb)[:, None] + b[ib1] * fb[:, None] - b.mean(axis=0)
        out = [pts]
        for t in ts[1:-1]:
            here = direction(t)
            out.append(middle(t) + (1.0 - t) * ring_a @ _turn(start_dir, here).T + t * ring_b @ _turn(end_dir, here).T)
        return np.concatenate(out)

    keep = ~(mask_a | mask_b)
    kept_corners = np.flatnonzero(keep[topo.corner_face])
    counts, indices, corner_src, corner_w, src = [], [], [], [], []
    for r in range(segments):
        for face in _strip(rows[r], rows[r + 1]):
            counts.append(len(face))
            for side, k in face:
                rr = r + side
                indices.append(point_id(rr, k))
                cols, w = weights(rr, k, loop_a, order_b)
                corner_src.append(cols)
                corner_w.append(w)
            # The face's uniform values and groups come from A's face nearest its first point,
            # which is always on the lower row r.
            k = face[0][1]
            a_corner = loop_a[k] if r == 0 else loop_a[ia0[k] if fa[k] < 0.5 else ia1[k]]
            src.append(topo.corner_face[a_corner])
    n_kept, n_tube = int(keep.sum()), len(counts)
    new_points = [(r, k) for r in range(1, segments) for k in range(n)]
    point_sources, point_weights = [], []
    for r, k in new_points:
        cols, w = weights(r, k, pa, pb)
        point_sources.append(cols)
        point_weights.append(w)
    point_map = Map.stack([Map.take(np.arange(n_old)), Map.blend(point_sources, point_weights)])
    corner_map = Map.stack([Map.take(kept_corners), Map.blend(corner_src, corner_w)])
    edit = mesh_edit.Edit(
        counts=np.concatenate([topo.counts[keep], np.asarray(counts, dtype=np.int64)]),
        indices=np.concatenate([idx[kept_corners], np.asarray(indices, dtype=np.int64)]),
        points=place(points),
        point_map=point_map,
        corner_map=corner_map,
        face_src=np.concatenate([np.flatnonzero(keep), np.asarray(src, dtype=np.int64)]),
        groups={"bridge": mesh_edit.Group(mesh_edit.FACE, n_kept + np.arange(n_tube))},
        place=place,
        born=np.concatenate([np.zeros(n_kept, dtype=bool), np.ones(n_tube, dtype=bool)]),
    )
    return mesh_edit.drop_unused_points(edit)


def _match(offsets_a, offsets_b, twist):
    """The shift k so point i of outline A meets point (k - i) of outline B, least twisted."""
    n = len(offsets_a)
    scores = [float(np.sum((offsets_a - offsets_b[(k - np.arange(n)) % n]) ** 2)) for k in range(n)]
    return (int(np.argmin(scores)) + int(twist)) % n


def bridge(topo, points, mask_a, mask_b, segments=1, twist=0, curve=0.0):
    """The Edit joining the outlines of faces `mask_a` and `mask_b` with a tube.

    Raises:
        BridgeError: Why it can't: a patch is not one piece with one outline, or the two touch.
    """
    segments = max(int(segments), 1)
    if not mask_a.any() or not mask_b.any():
        raise BridgeError("pick faces for both ends")
    if (mask_a & mask_b).any():
        raise BridgeError("the two ends share faces")
    try:
        loop_a = outline(topo, mask_a)
    except BridgeError as exc:
        raise BridgeError(f"the first end {exc}") from None
    try:
        loop_b = outline(topo, mask_b)
    except BridgeError as exc:
        raise BridgeError(f"the second end {exc}") from None
    idx = topo.indices
    pa, pb = idx[loop_a], idx[loop_b]
    touch_a = np.zeros(topo.n_points, dtype=bool)
    touch_a[idx[mask_a[topo.corner_face]]] = True
    if touch_a[idx[mask_b[topo.corner_face]]].any():
        raise BridgeError("the two ends touch: leave a face between them")
    n = len(loop_a)
    if len(loop_b) != n:
        return _loft(topo, points, mask_a, mask_b, loop_a, loop_b, segments, twist, curve)

    # Matched with A's outline carried along the line to B, so a tube that bends round (a
    # handle) meets B the way it arrives, not the way A faced.
    _middle, direction = _line(topo, points, mask_a, mask_b, pa, pb, curve)
    carried = (points[pa] - points[pa].mean(axis=0)) @ _turn(direction(0.0), direction(1.0)).T
    k = _match(carried, points[pb] - points[pb].mean(axis=0), twist)
    meet = loop_b[(k - np.arange(n)) % n]  # the corner of B each corner of A meets
    pm = idx[meet]

    # The rings between: one new point per outline point, per row.
    n_old = topo.n_points
    ring = [pa] + [n_old + (r - 1) * n + np.arange(n) for r in range(1, segments)] + [pm]
    ts = np.arange(1, segments) / segments

    def place(pts):
        pts = np.asarray(pts, dtype=np.float64)
        if segments == 1:
            return pts
        a, b = pts[pa], pts[pm]
        middle, direction = _line(topo, pts, mask_a, mask_b, pa, pm, curve)
        start, end = direction(0.0), direction(1.0)
        rows = []
        for t in ts:
            # Each end's outline turned to face along the line here, then blended: a ring
            # stays across the tube where it bends, rather than lying flat along it.
            here = direction(t)
            ring_a = (a - a.mean(axis=0)) @ _turn(start, here).T
            ring_b = (b - b.mean(axis=0)) @ _turn(end, here).T
            rows.append(middle(t) + (1.0 - t) * ring_a + t * ring_b)
        return np.concatenate([pts] + rows)

    # Faces: everything but the two ends, then the tube's rows of quads.
    keep = ~(mask_a | mask_b)
    kept_corners = np.flatnonzero(keep[topo.corner_face])
    quads, corner_a, corner_b, corner_t, src = [], [], [], [], []
    nxt_a = loop_a[(np.arange(n) + 1) % n]
    nxt_m = meet[(np.arange(n) + 1) % n]
    for r in range(segments):
        t0, t1 = r / segments, (r + 1) / segments
        i, j = np.arange(n), (np.arange(n) + 1) % n
        quads.append(np.stack([ring[r][i], ring[r][j], ring[r + 1][j], ring[r + 1][i]], axis=1))
        # Each corner blended between the end corners it lies between, by how far along it is.
        corner_a.append(np.stack([loop_a, nxt_a, nxt_a, loop_a], axis=1))
        corner_b.append(np.stack([meet, nxt_m, nxt_m, meet], axis=1))
        corner_t.append(np.stack([np.full(n, t0), np.full(n, t0), np.full(n, t1), np.full(n, t1)], axis=1))
        src.append(topo.corner_face[loop_a])
    quads = np.concatenate(quads)
    n_kept, n_tube = int(keep.sum()), len(quads)
    point_src_a = np.concatenate([pa] * (segments - 1)) if segments > 1 else np.zeros(0, dtype=np.int64)
    point_src_b = np.concatenate([pm] * (segments - 1)) if segments > 1 else np.zeros(0, dtype=np.int64)
    point_t = np.repeat(ts, n)
    point_map = Map.stack([Map.take(np.arange(n_old)), Map.lerp(point_src_a, point_src_b, point_t)])
    corner_map = Map.stack([
        Map.take(kept_corners),
        Map.lerp(np.concatenate(corner_a).reshape(-1), np.concatenate(corner_b).reshape(-1),
                 np.concatenate(corner_t).reshape(-1)),
    ])
    edit = mesh_edit.Edit(
        counts=np.concatenate([topo.counts[keep], np.full(n_tube, 4, dtype=np.int64)]),
        indices=np.concatenate([idx[kept_corners], quads.reshape(-1)]),
        points=place(points),
        point_map=point_map,
        corner_map=corner_map,
        face_src=np.concatenate([np.flatnonzero(keep), np.concatenate(src)]),
        groups={"bridge": mesh_edit.Group(mesh_edit.FACE, n_kept + np.arange(n_tube))},
        place=place,
        born=np.concatenate([np.zeros(n_kept, dtype=bool), np.ones(n_tube, dtype=bool)]),
    )
    return mesh_edit.drop_unused_points(edit)


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    name = mesh_edit.valid_group_name(node.get_param("bridge_group").value) or "bridge"
    notes = []
    for mesh in meshes:
        try:
            mask_a = mesh_edit.resolve(node.get_param("group_a").value, mesh, mesh_edit.FACE, empty_is_all=False)
            mask_b = mesh_edit.resolve(node.get_param("group_b").value, mesh, mesh_edit.FACE, empty_is_all=False)
            edit = bridge(mesh.topo, mesh.points, mask_a, mask_b, int(node.get_param("segments").value),
                          int(node.get_param("twist").value), float(node.get_param("curve").value))
        except (mesh_edit.SelectionError, BridgeError) as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        edit.groups = {name: edit.groups["bridge"]}
        mesh_edit.author_edit(stage, mesh, edit)  # puts any colour under a pick highlight back, carried
        tube = edit.groups[name].indices
        tris = int(np.count_nonzero(edit.counts[tube] == 3))
        notes.append(f"bridged with {len(tube)} faces" + (f", {tris} of them triangles (lofted)" if tris else ""))
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Bridge")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group_a", "First End", default_value="", flags=_LABELED,
                       tooltip="The faces at one end: a group or selection text ('faces 4')."),
        chunk.LineEdit("group_b", "Second End", default_value="", flags=_LABELED,
                       tooltip="The faces at the other end. An outline with a different number of\n"
                               "edges is lofted: triangles fan the smaller end out to the larger."),
        chunk.Slider("segments", "Segments", default_value=4, min_value=1, max_value=32, is_int=True, flags=_LABELED,
                     tooltip="Rows of quads along the tube."),
        chunk.Slider("curve", "Curve", default_value=0.0, min_value=-2.0, max_value=2.0, flags=_LABELED,
                     tooltip="Bow the tube out along the ends' facing, as a mug's handle bows out.\n"
                             "0 is straight, 1 about a half circle, below 0 reaches in.\n"
                             "Needs two Segments or more."),
        chunk.Slider("twist", "Twist", default_value=0, min_value=-16, max_value=16, is_int=True, flags=_LABELED,
                     tooltip="Turn one end against the other, one point at a time."),
        chunk.LineEdit("bridge_group", "Bridge Group", default_value="bridge", flags=_LABELED,
                       tooltip="The group the tube's faces are written to."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="link",
        requirements=["numpy>=2,<3"],
        description="""
        Bridges two patches of faces with a tube of quads: a handle, a strut, a tunnel.

        The two patches are taken out and their outlines joined. Each must be one piece with
        one outline. Outlines with different numbers of edges are lofted (a square end to a
        round one): triangles fan the smaller end out to the larger.
          - First End, Second End: the faces at each end (groups or 'faces 4').
          - Segments: rows of quads along the tube.
          - Curve: bow it out along the ends' facing, as a handle bows from a mug
            (0 straight, 1 about a half circle, below 0 reaches in).
          - Twist: turn one end against the other, a point at a time.
        The tube's faces go to Bridge Group ('bridge'); UVs and primvars are blended from
        the two outlines.
        """,
    )
