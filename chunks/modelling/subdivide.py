"""Subdivide chunk: splits faces into smaller quads, keeping the shape or smoothing it.

Each face becomes one quad per corner, meeting at the face's centre and the middles of its
edges (linear subdivision: flat faces stay flat, corners stay sharp). For what needs points
across a face rather than only at its corners: a per-point field such as Edge Field or Noise
Field, a Scatter Points density read from one, a deform that bends a long face.

Smooth moves the points to Catmull-Clark's places instead, so the mesh rounds off as USD
draws a catmullClark mesh, but as real points: the chunks below (a scatter, a field, a
Boolean) see the smooth surface, not the coarse one.

A Group subdivides only those faces; the faces next to it take the new edge middles into
their outline, so no crack opens between them, and with Smooth the points they touch stay
put. UVs, primvars and groups follow.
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

MAX_FACES = 2_000_000  # past this a level is refused: four times as many faces each time


def _face_corners(topo, faces):
    """Every corner of each face in `faces`: (which entry of `faces`, corner id), flattened."""
    faces = np.asarray(faces, dtype=np.int64)
    sizes = topo.counts[faces]
    which = np.repeat(np.arange(len(faces)), sizes)
    first = np.cumsum(sizes) - sizes
    corners = np.repeat(topo.start[faces], sizes) + np.arange(int(sizes.sum())) - np.repeat(first, sizes)
    return which, corners


def _smooth_weights(topo, mask, mid_of, edge_ids):
    """Catmull-Clark: where the old points and the edge middles go, as lists of (rows, cols, weights).

    Only where every face round is split. A point touching a face left whole, or a corner of
    an open border, stays where it is, and an edge of a face left whole keeps its middle, so
    those faces keep their shape and no crack opens. An open border keeps its outline.
    """
    idx, n_points, edges = topo.indices, topo.n_points, topo.edges
    corner_face, corner_edge = topo.corner_face, topo.corner_edge
    valence = np.bincount(edges.reshape(-1), minlength=n_points)
    by_whole_face = np.zeros(n_points, dtype=bool)
    by_whole_face[idx[~mask[corner_face]]] = True
    border_edge = topo.edge_face_count != 2
    border_edges_at = np.bincount(edges[border_edge].reshape(-1), minlength=n_points)
    inside = (valence >= 3) & ~by_whole_face & (border_edges_at == 0)
    on_border = (border_edges_at == 2) & ~by_whole_face
    n = valence.astype(np.float64)

    stay = np.flatnonzero(~inside & ~on_border)
    rows, cols, weights = [stay], [stay], [np.ones(len(stay))]
    # Inside: (n - 2) / n of itself, and 1 / n^2 of each neighbour and of each face's centre.
    v = np.flatnonzero(inside)
    rows.append(v), cols.append(v), weights.append((n[v] - 2.0) / n[v])
    for a, b in ((0, 1), (1, 0)):
        at = inside[edges[:, a]]
        rows.append(edges[at, a]), cols.append(edges[at, b]), weights.append(1.0 / n[edges[at, a]] ** 2)
    at_point = np.flatnonzero(inside[idx])  # one corner per face round each such point
    which, corners = _face_corners(topo, corner_face[at_point])
    owner = idx[at_point][which]
    rows.append(owner), cols.append(idx[corners])
    weights.append(1.0 / (n[owner] ** 2 * topo.counts[corner_face[at_point]][which]))
    # On an open border: 3/4 of itself and 1/8 of each neighbour along the border.
    r = np.flatnonzero(on_border)
    rows.append(r), cols.append(r), weights.append(np.full(len(r), 0.75))
    for a, b in ((0, 1), (1, 0)):
        at = border_edge & on_border[edges[:, a]]
        rows.append(edges[at, a]), cols.append(edges[at, b]), weights.append(np.full(int(at.sum()), 0.125))

    # Edge middles: between two split faces, a quarter of each end and of each face's centre.
    split_faces_on = np.bincount(corner_edge[mask[corner_face]], minlength=len(edges))
    smooth_edge = np.zeros(len(edges), dtype=bool)
    smooth_edge[edge_ids] = (split_faces_on[edge_ids] == 2) & ~border_edge[edge_ids]
    for e, w in ((np.flatnonzero(smooth_edge), 0.25), (edge_ids[~smooth_edge[edge_ids]], 0.5)):
        rows += [mid_of[e], mid_of[e]]
        cols += [edges[e, 0], edges[e, 1]]
        weights += [np.full(len(e), w), np.full(len(e), w)]
    halves = np.flatnonzero(smooth_edge[corner_edge])  # each such edge's two half-edges, one per face
    which, corners = _face_corners(topo, corner_face[halves])
    rows.append(mid_of[corner_edge[halves]][which]), cols.append(idx[corners])
    weights.append(0.25 / topo.counts[corner_face[halves]][which])
    return rows, cols, weights


def subdivide_once(topo, points, mask, smooth=False):
    """An Edit splitting the faces in `mask` (bool per face) once.

    New points: the old ones, then one per edge of a split face, then one per split face's
    centre. A split face of n corners becomes n quads; a face beside it keeps its outline
    with the edge middles it shares put in. With `smooth`, the old points and the edge
    middles move to where Catmull-Clark puts them.
    """
    mask = np.asarray(mask, dtype=bool)
    n_points, idx = topo.n_points, topo.indices
    corner_edge, corner_face = topo.corner_edge, topo.corner_face
    nxt, prv = topo.next_corner, topo.prev_corner
    in_split = mask[corner_face]
    split_edges = np.zeros(len(topo.edges), dtype=bool)
    split_edges[corner_edge[in_split]] = True
    edge_ids = np.flatnonzero(split_edges)
    mid_of = np.full(len(topo.edges), -1, dtype=np.int64)
    mid_of[edge_ids] = n_points + np.arange(len(edge_ids))
    faces = np.flatnonzero(mask)
    centre_of = np.full(topo.n_faces, -1, dtype=np.int64)
    centre_of[faces] = n_points + len(edge_ids) + np.arange(len(faces))

    # Points: the old ones (moved, when smooth), the edge middles, the face centres.
    if smooth:
        rows, cols, weights = _smooth_weights(topo, mask, mid_of, edge_ids)
    else:
        ends, mids = topo.edges[edge_ids], mid_of[edge_ids]
        rows = [np.arange(n_points), mids, mids]
        cols = [np.arange(n_points), ends[:, 0], ends[:, 1]]
        weights = [np.ones(n_points), np.full(len(mids), 0.5), np.full(len(mids), 0.5)]
    which, corners = _face_corners(topo, faces)
    rows.append(centre_of[faces][which]), cols.append(idx[corners])
    weights.append(1.0 / topo.counts[faces][which])
    point_map = Map(n_points + len(edge_ids) + len(faces), np.concatenate(rows), np.concatenate(cols),
                    np.concatenate(weights))

    # Faces in the old faces' order, a split face's quads (one per corner) in its place: each
    # new face is keyed by the old corner it starts from.
    split_corners = np.flatnonzero(in_split)
    whole = np.flatnonzero(~mask)
    whole_corners = np.flatnonzero(~in_split)
    has_mid = mid_of[corner_edge[whole_corners]] >= 0
    gained = np.bincount(corner_face[whole_corners], weights=has_mid, minlength=topo.n_faces).astype(np.int64)
    sizes = np.concatenate([np.full(len(split_corners), 4, dtype=np.int64), topo.counts[whole] + gained[whole]])
    order = np.argsort(np.concatenate([split_corners, topo.start[whole]]), kind="stable")
    first = np.zeros(len(order), dtype=np.int64)
    first[order[1:]] = np.cumsum(sizes[order])[:-1]  # where each new face's corners start
    indices = np.empty(int(sizes.sum()), dtype=np.int64)

    # A split face's quad per corner: the corner, the middle after it, the centre, the middle before.
    q, c = first[: len(split_corners)], split_corners
    indices[q] = idx[c]
    indices[q + 1] = mid_of[corner_edge[c]]
    indices[q + 2] = centre_of[corner_face[c]]
    indices[q + 3] = mid_of[corner_edge[prv[c]]]
    half, one = np.full(len(c), 0.5), np.ones(len(c))
    which, corners = _face_corners(topo, corner_face[c])
    c_rows = [q, q + 1, q + 1, q[which] + 2, q + 3, q + 3]
    c_cols = [c, c, nxt[c], corners, prv[c], c]
    c_weights = [one, half, half, 1.0 / topo.counts[corner_face[c]][which], half, half]

    # A face left whole: each corner, then the middle of the edge after it if that edge was split.
    c = whole_corners
    slots = 1 + has_mid.astype(np.int64)
    before = np.cumsum(slots) - slots
    face_first = np.searchsorted(c, topo.start[corner_face[c]])
    slot = first[len(split_corners) + np.searchsorted(whole, corner_face[c])] + before - before[face_first]
    indices[slot] = idx[c]
    m = np.flatnonzero(has_mid)
    indices[slot[m] + 1] = mid_of[corner_edge[c[m]]]
    c_rows += [slot, slot[m] + 1, slot[m] + 1]
    c_cols += [c, c[m], nxt[c[m]]]
    c_weights += [np.ones(len(c)), np.full(len(m), 0.5), np.full(len(m), 0.5)]

    return mesh_edit.Edit(
        counts=sizes[order],
        indices=indices,
        points=point_map.apply(points),
        point_map=point_map,
        corner_map=Map(len(indices), np.concatenate(c_rows), np.concatenate(c_cols), np.concatenate(c_weights)),
        face_src=np.concatenate([corner_face[split_corners], whole])[order],
    )


def subdivide(mesh, mask, levels, smooth=False):
    """The Edit for `levels` rounds on the faces in `mask`, or a problem string."""
    edit = None
    topo, points, current = mesh.topo, mesh.points, mask
    for _ in range(levels):
        corners_split = int(topo.counts[current].sum())
        if topo.n_faces - int(current.sum()) + corners_split > MAX_FACES:
            return f"too many faces: {levels} levels would pass {MAX_FACES:,}"
        step = subdivide_once(topo, points, current, smooth)
        edit = step if edit is None else mesh_edit.chain(edit, step)
        current = current[step.face_src]
        topo, points = step.topo, step.points
    return edit


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    levels = max(0, int(node.get_param("levels").value))
    smooth = bool(node.get_param("smooth").value)
    notes = []
    for mesh in meshes:
        try:
            mask = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.FACE, empty_is_all=True)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not levels or not mask.any():
            notes.append(mesh_edit.warn(node, mesh, "nothing to subdivide"))
            continue
        edit = subdivide(mesh, mask, levels, smooth)
        if isinstance(edit, str):
            notes.append(edit)
            continue
        mesh_edit.author_edit(stage, mesh, edit)  # puts any colour under a pick highlight back, split too
        notes.append(f"{mesh.topo.n_faces} -> {len(edit.counts)} faces")
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Subdivide")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="The faces to split: a group or selection text. Empty: every face."),
        chunk.Slider("levels", "Levels", default_value=1, min_value=0, max_value=4, is_int=True, flags=_LABELED,
                     tooltip="How many times to split. Each level makes four quads of a quad."),
        chunk.Checkbox("smooth", "Smooth", default_value=False,
                       tooltip="Round the mesh off (Catmull-Clark) instead of keeping its shape.\n"
                               "Bevel the edges first to keep them crisper."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="grid",
        requirements=["numpy>=2,<3"],
        description="""
        Splits faces into smaller quads, keeping the shape or smoothing it (Catmull-Clark).

        Each face becomes one quad per corner, meeting at its centre and edge middles
        (flat faces stay flat, corners stay sharp). Use it before a per-point field
        (Edge Field, Noise Field) or a Scatter Points density, which need points across
        a face, or before a Deform that should bend a long face.
          - Group: only these faces; the faces beside them take the new points in, so
            no crack opens. Empty: every face.
          - Levels: how many times; each level makes four quads of a quad.
          - Smooth: round the mesh off instead, as real points the chunks below see
            (a scatter sits on the smooth surface). Bevel first to keep edges crisper.
        UVs, primvars and groups follow the split.
        """,
    )
