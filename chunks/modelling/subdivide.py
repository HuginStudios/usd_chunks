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

Method picks who subdivides. Renderer (what a new Subdivide uses) leaves the cage as it is and
marks it catmullClark (bilinear without Smooth): the renderer refines it with OpenSubdiv as it
draws, creases included, at the viewer's complexity (usdview's Display > Complexity, usdrecord's
--complexity: High is 2 levels, Very High 3), and Levels is only the level it is meant for.
Nothing is cooked, so it costs nothing, but the chunks below see the cage: a Scatter, a field or a
Boolean that must sit on the smooth surface wants Bake, which moves the points here. A Group
always bakes: a renderer subdivides the whole mesh or none of it.

Creased edges (the mesh's creaseIndices, as Edit Mesh's Crease writes them) stay sharp under
Smooth, by OpenSubdiv's semi-sharp rules: an edge of sharpness 1 or more keeps its line, a point
on two creased edges slides only along them and one on three or more stays put; a sharpness
between 0 and 1 blends with the smooth places. Each level uses up 1 of the sharpness, so 2 stays
crisp through 2 levels and rounds a little at the third, and the result carries what is left.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import UsdGeom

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


def _blend(rows, cols, weights, n_new, t, crease_rows, crease_cols, crease_weights):
    """Smooth weights blended toward crease weights by t per new point (0: smooth, 1: crease)."""
    rows, cols, weights = np.concatenate(rows), np.concatenate(cols), np.concatenate(weights)
    weights = weights * (1.0 - t[rows])
    keep = weights != 0.0
    rows, cols, weights = [rows[keep]], [cols[keep]], [weights[keep]]
    for r, c, w in zip(crease_rows, crease_cols, crease_weights):
        rows.append(r), cols.append(c), weights.append(w * t[r])
    return rows, cols, weights


def _crease_weights(topo, inside, sharp, mid_of, smooth_edge, n_new):
    """Where creases pull the new points: per new point a blend (0 smooth, 1 crease) and the
    crease rule's rows. Points on a border keep their own rule and are left alone."""
    edges, n_points = topo.edges, topo.n_points
    t = np.zeros(n_new)
    rows, cols, weights = [], [], []
    creased = sharp > 0
    # Edge middles of a creased edge: the plain middle, by its sharpness.
    e = np.flatnonzero(creased & smooth_edge)
    t[mid_of[e]] = np.minimum(sharp[e], 1.0)
    rows += [mid_of[e], mid_of[e]]
    cols += [edges[e, 0], edges[e, 1]]
    weights += [np.full(len(e), 0.5), np.full(len(e), 0.5)]
    # Points: on two creased edges the crease rule, on three or more a corner, by their average sharpness.
    ends = edges[creased].reshape(-1)
    count = np.bincount(ends, minlength=n_points)
    total = np.bincount(ends, weights=np.repeat(sharp[creased], 2), minlength=n_points)
    avg = np.where(count > 0, total / np.maximum(count, 1), 0.0)
    crease_pt = inside & (count == 2)
    corner = inside & (count >= 3)
    v = np.flatnonzero(crease_pt | corner)
    t[v] = np.minimum(avg[v], 1.0)
    rows.append(v), cols.append(v), weights.append(np.where(corner[v], 1.0, 0.75))
    for a, b in ((0, 1), (1, 0)):
        at = creased & crease_pt[edges[:, a]]
        rows.append(edges[at, a]), cols.append(edges[at, b]), weights.append(np.full(int(at.sum()), 0.125))
    return t, rows, cols, weights


def _smooth_weights(topo, mask, mid_of, edge_ids, sharp=None, n_new=0):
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
    if sharp is not None and (sharp > 0).any():
        t, c_rows, c_cols, c_weights = _crease_weights(topo, inside, sharp, mid_of, smooth_edge, n_new)
        return _blend(rows, cols, weights, n_new, t, c_rows, c_cols, c_weights)
    return rows, cols, weights


def subdivide_once(topo, points, mask, smooth=False, sharp=None):
    """An Edit splitting the faces in `mask` (bool per face) once.

    New points: the old ones, then one per edge of a split face, then one per split face's
    centre. A split face of n corners becomes n quads; a face beside it keeps its outline
    with the edge middles it shares put in. With `smooth`, the old points and the edge
    middles move to where Catmull-Clark puts them, held along creased edges (`sharp`: each
    edge's sharpness, or None); the edit's creases are the halves of each, 1 less sharp.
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
    n_new = n_points + len(edge_ids) + len(faces)
    if smooth:
        rows, cols, weights = _smooth_weights(topo, mask, mid_of, edge_ids, sharp, n_new)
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

    edit = mesh_edit.Edit(
        counts=sizes[order],
        indices=indices,
        points=point_map.apply(points),
        point_map=point_map,
        corner_map=Map(len(indices), np.concatenate(c_rows), np.concatenate(c_cols), np.concatenate(c_weights)),
        face_src=np.concatenate([corner_face[split_corners], whole])[order],
    )
    if sharp is not None:
        edit.creases = _child_creases(topo, sharp, mid_of, edit.topo, 1.0 if smooth else 0.0)
    return edit


def _child_creases(topo, sharp, mid_of, topo_new, used):
    """Each new edge's sharpness: a creased edge's two halves (or the edge itself, when it was
    not split) take its sharpness less `used`; every other edge is smooth."""
    out = np.zeros(len(topo_new.edges))
    e = np.flatnonzero(sharp > 0)
    left = np.maximum(sharp[e] - used, 0.0)
    split = mid_of[e] >= 0
    ends = topo.edges[e]
    for pairs, values in (
        (np.stack([ends[split, 0], mid_of[e[split]]], axis=1), left[split]),
        (np.stack([mid_of[e[split]], ends[split, 1]], axis=1), left[split]),
        (ends[~split], left[~split]),
    ):
        keys = topo_new.edge_keys(pairs)
        ok = keys >= 0
        np.maximum.at(out, keys[ok], values[ok])
    return out


def subdivide(mesh, mask, levels, smooth=False):
    """The Edit for `levels` rounds on the faces in `mask`, or a problem string."""
    edit = None
    topo, points, current = mesh.topo, mesh.points, mask
    sharp = getattr(mesh, "creases", None)
    for _ in range(levels):
        corners_split = int(topo.counts[current].sum())
        if topo.n_faces - int(current.sum()) + corners_split > MAX_FACES:
            return f"too many faces: {levels} levels would pass {MAX_FACES:,}"
        step = subdivide_once(topo, points, current, smooth, sharp)
        edit = step if edit is None else mesh_edit.chain(edit, step)
        sharp = step.creases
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
    method = node.get_param("method").value if node.get_param("method") is not None else "Bake"
    group = (node.get_param("group").value or "").strip()
    notes = []
    for mesh in meshes:
        if method == "Renderer" and not group:
            notes.append(_leave_to_renderer(stage, mesh, levels, smooth))
            continue
        try:
            mask = mesh_edit.resolve(group, mesh, mesh_edit.FACE, empty_is_all=True)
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
        notes.append(f"{mesh.topo.n_faces} -> {len(edit.counts)} faces"
                     + (" (baked: a Group can't be left to the renderer)" if method == "Renderer" else ""))
    readout.value = "; ".join(notes)


def _leave_to_renderer(stage, mesh, levels, smooth):
    """Mark the mesh for the renderer to subdivide (OpenSubdiv, as it draws); the readout's note.

    Only the scheme is written: the points, faces and creases are the cage's own, so nothing
    is carried and the cook is instant."""
    scheme = (UsdGeom.Tokens.catmullClark if smooth else UsdGeom.Tokens.bilinear) if levels else UsdGeom.Tokens.none
    UsdGeom.Mesh.Define(stage, mesh.prim.GetPath()).CreateSubdivisionSchemeAttr().Set(scheme)
    if not levels:
        return "levels 0: drawn as the cage"
    viewer = {1: "Medium", 2: "High"}.get(levels, "Very High")
    return (f"{mesh.topo.n_faces} faces, {scheme}: the renderer subdivides it (OpenSubdiv) as it draws, "
            f"{levels} level{'' if levels == 1 else 's'} at {viewer} complexity")


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED
METHODS = ["Renderer", "Bake"]


def main():
    chunk_api = chunk.Chunk("Subdivide")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="The faces to split: a group or selection text. Empty: every face."),
        chunk.Slider("levels", "Levels", default_value=1, min_value=0, max_value=4, is_int=True, flags=_LABELED,
                     tooltip="How many times to split. Each level makes four quads of a quad."),
        chunk.Menu("method", "Method", menu_items=METHODS, default_value="Bake", flags=_LABELED,
                   tooltip="Renderer: mark the mesh catmullClark and let the renderer subdivide it with\n"
                           "OpenSubdiv as it draws (instant; the chunks below see the cage).\n"
                           "Bake: move the points here, for a Scatter, field or Boolean on the smooth surface."),
        chunk.Checkbox("smooth", "Smooth", default_value=False,
                       tooltip="Round the mesh off (Catmull-Clark) instead of keeping its shape.\n"
                               "Bevel the edges first to keep them crisper."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        waits_for_wiring=True,
        # New ones leave it to the renderer; a saved one keeps baking, as it was made to.
        new_values={"method": "Renderer"},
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
