"""Loop Cut chunk: adds edge loops round a ring of quads, across a picked edge.

Click an edge with the brush (B), or type it ('edges 3/7'), or say which way it runs: Along X,
Y or Z cuts across every ring of edges that run along that axis of the mesh (within 10 degrees,
at rest), so a script needs no point numbers - 'support loops near the front and back faces' is
Along Z with an Offset, Mirrored. Each ring is then measured from its end at the lower
coordinate on that axis. From the edge the chunk walks
across each four-sided face to the edge opposite, both ways, until the ring closes or meets a
face that isn't a quad or the border. Every face on the ring is split by Cuts new edges,
evenly spaced, or with one cut, at Position along the picked edge (from its lower-numbered
point; Flip measures from the other). Offset places them by distance instead: Cuts loops,
Offset apart, the same distance along every edge of the ring however long it is (a panel
line, a support loop). Mirrored puts the same loops in from the far end as well. The faces
where the ring stops get the new points too, so nothing cracks.

Slice cuts the whole mesh with flat slices across the Along axis instead, through every face
it crosses: triangles and n-gons as well as quads, so a Profile Solid (whose caps are
triangles, with no ring of quads across them) is sliced for a Bend or a Twist. The slices are
spread over the mesh's extent on that axis, by Cuts (evenly), Position (one), or Offset and
Mirrored, measured from its low end (Flip: from its high end). Along with no ring of quads
across it slices too, and says so.

At places slices at exact coordinates on the Along axis instead, in the mesh's own units
('0.292 0.305'): one slice through every face at each, however many loops the mesh already
has. A second Loop Cut by Position or Offset cuts every stretch between the loops already
there (two loops become six); At puts each loop where it is asked for.

Writes the new edges as an edge group ('loop_edges') for the chunks below. UVs and
primvars carry across; an animated mesh is cut the same on every frame.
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

_PICKS: dict = {}

AXES = ["Any", "X", "Y", "Z"]
#: How far off the axis an edge may run and still count as along it.
ALONG_DEGREES = 10.0


def edges_along(topo, points, axis):
    """Which edges run along `axis` ('X', 'Y' or 'Z'), within ALONG_DEGREES, measured on `points` (the rest
    shape); None for 'Any'. The same test as Bevel's Along."""
    if axis not in ("X", "Y", "Z"):
        return None
    pts = np.asarray(points, dtype=np.float64)
    d = pts[topo.edges[:, 1]] - pts[topo.edges[:, 0]]
    length = np.linalg.norm(d, axis=1)
    return np.abs(d[:, "XYZ".index(axis)]) >= np.cos(np.radians(ALONG_DEGREES)) * np.maximum(length, 1e-30)


def ring(topo, edge):
    """The quads across `edge`, as [(face, entering half-edge, flipped)], both ways from it."""
    starts = np.flatnonzero(topo.corner_edge == edge)
    if not len(starts):
        return []
    seen = set()

    def walk(h, flipped):
        out = []
        while h >= 0:
            f = int(topo.corner_face[h])
            if topo.counts[f] != 4 or f in seen:
                break
            seen.add(f)
            out.append((f, int(h), flipped))
            h = int(topo.twin[topo.next_corner[topo.next_corner[h]]])
        return out

    # Start on the half-edge leaving the edge's lower-numbered point, so Position is measured
    # from that point; a border edge may only have the other one.
    low = topo.edges[edge, 0]
    h0 = int(next((c for c in starts if topo.indices[c] == low), starts[0]))
    flipped = bool(topo.indices[h0] != low)
    forward = walk(h0, flipped)
    back = walk(int(topo.twin[h0]), not flipped) if topo.twin[h0] >= 0 else []
    return back[::-1] + forward


def _stopped(topo, quads):
    """How many faces that aren't quads end a ring of `quads`: the faces across its two end edges."""
    on_ring = {f for f, _h, _flipped in quads}
    stops = set()
    for _f, h, _flipped in quads:
        for half in (h, int(topo.next_corner[topo.next_corner[h]])):
            across = int(topo.twin[half])
            if across >= 0:
                g = int(topo.corner_face[across])
                if g not in on_ring and topo.counts[g] != 4:
                    stops.add(g)
    return len(stops)


def _positions(cuts, position, offset=0.0, mirrored=False, length=1.0):
    """Where the cuts go along one edge of the ring, as shares of it from the start side.

    By Position (one cut) or evenly spaced; or, with an Offset, Cuts loops that far apart
    along this edge, as far as it is long. On an edge too short for them they close up,
    evenly spaced, in their order. Mirrored adds the same from the far end.
    """
    cuts = max(int(cuts), 1)
    share = cuts * 2 + 1 if mirrored else cuts + 1  # the spacing they close up to
    if offset > 0:
        ts = [min(k * offset / max(length, 1e-12), k / share) for k in range(1, cuts + 1)]
    elif cuts == 1:
        ts = [min(float(position), 0.5) if mirrored else float(position)]
    else:
        ts = [k / share for k in range(1, cuts + 1)]
    if mirrored:
        ts = ts + [1.0 - t for t in ts if 1.0 - t > t + 1e-9]
    return ts


def loop_cut(mesh, edges, cuts, position, offset=0.0, mirrored=False, flip=False, axis=None, report=None):
    """The Edit that cuts loops across each of `edges` (ids), or None. Returns (edit, new edge pairs).

    With `axis` (0, 1 or 2), each ring is measured from its starting edge's end at the lower
    coordinate on that axis, not from its lower-numbered point: the same side whatever the
    point numbers are. `report`, a dict, gets "stopped": how many faces that aren't quads
    stopped a ring (a Profile Solid's triangle caps), where Slice would have cut on.
    """
    topo = mesh.topo
    edge_cuts = mesh_edit.EdgeCuts(topo, mesh.rest)
    lengths = np.linalg.norm(mesh.rest[topo.edges[:, 1]] - mesh.rest[topo.edges[:, 0]], axis=1)
    quads = []
    done = set()
    for edge in edges:
        if edge in done:
            continue
        ring_flip = flip
        if axis is not None:
            a, b = topo.edges[edge]
            ring_flip = flip != bool(mesh.rest[a][axis] > mesh.rest[b][axis])
        for f, h, flipped in ring(topo, edge):
            if f in {q[0] for q in quads}:
                continue
            quads.append((f, h, flipped))
            o = int(topo.next_corner[topo.next_corner[h]])
            done.update((int(topo.corner_edge[h]), int(topo.corner_edge[o])))
            # Measured from the same side all round the ring: the entering edge's start, and
            # the far edge's end (the point across the face from it). Each edge by its own
            # length, so an Offset is the same distance on every one.
            halves = ((h, int(topo.indices[h])), (o, int(topo.indices[topo.next_corner[o]])))
            shares = [_positions(cuts, position, offset, mirrored, lengths[topo.corner_edge[half]])
                      for half, _a in halves]
            for k in range(len(shares[0])):
                for (half, a_side), ts in zip(halves, shares):
                    e = int(topo.corner_edge[half])
                    t = 1.0 - ts[k] if flipped != ring_flip else ts[k]
                    edge_cuts.add(e, t if a_side == topo.edges[e, 0] else 1.0 - t)
    if report is not None:
        report["stopped"] = _stopped(topo, quads)
    if not quads:
        return None
    shaped, pairs = {}, []
    for f, h, _flipped in quads:
        loop = edge_cuts.loop(f)
        corner_at = {entry[1]: i for i, entry in enumerate(loop) if entry[3] == 0.0 and entry[1] == entry[2]}
        c0 = h
        c1 = int(topo.next_corner[c0])
        c2 = int(topo.next_corner[c1])
        c3 = int(topo.next_corner[c2])
        i0, i1, i2, i3 = (corner_at[c] for c in (c0, c1, c2, c3))
        n = len(loop)

        def run(i, j):
            return [loop[k % n] for k in range(i, j + (n if j < i else 0) + 1)]

        side_a = run(i0, i1)
        side_b = run(i2, i3)[::-1]
        if len(side_a) != len(side_b):
            continue
        side1 = run(i1, i2)[1:-1]
        side0 = run(i3, i0)[1:-1]
        last = len(side_a) - 2
        polys = []
        for i in range(len(side_a) - 1):
            poly = [side_a[i], side_a[i + 1]] + (side1 if i == last else []) + [side_b[i + 1], side_b[i]]
            poly += side0 if i == 0 else []
            polys.append(poly)
            if i > 0:
                pairs.append((side_a[i][0], side_b[i][0]))
        shaped[f] = polys
    edit = edge_cuts.edit(shaped)
    edit.points = edit.place(mesh.points)
    return edit, pairs


def slice_cut(mesh, axis, cuts, position, offset=0.0, mirrored=False, flip=False, at=None):
    """The Edit that slices the whole mesh across `axis` (0, 1 or 2), or None. Returns (edit, new edge pairs).

    Flat slices at right angles to the axis, placed over the mesh's extent on it (at rest) as
    Loop Cut places loops along an edge: `cuts` evenly, one at `position`, or `offset` apart,
    `mirrored` from the far end too, from the low end (or with `flip` the high end). Each
    edge a slice crosses gets a point there, and each face whose outline a slice crosses
    twice is split in two along it: triangles, quads and convex n-gons alike. A face the
    slice crosses more often (a concave one) only gets the points, so nothing cracks.
    `at`, coordinates on the axis, places the slices there instead of by `cuts`.
    """
    topo = mesh.topo
    coord = np.asarray(mesh.rest, dtype=np.float64)[:, axis]
    lo, hi = float(coord.min()), float(coord.max())
    span = hi - lo
    if span <= 0:
        return None
    eps = 1e-7 * span
    if at is not None:
        planes = sorted({round(float(c), 12) for c in at})
    else:
        shares = _positions(cuts, position, offset, mirrored, span)
        planes = sorted({round((hi - t * span) if flip else (lo + t * span), 12) for t in shares})
    planes = [c for c in planes if lo + eps < c < hi - eps]
    if not planes:
        return None
    edge_cuts = mesh_edit.EdgeCuts(topo, mesh.rest)
    c0, c1 = coord[topo.edges[:, 0]], coord[topo.edges[:, 1]]
    low, high = np.minimum(c0, c1), np.maximum(c0, c1)
    for c in planes:
        for e in np.flatnonzero((low < c - eps) & (high > c + eps)).tolist():
            edge_cuts.add(e, (c - c0[e]) / (c1[e] - c0[e]))
    if not edge_cuts.src:
        return None
    at = np.concatenate([coord, edge_cuts.new_point_positions(np.asarray(mesh.rest, dtype=np.float64))[:, axis]])
    pairs = []

    def split(piece, c):
        on = [i for i, entry in enumerate(piece) if abs(at[entry[0]] - c) <= eps]
        n = len(piece)
        if len(on) != 2:
            return [piece]
        i, j = on
        if j - i == 1 or (i == 0 and j == n - 1):
            return [piece]  # the slice runs along an edge the face already has
        side = [at[entry[0]] - c for entry in piece]
        if not (min(side) < -eps and max(side) > eps):
            return [piece]
        pairs.append((piece[i][0], piece[j][0]))
        return mesh_edit.split_loop(piece, i, j)

    cut_edge = np.zeros(len(topo.edges), dtype=bool)
    cut_edge[list(edge_cuts.by_edge)] = True
    shaped = {}
    for f in np.unique(topo.corner_face[cut_edge[topo.corner_edge]]).tolist():
        pieces = [edge_cuts.loop(f)]
        for c in planes:
            pieces = [part for piece in pieces for part in split(piece, c)]
        if len(pieces) > 1:
            shaped[f] = pieces
    edit = edge_cuts.edit(shaped)
    edit.points = edit.place(mesh.points)
    return edit, pairs


def parse_at(text):
    """At's coordinates, as floats: '0.292 0.305', '0.1, -0.1'. Raises ValueError on a word."""
    return [float(word) for word in (text or "").replace(",", " ").split()]


def _faces(before, edit):
    """' (26 -> 58 faces)': how the cut grew the mesh, so a cut that made far more loops shows."""
    after = len(edit.counts) if getattr(edit, "counts", None) is not None else None
    return f", {before} -> {after} faces" if after is not None else ""


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    name = mesh_edit.valid_group_name(node.get_param("edge_group").value) or "loop_edges"
    cuts = int(node.get_param("cuts").value)
    position = float(node.get_param("position").value)
    offset = float(node.get_param("offset").value)
    mirrored = bool(node.get_param("mirrored").value)
    flip = bool(node.get_param("flip").value)
    along = node.get_param("along").value
    slicing = bool(node.get_param("slice").value) if node.get_param("slice") is not None else False
    at_param = node.get_param("at")
    try:
        at = parse_at(at_param.value) if at_param is not None else []
    except ValueError:
        readout.value = mesh_edit.warn(node, meshes[0], f"At takes numbers, coordinates on the Along axis: "
                                                        f"'{at_param.value}'")
        return
    notes = []
    for mesh in meshes:
        if at:
            notes.append(_cut_at(node, stage, mesh, along, at, name))
            continue
        text = node.get_param("edge").value
        try:
            # Along on its own picks every edge that way; with an Edge too, only those of it.
            picked = mesh_edit.resolve(text, mesh, mesh_edit.EDGE, empty_is_all=along in ("X", "Y", "Z"))
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        running = edges_along(mesh.topo, mesh.rest, along)
        if slicing and running is None:
            notes.append(mesh_edit.warn(node, mesh, "Slice needs an axis: set Along to X, Y or Z"))
            continue
        if running is not None:
            picked = picked & running
        axis = "XYZ".index(along) if running is not None else None
        ring_report = {}
        result = (loop_cut(mesh, np.flatnonzero(picked).tolist(), cuts, position, offset, mirrored, flip, axis,
                           ring_report) if picked.any() and not slicing else None)
        sliced = ""
        if result is not None and ring_report.get("stopped") and axis is not None:
            n = ring_report["stopped"]
            sliced = (f" (the rings stop at {n} face{'' if n == 1 else 's'} that aren't quads: turn on Slice "
                      f"to cut through {'it' if n == 1 else 'them'} as well, for a Bend or Twist)")
            mesh_edit.logger.warning("%s on %s: %s", node.name, mesh.path, sliced.strip(" ()"))
        # Edges picked by hand, none of them along the axis: there is no ring to look for, so
        # slicing the whole mesh would throw the pick away.
        missed = bool(text.strip()) and not picked.any() and not slicing
        if result is None and axis is not None and not missed:
            # No ring of quads (a Profile Solid's triangle caps stop every ring): slice instead.
            result = slice_cut(mesh, axis, cuts, position, offset, mirrored, flip)
            if result is not None and not slicing:
                sliced = f" (sliced across {along}: no ring of quads runs round the mesh across it)"
            elif result is not None:
                sliced = f" (sliced across {along})"
        if result is None:
            hint = (f"no picked edge runs along {along}: pick one that does, or clear Edge" if missed else
                    f"no ring of quads across edges along {along}, and nothing to slice" if running is not None else
                    "pick an edge on a quad with the brush (B), type 'edges 3/7', or set Along")
            notes.append(mesh_edit.warn(node, mesh, hint))
            continue
        edit, pairs = result
        edit.groups = {name: mesh_edit.Group(mesh_edit.EDGE, np.asarray(pairs, dtype=np.int64).reshape(-1, 2))}
        mesh_edit.author_edit(stage, mesh, edit)
        notes.append(f"{len(pairs)} new edges{_faces(mesh.topo.n_faces, edit)}{sliced}")
    readout.value = "; ".join(notes)


def _cut_at(node, stage, mesh, along, at, name):
    """Slices at the coordinates in At, on the Along axis; the readout's note for `mesh`."""
    if along not in ("X", "Y", "Z"):
        return mesh_edit.warn(node, mesh, "At needs an axis: set Along to X, Y or Z")
    axis = "XYZ".index(along)
    coord = np.asarray(mesh.rest, dtype=np.float64)[:, axis]
    lo, hi = float(coord.min()), float(coord.max())
    eps = 1e-7 * max(hi - lo, 1e-12)
    outside = [c for c in at if not lo + eps < c < hi - eps]
    inside = [c for c in at if lo + eps < c < hi - eps]
    missed = (f"; {' '.join(f'{c:g}' for c in outside)} not inside the mesh ({lo:.4g} to {hi:.4g} on {along})"
              if outside else "")
    result = slice_cut(mesh, axis, 1, 0.5, at=inside) if inside else None
    if result is None:
        return mesh_edit.warn(node, mesh, f"nothing to cut at {along} {' '.join(f'{c:g}' for c in at)}{missed}")
    if outside:
        mesh_edit.warn(node, mesh, missed.lstrip("; "))
    edit, pairs = result
    edit.groups = {name: mesh_edit.Group(mesh_edit.EDGE, np.asarray(pairs, dtype=np.int64).reshape(-1, 2))}
    mesh_edit.author_edit(stage, mesh, edit)
    return (f"{len(pairs)} new edges at {along} {' '.join(f'{c:g}' for c in inside)}"
            f"{_faces(mesh.topo.n_faces, edit)}{missed}")


# -- picking the edge in the viewport ----------------------------------------------------


def gizmo_stroke(node, gizmo, samples):
    if gizmo != "pick":
        return False
    _PICKS.setdefault(id(node), []).extend(
        [float(s[0][0]), float(s[0][1]), float(s[0][2])] for s in samples)
    return True


def _stroke_started(owner, notice, sender):
    _PICKS[id(owner)] = []


def _stroke_finished(owner, notice, sender):
    """The edge nearest where the brush first touched becomes Edge, once."""
    world = _PICKS.pop(id(owner), [])
    if not world:
        return
    _upstream, meshes = mesh_edit.upstream_meshes(owner)
    if not meshes:
        return
    mesh = meshes[0]
    local = mesh_edit.world_to_local(mesh.prim, world[:1])[0]
    edges = mesh.topo.edges
    a = mesh.points[edges[:, 0]]
    ab = mesh.points[edges[:, 1]] - a
    t = np.clip(np.einsum("ij,ij->i", local - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30), 0, 1)
    nearest = int(np.argmin(np.linalg.norm(a + ab * t[:, None] - local, axis=1)))
    lo, hi = edges[nearest]
    owner.get_param("edge").value = f"edges {lo}/{hi}"


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Loop Cut")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("edge", "Edge", flags=_LABELED,
                       tooltip="The edge to cut across: 'edges 3/7', or an edge group. Clicking an edge\n"
                               "with the brush (B) fills it in. Empty with Along: every edge that way."),
        chunk.Menu("along", "Along", menu_items=AXES, default_value="Any",
                   tooltip="Cut across the edges that run along this axis of the mesh (within 10 degrees),\n"
                           "no point numbers needed: Z on a box puts loops round it near its front and back\n"
                           "(with an Offset, Mirrored). Measured from each ring's low end on that axis."),
        chunk.Slider("cuts", "Cuts", default_value=1, min_value=1, max_value=32, is_int=True, flags=_LABELED,
                     tooltip="How many loops, evenly spaced."),
        chunk.Slider("position", "Position", default_value=0.5, min_value=0.0, max_value=1.0, flags=_LABELED,
                     tooltip="With one cut: where along the picked edge it goes, from its\n"
                             "lower-numbered point (0) to the other (1): from 3 in 'edges 3/7'."),
        chunk.Slider("offset", "Offset", default_value=0.0, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="Place the loops by distance instead: Cuts loops this far apart, from\n"
                             "the same end, the same distance along every edge of the ring.\n"
                             "0 uses Position."),
        chunk.Checkbox("mirrored", "Mirrored", default_value=False,
                       tooltip="The same loops in from the other end too: a pair at both ends."),
        chunk.Checkbox("flip", "Flip", default_value=False,
                       tooltip="Measure Position and Offset from the picked edge's other point\n"
                               "(with Slice, from the mesh's high end)."),
        chunk.Checkbox("slice", "Slice", default_value=False,
                       tooltip="With Along: cut the whole mesh with flat slices across that axis, through\n"
                               "triangles and n-gons too (a Profile Solid's caps), spread over its extent.\n"
                               "For Bend and Twist. Along with no ring of quads across it slices anyway."),
        chunk.LineEdit("at", "At", default_value="", flags=_LABELED,
                       tooltip="Slices at these coordinates on the Along axis, in the mesh's own units:\n"
                               "'0.292 0.305'. One loop at each, through every face, however many loops\n"
                               "the mesh has already (a second cut by Position or Offset cuts every\n"
                               "stretch between them). Overrides Cuts, Position and Offset."),
        chunk.LineEdit("edge_group", "Edge Group", default_value="loop_edges", flags=_LABELED,
                       tooltip="The group the new edges are written to."),
        chunk.Label("readout", "", default_value=""),
    ])
    chunk_api.add_callback(_stroke_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_stroke_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        waits_for_wiring=True,
        category=chunk.StandardCategory.MODELLING,
        icon="rails",
        requirements=["numpy>=2,<3"],
        gizmos=[chunk.Gizmo("pick", type="brush", label="Pick Edge", anchor="prim_path", driver=("edge",))],
        description="""
        Adds edge loops round a ring of quads, across an edge you click, at a set position.

        Click an edge with the brush (B), type it ('edges 3/7'), or set Along (X, Y, Z) to cut
        across every edge running that way, with no point numbers. The ring runs across
        each four-sided face to the opposite edge, both ways, until it closes or meets
        a face that isn't a quad. Cuts loops go in evenly spaced; with one, Position sets
        where along the edge. Offset places them by distance instead (Cuts loops that far
        apart, the same on every edge of the ring); Mirrored adds the same from the far
        end; Flip measures from the edge's other point. Faces where the ring stops get
        the new points too.

        Slice (with Along) cuts the whole mesh with flat slices across the axis instead,
        through triangles and n-gons too, spread over its extent: slice a Profile Solid
        (its caps are triangles) for a Bend or Twist. Along with no ring of quads across
        it slices anyway, and the readout says so.

        At (with Along) puts a loop at each coordinate given ('0.292 0.305'), in the mesh's
        own units: the way to add loops to a mesh that has some already, since a second
        cut by Position or Offset cuts every stretch between them.

        Writes the new edges to Edge Group ('loop_edges'). UVs and primvars carry across,
        and an animated mesh is cut the same on every frame.
        """,
    )
