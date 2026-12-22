"""Edit Mesh chunk: hand edits on one mesh -- move, extrude, delete, loop cut, rip, circle.

Box modelling as in Blender's edit mode. Start from a Cube (or any mesh) and model a shape no
chunk makes: a stool, a banana, a bottle.

**It holds the latest mesh.** Steps has the edit in work, whose values can still be changed; the
next edit puts it into the mesh the node keeps (latest_mesh, a hidden param that saves with the
scene), and undo takes edits back. So one node holds a whole model and stays quick, and the mesh
above is only what the first edit started on: a later change to it is told in the readout, and
Start Over takes it up.

**Keep Steps** keeps every edit as a row instead, replayed in order on every cook on the mesh as
the steps before it left it, so a change above comes through. That holds for steps that pick by
group name. Ones that pick by number land on other points when a step above changes the mesh.
A list of steps a script writes, or an older scene has, is replayed the same way until the next
edit in the viewport, or Apply, puts it into the mesh.

Each step picks in a Mode, as Blender's select modes: Points, Edges or Faces (Auto: faces for
Extrude and Delete, points for the others, as before there was a Mode). Switch it with 1, 2, 3
over the dots in the viewport, as in Blender (what is picked comes along), or with the step's
Mode column.

  - Move: the picked points (or the points of picked faces or edges) by Translate, Rotate and
    Scale about their middle, with a Soft Radius falloff round them. Blender's G, R, S.
  - Extrude: Blender's E. Faces go out as a region, with an Inset; edges grow a strip of quads
    (off a plane's side, say); points extrude the edges or faces they close (a lone point would
    be a loose edge, which a USD mesh has no place for). Direction: along the Normal, along
    the mesh's X, Y or Z by Distance, then Scale about the middle (E then S); or Free, where the
    step's Translate, Rotate and Scale place the new part and a transform handle drags it.
    The new top and sides are the groups 'extruded' and 'extrude_sides', for the next step.
  - Delete: the picked faces, or the faces that use a picked point or edge, and the points
    only they used.
  - Loop Cut: loops across the picked edge (or the edge between two picked points), Cuts of
    them at Position. In the viewport the loop slides with the mouse after the click that
    cuts it, and a second click settles it (Esc puts it back in the middle).
  - Rip: Blender's V. The mesh tears open along the picked edges (or the edges between picked
    points): the faces on either side get their own copies of the points. Faces picked tear off
    along their border, as Blender's Y. A closed loop parts the mesh in two, so a parting line
    on a loop makes a top and bottom shell (Separate, Each Piece, then makes them prims).
  - Rip Fill: Blender's Alt+V. The picked edges open by Distance, each side sliding back along the
    mesh, and the gap is filled round a new line where they were. It makes edges right there,
    with no loop cut through the rest: a fold in a palm, a lip, a wrinkle, a panel line. The
    new line's points are the group 'rip_line' (then Move them in or out, or Crease them), the
    new faces 'rip_fill'. Quads stay quads, at the ends of the line too.
  - Fill: Blender's F. The picked open edges (or the open edges between picked points) get faces:
    two edges a quad, a corner's two edges a triangle, a whole hole a ladder of quads across it.
    The borders of two separate pieces (a button, and the hole it goes in) are joined by a ring.
    The new faces are the group 'filled'.
  - Merge: Blender's M. The picked points become one (At Center), each connected run of picked
    edges becomes a point of its own (Collapse), or picked points nearer than Distance become
    one (By Distance: to weld two halves). A quad that loses a corner is a triangle; the readout
    counts those, and warns when an edge ends up on three faces. The result is the group 'merged'.
  - Circle: LoopTools' Circle. The picked points (or the points of picked faces) go round onto a
    circle in their own plane, about their middle: the outer ring on the circle, inner rings on
    smaller ones in step. A 3 x 3 patch of quads becomes a round 12-sided patch, so a hole or a
    stick extruded from it is round.
  - Crease: Blender's Shift+E. The picked edges (the edges between picked points, or the border
    of picked faces) get a Sharpness, written as the mesh's creases: when it is subdivided
    (Subdivide with Smooth, or the renderer for a catmullClark mesh) they stay sharp instead of
    rounding off, so a hard edge needs no support loop. 0 takes the crease off. The steps after
    it carry the creases: a loop cut across a creased edge leaves both halves creased, an
    extruded creased edge's copy is creased too.

**In the viewport**, with the chunk selected, the step being edited (Edit Step; -1 is the last)
shows its mesh as edges and dots by its Mode: a dot on each point in Points mode; in Edges and
Faces mode the edge or face itself lights up, under the mouse and picked. Click one to pick it, Shift adds, Ctrl toggles; C brushes
dots in (Ctrl takes out). A Move step, and an Extrude going Free, also has a transform handle
on its pick; a Move has a ring round it for Soft Radius. A Loop Cut shows the loop under the
mouse before the click. The dots and edges hide behind the step's own mesh (not a smoothed
one further down) unless the viewport is in wireframe.

**Keys, as Blender's**, over the dots: E extrudes the pick, S scales it, G moves it, R turns
it, X deletes it (faces, or the faces a picked edge or point is on), V rips it, F fills it, M merges it, 1, 2, 3 switch to
picking points, edges or faces (the pick comes along), L starts a Loop Cut (hover an edge to see the loop, click to cut, slide it, click to settle;
its new edges stay picked, the group 'loop_cut', so S then scales them). A click on nothing
lets go of the pick. While E, S, G or R runs, the mouse
sets the amount, X, Y or Z locks it to an axis, a click or Enter keeps it and Esc drops it.
Each key adds its own step (or fills in the pick it started from). After the last step, its dots show its result: after an Extrude its new top,
still picked, so E then S then E again works as in Blender. Picking never changes the mesh;
only a key or a + button does.

**From a script or an agent**, write the rows: one dict per step, by the column names (op,
mode, pick, tx..sz, soft, direction, distance, inset, end_scale, cuts, position, sharpness). Name
faces first with Select (Facing +Y for a top) and pick them by group name, then chain
'extruded'. The readout says how many steps ran and which were skipped (a pick that names no
group). Writing the list again replaces it; click Apply (the button `apply`) to put it into the mesh
and write the next edits. See docs/modelling.md, Edit Mesh.

**Picks survive edits above them.** A pick is kept as numbers ('points 3 7', 'faces 12-15'),
and with it the mesh's size and where the picked elements were. When a step above changes the
mesh's topology, the numbers no longer mean the same points; the step then finds its elements
again by where they were, and says so in the readout. Typed picks and group names are taken
as they are.
"""

from __future__ import annotations

import base64
import importlib.util
import os
import sys
import tempfile
import weakref
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.spatial import cKDTree

from usd_chunks import chunk, chunk_cook
from usd_chunks.gizmo import runtime as chunk_gizmo


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


mesh_edit = _load("mesh_edit", "mesh_edit.py")
# Their functions, not their chunks: one Move, Extrude, Loop Cut behaves the same here as there.
_move = _load("_edit_mesh_move_points", "move_points.py")
_cut = _load("_edit_mesh_loop_cut", "loop_cut.py")

LIST = "steps"
#: The mesh with every edit before the steps in it, as text (_pack). Empty until the first is applied.
LATEST = "latest_mesh"
#: Off: a new step puts the ones before it into the mesh. On: they all stay, replayed on each cook.
KEEP = "keep_steps"
OPS = ["Move", "Extrude", "Delete", "Loop Cut", "Rip", "Rip Fill", "Fill", "Merge", "Circle", "Crease"]
#: The edge group a Loop Cut step leaves: its new edges.
LOOP_GROUP = "loop_cut"
#: The new line a Rip Fill leaves, as points.
LINE_GROUP = "rip_line"
#: How a Merge puts points together.
MERGES = ["At Center", "Collapse", "By Distance"]
#: What a step picks, as Blender's select modes. Auto: faces for FACE_OPS, points for the rest.
MODES = ["Auto", "Points", "Edges", "Faces"]
_MODE_ELEMENT = {"Points": mesh_edit.POINT, "Edges": mesh_edit.EDGE, "Faces": mesh_edit.FACE}
#: Steps that pick faces in Auto mode.
FACE_OPS = ("Extrude", "Delete")
#: Which way an Extrude moves what it makes. Free: by the step's Translate, Rotate and Scale.
DIRECTIONS = ["Normal", "X", "Y", "Z", "Free"]
_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
_TRANSLATE = ("tx", "ty", "tz")
_ROTATE = ("rx", "ry", "rz")
_SCALE = ("sx", "sy", "sz")
#: A re-found element further than this share of the mesh's size from where it was is not it.
REFIND_TOLERANCE = 0.25

# The dots to click: a handle type usd_chunks may not have yet. Without it the steps still
# work from typed picks, and Move and Free Extrude keep their transform handles.
try:
    from usd_chunks.gizmo.types import GIZMO_TYPES as _GIZMO_TYPES
    _HAS_POINTS_HANDLE = "points" in _GIZMO_TYPES
except ImportError:
    _HAS_POINTS_HANDLE = False

# The move at the start of a handle drag, {id(chunk): Gf.Matrix4d}.
_DRAG_START: dict = {}
# The last replay, {id(chunk): (key, Replay)}: the viewport asks for points, the pick and the
# pivot together, and each would otherwise replay every step.
_REPLAYS: dict = {}


# -- the mesh between steps ----------------------------------------------------


@dataclass
class State:
    """The mesh as the steps so far have left it: what the next step works on."""

    topo: object
    points: np.ndarray
    groups: dict = field(default_factory=dict)
    times: list = field(default_factory=list)
    creases: np.ndarray | None = None   # each edge's crease sharpness, None when there are none

    @property
    def rest(self):
        return self.points

    def centroids(self):
        topo = self.topo
        sums = mesh_edit.sum_by(topo.corner_face, self.points[topo.indices], topo.n_faces)
        return sums / np.maximum(topo.counts, 1)[:, None]

    def signature(self):
        """The topology as a short tag: any renumbering above changes it, a move does not."""
        topo = self.topo
        tag = zlib.crc32(np.ascontiguousarray(topo.counts, dtype=np.int32).tobytes())
        tag = zlib.crc32(np.ascontiguousarray(topo.indices, dtype=np.int32).tobytes(), tag)
        return f"{topo.n_points}:{topo.n_faces}:{tag:08x}"


def _state(mesh):
    return State(mesh.topo, np.asarray(mesh.points, dtype=np.float64), dict(mesh.groups),
                 creases=mesh.creases)


def _after(state, edit):
    """The State an Edit leaves, with every group and crease carried across and the edit's own added."""
    topo = edit.topo
    groups = mesh_edit.carry_groups(state, edit, topo)
    groups.update(edit.groups)
    creases = edit.creases
    if creases is None and state.creases is not None:
        creases = mesh_edit.carry_creases(state.topo, state.creases, edit.point_map, topo)
    return State(topo, np.asarray(edit.points, dtype=np.float64), groups, creases=creases)


def _then(first, second):
    """One Edit doing `first` and then `second` (whose sources are first's new elements)."""
    fs = np.asarray(second.face_src)
    face_src = np.where(fs >= 0, np.asarray(first.face_src)[np.maximum(fs, 0)], -1)
    born = np.zeros(len(fs), dtype=bool)
    if second.born is not None:
        born |= np.asarray(second.born, dtype=bool)
    if first.born is not None:
        born |= (fs >= 0) & np.asarray(first.born, dtype=bool)[np.maximum(fs, 0)]
    place_a = first.place or first.point_map.apply
    place_b = second.place or second.point_map.apply
    return mesh_edit.Edit(
        counts=second.counts, indices=second.indices, points=second.points,
        point_map=first.point_map.then(second.point_map),
        corner_map=first.corner_map.then(second.corner_map),
        face_src=face_src, groups=dict(second.groups),
        place=lambda pts: place_b(place_a(pts)),
        keeps_normals=first.keeps_normals and second.keeps_normals,
        born=born,
        creases=second.creases,
    )


# -- rows ------------------------------------------------------------------------


# Param lookups by name walk the chunk's containers, ~20 us each; a replay reads every field
# of every step, and a drag replays on each move. So the param objects are kept: the list
# per node, and each row's fields per row (a row's proxy group lives as long as the row, and
# one added later is a new group, looked up afresh). Values are always read live. Weak, so a
# deleted chunk still goes.
_LIST_PARAMS: dict = {}     # id(node) -> (ref to node, ref to its Steps list)
_ROW_FIELDS: dict = {}      # id(row group) -> (ref to row group, {field name: ref to param})


def _rows(node):
    held = _LIST_PARAMS.get(id(node))
    if held is not None and held[0]() is node and (rows := held[1]()) is not None:
        return rows
    rows = node.get_param(LIST, chunk.is_inst(chunk.ListGroup))
    if len(_LIST_PARAMS) > 256:
        _LIST_PARAMS.clear()
    _LIST_PARAMS[id(node)] = (weakref.ref(node), weakref.ref(rows))
    return rows


def _cell(node, name, i):
    group = _rows(node).proxy_params[i]
    held = _ROW_FIELDS.get(id(group))
    if held is None or held[0]() is not group:
        if len(_ROW_FIELDS) > 4096:   # rows of chunks long gone
            _ROW_FIELDS.clear()
        held = _ROW_FIELDS[id(group)] = (weakref.ref(group), {})
    ref = held[1].get(name)
    param = ref() if ref is not None else None
    if param is None:
        param = group.get_param(name)
        held[1][name] = weakref.ref(param)
    return param


def _row(node, i):
    """One step's values, as a dict."""
    names = ("op", "mode", "pick", "at", *_TRANSLATE, *_ROTATE, *_SCALE, "soft", "direction", "distance", "inset",
             "end_scale", "cuts", "position", "sharpness", "merge")
    return {n: _cell(node, n, i).value for n in names}


def _active(node):
    """The step the viewport edits: Edit Step, or the last one when it is -1 (or past the end)."""
    n = _rows(node).size
    if not n:
        return None
    i = int(node.get_param("active").value)
    return n - 1 if i < 0 or i >= n else i


def _picks_faces(text, state):
    """Whether selection text names only faces: face groups ('extruded', a Select's group),
    'faces N', bare numbers. A Crease in Auto mode then creases their border, not every edge."""
    groups = state.groups
    words = (text or "").replace(",", " ").split()
    kind, kinds = mesh_edit.FACE, set()
    for i, word in enumerate(words):
        lower = word.lower()
        if lower in mesh_edit._KIND_WORDS and not mesh_edit._names_group(word, groups, words[i + 1 : i + 2]):
            kind = mesh_edit._KIND_WORDS[lower]
            continue
        word = word.lstrip("^")
        if word in ("*", "all") and word not in groups:
            return False
        kinds.add(groups[word].element if word in groups else kind)
    return kinds == {mesh_edit.FACE}


def _element(row):
    """What a step picks: its Mode, or in Auto faces for Extrude and Delete, the edge to cut
    across for Loop Cut (Blender's Ctrl+R), and points for the rest."""
    element = _MODE_ELEMENT.get(row.get("mode") or "Auto")
    if element is not None:
        return element
    if row["op"] in ("Loop Cut", "Crease"):
        return mesh_edit.EDGE
    return mesh_edit.FACE if row["op"] in FACE_OPS else mesh_edit.POINT


def _dots(state, element):
    """Where a step's dots go: its mesh's points, its edges' middles, or its faces' middles."""
    if element == mesh_edit.FACE:
        return state.centroids()
    if element == mesh_edit.EDGE:
        edges = state.topo.edges
        return (state.points[edges[:, 0]] + state.points[edges[:, 1]]) * 0.5
    return state.points


def _pick_words(state, element, ids):
    """Picked dots as selection text: edges as point pairs ('edges 3/7'), which a renumbering of
    the edge table (any new edge sorts in among them) does not change."""
    if element != mesh_edit.EDGE:
        return mesh_edit.compact_text(element, ids)
    pairs = state.topo.edges[np.asarray(sorted({int(i) for i in ids}), dtype=np.int64)]
    return "edges " + " ".join(f"{a}/{b}" for a, b in pairs) if len(pairs) else ""


def _is_free(row):
    return row["op"] == "Extrude" and row.get("direction") == "Free"


def _has_handle(row):
    return row["op"] == "Move" or _is_free(row)


def _matrix(row, pivot):
    """A Move step's move about `pivot`: as Move Points' (scale, rotate about it, then translate)."""
    t = Gf.Vec3d(*(float(row[n]) for n in _TRANSLATE))
    r = [float(row[n]) for n in _ROTATE]
    s = Gf.Vec3d(*(float(row[n]) for n in _SCALE))
    p = Gf.Vec3d(*pivot)
    rotation = (Gf.Rotation(Gf.Vec3d(1, 0, 0), r[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), r[1])
                * Gf.Rotation(Gf.Vec3d(0, 0, 1), r[2]))
    return (Gf.Matrix4d().SetTranslate(-p) * Gf.Matrix4d().SetScale(s) * Gf.Matrix4d().SetRotate(rotation)
            * Gf.Matrix4d().SetTranslate(p) * Gf.Matrix4d().SetTranslate(t))


# -- picks, and finding them again ------------------------------------------------


def _at_text(state, element, ids, text):
    """What a pick keeps to find its elements again: the mesh's size, the pick, and where they were."""
    where = _dots(state, element)[np.asarray(sorted(ids), dtype=np.int64)] if len(ids) else np.zeros((0, 3))
    coords = " ".join(",".join(f"{v:.6g}" for v in p) for p in where)
    return f"{state.signature()}|{text}|{coords}"


def _pick_text(row, state, notes):
    """The step's pick as selection text on `state`: as written, or found again by position.

    Found again when the pick was made by clicking (it kept where its elements were) on a mesh
    of another size than this one: a step above has changed the topology since.
    """
    text = (row["pick"] or "").strip()
    parts = (row["at"] or "").split("|", 2)
    if len(parts) != 3 or parts[1] != text or parts[0] == state.signature() or not parts[2].strip():
        return text
    where = np.asarray([[float(v) for v in p.split(",")] for p in parts[2].split()], dtype=np.float64)
    element = _element(row)
    dots = _dots(state, element)
    if not len(dots):
        return text
    distance, ids = cKDTree(dots).query(where)
    size = float(np.linalg.norm(np.ptp(dots, axis=0))) or 1.0
    if np.max(distance) > REFIND_TOLERANCE * size:
        raise mesh_edit.SelectionError("its picked elements are no longer there (a step above changed the mesh)")
    notes.append("re-found its pick")
    return _pick_words(state, element, ids)


# -- one step --------------------------------------------------------------------


def _matrix_fn(m):
    """A Gf matrix as a function of (n, 3) points (Gf's row vectors: p @ M)."""
    a = np.asarray(m, dtype=np.float64).reshape(4, 4)
    return lambda pts: np.asarray(pts, dtype=np.float64) @ a[:3, :3] + a[3, :3]


def _faces_touching(state, mask, element):
    """Faces that use any picked point or edge: what Blender's Delete Vertices or Edges takes."""
    topo = state.topo
    hit = mask[topo.indices] if element == mesh_edit.POINT else mask[topo.corner_edge]
    return np.bincount(topo.corner_face, weights=hit.astype(float), minlength=topo.n_faces) > 0


def _extrude(state, row, mask, element, notes):
    """An Extrude step: faces, or edges, or what the picked points close; along its Direction."""
    topo = state.topo
    faces = mask if element == mesh_edit.FACE else mesh_edit.convert(topo, mask, element, mesh_edit.FACE)
    edges = None
    if not faces.any():
        edges = mask if element == mesh_edit.EDGE else mesh_edit.convert(topo, mask, element, mesh_edit.EDGE)
        if not edges.any():
            raise mesh_edit.SelectionError("lone points can't be extruded: a USD mesh has no loose edges. "
                                           "Pick two neighbouring points, or an edge")
    direction = row.get("direction") or "Normal"
    axis = _AXES.get(direction)
    distance = 0.0 if direction == "Free" else float(row["distance"])
    scale = 1.0 if direction == "Free" else float(row.get("end_scale", 1.0) or 0.0)
    move = None
    if direction == "Free":
        points = mesh_edit.convert(topo, faces if edges is None else edges,
                                   mesh_edit.FACE if edges is None else mesh_edit.EDGE, mesh_edit.POINT)
        move = _matrix_fn(_matrix(row, _move.pivot_of(state.points, points)))
    how = {"Normal": "along the normals", "Free": "freely"}.get(direction, f"along {direction}")
    if edges is None:
        notes.append(f"extruded {mesh_edit.describe(faces, mesh_edit.FACE)} {how}")
        return mesh_edit.extrude_faces(topo, state.points, faces, distance=distance, inset=float(row["inset"]),
                                       scale=scale, direction=axis, move=move)
    notes.append(f"extruded {mesh_edit.describe(edges, mesh_edit.EDGE)} {how}")
    return mesh_edit.extrude_edges(topo, state.points, edges, distance=distance, direction=axis, scale=scale,
                                   move=move)


def _step(state, row, notes):
    """The Edit one step makes on `state`, or None when it does nothing.

    Raises:
        mesh_edit.SelectionError: Its pick does not fit the mesh.
    """
    op = row["op"]
    element = _element(row)
    text = _pick_text(row, state, notes)
    if op == "Loop Cut" and text.lstrip().startswith("points "):
        element = mesh_edit.POINT   # two neighbouring points: the edge between them, as it always took
    if op == "Crease" and (row.get("mode") or "Auto") == "Auto" and _picks_faces(text, state):
        element = mesh_edit.FACE   # faces picked by name: their border, as in Faces mode
    mask = mesh_edit.resolve(text, state, element, empty_is_all=False)
    if op == "Loop Cut" and mask.any():
        mask = mesh_edit.convert(state.topo, mask, element, mesh_edit.EDGE) if element != mesh_edit.EDGE else mask
        element = mesh_edit.EDGE
    if not mask.any():
        notes.append(_nothing_picked(text, state))
        mesh_edit.logger.warning("Edit Mesh %s step: %s", op, notes[-1])
        return None
    if op == "Move":
        mask = mesh_edit.convert(state.topo, mask, element, mesh_edit.POINT)
        pivot = _move.pivot_of(state.points, mask)
        m = _matrix(row, pivot)
        w = _move.weights(state.points, mask, float(row["soft"] or 0.0), "Nearest Point", state.topo)
        moved = _move.move(state.points, w, m)
        notes.append(f"moved {mesh_edit.describe(mask, mesh_edit.POINT)}"
                     + (f", {int(np.count_nonzero((w > 0) & ~mask))} more softly" if row["soft"] else ""))
        edit = mesh_edit.identity_edit(state, moved)
        edit.place = lambda pts, w=w, m=m: _move.move(np.asarray(pts, dtype=np.float64), w, m)
        return edit
    if op == "Extrude":
        return _extrude(state, row, mask, element, notes)
    if op == "Delete":
        faces = mask if element == mesh_edit.FACE else _faces_touching(state, mask, element)
        if faces.all():
            raise mesh_edit.SelectionError("it would delete every face")
        notes.append(f"deleted {mesh_edit.describe(faces, mesh_edit.FACE)}")
        return mesh_edit.keep_faces(state, ~faces)
    if op == "Circle":
        points = mesh_edit.convert(state.topo, mask, element, mesh_edit.POINT)
        if np.count_nonzero(points) < 3:
            notes.append("pick at least three points, or faces, to put on a circle")
            return None
        edges = state.topo.edges[points[state.topo.edges[:, 0]] & points[state.topo.edges[:, 1]]]
        along = state.points[edges[0, 1]] - state.points[edges[0, 0]] if len(edges) else None
        moved = circle_points(state.points, points, along)
        notes.append(f"put {mesh_edit.describe(points, mesh_edit.POINT)} on a circle")
        edit = mesh_edit.identity_edit(state, moved)
        edit.place = lambda pts, mask=points, along=along: circle_points(np.asarray(pts, dtype=np.float64), mask, along)
        return edit
    if op == "Rip":
        edges = _rip_edges(state.topo, mask, element)
        if not edges.any():
            notes.append("no edge to rip: pick edges, two neighbouring points, or faces with a border")
            return None
        edit = mesh_edit.rip_edges(state, edges)
        notes.append(f"ripped {mesh_edit.describe(edges, mesh_edit.EDGE)}, "
                     f"{len(edit.points) - state.topo.n_points} points added")
        return edit
    if op == "Merge":
        return _merge(state, row, mask, element, notes)
    if op == "Fill":
        edges = _rip_edges(state.topo, mask, element)
        edit = mesh_edit.fill_open(state, edges)
        made = len(edit.groups["filled"].indices)
        notes.append(f"filled {mesh_edit.describe(edges, mesh_edit.EDGE)} with {made} face{'' if made == 1 else 's'}")
        return edit
    if op == "Rip Fill":
        edges = _rip_edges(state.topo, mask, element)
        edit = mesh_edit.rip_fill(state, edges, abs(float(row["distance"]))) if edges.any() else None
        if edit is None:
            notes.append("nothing opened: pick a run of two or more edges (or neighbouring points), or faces' border")
            return None
        notes.append(f"opened {mesh_edit.describe(edges, mesh_edit.EDGE)} and filled them with "
                     f"{len(edit.groups['rip_fill'].indices)} faces round a new line ('{LINE_GROUP}')")
        return edit
    if op == "Crease":
        edges = _rip_edges(state.topo, mask, element)
        if not edges.any():
            notes.append("no edge to crease: pick edges, neighbouring points, or faces (their border)")
            return None
        sharpness = max(float(row["sharpness"]), 0.0)
        creases = np.zeros(len(state.topo.edges)) if state.creases is None else state.creases.copy()
        creases[edges] = sharpness
        edit = mesh_edit.identity_edit(state)
        edit.creases = creases
        notes.append(f"{'creased' if sharpness else 'uncreased'} {mesh_edit.describe(edges, mesh_edit.EDGE)}"
                     + (f" at {sharpness:g}" if sharpness else ""))
        return edit
    if op == "Loop Cut":
        edges = np.flatnonzero(mask)
        if not len(edges):
            notes.append("pick an edge (or two neighbouring points): the edge to cut across")
            return None
        made = _cut.loop_cut(state, [int(e) for e in edges], int(row["cuts"]), _position(row))
        if made is None:
            notes.append("no quads across that edge")
            return None
        notes.append(f"cut {int(row['cuts'])} loop{'' if int(row['cuts']) == 1 else 's'} across "
                     f"{len(edges)} edge{'' if len(edges) == 1 else 's'}")
        edit, pairs = made
        # Its new edges, picked after it as Blender leaves them: S, G and R go on to work on them.
        edit.groups = {**(edit.groups or {}),
                       LOOP_GROUP: mesh_edit.Group(mesh_edit.EDGE, np.asarray(pairs, dtype=np.int64).reshape(-1, 2))}
        return edit
    return None


def _merge(state, row, mask, element, notes):
    """The Edit a Merge step makes, or None when no two of its points become one."""
    how = row.get("merge") or MERGES[0]
    points = mesh_edit.convert(state.topo, mask, element, mesh_edit.POINT)
    if how == "Collapse":
        label = mesh_edit.join_edges(state.topo, mesh_edit.convert(state.topo, mask, element, mesh_edit.EDGE))
        none = "no edge to collapse: pick edges, neighbouring points, or faces"
    elif how == "By Distance":
        label = mesh_edit.join_near(state.points, points, abs(float(row["distance"])))
        none = f"no two picked points within {abs(float(row['distance'])):g} of each other"
    else:
        label = np.arange(state.topo.n_points)
        label[points] = np.flatnonzero(points)[0]
        none = "pick two points or more to merge"
    edit = mesh_edit.merge_points(state, label)
    if edit is None:
        notes.append(none)
        return None
    into = len(np.unique(label[points]))
    said = f"merged {mesh_edit.describe(points, mesh_edit.POINT)} into {into}"
    after = edit.topo
    if lost := state.topo.n_faces - after.n_faces:
        said += f", {lost} face{'' if lost == 1 else 's'} gone"
    if (new := int((after.counts == 3).sum() - (state.topo.counts == 3).sum())) > 0:
        said += f", {new} new triangle{'' if new == 1 else 's'}"
    if (bad := int((after.edge_face_count > 2).sum() - (state.topo.edge_face_count > 2).sum())) > 0:
        said += f"; careful: {bad} edge{'' if bad == 1 else 's'} now shared by three faces or more"
    notes.append(said)
    return edit


def _nothing_picked(text, state):
    """'nothing picked', and why: the group names in the pick that hold nothing.

    A Select above whose Box or Facing missed leaves its group empty, and a step picking it does
    nothing; the readout says which group, so the miss is found at the step, not in a render.
    """
    empty = [word.lstrip("^") for word in (text or "").replace(",", " ").split()
             if word.lstrip("^") in state.groups and not len(state.groups[word.lstrip("^")].indices)]
    if empty:
        return f"nothing picked: {', '.join(repr(w) for w in empty)} {'is' if len(empty) == 1 else 'are'} empty"
    return "nothing picked" if text.strip() else "nothing picked: the pick is blank"


def circle_points(points, mask, along=None):
    """`points` with those in `mask` put round onto circles about their middle, in their plane.

    Each point keeps its direction from the middle; its ring (how far out it is, by the larger of
    its two in-plane coordinates over the patch's half-size that way) sets its radius, so a grid
    patch's border goes onto the circle and its inner rings onto smaller ones; each ring's points
    are spaced evenly. The circle's radius is the smaller half-size, so it stays inside the patch;
    heights off the plane are kept. `along`
    (an edge of the patch) sets the in-plane axes: a square patch has no axes of its own, and
    rings measured on its diagonals come out as a diamond, not a circle.
    """
    out = np.array(points, dtype=np.float64)
    picked = out[mask]
    middle = picked.mean(axis=0)
    rel = picked - middle
    _u, _s, vt = np.linalg.svd(rel, full_matrices=False)
    if along is not None:
        normal = vt[2] if len(vt) > 2 else np.cross(vt[0], vt[1])
        u = np.asarray(along, dtype=np.float64) - np.dot(along, normal) * normal
        if np.linalg.norm(u) > 1e-12:
            u /= np.linalg.norm(u)
            vt = np.stack([u, np.cross(normal, u), normal])
    a, b = rel @ vt[0], rel @ vt[1]
    half_a, half_b = max(np.abs(a).max(), 1e-12), max(np.abs(b).max(), 1e-12)
    ua, ub = a / half_a, b / half_b
    ring = np.maximum(np.abs(ua), np.abs(ub))
    radius = min(half_a, half_b)   # inside the patch: a thin one would fold over its neighbours
    # Each ring's points evenly round it, in the order they go round (LoopTools' Regular): a
    # trapezoid's corners would land bunched otherwise, a skewed square.
    angle = np.arctan2(ub, ua)
    new_a, new_b = np.zeros(len(a)), np.zeros(len(a))
    level = np.round(ring, 3)
    for r in np.unique(level):
        idx = np.flatnonzero(level == r)
        if r < 1e-9:
            continue
        order = idx[np.argsort(angle[idx])]
        step = 2 * np.pi / len(order)
        offset = np.angle(np.exp(1j * (angle[order] - step * np.arange(len(order)))).mean())
        theta = offset + step * np.arange(len(order))
        size = ring[order].mean() * radius
        new_a[order], new_b[order] = size * np.cos(theta), size * np.sin(theta)
    out[mask] = picked + np.outer(new_a - a, vt[0]) + np.outer(new_b - b, vt[1])
    return out


def _rip_edges(topo, mask, element):
    """The edges a Rip tears along: picked edges, edges between picked points, or picked faces' border."""
    if element != mesh_edit.FACE:
        return mesh_edit.convert(topo, mask, element, mesh_edit.EDGE)
    inside = np.bincount(topo.corner_edge, weights=mask[topo.corner_face].astype(float), minlength=len(topo.edges))
    return (inside > 0) & (inside < topo.edge_face_count)


def _position(row):
    """A Loop Cut's Position, kept off the ends: a loop on the edge's own points would be no cut."""
    return min(max(float(row["position"]), 0.01), 0.99)


# -- the whole stack ------------------------------------------------------------------


@dataclass
class Replay:
    states: list            # the mesh before each step, and after the last
    edit: object            # every step as one Edit, or None when nothing changed
    notes: list             # per step, what it did or why it did not


# -- the latest mesh -------------------------------------------------------------------


@dataclass
class Latest(mesh_edit.MeshIn):
    """The mesh the node holds: what every edit applied so far has made."""

    above: object = None     # the mesh above the node, which the first edit was made on
    source: str = ""         # that mesh's tag then
    tag: str = ""            # this mesh's own, to tell one applied edit from the next

    @property
    def outdated(self):
        return self.source != _tag(self.above)


# The mesh last unpacked, {id(chunk): (text, path, prim's stage, topology, points)}.
_UNPACKED: dict = {}


def _tag(mesh):
    """A mesh's shape as a short tag."""
    tag = 0
    for values, kind in ((mesh.topo.counts, np.int32), (mesh.topo.indices, np.int32), (mesh.points, np.float32)):
        tag = zlib.crc32(np.ascontiguousarray(values, dtype=kind).tobytes(), tag)
    return f"{tag:08x}"


def _pack(mesh, result):
    """The mesh after the steps as text: its path, the tag of the mesh it began as, and a crate file.

    All that hangs off its points and faces is in it: primvars, groups, holes, creases, normals.
    What does not (its transform, its material) keeps coming from above.
    """
    edit = _whole_edit(mesh, result)
    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Mesh.Define(stage, mesh.path).GetPrim()
    mesh_edit.author_edit(stage, mesh, edit)
    source = UsdGeom.Mesh(mesh.prim)
    UsdGeom.Mesh(prim).SetNormalsInterpolation(source.GetNormalsInterpolation())
    api = UsdGeom.PrimvarsAPI(mesh.prim)
    for attr in prim.GetAuthoredAttributes():
        value = attr.Get(Usd.TimeCode.EarliestTime())
        if value is None:      # blocked over the mesh above: here there is nothing to block
            prim.RemoveProperty(attr.GetName())
            continue
        if attr.GetTimeSamples():      # one sample, which is no animation
            attr.Clear()
            attr.Set(value)
        was = api.GetPrimvar(attr.GetName()[len("primvars:"):]) if attr.GetName().startswith("primvars:") else None
        if was and was.GetElementSize() > 1 and not attr.HasAuthoredMetadata("elementSize") \
                and len(_values_of(was)) != _count(mesh, was.GetInterpolation()):
            attr.SetMetadata("elementSize", was.GetElementSize())
    fd, file = tempfile.mkstemp(suffix=".usdc")
    os.close(fd)
    try:
        stage.GetRootLayer().Export(file)
        with open(file, "rb") as f:
            data = f.read()
    finally:
        os.remove(file)
    source = mesh.source if isinstance(mesh, Latest) else _tag(mesh)
    return f"{mesh.path} {source} {base64.b64encode(zlib.compress(data, 6)).decode('ascii')}"


def _values_of(primvar):
    value = mesh_edit._primvar_value(primvar)
    return value if value is not None else ()


def _count(mesh, interpolation):
    topo = mesh.topo
    return {UsdGeom.Tokens.uniform: topo.n_faces, UsdGeom.Tokens.faceVarying: topo.n_corners}.get(
        interpolation, topo.n_points)


def _whole_edit(mesh, result):
    """The steps as one Edit, with the groups and creases they leave: one that changes nothing when none did."""
    edit = result.edit if result.edit is not None else mesh_edit.identity_edit(mesh)
    edit.groups = dict(result.states[-1].groups)
    edit.creases = result.states[-1].creases
    return edit


def _unpack(node, text, above):
    """The held mesh, as if it stood where the mesh above stands."""
    held = _UNPACKED.get(id(node))
    if held is None or held[0] != text or held[1] != above.path:
        path, source, data = text.split(" ", 2)
        fd, file = tempfile.mkstemp(suffix=".usdc")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(zlib.decompress(base64.b64decode(data)))
            stored = Sdf.Layer.OpenAsAnonymous(file)
        finally:
            os.remove(file)
        stage = Usd.Stage.CreateInMemory()
        root = stage.GetRootLayer()
        if above.path.GetParentPath() != Sdf.Path.absoluteRootPath:
            Sdf.CreatePrimInLayer(root, above.path.GetParentPath())
        Sdf.CopySpec(stored, path, root, above.path)
        if len(_UNPACKED) > 64:
            _UNPACKED.clear()
        held = _UNPACKED[id(node)] = (text, above.path, stage, source, f"{zlib.crc32(text.encode()):08x}")
    _text, path, stage, source, tag = held
    mesh = mesh_edit.read_mesh(stage.GetPrimAtPath(path))
    return Latest(mesh.prim, mesh.topo, mesh.points, [], stage, above=above, source=source, tag=tag)


def _source_mesh(node):
    """(the mesh the steps work on, why there is none): the one the node holds, or the one above."""
    upstream, meshes = mesh_edit.upstream_meshes(node)
    if not meshes:
        return None, "pick a mesh"
    above, text = meshes[0], node.get_param(LATEST).value or ""
    if not text:
        return above, ""
    path = text.split(" ", 1)[0]
    if path != str(above.path) and upstream.GetPrimAtPath(path):
        # Another mesh picked, not the same one renamed: this shape is not written over it.
        return None, (f"this holds the edited {path}: pick it again, use a new Edit Mesh for {above.path}, "
                      "or press Start Over")
    try:
        return _unpack(node, text, above), ""
    except Exception as exc:  # noqa: BLE001 - a file cut off or written by hand: say so, never guess
        return None, f"the mesh this holds can't be read ({exc}): undo, or press Start Over"


def _first_mesh(node):
    return _source_mesh(node)[0]


def _apply_steps(node):
    """Put the steps into the mesh the node holds, and leave none. False when they can't be: an
    animated mesh, which has a shape at each time, keeps its steps."""
    rows = _rows(node)
    if not rows.size:
        return True
    mesh = _first_mesh(node)
    if mesh is None or mesh.times:
        return False
    result = replay(node, mesh)
    key = _KEY.get(id(node))
    if key is not None and "applied" not in key:      # a key drag that is dropped puts them back
        key["applied"] = (node.get_param(LATEST).value, [_row(node, i) for i in range(rows.size)])
    if any(not _is_selection(_row(node, i)) for i in range(rows.size)):
        node.get_param(LATEST).value = _pack(mesh, result)
    rows.size = 0
    return True


def _add_step(node):
    """A new last step, all at its defaults: its number. Unless Keep Steps is on, the steps before it
    are put into the mesh first, so the node holds the latest mesh and the one edit in work."""
    rows = _rows(node)
    if not node.get_param(KEEP).value:
        _apply_steps(node)
    rows.size = rows.size + 1
    j = rows.size - 1
    for param in rows.proxy_params[j].get_my_params():
        if param.value != param.default_value:
            param.value = param.default_value
    return j


def _cover(stage, mesh):
    """Keep what hangs off the elements of the mesh above from showing through the held one's.

    The node writes over that mesh. A primvar, group or crease the edits took away, or one added
    above since, has values for other points and faces: blocked, or emptied.
    """
    above, layer = mesh.above.prim, stage.GetEditTarget().GetLayer()
    prim = stage.OverridePrim(mesh.path)
    colour = mesh_edit.colour_before_highlight(above)
    if colour is not None and len(colour[0]) and colour[1] == UsdGeom.Tokens.constant \
            and not layer.GetAttributeAtPath(mesh.path.AppendProperty("primvars:displayColor")):
        mesh_edit._restore_colour(above, prim)
    api = UsdGeom.PrimvarsAPI(above)
    for attr in above.GetAuthoredAttributes():
        name = attr.GetName()
        if name.startswith("primvars:"):
            primvar = api.GetPrimvar(name[len("primvars:"):].removesuffix(":indices"))
            per_element = bool(primvar) and primvar.GetInterpolation() != UsdGeom.Tokens.constant
        else:
            per_element = (name in ("normals", "holeIndices", *mesh_edit._STALE_TOPOLOGY_ATTRS, *mesh_edit._CREASE_ATTRS)
                           or name.startswith(mesh_edit.EDGE_GROUP_PREFIX))
        if per_element and attr.HasAuthoredValue() and not layer.GetAttributeAtPath(mesh.path.AppendProperty(name)):
            prim.CreateAttribute(name, attr.GetTypeName()).Block()
    gone = {name: mesh_edit.Group(group.element, group.indices[:0], group.family)
            for name, group in mesh.above.groups.items()
            if name not in mesh.groups and group.element != mesh_edit.EDGE
            and not layer.GetPrimAtPath(mesh.path.AppendChild(name))}
    mesh_edit.write_groups(stage, mesh.path, gone, mesh.topo)


def replay(node, mesh=None):
    """Every step, in order, on the mesh above. Kept until a row or the mesh changes; when a
    later row changes (a drag on the last step), the steps before it are not run again."""
    mesh = mesh or _first_mesh(node)
    if mesh is None:
        return None
    n = _rows(node).size
    rows = [_row(node, i) for i in range(n)]
    said_rows = [repr(row) for row in rows]
    # The groups too: a Select above adds one without changing a point, and a step picks by it.
    groups = tuple(sorted((name, group.element, zlib.crc32(np.ascontiguousarray(group.indices).tobytes()))
                          for name, group in mesh.groups.items()))
    base = (str(mesh.path), zlib.crc32(np.ascontiguousarray(mesh.points).tobytes()),
            mesh.topo.n_points, mesh.topo.n_faces, groups, getattr(mesh, "tag", ""))
    cached = _REPLAYS.get(id(node))
    same = 0
    if cached is not None and cached[0] == base:
        before = cached[1]
        while same < min(len(before), n) and before[same] == said_rows[same]:
            same += 1
        if same == n == len(before):
            return cached[2]
    if same:
        old, totals = cached[2], cached[3]
        states, notes, totals = old.states[:same + 1], old.notes[:same], totals[:same]
    else:
        states, notes, totals = [_state(mesh)], [], []
    state = states[-1]
    total = totals[-1] if totals else None
    for i in range(same, n):
        row, said = rows[i], []
        try:
            edit = _step(state, row, said)
        except (mesh_edit.SelectionError, ValueError, IndexError) as exc:
            edit = None
            said.append(f"skipped: {exc}")
        if edit is not None:
            before = state.topo.n_faces
            state = _after(state, edit)
            total = edit if total is None else _then(total, edit)
            if state.topo.n_faces != before:
                # The faces it made, so a step that made far more than meant (loops in every
                # stretch, an extrude of every face) is found at its row.
                said.append(f"{before} -> {state.topo.n_faces} faces"
                            + (f" (grew x{state.topo.n_faces // max(before, 1)})"
                               if state.topo.n_faces >= GREW * max(before, 1) and state.topo.n_faces > 200 else ""))
        states.append(state)
        totals.append(total)
        notes.append(f"{i} {row['op']}: " + ", ".join(said))
    result = Replay(states, total, notes)
    _REPLAYS[id(node)] = (base, said_rows, result, totals)
    return result


def _scheme(mesh):
    return UsdGeom.Mesh(mesh.prim).GetSubdivisionSchemeAttr().Get() or "catmullClark"


def _row_label(row, i) -> str:
    """A step in one line, for its folded row: '3 Extrude extruded 0.55', '0 Pick faces 4'."""
    pick = (row["pick"] or "").strip() or "nothing picked"
    if len(pick) > 28:
        pick = pick[:27] + "\u2026"
    op = row["op"]
    if op == "Move" and _is_selection(row):
        return f"{i}  Pick  {pick}"
    if op == "Extrude":
        how = "free" if row.get("direction") == "Free" else f"{float(row['distance']):.3g}"
        return f"{i}  Extrude  {pick}  {how}"
    return f"{i}  {op}  {pick}"


#: The chunks whose rows are being labelled now, by id (_label_rows).
_LABELLING: set = set()


def _label_rows(node) -> None:
    """Each row's header (a folded row shows only it): the step in one line."""
    # Setting a header is a change of the list too, which calls this again: each row it set
    # relabelled every row, one inside the other, and 300 steps ran out of stack.
    if id(node) in _LABELLING:
        return
    _LABELLING.add(id(node))
    try:
        rows = _rows(node)
        for i, group in enumerate(getattr(rows, "proxy_params", ())[: rows.size]):
            label = _row_label(_row(node, i), i)
            if group.label != label:
                group.label = label
    finally:
        _LABELLING.discard(id(node))


#: What in a step's note is worth showing for every step, not only the last: it went wrong, or
#: its pick was found again by position.
_NOTABLE = ("skipped", "nothing picked", "re-found", "grew x")
#: A step whose mesh has this many times the faces it had is called out in the readout.
GREW = 4


def _readout(notes, held=None) -> str:
    """The readout, short: how many steps, the ones that went wrong, and the last one."""
    if not notes and held is not None:
        return f"the latest mesh, {held.topo.n_faces} faces; no edit in work"
    if not notes:
        return "no steps: add one"
    shown = [n for n in notes[:-1] if any(word in n for word in _NOTABLE)] + [notes[-1]]
    count = f"{len(notes)} step" + ("" if len(notes) == 1 else "s")
    return f"{count}; " + "; ".join(shown)


def _relabel(owner, notice, sender):
    # A script filling in the steps, or a cook, which labels them itself: not once per value,
    # each reading every row (200 steps took 40 s to set). In a change block, once at its end.
    if getattr(owner, "_executing", False):
        return
    ref = weakref.ref(owner)

    def label():
        if (node := ref()) is not None:
            _label_rows(node)

    if not chunk_cook.defer_to_batch_end(("edit_mesh labels", id(owner)), label):
        label()


def execute(node: chunk.Chunk) -> None:
    _label_rows(node)
    readout = node.get_param("readout")
    mesh, missing = _source_mesh(node)
    if mesh is None:
        _REPLAYS.pop(id(node), None)
        readout.value = missing
        return
    held = mesh if isinstance(mesh, Latest) else None
    result = replay(node, mesh)
    after = ""
    if result.edit is not None or held is not None:
        edit = _whole_edit(mesh, result)
        mesh_edit.author_edit(node.get_stage(), mesh, edit)
        if held is not None:
            _cover(node.get_stage(), held)
        if edit.creases is not None and (edit.creases > 0).any() and _scheme(mesh) == "none":
            after = ("; the creases sharpen under a Smooth Subdivide below this (or a catmullClark "
                     "subdivisionScheme); drawn as it is, the mesh shows them not at all")
    if held is not None and held.outdated:
        after += "; the mesh above has changed since the first edit, and that isn't in here: Start Over begins from it"
    if mesh.times and result.notes and not node.get_param(KEEP).value:
        after += "; the mesh is animated, so the steps are kept"
    readout.value = _readout(result.notes, held) + after


# -- the viewport -----------------------------------------------------------------------


def _handle_row(gizmo):
    """The step a handle's name is for: 'pick_3' and 'move_3' are step 3's."""
    try:
        kind, i = gizmo.rsplit("_", 1)
        return kind, int(i)
    except ValueError:
        return None, None


def gizmos(node):
    """The step being edited: dots to pick on, and for a Move its transform handle and falloff."""
    i = _active(node)
    if i is None:
        return []
    row = _row(node, i)
    op = row["op"]
    pick = [f"{LIST}.pick[{i}]"] + ([f"{LIST}.soft[{i}]"] if op == "Move" else [])
    out = []
    if _HAS_POINTS_HANDLE:
        out.append(chunk.Gizmo(f"pick_{i}", type="points", label=f"Step {i} {op}", anchor="prim_path", driver=pick,
                               editmode="onChunkSelection"))
    if _has_handle(row):
        out.append(chunk.Gizmo(f"move_{i}", type="transform", label=f"Step {i} {op}", anchor="prim_path",
                               driver=[f"{LIST}.{n}[{i}]" for n in (*_TRANSLATE, *_ROTATE, *_SCALE)]))
    return out


def _cooked_replay(node):
    """The last cook's replay while it still holds: nothing waits to cook and no row differs.

    Spares composing the stage above the chunk again only to find the mesh it just read.
    """
    cached = _REPLAYS.get(id(node))
    if cached is None or not chunk_cook.settled(node):
        return None
    rows = _rows(node)
    return cached[2] if cached[1] == [repr(_row(node, i)) for i in range(rows.size)] else None


def _before(node, i, result=None):
    result = result or replay(node)
    return (result, result.states[i]) if result is not None and i < len(result.states) else (None, None)


def _picked_mask(node, i, state):
    """The step's pick on `state`, over the elements its dots are (its Mode)."""
    row = _row(node, i)
    element = _element(row)
    try:
        return mesh_edit.resolve(_pick_text(row, state, []), state, element, empty_is_all=False)
    except (mesh_edit.SelectionError, ValueError, IndexError):
        return np.zeros(mesh_edit.element_count(state.topo, element), dtype=bool)


def _result_view(node, i):
    """The last step, when it changes the mesh: its dots show its result, as in Blender.

    After an Extrude its new faces with its top still picked, after a Loop Cut its loop, after a
    Move that moves the points where they went: what E, S, G and R go on to work on. A click
    there starts a new pick (a Move that moves nothing, after it): picking never changes the
    mesh, only a key or a button does. The step's own pick stays as it was.

    Only while Edit Step follows the last step (-1) and the step has picked something: a pick
    (a Move that moves nothing) is picked on as it is, a new row still waiting for its pick
    shows the mesh before it, and setting Edit Step to the step's number goes back to its own
    pick.

    (element, mask, mesh after the step), or None for a step that shows the mesh before it.
    """
    rows = _rows(node)
    row = _row(node, i)
    if (i != rows.size - 1 or _is_selection(row) or not (row["pick"] or "").strip()
            or int(node.get_param("active").value) != -1):
        return None
    carried = _carried(node, i)
    if carried is not None:
        return carried[2], carried[3], carried[4]
    result = replay(node)
    if result is None or i + 1 >= len(result.states):
        return None
    after = result.states[i + 1]
    element = _element(_row(node, i))
    return element, np.zeros(mesh_edit.element_count(after.topo, element), dtype=bool), after


def _dot_mesh(node, gizmo):
    """(mesh, element) the step's dots are on: as the steps above left it -- a Move's riding its
    move -- or after the step in the result view. None when the handle shows none."""
    kind, i = _handle_row(gizmo)
    if kind != "pick" or i is None:
        return None
    shown = _result_view(node, i)
    if shown is not None:
        return shown[2], shown[0]
    result, state = _before(node, i)
    if state is None:
        return None
    row = _row(node, i)
    after = result.states[i + 1]
    if row["op"] == "Move" and state.topo.n_points == after.topo.n_points:
        return after, _element(row)
    return state, _element(row)


def gizmo_points(node, gizmo):
    """The dots for a step: its mesh as the steps above left it -- a Move's riding its move."""
    shown = _dot_mesh(node, gizmo)
    return None if shown is None else _dots(*shown)


def gizmo_elements(node, gizmo):
    """In Edges and Faces mode, what each dot is: the viewport lights the edge or the face itself,
    picked or under the mouse, in place of a dot in its middle. None in Points mode."""
    shown = _dot_mesh(node, gizmo)
    if shown is None:
        return None
    state, element = shown
    if element == mesh_edit.EDGE:
        return "edges", state.points, state.topo.edges
    if element == mesh_edit.FACE:
        return "faces", state.points, state.topo.counts, state.topo.indices
    return None


def _shown_mesh(node, gizmo):
    """(points, topology) of the mesh a step's dots are on: as the steps above left it, a Move's
    riding its move; after the step in the result view. None when the handle shows none."""
    kind, i = _handle_row(gizmo)
    if kind != "pick" or i is None:
        return None
    shown = _result_view(node, i)
    if shown is not None:
        return shown[2].points, shown[2].topo
    result, state = _before(node, i)
    if state is None:
        return None
    after = result.states[i + 1]
    moving = _row(node, i)["op"] == "Move" and after.topo.n_points == state.topo.n_points
    return (after.points if moving else state.points), state.topo


def gizmo_edges(node, gizmo):
    """The step's mesh as edges under its dots."""
    mesh = _shown_mesh(node, gizmo)
    return None if mesh is None else (mesh[0], mesh[1].edges)


def gizmo_faces(node, gizmo):
    """The step's mesh's faces: what its dots and edges hide behind, not the mesh on screen,
    which a Subdivide below may have smoothed off the cage."""
    mesh = _shown_mesh(node, gizmo)
    return None if mesh is None else (mesh[0], mesh[1].counts, mesh[1].indices)


def gizmo_hover(node, gizmo, index):
    """A Loop Cut's loop under the mouse before the click, as Blender's Ctrl+R shows it: the
    cut's new edges if the hovered edge were picked, as line ends. None for other steps."""
    kind, i = _handle_row(gizmo)
    if kind != "pick" or i is None or i >= _rows(node).size or _result_view(node, i) is not None:
        return None
    row = _row(node, i)
    if row["op"] != "Loop Cut" or _element(row) != mesh_edit.EDGE:
        return None
    _result, state = _before(node, i)
    if state is None or not 0 <= int(index) < len(state.topo.edges):
        return None
    made = _cut.loop_cut(state, [int(index)], max(1, int(row["cuts"])), _position(row))
    if made is None or not made[1]:
        return None
    edit, pairs = made
    return np.asarray(edit.points, dtype=np.float64)[np.asarray(pairs, dtype=np.int64)]


def gizmo_picked(node, gizmo):
    kind, i = _handle_row(gizmo)
    if kind != "pick" or i is None:
        return None
    shown = _result_view(node, i)
    if shown is not None:
        return np.flatnonzero(shown[1])
    _result, state = _before(node, i)
    if state is None:
        return None
    return np.flatnonzero(_picked_mask(node, i, state))


def _pivot(node, i, result=None):
    """A Move's or free Extrude's pivot (the middle of its pick, before the move) and its state, or (None, None)."""
    _result, state = _before(node, i, result)
    if state is None:
        return None, None
    mask = mesh_edit.convert(state.topo, _picked_mask(node, i, state), _element(_row(node, i)), mesh_edit.POINT)
    return _move.pivot_of(state.points, mask), state


def gizmo_offset(node, gizmo):
    """A Move step's handle sits on its pick, where the move has taken it."""
    kind, i = _handle_row(gizmo)
    if kind != "move" or i is None:
        return None
    pivot, _state_ = _pivot(node, i, _cooked_replay(node))
    if pivot is None:
        return None
    return tuple(_matrix(_row(node, i), pivot).Transform(Gf.Vec3d(*pivot)))


def _drag_started(owner, notice, sender):
    i = _active(owner)
    if i is not None and _has_handle(_row(owner, i)):
        pivot, _state_ = _pivot(owner, i)
        if pivot is not None:
            _DRAG_START[id(owner)] = _matrix(_row(owner, i), pivot)


def _drag_finished(owner, notice, sender):
    _DRAG_START.pop(id(owner), None)


def _pick_after(node, i, shown, text):
    """A click on the dots of a step showing its result: a new pick, a Move step after it
    (an empty one for a click on nothing)."""
    element, _mask, after = shown
    ids = chunk_gizmo.parse_points(text)
    # A click on nothing lets go of what the step left picked: a pick of nothing after it.
    picked = _pick_words(after, element, ids) if ids else ""
    with chunk.change_block():
        at = _at_text(after, element, ids, picked) if ids else ""
        j = _add_step(node)
        _cell(node, "op", j).value = "Move"
        _cell(node, "mode", j).value = _MODE_OF[element]
        _cell(node, "pick", j).value = picked
        _cell(node, "at", j).value = at
        node.get_param("active").value = -1
    return True


def gizmo_changed(node, gizmo, value):
    """A pick: written as selection text for the step, with what finds it again. A Move's handle:
    turned into its Translate, Rotate and Scale about the pick."""
    kind, i = _handle_row(gizmo)
    if kind is None or i is None or i >= _rows(node).size:
        return False
    if kind == "pick":
        text, soft = (value[0], value[1]) if isinstance(value, (list, tuple)) else (value, None)
        shown = _result_view(node, i)
        if shown is not None:
            return _pick_after(node, i, shown, str(text))
        _result, state = _before(node, i)
        row = _row(node, i)
        if (row["op"] in _ON_PICK and not (row["pick"] or "").strip() and i == _rows(node).size - 1
                and int(node.get_param("active").value) == -1):
            # A step still waiting for its pick: the click picks, it does not extrude or
            # delete yet. E, or the step's button again, acts on the pick.
            _cell(node, "mode", i).value = _MODE_OF[_element(row)]   # Auto would mean points now
            _cell(node, "op", i).value = "Move"
            row = _row(node, i)
        op, element = row["op"], _element(row)
        ids = chunk_gizmo.parse_points(str(text))
        if state is not None and ids:
            picked = _pick_words(state, element, ids)
        else:
            picked = mesh_edit.compact_text(element, ids) if ids and element != mesh_edit.EDGE else ""
        with chunk.change_block():
            _cell(node, "pick", i).value = picked
            _cell(node, "at", i).value = _at_text(state, element, ids, picked) if state is not None and ids else ""
            if soft is not None and op == "Move":
                _cell(node, "soft", i).value = float(soft)
        if op == "Loop Cut" and picked and int(row["cuts"]) == 1 and i == _rows(node).size - 1:
            _SLIDING[id(node)] = i     # the loop follows the mouse until a click settles it
        else:
            _SLIDING.pop(id(node), None)
        return True
    if kind == "move":
        pivot, state = _pivot(node, i)
        mesh = _first_mesh(node)
        if pivot is None or mesh is None:
            return False
        local = UsdGeom.Xformable(node.get_stage().GetPrimAtPath(mesh.path)).GetLocalTransformation()
        change = Gf.Matrix4d(value) * local.GetInverse()
        start = _DRAG_START.get(id(node)) or _matrix(_row(node, i), pivot)
        parts = chunk_gizmo.decompose(start * change, pivot=pivot)
        with chunk.change_block():
            for names, part in ((_TRANSLATE, "translate"), (_ROTATE, "rotate"), (_SCALE, "scale")):
                for name, component in zip(names, parts[part]):
                    _cell(node, name, i).value = float(component)
        return True
    return False


# -- keys: Blender's E, S, G, R, X, L over the dots ----------------------------------------

#: What the node says about the keys, under Edit Step (a _-named Label: shown, but not a readout).
SHORTCUTS = ("Over the dots: click pick, Shift add, Ctrl toggle, C brush\n"
             "1 points  2 edges  3 faces\n"
             "E extrude  S scale  G move  R rotate  X delete  F fill\n"
             "M merge  V rip  L loop cut\n"
             "X Y Z lock an axis  click/Enter keep  Esc cancel\n"
             "Wireframe view: dots behind show too")

#: The keys the dots answer. X deletes the pick; X, Y and Z lock a running E, S, G or R to an axis.
KEYS = ["E", "S", "G", "R", "X", "V", "F", "M", "L", "1", "2", "3"]
#: The keys that turn the pick into a step at once, with no drag.
_PICK_KEYS = {"X": "Delete", "V": "Rip", "F": "Fill", "M": "Merge"}
#: 1, 2, 3 pick points, edges or faces from now on, as Blender's select modes.
_MODE_KEYS = {"1": mesh_edit.POINT, "2": mesh_edit.EDGE, "3": mesh_edit.FACE}
#: Not a key on the keyboard: the loop slide a Loop Cut's click starts (gizmo_key_after_pick).
SLIDE = "SLIDE"
_AXIS_KEYS = ["X", "Y", "Z"]
_MODE_OF = {mesh_edit.POINT: "Points", mesh_edit.EDGE: "Edges", mesh_edit.FACE: "Faces"}
# The key drag running on a chunk, {id(chunk): dict}: the step it works on, whether it added
# that step, and the values it changed, to put back when the drag is dropped.
_KEY: dict = {}
# A Loop Cut just cut, {id(chunk): its row}: the host starts its slide (gizmo_key_after_pick).
_SLIDING: dict = {}


def gizmo_keys(node, gizmo):
    kind, _i = _handle_row(gizmo)
    return KEYS if kind == "pick" else []


def _is_selection(row):
    """A Move that moves nothing: only a pick, which E, S and G may turn into their own step."""
    return (row["op"] == "Move" and not row["soft"]
            and all(abs(float(row[n])) < 1e-12 for n in (*_TRANSLATE, *_ROTATE))
            and all(abs(float(row[n]) - 1.0) < 1e-12 for n in _SCALE))


def _is_empty_pick(row):
    return _is_selection(row) and not (row["pick"] or "").strip()


def _carried(node, i):
    """What step i leaves picked, as Blender leaves it after the step, for a key to work on.

    (pick text, at text, element, mask on the mesh after step i, that mesh), or None. After a
    Move its pick, after an Extrude what it made ('extruded'), after a Loop Cut its new edges ('loop_cut').
    """
    result = replay(node)
    if result is None or i + 1 >= len(result.states):
        return None
    row, before, after = _row(node, i), result.states[i], result.states[i + 1]
    if row["op"] == "Move":
        element = _element(row)
        mask = _picked_mask(node, i, before)
        text, at = row["pick"], row["at"]
    else:
        name = {"Extrude": "extruded", "Loop Cut": LOOP_GROUP, "Rip Fill": LINE_GROUP, "Fill": "filled", "Merge": "merged"}.get(row["op"])
        group = after.groups.get(name) if name else None
        if group is None:
            return None
        element, text, at = group.element, name, ""
        mask = mesh_edit.resolve(name, after, element, empty_is_all=False)
    if not np.any(mask):
        return None
    return text, at, element, mask, after


def _middle_and_normal(state, mask, element):
    """The middle of a pick (as a Move pivots) and which way its surface faces, in the mesh's space."""
    points = mesh_edit.convert(state.topo, mask, element, mesh_edit.POINT)
    middle = _move.pivot_of(state.points, points)
    faces = mask if element == mesh_edit.FACE else _faces_touching(state, mask, element)
    normals = state.topo.face_normals(state.points, normalise=False)[faces]
    normal = normals.sum(axis=0) if len(normals) else np.zeros(3)
    length = float(np.linalg.norm(normal))
    return middle, (tuple(float(v) / length for v in normal) if length > 1e-12 else (0.0, 1.0, 0.0))


def _entry(name, j):
    return f"{LIST}.{name}[{j}]"


def _set(node, j, **cells):
    """Set cells of step j, keeping what they were for a dropped drag (unless the drag made the step)."""
    key = _KEY.get(id(node))
    for name, value in cells.items():
        cell = _cell(node, name, j)
        if key is not None and not key["added"]:
            key["saved"].setdefault(name, cell.value)
        cell.value = value


def _new_step(node, op, carried):
    """A step at the end for a key, picking what the last step left picked. Its number.

    A last step that picks nothing (a click on nothing) is taken over, not left behind.
    """
    rows = _rows(node)
    j = rows.size
    if j and _is_empty_pick(_row(node, j - 1)):
        rows.size = j - 1
    j = _add_step(node)
    _KEY[id(node)]["added"] = True
    cells = {"op": op}
    if carried is not None:
        text, at, element = carried[:3]
        cells.update(mode=_MODE_OF[element], pick=text, at=at)
    _set(node, j, **cells)
    node.get_param("active").value = -1
    return j


def _saving(node, spec):
    """A key drag, with what its cells were before it kept: the mouse writes them directly."""
    key = _KEY.get(id(node))
    if spec and key is not None and not key["added"]:
        for entry in spec["params"]:
            name, j = entry[len(LIST) + 1:-1].split("[")
            key["saved"].setdefault(name, _cell(node, name, int(j)).value)
    return spec


def _axis_drag(node, j, key, middle):
    """X, Y or Z during a key drag: lock it to that axis of the mesh. A new drag, or None."""
    row = _row(node, j)
    axis = _AXES[key]
    if row["op"] == "Extrude" and row["direction"] != "Free":
        _set(node, j, direction=key)
        return {"kind": "distance", "params": [_entry("distance", j)], "start": float(row["distance"]),
                "origin": middle, "axis": axis, "label": f"Extrude along {key}", "keys": _AXIS_KEYS}
    k = "XYZ".index(key)
    held = _KEY[id(node)]["key"]
    if held == "G" or (row["op"] == "Extrude" and held == "E"):
        others = {n: 0.0 for n in _TRANSLATE if n != _TRANSLATE[k]}
        _set(node, j, **others)
        return {"kind": "distance", "params": [_entry(_TRANSLATE[k], j)], "start": float(row[_TRANSLATE[k]]),
                "origin": middle, "axis": axis, "label": f"Move along {key}", "keys": _AXIS_KEYS}
    if held == "R":
        start = _KEY[id(node)]["turn_from"]
        _set(node, j, **dict(zip(_ROTATE, start)))
        return {"kind": "rotate", "params": [_entry(n, j) for n in _ROTATE], "start": start,
                "origin": middle, "axis": axis, "label": f"Rotate about {key}", "keys": _AXIS_KEYS}
    if held == "S":
        others = {n: 1.0 for n in _SCALE if n != _SCALE[k]}
        _set(node, j, **others)
        return {"kind": "scale", "params": [_entry(_SCALE[k], j)], "start": float(row[_SCALE[k]]),
                "origin": middle, "label": f"Scale along {key}", "keys": _AXIS_KEYS}
    return None


def _delete_pick(node, i, op="Delete"):
    """X (or V for a Rip, F for a Fill, M for a Merge): delete what the last step leaves picked. A pick that moves nothing becomes the step."""
    rows = _rows(node)
    last = rows.size - 1
    if i != last:
        return
    row = _row(node, last)
    if _is_selection(row) and (row["pick"] or "").strip():
        _cell(node, "op", last).value = op
    else:
        carried = _carried(node, last)
        if carried is None:
            return
        text, at, element = carried[:3]
        j = _add_step(node)
        for name, value in (("op", op), ("mode", _MODE_OF[element]), ("pick", text), ("at", at)):
            _cell(node, name, j).value = value
    node.get_param("active").value = -1


def _switch_mode(node, i, element):
    """1, 2 or 3: pick points, edges or faces from now on. What the last step leaves picked
    comes along as the new kind (the faces' edges, say); the pick step it lands in is the
    last one if that only picks, else a new one after it."""
    rows = _rows(node)
    last = rows.size - 1
    if i != last:
        return
    row = _row(node, last)
    carried = _carried(node, last)
    picked = at = ""
    if carried is not None:
        _text, _at, was, mask, after = carried
        ids = [int(v) for v in np.flatnonzero(mesh_edit.convert(after.topo, mask, was, element))]
        if ids:
            picked = _pick_words(after, element, ids)
            at = _at_text(after, element, ids, picked)
    if not _is_selection(row):
        if row["op"] == "Loop Cut" and not (row["pick"] or "").strip():
            return      # waiting for its edge: always an edge
        last = _add_step(node)
        _cell(node, "op", last).value = "Move"
    for name, value in (("mode", _MODE_OF[element]), ("pick", picked), ("at", at)):
        _cell(node, name, last).value = value
    node.get_param("active").value = -1


def _loop_middle(state, edges, position):
    """The middle of the loop a cut across `edges` at `position` makes, or None."""
    made = _cut.loop_cut(state, edges, 1, position)
    if made is None or not made[1]:
        return None
    edit, pairs = made
    return np.asarray(edit.points, dtype=np.float64)[np.unique(np.asarray(pairs, dtype=np.int64))].mean(axis=0)


def _slide(node, state):
    """The slide after a Loop Cut's click, as Blender's: the mouse moves Position along the
    edges, a click settles it, Esc puts it back. A distance drag whose axis is the way the loop
    goes from Position 0 to 1, so one unit of it is the whole edge."""
    j = _SLIDING.pop(id(node), None)
    if j is None or j != _rows(node).size - 1 or _row(node, j)["op"] != "Loop Cut":
        _KEY.pop(id(node), None)
        return None
    row = _row(node, j)
    _result, before = _before(node, j)
    if before is None:
        _KEY.pop(id(node), None)
        return None
    text = _pick_text(row, before, [])
    element = mesh_edit.POINT if text.lstrip().startswith("points ") else _element(row)
    mask = mesh_edit.resolve(text, before, element, empty_is_all=False)
    if element != mesh_edit.EDGE:
        mask = mesh_edit.convert(before.topo, mask, element, mesh_edit.EDGE)
    edges = [int(e) for e in np.flatnonzero(mask)]
    near, far = (_loop_middle(before, edges, t) for t in (0.25, 0.75)) if edges else (None, None)
    if near is None or far is None:
        _KEY.pop(id(node), None)
        return None
    state["row"] = j
    position = float(row["position"])
    origin = near + (far - near) * (position - 0.25) / 0.5
    return {"kind": "distance", "params": [_entry("position", j)], "start": position,
            "origin": tuple(origin), "axis": tuple((far - near) / 0.5), "label": "Slide", "keys": []}


def gizmo_key_after_pick(node, gizmo):
    """The key drag a click starts by itself: the slide after a Loop Cut's cut, or None."""
    return SLIDE if id(node) in _SLIDING else None


def gizmo_key(node, gizmo, key):
    """A key over the dots, as in Blender's edit mode: what it does, and what the mouse drags now.

    E extrudes what the step leaves picked (a pick, an extrude's top), out along its normal;
    S scales it (an extrude's top by Extrude Scale); G moves it; R turns it round the line of
    sight; X deletes it; V rips it; F fills it; M merges it; L starts a Loop Cut (hover an edge to see the loop, click to cut, then
    the loop slides with the mouse until a click; its new edges stay picked). X, Y, Z lock a
    running E, S, G or R to the mesh's axis. A Move that moves nothing is only a pick, so E, S, G and R take it
    over rather than add a step after it.
    """
    kind, i = _handle_row(gizmo)
    if kind != "pick" or i is None:
        return None
    if key != SLIDE:
        _SLIDING.pop(id(node), None)     # a key instead of the slide: the cut stays where it is
    running = _KEY.get(id(node))
    if key in _AXIS_KEYS and running:
        return _saving(node, _axis_drag(node, running["row"], key, running["middle"]))
    if key not in (*KEYS, SLIDE) or i >= _rows(node).size:
        return None
    if key in _PICK_KEYS or key in _MODE_KEYS:
        with chunk.change_block():
            if key in _PICK_KEYS:
                _delete_pick(node, i, _PICK_KEYS[key])
            else:
                _switch_mode(node, i, _MODE_KEYS[key])
        return None
    _KEY[id(node)] = state = {"key": key, "row": None, "added": False, "saved": {},
                              "active": int(node.get_param("active").value), "middle": (0.0, 0.0, 0.0)}
    with chunk.change_block():
        return _saving(node, _key_step(node, key, i, state))


def _key_step(node, key, i, state):
    """gizmo_key's change for E, S, G, R, L or the slide on step i, and the drag after it."""
    if key == SLIDE:
        return _slide(node, state)
    if key == "L":
        # A Loop Cut step waiting for its edge (Blender's Ctrl+R): hovering an edge shows the
        # loop, a click cuts it, and its new edges stay picked for S, G and R. No drag.
        last = _rows(node).size - 1
        if not (last >= 0 and _row(node, last)["op"] == "Loop Cut" and not (_row(node, last)["pick"] or "").strip()):
            _new_step(node, "Loop Cut", None)
        _KEY.pop(id(node), None)
        return None
    row = _row(node, i)
    carried = _carried(node, i)
    if carried is None or i != _rows(node).size - 1:
        _KEY.pop(id(node), None)
        return None
    text, _at, element, mask, after = carried
    middle, normal = _middle_and_normal(after, mask, element)
    if _is_selection(row):
        # The pick is the step: E, S, G, R become it. Its mesh is the one before it, the same.
        middle, normal = _middle_and_normal(_before(node, i)[1], mask, element)
    state["middle"] = middle
    reuse = (_is_selection(row) or (key == "S" and row["op"] == "Extrude")
             or (key in ("G", "R") and row["op"] == "Move"))
    if reuse:
        j = state["row"] = i
        if key == "E":
            _set(node, j, op="Extrude", mode=_MODE_OF[element], direction="Normal", distance=0.0)
    else:
        j = state["row"] = _new_step(node, "Extrude" if key == "E" else "Move", carried)
        if key == "E":
            _set(node, j, direction="Normal", distance=0.0)
    row = _row(node, j)
    if key == "E":
        return {"kind": "distance", "params": [_entry("distance", j)], "start": 0.0, "origin": middle,
                "axis": normal, "label": "Extrude", "keys": _AXIS_KEYS}
    if key == "S":
        if row["op"] == "Extrude" and row["direction"] != "Free":
            return {"kind": "scale", "params": [_entry("end_scale", j)], "start": float(row["end_scale"]),
                    "origin": middle, "label": "Scale", "keys": []}
        _set(node, j, **{n: 1.0 for n in _SCALE})
        return {"kind": "scale", "params": [_entry(n, j) for n in _SCALE], "start": 1.0, "origin": middle,
                "label": "Scale", "keys": _AXIS_KEYS}
    if key == "R":
        start = state["turn_from"] = tuple(float(row[n]) for n in _ROTATE)
        return {"kind": "rotate", "params": [_entry(n, j) for n in _ROTATE], "start": start,
                "origin": middle, "label": "Rotate", "keys": _AXIS_KEYS}
    return {"kind": "move", "params": [_entry(n, j) for n in _TRANSLATE],
            "start": tuple(float(row[n]) for n in _TRANSLATE), "origin": middle, "label": "Move",
            "keys": _AXIS_KEYS}


def gizmo_key_done(node, gizmo, key, accepted):
    """A key drag kept stays as it is; one dropped takes its step away or puts the values back."""
    state = _KEY.pop(id(node), None)
    if state is None or accepted or state["row"] is None:
        return
    with chunk.change_block():
        if state["added"]:
            rows = _rows(node)
            if rows.size == state["row"] + 1:
                rows.size = state["row"]
            if "applied" in state:      # the steps it put into the mesh are steps again
                node.get_param(LATEST).value, was = state["applied"]
                rows.size = len(was)
                for i, row in enumerate(was):
                    for name, value in row.items():
                        _cell(node, name, i).value = value
        else:
            for name, value in state["saved"].items():
                _cell(node, name, state["row"]).value = value
        node.get_param("active").value = state["active"]


# -- buttons ---------------------------------------------------------------------------


#: The buttons that act on what is picked, as their keys do: the rest start a step to pick on.
_ON_PICK = ("Extrude", "Delete", "Rip", "Rip Fill", "Fill", "Merge")


def _adder(op):
    def add(owner, notice, sender):
        rows = _rows(owner)
        last = rows.size - 1
        with chunk.change_block():
            if op in _ON_PICK and last >= 0:
                if _is_selection(_row(owner, last)) and (_row(owner, last)["pick"] or "").strip():
                    # The pick becomes the step, as E makes it an extrude.
                    _cell(owner, "op", last).value = op
                    owner.get_param("active").value = -1
                    return
                carried = _carried(owner, last)
                if carried is not None:
                    text, at, element = carried[:3]
                    j = _add_step(owner)
                    for name, value in (("op", op), ("mode", _MODE_OF[element]), ("pick", text), ("at", at)):
                        _cell(owner, name, j).value = value
                    owner.get_param("active").value = -1
                    return
            # Nothing picked to act on: a pick step (for these, press the button again once
            # something is picked), or the step itself for Move and Loop Cut, whose click is
            # what they do. A last step that picks nothing is taken over.
            if last >= 0 and _is_empty_pick(_row(owner, last)):
                rows.size = last
            j = _add_step(owner)
            _cell(owner, "op", j).value = "Move" if op in _ON_PICK else op
            owner.get_param("active").value = -1
    add.__name__ = f"_add_{op.lower().replace(' ', '_')}"
    return add


_ADD = {op: _adder(op) for op in OPS}


def _remove_last(owner, notice, sender):
    rows = _rows(owner)
    if rows.size:
        rows.size = rows.size - 1


def _apply(owner, notice, sender):
    """Apply: the steps go into the mesh, and what the last one left picked stays picked."""
    rows = _rows(owner)
    if not rows.size:
        return
    chunk_cook.pull(owner)      # a script's rows, not cooked yet
    carried = _carried(owner, rows.size - 1)
    with chunk.change_block():
        if not _apply_steps(owner):
            return
        j = _add_step(owner)
        if carried is not None:
            text, at, element = carried[:3]
            for name, value in (("mode", _MODE_OF[element]), ("pick", text), ("at", at)):
                _cell(owner, name, j).value = value
        owner.get_param("active").value = -1


def _start_over(owner, notice, sender):
    with chunk.change_block():
        _rows(owner).size = 0
        owner.get_param(LATEST).value = ""


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Edit Mesh")
    buttons = {op: chunk.Button(f"add_{op.lower().replace(' ', '_')}", f"+ {op}") for op in OPS}
    remove = chunk.Button("remove_last", "Remove Last")
    apply = chunk.Button("apply", "Apply", tooltip="Put the steps into the mesh now. The next edit does it by itself,\n"
                                                   "unless Keep Steps is on.")
    start_over = chunk.Button("start_over", "Start Over", tooltip="Drop every edit and begin again from the mesh above.")
    latest = chunk.LineEdit(LATEST, "Latest Mesh", tooltip="The mesh with every edit applied so far.")
    latest.set_state(chunk.ChunkFlags.State.HIDDEN)
    # Each step folds to one line (FOLD_ROWS, where this usd_chunks has it): a model is dozens of steps.
    fold = getattr(chunk.ChunkFlags.GroupFlags, "FOLD_ROWS", chunk.ChunkFlags.GroupFlags.NONE)
    steps = chunk.ListGroup(LIST, "Steps", tooltip="The edit in work. The next one puts it into the mesh, unless Keep Steps\n"
                                    "is on: then every edit stays a row, done in order on each cook.",
                            flags=chunk.ChunkFlags.GroupFlags.LABELED | chunk.ChunkFlags.GroupFlags.FRAMED
                            | chunk.ChunkFlags.GroupFlags.LIST | chunk.ChunkFlags.GroupFlags.COLLAPSABLE
                            | fold)
    columns = [
        chunk.Menu("op", "Op", menu_items=OPS, default_value="Move"),
        chunk.Menu("mode", "Mode", menu_items=MODES, default_value="Auto",
                   tooltip="What the step picks, as Blender's 1, 2, 3: Points, Edges or Faces.\n"
                           "Auto: faces for Extrude and Delete, points for Move and Loop Cut."),
        chunk.LineEdit("pick", "Pick", tooltip="What the step works on: 'points 3 7', 'faces 0-3', a group name.\n"
                                                "Clicking dots in the viewport writes it."),
        chunk.LineEdit("at", "At", tooltip="Where a clicked pick's elements were, to find them again when a step\n"
                                            "above changes the mesh. Written by the viewport."),
    ]
    for names, default, lo, hi in ((_TRANSLATE, 0.0, -100.0, 100.0), (_ROTATE, 0.0, -180.0, 180.0),
                                   (_SCALE, 1.0, 0.0, 10.0)):
        columns += [chunk.Slider(n, n.upper(), default_value=default, min_value=lo, max_value=hi) for n in names]
    columns += [
        chunk.Slider("soft", "Soft Radius", default_value=0.0, min_value=0.0, max_value=10.0,
                     tooltip="Move: points this far from the pick follow, less and less."),
        chunk.Menu("direction", "Direction", menu_items=DIRECTIONS, default_value="Normal",
                   tooltip="Extrude: which way the new part goes. Normal: out from the surface.\n"
                           "X, Y, Z: along the mesh's own axis, by Distance (Blender's E then Z).\n"
                           "Free: placed by Translate, Rotate and Scale, with a transform handle."),
        chunk.Slider("distance", "Distance", default_value=0.1, min_value=-10.0, max_value=10.0,
                     tooltip="Extrude: how far out (negative goes in, or back along the axis).\n"
                             "Rip Fill: how wide the picked edges open.\n"
                             "Merge By Distance: how near two points must be to become one."),
        chunk.Slider("inset", "Inset", default_value=0.0, min_value=0.0, max_value=10.0,
                     tooltip="Extrude: how far the top's border shrinks in (faces)."),
        chunk.Slider("end_scale", "Extrude Scale", default_value=1.0, min_value=0.0, max_value=10.0,
                     tooltip="Extrude: sizes the new part about its middle, as E then S\n"
                             "(Normal, X, Y, Z; a Free extrude uses SX, SY, SZ)."),
        chunk.Slider("cuts", "Cuts", default_value=1, min_value=1, max_value=32, is_int=True,
                     tooltip="Loop Cut: how many loops."),
        chunk.Slider("position", "Position", default_value=0.5, min_value=0.0, max_value=1.0,
                     tooltip="Loop Cut: where one loop goes along the edge."),
        chunk.Slider("sharpness", "Sharpness", default_value=10.0, min_value=0.0, max_value=10.0,
                     tooltip="Crease: how sharp the picked edges stay when the mesh is subdivided,\n"
                             "as Blender's Shift+E: 0 smooth (takes a crease off), 1 to 10 sharper and sharper\n"
                             "(each level of subdivision uses up 1; 10 is a hard edge)."),
        chunk.Menu("merge", "Merge", menu_items=MERGES, default_value=MERGES[0],
                   tooltip="Merge: At Center, all the picked points into one. Collapse, each connected run of\n"
                           "picked edges into a point of its own. By Distance, picked points nearer than Distance."),
    ]
    steps.add_params(columns)
    steps.size = 0
    if fold:
        steps.set_state(chunk.ChunkFlags.State.COLLAPSED)   # folded to start with: the network shows the node
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.Slider("active", "Edit Step", default_value=-1, min_value=-1, max_value=200, is_int=True,
                     flags=_LABELED, tooltip="The step the viewport shows and edits. -1: the last one."),
        # "_": help for a person at the node, not a readout: agents reading the status skip _-names.
        chunk.Label("_shortcuts", "", default_value=SHORTCUTS),
        *buttons.values(), remove, apply, start_over,
        chunk.Checkbox(KEEP, "Keep Steps", default_value=False,
                       tooltip="Off: the node holds the latest mesh and only the edit in work. Undo takes edits back.\n"
                               "On: every edit stays a step, done again on each cook, so a change above comes\n"
                               "through. Pick by group name then: numbers land on other points once a step\n"
                               "above them changes the mesh."),
        steps, latest,
        chunk.Label("readout", "", default_value=""),
    ])
    for op, button in buttons.items():
        chunk_api.add_callback(_ADD[op], sender=button)
    chunk_api.add_callback(_remove_last, sender=remove)
    chunk_api.add_callback(_apply, sender=apply)
    chunk_api.add_callback(_start_over, sender=start_over)
    # The rows' headers follow their steps as they load and change, not only when it cooks.
    chunk_api.add_callback(_relabel, sender=steps, notice_alias=chunk.ChunkNoticeAlias.GROUP_CHANGED)
    chunk_api.add_callback(_drag_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_drag_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        waits_for_wiring=True,
        category=chunk.StandardCategory.MODELLING,
        icon="move",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Box modelling as in Blender's edit mode, on the latest mesh: move, extrude, loop cut.

        Model any shape no chunk makes from a Cube: a stool, a bottle, a banana. The node holds
        the mesh as it is now; Steps is the edit in work. Over the dots, E extrudes, S scales,
        G moves, R rotates, X deletes, 1/2/3 pick points/edges/faces, L loop-cuts (slide,
        click); X/Y/Z lock a running drag to an axis.

        Agents and scripts write the steps as rows: steps=[{"op": "Extrude", "pick": "top",
        "distance": 0.3, "end_scale": 0.6}, {"op": "Extrude", "pick": "extruded", ...}].
        Name faces first with Select (Facing) and pick them by group name.

        Each row of Steps is one edit, done in order on what the rows above left, so an
        extrude's new faces ('extruded', 'extrude_sides') are there for the next step. In the
        viewport a new edit puts the ones before it into the mesh; undo takes them back. From a
        script press Apply for that, then write the next steps: one node for a whole model. Keep
        Steps keeps every edit as a row, for a model whose first mesh will still change. Add
        steps with the + buttons. Each step picks Points, Edges or Faces (its Mode; Auto:
        faces for Extrude and Delete). In the viewport the step being edited (Edit Step, -1
        the last) shows its mesh as dots on points, edge middles or face middles: click to
        pick (Shift adds, Ctrl toggles). Extrude goes along the normals or the mesh's X, Y or
        Z by Distance, with an Extrude Scale (E then S), or Free with a transform handle;
        edges extrude as a strip of quads. A Move step has a transform handle on its pick and
        a ring for Soft Radius. Loop Cut cuts across a picked edge.

        A clicked pick keeps where its elements were: when a step above changes the mesh,
        it finds them again by position and says so.
        """,
    )
