"""Edit Mesh chunk: hand edits on one mesh, as a stack of steps -- move, extrude, delete, loop cut.

What an edit mode does, kept as a list: each row of Steps is one edit, replayed in order on
every cook, on the mesh as the steps before it left it. So an extrude's new faces are there for
the next step to pick, and the whole stack saves with the scene, undoes, and reads as text.

  - Move: the picked points (or the points of picked faces or edges) by Translate, Rotate and
    Scale about their middle, with a Soft Radius falloff round them.
  - Extrude: the picked faces out by Distance, with an Inset. The new top and sides are the
    groups 'extruded' and 'extrude_sides', for the next step to pick by name.
  - Delete: the picked faces, and the points only they used.
  - Loop Cut: loops across the edge between two picked points, Cuts of them at Position.

**In the viewport**, with the chunk selected, the step being edited (Edit Step; -1 is the last)
shows its mesh as edges and dots -- points, or a dot in the middle of each face for Extrude and
Delete. Click a dot to pick it, Shift adds, Ctrl toggles; C brushes dots in (Ctrl takes out). A Move step also has a transform handle on
its pick and a ring round it for Soft Radius.

**Picks survive edits above them.** A pick is kept as numbers ('points 3 7', 'faces 12-15'),
and with it the mesh's size and where the picked elements were. When a step above changes the
mesh's topology, the numbers no longer mean the same points; the step then finds its elements
again by where they were, and says so in the readout. Typed picks and group names are taken
as they are.
"""

from __future__ import annotations

import importlib.util
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom
from scipy.spatial import cKDTree

from usd_chunks import chunk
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
OPS = ["Move", "Extrude", "Delete", "Loop Cut"]
#: Steps whose dots are faces (a dot in the middle of each), not points.
FACE_OPS = ("Extrude", "Delete")
_TRANSLATE = ("tx", "ty", "tz")
_ROTATE = ("rx", "ry", "rz")
_SCALE = ("sx", "sy", "sz")
#: A re-found element further than this share of the mesh's size from where it was is not it.
REFIND_TOLERANCE = 0.25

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
    return State(mesh.topo, np.asarray(mesh.points, dtype=np.float64), dict(mesh.groups))


def _after(state, edit):
    """The State an Edit leaves, with every group carried across and the edit's own added."""
    topo = edit.topo
    groups = mesh_edit.carry_groups(state, edit, topo)
    groups.update(edit.groups)
    return State(topo, np.asarray(edit.points, dtype=np.float64), groups)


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
    )


# -- rows ------------------------------------------------------------------------


def _rows(node):
    return node.get_param(LIST, chunk.is_inst(chunk.ListGroup))


def _cell(node, name, i):
    return _rows(node).get_indexed_param(name, i)


def _row(node, i):
    """One step's values, as a dict."""
    names = ("op", "pick", "at", *_TRANSLATE, *_ROTATE, *_SCALE, "soft", "distance", "inset", "cuts", "position")
    return {n: _cell(node, n, i).value for n in names}


def _active(node):
    """The step the viewport edits: Edit Step, or the last one when it is -1 (or past the end)."""
    n = _rows(node).size
    if not n:
        return None
    i = int(node.get_param("active").value)
    return n - 1 if i < 0 or i >= n else i


def _element(op):
    return mesh_edit.FACE if op in FACE_OPS else mesh_edit.POINT


def _dots(state, op):
    """Where a step's dots go: its mesh's points, or its faces' middles."""
    return state.centroids() if op in FACE_OPS else state.points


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


def _at_text(state, op, ids, text):
    """What a pick keeps to find its elements again: the mesh's size, the pick, and where they were."""
    where = _dots(state, op)[np.asarray(sorted(ids), dtype=np.int64)] if len(ids) else np.zeros((0, 3))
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
    dots = _dots(state, row["op"])
    if not len(dots):
        return text
    distance, ids = cKDTree(dots).query(where)
    size = float(np.linalg.norm(np.ptp(dots, axis=0))) or 1.0
    if np.max(distance) > REFIND_TOLERANCE * size:
        raise mesh_edit.SelectionError("its picked elements are no longer there (a step above changed the mesh)")
    notes.append("re-found its pick")
    return mesh_edit.compact_text(_element(row["op"]), ids)


# -- one step --------------------------------------------------------------------


def _step(state, row, notes):
    """The Edit one step makes on `state`, or None when it does nothing.

    Raises:
        mesh_edit.SelectionError: Its pick does not fit the mesh.
    """
    op = row["op"]
    text = _pick_text(row, state, notes)
    if op == "Move":
        mask = mesh_edit.resolve(text, state, mesh_edit.POINT, empty_is_all=False)
        if not mask.any():
            notes.append("nothing picked")
            return None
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
        mask = mesh_edit.resolve(text, state, mesh_edit.FACE, empty_is_all=False)
        if not mask.any():
            notes.append("nothing picked")
            return None
        notes.append(f"extruded {mesh_edit.describe(mask, mesh_edit.FACE)}")
        return mesh_edit.extrude_faces(state.topo, state.points, mask, distance=float(row["distance"]),
                                       inset=float(row["inset"]))
    if op == "Delete":
        mask = mesh_edit.resolve(text, state, mesh_edit.FACE, empty_is_all=False)
        if not mask.any():
            notes.append("nothing picked")
            return None
        if mask.all():
            raise mesh_edit.SelectionError("it would delete every face")
        notes.append(f"deleted {mesh_edit.describe(mask, mesh_edit.FACE)}")
        return mesh_edit.keep_faces(state, ~mask)
    if op == "Loop Cut":
        points = mesh_edit.resolve(text, state, mesh_edit.POINT, empty_is_all=False)
        edges = np.flatnonzero(mesh_edit.convert(state.topo, points, mesh_edit.POINT, mesh_edit.EDGE))
        if not len(edges):
            notes.append("pick two neighbouring points: the edge to cut across")
            return None
        made = _cut.loop_cut(state, [int(e) for e in edges], int(row["cuts"]), float(row["position"]))
        if made is None:
            notes.append("no quads across that edge")
            return None
        notes.append(f"cut {int(row['cuts'])} loop{'' if int(row['cuts']) == 1 else 's'} across "
                     f"{len(edges)} edge{'' if len(edges) == 1 else 's'}")
        return made[0]
    return None


# -- the whole stack ------------------------------------------------------------------


@dataclass
class Replay:
    states: list            # the mesh before each step, and after the last
    edit: object            # every step as one Edit, or None when nothing changed
    notes: list             # per step, what it did or why it did not


def _first_mesh(node):
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    return meshes[0] if meshes else None


def replay(node, mesh=None):
    """Every step, in order, on the mesh above. Kept until a row or the mesh changes."""
    mesh = mesh or _first_mesh(node)
    if mesh is None:
        return None
    n = _rows(node).size
    rows = [_row(node, i) for i in range(n)]
    key = (str(mesh.path), repr(rows), zlib.crc32(np.ascontiguousarray(mesh.points).tobytes()),
           mesh.topo.n_points, mesh.topo.n_faces)
    cached = _REPLAYS.get(id(node))
    if cached is not None and cached[0] == key:
        return cached[1]
    state = _state(mesh)
    states, notes, total = [state], [], None
    for i, row in enumerate(rows):
        said = []
        try:
            edit = _step(state, row, said)
        except (mesh_edit.SelectionError, ValueError, IndexError) as exc:
            edit = None
            said.append(f"skipped: {exc}")
        if edit is not None:
            state = _after(state, edit)
            total = edit if total is None else _then(total, edit)
        states.append(state)
        notes.append(f"{i} {row['op']}: " + ", ".join(said))
    result = Replay(states, total, notes)
    _REPLAYS[id(node)] = (key, result)
    return result


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    mesh = _first_mesh(node)
    if mesh is None:
        readout.value = "pick a mesh"
        return
    result = replay(node, mesh)
    if result.edit is not None:
        edit = result.edit
        edit.groups = dict(result.states[-1].groups)
        mesh_edit.author_edit(node.get_stage(), mesh, edit)
    readout.value = "; ".join(result.notes) if result.notes else "no steps: add one"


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
    op = _cell(node, "op", i).value
    pick = [f"{LIST}.pick[{i}]"] + ([f"{LIST}.soft[{i}]"] if op == "Move" else [])
    out = [chunk.Gizmo(f"pick_{i}", type="points", label=f"Step {i} {op}", anchor="prim_path", driver=pick,
                       editmode="onChunkSelection")]
    if op == "Move":
        out.append(chunk.Gizmo(f"move_{i}", type="transform", label=f"Step {i} Move", anchor="prim_path",
                               driver=[f"{LIST}.{n}[{i}]" for n in (*_TRANSLATE, *_ROTATE, *_SCALE)]))
    return out


def _before(node, i):
    result = replay(node)
    return (result, result.states[i]) if result is not None and i < len(result.states) else (None, None)


def _picked_mask(node, i, state):
    row = _row(node, i)
    try:
        text = _pick_text(row, state, [])
        if row["op"] in FACE_OPS:
            return mesh_edit.resolve(text, state, mesh_edit.FACE, empty_is_all=False)
        return mesh_edit.resolve(text, state, mesh_edit.POINT, empty_is_all=False)
    except (mesh_edit.SelectionError, ValueError, IndexError):
        return np.zeros(state.topo.n_faces if row["op"] in FACE_OPS else state.topo.n_points, dtype=bool)


def gizmo_points(node, gizmo):
    """The dots for a step: its mesh as the steps above left it -- a Move's riding its move."""
    kind, i = _handle_row(gizmo)
    if kind != "pick" or i is None:
        return None
    result, state = _before(node, i)
    if state is None:
        return None
    op = _row(node, i)["op"]
    if op == "Move":
        return result.states[i + 1].points if state.topo.n_points == result.states[i + 1].topo.n_points \
            else state.points
    return _dots(state, op)


def gizmo_edges(node, gizmo):
    """The step's mesh as edges under its dots: as the steps above left it, a Move's riding its move."""
    kind, i = _handle_row(gizmo)
    if kind != "pick" or i is None:
        return None
    result, state = _before(node, i)
    if state is None:
        return None
    after = result.states[i + 1]
    moving = _row(node, i)["op"] == "Move" and after.topo.n_points == state.topo.n_points
    return (after.points if moving else state.points), state.topo.edges


def gizmo_picked(node, gizmo):
    kind, i = _handle_row(gizmo)
    if kind != "pick" or i is None:
        return None
    _result, state = _before(node, i)
    if state is None:
        return None
    return np.flatnonzero(_picked_mask(node, i, state))


def _pivot(node, i):
    """A Move step's pivot (the middle of its pick, before the move) and its state, or (None, None)."""
    _result, state = _before(node, i)
    if state is None:
        return None, None
    mask = _picked_mask(node, i, state)
    return _move.pivot_of(state.points, mask), state


def gizmo_offset(node, gizmo):
    """A Move step's handle sits on its pick, where the move has taken it."""
    kind, i = _handle_row(gizmo)
    if kind != "move" or i is None:
        return None
    pivot, _state_ = _pivot(node, i)
    if pivot is None:
        return None
    return tuple(_matrix(_row(node, i), pivot).Transform(Gf.Vec3d(*pivot)))


def _drag_started(owner, notice, sender):
    i = _active(owner)
    if i is not None and _cell(owner, "op", i).value == "Move":
        pivot, _state_ = _pivot(owner, i)
        if pivot is not None:
            _DRAG_START[id(owner)] = _matrix(_row(owner, i), pivot)


def _drag_finished(owner, notice, sender):
    _DRAG_START.pop(id(owner), None)


def gizmo_changed(node, gizmo, value):
    """A pick: written as selection text for the step, with what finds it again. A Move's handle:
    turned into its Translate, Rotate and Scale about the pick."""
    kind, i = _handle_row(gizmo)
    if kind is None or i is None or i >= _rows(node).size:
        return False
    if kind == "pick":
        text, soft = (value[0], value[1]) if isinstance(value, (list, tuple)) else (value, None)
        _result, state = _before(node, i)
        op = _cell(node, "op", i).value
        ids = chunk_gizmo.parse_points(str(text))
        picked = mesh_edit.compact_text(_element(op), ids) if ids else ""
        with chunk.change_block():
            _cell(node, "pick", i).value = picked
            _cell(node, "at", i).value = _at_text(state, op, ids, picked) if state is not None and ids else ""
            if soft is not None and op == "Move":
                _cell(node, "soft", i).value = float(soft)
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


# -- buttons ---------------------------------------------------------------------------


def _adder(op):
    def add(owner, notice, sender):
        rows = _rows(owner)
        rows.size = rows.size + 1
        _cell(owner, "op", rows.size - 1).value = op
        owner.get_param("active").value = -1
    add.__name__ = f"_add_{op.lower().replace(' ', '_')}"
    return add


_ADD = {op: _adder(op) for op in OPS}


def _remove_last(owner, notice, sender):
    rows = _rows(owner)
    if rows.size:
        rows.size = rows.size - 1


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Edit Mesh")
    buttons = {op: chunk.Button(f"add_{op.lower().replace(' ', '_')}", f"+ {op}") for op in OPS}
    remove = chunk.Button("remove_last", "Remove Last")
    steps = chunk.ListGroup(LIST, "Steps", tooltip="One edit per row, done in order on what the rows above left.")
    columns = [
        chunk.Menu("op", "Op", menu_items=OPS, default_value="Move"),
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
        chunk.Slider("distance", "Distance", default_value=0.1, min_value=-10.0, max_value=10.0,
                     tooltip="Extrude: how far out (negative goes in)."),
        chunk.Slider("inset", "Inset", default_value=0.0, min_value=0.0, max_value=10.0,
                     tooltip="Extrude: how far the top's border shrinks in."),
        chunk.Slider("cuts", "Cuts", default_value=1, min_value=1, max_value=32, is_int=True,
                     tooltip="Loop Cut: how many loops."),
        chunk.Slider("position", "Position", default_value=0.5, min_value=0.0, max_value=1.0,
                     tooltip="Loop Cut: where one loop goes along the edge."),
    ]
    steps.add_params(columns)
    steps.size = 0
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.Slider("active", "Edit Step", default_value=-1, min_value=-1, max_value=200, is_int=True,
                     flags=_LABELED, tooltip="The step the viewport shows and edits. -1: the last one."),
        *buttons.values(), remove, steps,
        chunk.Label("readout", "", default_value=""),
    ])
    for op, button in buttons.items():
        chunk_api.add_callback(_ADD[op], sender=button)
    chunk_api.add_callback(_remove_last, sender=remove)
    chunk_api.add_callback(_drag_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_drag_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="move",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Hand edits on one mesh as a stack of steps: move, extrude, delete, loop cut.

        Each row of Steps is one edit, done in order on what the rows above left, so an
        extrude's new faces ('extruded', 'extrude_sides') are there for the next step. Add
        steps with the + buttons. In the viewport the step being edited (Edit Step, -1 the
        last) shows its mesh as dots -- points, or face middles for Extrude and Delete:
        click to pick (Shift adds, Ctrl toggles). A Move step has a transform handle on its
        pick and a ring for Soft Radius. Loop Cut cuts across the edge between two picked
        points.

        A clicked pick keeps where its elements were: when a step above changes the mesh,
        it finds them again by position and says so.
        """,
    )
