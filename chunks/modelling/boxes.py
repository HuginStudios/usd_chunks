"""Boxes chunk: many boxes in one chunk, each given by its corners, so a carcass is a table, not a script.

A wardrobe is its sides, top, bottom, back, partitions, shelves, drawer fronts and doors: thirty-odd
boards, each a box between two corners. With Cube each needs a size, a centre worked out from the
corners, and a Transform. Here each is one row: `x0 y0 z0 x1 y1 z1` (any two opposite corners, in any
order), optionally named first, `door_l: -0.5 0 0.2 -0.48 1.9 0.6`. Rows are separated by ';' or new
lines; '#' starts a comment.

A row can repeat and mirror itself: `shelf: -0.48 0.3 0 0.48 0.32 0.5 * 6 step 0 0.3 0` is six shelves
0.3 apart (shelf0 ... shelf5), each the one before moved by the step; `side: 0.48 0 0 0.5 2 0.5 mirror x`
is the right side and its twin on the left (side_m), mirrored across x = 0 ('about c' for another plane).
Both together: a column of drawers on each side. `shelf: -0.48 0 0 0.48 0.02 0.5 at y 0.06 0.37 0.83`
puts the shelf, as thick as its row says, with its underside at each of those heights.

Output: one mesh with a face group per box (box0, box1, ... or the row's name), or, with Separate, a
mesh prim per box under Prim Path (named by the row's name, else box0, ...), so each can take its own
material, joint or Attach. Translate and Rotate place the whole set as it is made.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, Vt

from usd_chunks import chunk

for _name in ("mesh_edit", "shapes"):
    if _name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_name, Path(__file__).with_name(f"{_name}.py"))
        sys.modules[_name] = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(sys.modules[_name])
mesh_edit = sys.modules["mesh_edit"]
shapes = sys.modules["shapes"]

# Under usd_chunks, whose handler prints: a warning here reaches the script that ran the chunk.
logger = logging.getLogger(f"usd_chunks.{__name__}")
_LABELED = chunk.ChunkFlags.ParamFlags.LABELED
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_NAME = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:")
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_REPEAT = re.compile(rf"\*\s*(\d+)(?:\s+step\s+({_NUM})\s+({_NUM})\s+({_NUM}))?")
_AT = re.compile(rf"\bat\s+([xyz])((?:\s+{_NUM})+)", re.IGNORECASE)
_MIRROR = re.compile(rf"\bmirror\s+([xyz])(?:\s+about\s+({_NUM}))?", re.IGNORECASE)

#: A unit box's 8 corners (0/1 per axis) and its 6 quads, wound outward.
_CORNERS = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], dtype=np.float64)
_QUADS = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]


class BoxesError(ValueError):
    """The table of boxes can't be read."""


def parse(text: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """[(name or '', low corner, high corner)] from rows of

        name: x0 y0 z0 x1 y1 z1 [* N step dx dy dz | at y v1 v2 ...] [mirror x|y|z [about c]]

    '* N step ...' makes N boxes, each the one before moved by the step (named name0, name1, ...);
    'at y v1 v2 ...' makes one per value, its low face on that axis at the value (uneven spacing);
    'mirror x about c' adds each box's twin mirrored across the plane x = c (named name_m)."""
    rows = []
    for k, raw in enumerate(re.split(r"[;\n]", text or "")):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = _NAME.match(line)
        name = m.group(1) if m else ""
        body = line[m.end():] if m else line
        count, step = 1, np.zeros(3)
        rm = _REPEAT.search(body)
        if rm:
            count = int(rm.group(1))
            if count < 1:
                raise BoxesError(f"row {k + 1} ({name or line[:40]!r}): '* N' needs N of 1 or more")
            if count > 1 and rm.group(2) is None:
                raise BoxesError(f"row {k + 1} ({name or line[:40]!r}): '* {count}' needs a 'step dx dy dz'")
            if rm.group(2) is not None:
                step = np.array([float(rm.group(i)) for i in (2, 3, 4)])
            body = body[:rm.start()] + body[rm.end():]
        at = _AT.search(body)
        places = None
        if at:
            if rm:
                raise BoxesError(f"row {k + 1} ({name or line[:40]!r}): give either '* N step' or 'at', not both")
            places = ("xyz".index(at.group(1).lower()), [float(v) for v in _NUMBER.findall(at.group(2))])
            body = body[:at.start()] + body[at.end():]
        mm = _MIRROR.search(body)
        mirror = None
        if mm:
            mirror = ("xyz".index(mm.group(1).lower()), float(mm.group(2) or 0.0))
            body = body[:mm.start()] + body[mm.end():]
        values = [float(v) for v in _NUMBER.findall(body)]
        if len(values) != 6:
            raise BoxesError(f"row {k + 1} ({line[:40]!r}): a box is six numbers, x0 y0 z0 x1 y1 z1 "
                             "(then '* N step dx dy dz' and 'mirror x about c', if any)")
        rows += expand(name, values[:3], values[3:], count, step, places, mirror, f"row {k + 1}")
    return rows


def expand(name, a, b, count=1, step=(0.0, 0.0, 0.0), places=None, mirror=None, where="a row"):
    """[(name, low, high)] of one row: its box, repeated by a step or at listed places, and mirrored.
    places: (axis index, [values]); mirror: (axis index, plane position)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    if np.any(hi - lo <= 0):
        raise BoxesError(f"{where} ({name or 'unnamed'}): its corners give it no thickness")
    step = np.asarray(step, dtype=np.float64)
    if places:
        # One copy per listed value, its low face on that axis there: uneven spacing in one row.
        axis, values = places
        count = len(values)
        shifts = [np.eye(3)[axis] * (v - lo[axis]) for v in values]
    else:
        shifts = [step * i for i in range(max(1, int(count)))]
    out = []
    for i, shift in enumerate(shifts):
        label = f"{name}{i}" if name and len(shifts) > 1 else name
        out.append((label, lo + shift, hi + shift))
        if mirror:
            axis, c = mirror
            mlo, mhi = (lo + shift).copy(), (hi + shift).copy()
            mlo[axis], mhi[axis] = 2 * c - (hi[axis] + shift[axis]), 2 * c - (lo[axis] + shift[axis])
            out.append((f"{label}_m" if label else "", mlo, mhi))
    return out


_AXES = ["X", "Y", "Z"]
REPEATS = ["None", "Step", "At"]
MIRRORS = ["None", *_AXES]


def read_rows(node) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The boxes of the Rows list, each row expanded by its Repeat and Mirror."""
    rows = node.get_param("rows", chunk.is_inst(chunk.ListGroup))
    if rows is None:
        return []

    def val(i, name):
        param = rows.get_indexed_param(rows.get_param(name), i)
        kids = param.get_my_params() if hasattr(param, "get_my_params") else []
        # A vector in a row is a group of its X, Y, Z: its value is theirs.
        return tuple(float(k.value) for k in kids) if kids else param.value

    out = []
    for i in range(min(rows.size, len(rows.get_my_params()))):
        name = (val(i, "name") or "").strip()
        if name and not _NAME.match(name + ":"):
            raise BoxesError(f"row {i + 1}: name {name!r} takes letters, digits and _ only")
        repeat, count, places = val(i, "repeat"), 1, None
        if repeat == "Step":
            count = int(val(i, "count"))
        elif repeat == "At":
            values = [float(v) for v in _NUMBER.findall(val(i, "at_values") or "")]
            if not values:
                raise BoxesError(f"row {i + 1} ({name or 'unnamed'}): Repeat At needs At Values")
            places = (_AXES.index(val(i, "at_axis")), values)
        mirror = None
        if val(i, "mirror") != "None":
            mirror = (_AXES.index(val(i, "mirror")), float(val(i, "mirror_about")))
        out += expand(name, val(i, "min"), val(i, "max"), count, val(i, "step"), places, mirror, f"row {i + 1}")
    return out


def box_mesh(lo, hi, base=0):
    pts = lo + _CORNERS * (hi - lo)
    counts = [4] * 6
    indices = [base + i for quad in _QUADS for i in quad]
    return pts, counts, indices


def _write(stage, path, pts, counts, indices, groups):
    for parent in reversed(path.GetPrefixes()[:-1]):
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Xform.Define(stage, parent)
    mesh = UsdGeom.Mesh.Define(stage, path)
    vt = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, dtype=np.float32))
    mesh.GetPointsAttr().Set(vt)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(indices))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(vt))
    if groups:
        mesh_edit.write_groups(stage, path, {g: mesh_edit.Group(mesh_edit.FACE, np.asarray(ids))
                                             for g, ids in groups.items()}, None)


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    path_text = (node.get_param("prim_path").value or "").strip()
    if not path_text or not Sdf.Path.IsValidPathString(path_text) or not Sdf.Path(path_text).IsAbsolutePath():
        readout.value = f"give the boxes a valid prim path, e.g. /Wardrobe/carcass (not {path_text!r})"
        logger.warning("Boxes %s: %s", node.name, readout.value)
        return
    try:
        rows = read_rows(node) + parse(node.get_param("boxes").value)
        if not rows:
            raise BoxesError("no boxes: add a row to Rows (or write them in Table)")
    except BoxesError as exc:
        readout.value = str(exc)
        logger.warning("Boxes %s: %s (nothing made at %s)", node.name, exc, path_text)
        return
    path = Sdf.Path(path_text)
    names = [name or f"box{i}" for i, (name, _, _) in enumerate(rows)]
    if len(set(names)) != len(names):
        readout.value = "two boxes have the same name"
        logger.warning("Boxes %s: %s", node.name, readout.value)
        return
    if bool(node.get_param("separate").value):
        UsdGeom.Xform.Define(stage, path)
        for name, (_, lo, hi) in zip(names, rows):
            pts, counts, indices = box_mesh(lo, hi)
            _write(stage, path.AppendChild(name), shapes.place(node, pts), counts, indices, None)
        readout.value = f"{len(rows)} boxes under {path}"
        return
    all_pts, counts, indices, groups = [], [], [], {}
    for name, (_, lo, hi) in zip(names, rows):
        pts, c, idx = box_mesh(lo, hi, base=8 * len(all_pts))
        groups[name] = list(range(len(counts), len(counts) + 6))
        all_pts.append(pts)
        counts += c
        indices += idx
    _write(stage, path, shapes.place(node, np.vstack(all_pts)), counts, indices, groups)
    readout.value = f"{len(rows)} boxes in {path}"


def _vec(name, label, default, tooltip):
    # Three number boxes on one line: a row of the list stays a few lines tall.
    return chunk.Vector(name, label, param=chunk.Spinbox(), length=3, suffixes="XYZ", default_value=default,
                        layout=chunk.ChunkFlags.LayoutFlags.HORIZONTAL, tooltip=tooltip)


# Row fields that only matter for some modes, shown while any row uses that mode. A list's rows
# share their fields' shown state, so these act as the table's optional columns.
_MODE_FIELDS = {"count": ("repeat", "Step"), "step": ("repeat", "Step"),
                "at_axis": ("repeat", "At"), "at_values": ("repeat", "At"),
                "mirror_about": ("mirror", None)}


def _show_fields(owner, notice=None, sender=None):
    rows = owner.get_param("rows")
    hidden = chunk.ChunkFlags.State.HIDDEN
    for name, (mode, wanted) in _MODE_FIELDS.items():
        used = False
        for i in range(rows.size):
            value = rows.get_indexed_param(rows.get_param(mode), i).value
            used |= (value != "None") if wanted is None else (value == wanted)
        param = rows.get_param(name)
        param.unset_state(hidden) if used else param.set_state(hidden)


def main():
    c = chunk.Chunk("Boxes")
    rows = chunk.ListGroup("rows", "Rows", tooltip="One row per box (or a run of them): its corners, then how it\n"
                                                    "repeats and whether it has a mirrored twin.")
    rows.add_params([
        chunk.LineEdit("name", "Name", flags=_LABELED,
                       tooltip="The box's name: its face group, or its prim with Separate (repeats add 0, 1, ...;\n"
                               "a mirrored twin adds _m). Empty: box0, box1, ..."),
        _vec("min", "Min", (0.0, 0.0, 0.0), "One corner of the box."),
        _vec("max", "Max", (1.0, 0.02, 0.5), "The opposite corner (any order: the box spans them)."),
        chunk.Menu("repeat", "Repeat", menu_items=REPEATS, default_value="None",
                   tooltip="Step: Count boxes, each the one before moved by Step (it adds up).\n"
                           "At: one box per value of At Values, its low face on At Axis there (uneven spacing)."),
        chunk.Slider("count", "Count", default_value=2, min_value=1, max_value=100, is_int=True, flags=_LABELED,
                     tooltip="Repeat Step: how many."),
        _vec("step", "Step", (0.0, 0.3, 0.0), "Repeat Step: each box moved this much from the one before."),
        chunk.Menu("at_axis", "At Axis", menu_items=_AXES, default_value="Y",
                   tooltip="Repeat At: the axis the values are on."),
        chunk.LineEdit("at_values", "At Values", flags=_LABELED,
                       tooltip="Repeat At: where each box's low face goes on At Axis, e.g. 0.06 0.37 0.45 0.83."),
        chunk.Menu("mirror", "Mirror", menu_items=MIRRORS, default_value="None",
                   tooltip="Adds each box's twin mirrored across the plane (X: x = About): a left and right pair."),
        chunk.Slider("mirror_about", "About", default_value=0.0, min_value=-100.0, max_value=100.0, flags=_LABELED,
                     tooltip="Mirror: where the mirror plane is on its axis."),
    ])
    rows.size = 0   # a fresh chunk starts with none: add a row (or write the Table)
    table = chunk.Group("table_grp", "Table", flags=chunk.ChunkFlags.GroupFlags.LABELED
                        | chunk.ChunkFlags.GroupFlags.FRAMED | chunk.ChunkFlags.GroupFlags.COLLAPSABLE)
    table.add_param(
        chunk.LineEdit("boxes", "Table", flags=_LABELED,
                       tooltip="More boxes as text, added to the Rows (for pasting, or a compact script): one per\n"
                               "line or ';', 'name: x0 y0 z0 x1 y1 z1', then '* N step dx dy dz' or 'at y v1 v2 ...',\n"
                               "and 'mirror x [about c]'. '#' comments."))
    table.set_state(chunk.ChunkFlags.State.COLLAPSED)
    c.add_params([
        chunk.LineEdit("prim_path", "Prim Path", default_value="/boxes", flags=_LABELED,
                       tooltip="The mesh to make (or, with Separate, the Xform the boxes go under)."),
        rows,
        table,
        chunk.Checkbox("separate", "Separate", default_value=False,
                       tooltip="A mesh prim per box (named by its row), not one mesh with a group per box."),
        *shapes.placement_params(chunk),
        chunk.Label("readout", "not run yet", default_value="not run yet"),
    ])
    c.add_callback(_show_fields, sender=rows)
    _show_fields(c)
    return c


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        requirements=["numpy>=2,<3", "manifold3d>=3,<4"],
        description="""
        Makes many boxes in one chunk from corners: cabinet boards, shelf units, stair treads.

        Each box is a row in Rows: two opposite corners (Min, Max), a name, and optionally a
        Repeat (Step: Count boxes a Step apart; At: at listed positions) and a Mirror twin.
        A cabinet's boards, a shelf unit, a staircase's treads. Table takes the same as text
        ('name: x0 y0 z0 x1 y1 z1 * 6 step 0 0.3 0 mirror x').

        One mesh with a face group per box, or Separate prims per box. Translate and Rotate place
        the whole set.
        """,
    )
