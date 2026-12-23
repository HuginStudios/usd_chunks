"""Nudge chunk: a sculpt brush that pushes, pulls and smooths the points of a mesh.

Paint on the mesh in the viewport with the brush (B). Each stroke is kept as one line of
the Strokes param: its mode, size, strength and where each dab landed. So a stroke is one
undo step, it saves with the scene, and every cook replays the strokes on the mesh above.

**Strokes are kept by position, not by point number.** A dab is stored where it landed on
the mesh at rest (primvars:rest when the mesh has one, else its points), and a replay moves
whatever points are near it now. So a Knife Cut or Delete added above this chunk later,
which renumbers the points, does not move the sculpt to the wrong place: new points in a
cut follow their neighbours.

**On an animated mesh** the sculpt is worked out once at rest, then kept in each point's own
frame (its normal and a tangent) and put back on every time sample, so a bulge rides along
with the surface as it moves.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import zlib
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from usd_chunks import chunk, chunk_utils

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

logger = logging.getLogger(__name__)

MODES = ["Push", "Pull", "Smooth"]

#: How far one dab at full strength moves a point, as a fraction of the brush size.
_DAB_DEPTH = 0.08

#: Size before the chunk has met a mesh, and the share of the mesh's largest side it then
#: fits itself to. Size is in scene units, so no one fixed value suits a pebble and a hill.
_FIRST_SIZE = 0.25
_FIT = 0.1

# The sculpt so far, {layer id: (input key, strokes text, displacement)}, so adding a stroke
# replays only the new one.
_REPLAYED: dict = {}
# A stroke in progress, {id(chunk): _Stroke}.
_ACTIVE: dict = {}


def falloff(distance, radius):
    """Smoothstep from 1 at the dab's centre to 0 at its rim."""
    if radius <= 0:
        return np.zeros_like(np.asarray(distance, dtype=np.float64))
    t = np.clip(1.0 - np.asarray(distance, dtype=np.float64) / radius, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# -- strokes as text -------------------------------------------------------------


def format_stroke(mode, radius, strength, dabs):
    """One stroke as a line: `Push 0.25 0.5: x y z; x y z`."""
    rounded = np.round(np.asarray(dabs, dtype=np.float64), 6) + 0.0  # + 0.0 turns -0 into 0
    points = "; ".join(" ".join(f"{v:.6g}" for v in p) for p in rounded)
    return f"{mode} {radius:.5g} {strength:.5g}: {points}"


def parse_strokes(text):
    """[(mode, radius, strength, (n, 3) dabs)] from the Strokes text; bad lines are skipped."""
    strokes = []
    for line in (text or "").splitlines():
        head, _, tail = line.partition(":")
        words = head.split()
        if len(words) != 3 or words[0] not in MODES:
            continue
        try:
            radius, strength = float(words[1]), float(words[2])
            dabs = np.array([[float(v) for v in p.split()] for p in tail.split(";") if p.strip()], dtype=np.float64)
        except ValueError:
            logger.warning("Nudge: skipped a stroke it can't read: %r", line[:60])
            continue
        if dabs.ndim == 2 and dabs.shape[1] == 3 and len(dabs):
            strokes.append((words[0], radius, strength, dabs))
    return strokes


# -- the sculpt ------------------------------------------------------------------


def apply_stroke(topo, rest, disp, stroke):
    """Fold one stroke into `disp` (point offsets from rest) in place."""
    mode, radius, strength, dabs = stroke
    if radius <= 0 or strength <= 0:
        return
    current = rest + disp
    normals = topo.point_normals(current)
    rows = cols = counts = None
    if mode == "Smooth":
        rows, cols = topo.point_neighbours()
        counts = np.maximum(np.bincount(rows, minlength=topo.n_points), 1)
    sign = -1.0 if mode == "Push" else 1.0
    for centre in dabs:
        d = np.linalg.norm(rest - centre, axis=1)
        under = np.flatnonzero(d < radius)
        if not len(under):
            continue
        w = falloff(d[under], radius) * strength
        if mode == "Smooth":
            current = rest + disp
            mean = mesh_edit.sum_by(rows, current[cols], topo.n_points) / counts[:, None]
            disp[under] += (mean[under] - current[under]) * w[:, None]
        else:
            disp[under] += normals[under] * (sign * _DAB_DEPTH * radius * w)[:, None]


def sculpt(topo, rest, strokes, start=None):
    """The offsets from rest that the strokes add up to."""
    disp = np.zeros_like(rest) if start is None else start.copy()
    for stroke in strokes:
        apply_stroke(topo, rest, disp, stroke)
    return disp


def frames(topo, points):
    """A frame per point: (tangent, bitangent, normal), each (n, 3)."""
    normals = topo.point_normals(points)
    rows, cols = topo.point_neighbours()
    first = np.full(topo.n_points, -1, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    rows_sorted, cols_sorted = rows[order], cols[order]
    keep = np.ones(len(rows_sorted), dtype=bool)
    keep[1:] = rows_sorted[1:] != rows_sorted[:-1]
    first[rows_sorted[keep]] = cols_sorted[keep]
    towards = np.where(first[:, None] >= 0, points[np.maximum(first, 0)] - points, np.array([1.0, 0.0, 0.0]))
    tangent = mesh_edit.unit(towards - normals * np.einsum("ij,ij->i", towards, normals)[:, None])
    return tangent, np.cross(normals, tangent), normals


def to_local(topo, rest, disp):
    """Offsets as (tangent, bitangent, normal) amounts in each point's frame at rest."""
    t, b, n = frames(topo, rest)
    return np.stack([np.einsum("ij,ij->i", disp, t), np.einsum("ij,ij->i", disp, b),
                     np.einsum("ij,ij->i", disp, n)], axis=1)


def from_local(topo, points, local):
    t, b, n = frames(topo, points)
    return points + t * local[:, :1] + b * local[:, 1:2] + n * local[:, 2:]


def _input_key(mesh):
    parts = [np.ascontiguousarray(mesh.rest), np.ascontiguousarray(mesh.topo.counts),
             np.ascontiguousarray(mesh.topo.indices)]
    return tuple((a.shape, zlib.crc32(a)) for a in parts)


def displacement(node, mesh, text):
    """The sculpt's offsets from rest for `mesh`, replaying only strokes not seen before."""
    key = (node.get_layer_identifier(), str(mesh.path))
    input_key = _input_key(mesh)
    seen = _REPLAYED.get(key)
    if seen is not None and seen[0] == input_key and text.startswith(seen[1]):
        new = parse_strokes(text[len(seen[1]):])
        disp = sculpt(mesh.topo, mesh.rest, new, start=seen[2])
    else:
        disp = sculpt(mesh.topo, mesh.rest, parse_strokes(text))
    if len(_REPLAYED) > 64:
        _REPLAYED.clear()
    _REPLAYED[key] = (input_key, text, disp)
    return disp


def sculpted_points(mesh, disp):
    """{time: points} for every time the mesh has points at."""
    rest = mesh.rest
    ref = mesh_edit.reference_time(UsdGeom.Mesh(mesh.prim).GetPointsAttr())
    by_time = {ref: mesh.points}
    for time in mesh.times:
        by_time[time] = mesh.points_at(time)
    out = {}
    local = None
    for time, points in by_time.items():
        if points.shape == rest.shape and np.allclose(points, rest):
            out[time] = points + disp
        else:
            local = to_local(mesh.topo, rest, disp) if local is None else local
            out[time] = from_local(mesh.topo, points, local)
    return out


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    text = node.get_param("strokes").value or ""
    n = len(parse_strokes(text))
    stage = node.get_stage()
    for mesh in meshes:
        if not n:
            continue
        mesh_edit.author_points(stage, mesh, sculpted_points(mesh, displacement(node, mesh, text)))
    _fit_size(node, meshes[0])
    readout.value = (f"{n} stroke{'' if n == 1 else 's'}" if n else "paint on the mesh with the brush (B)") \
        + _gap_warning(node, meshes[0])


def _nice(value):
    """`value` to two significant figures, so a fitted Size reads as one a person would type."""
    return float(f"{value:.2g}")


def _fit_size(node, mesh):
    """Fit Size to the mesh, and the slider's range with it, until Size is set by hand.

    `fitted_size` holds the Size this last set. While Size still equals it (or the first
    Size, before any fit) nobody has moved the slider, so a mesh made bigger or smaller
    above refits it; once they have, their Size stays. Strokes keep the size they were
    painted at, so a refit never changes the sculpt.
    """
    rest = mesh.rest
    if not len(rest):
        return
    span = float((rest.max(axis=0) - rest.min(axis=0)).max())
    if span <= 0:
        return
    size, fitted = node.get_param("radius"), node.get_param("fitted_size")
    if size.value == (fitted.value or _FIRST_SIZE):
        want = _nice(span * _FIT)
        if size.value != want:
            size.value = want
        if fitted.value != want:
            fitted.value = want
    top = max(_nice(span), float(size.value or 0.0))
    if size.max_value != top:  # only on a change: every assignment sends notices
        size.max_value = top


def _gap_warning(node, mesh):
    """A note when Size is smaller than the usual gap between points: dabs then land
    between them and move nothing, which otherwise looks like a brush that is broken."""
    rows, cols = mesh.topo.point_neighbours()
    if not len(rows):
        return ""
    gap = float(np.median(np.linalg.norm(mesh.rest[rows] - mesh.rest[cols], axis=1)))
    radius = float(node.get_param("radius").value or 0.0)
    if radius >= gap:
        return ""
    return f" · Size {radius:g} is smaller than the {_nice(gap):g} between points: raise Size or add divisions"


# -- painting in the viewport ------------------------------------------------------


class _Stroke:
    """A stroke while the mouse is down: the mesh it paints, and its dabs in rest space."""

    def __init__(self, mesh, base, current):
        self.mesh = mesh
        self.base = base  # offsets from rest before this stroke
        self.current = current  # the points as they are drawn now, for finding the hit
        self.tris, self.face_of_tri = mesh_edit.fan_triangles(mesh.topo)
        self.dabs = []
        self.disp = base.copy()


def _begin(node):
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    if not meshes:
        return None
    mesh = meshes[0]
    base = displacement(node, mesh, node.get_param("strokes").value or "")
    stroke = _Stroke(mesh, base, mesh.rest + base)
    _ACTIVE[id(node)] = stroke
    return stroke


def to_rest(stroke, world_points):
    """Where world-space hits land on the mesh at rest, found on the mesh as it is drawn."""
    mesh = stroke.mesh
    local = mesh_edit.world_to_local(mesh.prim, world_points)
    drawn = stroke.current if np.allclose(mesh.points, mesh.rest) else mesh.points + (stroke.current - mesh.rest)
    tri, bary, _dist = mesh_edit.closest_on_triangles(drawn, stroke.tris, local)
    corners = stroke.tris[tri]
    return np.einsum("ij,ijk->ik", bary, mesh.rest[corners])


def _settings(node):
    return (node.get_param("mode").value, float(node.get_param("radius").value or 0.0),
            float(node.get_param("strength").value or 0.0))


def gizmo_stroke(node, gizmo, samples):
    """Add this tick's dabs to the stroke and show the result straight away."""
    if gizmo != "sculpt":
        return False
    stroke = _ACTIVE.get(id(node)) or _begin(node)
    if stroke is None:
        return False
    points = [[float(s[0][0]), float(s[0][1]), float(s[0][2])] for s in samples]
    if not points:
        return False
    dabs = to_rest(stroke, points)
    mode, radius, strength = _settings(node)
    apply_stroke(stroke.mesh.topo, stroke.mesh.rest, stroke.disp, (mode, radius, strength, dabs))
    stroke.dabs.extend(dabs.tolist())
    stroke.current = stroke.mesh.rest + stroke.disp
    _show(node, stroke)
    return True


def _show(node, stroke):
    """Author the stroke so far into this chunk's layer, at the mesh's reference time only."""
    layer = node.get_edit_context()
    stage = node.get_stage()
    if not layer or stage is None:
        return
    mesh = stroke.mesh
    ref = mesh_edit.reference_time(UsdGeom.Mesh(mesh.prim).GetPointsAttr())
    with Usd.EditContext(stage, chunk_utils.edit_target(stage, layer)):
        mesh_edit.author_points(stage, mesh, {ref: sculpted_points(mesh, stroke.disp)[ref]})


def _stroke_started(owner, notice, sender):
    _ACTIVE.pop(id(owner), None)
    _begin(owner)


def _stroke_finished(owner, notice, sender):
    """Keep the stroke: one new line in Strokes, so the whole stroke is one undo step."""
    stroke = _ACTIVE.pop(id(owner), None)
    if stroke is None or not stroke.dabs:
        return
    mode, radius, strength = _settings(owner)
    line = format_stroke(mode, radius, strength, stroke.dabs)
    text = (owner.get_param("strokes").value or "").rstrip("\n")
    owner.get_param("strokes").value = f"{text}\n{line}" if text else line


def _clear(owner, notice, sender):
    owner.get_param("strokes").value = ""


def _undo_last(owner, notice, sender):
    lines = (owner.get_param("strokes").value or "").rstrip("\n").splitlines()
    owner.get_param("strokes").value = "\n".join(lines[:-1])


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Nudge")
    strokes = chunk.TextEdit("strokes", "Strokes", rows=4,
                             tooltip="One line per stroke: mode, size, strength, then where each dab\n"
                                     "landed on the mesh at rest. Painting fills it in.")
    remove_last = chunk.Button("remove_last", "Remove Last Stroke")
    clear = chunk.Button("clear", "Clear")
    kept = chunk.Group("strokes_grp", "Strokes", flags=chunk.ChunkFlags.GroupFlags.LABELED
                       | chunk.ChunkFlags.GroupFlags.COLLAPSABLE)
    kept.add_params([remove_last, clear, strokes])
    kept.set_state(chunk.ChunkFlags.State.COLLAPSED)
    # The Size the chunk last fitted to the mesh (0: none yet); see _fit_size. Not shown.
    fitted = chunk.Slider("fitted_size", "Fitted Size", default_value=0.0)
    fitted.set_state(chunk.ChunkFlags.State.HIDDEN)
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.Menu("mode", "Mode", menu_items=MODES, default_value="Pull",
                   tooltip="Pull: out along the surface. Push: in. Smooth: evens out bumps."),
        chunk.Slider("radius", "Size", default_value=_FIRST_SIZE, min_value=0.0, max_value=5.0, flags=_LABELED,
                     tooltip="The brush's radius, in scene units. It starts at a tenth of the mesh,\n"
                             "and follows the mesh's size until you set it."),
        chunk.Slider("strength", "Strength", default_value=0.5, min_value=0.0, max_value=1.0, flags=_LABELED,
                     tooltip="How much each dab moves the surface."),
        chunk.Label("readout", "", default_value=""),
        kept,
        fitted,
    ])
    chunk_api.add_callback(_undo_last, sender=remove_last)
    chunk_api.add_callback(_clear, sender=clear)
    chunk_api.add_callback(_stroke_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_stroke_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="brush",
        requirements=["numpy>=2,<3"],
        gizmos=[
            chunk.Gizmo("sculpt", type="brush", label="Nudge", anchor="prim_path", driver=("radius", "strength")),
        ],
        description="""
        Sculpts a mesh with a brush: push, pull and smooth points, for shot sculpting.

        Paint on the mesh in the viewport with the brush (B). Pull moves the surface out,
        Push moves it in and Smooth evens out bumps, with a soft falloff to the edge of
        the brush. Each stroke is one undo step and saves with the scene.

        Strokes are kept by where they landed on the mesh at rest, not by point number,
        so a Knife Cut or Delete added above later keeps the sculpt in place. On an
        animated mesh the sculpt rides along with each point's surface on every frame.

        Remove Last Stroke and Clear take strokes away.
        """,
    )
