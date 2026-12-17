"""Move Points chunk: moves, rotates or scales a group of points, with a soft falloff around it.

Group is the points to move. Empty moves the whole mesh, and so does the default, 'selected',
on a mesh with no group of that name: a call that names no group moves the whole mesh, and a
Select chunk above (which writes 'selected' by default) still picks what moves.

The group's own points move all the way. With Soft Radius above zero, the points around
them follow less and less with distance, so the move blends into the surface instead of
leaving a step. Measure says what the distance is: to the nearest group point, to the
group's surface (its faces and edges), or along one axis only from the group's extent on
it, so a group of bottom points acts as a floor and the falloff is even however far apart
its points are. Distances are measured at rest (primvars:rest when the mesh has one), so
an animated mesh moves the same points on every frame.

Along Normal pushes each point that far along its normal: a thickness, a lap, an offset.
Rotate and Scale turn about the middle of the group, or about the middle of Pivot At (a
group, or 'points 12' for one point). With Translate Places Pivot, Translate is where the
pivot ends up rather than how far it moves: put a part's anchor point on a spot.

In the viewport it has one transform handle at the pivot. A drag is turned into this
chunk's Translate, Rotate and Scale, about that pivot, so the handle and the sliders always
agree. With the chunk selected, every point also shows as a dot (the points as this chunk
leaves them). Clicking dots picks points, Shift adds
and Ctrl toggles, and the pick is written to Group as selection text ('points 3 7-9'), so
the handle then moves those. A ring round the pick is Soft Radius: drag it to set the falloff.
"""

from __future__ import annotations

import importlib.util
import sys
import zlib
from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom
from scipy.spatial import cKDTree

from usd_chunks import chunk
from usd_chunks.gizmo import runtime as chunk_gizmo

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

MEASURES = ["Nearest Point", "Group Surface", "Along X", "Along Y", "Along Z"]
#: Group's default: the group a Select chunk writes by default. On a mesh without it, the whole
#: mesh moves, as an empty Group does. (Saved networks keep only values that differ from the
#: default, so the default stays 'selected' for the Select -> Move Points ones that rely on it.)
DEFAULT_GROUP = "selected"
_TRANSLATE = ("tx", "ty", "tz")
_ROTATE = ("rx", "ry", "rz")
_SCALE = ("sx", "sy", "sz")

# The move at the start of a handle drag, {id(chunk): Gf.Matrix4d}: a drag reports how far
# the handle went since it was grabbed, which is added to this.
_DRAG_START: dict = {}


def falloff(distance, radius):
    """1 at the group, easing to 0 at `radius` away (smoothstep)."""
    if radius <= 0:
        return (np.asarray(distance) <= 0).astype(np.float64)
    t = np.clip(1.0 - np.asarray(distance, dtype=np.float64) / radius, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def weights(rest, mask, radius, measure="Nearest Point", topo=None):
    """How much each point follows the move: 1 in the group, falling off around it.

    `measure` is what the distance is taken to: "Nearest Point" of the group, the "Group
    Surface" (points spread over its faces and edges; needs `topo`), or "Along X" / "Y" / "Z":
    along that axis only, from the group's extent on it, so the group acts as a slab.
    """
    mask = np.asarray(mask, dtype=bool)
    out = mask.astype(np.float64)
    if radius <= 0 or not mask.any():
        return out
    group = rest[mask]
    if measure.startswith("Along "):
        k = "XYZ".index(measure[-1])
        lo, hi = group[:, k].min(), group[:, k].max()
        d = np.maximum(np.maximum(lo - rest[:, k], rest[:, k] - hi), 0.0)
        return np.maximum(out, falloff(d, radius))
    if measure == "Group Surface" and topo is not None:
        group = surface_samples(topo, rest, mask, radius / 8.0)
    lo, hi = group.min(axis=0) - radius, group.max(axis=0) + radius
    near = np.flatnonzero(~mask & np.all((rest >= lo) & (rest <= hi), axis=1))
    if len(near):
        # A tree of the group's points: each point near it asks for its nearest one, instead of
        # measuring to all of them (5 s for 5,000 group points on a 50,000-point mesh).
        d, _nearest = cKDTree(group).query(rest[near], k=1, distance_upper_bound=radius)
        out[near] = falloff(np.minimum(d, radius), radius)
    return out


def surface_samples(topo, rest, mask, spacing, limit=2_000_000):
    """Points over the group's faces and edges (all their points in it), about `spacing` apart.

    Measuring to these instead of to the group's points alone keeps a falloff even between
    points far apart: on a sparse grid the middle of a face is as near as its corners.
    """
    out = [rest[mask]]
    edges = topo.edges[mask[topo.edges[:, 0]] & mask[topo.edges[:, 1]]]
    tris, face_of_tri = mesh_edit.fan_triangles(topo)
    tris = tris[mesh_edit.convert(topo, mask, mesh_edit.POINT, mesh_edit.FACE)[face_of_tri]]
    a, b, c = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    longest = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                      np.linalg.norm(a - c, axis=1)], axis=0) if len(tris) else np.zeros(0)
    edge_len = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    # Keep the count in hand: a small radius on big faces would ask for millions.
    total = np.sum((longest / spacing) ** 2 / 2) + np.sum(edge_len / spacing)
    if total > limit:
        spacing *= np.sqrt(total / limit)
    edge_steps = np.clip(np.ceil(edge_len / spacing), 1, 256).astype(np.int64)
    for n in np.unique(edge_steps):
        pick = edge_steps == n
        s = (np.arange(1, n) / n)[None, :, None]
        e0, e1 = rest[edges[pick, 0]][:, None], rest[edges[pick, 1]][:, None]
        out.append((e0 * (1 - s) + e1 * s).reshape(-1, 3))
    steps = np.clip(np.ceil(longest / spacing), 1, 256).astype(np.int64)
    for n in np.unique(steps):
        if n < 3:  # no point inside a triangle split fewer than three ways; its edges have them
            continue
        i, j = np.meshgrid(np.arange(1, n), np.arange(1, n), indexing="ij")
        keep = i + j < n
        u, v = (i[keep] / n)[None, :, None], (j[keep] / n)[None, :, None]
        pick = steps == n
        out.append((a[pick][:, None] * (1 - u - v) + b[pick][:, None] * u + c[pick][:, None] * v).reshape(-1, 3))
    return np.concatenate(out)


def _values(node, names, default):
    return Gf.Vec3d(*(float(node.get_param(n).value if node.get_param(n) is not None else default) for n in names))


def matrix(node, pivot):
    """The move as one matrix, about `pivot`: T(-pivot) S R T(pivot) T(translate).

    With Translate Places Pivot, Translate is where the pivot goes: the last step is then
    T(translate - pivot).
    """
    t = _values(node, _TRANSLATE, 0.0)
    if _places_pivot(node):
        t = t - Gf.Vec3d(*pivot)
    r = _values(node, _ROTATE, 0.0)
    s = _values(node, _SCALE, 1.0)
    p = Gf.Vec3d(*pivot)
    rotation = (Gf.Rotation(Gf.Vec3d(1, 0, 0), r[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), r[1])
                * Gf.Rotation(Gf.Vec3d(0, 0, 1), r[2]))
    return (Gf.Matrix4d().SetTranslate(-p) * Gf.Matrix4d().SetScale(s) * Gf.Matrix4d().SetRotate(rotation)
            * Gf.Matrix4d().SetTranslate(p) * Gf.Matrix4d().SetTranslate(t))


def _places_pivot(node):
    param = node.get_param("place")
    return bool(param is not None and param.value)


def move(points, w, m, push=0.0, normals=None):
    """`points` moved by matrix `m`, each by its weight; first pushed `push` along `normals`."""
    a = np.asarray(m, dtype=np.float64)
    start = points + push * normals if push and normals is not None else points
    moved = start @ a[:3, :3] + a[3, :3]
    return points + w[:, None] * (moved - points)


def _whole_by_default(node, mesh):
    """Whether Group is the default 'selected' and the mesh has no such group: the whole mesh moves."""
    text = (node.get_param("group").value or "").strip()
    return text == DEFAULT_GROUP and DEFAULT_GROUP not in mesh.groups


def _group_mask(node, mesh):
    if _whole_by_default(node, mesh):
        return np.ones(len(mesh.points), dtype=bool)
    return mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.POINT, empty_is_all=True)


def _pivot_mask(node, mesh, mask):
    """The points whose middle Rotate and Scale turn about: Pivot At, or else the group."""
    param = node.get_param("pivot")
    text = (param.value if param is not None else "") or ""
    if not text.strip():
        return mask
    return mesh_edit.resolve(text, mesh, mesh_edit.POINT, empty_is_all=False)


def pivot_of(points, mask):
    picked = points[mask] if np.any(mask) else points
    return tuple(float(v) for v in (picked.min(axis=0) + picked.max(axis=0)) * 0.5)


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    radius = float(node.get_param("soft_radius").value or 0.0)
    measure = node.get_param("soft_measure").value or MEASURES[0]
    push = float(node.get_param("normal").value or 0.0)
    notes = []
    for mesh in meshes:
        try:
            mask = _group_mask(node, mesh)
            pivot_mask = _pivot_mask(node, mesh, mask)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not mask.any():
            notes.append(mesh_edit.warn(node, mesh, f"'{node.get_param('group').value}' has no points"))
            continue
        w = weights(mesh.rest, mask, radius, measure, mesh.topo)
        by_time = {mesh_edit.reference_time(UsdGeom.Mesh(mesh.prim).GetPointsAttr()): mesh.points}
        for time in mesh.times:
            by_time[time] = mesh.points_at(time)
        moved = {t: move(p, w, matrix(node, pivot_of(p, pivot_mask)), push,
                         mesh.topo.point_normals(p) if push else None)
                 for t, p in by_time.items()}
        mesh_edit.author_points(stage, mesh, moved)
        verb = "pushed" if push and not _moves(node) else "moved"
        whole = (f" (the whole mesh: it has no '{DEFAULT_GROUP}' group, the default Group)"
                 if _whole_by_default(node, mesh) else "")
        notes.append(f"{verb} {mesh_edit.describe(mask, mesh_edit.POINT)}{whole}"
                     + (f", {int(np.count_nonzero((w > 0) & ~mask))} more softly" if radius > 0 else ""))
    readout.value = "; ".join(notes)


def _moves(node):
    """Whether Translate, Rotate or Scale do anything."""
    t, r, s = _values(node, _TRANSLATE, 0.0), _values(node, _ROTATE, 0.0), _values(node, _SCALE, 1.0)
    return any(abs(v) > 1e-12 for v in (*t, *r)) or any(abs(v - 1.0) > 1e-12 for v in s) or _places_pivot(node)


# -- the viewport handle -------------------------------------------------------


def _first_mesh(node):
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    return meshes[0] if meshes else None


def _pivot(node, mesh):
    try:
        return pivot_of(mesh.points, _pivot_mask(node, mesh, _group_mask(node, mesh)))
    except mesh_edit.SelectionError:
        return pivot_of(mesh.points, np.zeros(len(mesh.points), dtype=bool))


def gizmo_offset(node, gizmo):
    """The handle sits at the pivot, where the move has taken it."""
    if gizmo != "transform" or (mesh := _first_mesh(node)) is None:
        return None
    pivot = _pivot(node, mesh)
    return tuple(matrix(node, pivot).Transform(Gf.Vec3d(*pivot)))


#: Point handles need a usd_chunks that has them; on one without, Move Points has the
#: transform handle only.
POINT_HANDLES = hasattr(chunk_gizmo, "apply_points")
#: The points handle's name.
PICK = "points"


#: The last answer the viewport hooks worked out, {id(chunk): (key, answer)}: the viewport asks
#: for the points, the pick and the weights together, and each would read the mesh again.
_SHOWN: dict = {}


def _shown(node):
    """(points as this chunk leaves them, picked point numbers, falloff weights), or None.

    The points at the reference time (no time samples), numpy arrays throughout: a mesh of a
    million points is a million dots. Kept until a param or the mesh changes.
    """
    mesh = _first_mesh(node)
    if mesh is None:
        return None
    names = ("group", "pivot", "place", "normal", "soft_radius", "soft_measure", *_TRANSLATE, *_ROTATE, *_SCALE)
    key = (str(mesh.path), tuple(node.get_param(n).value for n in names),
           zlib.crc32(np.ascontiguousarray(mesh.points).tobytes()))
    cached = _SHOWN.get(id(node))
    if cached is not None and cached[0] == key:
        return cached[1]
    points = np.asarray(mesh.points, dtype=np.float64)
    try:
        mask = _group_mask(node, mesh)
        pivot_mask = _pivot_mask(node, mesh, mask)
    except mesh_edit.SelectionError:
        mask = pivot_mask = None
    if mask is None or not mask.any():
        answer = (points, np.zeros(0, dtype=np.int64), np.zeros(len(points)))
    else:
        radius = float(node.get_param("soft_radius").value or 0.0)
        measure = node.get_param("soft_measure").value or MEASURES[0]
        push = float(node.get_param("normal").value or 0.0)
        w = weights(mesh.rest, mask, radius, measure, mesh.topo)
        moved = move(points, w, matrix(node, pivot_of(points, pivot_mask)), push,
                     mesh.topo.point_normals(points) if push else None)
        answer = (np.asarray(moved), np.flatnonzero(mask), w)
    _SHOWN[id(node)] = (key, answer)
    return answer


def gizmo_points(node, gizmo):
    """A dot on each point of the mesh as it leaves this chunk, so the picked ones ride the move.

    From this chunk's own result rather than the prim: chunks after this one (an Extrude, a
    Subdivide) change the prim, and its points are no longer the ones the numbers name.
    """
    shown = _shown(node) if gizmo == PICK else None
    return shown[0] if shown is not None else None


def gizmo_edges(node, gizmo):
    """The mesh's edges as this chunk leaves it, drawn with the dots."""
    shown = _shown(node) if gizmo == PICK else None
    mesh = _first_mesh(node) if shown is not None else None
    return (shown[0], mesh.topo.edges) if mesh is not None else None


def gizmo_picked(node, gizmo):
    """The points Group names, whatever it says: a group, faces, or picked points."""
    shown = _shown(node) if gizmo == PICK else None
    return shown[1] if shown is not None else None


def _drag_started(owner, notice, sender):
    if (mesh := _first_mesh(owner)) is not None:
        _DRAG_START[id(owner)] = matrix(owner, _pivot(owner, mesh))


def _drag_finished(owner, notice, sender):
    _DRAG_START.pop(id(owner), None)


def gizmo_changed(node, gizmo, value):
    """Turn the dragged handle into Translate, Rotate and Scale about the pivot.

    The host reports where the mesh prim would be after the drag. This chunk moves points,
    not the prim, so only the change since the handle was grabbed is kept, added to the move
    the chunk already had then.
    """
    if gizmo != "transform" or (mesh := _first_mesh(node)) is None:
        return False
    pivot = _pivot(node, mesh)
    local = UsdGeom.Xformable(node.get_stage().GetPrimAtPath(mesh.path)).GetLocalTransformation()
    change = Gf.Matrix4d(value) * local.GetInverse()
    start = _DRAG_START.get(id(node)) or matrix(node, pivot)
    parts = chunk_gizmo.decompose(start * change, pivot=pivot)
    if _places_pivot(node):  # Translate is where the pivot goes, not how far
        parts["translate"] = [float(v) + float(p) for v, p in zip(parts["translate"], pivot)]
    with chunk.change_block():
        for names, key in ((_TRANSLATE, "translate"), (_ROTATE, "rotate"), (_SCALE, "scale")):
            for name, component in zip(names, parts[key]):
                node.get_param(name).value = float(component)
    return True


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED
_GF = chunk.ChunkFlags.GroupFlags.LABELED | chunk.ChunkFlags.GroupFlags.COLLAPSABLE


def main():
    chunk_api = chunk.Chunk("Move Points", gizmo="transform")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", default_value=DEFAULT_GROUP, flags=_LABELED,
                       tooltip="The points to move: a group name, or selection text such as 'faces 0-3'.\n"
                               "Faces and edges move all their points. Empty moves the whole mesh, and\n"
                               "so does the default 'selected' when the mesh has no group of that name."),
    ])
    for name, label, params, lo, hi, default, kind in (
        ("translate_grp", "Translate", _TRANSLATE, -100.0, 100.0, 0.0, "translate"),
        ("rotate_grp", "Rotate", _ROTATE, -180.0, 180.0, 0.0, "rotate"),
        ("scale_grp", "Scale", _SCALE, 0.0, 10.0, 1.0, "scale"),
    ):
        grp = chunk.Group(name, label, gizmo=kind, flags=_GF)
        grp.add_params([chunk.Slider(p, axis, default_value=default, min_value=lo, max_value=hi, flags=_LABELED)
                        for p, axis in zip(params, ("X", "Y", "Z"))])
        if kind != "translate":
            grp.set_state(chunk.ChunkFlags.State.COLLAPSED)
        chunk_api.add_param(grp)
    pivot = chunk.Group("pivot_grp", "Pivot", flags=_GF)
    pivot.add_params([
        chunk.LineEdit("pivot", "Pivot At", flags=_LABELED,
                       tooltip="What Rotate and Scale turn about: the middle of these points, a group\n"
                               "or selection text ('points 12' for one point). Empty: the group's middle."),
        chunk.Checkbox("place", "Translate Places Pivot", default_value=False,
                       tooltip="Translate is where the pivot ends up, not how far it moves: puts a\n"
                               "part's anchor point on a spot."),
    ])
    pivot.set_state(chunk.ChunkFlags.State.COLLAPSED)
    chunk_api.add_params([
        pivot,
        chunk.Slider("normal", "Along Normal", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED,
                     tooltip="Pushes each point this far along its normal (out; negative goes in):\n"
                             "a thickness, a lap or an offset that stays even on a curved surface."),
        chunk.Slider("soft_radius", "Soft Radius", default_value=0.0, min_value=0.0, max_value=10.0, flags=_LABELED,
                     tooltip="Points this far from the group follow the move, less and less with\n"
                             "distance. 0 moves only the group."),
        chunk.Menu("soft_measure", "Measure", menu_items=MEASURES, default_value=MEASURES[0],
                   tooltip="What Soft Radius measures to. Nearest Point: the group's points.\n"
                           "Group Surface: its faces and edges, even between sparse points.\n"
                           "Along X / Y / Z: that axis only, from the group's extent on it, so a\n"
                           "row of bottom points acts as a floor."),
        chunk.Label("readout", "", default_value=""),
    ])
    chunk_api.add_callback(_drag_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_drag_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    gizmos = [chunk.Gizmo(PICK, type="points", label="Pick Points", anchor="prim_path",
                          driver=("group", "soft_radius"), editmode="onChunkSelection")] if POINT_HANDLES else []
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="move",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        gizmos=gizmos,
        description="""
        Moves, rotates, scales or pushes mesh points along normals, with a soft falloff.

        Group takes a group name (from Select, Extrude, ...) or selection text; faces
        and edges move all their points. Empty moves the whole mesh, and so does the
        default, 'selected', when the mesh has no such group (Select writes it). Rotate and
        Scale turn about the middle of the group, or of Pivot At ('points 12'). With
        Translate Places Pivot, Translate is where the pivot ends up. Along Normal
        pushes each point along its normal: a thickness or an offset.

        Soft Radius: points that far from the group follow the move, less and less with
        distance (0 moves only the group). Measure: to the nearest group point, to the
        group's surface, or along one axis only (the group acts as a slab). Distances
        are measured at rest, so an animated mesh moves the same points every frame.

        In the viewport one transform handle sits at the pivot; dragging it sets
        Translate, Rotate and Scale. With the chunk selected, each point shows as a dot:
        click one to pick it (Shift adds, Ctrl toggles), and Group becomes the picked points
        ('points 3 7-9'); the handle then moves them. Drag the ring round the pick to set
        Soft Radius.
        """,
    )
