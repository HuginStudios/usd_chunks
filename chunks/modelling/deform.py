"""Deform chunk: bends, twists or tapers a mesh (or a group of its points) along an axis.

The shape is measured along Axis, from its lowest point to its highest. Inside Range (0 is
the bottom, 1 the top) the deformation builds up; below it nothing moves, and above it the
rest of the shape is carried along as it is at the end of the range. Build From turns that
round: from the High End, Range is measured down from the top (0 is the top), the top stays
put, and everything below Range End is carried along at the full amount; from the Middle,
out to both ends (a symmetric bend, a barrel or a spindle).

- Bend: curves the range round an arc of Amount degrees, towards Direction (degrees round
  the axis): Axis X: 0 is +Y, 90 is +Z, 180 is -Y (down), -90 is -Z. Axis Y: 0 is +X, 90 is
  +Z. Axis Z: 0 is +X, 90 is +Y.
- Twist: turns the range round the axis by up to Amount degrees (any number of turns: 3600
  is ten), about Centre's line along the axis.
- Taper: scales the range across the axis, to Scale at its end, in both directions across
  it (a box narrows to a point, a post to a spike); with One Way only along Direction, so a
  box narrows to a wedge (a V section) instead.

Centre is the line along Axis that Twist turns about, Taper scales towards and Bend curls
round: the middle of the points' bounds, or the mesh's own origin (Object Origin): twist a
rod that sits off the axis into a coil spring.

Points outside the Group don't move. The range is measured on the mesh as it comes in. An
animated mesh is measured at rest (primvars:rest), so every frame bends alike, and deformed
on every frame.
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

MODES = ["Bend", "Twist", "Taper"]
BUILD_FROM = ["Low End", "High End", "Middle"]
CENTRES = ["Bounds Centre", "Object Origin"]
_AXES = {"X": 0, "Y": 1, "Z": 2}


def _frame(axis):
    """(along, across1, across2) axis indices; across1 is where Direction 0 points."""
    return {0: (0, 1, 2), 1: (1, 0, 2), 2: (2, 0, 1)}[axis]


def deform(points, rest, mask, mode, axis, amount, start, end, direction=0.0, scale=1.0, build_from="Low End",
           one_way=False, centre="Bounds Centre"):
    """`points` deformed. Where it builds up is measured on `rest`, so every frame bends alike.

    `build_from` is where the range is measured from: "Low End" (0 is the bottom), "High End"
    (0 is the top: the top stays put and the bottom bends, twists or tapers), or "Middle"
    (0 is the middle, 1 both ends: a symmetric bend, a barrel or a spindle). With `one_way`,
    Taper scales only along Direction, so a box narrows to a wedge rather than a point.
    `centre` is the line along the axis it turns about: "Bounds Centre" (the middle of the
    points' bounds on `rest`) or "Object Origin" (the mesh's own origin).
    """
    points = np.asarray(points, dtype=np.float64)
    out = points.copy()
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return out
    a, b, c = _frame(axis)
    lo = rest[mask, a].min()
    hi = rest[mask, a].max()
    height = hi - lo
    if height <= 0:
        return out
    if centre == "Object Origin":
        centre = np.zeros(3)
    else:
        centre = (rest[mask].min(axis=0) + rest[mask].max(axis=0)) * 0.5
    start, end = sorted((float(start), float(end)))
    shape = dict(mode=mode, frame=(a, b, c), centre=centre, direction=direction, scale=scale, one_way=one_way)
    p = points[mask]
    if build_from == "Middle":
        mid, half = lo + height * 0.5, height * 0.5
        upper = rest[mask, a] >= mid
        length = max((end - start) * half, 1e-9)
        # Each half takes half the bend, so the whole arc is Amount; a twist turns the two ends
        # opposite ways, so the middle stays put and the ends are Amount apart.
        p[upper] = _shape(p[upper], mid + start * half, length, 1.0, amount * 0.5, **shape)
        lower_amount = -amount * 0.5 if mode == "Twist" else amount * 0.5
        p[~upper] = _shape(p[~upper], mid - start * half, length, -1.0, lower_amount, **shape)
    elif build_from == "High End":
        p = _shape(p, hi - start * height, max((end - start) * height, 1e-9), -1.0, amount, **shape)
    else:
        p = _shape(p, lo + start * height, max((end - start) * height, 1e-9), 1.0, amount, **shape)
    out[mask] = p
    return out


def _shape(p, x0, length, sign, amount, mode, frame, centre, direction, scale, one_way):
    """`p` deformed over `length` from `x0` along the axis, going up (`sign` 1) or down (-1)."""
    p = p.copy()
    a, b, c = frame
    along = (p[:, a] - x0) * sign
    f = np.clip(along / length, 0.0, 1.0)
    u = p[:, b] - centre[b]
    v = p[:, c] - centre[c]
    phi = np.radians(direction)
    d = np.array([np.cos(phi), np.sin(phi)])  # Direction, in the (b, c) plane
    side = u * d[0] + v * d[1]  # towards Direction
    keep = -u * d[1] + v * d[0]

    if mode == "Twist":
        theta = np.radians(amount) * f
        cos, sin = np.cos(theta), np.sin(theta)
        p[:, b] = centre[b] + u * cos - v * sin
        p[:, c] = centre[c] + u * sin + v * cos
    elif mode == "Taper":
        s = 1.0 + (float(scale) - 1.0) * f
        if one_way:
            side = side * s
            p[:, b] = centre[b] + side * d[0] - keep * d[1]
            p[:, c] = centre[c] + side * d[1] + keep * d[0]
        else:
            p[:, b] = centre[b] + u * s
            p[:, c] = centre[c] + v * s
    else:
        total = np.radians(amount)
        if abs(total) > 1e-9:
            radius = length / total
            inside = np.clip(along, 0.0, length)
            beyond = np.maximum(along - length, 0.0)
            angle = inside / radius
            r = radius - side
            new_along = r * np.sin(angle) + beyond * np.cos(angle)
            new_side = radius - r * np.cos(angle) + beyond * np.sin(angle)
            below = along < 0
            new_along = np.where(below, along, new_along)
            new_side = np.where(below, side, new_side)
            p[:, a] = x0 + sign * new_along
            p[:, b] = centre[b] + new_side * d[0] - keep * d[1]
            p[:, c] = centre[c] + new_side * d[1] + keep * d[0]
    return p


def _settings(node):
    return dict(
        mode=node.get_param("mode").value,
        axis=_AXES.get(node.get_param("axis").value, 1),
        amount=float(node.get_param("amount").value),
        start=float(node.get_param("range_start").value),
        end=float(node.get_param("range_end").value),
        direction=float(node.get_param("direction").value),
        scale=float(node.get_param("scale").value),
        build_from=node.get_param("build_from").value,
        one_way=bool(node.get_param("one_way").value),
        centre=(node.get_param("centre").value if node.get_param("centre") is not None else None) or CENTRES[0],
    )


def measured_on(mesh):
    """The shape the range is measured on: the points as they come in, or for an animated mesh
    primvars:rest, so every frame bends alike.

    Not rest on a mesh that isn't animated: chunks that move points (Move Points, Nudge, a
    Deform above) leave rest where the mesh was made, so a sphere squashed into a leaf was
    measured as the sphere, and bent as if it were a metre long.
    """
    return mesh.rest if mesh.times else mesh.points


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    settings = _settings(node)
    notes = []
    for mesh in meshes:
        try:
            mask = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.POINT, empty_is_all=True)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not mask.any():
            notes.append(mesh_edit.warn(node, mesh, f"'{node.get_param('group').value}' has no points"))
            continue
        by_time = {mesh_edit.reference_time(UsdGeom.Mesh(mesh.prim).GetPointsAttr()): mesh.points}
        for time in mesh.times:
            by_time[time] = mesh.points_at(time)
        rest = measured_on(mesh)
        moved = {t: deform(p, rest, mask, **settings) for t, p in by_time.items()}
        mesh_edit.author_points(stage, mesh, moved)
        notes.append(f"{settings['mode'].lower()} on {mesh_edit.describe(mask, mesh_edit.POINT)}")
    readout.value = "; ".join(notes)


def _mode_changed(owner, notice, sender):
    mode = owner.get_param("mode").value
    one_way = bool(owner.get_param("one_way").value)
    hidden = chunk.ChunkFlags.State.HIDDEN
    for name, show in (("amount", mode != "Taper"), ("direction", mode == "Bend" or (mode == "Taper" and one_way)),
                       ("scale", mode == "Taper"), ("one_way", mode == "Taper")):
        param = owner.get_param(name)
        param.unset_state(hidden) if show else param.set_state(hidden)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Deform")
    mode = chunk.Menu("mode", "Mode", menu_items=MODES, default_value="Bend",
                      tooltip="Bend round an arc, Twist round the axis, or Taper across it.")
    one_way = chunk.Checkbox("one_way", "One Way", default_value=False,
                             tooltip="Taper only along Direction (and back), so a box narrows to a wedge\n"
                                     "or a V, not to a point.")
    build_from = chunk.Menu("build_from", "Build From", menu_items=BUILD_FROM, default_value="Low End",
                            tooltip="Low End: the bottom stays put and the top bends. High End: the top\n"
                                    "stays put and the bottom bends. Middle: the middle stays put and both\n"
                                    "ends bend (each half takes half the Amount).")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="The points to deform: a group or selection text. Empty: the whole mesh."),
        mode,
        chunk.Menu("axis", "Axis", menu_items=list(_AXES), default_value="Y",
                   tooltip="The axis the shape is measured along."),
        chunk.Slider("amount", "Amount", default_value=45.0, min_value=-7200.0, max_value=7200.0, flags=_LABELED,
                     tooltip="Bend: the arc's angle. Twist: the turn at the end of the range, in degrees;\n"
                             "past 360 for more turns (3600: ten turns, a coil spring)."),
        chunk.Slider("direction", "Direction", default_value=0.0, min_value=-180.0, max_value=180.0, flags=_LABELED,
                     tooltip="Which way to bend (or with One Way, to taper), in degrees round the axis.\n"
                             "Axis X: 0 is +Y, 90 +Z, 180 -Y (down), -90 -Z. Axis Y: 0 is +X, 90 +Z.\n"
                             "Axis Z: 0 is +X, 90 +Y."),
        chunk.Slider("scale", "Scale", default_value=0.5, min_value=0.0, max_value=5.0, flags=_LABELED,
                     tooltip="Taper: the size across the axis at the end of the range, in both\n"
                             "directions across it unless One Way."),
        one_way,
        build_from,
        chunk.Slider("range_start", "Range Start", default_value=0.0, min_value=0.0, max_value=1.0, flags=_LABELED,
                     tooltip="Where along the axis the deformation starts: 0 is the end Build From\n"
                             "names (or the middle), 1 the far end (or both ends). High End measures\n"
                             "down from the top: 0.75 to 1 is the bottom quarter."),
        chunk.Slider("range_end", "Range End", default_value=1.0, min_value=0.0, max_value=1.0, flags=_LABELED,
                     tooltip="Where it reaches its full amount. Past it (towards the far end) the\n"
                             "shape is carried along at the full amount: a Taper stays at Scale there."),
        chunk.Menu("centre", "Centre", menu_items=CENTRES, default_value=CENTRES[0],
                   tooltip="The line along Axis that Twist turns about, Taper scales towards and Bend\n"
                           "curls round: the middle of the points' bounds, or the mesh's own origin\n"
                           "(a rod beside the axis twists into a coil)."),
        chunk.Label("readout", "", default_value=""),
    ])
    for name in ("scale", "one_way"):
        chunk_api.get_param(name).set_state(chunk.ChunkFlags.State.HIDDEN)
    chunk_api.add_callback(_mode_changed, sender=mode)
    chunk_api.add_callback(_mode_changed, sender=one_way)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="waves",
        requirements=["numpy>=2,<3"],
        description="""
        Bends, twists or tapers a mesh along an axis, within a range of its height.

        The shape is measured along Axis. Inside Range (0 bottom, 1 top) the deformation
        builds up; below it nothing moves, and above it the rest is carried along at the
        full amount. Build From: Low End (the bottom stays put), High End (the top stays
        put, Range is measured down from the top, and everything below Range End is
        carried along: for the bottom quarter use 0.75 to 1), or Middle (both ends, each
        taking half: a symmetric bend, a barrel or a spindle).
          - Bend: curves the range round an arc of Amount degrees, towards Direction:
            Axis X: 0 is +Y, 90 +Z, 180 -Y (down). Axis Y: 0 is +X, 90 +Z. Axis Z: 0 is
            +X, 90 +Y.
          - Twist: turns it round the axis by up to Amount degrees, any number of turns.
          - Taper: scales it across the axis in both directions, to Scale at the end of
            the range; One Way scales only along Direction, so a box narrows to a wedge.
        Centre: the line they work about, the bounds' middle or the Object Origin (twist
        a rod beside the axis into a coil spring).

        It needs points along the axis to bend: slice the mesh first (Loop Cut, Along the
        axis, Cuts 24, Slice on for a Profile Solid or anything with triangles). Group limits it to some points (empty: the whole mesh). An
        animated mesh is measured at rest and deformed on every frame.
        """,
    )
