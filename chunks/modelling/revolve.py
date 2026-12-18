"""Revolve chunk: a solid of revolution from a 2D profile, turned about the Y axis (a lathe).

Turned parts are a profile spun round an axis: a spindle's beads and coves, a bowl, a vase, a
knob, a washing machine's drum and door ring, a lamp's base. Built from stacked cylinders they
step; sand3d's answer is `revolve(profile)`, and this is that.

The profile is r y pairs (r the distance from the axis, y the height), in order along the
outline. A closed profile (Closed on) is a ring's section: a door seal, a torus-like rim. An
open profile is a surface; where its ends lie on the axis (r = 0) it closes there in a pole, so
`0 0, 0.07 0, 0.06 0.02, 0 0.02` is a lamp base, solid. Writes face groups `outside` (all the
spun faces) and `start`/`end` (the caps when Angle is under 360), so Bevel, Select and Normals
can work on it.

Flats cut flat faces into the turned part, evenly round the axis, Flat Distance from it, the
first's middle at Flat Angle (degrees from +Z towards +X, as Angle): 6 for a hex nut or a
hex boss (Flat Distance half the size across flats), 4 for a square shank, 2 for a spanner's
flats on a spindle, 1 for a collar or a D-shaft with one flat side. Only the round past Flat
Distance is cut, so a turned chamfer on the profile rounds off a nut's corners as on a real
one. The flat faces are face group `flats`.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import re
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, Vt

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]
if "profile_solid" not in sys.modules:   # its ear clipping caps a section part-way round
    _spec = importlib.util.spec_from_file_location("profile_solid", Path(__file__).with_name("profile_solid.py"))
    sys.modules["profile_solid"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["profile_solid"])
profile_solid = sys.modules["profile_solid"]
if "shapes" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("shapes", Path(__file__).with_name("shapes.py"))
    sys.modules["shapes"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["shapes"])
shapes = sys.modules["shapes"]

# Under usd_chunks, whose handler prints: a warning here reaches the script that ran the chunk.
logger = logging.getLogger(f"usd_chunks.{__name__}")

_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_ON_AXIS = 1e-9


class ProfileError(ValueError):
    """The profile can't make a solid of revolution."""


def parse_profile(text: str) -> np.ndarray:
    """(n, 2) r y points from text: numbers in pairs, any separators."""
    values = [float(v) for v in _NUMBER.findall(text or "")]
    if len(values) % 2:
        raise ProfileError(f"{len(values)} numbers: the profile needs them in pairs (r y)")
    points = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2:
        raise ProfileError("the profile needs two points or more")
    if (points[:, 0] < -_ON_AXIS).any():
        raise ProfileError("a radius is below 0: r is the distance from the axis")
    points[:, 0] = np.maximum(points[:, 0], 0.0)
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-12
    return points[keep]


def column_angles(profile: np.ndarray, segments: int, angle: float, flats: int = 0, flat_distance: float = 0.0,
                  flat_angle: float = 0.0) -> np.ndarray:
    """The angles (radians, from +Z towards +X) of the columns round the axis: `segments` even steps, and with
    flats also where each flat meets the round (for every profile radius past it) and where two flats meet,
    so the flats' edges are sharp. Ascending; for a full turn without its 2 pi end."""
    full = angle >= 360.0 - 1e-6
    total = math.radians(angle)
    base = np.linspace(0.0, total, segments + (0 if full else 1), endpoint=not full)
    if flats <= 0:
        return base
    pitch = 2 * math.pi / flats
    centres = math.radians(flat_angle) + pitch * np.arange(flats)
    extra = []
    for r in np.unique(profile[:, 0]):
        if r > flat_distance + 1e-12:
            half = math.acos(flat_distance / r)
            if flats == 1 or half < pitch / 2:          # the flat meets the round at +- half from its middle
                extra += [centres - half, centres + half]
    if flats > 1:
        extra.append(centres + pitch / 2)               # two flats meet
    extra = np.mod(np.concatenate(extra), 2 * math.pi) if extra else np.zeros(0)
    if not full:
        extra = extra[(extra > 0) & (extra < total)]
    out = np.sort(np.concatenate([base, extra]))
    keep = np.ones(len(out), dtype=bool)
    keep[1:] = np.diff(out) > 1e-7
    if full and len(out) > 1 and out[-1] > 2 * math.pi - 1e-7:
        keep[-1] = False
    return out[keep]


def flat_radius(r: float, a: np.ndarray, flats: int, flat_distance: float, flat_angle: float) -> np.ndarray:
    """The radius at angles `a` of a round of radius r with `flats` flats cut Flat Distance from the axis."""
    a = np.asarray(a, dtype=np.float64)
    if flats <= 0 or r <= flat_distance:
        return np.full(a.shape, float(r))
    pitch = 2 * math.pi / flats
    off = np.mod(a - math.radians(flat_angle) + pitch / 2, pitch) - pitch / 2   # from the nearest flat's middle
    c = np.cos(off)
    cut = np.where(c > 1e-12, flat_distance / np.maximum(c, 1e-12), np.inf)
    return np.minimum(float(r), cut)


def build(profile: np.ndarray, segments: int, angle: float, closed: bool, flats: int = 0,
          flat_distance: float = 0.0, flat_angle: float = 0.0):
    """(points, face counts, face indices, {group: face ids}) of the profile turned `angle` degrees. With
    `flats`, that many flats evenly round the axis, `flat_distance` from it, the first's middle at
    `flat_angle` degrees: a hex nut (6, half its size across flats), a collar flat on top (1)."""
    if closed and len(profile) > 2 and np.allclose(profile[0], profile[-1]):
        profile = profile[:-1]
    full = angle >= 360.0 - 1e-6
    angles = column_angles(profile, segments, angle, flats, flat_distance, flat_angle)
    columns = len(angles)
    steps = columns if full else columns - 1
    n = len(profile)
    on_axis = profile[:, 0] <= _ON_AXIS
    # One point for a profile point on the axis, else one per column.
    index = np.zeros((n, columns), dtype=np.int64)
    points = []
    for i, (r, y) in enumerate(profile):
        if on_axis[i]:
            index[i, :] = len(points)
            points.append((0.0, y, 0.0))
            continue
        radii = flat_radius(r, angles, flats, flat_distance, flat_angle)
        for j, (a, rr) in enumerate(zip(angles, radii)):
            index[i, j] = len(points)
            points.append((rr * math.sin(a), y, rr * math.cos(a)))
    counts, indices, groups = [], [], {"outside": [], "start": [], "end": []}
    rows = n if closed else n - 1
    for i in range(rows):
        k = (i + 1) % n
        if on_axis[i] and on_axis[k]:
            continue  # a span along the axis spins to nothing
        for j in range(steps):
            m = (j + 1) % columns
            quad = [index[i, j], index[k, j], index[k, m], index[i, m]]
            face = [v for x, v in enumerate(quad) if v != quad[x - 1]] if (on_axis[i] or on_axis[k]) else quad
            groups["outside"].append(len(counts))
            counts.append(len(face))
            indices += [int(v) for v in face]
    if not full and (closed or (on_axis[0] and on_axis[-1])):
        # The section caps both cut ends: a closed ring's section, or an open profile that starts and ends
        # on the axis (a solid, its section closed by the axis). Ear-clipped, as a section may be concave.
        # A side quad at the start holds the edge i -> i+1 of the section, at the end i+1 -> i: a cap shares
        # each edge the other way round, so the end cap runs along the profile's order and the start against it.
        if len(profile) >= 3:
            for group, j, along in (("start", 0, False), ("end", columns - 1, True)):
                for tri in _section_triangles(profile, along):
                    groups[group].append(len(counts))
                    counts.append(3)
                    indices += [int(index[t, j]) for t in tri]
    points = np.asarray(points, dtype=np.float64)
    if flats > 0:
        # A flat cuts away the round past it: rows that end up on the same spot are one point, and faces
        # left with no area go.
        points, counts, indices, groups = _weld(points, counts, indices, groups)
        groups["flats"] = _flat_faces(points, counts, indices, flats, flat_distance, flat_angle)
    # Wind so faces point away from the axis on a profile drawn bottom to top, outside: check one face.
    if counts and _faces_inward(points, counts, indices):
        flipped, at = [], 0
        for c in counts:
            flipped += indices[at:at + c][::-1]
            at += c
        indices = flipped
    return points, counts, indices, groups


def _weld(points, counts, indices, groups):
    """Points on the same spot merged; faces then left with fewer than 3 corners dropped (groups kept)."""
    keys, remap, kept = {}, np.empty(len(points), dtype=np.int64), []
    for i, p in enumerate(np.round(points, 10)):
        k = (float(p[0]) + 0.0, float(p[1]) + 0.0, float(p[2]) + 0.0)   # + 0.0: -0.0 and 0.0 are one spot
        if k not in keys:
            keys[k] = len(kept)
            kept.append(points[i])
        remap[i] = keys[k]
    new_id, new_counts, new_indices, at = {}, [], [], 0
    for f, c in enumerate(counts):
        face = [int(remap[v]) for v in indices[at:at + c]]
        at += c
        face = [v for k, v in enumerate(face) if v != face[k - 1]]
        if len(face) >= 3:
            new_id[f] = len(new_counts)
            new_counts.append(len(face))
            new_indices += face
    groups = {g: [new_id[f] for f in ids if f in new_id] for g, ids in groups.items()}
    return np.asarray(kept), new_counts, new_indices, groups


def _flat_faces(points, counts, indices, flats, flat_distance, flat_angle) -> list[int]:
    """The faces lying in one of the flats' planes."""
    centres = math.radians(flat_angle) + 2 * math.pi / flats * np.arange(flats)
    dirs = np.stack([np.sin(centres), np.zeros(flats), np.cos(centres)], axis=1)
    tol = 1e-7 + 1e-6 * flat_distance
    out, at = [], 0
    for f, c in enumerate(counts):
        face = points[indices[at:at + c]]
        at += c
        along = face @ dirs.T                           # (c, flats): how far out along each flat's normal
        if np.any(np.all(np.abs(along - flat_distance) < tol, axis=0)):
            out.append(f)
    return out


def _section_triangles(section: np.ndarray, along: bool) -> list[tuple[int, int, int]]:
    """Triangles covering the section (a simple polygon, concave allowed), each wound along the polygon's
    point order (`along`) or against it."""
    if profile_solid.signed_area(section) > 0:
        tris = profile_solid.ear_clip(section)                  # anticlockwise: along the point order
    else:
        last = len(section) - 1
        tris = [(last - a, last - b, last - c) for a, b, c in profile_solid.ear_clip(section[::-1])]  # against
        tris = [(c, b, a) for a, b, c in tris]                  # now along
    return tris if along else [(c, b, a) for a, b, c in tris]


def _faces_inward(points, counts, indices) -> bool:
    """Whether the mesh's faces point in: the signed volume (closed) or the outermost face's normal (open)."""
    at, volume = 0, 0.0
    best, best_r = None, -1.0
    for c in counts:
        face = points[indices[at:at + c]]
        for t in range(1, c - 1):
            volume += float(np.dot(face[0], np.cross(face[t], face[t + 1])))
        centre = face.mean(axis=0)
        r = math.hypot(centre[0], centre[2])
        if r > best_r:
            normal = np.cross(face[1] - face[0], face[-1] - face[0])
            best, best_r = (normal, centre), r
        at += c
    if abs(volume) > 1e-12:
        return volume < 0
    normal, centre = best
    return float(normal[0] * centre[0] + normal[2] * centre[2]) < 0


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    path_text = (node.get_param("prim_path").value or "").strip()
    if not path_text or not Sdf.Path.IsValidPathString(path_text) or not Sdf.Path(path_text).IsAbsolutePath():
        readout.value = "give the solid a prim path, e.g. /Table/leg"
        return
    try:
        profile = parse_profile(node.get_param("profile").value)
        angle = float(node.get_param("angle").value)
        if not 0.0 < angle <= 360.0:
            raise ProfileError("Angle must be more than 0 and at most 360")
        segments = int(node.get_param("segments").value)
        if segments < 3:
            raise ProfileError("Segments must be 3 or more")
        flats = int(node.get_param("flats").value)
        flat_distance = float(node.get_param("flat_distance").value)
        if flats and flat_distance <= 0:
            raise ProfileError("Flats: give Flat Distance, how far each flat is from the axis (half across flats)")
        points, counts, indices, groups = build(profile, segments, angle, bool(node.get_param("closed").value),
                                                flats, flat_distance, float(node.get_param("flat_angle").value))
        if not counts:
            raise ProfileError("the profile lies on the axis: give it a radius")
    except ProfileError as exc:
        readout.value = str(exc)
        return
    path = Sdf.Path(path_text)
    for parent in reversed(path.GetPrefixes()[:-1]):
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Xform.Define(stage, parent)
    mesh = UsdGeom.Mesh.Define(stage, path)
    points = shapes.place(node, points)
    vt_points = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))
    mesh.GetPointsAttr().Set(vt_points)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(indices))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(vt_points))
    mesh_edit.write_groups(stage, path, {name: mesh_edit.Group(mesh_edit.FACE, np.asarray(ids))
                                         for name, ids in groups.items() if ids}, None)
    readout.value = f"{len(profile)} profile points, {len(counts)} faces at {path}"


def main():
    c = chunk.Chunk("Revolve")
    c.add_params([
        chunk.LineEdit("prim_path", "Prim Path", default_value="/revolve", flags=_LABELED,
                       tooltip="The mesh to make, e.g. /Table/leg."),
        chunk.LineEdit("profile", "Profile", default_value="0 0, 0.07 0, 0.06 0.02, 0 0.02", flags=_LABELED,
                       tooltip="The section, r y pairs: r the distance from the Y axis, y the height, in\n"
                               "order along the outline. An end on the axis (r = 0) closes the solid there."),
        chunk.Slider("segments", "Segments", default_value=48, min_value=3, max_value=256, flags=_LABELED,
                     tooltip="Faces round the axis."),
        chunk.Slider("angle", "Angle", default_value=360.0, min_value=1.0, max_value=360.0, flags=_LABELED,
                     tooltip="How far round, in degrees, from +Z towards +X. 360: all the way."),
        chunk.Checkbox("closed", "Closed", default_value=False,
                       tooltip="On: the profile's last point joins its first (a ring's section, e.g. a door seal)."),
        chunk.Slider("flats", "Flats", default_value=0, min_value=0, max_value=64, is_int=True, flags=_LABELED,
                     tooltip="Flat faces cut evenly round the part: 6 for a hex nut or a hex boss, 4 for a square\n"
                             "shank, 1 for a collar or a D-shaft flat on one side. 0: round all the way."),
        chunk.Slider("flat_distance", "Flat Distance", default_value=0.0, min_value=0.0, max_value=10.0,
                     flags=_LABELED,
                     tooltip="Flats: how far each flat is from the axis (half the size across flats). Only\n"
                             "the round past it is cut, so a chamfer on the profile rounds a nut's corners."),
        chunk.Slider("flat_angle", "Flat Angle", default_value=0.0, min_value=-360.0, max_value=360.0,
                     flags=_LABELED,
                     tooltip="Flats: the direction of the first flat's middle, degrees from +Z towards +X (as\n"
                             "Angle). 0: facing +Z."),
        *shapes.placement_params(chunk),
        chunk.Label("readout", "not run yet", default_value="not run yet"),
    ])
    return c


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="cube",
        requirements=["numpy>=2,<3", "manifold3d>=3,<4"],
        description="""
        Makes a solid of revolution: a 2D profile turned about the Y axis, like a lathe.

        For turned parts: a spindle's beads and coves, a bowl, a vase, a knob, a drum, a door
        ring, a lamp base. Profile is r y pairs (r from the axis, y the height); ends on the
        axis close the solid there. Closed joins the last point to the first, for a ring's
        section. Flats cuts flat faces round it, Flat Distance from the axis: 6 for a hex
        nut, 1 for a collar flat on one side. Writes face groups outside, flats, and start
        and end when Angle is under 360.
        """,
    )
