"""Sweep chunk: a section (circle, rectangle or outline) carried along a path, as a solid.

The part most everyday objects need and boxes can't give: a mug's or a kettle's handle, a
spout, a faucet's swan neck, a coat hook, a wire bucket handle, a picture frame's moulding
round its rectangle, a bicycle's bent tubes, a padlock's shackle, a coil spring, a bolt's
thread, a hose on its reel. sand3d's answer is `sweep(profile, path)`; this is that.

Path, by Path Type:
- Points: x y z triples. Corner Radius rounds every corner with an arc of that radius (a
  bent pipe); 0 leaves them sharp and mitred (a frame, a moulding). Smooth runs a spline
  through the points instead (a swan neck, a hook).
- Arc: a circle's arc in a plane, Arc Radius, from Start to End degrees (a handle, a ring).
- Helix: round the Y axis, Helix Radius, Pitch per turn, Turns (a spring, a thread).
- Curves: every curve of a BasisCurves prim on the stage (what Rope, Vine or hair grew).
Closed joins the path's end to its start (a frame, a ring, a chain link), with no caps.

The section is drawn in its own plane, u across and v up, centred on the path; the path's
start is its first point. Its frame is carried along without spinning (rotation minimising),
so a rectangle stays level round a bend; Twist turns it along the way and End Scale grows or
shrinks it towards the end (a tapering spout, a horn). Writes face groups sides, start and end,
and smooth normals round a round section (split at the section's sharp corners and the caps).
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

for _name in ("mesh_edit", "profile_solid", "shapes"):
    if _name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_name, Path(__file__).with_name(f"{_name}.py"))
        sys.modules[_name] = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(sys.modules[_name])
mesh_edit = sys.modules["mesh_edit"]
profile_solid = sys.modules["profile_solid"]
shapes = sys.modules["shapes"]

# Under usd_chunks, whose handler prints: a warning here reaches the script that ran the chunk.
logger = logging.getLogger(f"usd_chunks.{__name__}")

_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

SECTIONS = ["Circle", "Rectangle", "Outline"]
PATHS = ["Points", "Arc", "Helix", "Curves"]
PLANES = {"XY": (0, 1), "YZ": (1, 2), "ZX": (2, 0)}


class SweepError(ValueError):
    """The section or the path can't make a solid."""


# ------------------------------------------------------------------ sections

def circle(radius: float, sides: int) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    return np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)


def rectangle(width: float, height: float) -> np.ndarray:
    w, h = width / 2, height / 2
    return np.array([(-w, -h), (w, -h), (w, h), (-w, h)], dtype=np.float64)


def section_points(kind: str, radius: float, sides: int, width: float, height: float, outline: str):
    """The section's loops ((n, 2) u v arrays: outer anticlockwise, holes clockwise), and whether it is
    round (normals smooth across it)."""
    if kind == "Circle":
        if radius <= 0:
            raise SweepError("Radius must be more than 0")
        return [circle(radius, max(3, sides))], True
    if kind == "Rectangle":
        if width <= 0 or height <= 0:
            raise SweepError("Width and Height must be more than 0")
        return [rectangle(width, height)], False
    try:
        if shapes.is_plain(outline):
            pts = profile_solid.parse_outline(outline)
            loops = [pts[::-1] if profile_solid.signed_area(pts) < 0 else pts]
        else:
            loops = shapes.parse(outline)
    except (profile_solid.OutlineError, shapes.ShapeError) as exc:
        raise SweepError(f"Outline: {exc}") from exc
    # Round when every corner turns by less than 30 degrees (a circle, a ring, an ellipse).
    return loops, all(_max_turn(lp) < 30.0 for lp in loops)


def _max_turn(loop: np.ndarray) -> float:
    d = np.diff(np.vstack([loop, loop[:1]]), axis=0)
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs((np.diff(np.concatenate([a, a[:1]])) + 180.0) % 360.0 - 180.0)
    return float(turn.max())


# ------------------------------------------------------------------ paths

def parse_points(text: str) -> np.ndarray:
    values = [float(v) for v in _NUMBER.findall(text or "")]
    if len(values) % 3:
        raise SweepError(f"{len(values)} numbers: the path's points need them in threes (x y z)")
    pts = np.asarray(values, dtype=np.float64).reshape(-1, 3)
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9
    pts = pts[keep]
    if len(pts) < 2:
        raise SweepError("the path needs two points or more")
    return pts


def catmull_rom(points: np.ndarray, closed: bool, per_span: int) -> np.ndarray:
    """A centripetal Catmull-Rom spline through the points, `per_span` samples per span."""
    p = points
    n = len(p)
    if n < 3:
        return p
    ext = np.vstack([p[-1], p, p[0], p[1]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    spans = n if closed else n - 1
    out = []
    for i in range(spans):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]

        def knot(a, b, t):
            return t + max(np.linalg.norm(b - a), 1e-9) ** 0.5

        t0 = 0.0
        t1 = knot(p0, p1, t0)
        t2 = knot(p1, p2, t1)
        t3 = knot(p2, p3, t2)
        for s in range(per_span):
            t = t1 + (t2 - t1) * s / per_span
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    if not closed:
        out.append(p[-1])
    return np.asarray(out)


def round_corners(points: np.ndarray, radius: float, closed: bool, per_corner: int) -> np.ndarray:
    """The polyline with each corner replaced by an arc of `radius` (shrunk where the legs are short)."""
    n = len(points)
    if radius <= 0 or n < 3:
        return points
    out = []
    corners = range(n) if closed else range(1, n - 1)
    if not closed:
        out.append(points[0])
    for i in corners:
        a, b, c = points[i - 1], points[i], points[(i + 1) % n]
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        cos_t = float(np.clip(np.dot(u, v), -1.0, 1.0))
        theta = math.acos(cos_t)                      # the angle between the legs
        if theta > math.pi - 1e-4 or theta < 1e-4:
            out.append(b)                             # straight on (or doubling back): no arc
            continue
        half = theta / 2
        # Distance from the corner to where the arc meets each leg, at most half of the shorter leg.
        d = min(radius / math.tan(half), 0.5 * lu, 0.5 * lv)
        r = d * math.tan(half)
        p0, p1 = b + u * d, b + v * d
        bis = (u + v) / np.linalg.norm(u + v)
        centre = b + bis * (r / math.sin(half))
        e0, e1 = p0 - centre, p1 - centre
        sweep_angle = math.pi - theta
        axis = np.cross(e0, e1)
        axis /= np.linalg.norm(axis)
        for k in range(per_corner + 1):
            out.append(centre + _rotate(e0, axis, sweep_angle * k / per_corner))
    if not closed:
        out.append(points[-1])
    return np.asarray(out)


def _rotate(v, axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1 - c)


def arc_points(radius: float, start: float, end: float, plane: str, steps: int) -> np.ndarray:
    a, b = PLANES[plane]
    angles = np.radians(np.linspace(start, end, steps + 1))
    pts = np.zeros((len(angles), 3))
    pts[:, a] = radius * np.cos(angles)
    pts[:, b] = radius * np.sin(angles)
    return pts


def helix_points(radius: float, pitch: float, turns: float, per_turn: int) -> np.ndarray:
    steps = max(2, int(math.ceil(abs(turns) * per_turn)))
    t = np.linspace(0.0, turns, steps + 1)
    a = 2.0 * math.pi * t
    return np.stack([radius * np.cos(a), pitch * t, -radius * np.sin(a)], axis=1)


# ------------------------------------------------------------------ the sweep

def frames(path: np.ndarray, closed: bool):
    """Per path point: the tangent (mitre normal), the section's u and v axes, and the mitre stretch
    (direction and factor) that keeps the section's width where the path turns."""
    n = len(path)
    seg = np.diff(np.vstack([path, path[:1]]) if closed else path, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    seg_dir = seg / seg_len[:, None]
    m = len(seg_dir)
    tangents, stretch = np.zeros((n, 3)), []
    for i in range(n):
        if closed:
            t_in, t_out = seg_dir[i - 1], seg_dir[i % m]
        else:
            t_in = seg_dir[max(i - 1, 0)]
            t_out = seg_dir[min(i, m - 1)]
        t = t_in + t_out
        norm = np.linalg.norm(t)
        t = t / norm if norm > 1e-9 else t_out
        tangents[i] = t
        cos_half = float(np.clip(np.dot(t, t_out), 0.05, 1.0))   # a full U-turn is capped at x20
        k = t_out - t_in
        k = k - np.dot(k, t) * t
        kn = np.linalg.norm(k)
        stretch.append((k / kn if kn > 1e-9 else None, 1.0 / cos_half))
    # Rotation-minimising frames, transported by reflection (Wang et al. 2008, double reflection).
    first = tangents[0]
    helper = np.array([0.0, 1.0, 0.0]) if abs(first[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v_axis = helper - np.dot(helper, first) * first
    v_axis /= np.linalg.norm(v_axis)
    us, vs = np.zeros((n, 3)), np.zeros((n, 3))
    vs[0] = v_axis
    us[0] = np.cross(v_axis, first)
    for i in range(n - 1):
        v1 = path[i + 1] - path[i]
        c1 = np.dot(v1, v1)
        r_l = vs[i] - (2.0 / c1) * np.dot(v1, vs[i]) * v1
        t_l = tangents[i] - (2.0 / c1) * np.dot(v1, tangents[i]) * v1
        v2 = tangents[i + 1] - t_l
        c2 = np.dot(v2, v2)
        r_next = r_l - (2.0 / c2) * np.dot(v2, r_l) * v2 if c2 > 1e-18 else r_l
        r_next -= np.dot(r_next, tangents[i + 1]) * tangents[i + 1]
        r_next /= np.linalg.norm(r_next)
        vs[i + 1] = r_next
        us[i + 1] = np.cross(r_next, tangents[i + 1])
    closing_twist = 0.0
    if closed and n > 2:
        # The frame carried round a loop comes back turned; spread that turn along the loop.
        v1 = path[0] - path[-1]
        c1 = np.dot(v1, v1)
        r_l = vs[-1] - (2.0 / c1) * np.dot(v1, vs[-1]) * v1
        t_l = tangents[-1] - (2.0 / c1) * np.dot(v1, tangents[-1]) * v1
        v2 = tangents[0] - t_l
        c2 = np.dot(v2, v2)
        back = r_l - (2.0 / c2) * np.dot(v2, r_l) * v2 if c2 > 1e-18 else r_l
        closing_twist = math.atan2(np.dot(np.cross(back, vs[0]), tangents[0]), np.dot(back, vs[0]))
    lengths = np.concatenate([[0.0], np.cumsum(seg_len[: n - 1])])
    return tangents, us, vs, stretch, lengths, closing_twist


def build(section, round_section: bool, path: np.ndarray, closed: bool, twist: float = 0.0,
          end_scale: float = 1.0, caps: bool = True, offset_index: int = 0):
    """(points, counts, indices, groups, round) of the section swept along the path. `section` is one
    (n, 2) loop or a list of loops (a hollow section: outer anticlockwise, holes clockwise)."""
    loops = [section] if isinstance(section, np.ndarray) else list(section)
    flat = np.vstack(loops)
    if closed and len(path) > 2 and np.allclose(path[0], path[-1]):
        path = path[:-1]
    if len(path) < 2:
        raise SweepError("the path needs two points or more")
    if (abs(twist) > 1e-9 or abs(end_scale - 1.0) > 1e-9) and not closed:
        path = _densify(path, max(8, int(abs(twist) / 3) + 1))   # 3 degrees a ring: the quads stay near flat
    tangents, us, vs, stretch, lengths, closing_twist = frames(path, closed)
    n, k = len(path), len(flat)
    total = lengths[-1] + (float(np.linalg.norm(path[0] - path[-1])) if closed else 0.0)
    total = total if total > 0 else 1.0
    pts = np.zeros((n * k, 3))
    for i in range(n):
        f = lengths[i] / total
        angle = math.radians(twist) * f + (closing_twist * f if closed else 0.0)
        scale = 1.0 + (end_scale - 1.0) * f
        c, s = math.cos(angle), math.sin(angle)
        su = (flat[:, 0] * c - flat[:, 1] * s) * scale
        sv = (flat[:, 0] * s + flat[:, 1] * c) * scale
        ring = path[i] + su[:, None] * us[i] + sv[:, None] * vs[i]
        direction, factor = stretch[i]
        if direction is not None and factor > 1.0 + 1e-9:
            along = (ring - path[i]) @ direction
            ring = ring + ((factor - 1.0) * along)[:, None] * direction
        pts[i * k:(i + 1) * k] = ring
    counts, indices, groups = [], [], {"sides": [], "start": [], "end": [], "inside": []}
    rows = n if closed else n - 1
    start = 0
    for loop in loops:
        m = len(loop)
        hole = shapes.signed_area(loop) < 0
        for i in range(rows):
            i2 = (i + 1) % n
            for j in range(m):
                j2 = (j + 1) % m
                if hole:
                    groups["inside"].append(len(counts))
                groups["sides"].append(len(counts))
                counts.append(4)
                indices += [offset_index + i * k + start + j, offset_index + i * k + start + j2,
                            offset_index + i2 * k + start + j2, offset_index + i2 * k + start + j]
        start += m
    if not caps and not closed:
        # No caps: the first and last rings of side faces are the start and end (Attach puts a nozzle there).
        firsts, lasts = [], []
        at = 0
        for loop in loops:
            m = len(loop)
            firsts += list(range(at, at + m))
            lasts += list(range(at + (rows - 1) * m, at + rows * m))
            at += rows * m
        groups["start"], groups["end"] = firsts, lasts
    if caps and not closed:
        tris = profile_solid.ear_clip(flat) if len(loops) == 1 else shapes.triangulate(loops)
        for group, ring, flip in (("start", 0, True), ("end", n - 1, False)):
            for a, b, c in tris:
                tri = [offset_index + ring * k + a, offset_index + ring * k + b, offset_index + ring * k + c]
                groups[group].append(len(counts))
                counts.append(3)
                indices += tri[::-1] if flip else tri
    if _outer_faces_inward(pts, loops, k, path):
        flipped, at = [], 0
        for c in counts:
            flipped += indices[at:at + c][::-1]
            at += c
        indices = flipped
    return pts, counts, indices, {g: ids for g, ids in groups.items()}, round_section


def _densify(path: np.ndarray, rings: int) -> np.ndarray:
    """At least `rings` points along the path, split evenly by length, so a twist or a taper has rings
    to turn and shrink (a straight two-point path would otherwise go from start to end in one span)."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0 or len(path) >= rings:
        return path
    out = [path[0]]
    for i, length in enumerate(seg):
        pieces = max(1, int(round(rings * length / total)))
        for k in range(1, pieces + 1):
            out.append(path[i] + (path[i + 1] - path[i]) * k / pieces)
    return np.asarray(out)


def _outer_faces_inward(pts, loops, k, path) -> bool:
    """Whether the side faces as wound point into the solid: the outer loop's faces should point away
    from the path (checked over the first span, summed, so one odd corner doesn't decide)."""
    areas = [shapes.signed_area(lp) for lp in loops]
    outer = int(np.argmax(areas))
    start = sum(len(lp) for lp in loops[:outer])
    m = len(loops[outer])
    score = 0.0
    for j in range(m):
        a, b = start + j, start + (j + 1) % m
        quad = pts[[a, b, k + b, k + a]]
        normal = np.cross(quad[1] - quad[0], quad[3] - quad[0])
        score += float(np.dot(normal, quad.mean(axis=0) - (path[0] + path[1]) / 2))
    return score < 0


def face_varying_normals(points, counts, indices, groups, round_section, section_len):
    """Smooth across a round section and along the path; flat on caps and across a sharp section."""
    points = np.asarray(points)
    face_n = []
    at = 0
    for c in counts:
        f = points[indices[at:at + c]]
        nrm = np.zeros(3)
        for t in range(1, c - 1):
            nrm += np.cross(f[t] - f[0], f[t + 1] - f[0])
        face_n.append(nrm)
        at += c
    face_n = np.asarray(face_n)
    side = np.zeros(len(counts), dtype=bool)
    side[groups["sides"]] = True
    vert = np.zeros((len(points), 3))
    at = 0
    for fi, c in enumerate(counts):
        if side[fi] and round_section:
            for v in indices[at:at + c]:
                vert[v] += face_n[fi]
        at += c
    out = []
    at = 0
    for fi, c in enumerate(counts):
        for v in indices[at:at + c]:
            if side[fi] and round_section and np.linalg.norm(vert[v]) > 0:
                nv = vert[v]
            elif side[fi]:
                # Sharp section: smooth only along the path, by the two faces sharing this edge line.
                nv = face_n[fi]
            else:
                nv = face_n[fi]
            out.append(nv / max(np.linalg.norm(nv), 1e-20))
        at += c
    return np.asarray(out)


def curve_paths(stage, path_text: str):
    """The point lists of every curve of a BasisCurves prim (world space is not applied: the sweep is
    written beside the curves, under the same parent, so it lands where they are)."""
    prim = stage.GetPrimAtPath(path_text) if path_text and Sdf.Path.IsValidPathString(path_text) else None
    if not prim or not prim.IsA(UsdGeom.BasisCurves):
        raise SweepError(f"no BasisCurves prim at {path_text!r}: give Curves the path of one")
    curves = UsdGeom.BasisCurves(prim)
    pts = np.asarray(curves.GetPointsAttr().Get() or [], dtype=np.float64)
    counts = list(curves.GetCurveVertexCountsAttr().Get() or [])
    out, at = [], 0
    for c in counts:
        out.append(pts[at:at + c])
        at += c
    if not out:
        raise SweepError(f"{path_text} has no curves")
    return out


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()

    def p(name):
        return node.get_param(name).value

    path_text = (p("prim_path") or "").strip()
    if not path_text or not Sdf.Path.IsValidPathString(path_text) or not Sdf.Path(path_text).IsAbsolutePath():
        readout.value = f"give the sweep a valid prim path, e.g. /Mug/handle (not {path_text!r})"
        logger.warning("Sweep %s: %s", node.name, readout.value)
        return
    closed = bool(p("closed"))
    try:
        section, round_section = section_points(p("section"), float(p("radius")), int(p("sides")),
                                                float(p("width")), float(p("height")), p("outline"))
        kind = p("path_type")
        per = max(2, int(p("samples")))
        if kind == "Points":
            pts = parse_points(p("points"))
            if bool(p("smooth")):
                pts = catmull_rom(pts, closed, per)
            elif float(p("corner_radius")) > 0:
                pts = round_corners(pts, float(p("corner_radius")), closed, per)
            paths = [pts]
        elif kind == "Arc":
            paths = [arc_points(float(p("arc_radius")), float(p("arc_start")), float(p("arc_end")),
                                p("arc_plane"), max(2, int(per * abs(float(p("arc_end")) - float(p("arc_start"))) / 30)))]
        elif kind == "Helix":
            paths = [helix_points(float(p("helix_radius")), float(p("pitch")), float(p("turns")), per * 6)]
        else:
            paths = [catmull_rom(c, closed, per) if bool(p("smooth")) else c
                     for c in curve_paths(stage, (p("curves") or "").strip())]
        all_pts, counts, indices = [], [], []
        groups = {"sides": [], "start": [], "end": [], "inside": []}
        normals = []
        for path in paths:
            if len(path) < 2:
                continue
            base = sum(len(a) for a in all_pts)
            pts_i, counts_i, idx_i, groups_i, rnd = build(section, round_section, path, closed, float(p("twist")),
                                                          float(p("end_scale")), bool(p("caps")), base)
            local = [x - base for x in idx_i]
            normals.append(face_varying_normals(pts_i, counts_i, local, groups_i, rnd, len(section)))
            for g, ids in groups_i.items():
                groups[g] += [len(counts) + f for f in ids]
            all_pts.append(pts_i)
            counts += counts_i
            indices += idx_i
        if not counts:
            raise SweepError("nothing to sweep: every path is shorter than two points")
    except SweepError as exc:
        readout.value = str(exc)
        logger.warning("Sweep %s: %s", node.name, exc)
        return
    points = np.vstack(all_pts)
    path = Sdf.Path(path_text)
    for parent in reversed(path.GetPrefixes()[:-1]):
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Xform.Define(stage, parent)
    mesh = UsdGeom.Mesh.Define(stage, path)
    points, placed_normals = shapes.place(node, points, np.vstack(normals))
    vt_points = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))
    mesh.GetPointsAttr().Set(vt_points)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(i) for i in indices]))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(vt_points))
    nrm = placed_normals.astype(np.float32)
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(nrm)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh_edit.write_groups(stage, path, {name: mesh_edit.Group(mesh_edit.FACE, np.asarray(ids))
                                         for name, ids in groups.items() if ids}, None)
    readout.value = f"{len(paths)} path(s), {len(counts)} faces at {path}"


def main():
    c = chunk.Chunk("Sweep")
    c.add_params([
        chunk.LineEdit("prim_path", "Prim Path", default_value="/sweep", flags=_LABELED,
                       tooltip="The mesh to make, e.g. /Mug/handle."),
        chunk.Menu("section", "Section", menu_items=SECTIONS, default_value="Circle",
                   tooltip="What is swept: a circle (a wire, a pipe), a rectangle (a bar, a strap) or an\n"
                           "outline (a moulding, a rail's profile)."),
        chunk.Slider("radius", "Radius", default_value=0.01, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="The circle's radius."),
        chunk.Slider("sides", "Sides", default_value=16, min_value=3, max_value=128, is_int=True, flags=_LABELED,
                     tooltip="Faces round the circle."),
        chunk.Slider("width", "Width", default_value=0.02, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="The rectangle's width, along the section's u (across the path, level)."),
        chunk.Slider("height", "Height", default_value=0.01, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="The rectangle's height, along the section's v (up, where the path is level)."),
        chunk.LineEdit("outline", "Outline", default_value="-0.01 0, 0.01 0, 0.01 0.01, -0.01 0.01", flags=_LABELED,
                       tooltip="The section's corners, u v pairs round it, centred on the path (0 0 is on it).\n"
                               "u is across the path, v is up where the path is level."),
        chunk.Menu("path_type", "Path Type", menu_items=PATHS, default_value="Points",
                   tooltip="Points (a polyline or spline), Arc, Helix, or the curves of a BasisCurves prim."),
        chunk.LineEdit("points", "Points", default_value="0 0 0, 0 0.1 0, 0.1 0.1 0", flags=_LABELED,
                       tooltip="The path's points, x y z triples, in order."),
        chunk.Slider("corner_radius", "Corner Radius", default_value=0.0, min_value=0.0, max_value=2.0,
                     flags=_LABELED, tooltip="Rounds every corner of the Points with an arc (a bent pipe).\n"
                                             "0: sharp, mitred corners (a frame)."),
        chunk.Checkbox("smooth", "Smooth", default_value=False,
                       tooltip="A spline through the points (or the curves) instead of straight spans."),
        chunk.Slider("arc_radius", "Arc Radius", default_value=0.05, min_value=0.0, max_value=10.0, flags=_LABELED),
        chunk.Slider("arc_start", "Start", default_value=-90.0, min_value=-720.0, max_value=720.0, flags=_LABELED,
                     tooltip="Degrees, anticlockwise from the plane's first axis (XY: from +X towards +Y)."),
        chunk.Slider("arc_end", "End", default_value=90.0, min_value=-720.0, max_value=720.0, flags=_LABELED),
        chunk.Menu("arc_plane", "Arc Plane", menu_items=list(PLANES), default_value="XY",
                   tooltip="The plane the arc lies in, round the origin."),
        chunk.Slider("helix_radius", "Helix Radius", default_value=0.03, min_value=0.0, max_value=10.0,
                     flags=_LABELED, tooltip="The helix's radius round the Y axis."),
        chunk.Slider("pitch", "Pitch", default_value=0.01, min_value=-10.0, max_value=10.0, flags=_LABELED,
                     tooltip="How far it climbs per turn (negative: down; the thread's handedness)."),
        chunk.Slider("turns", "Turns", default_value=5.0, min_value=0.0, max_value=200.0, flags=_LABELED),
        chunk.LineEdit("curves", "Curves", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="A BasisCurves prim: each of its curves is swept (the mesh is written in the\n"
                               "curves' own space, so put it under the same parent)."),
        chunk.Slider("samples", "Samples", default_value=8, min_value=2, max_value=64, is_int=True, flags=_LABELED,
                     tooltip="Points per span of a spline, per rounded corner, per 30 degrees of arc;\n"
                             "a helix takes six times this per turn."),
        chunk.Checkbox("closed", "Closed", default_value=False,
                       tooltip="Join the path's end to its start (a frame, a ring), with no caps."),
        chunk.Slider("twist", "Twist", default_value=0.0, min_value=-3600.0, max_value=3600.0, flags=_LABELED,
                     tooltip="Degrees the section turns from the start to the end (a twisted bar)."),
        chunk.Slider("end_scale", "End Scale", default_value=1.0, min_value=0.0, max_value=10.0, flags=_LABELED,
                     tooltip="The section's size at the end, as a share of the start's (a tapering spout)."),
        chunk.Checkbox("caps", "Caps", default_value=True, tooltip="Close the start and the end (an open path)."),
        *shapes.placement_params(chunk),
        chunk.Label("readout", "not run yet", default_value="not run yet"),
    ])
    c.add_callback(_menus_changed, sender=c.get_param("section"))
    c.add_callback(_menus_changed, sender=c.get_param("path_type"))
    _show(c)
    return c


def _menus_changed(owner, notice, sender):
    _show(owner)


def _show(owner):
    hidden = chunk.ChunkFlags.State.HIDDEN
    section, kind = owner.get_param("section").value, owner.get_param("path_type").value
    shown = {
        "radius": section == "Circle", "sides": section == "Circle", "width": section == "Rectangle",
        "height": section == "Rectangle", "outline": section == "Outline",
        "points": kind == "Points", "corner_radius": kind == "Points", "smooth": kind in ("Points", "Curves"),
        "arc_radius": kind == "Arc", "arc_start": kind == "Arc", "arc_end": kind == "Arc", "arc_plane": kind == "Arc",
        "helix_radius": kind == "Helix", "pitch": kind == "Helix", "turns": kind == "Helix",
        "curves": kind == "Curves",
    }
    for name, show in shown.items():
        param = owner.get_param(name)
        param.unset_state(hidden) if show else param.set_state(hidden)


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="cube",
        requirements=["numpy>=2,<3", "manifold3d>=3,<4"],
        description="""
        Sweeps a section along a path into a solid: a handle, a bent pipe, a spring, a moulding.

        The section (circle, rectangle or outline) runs along the path: a handle, a spout, a
        hook, a bent pipe, a frame's moulding, a spring, a thread.

        Path Type Points takes x y z points, with Corner Radius for bent-pipe corners or Smooth
        for a spline; Arc, Helix, or every curve of a BasisCurves prim. Closed makes a loop.
        Twist and End Scale vary the section along the way. Face groups sides, start, end;
        smooth normals round a round section.
        """,
    )
