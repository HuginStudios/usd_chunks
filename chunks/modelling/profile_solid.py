"""Profile Solid chunk: a closed solid from a 2D outline, pushed Depth thick (a prism).

Most machine parts are a profile with thickness: a boom's banana side plate, a bucket's side,
a cab's side with its raked windscreen, a bracket, a counterweight's plan. Built from boxes and
cylinders they look like toys; sand3d's answer is a sketch extruded (extrude, revolve), and this
is the extrude.

The outline is points in the chosen plane (Plane XY: x y pairs, pushed along Z), drawn either
way round: it is wound so the faces point out. The caps are triangulated by ear clipping,
because renderers fan an n-gon from its first corner and a concave outline (the boom's bend)
then draws wrong. Writes face groups front (the cap on +axis), back and sides, so Bevel
(Along the push axis rounds the profile's corners), Select and Normals can work on it.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
import zlib
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, Vt

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]
if "shapes" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("shapes", Path(__file__).with_name("shapes.py"))
    sys.modules["shapes"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["shapes"])
shapes = sys.modules["shapes"]

# Under usd_chunks, whose handler prints: a warning here reaches the script that ran the chunk.
logger = logging.getLogger(f"usd_chunks.{__name__}")

_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED

#: Plane -> (the outline's two world axes, the axis it is pushed along).
PLANES = {"XY": (0, 1, 2), "YZ": (1, 2, 0), "ZX": (2, 0, 1)}
CUSTOM = "Custom"
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


#: customData key on the made mesh: the exact prism it is, for SDF Sculpt to use in place of its triangles.
PRISM_KEY = "sdf:prism"


def prism_data(loops, plane: str, depth: float, centred: bool, node, points) -> dict:
    """The solid as a prism: its loops in (u, v), pushed along w between lo and hi, then turned and moved
    by the node's Rotate and Translate. `check` is the made points' crc32, so a reader can tell the mesh
    has not been changed since."""
    r = [float(v) for v in node.get_param("rotate").value] if node.get_param("rotate") else [0.0, 0.0, 0.0]
    t = [float(v) for v in node.get_param("translate").value] if node.get_param("translate") else [0.0] * 3
    lo, hi = (-depth / 2, depth / 2) if centred else (0.0, depth)
    return {"uvw": Vt.IntArray(list(PLANES[plane])), "lo": float(lo), "hi": float(hi),
            "counts": Vt.IntArray([len(loop) for loop in loops]),
            "loops": Vt.DoubleArray(np.concatenate(loops).ravel().tolist()),
            "rotation": Vt.DoubleArray(shapes.rotation(r).ravel().tolist()), "translate": Vt.DoubleArray(t),
            "check": int(zlib.crc32(np.ascontiguousarray(points, dtype=np.float32).tobytes()))}


class OutlineError(ValueError):
    """The outline can't make a solid."""


def parse_outline(text: str) -> np.ndarray:
    """(n, 2) points from text: numbers in pairs, any separators ('0 0, 1 0, 1 1' or '0,0; 1,0')."""
    values = [float(v) for v in _NUMBER.findall(text or "")]
    if len(values) % 2:
        raise OutlineError(f"{len(values)} numbers: the outline needs them in pairs (u v)")
    points = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    if len(points) > 1 and np.allclose(points[0], points[-1]):
        points = points[:-1]  # closed by repeating the first point
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-12
    points = points[keep]
    if len(points) < 3:
        raise OutlineError("the outline needs three points or more")
    if crosses_itself(points):
        raise OutlineError("the outline crosses itself: draw it as one loop that doesn't")
    if abs(signed_area(points)) < 1e-12:
        raise OutlineError("the outline has no area: its points lie on a line")
    return points


def crosses_itself(points: np.ndarray) -> bool:
    """Whether two edges that don't share a corner cross (touching counts)."""
    n = len(points)

    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)

    def on(a, b, p):
        return min(a[0], b[0]) - 1e-12 <= p[0] <= max(a[0], b[0]) + 1e-12 and \
            min(a[1], b[1]) - 1e-12 <= p[1] <= max(a[1], b[1]) + 1e-12

    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or j == (i + 1) % n:
                continue  # neighbours share a corner
            c, d = points[j], points[(j + 1) % n]
            o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
            if o1 != o2 and o3 != o4:
                return True
            if (o1 == 0 and on(a, b, c)) or (o2 == 0 and on(a, b, d)) or \
                    (o3 == 0 and on(c, d, a)) or (o4 == 0 and on(c, d, b)):
                return True
    return False


def signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def ear_clip(points: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles (anticlockwise, indices into `points`) covering a simple anticlockwise polygon."""
    idx = list(range(len(points)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= -1e-12 and cross(b, c, p) >= -1e-12 and cross(c, a, p) >= -1e-12

    guard = 0
    while len(idx) > 3 and guard < 10 * len(points) ** 2:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = points[i0], points[i1], points[i2]
            if cross(a, b, c) <= 1e-14:
                continue  # a reflex (or flat) corner is not an ear
            if any(inside(points[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            raise OutlineError("the outline crosses itself: draw it as one loop that doesn't")
    tris.append(tuple(idx))
    return tris


def build(outline: np.ndarray, depth: float, plane: str, centred: bool):
    """(points (2n, 3), face counts, face indices, {group: face ids}) of the solid."""
    if signed_area(outline) < 0:
        outline = outline[::-1]
    n = len(outline)
    u, v, w = PLANES[plane]
    lo, hi = (-depth / 2, depth / 2) if centred else (0.0, depth)
    points = np.zeros((2 * n, 3))
    for layer, at in enumerate((lo, hi)):
        points[layer * n:(layer + 1) * n, u] = outline[:, 0]
        points[layer * n:(layer + 1) * n, v] = outline[:, 1]
        points[layer * n:(layer + 1) * n, w] = at
    tris = ear_clip(outline)
    counts, indices, groups = [], [], {"front": [], "back": [], "sides": []}
    # u x v = w for every plane here, so anticlockwise in (u, v) faces +w: the front cap at hi.
    for a, b, c in tris:
        groups["front"].append(len(counts))
        counts.append(3)
        indices += [n + a, n + b, n + c]
    for a, b, c in tris:
        groups["back"].append(len(counts))
        counts.append(3)
        indices += [c, b, a]
    for i in range(n):
        j = (i + 1) % n
        groups["sides"].append(len(counts))
        counts.append(4)
        indices += [i, j, n + j, n + i]
    return points, counts, indices, groups


def build_loops(loops: list[np.ndarray], depth: float, plane: str, centred: bool):
    """Like build, for an outline with holes or several pieces (from the shape language): outer loops
    anticlockwise, holes clockwise. The holes' walls go to the group 'holes' as well as 'sides'."""
    u, v, w = PLANES[plane]
    lo, hi = (-depth / 2, depth / 2) if centred else (0.0, depth)
    flat = np.vstack(loops)
    m = len(flat)
    points = np.zeros((2 * m, 3))
    for layer, at in enumerate((lo, hi)):
        points[layer * m:(layer + 1) * m, u] = flat[:, 0]
        points[layer * m:(layer + 1) * m, v] = flat[:, 1]
        points[layer * m:(layer + 1) * m, w] = at
    counts, indices = [], []
    groups = {"front": [], "back": [], "sides": [], "holes": []}
    tris = shapes.triangulate(loops)
    for a, b, c in tris:
        groups["front"].append(len(counts))
        counts.append(3)
        indices += [m + a, m + b, m + c]
    for a, b, c in tris:
        groups["back"].append(len(counts))
        counts.append(3)
        indices += [c, b, a]
    start = 0
    for loop in loops:
        k = len(loop)
        hole = shapes.signed_area(loop) < 0
        for i in range(k):
            a, b = start + i, start + (i + 1) % k
            if hole:
                groups["holes"].append(len(counts))
            groups["sides"].append(len(counts))
            counts.append(4)
            indices += [a, b, m + b, m + a]
        start += k
    return points, counts, indices, {g: ids for g, ids in groups.items() if ids}


def inset(loop: np.ndarray, d: float) -> np.ndarray:
    """The loop moved `d` towards the material, point for point (mitred), so rings of different insets
    can be joined face to face. The material is on each edge's left: inside an anticlockwise outer
    loop, outside a clockwise hole. A mitre is capped at 3 d on a sharp corner."""
    nxt, prv = np.roll(loop, -1, axis=0), np.roll(loop, 1, axis=0)
    e_out = nxt - loop
    e_in = loop - prv
    e_out /= np.maximum(np.linalg.norm(e_out, axis=1, keepdims=True), 1e-15)
    e_in /= np.maximum(np.linalg.norm(e_in, axis=1, keepdims=True), 1e-15)
    left_out = np.stack([-e_out[:, 1], e_out[:, 0]], axis=1)
    left_in = np.stack([-e_in[:, 1], e_in[:, 0]], axis=1)
    bis = left_out + left_in
    norm = np.linalg.norm(bis, axis=1, keepdims=True)
    bis = np.where(norm > 1e-12, bis / np.maximum(norm, 1e-15), left_out)
    cos_half = np.clip(np.sum(bis * left_out, axis=1, keepdims=True), 1.0 / 3.0, 1.0)
    return loop + bis * (d / cos_half)


def build_rounded(loops: list[np.ndarray], depth: float, plane: str, centred: bool, radius: float,
                  segments: int):
    """Like build_loops, with every edge round the front and back rounded off by a quarter circle of
    `radius` (clamped to half the depth): the profile's rim, round or chamfered (1 segment), made in the
    solid itself, so it holds on any outline. Groups: front, back (the flat caps), sides, round, holes."""
    u, v, w = PLANES[plane]
    lo, hi = (-depth / 2, depth / 2) if centred else (0.0, depth)
    r = float(min(radius, depth / 2 * 0.999))
    segs = max(1, int(segments))
    # Rings from the back cap's edge, round the back, up the side, round the front, to the front cap's edge:
    # (inset, height along the push axis).
    rings = []
    for k in range(segs + 1):            # back: inset r -> 0, height lo -> lo + r
        a = np.pi / 2 * k / segs
        rings.append((r * (1 - np.sin(a)), lo + r * (1 - np.cos(a))))
    for k in range(segs + 1):            # front: inset 0 -> r, height hi - r -> hi
        a = np.pi / 2 * k / segs
        rings.append((r * (1 - np.cos(a)), hi - r + r * np.sin(a)))
    if hi - lo - 2 * r < 1e-9:           # no straight side: the two middle rings are one
        del rings[segs + 1]
    sizes = [len(lp) for lp in loops]
    m = sum(sizes)
    points = np.zeros((len(rings) * m, 3))
    for i, (d, h) in enumerate(rings):
        flat = np.vstack([inset(lp, d) for lp in loops])
        block = points[i * m:(i + 1) * m]
        block[:, u], block[:, v], block[:, w] = flat[:, 0], flat[:, 1], h
    counts, indices = [], []
    groups = {"front": [], "back": [], "sides": [], "round": [], "holes": []}
    straight = segs if len(rings) == 2 * (segs + 1) else -1     # the span from ring segs to segs + 1
    start = 0
    for lp, k in zip(loops, sizes):
        hole = shapes.signed_area(lp) < 0
        for i in range(len(rings) - 1):
            for j in range(k):
                a, b = start + j, start + (j + 1) % k
                face = len(counts)
                groups["sides" if i == straight else "round"].append(face)
                if hole:
                    groups["holes"].append(face)
                counts.append(4)
                indices += [i * m + a, i * m + b, (i + 1) * m + b, (i + 1) * m + a]
        start += k
    # The caps, on the inset outlines at the first and last ring.
    cap_loops = [inset(lp, rings[0][0]) for lp in loops]
    tris = ear_clip(cap_loops[0]) if len(loops) == 1 else shapes.triangulate(cap_loops)
    last = (len(rings) - 1) * m
    for a, b, c in tris:
        groups["front"].append(len(counts))
        counts.append(3)
        indices += [last + a, last + b, last + c]
    for a, b, c in tris:
        groups["back"].append(len(counts))
        counts.append(3)
        indices += [c, b, a]
    return points, counts, indices, {g: ids for g, ids in groups.items() if ids}


def custom_frame(points: np.ndarray, node) -> np.ndarray:
    """Points built in XY (outline u v, pushed along Z) carried into the custom plane: u along U Axis, v along
    the part of V Axis square to it, pushed along U x V, from Origin. A tilted blade, a fin at an angle."""
    o = np.asarray([float(x) for x in node.get_param("origin").value])
    u = np.asarray([float(x) for x in node.get_param("u_axis").value])
    v = np.asarray([float(x) for x in node.get_param("v_axis").value])
    if np.linalg.norm(u) < 1e-12:
        raise OutlineError("U Axis is (0, 0, 0): give the direction the outline's u runs along")
    if np.linalg.norm(np.cross(u, v)) < 1e-12:
        raise OutlineError("V Axis runs along U Axis: give a second direction in the plane")
    w = np.cross(u, v)
    w = w / np.linalg.norm(w)
    if node.get_param("axes_units") is not None and bool(node.get_param("axes_units").value):
        # The outline in units of U and V as given: '0 0, 1 0, 0 1' is the triangle Origin, Origin + U,
        # Origin + V, wherever they point. Depth stays in metres, along their normal.
        return o + points[:, 0:1] * u + points[:, 1:2] * v + points[:, 2:3] * w
    u = u / np.linalg.norm(u)
    v = v - np.dot(v, u) * u
    v = v / np.linalg.norm(v)
    return o + points[:, 0:1] * u + points[:, 1:2] * v + points[:, 2:3] * w


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    path_text = (node.get_param("prim_path").value or "").strip()
    if not path_text or not Sdf.Path.IsValidPathString(path_text) or not Sdf.Path(path_text).IsAbsolutePath():
        readout.value = f"give the solid a valid prim path, e.g. /Machine/boom/side (not {path_text!r})"
        logger.warning("Profile Solid %s: %s", node.name, readout.value)
        return
    text = node.get_param("outline").value
    try:
        depth = float(node.get_param("depth").value)
        if depth <= 0.0:
            raise OutlineError("Depth must be more than 0")
        plane, centred = node.get_param("plane").value, bool(node.get_param("centred").value)
        plane = "XY" if plane == CUSTOM else plane   # built in XY, then carried into the custom frame
        radius = float(node.get_param("round").value)
        if shapes.is_plain(text):
            outline = parse_outline(text)
            loops = [outline if signed_area(outline) > 0 else outline[::-1]]
        else:
            loops = shapes.parse(text)
            outline = np.vstack(loops)
        if radius > 0:
            points, counts, indices, groups = build_rounded(loops, depth, plane, centred, radius,
                                                            int(node.get_param("round_segments").value))
        elif shapes.is_plain(text):
            points, counts, indices, groups = build(outline, depth, plane, centred)
        else:
            points, counts, indices, groups = build_loops(loops, depth, plane, centred)
    except (OutlineError, shapes.ShapeError) as exc:
        readout.value = str(exc)
        logger.warning("Profile Solid %s: %s (nothing made at %s)", node.name, exc, path_text)
        return
    path = Sdf.Path(path_text)
    for parent in reversed(path.GetPrefixes()[:-1]):
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Xform.Define(stage, parent)
    mesh = UsdGeom.Mesh.Define(stage, path)
    if node.get_param("plane").value == CUSTOM:
        try:
            points = custom_frame(points, node)
        except OutlineError as exc:
            readout.value = str(exc)
            logger.warning("Profile Solid %s: %s (nothing made at %s)", node.name, exc, path_text)
            return
    points = shapes.place(node, points)
    vt_points = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))
    mesh.GetPointsAttr().Set(vt_points)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(indices))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(vt_points))
    prim = mesh.GetPrim()
    prim.ClearCustomDataByKey(PRISM_KEY)
    if radius <= 0 and node.get_param("plane").value != CUSTOM:
        prim.SetCustomDataByKey(PRISM_KEY, prism_data(loops, plane, depth, centred, node, points))
    mesh_edit.write_groups(stage, path, {name: mesh_edit.Group(mesh_edit.FACE, np.asarray(ids))
                                         for name, ids in groups.items()}, None)
    readout.value = f"{len(outline)} corners, {len(counts)} faces at {path}"


def main():
    c = chunk.Chunk("Profile Solid")
    c.add_params([
        chunk.LineEdit("prim_path", "Prim Path", default_value="/profile_solid", flags=_LABELED,
                       tooltip="The mesh to make, e.g. /Excavator/boom/side."),
        chunk.LineEdit("outline", "Outline", default_value="0 0, 1 0, 1 0.5, 0.5 1, 0 1", flags=_LABELED,
                       tooltip="The profile's corners, u v pairs in the Plane (XY: x y), in order round it,\n"
                               "either way. Any separators: '0 0, 1 0, 1 1' or '0,0; 1,0; 1,1'."),
        chunk.Menu("plane", "Plane", menu_items=[*PLANES, CUSTOM], default_value="XY",
                   tooltip="The plane the outline is drawn in; it is pushed along the third axis\n"
                           "(XY: along Z; YZ: along X; ZX: along Y)."),
        chunk.Vector("origin", "Origin", param=chunk.Slider(), length=3, suffixes="XYZ",
                     default_value=(0.0, 0.0, 0.0), tooltip="Plane Custom: where the outline's 0 0 is."),
        chunk.Vector("u_axis", "U Axis", param=chunk.Slider(), length=3, suffixes="XYZ",
                     default_value=(1.0, 0.0, 0.0), tooltip="Plane Custom: the direction the outline's u runs."),
        chunk.Vector("v_axis", "V Axis", param=chunk.Slider(), length=3, suffixes="XYZ",
                     default_value=(0.0, 1.0, 0.0),
                     tooltip="Plane Custom: the direction its v runs (made square to U Axis); the solid is\n"
                             "pushed along U x V. For a blade between points A, B, C: Origin A, U B - A, V C - A."),
        chunk.Checkbox("axes_units", "Outline In Axes", default_value=False,
                       tooltip="Plane Custom: the outline's u v in units of U Axis and V Axis as given (not\n"
                               "metres): '0 0, 1 0, 0 1' is the triangle Origin, Origin + U, Origin + V. For a\n"
                               "face between 3D points A, B, C: Origin A, U B - A, V C - A, that outline."),
        chunk.Slider("depth", "Depth", default_value=0.1, min_value=0.0, max_value=10.0, flags=_LABELED,
                     tooltip="How thick: the distance the outline is pushed."),
        chunk.Checkbox("centred", "Centred", default_value=True,
                       tooltip="On: from -Depth/2 to +Depth/2 along the axis. Off: from 0 to Depth."),
        chunk.Slider("round", "Round", default_value=0.0, min_value=0.0, max_value=1.0, flags=_LABELED,
                     tooltip="Rounds the rim round the front and the back: a quarter circle of this radius\n"
                             "(at most half the Depth), made in the solid, so it holds on any outline\n"
                             "(Bevel on a profile's caps can't). 0: sharp edges."),
        chunk.Slider("round_segments", "Round Segments", default_value=4, min_value=1, max_value=16, is_int=True,
                     flags=_LABELED, tooltip="Rows round the rounded rim (1: a chamfer)."),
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
        Makes a closed solid from a 2D outline pushed Depth thick: a prism.

        For parts that are a profile with thickness: a boom's bent side plate, a bucket's
        side, a cab's side with a raked windscreen, a bracket. Outline is the corners as u v
        pairs in the Plane, either way round; concave outlines are fine (the caps are
        triangulated). Writes face groups front, back and sides: Bevel with Along on the
        push axis rounds the profile's corners, Bevel on 'front back' softens its rims.

        Outline also takes shapes, joined with + (union), - (cut) and & (overlap): rect(w, h, r=),
        circle(r), ellipse(rx, ry), slot(length, width), ngon(sides, r), star(n, r_out, r_in),
        gear(teeth, module), flutes(r, count, depth), sector(r0, r1, a0, a1), arch(w, h),
        airfoil(chord, thickness), points("..."), spline("...") through points, offset(shape, d),
        move(shape, dx, dy), rotate(shape, deg), scale(shape, s), mirror(shape). A cut inside makes
        a hole; its walls are also the group holes. Plane: XY takes x y, YZ y z, ZX z x.

        Round rounds the rim round the front and back by that radius, in the solid itself (on
        any outline, where Bevel on the triangulated caps can't), its faces in the group round.
        """,
    )
