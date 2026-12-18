"""Rounded Box chunk: a box with evenly rounded edges and corners, and an optional pillow bulge.

The shape under half of everyday objects: a phone, a remote, a toaster's or a monitor's
housing, a cushion, a mattress, a soap bar, a speaker. A Cube bevelled is close, but its
corners pinch and Subdivide shrinks it to a blob; this is exact: every edge a quarter circle of
Radius, every corner an eighth of a sphere, the flats flat. Pillow pushes the middle of each
face out (or in, negative) as a cushion's or a mattress's top does, falling to nothing at the
rounded edges.

Bottom-anchored like Cube (y from 0 to Height), centred in x and z. Face groups top, bottom,
front (+z), back, left (-x) and right, by which way each face mostly points, so Select, Bevel,
Inset and Extrude can work on a side.
"""

from __future__ import annotations

import importlib.util
import logging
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
if "shapes" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("shapes", Path(__file__).with_name("shapes.py"))
    sys.modules["shapes"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["shapes"])
shapes = sys.modules["shapes"]

# Under usd_chunks, whose handler prints: a warning here reaches the script that ran the chunk.
logger = logging.getLogger(f"usd_chunks.{__name__}")
_LABELED = chunk.ChunkFlags.ParamFlags.LABELED
SIDES = {"right": (0, 1), "left": (0, -1), "top": (1, 1), "bottom": (1, -1), "front": (2, 1), "back": (2, -1)}


def _axis_samples(half: float, r: float, segments: int, flat: int) -> np.ndarray:
    """Coordinates along one axis: `segments` rows bunched into each rounded end, `flat` across the middle."""
    inner = half - r
    ends = inner + r * np.sin(np.linspace(0.0, np.pi / 2, segments + 1))[1:]
    middle = np.linspace(-inner, inner, flat + 1) if inner > 1e-12 else np.zeros(1)   # no flat: one row
    out = np.concatenate([-ends[::-1], middle, ends])
    keep = np.concatenate([[True], np.diff(out) > 1e-12])
    return out[keep]


def build(width, height, depth, radius, segments=6, flat=2, pillow=0.0):
    """(points, counts, indices, groups) of the rounded box, centred on 0 (the chunk lifts it)."""
    half = np.array([width, height, depth], dtype=np.float64) / 2
    r = float(min(radius, half.min()))
    samples = [_axis_samples(h, r, segments, flat) if r > 0 else np.linspace(-h, h, flat + 1) for h in half]
    points, index, counts, indices = [], {}, [], []

    def vid(p):
        key = tuple(np.round(p, 9))
        if key not in index:
            index[key] = len(points)
            points.append(p)
        return index[key]

    for axis, sign in SIDES.values():
        u, v = [a for a in range(3) if a != axis]
        su, sv = samples[u], samples[v]
        grid = np.empty((len(su), len(sv)), dtype=np.int64)
        for i, a in enumerate(su):
            for j, b in enumerate(sv):
                p = np.zeros(3)
                p[axis], p[u], p[v] = sign * half[axis], a, b
                grid[i, j] = vid(p)
        for i in range(len(su) - 1):
            for j in range(len(sv) - 1):
                quad = [grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]]
                # Wind so the face points along sign * axis.
                if (np.cross(np.eye(3)[u], np.eye(3)[v])[axis] * sign) < 0:
                    quad = quad[::-1]
                counts.append(4)
                indices += [int(q) for q in quad]
    pts = np.asarray(points)
    if r > 0:
        inner = half - r
        clamped = np.clip(pts, -inner, inner)
        d = pts - clamped
        n = np.linalg.norm(d, axis=1)
        safe = n > 1e-12
        pts[safe] = clamped[safe] + d[safe] / n[safe, None] * r
    if pillow:
        # Each point pushed out along its main axis by how far it sits inside the flats of the other two.
        inner = np.maximum(half - r, 1e-9)
        out = pts.copy()
        for axis in range(3):
            others = [a for a in range(3) if a != axis]
            on = np.abs(pts[:, axis]) >= half[axis] - 1e-9
            f = np.ones(len(pts))
            for a in others:
                f *= np.clip(1.0 - (pts[:, a] / inner[a]) ** 2, 0.0, 1.0)
            out[on, axis] += np.sign(pts[on, axis]) * pillow * f[on]
        pts = out
    # Each face to the side it points to most: a face on a rounded edge goes with the side it leans to.
    groups = {name: [] for name in SIDES}
    for fi in range(len(counts)):
        f = pts[indices[4 * fi:4 * fi + 4]]
        nrm = np.cross(f[2] - f[0], f[3] - f[1])
        axis = int(np.argmax(np.abs(nrm)))
        groups[next(k for k, val in SIDES.items() if val == (axis, 1 if nrm[axis] > 0 else -1))].append(fi)
    return pts, counts, indices, groups


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    path_text = (node.get_param("prim_path").value or "").strip()
    if not path_text or not Sdf.Path.IsValidPathString(path_text) or not Sdf.Path(path_text).IsAbsolutePath():
        readout.value = f"give the box a valid prim path, e.g. /Phone/body (not {path_text!r})"
        logger.warning("Rounded Box %s: %s", node.name, readout.value)
        return
    w, h, d = (float(node.get_param(n).value) for n in ("width", "height", "depth"))
    if min(w, h, d) <= 0:
        readout.value = "Width, Height and Depth must be more than 0"
        logger.warning("Rounded Box %s: %s", node.name, readout.value)
        return
    pts, counts, indices, groups = build(w, h, d, float(node.get_param("radius").value),
                                         int(node.get_param("segments").value), int(node.get_param("divisions").value),
                                         float(node.get_param("pillow").value))
    pts[:, 1] += h / 2   # bottom-anchored, like Cube
    path = Sdf.Path(path_text)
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
    # Smooth shading everywhere: a rounded box has no hard edges.
    vn = np.zeros_like(pts)
    at = 0
    for c in counts:
        f = indices[at:at + c]
        q = pts[f]
        nrm = np.cross(q[2] - q[0], q[3] - q[1])
        vn[f] += nrm
        at += c
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vn, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh_edit.write_groups(stage, path, {g: mesh_edit.Group(mesh_edit.FACE, np.asarray(ids))
                                         for g, ids in groups.items() if ids}, None)
    # Placed last: the normals above were worked out on the unplaced box, so they turn with it.
    placed, placed_vn = shapes.place(node, pts, vn)
    vt = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(placed, dtype=np.float32))
    mesh.GetPointsAttr().Set(vt)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(vt))
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(placed_vn, dtype=np.float32)))
    readout.value = f"{len(counts)} faces at {path}"


def main():
    c = chunk.Chunk("Rounded Box")
    c.add_params([
        chunk.LineEdit("prim_path", "Prim Path", default_value="/rounded_box", flags=_LABELED,
                       tooltip="The mesh to make, e.g. /Phone/body."),
        chunk.Slider("width", "Width", default_value=0.4, min_value=0.0, max_value=10.0, flags=_LABELED,
                     tooltip="Along X."),
        chunk.Slider("height", "Height", default_value=0.2, min_value=0.0, max_value=10.0, flags=_LABELED,
                     tooltip="Along Y, from 0 up (bottom-anchored, like Cube)."),
        chunk.Slider("depth", "Depth", default_value=0.3, min_value=0.0, max_value=10.0, flags=_LABELED,
                     tooltip="Along Z."),
        chunk.Slider("radius", "Radius", default_value=0.03, min_value=0.0, max_value=5.0, flags=_LABELED,
                     tooltip="Every edge's and corner's rounding (at most half the smallest side)."),
        chunk.Slider("segments", "Segments", default_value=6, min_value=1, max_value=32, is_int=True,
                     flags=_LABELED, tooltip="Rows round each rounded edge."),
        chunk.Slider("divisions", "Divisions", default_value=2, min_value=1, max_value=64, is_int=True,
                     flags=_LABELED, tooltip="Rows across each flat (more for Pillow, Displace or Bend)."),
        chunk.Slider("pillow", "Pillow", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED,
                     tooltip="How far each face's middle bulges out (a cushion); negative dishes it in."),
        *shapes.placement_params(chunk),
        chunk.Label("readout", "not run yet", default_value="not run yet"),
    ])
    return c


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        requirements=["numpy>=2,<3", "manifold3d>=3,<4"],
        description="""
        Makes a box with rounded edges and corners: a phone, a remote, a cushion, a mattress.

        Every edge and corner is rounded evenly (a housing, too). Radius rounds every edge;
        Pillow bulges each face's middle out (or in). Bottom-anchored like Cube. Face groups
        top, bottom, front, back, left, right.
        """,
    )
