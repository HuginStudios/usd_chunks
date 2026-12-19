"""Superellipsoid chunk: one shape that is a sphere, a cube, a cylinder, a diamond or a star.

A superellipsoid (Barr's superquadric) is the 3D superellipse. Two exponents set its shape:

- East-West, round the poles: 1 is round, towards 0 square, 2 a diamond, above 2 a star whose
  sides curve in.
- North-South, from pole to pole: the same, top to bottom.

So (1, 1) is a sphere, (0.1, 0.1) a cube with slightly rounded edges, (1, 0.1) a cylinder,
(0.1, 1) a square pillow, (2, 2) an octahedron and (3, 3) a star. Size stretches it along
X, Y and Z. The poles are on Y (up), like Mesh's sphere and Revolve's axis, and it is centred
on the origin. The points sit at even angles, so near a cube corners get more of them than the
flats. Writes a quad mesh with triangle fans at the poles, smooth normals and face-varying UVs
(U round, V up).

It leaves its formula on the mesh (customData `sdf:superellipsoid`, see shape_data): SDF Sculpt
fuses it by that, exactly and as fast as a sphere, and a renderer can draw its true surface.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import zlib
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, Vt

from usd_chunks import chunk

if "shapes" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("shapes", Path(__file__).with_name("shapes.py"))
    sys.modules["shapes"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["shapes"])
shapes = sys.modules["shapes"]

# Under usd_chunks, whose handler prints: a warning here reaches the script that ran the chunk.
logger = logging.getLogger(f"usd_chunks.{__name__}")
_LABELED = chunk.ChunkFlags.ParamFlags.LABELED

#: Preset -> (East-West, North-South). Custom uses the two sliders.
PRESETS = {
    "Custom": None,
    "Sphere": (1.0, 1.0),
    "Cube": (0.1, 0.1),
    "Rounded Cube": (0.35, 0.35),
    "Cylinder": (1.0, 0.1),
    "Pillow": (0.1, 1.0),
    "Octahedron": (2.0, 2.0),
    "Star": (3.0, 3.0),
    "Spiky Star": (5.0, 5.0),
}


#: customData key on the made mesh: the exact superellipsoid it is, for SDF Sculpt and renderers to
#: use in place of its triangles (see shape_data).
SHAPE_KEY = "sdf:superellipsoid"


def shape_data(size, ew: float, ns: float, node, points) -> dict:
    """The solid as its formula: Size (half extents, poles on Y) and the two exponents, turned and
    moved by the node's Rotate and Translate (rotation: 3x3, column vectors, flat). `check` is the
    made points' crc32, so a reader can tell the mesh has not been changed since.

    Its inside is where ((|x/sx|^(2/ew) + |z/sz|^(2/ew))^(ew/ns) + |y/sy|^(2/ns)) < 1.
    """
    r = [float(v) for v in node.get_param("rotate").value] if node.get_param("rotate") else [0.0, 0.0, 0.0]
    t = [float(v) for v in node.get_param("translate").value] if node.get_param("translate") else [0.0] * 3
    return {"size": Vt.DoubleArray([float(v) for v in size]), "ew": float(ew), "ns": float(ns),
            "rotation": Vt.DoubleArray(shapes.rotation(r).ravel().tolist()), "translate": Vt.DoubleArray(t),
            "check": int(zlib.crc32(np.ascontiguousarray(points, dtype=np.float32).tobytes()))}


def _spow(v: np.ndarray, e: float) -> np.ndarray:
    """sign(v) * |v|^e: the signed power the superellipse is made of."""
    a = np.abs(v)
    # cos(pi/2) comes out 6e-17, not 0, and a small exponent lifts that far from 0 (0.69 at 0.01):
    # the point in the middle of a flat side would sit off to one side.
    a[a < 1e-12] = 0.0
    return np.sign(v) * a ** e


def build(size, ew: float, ns: float, rows: int, cols: int):
    """Points, face counts, face indices and face-varying UVs of a superellipsoid, poles on Y.

    rows: rings from pole to pole (the poles are single points); cols: points round each ring.
    Both are rounded up, rows to even and cols to a multiple of 4, so there is a ring round the
    middle and a column on each axis: the mesh reaches its Size, and a star keeps its tips.
    """
    rows, cols = max(int(rows), 2), max(int(cols), 4)
    rows, cols = rows + rows % 2, cols + (-cols) % 4
    eta = np.linspace(-np.pi / 2, np.pi / 2, rows + 1)[1:-1]      # ring latitudes, poles left out
    omega = np.linspace(-np.pi, np.pi, cols, endpoint=False)
    ce, se = _spow(np.cos(eta), ns), _spow(np.sin(eta), ns)
    cw, sw = _spow(np.cos(omega), ew), _spow(np.sin(omega), ew)
    rx, ry, rz = (float(s) for s in size)
    # Poles on Y: the Z-pole layout turned a quarter about X, (x, y, z) -> (x, z, -y). A rotation,
    # not a swap of two axes, so every face keeps its outward winding.
    ring = np.stack([rx * np.outer(ce, cw), ry * np.repeat(se[:, None], cols, 1), -rz * np.outer(ce, sw)], axis=-1)
    pts = np.concatenate([[[0.0, -ry, 0.0]], ring.reshape(-1, 3), [[0.0, ry, 0.0]]])
    south, north = 0, len(pts) - 1
    at = lambda r, c: 1 + r * cols + (c % cols)  # noqa: E731 -- the point of ring r, column c

    counts, indices, uv = [], [], []
    v_of = lambda r: (r + 1) / rows  # noqa: E731 -- ring r's V (the south pole is 0, north 1)
    for c in range(cols):  # south fan: outward-facing (counter-clockwise seen from outside)
        counts.append(3)
        indices += [south, at(0, c + 1), at(0, c)]
        uv += [((c + 0.5) / cols, 0.0), ((c + 1) / cols, v_of(0)), (c / cols, v_of(0))]
    for r in range(rows - 2):
        for c in range(cols):
            counts.append(4)
            indices += [at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c)]
            uv += [(c / cols, v_of(r)), ((c + 1) / cols, v_of(r)),
                   ((c + 1) / cols, v_of(r + 1)), (c / cols, v_of(r + 1))]
    top = rows - 2
    for c in range(cols):  # north fan
        counts.append(3)
        indices += [at(top, c), at(top, c + 1), north]
        uv += [(c / cols, v_of(top)), ((c + 1) / cols, v_of(top)), ((c + 0.5) / cols, 1.0)]
    return pts, counts, indices, np.asarray(uv, dtype=np.float64)


def vertex_normals(pts: np.ndarray, counts, indices) -> np.ndarray:
    """Area-weighted smooth normals (fans over each face). Unlike the analytic normal, these stay
    finite for star shapes, whose analytic normal blows up where the sides meet."""
    counts, idx = np.asarray(counts), np.asarray(indices)
    tris = counts - 2                                               # fan triangles per face
    start = np.repeat(np.cumsum(counts) - counts, tris)             # each triangle's face's first corner
    k = np.arange(len(start)) - np.repeat(np.cumsum(tris) - tris, tris) + 1
    a, b, c = idx[start], idx[start + k], idx[start + k + 1]        # triangle (f[0], f[k], f[k + 1])
    nrm = np.cross(pts[b] - pts[a], pts[c] - pts[a])
    vn = np.zeros_like(pts)
    for corner in (a, b, c):
        np.add.at(vn, corner, nrm)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    path_text = (node.get_param("prim_path").value or "").strip()
    if not path_text or not Sdf.Path.IsValidPathString(path_text) or not Sdf.Path(path_text).IsAbsolutePath():
        readout.value = f"give it a valid prim path, e.g. /superellipsoid (not {path_text!r})"
        logger.warning("Superellipsoid %s: %s", node.name, readout.value)
        return
    size = [float(v) for v in node.get_param("size").value]
    if min(size) <= 0:
        readout.value = "Size must be more than 0 on X, Y and Z"
        logger.warning("Superellipsoid %s: %s", node.name, readout.value)
        return
    preset = node.get_param("preset").value
    ew, ns = PRESETS.get(preset) or (float(node.get_param("east_west").value),
                                     float(node.get_param("north_south").value))
    ew, ns = max(ew, 0.01), max(ns, 0.01)
    segments = int(node.get_param("segments").value)
    pts, counts, indices, uv = build(size, ew, ns, rows=segments, cols=2 * segments)
    vn = vertex_normals(pts, counts, indices)
    pts, vn = shapes.place(node, pts, vn)

    path = Sdf.Path(path_text)
    for parent in reversed(path.GetPrefixes()[:-1]):
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Xform.Define(stage, parent)
    mesh = UsdGeom.Mesh.Define(stage, path)
    vt = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, dtype=np.float32))
    mesh.GetPointsAttr().Set(vt)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(i) for i in indices]))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(vt))
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vn, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype=np.float32)))
    prim = mesh.GetPrim()
    prim.SetCustomDataByKey(SHAPE_KEY, shape_data(size, ew, ns, node, vt))
    name = preset if PRESETS.get(preset) else f"exponents {ew:g}, {ns:g}"
    readout.value = f"{name}: {len(counts)} faces at {path}"


def main():
    c = chunk.Chunk("Superellipsoid")
    c.add_params([
        chunk.LineEdit("prim_path", "Prim Path", default_value="/superellipsoid", flags=_LABELED,
                       tooltip="The mesh to make."),
        chunk.Menu("preset", "Preset", menu_items=list(PRESETS), default_value="Rounded Cube", flags=_LABELED,
                   tooltip="A shape by name, or Custom for the two exponents below."),
        chunk.Slider("east_west", "East-West", default_value=0.35, min_value=0.01, max_value=6.0, flags=_LABELED,
                     tooltip="Custom: the shape round the poles. 1 round, towards 0 square,\n"
                             "2 a diamond, above 2 a star with sides curving in."),
        chunk.Slider("north_south", "North-South", default_value=0.35, min_value=0.01, max_value=6.0, flags=_LABELED,
                     tooltip="Custom: the shape from pole to pole, the same way.\n"
                             "(1, 0.1) is a cylinder, (0.1, 1) a square pillow."),
        chunk.Vector("size", "Size", param=chunk.Slider(), length=3, suffixes="XYZ", default_value=(0.5, 0.5, 0.5),
                     tooltip="Half its width, height and depth (the poles are on Y)."),
        chunk.Slider("segments", "Segments", default_value=24, min_value=4, max_value=128, is_int=True,
                     flags=_LABELED, tooltip="Rings from pole to pole, an odd number rounded up to even;\n"
                                             "twice as many points round each ring."),
        *shapes.placement_params(chunk),
        chunk.Label("readout", "not run yet", default_value="not run yet"),
    ])
    return c


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="sphere",
        requirements=["numpy>=2,<3"],
        description="""
        One mesh that becomes a sphere, a cube, a cylinder, a pillow, an octahedron or a star.

        It is a superellipsoid (the 3D superellipse). Two exponents shape it, East-West round
        the poles and North-South from pole to pole: 1 is round, towards 0 square, 2 a diamond,
        above 2 a star. Presets name the common ones. Smooth normals and UVs; poles on Y.
        """,
    )
