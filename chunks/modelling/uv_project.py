"""UV Project chunk: gives a group of faces UVs by projecting them: box, planar, cylinder or sphere.

The UVs are written face-varying (one per face corner) into UV Set ('st'), so a seam costs no
points. Faces outside the Group keep the UVs they had. Shape says which positions are
projected: Rest (primvars:rest when the mesh has one: the shape the mesh was made with, before
any Move Points, Deform or Nudge), so the UVs stay stuck to a bent, sculpted or animated
surface; or Current, the shape as it reaches this chunk, for a box scaled into a plank by a
Move Points whose rest is still the small box. UVs follow every chunk below either way.

- Box: each face is projected along the axis its normal points closest to.
- Planar: everything is projected along Axis.
- Cylinder: round Axis (u) and along it (v).
- Sphere: round Axis (u) and from pole to pole (v).

Tile Size is how big one 0-1 square of the texture is, in scene units (Box and Planar; on a
Cylinder it is the height of one tile). Offset and Rotate move the UVs afterwards.

Grain is for directional textures such as wood: say which way the grain runs in the texture (Along U or
Along V) and each connected piece of the mesh (a plank, a leg, each box of a Boxes mesh) has its texture
laid so the grain follows its longest side. Box and Planar faces that look along that side (the end grain)
keep their plain projection; on a Cylinder the grain runs along the Axis.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, Vt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

METHODS = ["Box", "Planar", "Cylinder", "Sphere"]
SHAPES = ["Rest", "Current"]
GRAINS = ["Off", "Along U", "Along V"]
_AXES = {"X": 0, "Y": 1, "Z": 2}
# The two axes a projection along each axis keeps, as (u, v), right-handed when looking down it.
_PLANE = {0: (2, 1), 1: (0, 2), 2: (0, 1)}


def _planar(pos, axis, size, sign=None):
    u_axis, v_axis = _PLANE[axis]
    u = pos[:, u_axis] / size
    v = pos[:, v_axis] / size
    if sign is not None:  # flip u on the faces looking down the axis, so the texture isn't mirrored
        u = np.where(sign < 0, -u, u)
    return np.stack([u, v], axis=1)


def _around(pos, axis):
    """Angle round `axis` as 0-1, and the two other coordinates' radius."""
    u_axis, v_axis = _PLANE[axis]
    angle = np.arctan2(pos[:, v_axis], pos[:, u_axis])
    return (angle / (2 * np.pi)) % 1.0, np.hypot(pos[:, u_axis], pos[:, v_axis])


def _unwrap_seam(uv, topo, faces):
    """Faces that cross the wrap-around seam get their low u values moved up by one."""
    corner_face = topo.corner_face
    picked = np.isin(corner_face, faces)
    u = uv[:, 0]
    lo = np.full(topo.n_faces, np.inf)
    hi = np.full(topo.n_faces, -np.inf)
    np.minimum.at(lo, corner_face[picked], u[picked])
    np.maximum.at(hi, corner_face[picked], u[picked])
    crosses = (hi - lo) > 0.5
    fix = picked & crosses[corner_face] & (u < 0.5)
    uv[fix, 0] += 1.0
    return uv


def _poles(u, radius, topo):
    """Corners on the axis itself have no angle: give them the middle of their face's other corners."""
    on_axis = radius < 1e-9 * max(float(radius.max(initial=0.0)), 1.0)
    if not on_axis.any():
        return u
    off = ~on_axis
    sums = np.bincount(topo.corner_face, weights=np.where(off, u, 0.0), minlength=topo.n_faces)
    counts = np.bincount(topo.corner_face, weights=off.astype(float), minlength=topo.n_faces)
    mean = sums / np.maximum(counts, 1)
    return np.where(on_axis & (counts[topo.corner_face] > 0), mean[topo.corner_face], u)


def pieces(topo, n_points):
    """The connected piece each face belongs to (faces sharing a point are one piece), per face."""
    first = topo.indices[topo.start[topo.corner_face]]          # each corner linked to its face's first point
    graph = coo_matrix((np.ones(topo.n_corners), (topo.indices, first)), shape=(n_points, n_points))
    _, label = connected_components(graph, directed=False)
    return label[topo.indices[topo.start]]


def _grain(topo, rest, pos, corners, uv, method, axis, size, along):
    """Re-lay the UVs so the texture's grain (its U or V direction) runs along each piece's longest side.

    Box and Planar: on every face whose projection plane holds the piece's longest axis, that axis goes into
    the grain coordinate and the plane's other axis into the cross one (flipped on faces looking down the
    negative axis, so the texture isn't mirrored). Faces looking along the longest axis (the end grain) keep
    their projection. Cylinder: along the axis is V, so Along U swaps U and V."""
    g = 0 if along == "Along U" else 1
    if method == "Cylinder":
        return uv[:, ::-1].copy() if g == 0 else uv
    if method not in ("Box", "Planar"):
        return uv
    piece = pieces(topo, len(rest))[topo.corner_face]
    if method == "Box":
        normals = topo.face_normals(rest)[topo.corner_face]
        proj = np.argmax(np.abs(normals), axis=1)
        sign = np.sign(normals[np.arange(len(proj)), proj])
    else:
        proj = np.full(topo.n_corners, axis)
        sign = np.ones(topo.n_corners)
    out = uv.copy()
    for p in np.unique(piece[corners]):
        mine = corners[piece[corners] == p]
        pts = rest[topo.indices[mine]]
        long = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
        for a in range(3):
            if a == long:
                continue                                     # end grain: keep the plain projection
            sel = mine[proj[mine] == a]
            if not len(sel):
                continue
            cross = 3 - a - long                              # the plane's other axis
            out[sel, g] = pos[sel, long] / size
            out[sel, 1 - g] = sign[sel] * pos[sel, cross] / size
    return out


def project(topo, rest, faces, method, axis, size, grain="Off"):
    """UVs for every corner of the faces in `faces` (others are left at zero), (n_corners, 2)."""
    size = max(float(size), 1e-9)
    corners = np.flatnonzero(np.isin(topo.corner_face, faces))
    used = rest[topo.indices[corners]]
    centre = (used.min(axis=0) + used.max(axis=0)) * 0.5 if len(used) else np.zeros(3)
    pos = rest[topo.indices] - centre
    uv = np.zeros((topo.n_corners, 2))
    if method == "Box":
        normals = topo.face_normals(rest)[topo.corner_face]
        dominant = np.argmax(np.abs(normals), axis=1)
        for a in range(3):
            pick = dominant == a
            uv[pick] = _planar(pos[pick], a, size, sign=normals[pick, a])
    elif method == "Planar":
        uv = _planar(pos, axis, size)
    else:
        around, radius = _around(pos, axis)
        if method == "Cylinder":
            uv = np.stack([around, pos[:, axis] / size], axis=1)
        else:
            length = np.linalg.norm(pos, axis=1)
            polar = np.arccos(np.clip(pos[:, axis] / np.maximum(length, 1e-12), -1.0, 1.0))
            uv = np.stack([around, 1.0 - polar / np.pi], axis=1)
        uv = _unwrap_seam(uv, topo, faces)
        uv[:, 0] = _poles(uv[:, 0], radius, topo)
    if grain != "Off":
        uv = _grain(topo, rest, pos, corners, uv, method, axis, size, grain)
    out = np.zeros((topo.n_corners, 2))
    out[corners] = uv[corners]
    return out, corners


def transform(uv, offset, rotate):
    angle = np.radians(rotate)
    cos, sin = np.cos(angle), np.sin(angle)
    turned = np.stack([uv[:, 0] * cos - uv[:, 1] * sin, uv[:, 0] * sin + uv[:, 1] * cos], axis=1)
    return turned + np.asarray(offset, dtype=np.float64)


def _existing(mesh, name):
    """The mesh's current UVs as one per face corner, or zeros."""
    primvar = UsdGeom.PrimvarsAPI(mesh.prim).GetPrimvar(name)
    topo = mesh.topo
    if primvar and primvar.HasValue():
        value = np.asarray(primvar.ComputeFlattened(), dtype=np.float64)
        interpolation = primvar.GetInterpolation()
        if interpolation == UsdGeom.Tokens.faceVarying and len(value) == topo.n_corners:
            return value.reshape(-1, 2)
        if interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(value) == topo.n_points:
            return value.reshape(-1, 2)[topo.indices]
        if interpolation == UsdGeom.Tokens.uniform and len(value) == topo.n_faces:
            return value.reshape(-1, 2)[topo.corner_face]
    return np.zeros((topo.n_corners, 2))


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    name = (node.get_param("uv_name").value or "st").strip() or "st"
    method = node.get_param("method").value
    axis = _AXES.get(node.get_param("axis").value, 1)
    size = float(node.get_param("tile_size").value)
    offset = (float(node.get_param("offset_u").value), float(node.get_param("offset_v").value))
    rotate = float(node.get_param("rotate").value)
    notes = []
    for mesh in meshes:
        try:
            mask = mesh_edit.resolve(node.get_param("group").value, mesh, mesh_edit.FACE, empty_is_all=True)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not mask.any():
            notes.append(mesh_edit.warn(node, mesh, f"'{node.get_param('group').value}' has no faces"))
            continue
        faces = np.flatnonzero(mask)
        positions = mesh.points if node.get_param("shape").value == "Current" else mesh.rest
        uv, corners = project(mesh.topo, positions, faces, method, axis, size, node.get_param("grain").value)
        st = _existing(mesh, name)
        st[corners] = transform(uv[corners], offset, rotate)
        primvar = UsdGeom.PrimvarsAPI(stage.OverridePrim(mesh.path)).CreatePrimvar(
            name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        primvar.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st, dtype=np.float32)))
        primvar.CreateIndicesAttr().Block()
        mesh_edit.clear_highlight(stage, mesh)
        notes.append(f"{method.lower()} UVs on {mesh_edit.describe(mask, mesh_edit.FACE)}")
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("UV Project")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="The faces to give UVs: a group or selection text. Empty: every face."),
        chunk.Menu("method", "Method", menu_items=METHODS, default_value="Box",
                   tooltip="Box: each face along its nearest axis. Planar: all along Axis.\n"
                           "Cylinder or Sphere: round Axis."),
        chunk.Menu("axis", "Axis", menu_items=list(_AXES), default_value="Y",
                   tooltip="The axis Planar projects along, and Cylinder and Sphere wrap round."),
        chunk.Menu("shape", "Shape", menu_items=SHAPES, default_value="Rest",
                   tooltip="Rest: the shape the mesh was made with (primvars:rest), so the UVs stay\n"
                           "on a surface bent, sculpted or animated later. Current: the shape as it\n"
                           "reaches here, e.g. a box scaled into a plank by Move Points."),
        chunk.Slider("tile_size", "Tile Size", default_value=1.0, min_value=0.001, max_value=100.0, flags=_LABELED,
                     tooltip="How big one 0-1 square of the texture is, in scene units."),
        chunk.Menu("grain", "Grain", menu_items=GRAINS, default_value="Off",
                   tooltip="Lay the texture so its grain runs along each piece's longest side (a plank, a\n"
                           "leg, a rail). Along U or Along V: which way the grain runs in the texture.\n"
                           "End faces keep their projection. Off: the plain projection."),
        chunk.Slider("offset_u", "Offset U", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED),
        chunk.Slider("offset_v", "Offset V", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED),
        chunk.Slider("rotate", "Rotate", default_value=0.0, min_value=-180.0, max_value=180.0, flags=_LABELED,
                     tooltip="Turn the UVs, in degrees."),
        chunk.LineEdit("uv_name", "UV Set", default_value="st", flags=_LABELED,
                       tooltip="The primvar the UVs go in. 'st' is what most materials read."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="image",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Projects UVs onto a group of faces: box, planar, cylinder or sphere mapping.

        Writes face-varying UVs into UV Set ('st'); faces outside Group keep theirs.
          - Box: each face along the axis its normal is closest to.
          - Planar: along Axis.
          - Cylinder, Sphere: round Axis.
        Tile Size is how big one texture square is in scene units; Offset and Rotate
        move the UVs after. Grain (Along U or V: the texture's grain direction) lays
        the texture so wood grain runs along each piece's longest side. Shape: Rest projects the shape the mesh was made with, so UVs
        stay on a surface bent or animated later; Current projects the shape as it comes
        in (a box scaled by Move Points keeps the small box as its rest).
        """,
    )
