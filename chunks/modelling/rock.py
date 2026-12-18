"""Rock chunk -- push a closed mesh out along its surface by any 0..1 field, as a solid.

The shaper half of mesh -> field -> shape for things that are not ground: a boulder, a sea
stack, an arch. Terrain moves points up; a rock has no up, so the push is along the surface,
and a push along the normals folds a mesh through itself in every hollow and leaves it
inside-out where two pushes meet. So Rock works on the solid instead:

1. **Signed distance** on a voxel grid: how far each voxel is outside (+) or inside (-) the
   mesh, from dense samples of its surface (exact near it). Inside is where the mesh winds
   round a point (its winding number), so pieces that overlap make one solid, a piece wound
   inward or a small gap reads right, and a hollow stays hollow.
2. **Push**: the distance is lowered by Height times the field's distance from Midpoint,
   read at the nearest surface sample, so the surface moves out where the field is high and
   in where it is low.
3. **Marching cubes** turns the pushed distance back into a mesh: one closed surface,
   whatever the push did -- bulges that meet merge, a thin part pushed in vanishes.

The new surface replaces the mesh's own (points, faces, normals), at the same path. The field
comes along onto the new points, and so does every per-point primvar; a per-corner one (UVs)
can't, so it is blocked: shade a rock with world-space mapping (triplanar).

Detail follows Resolution (voxels across the mesh's longest side), not the mesh: a cube of
twelve triangles becomes a rounded rock of thousands. A field painted on a coarse mesh is
coarse, though: paint it on a subdivided one.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, Vt

from usd_chunks import chunk, chunk_stage, chunk_utils, mesh_math

try:
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    _HAS_DEPS = True
except ImportError:  # pragma: no cover - only on a machine without the wheels
    ndimage = cKDTree = marching_cubes = None
    _HAS_DEPS = False

if "solid_field" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("solid_field", Path(__file__).with_name("solid_field.py"))
    sys.modules["solid_field"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["solid_field"])
solid = sys.modules["solid_field"]

logger = logging.getLogger(__name__)
#: Attributes of the old mesh that count its points or faces: blocked, or they'd be read
#: against the new ones (holes punched in random faces, velocities on the wrong points).
_STALE = ("holeIndices", "velocities", "accelerations", "creaseIndices", "creaseLengths",
          "creaseSharpnesses", "cornerIndices", "cornerSharpnesses")


def _report(node, text: str) -> None:
    if (readout := node.get_param("readout")) is not None and readout.value != text:
        readout.value = text


def push(values: np.ndarray, midpoint: float) -> np.ndarray:
    """-1..1 per value: how far it is from *midpoint*, as a share of the furthest it could be."""
    return (values - midpoint) / max(midpoint, 1.0 - midpoint, 1e-6)


def _per_corner(mesh: UsdGeom.Mesh, name: str, n_points: int, corners: np.ndarray, tris: np.ndarray):
    """A primvar's numeric values at each triangle corner, (T, 3, K), or None when it has none
    that fit: vertex, varying and constant ones by point, faceVarying ones by corner."""
    pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar(name)
    if not pv or not pv.HasValue():
        return None
    try:
        values = np.asarray(pv.ComputeFlattened(), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    values = values.reshape(len(values), -1)
    interp = pv.GetInterpolation()
    if interp == UsdGeom.Tokens.constant or len(values) == 1:
        return np.broadcast_to(values[0], (len(tris), 3, values.shape[1]))
    if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(values) == n_points:
        return values[tris]
    if interp == UsdGeom.Tokens.faceVarying and len(values) > corners.max(initial=-1):
        return values[corners]
    return None


def build(points, tris, face_n, voxel, corner_push=None, height=0.0, smooth=0.6, sign=1.0):
    """The pushed solid's surface, or None when nothing is left: `(points, triangles, the old
    triangle and barycentrics nearest each new point, whether the mesh was closed, specks
    dropped)`.

    *face_n* is each old triangle's normal (unit, facing the way its winding says; *sign* -1
    when the mesh is left-handed), *corner_push* the -1..1 push at each triangle corner (T, 3),
    or None for none.
    """
    reach = abs(height)
    pad = int(np.ceil(reach / voxel)) + solid.BAND + int(np.ceil(3.0 * smooth)) + 1
    d = solid.distance_field(points, tris, face_n, voxel, pad, reach, sign)
    if d is None:
        return None
    field = None if corner_push is None else np.einsum("ij,ij->i", corner_push[d.kept][d.tri], d.bary)
    values = d.values
    if field is not None and height:
        values[d.idx] -= height * field[d.near]
    if smooth > 0.0:
        values = ndimage.gaussian_filter(values, sigma=smooth)
    if not (values.min() < 0.0 < values.max()):
        return None
    verts, faces, _n, _v = marching_cubes(-values, 0.0, spacing=(voxel,) * 3, allow_degenerate=False)
    if not len(faces):
        return None
    out = verts.astype(np.float64) + d.lo
    # Specks are what a push leaves floating; a piece of the mesh's own, however small, stays.
    # marching_cubes winds a positive-inside field's faces inward; USD wants them
    # counter-clockwise seen from outside.
    faces = np.ascontiguousarray(faces[:, ::-1], dtype=np.int64)
    pushed = field is not None and bool(height)
    keep_near = solid.piece_centres(points, d.k_tris, d.piece, d.count) if pushed else None
    out, faces, dropped = solid.drop_specks(out, faces, keep_near)
    _d, which = cKDTree(d.samples).query(out, workers=-1)
    return out, faces, d.kept[d.tri[which]], d.bary[which], d.closed, dropped

def _reshape(stage, prim, upstream_mesh, name, height, midpoint, resolution, smooth):
    """Rebuild one mesh. Returns (points written, note)."""
    pts = upstream_mesh.GetPointsAttr().Get()
    counts = upstream_mesh.GetFaceVertexCountsAttr().Get()
    indices = upstream_mesh.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts or not indices:
        return 0, "no faces"
    m = np.array(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim), dtype=np.float64)
    world = mesh_math.world_points(prim, pts)
    tris, corners, _face = mesh_math.fan_triangulate(counts, indices)
    if not len(tris):
        return 0, "no faces"
    sign = -1.0 if upstream_mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded else 1.0
    face_n = sign * np.cross(world[tris[:, 1]] - world[tris[:, 0]], world[tris[:, 2]] - world[tris[:, 0]])
    face_n /= np.maximum(np.linalg.norm(face_n, axis=1, keepdims=True), 1e-12)

    field = None
    note = ""
    values = _per_corner(upstream_mesh, name, len(pts), corners, tris) if name else None
    if name and values is None:
        note = f"no primvars:{name}"
    if values is None:
        height = 0.0
    # Resolution voxels across the mesh, whatever Height is, so a Height drag doesn't change
    # the detail -- until the push passes a quarter of the mesh's size: then the voxel widens,
    # so the grid stays at most 1.5 times Resolution across instead of growing without end.
    longest = max(float(np.ptp(world, axis=0).max()), 1e-6)
    res = max(int(resolution), 8)
    voxel = max(longest / res, (longest + 2.0 * abs(height)) / (1.5 * res))
    if values is not None:
        field = push(np.clip(values[..., 0], 0.0, 1.0), midpoint)
    built = build(world, tris, face_n, voxel, field, height, smooth, sign)
    out = UsdGeom.Mesh(stage.OverridePrim(prim.GetPath()))
    if built is None:
        # Nothing left: an empty mesh, not the old one showing through, and nothing of the old
        # one's left on it.
        out.CreatePointsAttr().Set(Vt.Vec3fArray())
        out.CreateFaceVertexCountsAttr().Set(Vt.IntArray())
        out.CreateFaceVertexIndicesAttr().Set(Vt.IntArray())
        out.CreateExtentAttr().Block()
        out.CreateNormalsAttr().Block()
        _block_old(stage, prim, upstream_mesh, out)
        for pv in UsdGeom.PrimvarsAPI(upstream_mesh.GetPrim()).GetPrimvarsWithValues():
            target = UsdGeom.PrimvarsAPI(out.GetPrim()).CreatePrimvar(pv.GetPrimvarName(), pv.GetTypeName())
            target.GetAttr().Block()
            if pv.IsIndexed():
                target.CreateIndicesAttr().Block()
        if field is None or not height:
            return 0, f"nothing left: thinner than about two voxels ({2.0 * voxel:.3g}), raise Resolution"
        return 0, "nothing left: the push took the whole mesh in"
    out_world, faces, which_tri, which_bary, closed, dropped = built
    if not closed and not note:
        note = "open mesh: pushed as a sheet"
    if dropped:
        note = "; ".join(n for n in (note, f"{dropped} speck{'s' if dropped != 1 else ''} dropped") if n)

    inv = np.linalg.inv(m)
    local = out_world @ inv[:3, :3] + inv[3, :3]
    vt = Vt.Vec3fArray.FromNumpy(local.astype(np.float32))
    out.CreatePointsAttr().Set(vt)
    out.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    out.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    out.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(vt))
    out.CreateOrientationAttr().Set(UsdGeom.Tokens.rightHanded)
    out.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    out.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(solid.vertex_normals(local, faces).astype(np.float32)))
    out.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    _block_old(stage, prim, upstream_mesh, out)

    # Primvars onto the new points: each is read at the old surface point nearest a new one.
    api = UsdGeom.PrimvarsAPI(out.GetPrim())
    for pv in UsdGeom.PrimvarsAPI(upstream_mesh.GetPrim()).GetPrimvarsWithValues():
        pname = pv.GetPrimvarName()
        target = api.GetPrimvar(pname) or api.CreatePrimvar(pname, pv.GetTypeName())
        carried = None if pname == "normals" else _per_corner(upstream_mesh, pname, len(pts), corners, tris)
        # By corner (UVs) a value jumps at seams, so it can't be blended across one; the field
        # is one number everywhere, so it comes along whatever its interpolation.
        by_corner = pv.GetInterpolation() == UsdGeom.Tokens.faceVarying and pname != name
        if carried is None or by_corner or pv.GetInterpolation() == UsdGeom.Tokens.uniform:
            # By face or by corner, from faces that are gone: blocked, not left mismatched.
            target.GetAttr().Block()
            if target.GetIndicesAttr():
                target.GetIndicesAttr().Block()
            continue
        if pv.GetInterpolation() == UsdGeom.Tokens.constant:
            continue
        if np.asarray(pv.Get()).dtype.kind in "iub":
            # Ids and flags: the nearest corner's, not a number between two of them.
            blended = carried[which_tri, np.argmax(which_bary, axis=1)]
        else:
            blended = np.einsum("ij,ijk->ik", which_bary, carried[which_tri])
        type_name = pv.GetTypeName()
        try:
            value = type_name.type.pythonClass.FromNumpy(
                blended.reshape(-1) if blended.shape[1] == 1 else blended.astype(np.float32))
        except (AttributeError, TypeError, ValueError):
            target.GetAttr().Block()
            continue
        target.Set(value)
        target.SetInterpolation(UsdGeom.Tokens.vertex)
        if pv.IsIndexed():
            target.GetIndicesAttr().Block()
    return len(local), note


def _block_old(stage, prim, upstream_mesh, out) -> None:
    """Block what counts the old mesh's points or faces, and turn its GeomSubsets off: a
    subset names faces that are gone."""
    for attr_name in _STALE:
        if (attr := upstream_mesh.GetPrim().GetAttribute(attr_name)) and attr.HasAuthoredValue():
            out.GetPrim().GetAttribute(attr_name).Block()
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
        stage.OverridePrim(subset.GetPath()).SetActive(False)


def execute(node) -> None:
    stage = node.get_stage()
    layer = node.get_edit_context()
    if stage is None or layer is None:
        return
    if not _HAS_DEPS:
        _report(node, "needs scipy and scikit-image -- pip install scipy scikit-image")
        return
    is_f, is_i, is_s = chunk.is_param_t(float), chunk.is_param_t(int), chunk.is_param_t(str)
    paths = [p.strip() for p in node.get_param("prim_path", is_s).value.split(",") if p.strip()]
    if not paths:
        _report(node, "set the meshes")
        return
    name = node.get_param("field", is_s).value.strip()
    height = node.get_param("height", is_f).value
    midpoint = float(np.clip(node.get_param("midpoint", is_f).value, 0.0, 1.0))
    resolution = node.get_param("resolution", is_i).value
    smooth = max(0.0, node.get_param("smooth", is_f).value)

    scene = node.get_scene()
    upstream = chunk_stage.get_upstream_stage(stage, scene, node) if scene is not None else stage
    meshes, points, notes = 0, 0, []
    with Usd.EditContext(stage, chunk_utils.edit_target(stage, layer)):
        for path in paths:
            root = upstream.GetPrimAtPath(path)
            if not root:
                notes.append(f"{path} not found")
                continue
            for prim in Usd.PrimRange(root):
                mesh = UsdGeom.Mesh(prim)
                if not mesh:
                    continue
                written, note = _reshape(stage, prim, mesh, name, height, midpoint, resolution, smooth)
                if note:
                    notes.append(f"{prim.GetName()}: {note}")
                if written:
                    meshes += 1
                    points += written
    text = f"{meshes} mesh{'es' if meshes != 1 else ''}, {points:,} points"
    _report(node, "; ".join([text, *notes[:3]]))


def main() -> chunk.Chunk:
    chunk_api = chunk.Chunk("Rock")
    labeled = chunk.ChunkFlags.ParamFlags.LABELED
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Meshes", flags=labeled | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION,
                       tooltip="Closed meshes to shape, or prims with meshes under them. Each is rebuilt in "
                               "place. Comma-separate several."),
        chunk.LineEdit("field", "Field", default_value="shape", flags=labeled,
                       tooltip="The 0..1 primvar that pushes the surface: a field chunk's Primvar (Noise Field "
                               "in 3D space, Proximity Field, a painted mask). Values past 0..1 are held to it. "
                               "Empty: only rebuild the solid."),
        chunk.Slider("height", "Height", default_value=1.0, min_value=-20.0, max_value=20.0, flags=labeled,
                     tooltip="How far the field pushes the surface out, in scene units, where it is furthest "
                             "from Midpoint. Negative pushes in."),
        chunk.Slider("midpoint", "Midpoint", default_value=0.5, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="The field value that doesn't move the surface. Above it the surface goes out, "
                             "below it in. 0.5 for noise, 0 to only push out (a mask)."),
        chunk.Slider("resolution", "Resolution", default_value=128, min_value=16, max_value=384, is_int=True,
                     flags=labeled,
                     tooltip="Voxels across the mesh's longest side: the detail the rebuilt surface can "
                             "hold. Doubling it is about eight times the work and memory: 128 takes a "
                             "couple of seconds, 384 about half a minute and 5 GB."),
        chunk.Slider("smooth", "Smooth", default_value=0.6, min_value=0.0, max_value=3.0, flags=labeled,
                     tooltip="Blur, in voxels, that takes the voxel steps out of the surface. 0 keeps every "
                             "step."),
        chunk.Label("readout", "nothing shaped yet", default_value="nothing shaped yet"),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="sphere",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2", "scikit-image>=0.22,<1"],
        description=(
            "Shapes rocks, boulders, sea stacks and arches: pushes a mesh's surface by any 0..1 field.\n"
            "\n"
            "Any closed mesh in, a field chunk paints a value on it (Noise Field in 3D space), and Rock\n"
            "pushes the surface out by Height [height] where the field is over Midpoint [midpoint]\n"
            "and in where it is under. It works on the solid, not the points: the mesh becomes a\n"
            "signed distance field, the push changes the distance, and marching cubes rebuilds one\n"
            "closed surface. So bulges that meet merge, overhangs are fine, and nothing folds\n"
            "through itself; a thin part pushed in vanishes.\n"
            "\n"
            "Resolution [resolution] sets the detail, in voxels across the mesh. The new surface\n"
            "keeps the field and the per-point primvars; UVs are gone (shade with triplanar\n"
            "mapping), and GeomSubsets are turned off, so bind materials to the whole mesh. An\n"
            "arch is a tube mesh along a curve, then Noise Field, then Rock."
        ),
    )
