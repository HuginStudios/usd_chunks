"""Rock chunk -- push a closed mesh out along its surface by any 0..1 field, as a solid.

The shaper half of mesh -> field -> shape for things that are not ground: a boulder, a sea
stack, an arch. Terrain moves points up; a rock has no up, so the push is along the surface,
and a push along the normals folds a mesh through itself in every hollow and leaves it
inside-out where two pushes meet. So Rock works on the solid instead:

1. **Signed distance** on a voxel grid: how far each voxel is outside (+) or inside (-) the
   mesh, from dense samples of its surface (exact near it), with the inside from a fill.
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

import logging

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

logger = logging.getLogger(__name__)

#: Surface samples per voxel edge: two keeps every voxel the surface passes through occupied,
#: so the fill can tell inside from out.
_SAMPLES_PER_VOXEL = 2.0
#: Voxels past the push kept exact, and empty voxels round the grid's edge.
_BAND = 3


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


def sample_surface(points, tris, voxel):
    """Points over the triangles, about _SAMPLES_PER_VOXEL per voxel edge, plus the corners:
    `(samples, triangle of each, barycentrics of each)`. Seeded: the same mesh, the same
    samples."""
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    step = voxel / _SAMPLES_PER_VOXEL
    per_tri = np.maximum(1, np.ceil(area / (step * step) * 2.0)).astype(np.int64)
    tri = np.repeat(np.arange(len(tris)), per_tri)
    rng = np.random.default_rng(0)
    r1, r2 = np.sqrt(rng.random(len(tri))), rng.random(len(tri))
    bary = np.stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2], axis=1)
    samples = bary[:, :1] * a[tri] + bary[:, 1:2] * b[tri] + bary[:, 2:] * c[tri]
    # The corners too, so a sharp corner is sampled exactly.
    samples = np.concatenate([samples, a, b, c])
    tri = np.concatenate([tri, *(np.arange(len(tris)),) * 3])
    eye = np.eye(3)
    bary = np.concatenate([bary, np.repeat(eye[:1], len(tris), 0), np.repeat(eye[1:2], len(tris), 0),
                           np.repeat(eye[2:], len(tris), 0)])
    return samples, tri, bary


def build(points, tris, normals, voxel, corner_push=None, height=0.0, smooth=0.6):
    """The pushed solid's surface, or None when nothing is left: `(points, triangles, the old
    triangle and barycentrics nearest each new point, whether the mesh was closed)`.

    *normals* is each old triangle's outward normal, *corner_push* the -1..1 push at each
    triangle corner (T, 3), or None for none.
    """
    samples, tri, bary = sample_surface(points, tris, voxel)
    field = None if corner_push is None else np.einsum("ij,ij->i", corner_push[tri], bary)
    reach = abs(height)
    pad = int(np.ceil(reach / voxel)) + _BAND + int(np.ceil(3.0 * smooth)) + 1
    lo = samples.min(axis=0) - pad * voxel
    shape = tuple(np.ceil((samples.max(axis=0) - samples.min(axis=0)) / voxel).astype(np.int64) + 1 + 2 * pad)
    occupied = np.zeros(shape, dtype=bool)
    cells = np.rint((samples - lo) / voxel).astype(np.int64)
    occupied[cells[:, 0], cells[:, 1], cells[:, 2]] = True
    # Random samples can miss a voxel the surface only clips, and the fill leaks out through
    # the gap: the shell is one voxel thicker for the fill, and its side read off the normals.
    shell = ndimage.binary_dilation(occupied)
    solid = ndimage.binary_fill_holes(shell)
    closed = bool((solid & ~shell).any())

    # Far from the surface, the distance in whole voxels is enough: no push reaches there.
    rough, nearest_cell = ndimage.distance_transform_edt(~occupied, return_indices=True)
    rough *= voxel
    band = rough <= reach + _BAND * voxel
    idx = np.nonzero(band)
    centres = lo + np.stack(idx, axis=1) * voxel
    # Each occupied voxel's own sample, the one nearest its centre. In the band, a voxel's
    # nearest sample is taken to be its nearest occupied voxel's: off by a little sideways,
    # which barely changes the distance once it is more than a voxel or two.
    flat = np.ravel_multi_index(cells.T, shape)
    off = np.einsum("ij,ij->i", samples - (lo + cells * voxel), samples - (lo + cells * voxel))
    order = np.lexsort((off, flat))
    cell_ids, first = np.unique(flat[order], return_index=True)
    own = order[first]
    near = own[np.searchsorted(cell_ids, np.ravel_multi_index(nearest_cell[(slice(None), *idx)], shape))]
    del nearest_cell
    dist = np.linalg.norm(centres - samples[near], axis=1)
    # Next to the surface, where it decides where the surface goes, the exact nearest sample.
    close = np.nonzero(rough[idx] <= 1.5 * voxel)[0]
    dist[close], near[close] = cKDTree(samples).query(centres[close], workers=-1)
    # The side: away from the fill for voxels clear of the surface, by the nearest sample's
    # normal on it (the fill can't say which side of a voxel the surface crosses).
    side = np.where(solid[idx] & ~shell[idx], -1.0, 1.0)
    on = shell[idx]
    facing = np.einsum("ij,ij->i", centres[on] - samples[near[on]], normals[tri[near[on]]])
    side[on] = np.where(facing < 0.0, -1.0, 1.0)
    if not closed:
        # An open mesh has no inside: it is pushed as a sheet, as thick as the push.
        side[:] = 1.0
        dist = dist - max(abs(height), voxel)
    values = np.where(solid, -rough, rough).astype(np.float64)
    values[idx] = side * dist
    if field is not None and height:
        values[idx] -= height * field[near]
    if smooth > 0.0:
        values = ndimage.gaussian_filter(values, sigma=smooth)
    if not (values.min() < 0.0 < values.max()):
        return None
    verts, faces, _n, _v = marching_cubes(-values, 0.0, spacing=(voxel,) * 3, allow_degenerate=False)
    if not len(faces):
        return None
    out = verts.astype(np.float64) + lo
    # marching_cubes winds a positive-inside field's faces inward; USD wants them
    # counter-clockwise seen from outside.
    faces = np.ascontiguousarray(faces[:, ::-1], dtype=np.int64)
    _d, which = cKDTree(samples).query(out, workers=-1)
    return out, faces, tri[which], bary[which], closed


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Smooth per-point normals of a triangle mesh: the area-weighted mean round each point."""
    face = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    normals = np.zeros_like(points)
    for k in range(3):
        for axis in range(3):
            normals[:, axis] += np.bincount(tris[:, k], weights=face[:, axis], minlength=len(points))
    length = np.linalg.norm(normals, axis=1)
    return normals / np.where(length > 0.0, length, 1.0)[:, None]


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
    left = upstream_mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
    face_n = np.cross(world[tris[:, 1]] - world[tris[:, 0]], world[tris[:, 2]] - world[tris[:, 0]])
    face_n *= -1.0 if left else 1.0
    face_n /= np.maximum(np.linalg.norm(face_n, axis=1, keepdims=True), 1e-12)

    field = None
    note = ""
    values = _per_corner(upstream_mesh, name, len(pts), corners, tris) if name else None
    if name and values is None:
        note = f"no primvars:{name}"
    if values is None:
        height = 0.0
    longest = float(np.ptp(world, axis=0).max())
    voxel = max(longest, 1e-6) / max(int(resolution), 8)
    if values is not None:
        field = push(values[..., 0], midpoint)
    built = build(world, tris, face_n, voxel, field, height, smooth)
    if built is None:
        return 0, "nothing left: the push took the whole mesh in"
    out_world, faces, which_tri, which_bary, closed = built
    if not closed and not note:
        note = "open mesh: pushed as a sheet"

    inv = np.linalg.inv(m)
    local = out_world @ inv[:3, :3] + inv[3, :3]
    out = UsdGeom.Mesh(stage.OverridePrim(prim.GetPath()))
    vt = Vt.Vec3fArray.FromNumpy(local.astype(np.float32))
    out.CreatePointsAttr().Set(vt)
    out.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    out.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    out.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(vt))
    out.CreateOrientationAttr().Set(UsdGeom.Tokens.rightHanded)
    out.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    out.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(vertex_normals(local, faces).astype(np.float32)))
    out.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    # Primvars onto the new points: each is read at the old surface point nearest a new one.
    api = UsdGeom.PrimvarsAPI(out.GetPrim())
    for pv in UsdGeom.PrimvarsAPI(upstream_mesh.GetPrim()).GetPrimvarsWithValues():
        pname = pv.GetPrimvarName()
        if pname == "normals":
            continue
        carried = _per_corner(upstream_mesh, pname, len(pts), corners, tris)
        target = api.GetPrimvar(pname) or api.CreatePrimvar(pname, pv.GetTypeName())
        if carried is None or pv.GetInterpolation() in (UsdGeom.Tokens.faceVarying, UsdGeom.Tokens.uniform):
            # By face or by corner, from faces that are gone: blocked, not left mismatched.
            target.GetAttr().Block()
            if target.GetIndicesAttr():
                target.GetIndicesAttr().Block()
            continue
        if pv.GetInterpolation() == UsdGeom.Tokens.constant:
            continue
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
    # A subset names faces that are gone.
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
        stage.OverridePrim(subset.GetPath()).SetActive(False)
    return len(local), note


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
                               "in 3D space, Proximity Field, a painted mask). Empty: only rebuild the solid."),
        chunk.Slider("height", "Height", default_value=1.0, min_value=-20.0, max_value=20.0, flags=labeled,
                     tooltip="How far the field pushes the surface out, in scene units, where it is furthest "
                             "from Midpoint. Negative pushes in."),
        chunk.Slider("midpoint", "Midpoint", default_value=0.5, min_value=0.0, max_value=1.0, flags=labeled,
                     tooltip="The field value that doesn't move the surface. Above it the surface goes out, "
                             "below it in. 0.5 for noise, 0 to only push out (a mask)."),
        chunk.Slider("resolution", "Resolution", default_value=128, min_value=16, max_value=512, is_int=True,
                     flags=labeled,
                     tooltip="Voxels across the mesh's longest side: the detail the rebuilt surface can "
                             "hold. Doubling it is about eight times the work."),
        chunk.Slider("smooth", "Smooth", default_value=0.6, min_value=0.0, max_value=3.0, flags=labeled,
                     tooltip="Blur, in voxels, that takes the voxel steps out of the surface. 0 keeps every "
                             "step."),
        chunk.Label("readout", "nothing shaped yet", default_value="nothing shaped yet"),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="mountain",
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
            "mapping). An arch is a tube mesh along a curve, then Noise Field, then Rock."
        ),
    )
