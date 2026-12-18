"""Rest On Surface chunk -- set things down on a surface where it really is, not on its bounding box.

(Rest On puts a prim's bounds on another's top; this one finds the surface under each prim's footprint.)

A book laid on a sofa seat, a remote on a rumpled cushion, a cup on a draped tablecloth: placing them
by bounds (Place Beside, Above) stands them on the top of the surface's box, which is its highest
fold or seam anywhere, so they float over the low places. Rest On Surface drops each prim (as one piece,
with everything under it) straight down the stage's up axis until it touches the surface under
its own footprint: rays cast down at a grid of points across the prim's footprint find the
surface there, and the prim comes down until its lowest point meets the highest of them.

- **Prims**: the things to set down (each moved as a whole, by an op of its own).
- **Onto**: the surface meshes they rest on.
- **Gap**: keep this far above (negative: sink in, as into a soft cushion).
- **Samples**: rays across the footprint each way.

A prim with no surface under it stays where it is.
"""

from __future__ import annotations

import numpy as np
from pxr import Gf, Usd, UsdGeom

from usd_chunks import chunk

_PF = chunk.ChunkFlags.ParamFlags


def _world_points(prim) -> np.ndarray:
    """Every drawn mesh point under prim (itself included), in world space.

    A PointInstancer's prototypes are drawn only where its instances are, so the instancer counts by
    its instances' bounds, and the prototypes beneath it, sitting where they were modelled, not at all.
    """
    out = []
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    prims = iter(Usd.PrimRange(prim))
    for p in prims:
        if p.IsA(UsdGeom.PointInstancer):
            prims.PruneChildren()
            box = bounds.ComputeWorldBound(p).ComputeAlignedRange()
            if not box.IsEmpty():
                out.append(np.array([box.GetCorner(i) for i in range(8)], dtype=np.float64))
            continue
        mesh = UsdGeom.Mesh(p)
        if not mesh or UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        pts = mesh.GetPointsAttr().Get()
        if not pts:
            continue
        m = np.asarray(cache.GetLocalToWorldTransform(p))
        out.append(np.asarray(pts, dtype=np.float64) @ m[:3, :3] + m[3, :3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def _world_triangles(prims) -> np.ndarray:
    """The surface's triangles in world space, (n, 3, 3), leaving out a PointInstancer's prototypes,
    which are not drawn where they sit."""
    out = []
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for p in prims:
        under = iter(Usd.PrimRange(p))
        for q in under:
            if q.IsA(UsdGeom.PointInstancer):
                under.PruneChildren()
                continue
            mesh = UsdGeom.Mesh(q)
            if not mesh:
                continue
            pts, counts, idx = (mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(),
                                mesh.GetFaceVertexIndicesAttr().Get())
            if not pts or not counts or not idx:
                continue
            m = np.asarray(cache.GetLocalToWorldTransform(q))
            world = np.asarray(pts, dtype=np.float64) @ m[:3, :3] + m[3, :3]
            counts, idx = np.asarray(counts), np.asarray(idx)
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            for k in range(1, int(counts.max()) - 1):
                has = counts > k + 1
                s = starts[has]
                out.append(np.stack([world[idx[s]], world[idx[s + k]], world[idx[s + k + 1]]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def _heights(tris: np.ndarray, xs: np.ndarray, zs: np.ndarray, up: int) -> np.ndarray:
    """The highest surface point straight under (along the up axis) each (x, z) sample; -inf where none."""
    a_, b_ = [i for i in range(3) if i != up]
    best = np.full(len(xs), -np.inf)
    p0, p1, p2 = tris[:, 0], tris[:, 1], tris[:, 2]
    lo = np.minimum(np.minimum(p0, p1), p2)
    hi = np.maximum(np.maximum(p0, p1), p2)
    for i, (x, z) in enumerate(zip(xs, zs)):
        cand = (lo[:, a_] <= x) & (hi[:, a_] >= x) & (lo[:, b_] <= z) & (hi[:, b_] >= z)
        if not cand.any():
            continue
        t0, t1, t2 = p0[cand], p1[cand], p2[cand]
        # barycentric coordinates in the plane across the up axis
        d = (t1[:, b_] - t2[:, b_]) * (t0[:, a_] - t2[:, a_]) + (t2[:, a_] - t1[:, a_]) * (t0[:, b_] - t2[:, b_])
        ok = np.abs(d) > 1e-14
        d = np.where(ok, d, 1.0)
        w0 = ((t1[:, b_] - t2[:, b_]) * (x - t2[:, a_]) + (t2[:, a_] - t1[:, a_]) * (z - t2[:, b_])) / d
        w1 = ((t2[:, b_] - t0[:, b_]) * (x - t2[:, a_]) + (t0[:, a_] - t2[:, a_]) * (z - t2[:, b_])) / d
        w2 = 1.0 - w0 - w1
        inside = ok & (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if inside.any():
            h = w0 * t0[:, up] + w1 * t1[:, up] + w2 * t2[:, up]
            best[i] = h[inside].max()
    return best


def execute(node: chunk.Chunk) -> None:
    stage = node.get_stage()
    up = 2 if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else 1
    a_, b_ = [i for i in range(3) if i != up]
    gap = float(node.get_param("gap").value)
    n = max(2, int(node.get_param("samples").value))
    tris = _world_triangles(node.get_param("onto").get_prims())
    moved = 0
    if len(tris):
        for prim in node.get_param("prim_path").get_prims():
            pts = _world_points(prim)
            if not len(pts):
                continue
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            # across the footprint, a little in from its edges
            ga = np.linspace(lo[a_], hi[a_], n + 2)[1:-1]
            gb = np.linspace(lo[b_], hi[b_], n + 2)[1:-1]
            xs, zs = (g.ravel() for g in np.meshgrid(ga, gb))
            under = _heights(tris, xs, zs, up)
            if not np.isfinite(under).any():
                continue
            lift = float(under[np.isfinite(under)].max()) + gap - float(lo[up])
            delta = Gf.Vec3d(0.0, 0.0, 0.0)
            delta[up] = lift
            # in the parent's space, before the prim's own ops: a move along the world's up axis
            parent = np.asarray(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(
                prim.GetParent())) if prim.GetParent() else np.eye(4)
            local = np.asarray(delta) @ np.linalg.inv(parent[:3, :3])
            xf = UsdGeom.Xformable(prim)
            # The prim's own ops, read before adding this one: read back after, the order is the
            # upstream's on a first cook, where this chunk's layer is not the strongest yet.
            own = xf.GetOrderedXformOps()
            op = xf.AddTranslateOp(opSuffix="restOn")
            op.Set(Gf.Vec3d(*local))
            xf.SetXformOpOrder([op] + own, xf.GetResetXformStack())
            moved += 1
    node.get_param("readout").value = f"{moved} set down"


def main():
    chunk_api = chunk.Chunk("Rest On Surface")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Prims", flags=_PF.LABELED | _PF.PRIM_SELECTION,
                       tooltip="The things to set down, each as one piece."),
        chunk.LineEdit("onto", "Onto", flags=_PF.LABELED | _PF.PRIM_SELECTION,
                       tooltip="The surface meshes they rest on."),
        chunk.Slider("gap", "Gap", default_value=0.0, min_value=-0.05, max_value=0.05, flags=_PF.LABELED,
                     tooltip="Keep this far above the surface (negative: sink in, as into a soft cushion)."),
        chunk.Slider("samples", "Samples", default_value=7, min_value=2, max_value=32, is_int=True,
                     flags=_PF.LABELED, tooltip="Rays across the footprint each way."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="pivot",
        requirements=["numpy>=2,<3"],
        description="""
        Sets prims down on the surface under them (a book on a rumpled sofa), not its bounds.

        Each prim drops as one piece along the up axis until its lowest point meets the highest
        surface point under its footprint (rays down at a grid across it). A book on a rumpled
        sofa seat, a cup on a draped cloth. Gap keeps them off (negative sinks them in).
        """,
    )
