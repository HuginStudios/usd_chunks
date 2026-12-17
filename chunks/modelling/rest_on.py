"""Rest On chunk -- moves prims up or down until the bottom of their bounds rests on another
prim's top.

Each prim named is moved on its own: the lowest point of its bounds goes to the highest point
of Onto's bounds (or to Offset above the ground with no Onto), plus Offset. Only along the
stage's up axis; where the prim is across stays as it was. Written as this chunk's own op on
the prim, after its other ops (as a Transform's is), so its own placement is kept.

The bounds are aligned to the world's axes and read at the default time. A prim that turns
about the up axis keeps its lowest point, so one on a turntable stays resting as it turns.
"""

from __future__ import annotations

from pxr import Gf, Sdf, Usd, UsdGeom

from usd_chunks import chunk, chunk_utils
from usd_chunks.gizmo import runtime as chunk_gizmo

_DRAWN = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]


def _up(stage) -> tuple[int, Gf.Vec3d]:
    """The stage's up axis: its index, and the unit vector along it."""
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
        return 2, Gf.Vec3d(0, 0, 1)
    return 1, Gf.Vec3d(0, 1, 0)


def _top(cache: UsdGeom.BBoxCache, prims, axis: int) -> float | None:
    """The highest point of prims' bounds along axis, or None if they have none."""
    tops = [r.GetMax()[axis] for p in prims if not (r := cache.ComputeWorldBound(p).ComputeAlignedRange()).IsEmpty()]
    return max(tops) if tops else None


def execute(node: chunk.Chunk) -> None:
    stage = node.get_stage()
    prims = node.get_param("prim_path").get_prims()
    if not prims:
        node.get_param("readout").value = "pick the prims to rest"
        return
    time = Usd.TimeCode.Default()
    axis, up = _up(stage)
    cache = UsdGeom.BBoxCache(time, _DRAWN, useExtentsHint=True)
    onto = node.get_param("onto").get_prims()
    level = _top(cache, onto, axis) if onto else 0.0
    if level is None:
        node.get_param("readout").value = "Onto has no bounds to rest on"
        return
    level += node.get_param("offset").value

    moved = []
    for prim in prims:
        if not prim.IsA(UsdGeom.Xformable):
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if bounds.IsEmpty():
            continue
        rise = level - bounds.GetMin()[axis]
        # The rise, in world space, carried into the space this chunk's op applies in: the
        # parent's, then through the prim's own ops, which apply after it.
        xformable = UsdGeom.Xformable(prim)
        parent = prim.GetParent()
        to_parent = (UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(time).GetInverse()
                     if parent and parent.IsA(UsdGeom.Xformable) else Gf.Matrix4d(1.0))
        own = xformable.GetLocalTransformation(time)
        own = own[0] if isinstance(own, tuple) else own
        shift = own.GetInverse().TransformDir(to_parent.TransformDir(up * rise))

        over = stage.OverridePrim(prim.GetPath())
        op_name = chunk_utils.xform_op_name(node)
        order = chunk_gizmo.xform_op_order(node, prim, op_name)
        # As a Transform authors its op: outright, then the order built from the graph.
        over.CreateAttribute(op_name, Sdf.ValueTypeNames.Matrix4d, custom=False).Set(Gf.Matrix4d().SetTranslate(shift))
        UsdGeom.Xformable(over).CreateXformOpOrderAttr().Set(order)
        moved.append(rise)
    node.get_param("readout").value = (
        f"moved {len(moved)} prim(s) by {', '.join(f'{r:+.3g}' for r in moved)}" if moved else "nothing with bounds to move"
    )


def main():
    chunk_api = chunk.Chunk("Rest On")
    pick = chunk.ChunkFlags.ParamFlags.LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Prims", flags=pick,
                       tooltip="The prims to move: paths or a pattern. Each rests on its own."),
        chunk.LineEdit("onto", "Onto", flags=pick,
                       tooltip="What they rest on: the top of its bounds. Empty: the ground (0)."),
        chunk.Slider("offset", "Offset", default_value=0.0, min_value=-10.0, max_value=10.0,
                     tooltip="A gap above Onto's top (below it, negative)."),
        chunk.Label("readout", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.TRANSFORM,
        icon="move",
        description="""
        Moves prims up or down until their bounds' bottom rests on another prim's top.

        Rest On -- for each prim in Prims [prim_path], the lowest point of its bounds goes to
        the highest point of Onto's [onto] (the ground, 0, with no Onto), plus Offset [offset].
        Along the stage's up axis only: where it is across is kept. A subject on a pedestal,
        a prop on a table, whatever its origin.

        Written as this chunk's own transform op on each prim, after the prim's own ops (as a
        Transform's is), in this chunk's layer. Bounds are aligned to the world's axes and
        read at the default time: a prim turning about the up axis keeps its lowest point.
        """,
    )
