"""Edit Instances chunk: hand edits on single instances of a scatter, kept as a list.

Each row of Edits is one instance: where it stood when it was picked, and what was done to it
(moved, turned, scaled, taken out). Put it between the scatter and what uses it.

**An edit is kept by place, not by number.** The instance a row means is the one standing
where the row says (seen from above, within Find Within). A new seed puts other instances in
the scatter: an edit whose place is empty then does nothing and the readout says so, and it is
back when the seed is. By number it would have jumped to some other instance.

**In the viewport**, with the chunk selected: B is the brush, and a click picks the instance
under it, also through what a chunk below made of it (a Melt), and gives it a move handle.
Each picked instance keeps a small cube: click it to get its handle back.

Nothing is kept from a cook for the viewport to use. Opening a saved network reads results
back without cooking, so the handles read the scatter when they need it (1-2 ms).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

from usd_chunks import chunk, chunk_stage

logger = logging.getLogger(__name__)

EDITS = "edits"
_AT = ("at_x", "at_y", "at_z")
_MOVE = ("move_x", "move_y", "move_z")
#: How far from an instance's middle a click may land, in its own half sizes: past it, the
#: click was on the ground.
_REACH = 1.7

#: Where a stroke last hit, per node, until it ends: {layer identifier: point}.
_HITS: dict = {}


@dataclass
class _Scatter:
    """A PointInstancer's instances as the chunks above leave them."""

    path: str
    to_world: np.ndarray  # 4x4, row vectors
    up: int
    positions: np.ndarray  # in the instancer's space
    world: np.ndarray  # the same, in the world
    boxes: np.ndarray  # per instance, its prototype's (low, high)
    matrices: np.ndarray  # per instance, prototype to world
    shown: np.ndarray  # per instance, whether it is drawn


def _path(node) -> str:
    return (node.get_param("prim_path").value or "").strip()


def _read(node) -> _Scatter | None:
    stage, scene = node.get_stage(), node.get_scene()
    path = _path(node)
    if stage is None or scene is None or not path:
        return None
    upstream = chunk_stage.get_upstream_stage(stage, scene, node)
    root = upstream.GetPrimAtPath(path)
    prim = next((p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.PointInstancer)), None) if root else None
    if prim is None:
        return None
    inst, now = UsdGeom.PointInstancer(prim), Usd.TimeCode.Default()
    positions = np.asarray(inst.GetPositionsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
    which = np.asarray(inst.GetProtoIndicesAttr().Get() or [], dtype=np.int64)
    if not len(positions) or len(which) != len(positions):
        return None
    to_world = np.asarray(UsdGeom.XformCache(now).GetLocalToWorldTransform(prim), dtype=np.float64)
    cache = UsdGeom.BBoxCache(now, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    boxes = []
    for target in inst.GetPrototypesRel().GetForwardedTargets():
        proto = upstream.GetPrimAtPath(target)
        box = cache.ComputeUntransformedBound(proto).ComputeAlignedRange() if proto else Gf.Range3d()
        boxes.append(np.zeros((2, 3)) if box.IsEmpty() else np.array([box.GetMin(), box.GetMax()]))
    # Without the prototype's own transform: its bound above is untransformed too.
    xforms = inst.ComputeInstanceTransformsAtTime(now, now, UsdGeom.PointInstancer.ExcludeProtoXform,
                                                  UsdGeom.PointInstancer.IgnoreMask)
    shown = inst.ComputeMaskAtTime(now)  # empty when all are
    up = 1 if UsdGeom.GetStageUpAxis(upstream) == UsdGeom.Tokens.y else 2
    return _Scatter(str(prim.GetPath()), to_world, up, positions,
                    positions @ to_world[:3, :3] + to_world[3, :3],
                    np.array(boxes)[np.clip(which, 0, len(boxes) - 1)],
                    np.asarray(xforms, dtype=np.float64) @ to_world,
                    np.array(shown, dtype=bool) if len(shown) else np.ones(len(positions), dtype=bool))


def _row(node, i: int, names) -> np.ndarray:
    group = node.get_param(EDITS)
    return np.array([float(group.get_indexed_param(n, i).value) for n in names])


def _found(node, scatter: _Scatter) -> list:
    """Per row, the number of the instance standing where it says, or None."""
    within, out = float(node.get_param("within").value), []
    across = [a for a in range(3) if a != scatter.up]
    for i in range(node.get_param(EDITS).size):
        away = scatter.world - _row(node, i, _AT)
        near = np.flatnonzero(np.linalg.norm(away[:, across], axis=1) <= within)
        out.append(int(near[np.argmin(np.linalg.norm(away[near], axis=1))]) if len(near) else None)
    return out


def _edited(node, scatter: _Scatter, found: list) -> np.ndarray:
    """Where each instance stands after the edits, in the world."""
    world = scatter.world.copy()
    for i, n in enumerate(found):
        if n is not None:
            world[n] += _row(node, i, _MOVE)
    return world


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    scatter = _read(node)
    if scatter is None:
        readout.value = "no scatter found at Scatter"
        return
    found = _found(node, scatter)
    group = node.get_param(EDITS)
    used = [(i, n) for i, n in enumerate(found) if n is not None]
    out = UsdGeom.PointInstancer(stage.OverridePrim(scatter.path))
    world = _edited(node, scatter, found)
    back = np.linalg.inv(scatter.to_world)
    if used:
        out.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(
            (world @ back[:3, :3] + back[3, :3]).astype(np.float32)))
        _turn_and_scale(node, out, scatter, used)
        gone = [n for i, n in used if group.get_indexed_param("remove", i).value]
        if gone:
            ids = out.GetIdsAttr().Get()
            hidden = set(out.GetInvisibleIdsAttr().Get() or ())
            hidden |= {int(ids[n]) if ids else n for n in gone}
            out.CreateInvisibleIdsAttr(Vt.Int64Array(sorted(hidden)))
    # A locator per row for its handle to hang off; an edit that found nothing waits at its place.
    for i, n in enumerate(found):
        at = world[n] if n is not None else _row(node, i, _AT) + _row(node, i, _MOVE)
        locator = UsdGeom.Xform.Define(stage, _locator(node, i))
        locator.AddTranslateOp().Set(Gf.Vec3d(*at.tolist()))
        locator.SetResetXformStack(True)
    lost = len(found) - len(used)
    readout.value = (f"{len(used)} of {len(scatter.positions)} instances edited" if found else
                     "press B and click an instance") + (f"; {lost} not found, waiting" if lost else "")


def _turn_and_scale(node, out, scatter: _Scatter, used: list) -> None:
    group = node.get_param(EDITS)
    turns = {n: float(group.get_indexed_param("turn", i).value) for i, n in used}
    sizes = {n: float(group.get_indexed_param("size", i).value) for i, n in used}
    if any(s != 1.0 for s in sizes.values()):
        scales = np.array(out.GetScalesAttr().Get() or np.ones_like(scatter.positions), dtype=np.float32)
        for n, s in sizes.items():
            scales[n] *= s
        out.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(scales))
    if any(turns.values()):
        up = Gf.Vec3d(*np.eye(3)[scatter.up].tolist())
        turned = list(out.GetOrientationsAttr().Get() or [Gf.Quath(1.0)] * len(scatter.positions))
        for n, angle in turns.items():
            turned[n] = Gf.Quath((Gf.Rotation(Gf.Rotation(turned[n]).GetQuat())
                                  * Gf.Rotation(up, angle)).GetQuat())
        out.CreateOrientationsAttr(Vt.QuathArray(turned))


def _locator(node, i: int) -> str:
    """Where row i's handle hangs. Named after the node: two of these can edit one scatter."""
    return f"{_path(node)}_edits/{node.name}_{i}"


# ---------------------------------------------------------------------------
# the viewport
# ---------------------------------------------------------------------------


def gizmos(node) -> list:
    """A move handle on each edited instance, with a cube to click it by."""
    if not _path(node):
        return []
    return [chunk.Gizmo(f"move_{i}", type="translate", marker="cube", label=f"Edit {i}",
                        anchor=_locator(node, i), driver=[f"{EDITS}.{n}[{i}]" for n in _MOVE])
            for i in range(node.get_param(EDITS).size)]


def gizmo_changed(node, gizmo, value) -> bool:
    """A dragged handle says where the instance goes; the row keeps how far from its place."""
    name, _, index = gizmo.partition("_")
    if name != "move" or not index.isdigit() or (scatter := _read(node)) is None:
        return False
    i = int(index)
    n = _found(node, scatter)[i]
    move = np.array(value, dtype=np.float64) - (scatter.world[n] if n is not None else _row(node, i, _AT))
    with chunk.change_block():
        for field, v in zip(_MOVE, move, strict=True):
            node.get_param(EDITS).get_indexed_param(field, i).value = float(v)
    return True


def gizmo_stroke(node, gizmo, samples) -> bool:
    if gizmo != "pick" or not samples:
        return False
    _HITS[node.get_layer_identifier()] = np.array([float(c) for c in samples[-1][0]])
    return True


def under(node, scatter: _Scatter, point: np.ndarray) -> int | None:
    """The instance *point* is on: the one whose box it is deepest in, edits counted."""
    found = _found(node, scatter)
    matrices = scatter.matrices.copy()
    matrices[:, 3, :3] += _edited(node, scatter, found) - scatter.world
    local = np.einsum("j,njk->nk", np.append(point, 1.0), np.linalg.inv(matrices))[:, :3]
    low, high = scatter.boxes[:, 0], scatter.boxes[:, 1]
    half = np.maximum((high - low) / 2.0, 1e-9)
    deep = np.linalg.norm((local - (low + high) / 2.0) / half, axis=1)
    deep[~scatter.shown] = np.inf
    n = int(np.argmin(deep))
    return n if deep[n] <= _REACH else None


def _picked(owner, notice, sender) -> None:
    """The click ended: the instance under it gets a row, unless it has one."""
    point = _HITS.pop(owner.get_layer_identifier(), None)
    if point is None or (scatter := _read(owner)) is None:
        return
    n = under(owner, scatter, point)
    if n is None or n in _found(owner, scatter):
        return
    group = owner.get_param(EDITS)
    with chunk.change_block():
        i = group.size
        group.size = i + 1
        for field, v in zip(_AT, scatter.world[n], strict=True):
            group.get_indexed_param(field, i).value = float(v)


def main():
    flags = chunk.ChunkFlags.ParamFlags
    labeled = flags.LABELED
    chunk_api = chunk.Chunk("Edit Instances")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Scatter", flags=labeled | flags.PRIM_SELECTION,
                       tooltip="The scatter (a PointInstancer) whose instances to edit."),
        chunk.LineEdit("click_on", "Click On", flags=labeled,
                       tooltip="Only clicks on this prim count. Empty, the usual: click anything; the\n"
                               "instance there is picked. On a big mesh a prim here makes the brush slow."),
        chunk.Slider("radius", "Brush Size", default_value=0.1, min_value=0.001, max_value=10.0, flags=labeled,
                     tooltip="How big the brush ring is drawn. A click picks the instance in its middle."),
        chunk.Slider("within", "Find Within", default_value=0.05, min_value=0.0, max_value=10.0, flags=labeled,
                     tooltip="How far sideways, in scene units, an instance may be from where it was\n"
                             "picked and still be the same one."),
    ])

    def number(name, label, default=0.0, lo=-100.0, hi=100.0, tooltip=""):
        return chunk.Slider(name, label, default_value=default, min_value=lo, max_value=hi, flags=labeled,
                            tooltip=tooltip)

    edits = chunk.ListGroup(EDITS, "Edits")
    edits.add_params([
        *[number(n, f"Move {n[-1].upper()}") for n in _MOVE],
        number("turn", "Turn", lo=-180.0, hi=180.0, tooltip="Degrees about the up axis."),
        number("size", "Size", default=1.0, lo=0.01, hi=10.0, tooltip="Times the size the scatter gave it."),
        chunk.Checkbox("remove", "Remove", default_value=False, tooltip="Take this instance out."),
        *[number(n, f"At {n[-1].upper()}", lo=-100000.0, hi=100000.0,
                 tooltip="Where the scatter put it: how the edit finds it again.") for n in _AT],
    ])
    chunk_api.add_params([edits, chunk.Label("readout", "", default_value="press B and click an instance")])
    chunk_api.add_callback(_picked, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.TRANSFORM,
        icon="move",
        requirements=["numpy>=2,<3"],
        gizmos=[chunk.Gizmo("pick", type="brush", label="Pick", anchor="click_on", driver=("radius",))],
        description="""
        Moves, turns, scales or removes single instances of a scatter, by hand in the viewport.

        Put it between the scatter [prim_path] and what uses it. With the chunk selected, press
        B over the viewport and click an instance: it gets a row in Edits and a handle to drag
        it by; Turn, Size and Remove are in its row. Press B again to pick another. It works on
        what a Melt below made of the scatter. Click On [click_on] limits clicks to one prim.

        An edit finds its instance by where the scatter put it, not by its number, so a new
        seed never hands it to another one: it waits until an instance stands there again.
        """,
    )
