from __future__ import annotations

import math

from pxr import Gf, Sdf, Usd, UsdGeom
from usd_chunks import chunk, chunk_core, chunk_utils, sim_bake
from usd_chunks.gizmo import runtime as chunk_gizmo

#: The point this chunk rotates and scales about, in the target prim's own object space --
#: the space this chunk's op takes as input, since an appended op is the innermost one.
_PIVOT_PARAMS = ("px", "py", "pz")
_TRANSLATE_PARAMS = ("tx", "ty", "tz")

#: Where the last pivot the chunk composed with is remembered, so a pivot move can be
#: absorbed into translate rather than swinging the object.
_PIVOT_APPLIED = "_pivot_applied"

#: Set while a pivot move is being applied. The move writes all three pivot params, and each
#: write fires the very callback that started it -- so without this one move ran four
#: compensations and authored three half-moved placements on the way, each of which cooks and
#: is visible. It landed on the right answer only because the correction telescopes, which is
#: not a property to depend on.
_PIVOT_BUSY = "_pivot_busy"


def _rescale_translate_range(node, stage):
    """Keep the translate sliders' range at a constant ~10m-equivalent span regardless of
    the stage's declared scale, instead of a flat -1000..1000 in raw stage units. That flat
    range only felt right by accident for a centimeters-scale stage (metersPerUnit=0.01,
    USD's own default when unauthored -- 10 / 0.01 = 1000); a meters-scale stage
    (metersPerUnit=1) would get the same +-1000 range applied to a scene where objects are
    typically single-digit units across, so a small drag (or typing "5") could move
    something many times its own size.
    """
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    if not meters_per_unit:
        return
    span = 10.0 / meters_per_unit
    # The pivot gets the same range, for want of a better guess. It is measured in the target
    # prim's object space rather than in stage units, and nothing here knows how big that is
    # until a prim is targeted -- but a range sized to the stage beats the flat default.
    for name in _TRANSLATE_PARAMS + _PIVOT_PARAMS:
        param = node.get_param(name)
        if param is None:
            continue
        # Only on a change: this runs every cook, and each assignment sends notices whether
        # or not the value moved -- more than half of a Transform's cook, every time.
        if param.min_value != -span:
            param.min_value = -span
        if param.max_value != span:
            param.max_value = span


def _plain(node):
    """A param's value by name: the sliders as they stand."""
    return lambda name: node.get_param(name).value


def _rotation(node, value=None):
    value = value or _plain(node)
    return (
        Gf.Rotation(Gf.Vec3d(1, 0, 0), value("rx")) *
        Gf.Rotation(Gf.Vec3d(0, 1, 0), value("ry")) *
        Gf.Rotation(Gf.Vec3d(0, 0, 1), value("rz"))
    )


def _scale(node, value=None):
    value = value or _plain(node)
    return Gf.Vec3d(value("sx") or 1.0, value("sy") or 1.0, value("sz") or 1.0)


#: The params a key can animate.
_KEYABLE = ("tx", "ty", "tz", "rx", "ry", "rz", "sx", "sy", "sz")


def _matrix(node, value=None):
    """The transform the params give, read through value(name) -- the sliders by default."""
    value = value or _plain(node)
    xform = Gf.Transform()
    xform.SetTranslation(Gf.Vec3d(value("tx"), value("ty"), value("tz")))
    xform.SetRotation(_rotation(node, value))
    xform.SetScale(_scale(node, value))
    if (point := pivot(node)) is not None:
        # Gf.Transform composes this as T(-p) * S * R * T(p) * T(t), so the pivot is a fixed
        # point of the rotation and scale but translate still moves the object as a whole --
        # which is what a pivot has to mean for the sliders to keep behaving as they read.
        xform.SetPivotPosition(Gf.Vec3d(*point))
    return xform.GetMatrix()


def _keyed_samples(node):
    """The matrix at every frame from the first key to the last, when any param is keyed
    (chunk.set_key); else None. Baked in one cook, as Pose Articulation bakes its keyed
    joints: a keyed locator gives a chunk that follows it a path to bake."""
    keyed = {}
    for name in _KEYABLE:
        param = node.get_param(name)
        if param is not None and (keys := chunk.get_keys(chunk.key_source(param))):
            keyed[name] = [(float(f), float(v)) for f, v in keys]
    if not keyed:
        return None
    first = int(math.floor(min(keys[0][0] for keys in keyed.values())))
    last = int(math.ceil(max(keys[-1][0] for keys in keyed.values())))
    plain = _plain(node)
    samples = []
    for frame in range(first, last + 1):
        def value(name, frame=frame):
            keys = keyed.get(name)
            return chunk.key_value(keys, frame) if keys else plain(name)
        samples.append((frame, _matrix(node, value)))
    return samples


def pivot(node):
    """The point this chunk turns about, or None while it has none.

    All zero means *unset*, not "the prim's origin". Nothing is then authored onto the chunk
    prim and the host goes on placing the handle where it always did -- on the geometry it can
    see. That matters for the common asset whose transform origin is nowhere near the thing
    you are looking at: a Kitchen_set cup carries a transform on its group and the exact
    inverse on the mesh, so its origin composes to the world origin, and honouring a literal
    zero pivot would put the handle out there.

    Origin is still reachable -- it is what the composition does with no pivot -- so the only
    thing given up is telling "at the origin" apart from "not set", which nothing needs.
    """
    values = []
    for name in _PIVOT_PARAMS:
        param = node.get_param(name)
        if param is None:
            return None
        values.append(float(param.value or 0.0))
    return tuple(values) if any(values) else None


def _aim_target(node, stage) -> Gf.Vec3d | None:
    """The world-space point to face: Point with Aim At Point checked, else the Aim At prim's
    centre; None with neither."""
    at_point = node.get_param("aim_at_point")
    if at_point is not None and at_point.value:
        return Gf.Vec3d(*(float(v) for v in node.get_param("aim_point").value))
    aim_param = node.get_param("aim_at")
    aim_path = aim_param.value if aim_param is not None else ""
    if not aim_path:
        return None
    target = stage.GetPrimAtPath(chunk_utils.split_variant_path(aim_path)[1])
    if not target:
        chunk_utils.warn_if_missing(node, aim_path, "the prim is not aimed", aim_param)
        return None
    return chunk_utils.focus_point_of(stage, [target], Usd.TimeCode.Default())


def _aim(node, stage, prim) -> None:
    """With Aim At or Aim At Point set, turn Rotate so prim's -Z axis faces the target.

    -Z is the way lights and cameras face. Aimed from the pivot, the one point the rotation
    does not move, with the stage's up axis kept up. The ops above this chunk's and the
    parent's transform are worked through, so the target is in world space. Into the rotate
    params, as Camera's Aim At does, so the sliders and a saved file read the rotation the
    prim really has, and clearing the aim leaves it facing where it last aimed. Writes only
    on a change: each write cooks the chunk again, and that cook lands here.
    """
    target = _aim_target(node, stage)
    if target is None:
        return
    time = Usd.TimeCode.Default()
    to_world = _upstream_of(node, prim)
    parent = prim.GetParent()
    if parent and parent.IsA(UsdGeom.Xformable):
        to_world = to_world * UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(time)
    origin = Gf.Vec3d(*(pivot(node) or (0.0, 0.0, 0.0))) + Gf.Vec3d(
        *(float(node.get_param(n).value) for n in _TRANSLATE_PARAMS))
    eye = to_world.Transform(origin)
    up = Gf.Vec3d(0, 0, 1) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else Gf.Vec3d(0, 1, 0)
    # The rotation applies before the ops above it and the parent's, so the aim is worked
    # out in that space.
    to_local = to_world.GetInverse()
    facing, up = to_local.TransformDir(target - eye), to_local.TransformDir(up)
    if facing.GetLength() < 1e-9 or Gf.Cross(facing, up).GetLength() < 1e-9:
        return  # on the target, or straight above or below it: no one way to face it
    look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, 0, 0), facing, up).GetInverse()
    rotate = chunk_gizmo.decompose(look)["rotate"]
    changed = {
        name: float(value) for name, value in zip(("rx", "ry", "rz"), rotate)
        if abs(float(node.get_param(name).value) - float(value)) > 1e-6
    }
    if changed:
        with chunk.change_block():
            for name, value in changed.items():
                node.get_param(name).value = value


def _first_target(stage, primpath_param) -> Usd.Prim | None:
    """The first prim Prim Path names that exists: the one an aim is worked out for."""
    for path in primpath_param.resolve_paths():
        prim = stage.GetPrimAtPath(chunk_utils.split_variant_path(path)[1])
        if prim:
            return prim
    return None


def execute(node):
    stage = node.get_stage()

    # Before the primpath guard below -- the slider range should be correct as soon as the
    # chunk exists, not only once a target prim is set.
    _rescale_translate_range(node, stage)

    # Seeded on the first cook, which is also the first thing to happen after a scene loads
    # and restores param values. Without it the first pivot edit of a reloaded scene would
    # compensate against a remembered zero and shunt the object by the whole pivot.
    if not hasattr(node, _PIVOT_APPLIED):
        setattr(node, _PIVOT_APPLIED, pivot(node) or (0.0, 0.0, 0.0))

    primpath_param = node.get_param("primpath_location")
    # get_param returns None while the chunk's params are being torn down (remove re-runs
    # execute via the DISABLED-unset). Bail rather than crash on None.value.
    if not primpath_param or not primpath_param.value:
        return

    if (first := _first_target(stage, primpath_param)) is not None:
        _aim(node, stage, first)

    matrix = _matrix(node)
    keyed = _keyed_samples(node)

    for target_path in chunk_utils.author_in_variant_contexts(stage, primpath_param):
        prim = stage.GetPrimAtPath(target_path)
        if not prim.IsValid():
            chunk_utils.warn_if_missing(node, target_path, "it is not moved", primpath_param)
            continue

        over = stage.OverridePrim(target_path)
        xformable = UsdGeom.Xformable(over)

        # This chunk's own op, not a shared xformOp:transform. Two chunks placing one prim
        # would compete for one attribute, and USD settles that by picking the strongest
        # layer and discarding the rest -- a Transform and an Offset Transform on the same
        # prim would annihilate each other rather than compose. Owning a named op each,
        # they compose.
        op_name = chunk_utils.xform_op_name(node)

        # Built from the exec chain, not from what happens to be composed at this instant.
        # Every chunk writes its own copy of xformOpOrder into its own layer and USD keeps
        # only the strongest, so copies built from "what I can see right now" DIFFER and the
        # result depends on which one survives -- a chunk that cooked before its neighbour
        # existed holds a list naming only itself, and if that copy wins the neighbour's op
        # is never read. Copies built from the graph are identical, so it stops mattering
        # which one is kept.
        order = chunk_gizmo.xform_op_order(node, prim, op_name)
        # Author the attribute outright rather than going through GetOrderedXformOps() /
        # AddTransformOp(). Both of those trust xformOpOrder, and xformOpOrder can name an
        # op that no layer defines with a type -- ordinary leftover state after chunks are
        # deleted and re-added, since the order and the attribute live in different layers
        # and go away independently. In that state the two USD versions in use here fail
        # differently and both fail: 25.05 hands back an untyped op and Set() raises "Empty
        # typeName for <...xformOp:transform>", while 25.08 skips the op, leaves `existing`
        # empty, and AddTransformOp() then raises because the name IS already in the order.
        #
        # CreateAttribute is idempotent and gives the attribute its type in THIS chunk's
        # layer, which is what makes the composed op well-formed again regardless of what
        # any other layer left behind.
        transform_attr = over.CreateAttribute(
            op_name, Sdf.ValueTypeNames.Matrix4d, custom=False
        )
        if keyed:
            # The sliders' matrix stays the default; the keyed range is time samples.
            sim_bake.write_samples(transform_attr, keyed, default=matrix)
        else:
            transform_attr.Set(matrix)
        # Authored into this chunk's own layer, so the asset's own ops are untouched and
        # come back the moment this chunk is deleted or muted.
        xformable.CreateXformOpOrderAttr().Set(order)


def gizmo_changed(node, gizmo, value):
    """Turn a dragged absolute placement into this chunk's own op value.

    The handle reports where the object should END UP. This chunk's op composes on top of
    everything upstream of it -- the asset's ops, and any chunk before it in the chain -- so
    writing the dragged matrix in raw would apply that upstream placement twice.

    No seeding is needed: the op composes on top of the prim's transform rather than
    replacing it, so an untouched chunk contributes identity and moves nothing, and a node
    behaves the same whether it was dragged into existence or added by hand.
    """
    if gizmo != "transform":
        return False
    primpath_param = node.get_param("primpath_location")
    if not primpath_param or not primpath_param.value:
        return False
    stage = node.get_stage()
    targets = chunk_utils.target_paths(primpath_param)
    if not targets:
        return False

    prim = stage.GetPrimAtPath(targets[0])
    if not prim.IsValid():
        return False

    upstream = _upstream_of(node, prim)
    # Solved about this chunk's own pivot, so the params that come back recompose to exactly
    # the matrix the handle reported. Skip that and the object lands short of the mouse by
    # however far the pivot swings under the rotation.
    parts = chunk_gizmo.decompose(Gf.Matrix4d(value) * upstream.GetInverse(), pivot=pivot(node))
    for names, key in ((_TRANSLATE_PARAMS, "translate"),
                       (("rx", "ry", "rz"), "rotate"),
                       (("sx", "sy", "sz"), "scale")):
        for name, component in zip(names, parts[key]):
            node.get_param(name).value = float(component)
    return True


def gizmo_offset(node, gizmo):
    """Draw the handle on the pivot, once there is one.

    The handle and the sliders then agree: grab the rotate ring and it turns about the same
    point typing into rx does. With no pivot this returns None and the host keeps placing the
    handle itself, which is the behaviour that was there before pivots existed -- a parent's
    handle sitting at the parent's placement, which is the Houdini-ish rotation centre this
    feature grew out of.
    """
    if gizmo != "transform":
        return None
    return pivot(node)


def gizmo_offset_changed(node, gizmo, value):
    """Drag the handle itself to move the pivot, without moving the prim.

    The host has already converted its world-space drag into this prim's own space, so this
    is the same operation as typing into the pivot sliders -- and goes through the same
    function, so it compensates translate identically. Dragging the pivot across the object
    never shifts the object; it only changes what the next rotation turns about.
    """
    if gizmo != "transform":
        return False
    _set_pivot(node, value)
    return True


def _upstream_of(node, prim):
    """Everything that applies to `prim` before this chunk's own op.

    Taken as the composed local transform with this chunk's contribution divided back out,
    rather than by re-composing the op list by hand: the composed value is the one actually
    in effect, muting and layer strength included.
    """
    xformable = UsdGeom.Xformable(prim)
    local = xformable.GetLocalTransformation(Usd.TimeCode.Default())
    if isinstance(local, tuple):
        local = local[0]

    mine = Gf.Matrix4d(1.0)
    attr = prim.GetAttribute(chunk_utils.xform_op_name(node))
    if attr and attr.IsValid():
        current = attr.Get()
        if current is not None:
            mine = Gf.Matrix4d(current)
    # Ordering, verified rather than assumed: for xformOpOrder [rot, translate] USD
    # composes T * R, so the LAST op multiplies on the left. This chunk's op is appended,
    # hence local = mine * upstream and upstream = mine^-1 * local. Getting this backwards
    # is not a small error -- it conjugates the drag, so a 5-unit move through an asset
    # rotated -90 and scaled 100 came out as -500 on a different axis.
    return mine.GetInverse() * local


def _set_pivot(node, new):
    """Move the pivot without moving the object, by absorbing the difference into translate.

    A pivot says what a rotation turns about; it is not itself a placement. Composing about
    a moved pivot with a rotation already set would swing the object -- which is what
    Houdini's Transform SOP does, and what gets reported as "typing in the pivot field
    teleported my prop". Maya's move-pivot compensates instead, and that is the behaviour
    picked here.

    The correction is exact: the composition's translation row is ``-p*A + p + t`` for the
    linear part A, so holding it constant across a pivot move gives
    ``t' = t + (A*p' - p') - (A*p - p)``.
    """
    if getattr(node, _PIVOT_BUSY, False):
        return

    old = getattr(node, _PIVOT_APPLIED, None) or (0.0, 0.0, 0.0)
    new = tuple(float(component) for component in new)
    setattr(node, _PIVOT_APPLIED, new)
    if new == tuple(old):
        return

    linear = Gf.Matrix4d().SetScale(_scale(node)) * Gf.Matrix4d().SetRotate(_rotation(node))
    old_point, new_point = Gf.Vec3d(*old), Gf.Vec3d(*new)
    delta = (linear.Transform(new_point) - new_point) - (linear.Transform(old_point) - old_point)

    setattr(node, _PIVOT_BUSY, True)
    try:
        for name, component in zip(_PIVOT_PARAMS, new):
            node.get_param(name).value = component
        for name, component in zip(_TRANSLATE_PARAMS, delta):
            param = node.get_param(name)
            param.value = float(param.value or 0.0) + component
    finally:
        setattr(node, _PIVOT_BUSY, False)


def _pivot_changed(owner, notice, sender):
    """Compensate translate after the user edits one of the pivot sliders."""
    node = owner.get_chunk()
    if node is None:
        return
    _set_pivot(node, pivot(node) or (0.0, 0.0, 0.0))


def _center_pivot(owner, notice, sender):
    """Put the pivot on the middle of the target's geometry.

    The untransformed bound, not the world one: an appended op is the innermost, so this
    chunk composes in the prim's own object space and a world-space centroid would be off by
    everything upstream of it. Computed on demand rather than on every cook -- it is a bbox,
    and a cook happens on every tick of every slider drag.
    """
    node = owner.get_chunk()
    stage = node.get_stage() if node else None
    if stage is None:
        return

    primpath_param = node.get_param("primpath_location")
    if not primpath_param or not primpath_param.value:
        return
    targets = chunk_utils.target_paths(primpath_param)
    if not targets:
        return
    # One pivot for however many prims the path pattern matched, so it can only be centred on
    # one of them. The first, matching how the drag write-back already picks its reference.
    prim = stage.GetPrimAtPath(targets[0])
    if not prim.IsValid():
        return

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render],
    )
    bound = cache.ComputeUntransformedBound(prim)
    if bound.GetRange().IsEmpty():
        return
    _set_pivot(node, bound.ComputeCentroid())


def main():
    # One handle for the whole chunk: in effect "host, run your native transform manipulator
    # and give me the result". It absorbs the three gizmo= groups below into a single
    # manipulator rather than leaving three that would fight over the same drag.
    chunk_api = chunk.Chunk("Transform", gizmo="transform")

    primpath = chunk.LineEdit(
        "primpath_location",
        "Prim Path",
        default_value="/prim",
        flags=chunk.ChunkFlags.ParamFlags.LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION,
    )
    chunk_api.add_param(primpath)

    # The last column is the whole gizmo declaration. A group already *is* the three params
    # its handle drives, so nothing needs listing -- and three separate handles is what a
    # viewport wants anyway, rather than one handle with modes.
    for grp_name, grp_label, axes, min_v, max_v, default, gizmo, icon in [
        ("translate_grp", "Translate", ("tx", "ty", "tz"), -100.0, 100.0, 0.0, "translate", "move"),
        ("rotate_grp",    "Rotate",    ("rx", "ry", "rz"),  -180.0,  180.0, 0.0, "rotate", "rotate"),
        ("scale_grp",     "Scale",     ("sx", "sy", "sz"),   0.0,  100.0, 1.0, "scale", "scale"),
    ]:
        grp = chunk.Group(
            grp_name,
            grp_label,
            gizmo=gizmo,
            icon=icon,
            flags=chunk_core.ChunkFlags.GroupFlags.COLLAPSABLE | chunk_core.ChunkFlags.GroupFlags.LABELED,
        )
        if grp_name != "translate_grp":
            grp.set_state(chunk_core.ChunkFlags.State.COLLAPSED)
        for name, label in zip(axes, ("X", "Y", "Z")):
            s = chunk.Slider(
                name, label,
                min_value=min_v, max_value=max_v, default_value=default,
                flags=chunk.ChunkFlags.ParamFlags.LABELED,
            )
            grp.add_param(s)
        chunk_api.add_param(grp)

    # No gizmo= on this group, deliberately: the pivot is not a handle of its own. It says
    # where the transform handle sits and what it turns about, which is the `offset` on that
    # one handle -- reported through the gizmo_offset hook above, since it changes as the
    # user drags rather than being static config.
    pivot_grp = chunk.Group(
        "pivot_grp", "Pivot", icon="pivot",
        flags=chunk_core.ChunkFlags.GroupFlags.COLLAPSABLE | chunk_core.ChunkFlags.GroupFlags.LABELED,
    )
    pivot_grp.set_state(chunk_core.ChunkFlags.State.COLLAPSED)
    for name, label in zip(_PIVOT_PARAMS, ("X", "Y", "Z")):
        s = chunk.Slider(
            name, label,
            min_value=-100.0, max_value=100.0, default_value=0.0,
            flags=chunk.ChunkFlags.ParamFlags.LABELED,
            tooltip="The point rotation and scale turn about, in the prim's own space. "
                    "Moving it does not move the prim.",
        )
        # The default, spelled out because it matters here: firing at construction would
        # record a pivot before the chunk has restored its saved params, and compensate
        # translate against it.
        s.add_callback(_pivot_changed, send_on_create=False)
        pivot_grp.add_param(s)

    center_btn = chunk.Button(
        "center_pivot", "Center Pivot",
        tooltip="Put the pivot on the middle of the target's geometry, without moving it.",
    )
    center_btn.add_callback(_center_pivot)
    pivot_grp.add_param(center_btn)
    chunk_api.add_param(pivot_grp)

    aim_grp = chunk.Group(
        "aim_grp", "Aim", icon="camera",
        flags=chunk_core.ChunkFlags.GroupFlags.COLLAPSABLE | chunk_core.ChunkFlags.GroupFlags.LABELED,
    )
    aim_grp.set_state(chunk_core.ChunkFlags.State.COLLAPSED)
    aim_grp.add_param(chunk.LineEdit(
        "aim_at", "Aim At",
        # PRIM_PATHS, not PRIM_SELECTION: a prim it reads, never filled from the selection. In
        # usdview Prim Path takes the selection, and Aim At taking it too turned the prim to it.
        flags=chunk.ChunkFlags.ParamFlags.LABELED | chunk.ChunkFlags.ParamFlags.PRIM_PATHS,
        tooltip="A prim to keep the prim's -Z axis (the way lights and cameras face) pointed at. "
        "Sets Rotate on every cook; clear it to rotate by hand again.",
    ))
    aim_grp.add_param(chunk.Checkbox(
        "aim_at_point", "Aim At Point", default_value=False,
        tooltip="Point the prim's -Z axis at Point instead of the Aim At prim. Sets Rotate on "
        "every cook; uncheck it to rotate by hand again.",
    ))
    aim_grp.add_param(chunk.Vector(
        "aim_point", "Point",
        param=chunk.Slider(), length=3, suffixes="XYZ", default_value=(0.0, 0.0, 0.0),
        tooltip="The world-space point Aim At Point keeps the prim pointed at.",
    ))
    chunk_api.add_param(aim_grp)

    return chunk_api


def config():
    return chunk.DefaultConfig(
        # It bakes its keys itself, one matrix per frame in one cook (_keyed_samples).
        reads_keys=True,
        # No gizmos block: the handles are declared as gizmo= on the three groups in main().
        category=chunk.StandardCategory.TRANSFORM,
        icon="move",
        # Its xformOpOrder names every Transform below it on the prim (xform_op_order).
        cooks_when_wired_below=True,
        description="""
        Moves, rotates and scales prims around a pivot, and aims lights or cameras at a target.

        Transform chunk — applies translate, rotate (XYZ Euler, degrees), and
        scale xform ops to one or more existing prims.

        Parameters:
          - Prim Path: comma-separated prim paths or Houdini-style glob patterns
            (*, **, ?) to transform. Each matched prim must already exist
            (created by another chunk). An over is authored per prim in the
            chunk layer so the original prim definitions are untouched.
          - Translate (X/Y/Z): world-space translation in scene units (-1000–1000).
            Expanded by default.
          - Rotate (X/Y/Z): XYZ Euler rotation in degrees (-180–180). Collapsed
            by default.
          - Scale (X/Y/Z): per-axis scale (0.001–100, default 1.0). Collapsed
            by default.
          - Pivot (X/Y/Z): the point rotation and scale turn about, in the
            prim's own object space. Moving the pivot never moves the prim —
            translate absorbs the difference. All zero means no pivot, and the
            viewport goes on placing the handle on the geometry; set one and the
            handle moves there. "Center Pivot" snaps it to the middle of the
            target's bounds.
          - Aim: Aim At (a prim) or Aim At Point with Point (world space) turns
            Rotate on every cook so the prim's -Z axis, the way lights and cameras
            face, points at the target from the pivot, with the stage's up axis
            kept up. The point wins while checked. With several prims matched, the
            aim is worked out for the first.

        Each execution clears the chunk layer and re-authors all three ops,
        keeping authoring idempotent. AddTranslateOp / AddRotateXYZOp /
        AddScaleOp are used so the xformOpOrder is always consistent.
        """,
    )
