"""Pose an articulation: joint values in, transforms out.

An asset arrives in its rest pose, which is usually a configuration it is never actually
in. Everything downstream wants a different one: a solver wants an initial state to fall
from, Newton and MuJoCo read the pose at parse time and never look at the stage again, and
a training run wants a thousand randomised ones.

It reads the articulation out of UsdPhysics rather than out of a .urdf, so a robot arm is
only the obvious case. A drawer is a prismatic joint and a door is a revolute one -- the
same two kinds, so a kitchen opens exactly the way an elbow bends, and anything authored
with UsdPhysics joints is posable whether it came from URDF or was built by hand.

Two things are written per posed joint:

- the link transforms, because the robot has to actually move; and
- `drive:<axis>:physics:targetPosition`, because that is where the *intent* lives. The
  transforms say where the robot is; the drive target says where it is being asked to go,
  which is what an engine with actuators reads and what survives into Newton.
"""
from __future__ import annotations

import logging
import math
import re

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from usd_chunks import chunk
from usd_chunks.gizmo import runtime as chunk_gizmo
from usd_chunks import chunk_notice
from usd_chunks import chunk_registry
from usd_chunks import chunk_utils
from usd_chunks import sim_bake
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_stage import get_chunk_prim_path

logger = logging.getLogger(__name__)


def _rbd_solver():
    """The rbd_solver chunk, found by chunk name so it resolves wherever the two live.

    A bare `import rbd_solver` worked only while every chunk sat in one folder on sys.path,
    and `import chunks.dynamics.rbd_solver` only inside this repo.
    """
    mod = chunk_registry.ChunkRegistry().get_chunk_module("rbd_solver")
    if mod.module is None:
        mod._exec_module()
    return mod.module


#: Attributes on the chunk prim that are params of the chunk, not joints.
_NOT_A_JOINT = ("inputs:chunk", "inputs:prim_path", "inputs:write_targets", "inputs:max_force",
                "inputs:pose")

#: The group the joint sliders live in, so they can be collapsed out of the way.
_GROUP = "joints"
_GROUP_PREFIX = f"inputs:{_GROUP}:"


def _natural(name):
    """Sort key that reads digits as numbers, so roller2 comes before roller10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def _roots(node):
    """The articulation under the chunk's prim path, or an empty list.

    On the stage the cook runs on (node.get_stage()), which holds the layer it writes into.
    """
    stage = node.get_stage()
    param = node.get_param("prim_path")
    path = (param.value if param else "") or ""
    if stage is None or not path:
        return None, []
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return stage, []
    roots = _rbd_solver().read_articulations(prim, keep_colliderless=True)
    # Kept for gizmo_offset, which is asked once per joint every time a slider moves: reading
    # the articulation for each of them made one slider tick cost eighty full parses.
    node._links = {link.name: link for link in _posable(roots)}
    return stage, roots


def _posable(roots):
    """Every link whose joint is a degree of freedom, parents before children.

    Order matters: posing a shoulder moves the elbow with it, so the shoulder has to be
    applied while the elbow still knows where it is relative to it.
    """
    found = []

    def walk(link):
        for child in link.children:
            joint = getattr(child, "joint", None)
            if joint is not None and joint.kind in ("revolute", "prismatic"):
                found.append(child)
            walk(child)

    for root in roots:
        walk(root)
    return found


def _saved_values(node):
    """Slider values recovered from the chunk's own prim.

    The sliders are created at runtime, so they do not exist yet when the loader restores
    param values -- but the values were written to USD all the same, as inputs:<joint> on
    the chunk prim. Reading them back from there is what lets a pose survive a save without
    keeping a second copy of the same numbers in a text param, which was only ever able to
    disagree with the first.
    """
    scene = node.get_scene()
    stage = scene.get_stage() if scene else None
    if stage is None:
        return {}
    # A chunk exists as a Python object before it exists as a prim, and this runs from a
    # notice callback -- so it can be asked for its prim path before there is one. Raising
    # here does not surface as an error message, it surfaces as a node the UI cannot build
    # a body for, which is a much worse way to find out.
    try:
        path = get_chunk_prim_path(node)
    except Exception:
        return {}
    if not path:
        return {}
    prim = stage.GetPrimAtPath(Sdf.Path(path))
    if not prim or not prim.IsValid():
        return {}
    values = {}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        value = attr.Get()
        if not isinstance(value, float):
            continue
        if name.startswith(_GROUP_PREFIX):
            values[name[len(_GROUP_PREFIX):]] = float(value)
        elif name.startswith("inputs:") and name not in _NOT_A_JOINT:
            # Saved before the sliders were grouped; the group's own value wins if both exist.
            values.setdefault(name[len("inputs:"):], float(value))
    return values


def _lofted(node):
    """The per-joint params: everything in the Joints group."""
    group = node.get_param(_GROUP)
    return list(group.get_my_params()) if group is not None else []


def _sync_joints(node):
    """Rebuild one slider per joint so the params match the articulation on the stage.

    Runs on load as well as on edit. The joint list is recovered from USD, its limits with
    it, so the sliders cannot drift out of step with the robot they pose.
    """
    _, roots = _roots(node)
    links = _posable(roots)
    wanted = {}
    for link in links:
        joint = link.joint
        lower, upper = joint.lower, joint.upper
        # A continuous joint (a conveyor roller) authors -inf/inf, which is no slider
        # range at all; treat it as unlimited and fall back to the default span.
        if lower is not None and not math.isfinite(lower):
            lower = None
        if upper is not None and not math.isfinite(upper):
            upper = None
        if joint.kind == "revolute":
            # USD authors rotational limits in degrees, and read_articulations converts
            # them to radians for MuJoCo. The slider is in degrees, which is what anyone
            # posing a robot by hand wants to type.
            lower = math.degrees(lower) if lower is not None else -180.0
            upper = math.degrees(upper) if upper is not None else 180.0
        else:
            lower = -1.0 if lower is None else lower
            upper = 1.0 if upper is None else upper
        wanted[link.name] = (joint.kind, float(lower), float(upper))

    group = node.get_param(_GROUP)
    have = {p.name: p for p in _lofted(node)}
    for name, param in have.items():
        if name not in wanted:
            group.remove_param_or_group(param)

    pose = _saved_values(node)
    flags = ChunkFlags.ParamFlags.LABELED
    for name in sorted(wanted, key=_natural):
        if name in have:
            continue
        kind, lower, upper = wanted[name]
        value = pose.get(name, 0.0)
        unit = "degrees" if kind == "revolute" else "stage units"
        group.add_param(chunk.Slider(
            name, name, default_value=min(max(value, lower), upper),
            min_value=lower, max_value=upper, flags=flags,
            tooltip=f"{kind} joint, {lower:g} to {upper:g} {unit}.",
        ))
    _author_gizmos(node, [name for name in have if name not in wanted])


def _author_gizmos(node, removed):
    """Author the per-joint handles on the chunk prim.

    Here rather than by the framework: author_gizmos runs when the chunk prim is created,
    before any joint has been named, and nothing re-runs it for a param that arrives later.
    """
    stage = node.get_stage()
    if stage is None:
        return
    try:
        prim = stage.GetPrimAtPath(get_chunk_prim_path(node))
    except Exception:
        return
    if not prim or not prim.IsValid():
        return
    home = chunk_utils.get_bookkeeping_layer(stage, node)
    with Usd.EditContext(stage, home) if home else Usd.EditContext(stage, stage.GetSessionLayer()):
        # A handle for a joint that no longer exists would keep drawing, driving an
        # attribute that is gone.
        for prop in prim.GetProperties():
            pname = prop.GetName()
            if pname.startswith(chunk_gizmo.GIZMO_PREFIX):
                if pname[len(chunk_gizmo.GIZMO_PREFIX):].split(":")[0] in removed:
                    prim.RemoveProperty(pname)
        chunk_gizmo.author_gizmos(stage, prim, node)


def _links_of(node) -> dict:
    """The posable links by name, as _roots last read them."""
    links = getattr(node, "_links", None)
    if links is None:
        _roots(node)
        links = getattr(node, "_links", {})
    return links


def gizmos(node):
    """One handle per joint, hanging off the joint's own link.

    Not off the articulation root: an offset from the root had to be read from a pose, and
    the one this chunk sees is its own -- a solve or a bake downstream moves the arm,
    a keyed joint moves it frame by frame, and the handles floated where the arm was not.
    On its link, the handle goes wherever the link is drawn, at whatever frame.
    """
    links = _links_of(node)
    out = []
    for param in _lofted(node):
        link = links.get(param.name)
        if link is None or link.joint is None:
            continue
        out.append(chunk.Gizmo(param.name, type="cube", label=param.label or param.name,
                               anchor=str(link.prim.GetPath()), driver=(f"{_GROUP}.{param.name}",)))
    return out


def gizmo_offset(node, gizmo):
    """Put each joint's handle on the joint itself: the joint's pivot, in its link's space
    (the handle's anchor, see gizmos). Fixed, so it holds however the link is posed."""
    link = _links_of(node).get(gizmo)
    if link is None or link.joint is None:
        return None
    return tuple(float(v) for v in link.joint.pos)


def _harvest(node):
    """The angle each slider is asking for."""
    return {p.name: float(p.value or 0.0) for p in _lofted(node)}


def _outermost(prims):
    """The prims to actually move: those with no ancestor in the same set.

    A link whose ancestor is also being moved inherits that move through the hierarchy, so
    moving it as well applies the rotation to it twice. A link with no moved ancestor gets
    nothing for free and has to be moved itself.

    Not the narrower "is this a direct child of the articulation root", which is true of
    everything urdf_import authors, because it deliberately authors moving links flat. It
    is not true of a scene: a room full of appliances puts each one under its own Xform, so
    every posable link is a grandchild of the root.
    """
    paths = {prim.GetPath() for prim in prims}
    keep = []
    for prim in prims:
        path = prim.GetPath().GetParentPath()
        while not path.IsAbsoluteRootPath():
            if path in paths:
                break
            path = path.GetParentPath()
        else:
            keep.append(prim)
    return keep


def _descendants(link):
    out = [link]
    for child in getattr(link, "children", []):
        out.extend(_descendants(child))
    return out


def _upstream_of(node, prim, time=Usd.TimeCode.Default()):
    """The composed local transform from everything the graph places before this chunk's
    own op on `prim` -- deliberately NOT GetLocalTransformation(), which reads EVERYTHING
    currently on the prim, including a chunk wired DOWNSTREAM of this one (an RBD Solver
    bake, say) if that chunk's layer currently outranks this one's, which it legitimately
    does, being closer to the view.

    GetLocalTransformation() is not the rest pose. Once something downstream also writes to
    the same prim, that read is contaminated: a downstream bake would be folded in as if it
    were part of the rest pose, and stay folded in even after this chunk's own next re-cook
    discards its own stale contribution, compounding with every further pose change.

    Reads only the ops chunk_gizmo.xform_op_order places before this chunk's own -- the
    same graph-derived order every other transform-authoring chunk in this codebase already
    uses to decide who's upstream of whom, applied here to ourselves instead of a caller.
    """
    my_op = chunk_utils.xform_op_name(node)
    order = chunk_gizmo.xform_op_order(node, prim, my_op)
    try:
        my_index = order.index(my_op)
    except ValueError:
        my_index = len(order)
    matrix = Gf.Matrix4d(1.0)
    for op_name in order[:my_index]:
        attr = prim.GetAttribute(op_name)
        if not attr or not attr.IsValid():
            continue
        matrix = UsdGeom.XformOp(attr).GetOpTransform(time) * matrix
    return matrix


def _upstream_ops(node, prim):
    """The op attributes the graph places before this chunk's own on `prim`."""
    my_op = chunk_utils.xform_op_name(node)
    order = chunk_gizmo.xform_op_order(node, prim, my_op)
    upto = order.index(my_op) if my_op in order else len(order)
    return [attr for name in order[:upto] if (attr := prim.GetAttribute(name)) and attr.IsValid()]


def upstream_is_animated(roots, node) -> bool:
    """Whether anything upstream of this chunk moves a link over time -- a Pose Articulation
    with keyed joints. A chunk baking frames then reads the rest pose per frame
    (rest_locals with a time), not once."""
    for link in _posable(roots):
        for prim in _outermost([d.prim for d in _descendants(link)]):
            if any(attr.GetNumTimeSamples() > 0 for attr in _upstream_ops(node, prim)):
                return True
    return False


def _set_local(prim, matrix, upstream, node):
    """Author this chunk's SHARE of the local transform, not the absolute placement.

    `matrix` is where the prim's local transform needs to end up; `upstream` is what the
    ops before this chunk's own already contribute (see _upstream_of). Writing `matrix`
    itself as this chunk's own op applies upstream's contribution a second time the moment
    it composes rather than replaces it (see chunk_gizmo.xform_op_order's docstring).
    Dividing upstream back out, and owning a uniquely named op via
    chunk_utils.xform_op_name rather than a shared "xformOp:transform", is what lets a
    downstream chunk (an RBD Solver bake) coexist with this one instead of silently
    excluding it from the order or being excluded by it.
    """
    my_op = chunk_utils.xform_op_name(node)
    xform = UsdGeom.Xformable(prim)
    order = chunk_gizmo.xform_op_order(node, prim, my_op)
    xform.GetXformOpOrderAttr().Set(order)

    attr = prim.GetAttribute(my_op)
    if not attr or not attr.IsValid():
        attr = prim.CreateAttribute(my_op, Sdf.ValueTypeNames.Matrix4d, custom=False)
    attr.Set(matrix * upstream.GetInverse())


def _write_target(joint_prim, kind, value):
    """The pose as drive intent, not just as geometry."""
    axis = "angular" if kind == "revolute" else "linear"
    drive = UsdPhysics.DriveAPI.Apply(joint_prim, axis)
    drive.CreateTargetPositionAttr(float(value))


def write_joint_state(joint_prim, axis: str) -> None:
    """The joint's start state, from its drive target: posed where the target is, at rest.

    PhysX starts an articulation's joints at 0 unless PhysicsJointStateAPI says otherwise --
    it does not read the angle off the link poses -- so an arm posed anywhere but its rest
    snaps to rest on the first step and swings back to its targets. The state mirrors the
    composed target, default and time samples, in the drive's units: degrees, or stage units
    for a prismatic joint. PhysxSchema is Omniverse's, not OpenUSD's, so the schema is
    applied by name.

    Args:
        joint_prim: The joint, with a drive target on `axis`.
        axis: "angular" or "linear".
    """
    target = joint_prim.GetAttribute(f"drive:{axis}:physics:targetPosition")
    if not target or not (target.HasAuthoredValue() or target.GetNumTimeSamples()):
        return
    default, samples = _target_values(target)
    joint_prim.AddAppliedSchema(f"PhysicsJointStateAPI:{axis}")
    position = joint_prim.CreateAttribute(f"state:{axis}:physics:position", Sdf.ValueTypeNames.Float)
    joint_prim.CreateAttribute(f"state:{axis}:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)
    if samples:
        sim_bake.write_samples(position, samples, default=float(default or 0.0))
    else:
        position.Set(float(default or 0.0))


def _target_values(target):
    """(default, [(time, value), ...]) of a drive target, as the cook writing it left it.

    Read from the edit target's layer when it has the target: a chunk's layer joins the
    stage's composition only after its first cook, so reading the composed attribute in that
    cook gave what was upstream (the import's 0), and the joint started at rest. Composed
    otherwise, for a target written upstream.
    """
    stage = target.GetStage()
    edit = stage.GetEditTarget()
    layer = edit.GetLayer()
    spec_path = edit.MapToSpecPath(target.GetPath())
    spec = layer.GetAttributeAtPath(spec_path) if layer else None
    if spec is not None and (spec.HasDefaultValue() or layer.GetNumTimeSamplesForPath(spec_path)):
        times = layer.ListTimeSamplesForPath(spec_path)
        samples = [(t, float(layer.QueryTimeSample(spec_path, t))) for t in times]
        default = spec.default if spec.HasDefaultValue() else target.Get(Usd.TimeCode.Default())
        return default, samples
    times = target.GetTimeSamples()
    return target.Get(Usd.TimeCode.Default()), [(t, float(target.Get(t))) for t in times]


def _write_joint_states(roots):
    """write_joint_state for every joint this chunk poses."""
    for link in _posable(roots):
        prim = _joint_prim(link)
        if prim is not None:
            write_joint_state(prim, "angular" if link.joint.kind == "revolute" else "linear")


def _write_max_force(roots, force):
    """How hard each joint's motor may push to reach its target -- a gripper's squeeze.

    Written beside the targets, for the joints this chunk targets. A chunk downstream that
    drives some of them itself writes its own over this; a joint it leaves alone keeps this
    one.
    """
    for link in _posable(roots):
        prim = _joint_prim(link)
        if prim is not None:
            axis = "angular" if link.joint.kind == "revolute" else "linear"
            UsdPhysics.DriveAPI.Apply(prim, axis).CreateMaxForceAttr(force)


def _joint_prim(link):
    """A link's own joint prim -- the import authors it as a child of the child body."""
    for child in link.prim.GetChildren():
        if "Joint" in str(child.GetTypeName()):
            # Not a world anchor (URDF Import's Fixed Base): no body0, nothing to pose.
            rel = child.GetRelationship("physics:body0")
            if rel and rel.GetTargets():
                return child
    return None


def rest_locals(roots, node, time=Usd.TimeCode.Default()):
    """Each movable prim's local transform from everything upstream of this chunk.

    Read once and kept unchanged: it is the rest pose posed_locals starts from, and what
    _set_local later divides back out, so it has to reflect what's genuinely upstream of
    this chunk, not a working value. A solver downstream reads it once and solves against it; at
    `time` when what is upstream is keyed (upstream_is_animated).
    """
    upstream = {}
    for link in _posable(roots):
        for reachable in _outermost([d.prim for d in _descendants(link)]):
            if reachable not in upstream:
                upstream[reachable] = _upstream_of(node, reachable, time)
    return upstream


def rest_locals_reader(roots, node):
    """rest_locals for many times: a function of the time giving what rest_locals gives then.

    For a chunk baking a frame range over a keyed upstream (an IK solve over a keyed jaw). Which
    ops are upstream of this chunk's own (chunk_gizmo.xform_op_order) does not change with
    the time, and finding them is most of what rest_locals costs: found once here, only
    their values are read at each time.
    """
    prims = {}
    for link in _posable(roots):
        for reachable in _outermost([d.prim for d in _descendants(link)]):
            prims.setdefault(reachable, None)
    ops = {prim: [UsdGeom.XformOp(attr) for attr in _upstream_ops(node, prim)] for prim in prims}

    def at(time=Usd.TimeCode.Default()):
        upstream = {}
        for prim, prim_ops in ops.items():
            matrix = Gf.Matrix4d(1.0)
            for op in prim_ops:
                matrix = op.GetOpTransform(time) * matrix
            upstream[prim] = matrix
        return upstream

    return at


def posed_locals(roots, values, upstream):
    """Pose the articulation in memory: (local transform per prim, prims moved, frames).

    Pure Gf, no stage access, so a solver can call it once per iteration. `frames` maps each
    posed link to the (axis, pivot) its joint turned about, in the links' parent space --
    the columns of the Jacobian an IK solve wants.
    """
    local = dict(upstream)
    touched = set()
    frames = {}
    for link in _posable(roots):
        value = values.get(link.name)
        # Not finite is a real case, not a defensive flourish: an asset whose joint limits
        # are nan produces a nan angle, and a nan reaches a quaternion and then every
        # transform downstream without ever raising -- the same way an uninitialised
        # Gf.Rotation did.
        if value is None or not math.isfinite(value):
            continue
        joint = link.joint

        here = local.get(link.prim)
        if here is None:
            continue
        # The joint's axis and position are expressed in the child body's own frame, so the
        # child's transform is what takes them into the space the links are posed in.
        axis = here.TransformDir(Gf.Vec3d(*joint.axis))
        if axis.GetLength() < 1e-9:
            continue
        axis = axis.GetNormalized()
        pivot = here.Transform(Gf.Vec3d(*joint.pos))
        frames[link] = (axis, pivot)
        if abs(value) < 1e-12:
            continue

        if joint.kind == "revolute":
            step = (Gf.Matrix4d().SetTranslate(-pivot)
                    * Gf.Matrix4d().SetRotate(Gf.Rotation(axis, value))
                    * Gf.Matrix4d().SetTranslate(pivot))
        else:
            step = Gf.Matrix4d().SetTranslate(axis * value)

        for moved in _outermost([d.prim for d in _descendants(link)]):
            if moved not in local:
                continue
            local[moved] = local[moved] * step
            touched.add(moved)
    return local, touched, frames


def apply_pose(stage, roots, values, root_path, node, write_targets=True):
    """Move every posed joint, and everything hanging off it.

    Links are authored FLAT, so a rotation does not propagate down the hierarchy the way it
    would in a nested rig -- the elbow is the shoulder's sibling, not its child. Every
    descendant therefore has to be moved explicitly, which is the price of the flat
    authoring that keeps the mechanism from coming apart under the solver.

    Every transform is read ONCE, accumulated in memory, and written at the end. Reading
    each link back off the stage as the walk proceeds looks equivalent and is not: what a
    chunk authors is only visible to a read if its layer happens to win, and this one is
    overriding transforms authored upstream. Where it loses, every joint reads the rest
    pose, silently discards what the joint before it did, and the arm ends up holding only
    the last rotation -- which looks like a posing bug and is a composition one.
    """
    upstream = rest_locals(roots, node)
    local, touched, frames = posed_locals(roots, values, upstream)

    posed = 0
    for link in _posable(roots):
        value = values.get(link.name)
        if link not in frames or abs(value) < 1e-12:
            continue
        if write_targets and (prim := _joint_prim(link)) is not None:
            _write_target(prim, link.joint.kind, value)
        posed += 1

    # Every link a joint can move, posed or not (an unposed one gets the identity): a link
    # written only while its joint is off zero came and went with the joint, and a diff cook
    # can only apply that by adding and removing its specs -- a resync of the link, and of its
    # prototype if it is instanced, where a value set in place is not. In path order: a set
    # comes out in another order each cook, and reordering prims is the same resync.
    del touched
    for prim in sorted(local, key=lambda p: p.GetPath()):
        _set_local(prim, local[prim], upstream[prim], node)
    return posed


def _keyed(node) -> dict:
    """Each keyed slider's keys, by joint: {name: [(frame, value), ...]}. Empty when none is.
    A slider wired to another param has that param's keys (chunk.key_source)."""
    keyed = {}
    for param in _lofted(node):
        keys = chunk.get_keys(chunk.key_source(param))
        if keys:
            keyed[param.name] = [(float(f), float(v)) for f, v in keys]
    return keyed


def apply_keyed_pose(stage, roots, values, keyed, node, write_targets=True):
    """The pose at every frame from the first key to the last, as time samples: the link
    transforms and the drive targets. The sliders' plain pose (apply_pose) stays the default.

    A whole range in one cook: nothing here is read per
    frame. The RBD Solver downstream follows the targets frame by frame -- a gripper keyed to
    close at frame 40 closes there, under its motor.
    """
    first = int(math.floor(min(keys[0][0] for keys in keyed.values())))
    last = int(math.ceil(max(keys[-1][0] for keys in keyed.values())))
    upstream = rest_locals(roots, node)
    my_op = chunk_utils.xform_op_name(node)
    transforms, targets = {}, {}
    posable = [link for link in _posable(roots)]
    for frame in range(first, last + 1):
        at = dict(values)
        at.update({name: chunk.key_value(keys, frame) for name, keys in keyed.items()})
        local, _, frames = posed_locals(roots, at, upstream)
        for prim, matrix in local.items():
            transforms.setdefault(prim, []).append((frame, matrix * upstream[prim].GetInverse()))
        for link in posable:
            if link in frames and link.name in keyed:
                targets.setdefault(link, []).append((frame, at[link.name]))
    for prim, samples in transforms.items():
        attr = prim.GetAttribute(my_op)
        if attr and attr.IsValid():
            sim_bake.write_samples(attr, samples)
    if write_targets:
        for link, samples in targets.items():
            prim = _joint_prim(link)
            if prim is None:
                continue
            axis = "angular" if link.joint.kind == "revolute" else "linear"
            attr = UsdPhysics.DriveAPI.Apply(prim, axis).CreateTargetPositionAttr()
            # The slider's value is the default, as for an unkeyed joint: the links' default
            # pose, which a solver measures the keyed targets from.
            sim_bake.write_samples(attr, samples, default=float(values.get(link.name, 0.0)))
    return last - first + 1


def execute(node):
    # Guarded so a cook cannot start a second one. A value change already cooks the chunk,
    # so calling execute() from the callback below as well made one slider move cook twice
    # -- and in the UI a cook is a full view recook, so the whole upstream chain paid it.
    if id(node) in _BUSY:
        return
    _BUSY.add(id(node))
    try:
        _execute(node)
    finally:
        _BUSY.discard(id(node))


def _execute(node):
    stage, roots = _roots(node)
    if stage is None or not roots:
        return

    # Re-loft here rather than relying on CHUNK_LOADED having fired. The sliders are created
    # at runtime, so a chunk that arrives without them poses nothing and says nothing -- the
    # asset simply opens in its rest pose. Depending on load-notice ordering to avoid that
    # is depending on something this chunk cannot see; asking whether the sliders are there
    # is something it can.
    if _posable(roots) and not _lofted(node):
        _sync_joints(node)

    values = _harvest(node)
    if not values:
        return

    param = node.get_param("prim_path")
    root_path = Sdf.Path((param.value if param else "") or "/")
    targets = node.get_param("write_targets")
    layer = node.get_edit_context()

    # The framework clears this layer before a cook, which is what keeps a pose absolute
    # rather than cumulative. apply_pose reads the composed transform, which would
    # otherwise include whatever this layer wrote last cook -- each execute would rotate
    # again from where the last one stopped, and a slider dragged twice would put the joint
    # somewhere neither value asked for. A wedge sweeping the same slider compounds it once
    # per variant.

    write = bool(targets.value) if targets else True
    keyed = _keyed(node)
    with Usd.EditContext(stage, chunk_utils.edit_target(stage, layer)):
        posed = apply_pose(stage, roots, values, root_path, node, write_targets=write)
        if keyed:
            # Keyed sliders (chunk.set_key): the pose across their range, on top.
            apply_keyed_pose(stage, roots, values, keyed, node, write_targets=write)
        force = node.get_param("max_force")
        if write and force is not None and force.value > 0.0:
            _write_max_force(roots, float(force.value))
        if write:
            _write_joint_states(roots)
    # Only when the shape of the work changes, not once per cook. A slider drag cooks this
    # chunk several times a second, and even at debug level each log call is free in a
    # terminal but not in a panel that captures stdout into a widget -- there it is a
    # repaint per line, which is felt as the slider being laggy rather than as the chunk
    # being chatty.
    last = getattr(node, "_pose_reported", None)
    now = (posed, str(root_path))
    if now != last:
        node._pose_reported = now
        logger.debug("posed %d joint(s) under %s", posed, root_path)


#: Nodes currently inside execute(), by id, so a cook cannot re-enter itself.
_BUSY = set()


def _param_changed(owner, notice, _sender):
    """Re-loft the sliders when the target changes. Cooking is the framework's job.

    Calling execute() here as well is the obvious thing to write and it is a second cook
    of the whole chain: a value change already cooks the chunk.
    """
    if id(owner) in _BUSY:
        return
    changed = getattr(notice, "data", None)
    if changed is not None and getattr(changed, "name", None) == "prim_path":
        _sync_joints(owner)


def _chunk_loaded(owner, _notice, _sender):
    # Neither the sliders nor their values survive a load on their own: the sliders are
    # created at runtime, and the loader restores values before they exist. The joints come
    # back from the stage and the angles from the chunk prim's own inputs: attributes.
    node = owner
    _sync_joints(node)
    execute(node)


def main():
    chunk_api = chunk.Chunk("Pose Articulation")
    chunk_api.add_params([
        chunk.LineEdit(
            "prim_path", "Articulation",
            flags=ChunkFlags.ParamFlags.LABELED | ChunkFlags.ParamFlags.PRIM_SELECTION,
            tooltip="The articulation root -- a robot, a cabinet, anything carrying "
                    "UsdPhysics joints. One slider is lofted per revolute or prismatic "
                    "joint found beneath it.",
        ),
        chunk.Checkbox(
            "write_targets", "Write Drive Targets", default_value=True,
            flags=ChunkFlags.ParamFlags.LABELED,
            tooltip="Also author drive:<axis>:physics:targetPosition on each joint. The "
                    "transforms say where the robot is; this says where it is being asked "
                    "to go, which is what an engine with actuators reads.",
        ),
        chunk.Slider(
            "max_force", "Max Force", min_value=0.0, max_value=50.0, default_value=0.0,
            flags=ChunkFlags.ParamFlags.LABELED,
            tooltip="The most each joint's motor may push to reach its target, in N m for a "
                    "turning joint (N for a sliding one): "
                    "drive:<axis>:physics:maxForce. How hard a gripper squeezes -- too "
                    "much and the object squirts out, too little and it slips. 0 leaves it "
                    "unlimited. Needs Write Drive Targets.",
        ),
        chunk.Group(
            _GROUP, "Joints",
            flags=ChunkFlags.GroupFlags.COLLAPSABLE | ChunkFlags.GroupFlags.LABELED,
        ),
    ])
    chunk_api.add_callback(_param_changed,
                           notice_alias=chunk_notice.ChunkNoticeAlias.PARAM_CHANGED)
    chunk_api.add_callback(_chunk_loaded,
                           notice_alias=chunk_notice.ChunkNoticeAlias.CHUNK_LOADED)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        # It bakes its keyed joints itself, in one cook.
        reads_keys=True,
        category=chunk.StandardCategory.RIGS,
        icon="bone",
        description="""
        Poses a robot arm or any jointed asset (drawers, doors): one slider per joint.

        Each slider is named after the link its joint moves (the child link), not the
        joint: a URDF's `elbow` joint that moves `forearm_link` is the slider
        `forearm_link`, in degrees, or stage units for a sliding joint. The sliders appear
        once the chunk has read the articulation, so `usdchunks show` can't list them; from
        a script they are set like any param, at create or with `scene.set`:
        `pose_articulation(robot, prim_path="/World/robot", forearm_link=-45.0)`. A wrong
        name raises and lists the sliders there are.

        Poses an articulation: one slider per joint, read out of UsdPhysics rather than out
        of a .urdf, so a robot arm is only the obvious case. A drawer is a prismatic joint
        and a door is a revolute one, so a kitchen opens the same way an elbow bends.

        An asset arrives in its rest pose, which is a configuration it is mostly never in.
        An initial pose is what a solver falls from, what Newton and MuJoCo read at parse
        time and never revisit, and -- driven by a Wedge -- what turns one robot into the
        thousand randomised starting states a training run wants.

        Writes the link transforms and drive:<axis>:physics:targetPosition. The transforms
        are where the robot is; the target is where it is being asked to go, which is the
        half an engine with actuators reads.

        Links are authored flat rather than nested, so a rotation cannot propagate down a
        hierarchy: every descendant of a posed joint is moved explicitly.

        Wire it DOWNSTREAM of whatever authored the rest pose. Posing is an override, and an
        override only wins if its layer does: chunk layers are ranked by exec position, so
        an unwired pose chunk authors correct transforms into a weaker layer and they are
        composed away without a word.
        """,
    )
