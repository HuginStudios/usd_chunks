"""Keys on any param: a chunk whose module does not read keys cooks at the current frame,
and keeps each frame it cooked as a time sample in its own layer.

A param keyed with chunk.set_key (or wired to a keyed one, `@Anim.zoom@`) animates its chunk
whatever the module, as Houdini evaluates a node with animated parameters:

- Live, the chunk cooks at the host's current frame, each keyed param reading its value
  there, and what it writes becomes a time sample at that frame, beside the samples of the
  frames it cooked before. A frame change (frame_changed, which a host calls from its
  timeline) cooks only a frame with no sample yet: one played before is already in the
  layer, and USD shows it. A frame whose keyed values are those of a frame already cooked
  -- after the last key, between two equal keys -- takes that frame's result without the
  module running.
- An attribute that comes out the same at every frame cooked is written once, without
  samples. One that differs keeps the sliders' value as its default, from one cook with the
  sliders' values: a solver measures keyed drive targets from the default pose.
- When the chunk cooks for anything but a frame -- a param, a key, a change above it -- its
  samples are dropped and it starts again from the current frame.
- An export (frame_range, around Scene.export and Scene.commit) cooks the frames of the
  stage's frame range that have no sample yet, so the file has them all.
- A chunk that bakes a frame range from what is above it -- a solver, an IK solve -- says
  which with a module hook, `baked_frames(node) -> (first, last)`. Before it cooks, the keyed
  chunks above it cook the frames of that range they have no sample of yet (fill_above).
- A host with no timeline -- a script's Scene -- cooks with the sliders' values until it
  exports.

A module that bakes its keys itself -- Transform, Pose Articulation, a solver -- declares
`reads_keys=True` in its config and is cooked as usual. While a frame is cooked here,
chunk.get_keys answers no keys, so a module that reads keys without declaring it sees one
frame, not a whole range per frame.

Not sampled: what a module writes outside its own layer, attributes that exist at only some
frames, and params a module sets while it cooks (Aim At turning Rotate) -- those keep the
values of the latest cook.
"""
from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from pxr import Sdf, Usd

logger = logging.getLogger(__name__)

#: id(param) -> its value at the frame being cooked; empty otherwise. Read by a param's
#: `value` (chunk_core), so wires to a keyed param read the frame's value too.
AT: dict[int, Any] = {}

_at_a_frame = False
#: The frame an export or a fill is cooking, standing in for the host's current frame; None
#: when live.
_forced_frame: float | None = None
#: The chunks that last cooked with keyed params: what a frame change cooks.
_keyed_chunks: weakref.WeakSet = weakref.WeakSet()
# Per chunk, weakly: a chunk gone (a scene closed) takes its entries with it, and a new one
# never inherits them.
#: chunk -> {frame: the keyed values it was cooked with}, for each frame its layer holds a
#: sample of. Emptied when it cooks for anything but a frame.
_cooked: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: chunk -> its layer as its last frame cook left it, samples and all: what the next frame's
#: samples are added to. A cook starts from an empty layer, so it is kept here.
_layers: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: chunk -> its layer cooked with the sliders' values: the defaults of what it samples.
_plain: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: chunk -> the frame values its last cook read, for the attributes its params drive, which
#: the framework authors again after the cook (driven_at_frame).
_live_values: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: ids of the chunks a frame change or an export is cooking: their samples still hold.
_frame_cooks: set[int] = set()


def baking() -> bool:
    """Whether a frame is being cooked here: chunk.get_keys then answers no keys."""
    return _at_a_frame


def keyed_params(node, get_keys: Callable, key_source: Callable) -> list:
    """(param, keys) for each of node's own params that is keyed, itself or through a wire."""
    out = []
    for _, param in node.iter_hierarchy():
        if param is node or getattr(param, "get_chunk", None) is None or param.get_chunk() is not node:
            continue
        if not hasattr(param, "raw_value"):
            continue
        try:
            keys = get_keys(key_source(param))
        except Exception:  # noqa: BLE001 -- a param with nowhere to keep keys has none
            continue
        if keys:
            out.append((param, keys))
    return out


def frame_cook(node) -> bool:
    """Whether node is cooking for a frame: its keyed values change though its inputs may not,
    so it is not skipped (chunk_cook)."""
    return id(node) in _frame_cooks


def current_frame(scene) -> float | None:
    """The frame to cook at: an export's, else the host's current frame, else None without a
    host that has a timeline."""
    if _forced_frame is not None:
        return _forced_frame
    if scene is None:
        return None
    try:
        return float(scene.get_current_frame())
    except (NotImplementedError, AttributeError, TypeError, ValueError):
        return None


def _forget(node) -> None:
    _cooked.pop(node, None)
    _layers.pop(node, None)
    _plain.pop(node, None)


def wrap(node, execute: Callable, cooking_into: Callable) -> Callable:
    """execute, or one that cooks node's keyed params at a frame (see the module doc).

    cooking_into(node) is the scratch layer a diff cook writes into, or None (chunk_cook's).
    """
    config = node.get_config()
    if config is None or getattr(config, "reads_keys", False) or _at_a_frame:
        return execute
    from usd_chunks import chunk  # noqa: PLC0415 -- chunk imports chunk_core, which imports this

    keyed = keyed_params(node, chunk.get_keys, chunk.key_source)
    _live_values.pop(node, None)
    if id(node) not in _frame_cooks:
        _forget(node)  # something changed: start again from this frame
    if not keyed:
        _keyed_chunks.discard(node)
        _forget(node)
        return execute
    _keyed_chunks.add(node)
    frame = current_frame(node.get_scene())
    if frame is None:
        _forget(node)
        return execute

    def at_frame(n):
        values = _live_values[n] = _frame_values(keyed, frame, chunk.key_value)
        layer = cooking_into(n) or n.get_edit_context()
        if layer is None:
            with _at_frame(values):
                execute(n)
            return
        cooked = _cooked.setdefault(n, {})
        before = _layers.get(n)
        same = next((f for f, v in cooked.items() if _same_values(v, values)), None)
        if before is not None and same is not None:
            # The values of a frame already cooked: its result, without running the module.
            layer.TransferContent(before)
            _copy_frame(layer, same, frame)
        else:
            plain = _plain.get(n)
            if before is not None and plain is None:
                # A second frame: samples from here on, over the sliders' values.
                _clear(layer)
                execute(n)
                plain = _plain[n] = Sdf.Layer.CreateAnonymous("key_bake_plain")
                plain.TransferContent(layer)
                _clear(layer)
            with _at_frame(values):
                execute(n)
            _add_frame(layer, before, frame, list(cooked), plain, _beneath(n))
        cooked[frame] = values
        kept = _layers[n] = Sdf.Layer.CreateAnonymous("key_bake")
        kept.TransferContent(layer)

    return at_frame


@contextmanager
def driven_at_frame(node):
    """Around authoring the attributes node's params drive, after its cook
    (reauthor_driven_attrs): the frame's values, so a keyed param drives its attribute with
    the frame's value, not the slider's."""
    values = _live_values.get(node)
    if not values:
        yield
        return
    with _at_frame(values):
        yield


def frame_changed(scene) -> None:
    """The host's timeline moved: cook each keyed chunk of scene that has no sample at the
    new frame yet. For a host to call from its timeline, as it scrubs or plays."""
    if _forced_frame is not None:
        return
    frame = current_frame(scene)
    if frame is not None:
        _cook_frame(scene, frame)


@contextmanager
def frame_range(scene):
    """Cook every frame of the stage's frame range that a keyed chunk has no sample of yet:
    for Scene.export and Scene.commit, which write the result out. The samples stay, so
    playing those frames afterwards cooks nothing."""
    stage = scene.get_stage()
    if _forced_frame is not None or stage is None or not stage.HasAuthoredTimeCodeRange():
        yield  # already open, or no frame range to write: the result as it is
        return
    chunks = [c for c in list(_keyed_chunks) if c.get_scene() is scene]
    _fill(_in_order(chunks), int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode()))
    yield


def fill_above(node) -> None:
    """Before node cooks: the keyed chunks above it cook the frames of the range node bakes
    (its module's baked_frames hook) they have no sample of yet. For chunk_cook."""
    hook = node._module_hook("baked_frames")
    if hook is None:
        return
    try:
        frames = hook(node)
    except Exception:  # noqa: BLE001 -- no range said: nothing filled, the cook goes on
        logger.debug("%s: baked_frames failed", node.name, exc_info=True)
        return
    if not frames:
        return
    from usd_chunks import chunk, chunk_scheduler  # noqa: PLC0415 -- see _cook_frame

    # Looked for here, not taken from those cooked so far: a chunk that makes its sliders as
    # it cooks (a reopened Pose Articulation) has no keyed params when it first cooks.
    scene = node.get_scene()
    me = node.get_dag_node()
    above = []
    for c in scene.get_chunks() if scene is not None else ():
        config = c.get_config()
        if c is node or config is None or getattr(config, "reads_keys", False):
            continue
        if me in chunk_scheduler.downstream_closure(c.get_dag_node())                 and keyed_params(c, chunk.get_keys, chunk.key_source):
            above.append(c)
    if above:
        _fill(_in_order(above), int(frames[0]), int(frames[1]))


def _in_order(chunks: list) -> list:
    """Upstream first, so a keyed chunk below another reads the other's frames."""
    from usd_chunks import chunk_scheduler  # noqa: PLC0415 -- see _cook_frame

    return sorted(chunks, key=lambda c: chunk_scheduler.get_depth(c.get_dag_node()))


def _fill(chunks: list, first: int, last: int) -> None:
    """Cook each of chunks at each frame first-last it has no sample of: each alone, nothing
    below it, which reads the frames it needs when it cooks."""
    global _forced_frame
    was = _forced_frame
    try:
        for frame in range(first, last + 1):
            for c in chunks:
                if float(frame) in _cooked.get(c, {}):
                    continue
                _forced_frame = float(frame)
                _frame_cooks.add(id(c))
                try:
                    c._cook()
                finally:
                    _frame_cooks.discard(id(c))
    finally:
        _forced_frame = was


def _cook_frame(scene, frame: float) -> None:
    from usd_chunks import chunk_cook  # noqa: PLC0415 -- chunk_cook imports this

    chunks = _in_order([c for c in list(_keyed_chunks)
                        if c.get_scene() is scene and frame not in _cooked.get(c, {})])
    if not chunks:
        return
    _frame_cooks.update(id(c) for c in chunks)
    try:
        with chunk_cook.batched_solve():
            for c in chunks:
                c.execute()
    finally:
        _frame_cooks.clear()


def _clear(layer: Sdf.Layer) -> None:
    kept = list(layer.subLayerPaths)
    with Sdf.ChangeBlock():
        layer.Clear()
        if kept:
            layer.subLayerPaths = kept


@contextmanager
def _at_frame(values: dict[int, Any]):
    global _at_a_frame
    AT.clear()
    AT.update(values)
    _at_a_frame = True
    try:
        yield
    finally:
        AT.clear()
        _at_a_frame = False


def _frame_values(keyed, frame, key_value) -> dict[int, Any]:
    values = {}
    for param, keys in keyed:
        value = key_value(keys, frame)
        values[id(param)] = value
        # A keyed vector's components read the frame's value too.
        children = getattr(param, "get_my_params", None)
        if children is not None:
            for i, child in enumerate(p for p in children() if hasattr(p, "raw_value")):
                try:
                    values[id(child)] = value[i]
                except (TypeError, IndexError):
                    break
    return values


def _same(a, b) -> bool:
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 -- values that do not compare are taken to differ
        return False


def _same_values(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)


def _attr_paths(layer: Sdf.Layer) -> list:
    paths = []
    layer.Traverse(Sdf.Path.absoluteRootPath,
                   lambda p: paths.append(p) if p.IsPropertyPath() else None)
    return [p for p in paths if layer.GetAttributeAtPath(p) is not None]


#: An attribute's value at a frame whose cook authored none: what the layers below say.
_UNAUTHORED = object()


def _add_frame(layer: Sdf.Layer, before: Sdf.Layer | None, frame: float, frames: list,
               plain: Sdf.Layer | None = None, beneath: Callable | None = None) -> None:
    """Add the samples the frames cooked before held (before) to layer, just cooked at frame:
    each attribute whose value differs between the frames gets one per frame, and the value
    plain holds as its default (none, where the sliders' cook authored none).

    A frame whose cook authored no value for it (a joint at rest, left to the layers below)
    gets the value beneath(path) reads under the chunk's layer."""
    if before is None or not frames:
        return
    with Sdf.ChangeBlock():
        for path in sorted(set(_attr_paths(layer)) | set(_attr_paths(before))):
            spec = layer.GetAttributeAtPath(path)
            old = before.GetAttributeAtPath(path)
            if spec is not None and spec.HasInfo("timeSamples"):
                continue  # sampled by the module itself
            now = _value(spec)
            if old is not None and old.HasInfo("timeSamples"):
                samples = dict(old.GetInfo("timeSamples"))
            else:
                was = _value(old)
                if was is now or (was is not _UNAUTHORED and now is not _UNAUTHORED and _same(was, now)):
                    continue  # the same at every frame: no samples
                samples = {f: was for f in frames}
            samples[frame] = now
            under = beneath(path) if beneath is not None else None
            if any(v is _UNAUTHORED for v in samples.values()):
                if under is None:
                    continue  # nothing below to sample: left as cooked
                samples = {t: under if v is _UNAUTHORED else v for t, v in samples.items()}
            if spec is None:
                Sdf.CreatePrimInLayer(layer, path.GetPrimPath())
                spec = Sdf.AttributeSpec(layer.GetPrimAtPath(path.GetPrimPath()), path.name, old.typeName)
            for time, value in samples.items():
                layer.SetTimeSample(path, time, value)
            if plain is not None:
                slider = _value(plain.GetAttributeAtPath(path))
                if slider is _UNAUTHORED:
                    spec.ClearDefaultValue()
                else:
                    spec.default = slider


def _value(spec):
    return spec.default if spec is not None and spec.HasInfo("default") else _UNAUTHORED


def _beneath(node) -> Callable:
    """path -> the default the layers weaker than node's hold for that attribute, or None."""
    scene = node.get_scene()
    stage = scene.get_stage() if scene is not None else None
    mine = node.get_edit_context()
    if stage is None or mine is None:
        return lambda path: None
    from usd_chunks import chunk_cook  # noqa: PLC0415 -- chunk_cook imports this

    # A diff cook's scratch layer stands in for the chunk's own. On a stage of the chunk's
    # inputs alone (a masked cook) its layer is not there, and all of the stage is below it.
    own = {mine.identifier, chunk_cook.real_layer(mine).identifier}
    order = [layer.identifier for layer in stage.GetLayerStack(includeSessionLayers=True)]
    at = next((i for i, name in enumerate(order) if name in own), None)
    below = set(order[at + 1:]) if at is not None else set(order) - own

    def read(path):
        attr = stage.GetAttributeAtPath(path)
        if not attr:
            return None
        for spec in attr.GetPropertyStack(Usd.TimeCode.Default()):
            if spec.layer.identifier in below and spec.HasInfo("default"):
                return spec.default
        return None

    return read


def _copy_frame(layer: Sdf.Layer, source: float, frame: float) -> None:
    """A sample at frame, of each sampled attribute's value at source."""
    with Sdf.ChangeBlock():
        for path in _attr_paths(layer):
            spec = layer.GetAttributeAtPath(path)
            if spec.HasInfo("timeSamples"):
                samples = spec.GetInfo("timeSamples")
                if source in samples:
                    layer.SetTimeSample(path, frame, samples[source])
