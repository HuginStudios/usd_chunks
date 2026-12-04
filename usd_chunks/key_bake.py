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
  samples.
- When the chunk cooks for anything but a frame -- a param, a key, a change above it -- its
  samples are dropped and it starts again from the current frame.
- An export (frame_range, around Scene.export and Scene.commit) cooks the frames of the
  stage's frame range that have no sample yet, so the file has them all.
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

from pxr import Sdf

logger = logging.getLogger(__name__)

#: id(param) -> its value at the frame being cooked; empty otherwise. Read by a param's
#: `value` (chunk_core), so wires to a keyed param read the frame's value too.
AT: dict[int, Any] = {}

_at_a_frame = False
#: The frame an export is cooking, standing in for the host's current frame; None when live.
_export_frame: float | None = None
#: The chunks that last cooked with keyed params: what a frame change cooks.
_keyed_chunks: weakref.WeakSet = weakref.WeakSet()
#: id(chunk) -> {frame: the keyed values it was cooked with}, for each frame its layer holds
#: a sample of. Emptied when it cooks for anything but a frame.
_cooked: dict[int, dict[float, dict[int, Any]]] = {}
#: id(chunk) -> its layer as its last frame cook left it, samples and all: what the next
#: frame's samples are added to. A cook starts from an empty layer, so it is kept here.
_layers: dict[int, Sdf.Layer] = {}
#: id(chunk) -> the frame values its last cook read, for the attributes its params drive,
#: which the framework authors again after the cook (driven_at_frame).
_live_values: dict[int, dict[int, Any]] = {}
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


def current_frame(scene) -> float | None:
    """The frame to cook at: an export's, else the host's current frame, else None without a
    host that has a timeline."""
    if _export_frame is not None:
        return _export_frame
    if scene is None:
        return None
    try:
        return float(scene.get_current_frame())
    except (NotImplementedError, AttributeError, TypeError, ValueError):
        return None


def _forget(node) -> None:
    _cooked.pop(id(node), None)
    _layers.pop(id(node), None)


def wrap(node, execute: Callable, cooking_into: Callable) -> Callable:
    """execute, or one that cooks node's keyed params at a frame (see the module doc).

    cooking_into(node) is the scratch layer a diff cook writes into, or None (chunk_cook's).
    """
    config = node.get_config()
    if config is None or getattr(config, "reads_keys", False) or _at_a_frame:
        return execute
    from usd_chunks import chunk  # noqa: PLC0415 -- chunk imports chunk_core, which imports this

    keyed = keyed_params(node, chunk.get_keys, chunk.key_source)
    _live_values.pop(id(node), None)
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
        values = _live_values[id(n)] = _frame_values(keyed, frame, chunk.key_value)
        layer = cooking_into(n) or n.get_edit_context()
        if layer is None:
            with _at_frame(values):
                execute(n)
            return
        cooked = _cooked.setdefault(id(n), {})
        before = _layers.get(id(n))
        same = next((f for f, v in cooked.items() if _same_values(v, values)), None)
        if before is not None and same is not None:
            # The values of a frame already cooked: its result, without running the module.
            layer.TransferContent(before)
            _copy_frame(layer, same, frame)
        else:
            with _at_frame(values):
                execute(n)
            _add_frame(layer, before, frame, list(cooked))
        cooked[frame] = values
        kept = _layers[id(n)] = Sdf.Layer.CreateAnonymous("key_bake")
        kept.TransferContent(layer)

    return at_frame


@contextmanager
def driven_at_frame(node):
    """Around authoring the attributes node's params drive, after its cook
    (reauthor_driven_attrs): the frame's values, so a keyed param drives its attribute with
    the frame's value, not the slider's."""
    values = _live_values.get(id(node))
    if not values:
        yield
        return
    with _at_frame(values):
        yield


def frame_changed(scene) -> None:
    """The host's timeline moved: cook each keyed chunk of scene that has no sample at the
    new frame yet. For a host to call from its timeline, as it scrubs or plays."""
    if _export_frame is not None:
        return
    frame = current_frame(scene)
    if frame is not None:
        _cook_frame(scene, frame)


@contextmanager
def frame_range(scene):
    """Cook every frame of the stage's frame range that a keyed chunk has no sample of yet:
    for Scene.export and Scene.commit, which write the result out. The samples stay, so
    playing those frames afterwards cooks nothing."""
    global _export_frame
    stage = scene.get_stage()
    if _export_frame is not None or stage is None or not stage.HasAuthoredTimeCodeRange():
        yield  # already open, or no frame range to write: the result as it is
        return
    try:
        for frame in range(int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode()) + 1):
            _export_frame = float(frame)
            _cook_frame(scene, float(frame))
    finally:
        _export_frame = None
    yield


def _cook_frame(scene, frame: float) -> None:
    from usd_chunks import chunk_cook  # noqa: PLC0415 -- chunk_cook imports this

    chunks = [c for c in list(_keyed_chunks)
              if c.get_scene() is scene and frame not in _cooked.get(id(c), {})]
    if not chunks:
        return
    _frame_cooks.update(id(c) for c in chunks)
    try:
        with chunk_cook.batched_solve():
            for c in chunks:
                c.execute()
    finally:
        _frame_cooks.clear()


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


def _add_frame(layer: Sdf.Layer, before: Sdf.Layer | None, frame: float, frames: list) -> None:
    """Add the samples the frames cooked before held (before) to layer, just cooked at frame:
    each attribute whose value differs between the frames gets one per frame."""
    if before is None or not frames:
        return
    with Sdf.ChangeBlock():
        for path in _attr_paths(layer):
            spec = layer.GetAttributeAtPath(path)
            old = before.GetAttributeAtPath(path)
            if old is None or not spec.HasInfo("default") or spec.HasInfo("timeSamples"):
                continue  # new since those frames, or sampled by the module itself
            now = spec.default
            if old.HasInfo("timeSamples"):
                samples = dict(old.GetInfo("timeSamples"))
            elif old.HasInfo("default") and not _same(old.default, now):
                samples = {f: old.default for f in frames}
            else:
                continue  # the same at every frame: no samples
            samples[frame] = now
            for time, value in samples.items():
                layer.SetTimeSample(path, time, value)


def _copy_frame(layer: Sdf.Layer, source: float, frame: float) -> None:
    """A sample at frame, of each sampled attribute's value at source."""
    with Sdf.ChangeBlock():
        for path in _attr_paths(layer):
            spec = layer.GetAttributeAtPath(path)
            if spec.HasInfo("timeSamples"):
                samples = spec.GetInfo("timeSamples")
                if source in samples:
                    layer.SetTimeSample(path, frame, samples[source])
