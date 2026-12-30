"""Keys on any param: a keyed param's value is the keys' value at the current frame.

A param keyed with chunk.set_key (or wired to a keyed one, `@Anim.zoom@`) reads its value at
the host's current frame, as Houdini evaluates an animated parameter: `param.value` is what
the keys hold there. A frame change (frame_changed, which a host calls from its timeline) is
a change of those values, sent as a slider moved by hand sends one: the chunk cooks, the
chunks below it cook as they would for that slider, a param wired to it follows, and the
Params panel shows the frame's value. Nothing else is special about a keyed chunk, so any
chunk animates, whatever its module.

- The slider value -- the default of the param's `inputs:` attribute, saved in the file --
  is left as it is: a keyed param saves its slider, never the frame's value (chunk_core).
  Setting a keyed param's value sets that slider, which the keys override while there is a
  frame. A value typed into a keyed param's field keys it at the current frame instead
  (key_edit), as dragging its handle does.
- A host with no timeline -- a script's Scene -- has no current frame: its chunks cook with
  the sliders' values.

The live stage holds the current frame only. Time samples are written over a frame range,
in two places:

- An export or a commit (frame_range) cooks every animated chunk -- keyed, or below a keyed
  one -- at each frame of the stage's frame range, and their layers hold those frames as
  time samples while the file is written.
- A chunk that bakes a frame range from what is above it -- a solver -- says which with a
  module hook, `baked_frames(node) -> (first, last)`, and declares `reads_keys=True`. While
  it cooks, the animated chunks above it hold that range as time samples (inputs_sampled).
  A frame change never cooks it again (holds): a new frame is no reason to simulate again.

In both, an attribute that comes out the same at every frame is written once, without
samples, and one that differs keeps the value cooked with the sliders as its default: a
solver measures keyed drive targets from the default pose, so a bake does not depend on
where the timeline was. Afterwards the chunks cook at the current frame again.

A module that bakes its keys itself declares `reads_keys=True` in its config: its params
read their sliders, and it reads their keys (chunk.value_at).

A chunk can react to a simulation below it:
its module declares `reacts_to_solver=True`, and reads `chunk.solver_stage(node)` at the frame
before `chunk.cooking_frame(node)` -- where a box was, a joint's angle. A solver that can step frame
by frame says so with a `steps_frames(node)` hook, True when its solve will step. When a
reacting chunk is above it, the chunks the loop reaches (a reacting chunk and those below it)
are not sampled over the range before it cooks: it steps, and after each frame it writes that
frame's result into its layer and asks for the next frame of the chunks above (stepper), whose
values it then reads for the next step. The animated chunks above that no reacting chunk is
above are sampled first, as without one. The samples they all hold afterwards are the same as
a sampling pass would leave.

Not sampled: what a chunk writes outside its own layer, a chunk with a file layer of its
own (interactive), relationships and metadata. An attribute that exists at only some frames
is given the value of the layers below it at the others.
"""
from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from pxr import Sdf, Usd

logger = logging.getLogger(__name__)

#: id(param) -> (weakref to the param, its value at the current frame, weakref to the keyed
#: param it is part of, its index there or None). Read by a param's `value` (chunk_core,
#: live_value): a keyed param, and each component of a keyed vector, reads the frame's value
#: here. The weakref tells a param apart from a later one given the same id.
AT: dict[int, tuple[weakref.ref, Any, weakref.ref, int | None]] = {}

#: What live_value answers for a param with no value at the frame.
MISSING = object()

#: chunk -> {id(param): weakref(param)}: the keyed params it put in AT.
_entries: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: Chunks with keyed params: what a frame change looks at.
_keyed_chunks: weakref.WeakSet = weakref.WeakSet()
#: chunk -> its _Track, while a frame range is sampled; None otherwise.
_sampling: dict | None = None
#: The chunks that bake a frame range, while a frame change's cooks run (holds()).
_holding: weakref.WeakSet = weakref.WeakSet()
#: The frame a sampling pass is cooking, while it cooks one; None otherwise (cooking_frame).
_cooking: float | None = None
#: Whether a sampling pass is cooking with the sliders, the frame range's rest (cooking_frame).
_at_sliders = False
#: solver -> its _Pass, while it steps the chunks above it frame by frame (stepper()).
_stepping: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: The chunks a solver is stepping, from its sliders' cook to its last frame (stepped()).
_stepped_chunks: set[int] = set()
#: The stage the stepping solver cooks on, once it has asked for its stepper (solver_stage()).
_solver_stage: Usd.Stage | None = None


def live_value(param) -> Any:
    """param's value at the current frame, or MISSING when it has none there (not keyed)."""
    hit = AT.get(id(param))
    if hit is None or hit[0]() is not param:
        return MISSING
    return hit[1]


def holds(node) -> bool:
    """Whether node bakes a frame range and a frame change is cooking: it is not cooked for
    that (chunk_cook)."""
    return node in _holding


# id(node) -> (ref to node, params_generation then, refs to its own valued params). Which
# params are node's own is fixed until a param comes or goes; walking them all (every field
# of every row of a list) is most of what keyed_params costs, and it runs on every cook.
_OWN_PARAMS: dict = {}


def _own_params(node) -> list:
    """node's own params that hold a value, in its hierarchy (keyed_params' candidates)."""
    from usd_chunks.chunk_core import NameSyncedContainer  # noqa: PLC0415 -- see _assign

    generation = NameSyncedContainer.params_generation
    held = _OWN_PARAMS.get(id(node))
    if held is not None and held[1] == generation and held[0]() is node:
        params = [ref() for ref in held[2]]
        if all(p is not None for p in params):
            return params
    params = [param for _, param in node.iter_hierarchy()
              if param is not node and getattr(param, "get_chunk", None) is not None
              and param.get_chunk() is node and hasattr(param, "raw_value")]
    if len(_OWN_PARAMS) > 1024:
        _OWN_PARAMS.clear()
    _OWN_PARAMS[id(node)] = (weakref.ref(node), generation, [weakref.ref(p) for p in params])
    return params


def keyed_params(node, get_keys: Callable, key_source: Callable) -> list:
    """(param, keys) for each of node's own params that is keyed, itself or through a wire."""
    out = []
    for param in _own_params(node):
        try:
            keys = get_keys(key_source(param))
        except Exception:  # noqa: BLE001 -- a param with nowhere to keep keys has none
            continue
        if keys:
            out.append((param, keys))
    return out


def current_frame(scene) -> float | None:
    """The host's current frame, or None without a host that has a timeline."""
    if scene is None:
        return None
    try:
        return float(scene.get_current_frame())
    except (NotImplementedError, AttributeError, TypeError, ValueError):
        return None


def _reads_keys(node) -> bool:
    """Whether node's module reads its keys itself, or node has no module to cook."""
    config = node.get_config()
    return config is None or bool(getattr(config, "reads_keys", False))


def _reacts(node) -> bool:
    """Whether node reads a simulation below it: its module's config says reacts_to_solver, or
    the module's reacts_to_solver(node) hook says so for this chunk (a chunk that reacts only
    with some params set)."""
    config = node.get_config()
    if config is not None and getattr(config, "reacts_to_solver", False):
        return True
    hook = node._module_hook("reacts_to_solver")
    return bool(hook(node)) if hook is not None else False


def cooking_frame(node) -> float | None:
    """The frame node is cooking for: while a range is sampled or a solver steps, that frame,
    and None for the cook with the sliders the range's samples go over; otherwise the host's
    current frame, None in a host with no timeline (a script)."""
    if _cooking is not None:
        return _cooking
    if _at_sliders:
        return None
    return current_frame(node.get_scene())


def stepped(node) -> bool:
    """Whether a solver below node is stepping it: its cooks are the solver's frames, one by
    one, with the simulation up to the frame before on the solver's stage. False while a range
    is only sampled (an export, a solver that does not step): then there is no simulation to
    read at the frame before, and a reacting chunk plays open loop."""
    return id(node.get_dag_node()) in _stepped_chunks


def stepper(node) -> Callable[[int], None] | None:
    """For a solver while it cooks (its steps_frames hook said it steps): a function that
    cooks the chunks above it at a frame, once it has written the frame before into its
    layer; None when nothing above reacts, so they were sampled over the range already.

    Called once per frame in order, the first included. Before the solver starts, the chunks
    above have cooked with their sliders, as a sampled range leaves them: that is the rest a
    solver measures from (a joint's drive target's default). A frame it never asks for is
    cooked when it ends, so the samples the chunks above hold are whole either way.

    Ask once per solve, before reading the chunks above: a solve run again in the same cook
    (a cook tried one way, then another) starts over, from the sliders' cook.
    """
    global _solver_stage
    run = _stepping.get(node)
    if run is None:
        return None
    run.rewind()
    # What it writes as it steps is on the stage it cooks on: its inputs and its own layer.
    _solver_stage = node.get_stage()
    return run.cook


def refresh(node) -> None:
    """Give node's keyed params their value at the current frame: before it cooks, and when
    its keys change. A chunk a frame range is being sampled for has that frame's."""
    if _sampling is not None and node in _sampling:
        return
    _assign(node, current_frame(node.get_scene()))


def frame_changed(scene) -> None:
    """The host's timeline moved: each keyed param of scene takes its value at the new frame,
    and those that changed say so, as a slider moved by hand does. For a host to call from
    its timeline, as it scrubs or plays."""
    if _sampling is not None:
        return
    frame = current_frame(scene)
    changed = []
    for node in list(_keyed_chunks):
        if node.get_scene() is scene:
            changed.extend(_assign(node, frame))
    if changed:
        _send(scene, changed)


def key_edit(param, value) -> bool:
    """A value entered in a keyed param's field, in a host at a frame: keyed there (auto-key),
    as a dragged handle is. False when param has no value at a frame, so it is set as usual.

    A keyed vector's component keys the vector, the other components as they are.
    """
    hit = AT.get(id(param))
    if hit is None or hit[0]() is not param:
        return False
    owner = param.get_chunk()
    frame = current_frame(owner.get_scene() if owner is not None else None)
    keyed = hit[2]()
    if frame is None or keyed is None:
        return False
    from usd_chunks import chunk  # noqa: PLC0415 -- chunk imports chunk_core, which imports this

    if chunk.key_source(keyed) is not keyed:
        return False  # keyed through a wire: the wire owns the value
    if _same(param.value, value):
        return True  # what it shows already: no key
    index = hit[3]
    if index is not None:
        whole = list(keyed.value)
        whole[index] = value
        value = tuple(whole)
    chunk.set_key(keyed, frame, value)
    return True


@contextmanager
def frame_range(scene) -> Iterator[None]:
    """While inside, every animated chunk of scene holds each frame of the stage's frame
    range as time samples: for Scene.export and Scene.commit, which write the result out."""
    stage = scene.get_stage()
    if _sampling is not None or stage is None or not stage.HasAuthoredTimeCodeRange():
        yield  # already sampling, or no frame range to write: the result as it is
        return
    with _sampled(scene, animated(scene), int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode())):
        yield


def _is_above(c, node) -> bool:
    """Whether chunk c is upstream of node. By dag node: get_chunks() gives a new wrapper for a
    chunk each call, so a solver's own wrapper is not the one it was cooked as."""
    from usd_chunks import chunk_scheduler  # noqa: PLC0415 -- see _assign

    dag, me = c.get_dag_node(), node.get_dag_node()
    return dag is not me and me in chunk_scheduler.downstream_closure(dag)


def _can_step(node) -> bool:
    """Whether node is a solver whose solve steps frame by frame, as it is set now: its
    steps_frames hook says so."""
    hook = node._module_hook("steps_frames")
    return hook is not None and bool(hook(node))


def _reacting_above(node) -> list:
    """The chunks above node that react to it, when node is a solver whose solve steps (its
    steps_frames hook); empty otherwise. The hook is asked last: it may read the stage."""
    if node._module_hook("steps_frames") is None or (scene := node.get_scene()) is None:
        return []
    reacting = [c for c in scene.get_chunks() if _reacts(c) and _is_above(c, node)]
    return reacting if reacting and _can_step(node) else []


def _clear_solver_stage() -> None:
    global _solver_stage
    _solver_stage = None


def solver_stage(node) -> Usd.Stage | None:
    """While a solver steps node: the stage the solver cooks on, holding its inputs and the
    frames it has written. Otherwise the scene's stage. Not the scene's stage while it steps:
    that composes every branch of the network, and another solver's bake of the same prims
    (a sibling branch) would stand over this one's."""
    if _solver_stage is not None and stepped(node):
        return _solver_stage
    return node.get_scene_stage()


def stepped_below(node) -> bool:
    """Whether a solver below node steps it when it solves: node reacts, and a chunk below it
    can step. Known before and after the solve too, unlike stepped(node)."""
    if not _reacts(node) or (scene := node.get_scene()) is None:
        return False
    return any(_is_above(node, c) and _can_step(c) for c in scene.get_chunks())


def steps(node) -> bool:
    """Whether node is a solver that will step the chunks above it frame by frame: one that
    steps_frames, with a chunk above it that reacts. Its result then depends on what those
    chunks do in the loop, not on its inputs alone, so it is never read back from a cache."""
    return bool(_reacting_above(node))


@contextmanager
def inputs_sampled(node) -> Iterator[None]:
    """Around node's cook, when its module bakes a frame range (its baked_frames hook): the
    animated chunks above it hold the frames of that range as time samples. For chunk_cook."""
    hook = node._module_hook("baked_frames") if _sampling is None else None
    frames = None
    if hook is not None:
        try:
            frames = hook(node)
        except Exception:  # noqa: BLE001 -- no range said: nothing sampled, the cook goes on
            logger.debug("%s: baked_frames failed", node.name, exc_info=True)
    if not frames:
        yield
        return
    from usd_chunks import chunk_scheduler  # noqa: PLC0415 -- see _assign

    scene = node.get_scene()
    above = [c for c in animated(scene) if _is_above(c, node)]
    if reacting := _reacting_above(node):
        # A reacting chunk, and every chunk between it and the solver, cooks each frame.
        between = {}
        for c in reacting:
            between.update(chunk_scheduler.downstream_closure(c.get_dag_node()))
        chunks = list({c.get_dag_node(): c for c in [*above, *reacting,
                                          *(c for c in scene.get_chunks()
                                            if c.get_dag_node() in between and _is_above(c, node))]}.values())
        # The animated chunks no reacting chunk is above: what they do does not depend on the solve.
        ahead = [c for c in above if c.get_dag_node() not in between]
        with _stepped(node, scene, _in_order(chunks), int(frames[0]), int(frames[1]), ahead):
            yield
        return
    with _sampled(scene, above, int(frames[0]), int(frames[1])):
        yield


def animated(scene) -> list:
    """The chunks of scene that change with the frame: each with keyed params, and each below
    one, upstream first. Not those that read their keys themselves.

    Looked for from the keys, not from what has cooked: a chunk that makes its sliders as it
    cooks (a reopened Pose Articulation) has no keyed params before its first cook.
    """
    from usd_chunks import chunk, chunk_scheduler  # noqa: PLC0415 -- see _assign

    chunks = [c for c in scene.get_chunks() if not _reads_keys(c)] if scene is not None else []
    keyed = {id(c) for c in chunks if keyed_params(c, chunk.get_keys, chunk.key_source)}
    below: dict = {}
    for c in chunks:
        if id(c) in keyed:
            below.update(chunk_scheduler.downstream_closure(c.get_dag_node()))
    return _in_order([c for c in chunks if id(c) in keyed or c.get_dag_node() in below])


def _assign(node, frame: float | None) -> list:
    """Put node's keyed params' values at frame in AT (none when frame is None): the keyed
    params whose value changed with it."""
    from usd_chunks import chunk  # noqa: PLC0415 -- chunk imports chunk_core, which imports this

    keyed = [] if _reads_keys(node) else keyed_params(node, chunk.get_keys, chunk.key_source)
    if keyed:
        _keyed_chunks.add(node)
    else:
        _keyed_chunks.discard(node)
    old = _entries.pop(node, {})
    if not keyed and not old:
        return []
    params = {id(p): p for p, _ in keyed}
    for ident, ref in old.items():
        if (p := ref()) is not None:
            params.setdefault(ident, p)
    before = {ident: _read(p) for ident, p in params.items()}
    for ref in old.values():
        if (p := ref()) is not None:
            _drop(p)
    if keyed and frame is not None:
        AT.update(_frame_values(keyed, frame, chunk.key_value))
        _entries[node] = {id(p): weakref.ref(p) for p, _ in keyed}
    return [p for ident, p in params.items() if not _same(before[ident], _read(p))]


def _components(param) -> list:
    children = getattr(param, "get_my_params", None)
    return [p for p in children() if hasattr(p, "raw_value")] if children is not None else []


def _drop(param) -> None:
    for p in (param, *_components(param)):
        hit = AT.get(id(p))
        if hit is not None and hit[0]() in (p, None):
            del AT[id(p)]


def _read(param) -> Any:
    try:
        return param.value
    except Exception:  # noqa: BLE001 -- a param half torn down: no value to compare
        return MISSING


def _frame_values(keyed, frame, key_value) -> dict:
    values = {}
    for param, keys in keyed:
        value = key_value(keys, frame)
        top = weakref.ref(param)
        values[id(param)] = (top, value, top, None)
        # A keyed vector's components read the frame's value too.
        for i, child in enumerate(_components(param)):
            try:
                values[id(child)] = (weakref.ref(child), value[i], top, i)
            except (TypeError, IndexError):
                break
    return values


def _send(scene, params: list) -> None:
    """Say each param changed, as a slider moved by hand does, in one cook: the chunks below
    cook with their chunk, but not one that bakes a frame range."""
    from usd_chunks import chunk_cook  # noqa: PLC0415 -- chunk_cook imports this
    from usd_chunks.chunk_core import ChunkVectorBase  # noqa: PLC0415 -- chunk_core imports this
    from usd_chunks.chunk_notice import ChunkNoticeAlias  # noqa: PLC0415 -- see above

    outer = chunk_cook.is_batching()
    _holding.update(c for c in scene.get_chunks() if c.get_config() is not None and _reads_keys(c))
    try:
        with chunk_cook.batched_solve():
            for param in params:
                # A vector's components first: each one's field shows its own value.
                for child in _components(param) if isinstance(param, ChunkVectorBase) else ():
                    child.get_attribute_sender("value").execute()
                sender = param.get_attribute_sender("value")
                sender.execute()
                if isinstance(param, ChunkVectorBase):
                    sender.send_self(ChunkNoticeAlias.VALUE_CHANGED)
        if outer:
            # Inside another batch (an edit's, whose flush cooks the chunk this is sampled for),
            # the block above joined it and solved nothing: the chunks below would cook after
            # the whole range, each frame holding the first's result. Solved and cooked now.
            chunk_cook.solve_batched()
            chunk_cook.flush(force=True)
    finally:
        _holding.clear()


def _in_order(chunks: list) -> list:
    """Upstream first, so a chunk below another reads the other's frame."""
    from usd_chunks import chunk_scheduler  # noqa: PLC0415 -- see _assign

    return sorted(chunks, key=lambda c: chunk_scheduler.get_depth(c.get_dag_node()))


class _Pass:
    """A sampling pass over chunks (upstream first): at each frame asked for, what each
    chunk's layer holds is recorded, then the frames added to it as samples over its sliders'
    result (finish), and each is at the current frame again (restore).

    Each frame is a frame change (_move_to): the keyed params that change are sent, and the
    solve cooks what they reach, as when a host's timeline moves. A chunk below one whose
    cook changed nothing it reads skips its cook (skip_cook): its layer still holds that
    frame. A stepped pass (step) cooks every chunk at every frame instead: a chunk that
    reacts to the solver below has no keys, and must cook each frame it is stepped through.
    What a chunk holds is then read from its layer, however it got there: a cook read back
    from the cook cache runs no module. Only a chunk's own anonymous layer is sampled, never
    a file layer.
    """

    def __init__(self, scene, chunks: list, first: int, last: int, step: bool = False,
                 ahead: list | None = None) -> None:
        self.scene, self.chunks, self.first, self.last = scene, chunks, first, last
        self.step = step
        self.tracks = {c: _Track(float(first)) for c in chunks}
        self.holding: list = []  # the chunks whose layers hold samples (finish)
        self.done = first - 1
        # Stepping: the animated chunks above that no reacting chunk is above (start). They
        # hold the range as samples before the solver starts, as a sampled range leaves them,
        # so what it reads of the range up front moves (where a keyed collider is each frame).
        self.ahead = _Pass(scene, ahead, first, last, step=True) if ahead else None

    def _at(self, frame: float | None) -> None:
        """Put the chunks at frame (None: the sliders): a frame change, or, stepping, each
        cooked."""
        if not self.step:
            _move_to(self.scene, self.chunks, frame)
            return
        for c in self.chunks:
            _assign(c, frame)
        for c in self.chunks:
            c._cook()

    def cook(self, frame: int) -> None:
        """Cook the chunks at frame, and at any frame before it not cooked yet."""
        global _cooking
        for f in range(self.done + 1, min(int(frame), self.last) + 1):
            _cooking = float(f)
            try:
                self._at(float(f))
                for c in self.chunks:
                    if (layer := _own_layer(c)) is not None:
                        self.tracks[c].record(float(f), layer, _beneath(c))
            finally:
                _cooking = None
            self.done = f

    def start(self) -> None:
        """Before a solver steps: each chunk with its sliders, and the chunks ahead of the loop
        holding the range as samples over them. They are cooked over it once; a solve started
        over (rewind) gets back the samples they recorded."""
        self.sliders()
        if self.ahead is None:
            return
        if self.ahead.done < self.ahead.last:
            self.ahead.finish()
        else:
            self.ahead.sliders(apply=True)

    def rewind(self) -> None:
        """Start the frames over from the sliders' cook, if any were cooked: what they
        recorded belonged to a solve that was thrown away."""
        if self.done < self.first:
            return
        for c in self.chunks:
            self.tracks[c] = _Track(float(self.first))
        self.done = self.first - 1
        self.start()

    def sliders(self, apply: bool = False) -> None:
        """Cook the chunks with their sliders (cooking_frame None), adding the frames recorded
        as samples when apply: the defaults are the sliders'."""
        global _at_sliders
        _at_sliders = True
        try:
            self._at(None)
            if apply:
                self.holding = [c for c in self.chunks
                                if (layer := _own_layer(c)) is not None and self.tracks[c].apply(layer)]
        finally:
            _at_sliders = False

    def finish(self) -> None:
        """The frames not cooked yet, then the sliders, with the frames added as samples."""
        self.cook(self.last)
        self.sliders(apply=True)

    def restore(self) -> None:
        """Each chunk at the current frame again: a layer holding samples is cooked again, at
        the sliders still, to drop them; then the current frame."""
        if not self.step:
            for c in self.holding:
                c._cook()
        self._at(current_frame(self.scene))


def _move_to(scene, chunks: list, frame: float | None) -> None:
    """Give chunks their keyed params' values at frame (None: the sliders) and cook what
    that changes, now. A keyed param whose value is the same is not sent, so nothing below
    it cooks for it."""
    from usd_chunks import chunk_cook  # noqa: PLC0415 -- chunk_cook imports this

    changed = []
    for c in chunks:
        changed.extend(_assign(c, frame))
    if changed:
        _send(scene, changed)
    chunk_cook.pull_all()  # whatever the send left stale (a chunk dirtied but held back)


@contextmanager
def _sampled(scene, chunks: list, first: int, last: int) -> Iterator[None]:
    """While inside, each of chunks (upstream first) holds frames first-last as time samples
    in its layer, over what it cooks with the sliders (_Pass). Afterwards they cook at the
    current frame again."""
    global _sampling
    if _sampling is not None or not chunks or last < first:
        yield
        return
    run = _Pass(scene, chunks, first, last)
    _sampling = run.tracks
    try:
        try:
            run.finish()
        finally:
            _sampling = None
        yield
    finally:
        run.restore()


@contextmanager
def _stepped(solver, scene, chunks: list, first: int, last: int, ahead: list) -> Iterator[None]:
    """While inside, solver steps chunks frame by frame (stepper), from the sliders' cook a
    sampled range would leave them in; those of them in ahead (no reacting chunk above them)
    hold the range as samples first. Then, as _sampled leaves them, they hold the range as
    samples and cook at the current frame again."""
    global _sampling
    if _sampling is not None or not chunks or last < first:
        yield
        return
    run = _Pass(scene, chunks, first, last, step=True, ahead=ahead)
    _sampling = run.tracks
    ids = {id(c.get_dag_node()) for c in chunks}
    _stepped_chunks.update(ids)
    try:
        try:
            run.start()
            _stepping[solver] = run
            try:
                yield
            finally:
                _stepping.pop(solver, None)
            run.finish()
        finally:
            _sampling = None
            _stepped_chunks.difference_update(ids)
            _clear_solver_stage()
    finally:
        run.restore()


def _own_layer(node) -> Sdf.Layer | None:
    layer = node.get_edit_context()
    return layer if layer is not None and layer.anonymous else None


class _Channel:
    """One attribute's values over a sampling pass, kept as the samples that hold them: a run
    of frames with one value needs a sample at each end, no more."""

    __slots__ = ("type_name", "samples", "last", "last_frame", "ok")

    def __init__(self, type_name) -> None:
        self.type_name = type_name
        self.samples: dict[float, Any] = {}
        self.last: Any = None
        self.last_frame: float | None = None
        self.ok = True

    def add(self, frame: float, value) -> None:
        if value is None:
            self.ok = False  # nothing to sample at a frame: left as the sliders cook it
            return
        if self.last_frame is not None and not _same(value, self.last):
            self.samples.setdefault(self.last_frame, self.last)
            self.samples[frame] = value
        self.last, self.last_frame = value, frame

    def finish(self) -> dict:
        if not self.ok or not self.samples:
            return {}  # the same at every frame: no samples
        self.samples.setdefault(self.last_frame, self.last)
        return self.samples


class _Track:
    """What one chunk cooked at each frame of a sampling pass."""

    def __init__(self, first: float) -> None:
        self.first = first
        self.channels: dict[Sdf.Path, _Channel] = {}
        self.own: set[Sdf.Path] = set()  # sampled by the module itself: left as it wrote them

    def record(self, frame: float, layer: Sdf.Layer, beneath: Callable) -> None:
        for path in set(_attr_paths(layer)) | set(self.channels):
            if path in self.own:
                continue
            spec = layer.GetAttributeAtPath(path)
            if spec is not None and spec.HasInfo("timeSamples"):
                self.own.add(path)
                self.channels.pop(path, None)
                continue
            # A frame whose cook authored no value (a joint at rest, left to the layers
            # below) is sampled with what the layers below hold.
            value = spec.default if spec is not None and spec.HasInfo("default") else beneath(path)
            channel = self.channels.get(path)
            if channel is None:
                channel = self.channels[path] = _Channel(spec.typeName)
                if frame > self.first:
                    channel.add(self.first, beneath(path))  # before it was authored
            channel.add(frame, value)

    def apply(self, layer: Sdf.Layer) -> bool:
        """Add the samples to layer, which holds the sliders' result, whose values stay the
        defaults (none, where that cook authored none). Whether it added any."""
        added = False
        with Sdf.ChangeBlock():
            for path, channel in self.channels.items():
                samples = channel.finish()
                if not samples:
                    continue
                spec = layer.GetAttributeAtPath(path)
                if spec is not None and spec.HasInfo("timeSamples"):
                    continue
                if spec is None:
                    prim = layer.GetPrimAtPath(path.GetPrimPath()) or Sdf.CreatePrimInLayer(layer, path.GetPrimPath())
                    spec = Sdf.AttributeSpec(prim, path.name, channel.type_name)
                for time, value in samples.items():
                    layer.SetTimeSample(path, time, value)
                added = True
        return added


def _same(a, b) -> bool:
    try:
        if bool(a == b):
            return True
    except Exception:  # noqa: BLE001 -- values that do not compare: tried as sequences below
        pass
    try:
        return tuple(a) == tuple(b)
    except Exception:  # noqa: BLE001 -- values that do not compare are taken to differ
        return False


def _attr_paths(layer: Sdf.Layer) -> list:
    paths = []
    layer.Traverse(Sdf.Path.absoluteRootPath,
                   lambda p: paths.append(p) if p.IsPropertyPath() else None)
    return [p for p in paths if layer.GetAttributeAtPath(p) is not None]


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
