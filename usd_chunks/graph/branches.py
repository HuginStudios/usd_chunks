"""Split long exec chains into short branches joined by a Merge.

A chain A -> B -> C -> D whose chunks do not build on each other reads better as branches
into a Merge: [A -> B], [C], [D] -> Merge. A Merge reads like a chain -- its top input cooks
first and each input below sees the ones above it, and the bottom input (slot 0) wins --
so branches put into it top to bottom in the order they had in the chain cook to exactly
the same scene (chunk_stage.branch_place, skip_cook.hidden_layers). Where to split is only
a question of what reads well: a chunk joins the branch it builds on.

What a chunk builds on comes from what its last cook read and wrote (skip_cook's record):
it builds on a branch when it reads a prim at, above or below one the branch wrote, or
writes a prim the branch wrote too. A chunk that builds on an earlier branch and on nothing
after it moves up into that branch, but only when nothing it passes reads what it writes,
since that would change what those chunks see. A chunk nothing is known of (never cooked,
reading the whole stage) stays where it is, and nothing moves past it.

Param wires shorten it further. A param that only passes on a param of a chunk above it in
the chain (its value is exactly @Lift.primpath_location@, which is exactly @Box.prim_path@)
is wired to where the value comes from (Box) instead, and a chunk whose params read a chunk
above it in the chain starts a branch from that chunk: Box fans out to Lift, Paint and Turn
side by side, rather than leading a chain of them. A branch the next one starts from needs
no slot of the Merge (merged_runs).

Each such chunk keeps an exec wire, from the chunk its params read: a param wire does not
do all an exec wire does (an Edit Target is found by following exec wires up, and the
chunk is in no chain without one). A chunk left with param wires and no exec wire gets
one back the same way (restore_exec_wires).

Only plain chunks are moved: one exec input, not a Merge, Switch, Dot, View, Output,
chunkgroup or Edit Target. Toolkit-free, like the rest of the graph engine.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from pxr import Sdf, Usd

from usd_chunks import chunk_naming, chunk_registry, chunk_stage, chunk_utils, skip_cook
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_naming import CHUNKS_ROOT
from usd_chunks.graph import engine

logger = logging.getLogger(__name__)

#: Module names whose chunks are never moved: they route, mark or hold other chunks.
_FIXED_MODULES = frozenset({"merge", "switch", "dot", "view", "output"})
_EXEC_OUTPUT = chunk_naming.EXEC_OUTPUT
_CHUNKS = Sdf.Path(CHUNKS_ROOT)


class Footprint:
    """Prim paths, with every ancestor of them, for an at-above-or-below test in one lookup
    per ancestor rather than a prefix test per pair."""

    def __init__(self, paths: Iterable[Sdf.Path] = ()):
        self.paths: set[Sdf.Path] = set()
        self.around: set[Sdf.Path] = set()
        self.add(paths)

    def add(self, paths: Iterable[Sdf.Path]) -> None:
        for path in paths:
            self.paths.add(path)
            while not path.isEmpty and path not in self.around:
                self.around.add(path)
                if path == Sdf.Path.absoluteRootPath:
                    break
                path = path.GetParentPath()

    def touches(self, paths: Iterable[Sdf.Path]) -> bool:
        """Whether any of paths is at, above or below one of these."""
        for path in paths:
            if path in self.around:
                return True  # at or above one of them
            parent = path
            while not parent.isEmpty and parent != Sdf.Path.absoluteRootPath:
                if parent in self.paths:
                    return True  # below one of them
                parent = parent.GetParentPath()
        return False

    def shares(self, paths: Iterable[Sdf.Path]) -> bool:
        """Whether any of paths is one of these exactly."""
        return not self.paths.isdisjoint(paths)


@dataclass
class Footprints:
    """What a chunk's last cook read and wrote; None for what is not known."""

    reads: frozenset[Sdf.Path] | None
    writes: frozenset[Sdf.Path] | None

    @property
    def known(self) -> bool:
        return self.reads is not None and self.writes is not None


@dataclass
class _Run:
    nodes: list[str] = field(default_factory=list)
    writes: Footprint = field(default_factory=Footprint)
    reads: Footprint = field(default_factory=Footprint)
    unknown: bool = False


def plan_runs(chain: list[str], footprint_of: Callable[[str], Footprints],
              params_from: Callable[[str], Iterable[str]] | None = None) -> list[list[str]]:
    """Group a chain's chunks into branches, top to bottom, each in chain order.

    Args:
        chain: The chunks of an exec chain, first to last.
        footprint_of: Takes a chunk and returns what it reads and writes.
        params_from: Takes a chunk and returns the chunks of the chain its params are wired
            to. It builds on them too, so it never moves above one. None: none are.

    Returns:
        The branches. A chunk that builds on the branch above it goes on the end of it, one
        that builds on nothing starts a new one.
    """
    runs: list[_Run] = []
    for node in chain:
        fp = footprint_of(node)
        wired = set(params_from(node)) if params_from is not None else set()
        if not runs:
            runs.append(_Run())
        elif not fp.known:
            pass  # it stays where it is, on the end of the branch above it
        else:
            reads, writes = fp.reads, fp.writes
            builds_on = [i for i, run in enumerate(runs)
                         if run.unknown or run.writes.touches(reads) or run.writes.shares(writes)
                         or not wired.isdisjoint(run.nodes)]
            if not builds_on:
                runs.append(_Run())
            elif builds_on[-1] != len(runs) - 1:
                # Moving up past the branches after the one it builds on: only when none of
                # them reads what it writes. They do not write what it reads, or it would
                # build on them.
                target = builds_on[-1]
                passed = runs[target + 1:]
                if any(run.unknown or run.reads.touches(writes) for run in passed):
                    runs.append(_Run())
                else:
                    _add(runs[target], node, fp)
                    continue
        _add(runs[-1], node, fp)
    return [run.nodes for run in runs]


def _add(run: _Run, node: str, fp: Footprints) -> None:
    run.nodes.append(node)
    if not fp.known:
        run.unknown = True
        return
    run.writes.add(fp.writes)
    run.reads.add(fp.reads)


def split_at(runs: list[list[str]], heads: Iterable[str]) -> list[list[str]]:
    """Start a new branch at each of heads, keeping the order of everything."""
    heads = set(heads)
    split: list[list[str]] = []
    for run in runs:
        split.append([run[0]])
        for node in run[1:]:
            if node in heads:
                split.append([node])
            else:
                split[-1].append(node)
    return split


def columns(runs: list[list[str]], params_from: Callable[[str], Iterable[str]] | None = None) -> int:
    """How many columns the branches and the Merge after them take when laid out.

    A chunk sits one column right of the chunk before it in its branch and of every chunk
    its params are wired to (layout.column_depths).
    """
    depth: dict[str, int] = {}
    for run in runs:
        for i, node in enumerate(run):
            here = depth[run[i - 1]] + 1 if i else 0
            for source in (params_from(node) if params_from is not None else ()):
                if source in depth:
                    here = max(here, depth[source] + 1)
            depth[node] = here
    return max(depth[run[-1]] for run in runs) + 2


def worth_splitting(chain: list[str], runs: list[list[str]],
                    params_from: Callable[[str], Iterable[str]] | None = None) -> bool:
    """Whether branches make the chain shorter: they and the Merge after them take fewer
    columns than the chain did."""
    return len(runs) > 1 and columns(runs, params_from) < len(chain)


# ------------------------------------------------------------------------------------------
# Reading the graph
# ------------------------------------------------------------------------------------------


def chunk_footprints(chunk) -> Footprints:
    """What chunk's last cook read and wrote, from skip_cook's record of it.

    Reads are its prim path params and what the cook looked up beyond them; writes are the
    prims it wrote outside /chunks. Unknown for a chunk that has not cooked here, walks the
    whole stage, is disabled or writes into a file layer.
    """
    unknown = Footprints(None, None)
    if chunk.has_state(ChunkFlags.State.DISABLED):
        return unknown
    rec = skip_cook.record(chunk)
    if rec.unmaskable or rec.outputs is None or rec.looked_up is None:
        return unknown
    layer = chunk_registry.ChunkLayerManager().get_layer(chunk)
    if layer is None or not layer.anonymous:
        return unknown
    try:
        reads = skip_cook.input_paths(chunk) | rec.looked_up
    except Exception:  # noqa: BLE001 - a param that cannot be read is an unknown read
        logger.debug("branches: could not read the inputs of %s", chunk.name, exc_info=True)
        return unknown
    writes = frozenset(p for p in rec.outputs if not p.HasPrefix(_CHUNKS))
    return Footprints(frozenset(reads), writes)


def is_movable(chunk) -> bool:
    """Whether chunk is a plain chunk a split may rewire: one exec input, no routing role."""
    cfg = chunk.get_config()
    if cfg is None or cfg.module in _FIXED_MODULES:
        return False
    if getattr(cfg, "exec_inputs", 1) != 1 or getattr(cfg, "dynamic_exec_inputs", False):
        return False
    return not (chunk_stage.is_group_chunk(chunk) or chunk_stage.is_edit_target_chunk(chunk))


def _exec_sources(prim: Usd.Prim) -> list[list[str]]:
    """The chunks wired into each exec slot of prim, by slot (strongest first)."""
    return [[str(c.GetPrimPath()) for c in attr.GetConnections()]
            for attr in chunk_naming.iter_exec_inputs(prim)]


def find_chains(prims: dict, movable: Callable[[str], bool], scope: Iterable[str] | None = None,
                group_of: Callable[[str], object] | None = None, kept: Iterable[str] = ()) -> list[list[str]]:
    """The exec chains a split could shorten: runs of movable chunks, each wired only to the
    next, first to last.

    A chunk outside the chain may read one halfway down it through a param, and get what is
    above that one along with it. That part stays a chain (_read_from_outside).

    Args:
        prims: Maps prim path to prim, every node of the graph.
        movable: Takes a prim path and returns whether its chunk may be rewired.
        scope: Only chains of these nodes. None: all.
        group_of: Takes a prim path and returns what it is grouped in (its backdrop); a
            chain does not cross from one to another. None: no groups.
        kept: Prim paths of chunks to leave in a row with everything above them.

    Returns:
        The chains of three or more chunks, each first to last.
    """
    wanted = set(prims) if scope is None else set(scope) & set(prims)
    feeds: dict[str, list[str]] = {}
    only_source: dict[str, str] = {}
    for path, prim in prims.items():
        slots = _exec_sources(prim)
        for sources in slots:
            for src in sources:
                feeds.setdefault(src, []).append(path)
        wired = [s for s in slots if s]
        if len(wired) == 1 and len(wired[0]) == 1 and len(slots) == 1:
            only_source[path] = wired[0][0]

    def ok(path: str) -> bool:
        return path in wanted and movable(path)

    def linked(up: str, down: str) -> bool:
        return (ok(up) and ok(down) and only_source.get(down) == up and feeds.get(up) == [down]
                and (group_of is None or group_of(up) == group_of(down)))

    _, down_of = engine.layout_adjacency(prims)
    chains = []
    for path in sorted(wanted):
        if not ok(path):
            continue
        src = only_source.get(path)
        if src is not None and linked(src, path):
            continue  # not the start of a chain
        chain = [path]
        while (nxt := feeds.get(chain[-1])) and len(nxt) == 1 and linked(chain[-1], nxt[0]):
            chain.append(nxt[0])
        if len(chain) >= 3:
            chain = chain[_read_from_outside(chain, feeds, down_of, set(kept)):]
        if len(chain) >= 3:
            chains.append(chain)
    return chains


def _read_from_outside(chain: list[str], feeds: dict[str, list[str]], down_of: dict[str, set[str]],
                       kept: set[str]) -> int:
    """How many of a chain's first chunks must stay in a row, for what reads them elsewhere.

    A chunk whose param is wired to one in the chain is fed by that one and everything above
    it (chunk_stage.view_cook_list). On branches of their own, the ones above it would no
    longer feed that chunk, and a view of it would lose them. Not so for a chunk below the
    end of the chain: the Merge there feeds it every branch.
    """
    below = _reach(feeds.get(chain[-1], ()), down_of, avoid="") | set(chain)
    return max((i + 1 for i, node in enumerate(chain) if node in kept or not down_of.get(node, set()) <= below),
               default=0)


def _feeds_missing(stage: Usd.Stage, prims: dict, chunks: dict) -> set[str]:
    """The nodes wired into one whose chunk type is not installed.

    That node has no chunk, passes nothing on and may not be drawn (so not in prims). What
    feeds it must feed it still once the chunk is installed.
    """
    found: set[str] = set()
    for context in {Sdf.Path(path).GetParentPath() for path in prims}:
        for prim in engine.resolve_graph_nodes(stage, str(context)):
            if str(prim.GetPath()) not in chunks:
                found.update(str(c.GetPrimPath()) for attr in prim.GetAttributes() for c in attr.GetConnections())
    return found


# ------------------------------------------------------------------------------------------
# Rewiring
# ------------------------------------------------------------------------------------------


def _set_exec_source(stage: Usd.Stage, scene, node: str, source: str | None) -> None:
    if source is not None:
        chunk_stage.connect_exec(stage, scene, source, node)
        return
    attr = stage.GetPrimAtPath(Sdf.Path(node)).GetAttribute(chunk_naming.EXEC_INPUT)
    if attr and attr.IsValid() and attr.GetConnections():
        engine._clear_connections(stage, attr)


def _consumers(prims: dict, node: str) -> list[tuple[str, Usd.Attribute]]:
    """Every exec slot node's output is wired into, with the node it belongs to."""
    out = Sdf.Path(f"{node}.{_EXEC_OUTPUT}")
    found = []
    for path, prim in prims.items():
        for attr in chunk_naming.iter_exec_inputs(prim):
            if out in attr.GetConnections():
                found.append((path, attr))
    return found


def _write_slots(stage: Usd.Stage, scene, merge: str, slots: list[list[str]]) -> None:
    """Wire a Merge's slots from 0 up, and clear any slot past the last."""
    for index, sources in enumerate(slots):
        for n, source in enumerate(sources):
            chunk_stage.connect_exec(stage, scene, source, merge,
                                     input_name=chunk_naming.exec_input_name(index), append=n > 0)
    for attr in chunk_naming.iter_exec_inputs(stage.GetPrimAtPath(Sdf.Path(merge))):
        if chunk_naming.exec_input_index(attr.GetName()) >= len(slots) and attr.GetConnections():
            engine._clear_connections(stage, attr)


def _repoint(stage: Usd.Stage, attr: Usd.Attribute, old: str, new: str) -> None:
    """Swap one source for another in an exec slot, leaving any other wire on it in place."""
    old_conn, new_conn = Sdf.Path(f"{old}.{_EXEC_OUTPUT}"), Sdf.Path(f"{new}.{_EXEC_OUTPUT}")
    wanted = [new_conn if c == old_conn else c for c in attr.GetConnections()]
    home = chunk_utils.get_attr_home_layer(attr) or chunk_utils.get_bookkeeping_layer(stage, None)
    with Usd.EditContext(stage, home):
        attr.SetConnections(wanted)


@dataclass
class Split:
    """What split_chain did."""

    #: Prim paths of every chunk whose wiring changed, the Merge's included.
    touched: set[str]
    #: Prim path of the Merge the branches go into: a new one, or the one the chain fed.
    merge: str


def merged_runs(runs: list[list[str]], params_from: Callable[[str], Iterable[str]] | None = None) -> list[int]:
    """The branches that go into the Merge, by index: all but those the next one reads.

    A branch whose last chunk the first chunk of the next branch reads through a param (and
    starts from, split_chains) is cooked through those wires, just before the next branch --
    where the Merge would have put it (chunk_stage.view_cook_list) -- so it needs no slot,
    and no wire across the others.
    """
    if params_from is None:
        return list(range(len(runs)))
    return [k for k, run in enumerate(runs)
            if k == len(runs) - 1 or run[-1] not in set(params_from(runs[k + 1][0]))]


def split_chain(stage: Usd.Stage, scene, prims: dict, chain: list[str], runs: list[list[str]],
                nest=None, fed_from: dict[str, str] | None = None,
                params_from: Callable[[str], Iterable[str]] | None = None) -> Split | None:
    """Rewire a chain as branches into a Merge, top branch first.

    Each branch starts from what fed the chain, or from the chunk fed_from names for its
    first chunk. A chain that fed one slot of a Merge on its own gives that slot's place to the
    branches; otherwise a new Merge takes the chain's place in whatever it fed. A branch the
    next one reads through a param wire stays out of the Merge (merged_runs); when that
    leaves one branch, it takes the chain's place without a Merge.

    Args:
        stage: The stage to author on.
        scene: The scene the chunks live in.
        prims: Maps prim path to prim, every node of the graph.
        chain: The chain, first to last.
        runs: Its chunks as branches, top to bottom (plan_runs).
        nest: The context to create a Merge in (engine.nest_target).
        fed_from: First chunk of a branch -> the chunk above it its exec input comes from
            instead: the one its params are wired to, which brings what fed the chain along.
        params_from: Takes a chunk and returns the chunks of the chain its params are
            wired to (merged_runs).

    Returns:
        What changed, or None when the Merge could not be made.
    """
    fed_from = fed_from or {}
    head, tail = chain[0], chain[-1]
    sources = _exec_sources(prims[head])
    feeder = sources[0][0] if sources and sources[0] else None
    consumers = _consumers(prims, tail)
    tails = [runs[k][-1] for k in merged_runs(runs, params_from)]
    strongest_first = list(reversed(tails))

    into_merge = None
    if len(consumers) == 1:
        path, attr = consumers[0]
        if chunk_stage.is_merge_prim(prims[path]) and [str(c.GetPrimPath()) for c in attr.GetConnections()] == [tail]:
            into_merge = (path, chunk_naming.exec_input_index(attr.GetName()))

    merge = None
    if into_merge is None and len(tails) == 1:
        merge = tails[0]  # one branch left: it takes the chain's place, no Merge needed
    elif into_merge is None:
        module = chunk_registry.ChunkRegistry().get_chunk_module(engine.MERGE_MODULE)
        if module is None:
            logger.warning("No Merge chunk is registered; the chain is left as it is")
            return None
        x, y = engine.node_position(prims[tail])
        created, error = engine.create_from_entry(
            scene, chunk_registry.MenuEntry(module=module, namespace=("Merge",)), (x + 300.0, y), nest)
        if error or not created:
            logger.warning("The Merge was not made: %s", error or "nothing created")
            return None
        merge = chunk_stage.get_chunk_prim_path(created[0])

    for run in runs:
        _set_exec_source(stage, scene, run[0], fed_from.get(run[0], feeder))
        for up, down in zip(run, run[1:]):
            _set_exec_source(stage, scene, down, up)

    touched = set(chain)
    if into_merge is not None:
        merge, slot = into_merge
        slots = _exec_sources(prims[merge])
        slots[slot:slot + 1] = [[t] for t in strongest_first]
        _write_slots(stage, scene, merge, [s for s in slots if s])
    else:
        if merge not in tails:
            _write_slots(stage, scene, merge, [[t] for t in strongest_first])
        for path, attr in consumers:
            if merge != tail:
                _repoint(stage, attr, tail, merge)
            touched.add(path)
    touched.add(merge)
    chunk_stage.reconcile_edit_targets(stage, scene)
    return Split(touched, merge)


@dataclass(frozen=True)
class ParamWire:
    """A param of one chunk wired to a param of another."""

    #: Prim path of the chunk whose param is wired.
    node: str
    #: The wired attribute, inputs:<name>.
    attr: str
    #: Prim path of the chunk it reads.
    source: str
    #: The attribute it reads, inputs:<name>.
    source_attr: str

    @property
    def param_name(self) -> str:
        """The name the chunk's get_param answers to: inputs:Base:color is Base.color."""
        return self.attr[len(_INPUTS):].replace(":", ".")

    @property
    def expression(self) -> str:
        """The @Node.param@ text the wire stands for (engine._write_wire_expression)."""
        return f"@{Sdf.Path(self.source).name}.{self.source_attr.rsplit(':', 1)[-1]}@"


_INPUTS = "inputs:"


def param_wires(prims: dict) -> dict[str, list[ParamWire]]:
    """Every param wire between the nodes of a graph, by the chunk whose param is wired."""
    wires: dict[str, list[ParamWire]] = {}
    for path, prim in prims.items():
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if not name.startswith(_INPUTS) or chunk_naming.is_exec_input_name(name):
                continue
            conns = attr.GetConnections()
            if len(conns) != 1:
                continue
            source = str(conns[0].GetPrimPath())
            if source == path or source not in prims or not conns[0].name.startswith(_INPUTS):
                continue
            wires.setdefault(path, []).append(ParamWire(path, name, source, conns[0].name))
    return wires


def _plain(wire: ParamWire, chunks: dict):
    """The param behind wire when its value is the wire's expression and nothing else."""
    chunk = chunks.get(wire.node)
    param = chunk.get_param(wire.param_name) if chunk is not None else None
    if param is None or getattr(param, "raw_value", None) != wire.expression:
        return None
    return param


def source_wires(chain: list[str], wires: dict[str, list[ParamWire]], chunks: dict) -> list[tuple[ParamWire, ParamWire]]:
    """The param wires of a chain to rewire to where their value comes from.

    A param that only passes on another chunk's param (its value is exactly @X.b@, and X.b
    is exactly @Y.c@) reads Y.c directly instead, back to the first chunk of the chain the
    value comes from. Only within the chain, and only back up it: every chunk of it stays
    above the ones after it, wired or branched, so each still sees what it saw.

    Returns:
        (wire, the wire it should become) for each one to change.
    """
    index = {node: i for i, node in enumerate(chain)}
    by_attr = {(w.node, w.attr): w for node in chain for w in wires.get(node, ())}
    found = []
    for node in chain:
        for wire in wires.get(node, ()):
            if wire.source not in index or index[wire.source] >= index[node] or _plain(wire, chunks) is None:
                continue
            root = wire
            while ((up := by_attr.get((root.source, root.source_attr))) is not None
                   and up.source in index and index[up.source] < index[root.source]
                   and _plain(up, chunks) is not None):
                root = up
            if root is not wire:
                found.append((wire, ParamWire(node, wire.attr, root.source, root.source_attr)))
    return found


def _rewire_param(stage: Usd.Stage, chunks: dict, wire: ParamWire, to: ParamWire) -> None:
    """Point a param wire at another source: its connection and its expression."""
    attr = stage.GetPrimAtPath(Sdf.Path(wire.node)).GetAttribute(wire.attr)
    home = chunk_utils.get_attr_home_layer(attr) or chunk_utils.get_bookkeeping_layer(stage, chunks.get(wire.node))
    with Usd.EditContext(stage, home):
        attr.SetConnections([Sdf.Path(f"{to.source}.{to.source_attr}")])
    engine.set_param_visibly(chunks[wire.node], _plain(wire, chunks), to.expression)


def _reach(starts: Iterable[str], step: dict, avoid: str) -> set[str]:
    """Every node starts reach by step, starts included, not through avoid."""
    found = {n for n in starts if n != avoid}
    pending = list(found)
    while pending:
        for nxt in step.get(pending.pop(), ()):
            if nxt != avoid and nxt not in found:
                found.add(nxt)
                pending.append(nxt)
    return found


def restore_exec_wires(stage: Usd.Stage, scene, prims: dict, chunks: dict, movable: Callable[[str], bool],
                       scope: Iterable[str] | None = None,
                       group_of: Callable[[str], object] | None = None) -> set[str]:
    """Give an exec wire back to each chunk with param wires and none: from the chunk they
    read, or the one of them every other is above.

    Not a chunk whose param wires come from below it (that would be a loop), from another
    group, or from chunks none of which is below all the rest.

    Args:
        stage: The stage to author on.
        scene: The scene the chunks live in.
        prims: Maps prim path to prim, every node of the graph.
        chunks: Maps prim path to live chunk.
        movable: Takes a prim path and returns whether its wiring may change.
        scope: Only these nodes. None: all.
        group_of: Takes a prim path and returns the group it is in.

    Returns:
        Prim paths of the chunks given an exec wire.
    """
    group_of = group_of or (lambda path: str(Sdf.Path(path).GetParentPath()))
    up_of, down_of = engine.layout_adjacency(prims)
    wires = param_wires(prims)
    given: set[str] = set()
    for node in (prims if scope is None else scope):
        if node not in prims or not movable(node) or any(_exec_sources(prims[node])):
            continue
        params = {w.source for w in wires.get(node, ()) if w.source in prims}
        if not params or any(group_of(p) != group_of(node) for p in params):
            continue
        if params & _reach([node], down_of, avoid=""):
            continue  # wired from below it
        lowest = [p for p in params if params <= _reach([p], up_of, avoid=node)]
        if len(lowest) == 1:
            _set_exec_source(stage, scene, node, lowest[0])
            given.add(node)
    return given


def split_chains(stage: Usd.Stage, scene, prims: dict, chunks: dict, scope: Iterable[str] | None = None,
                 is_locked: Callable[[str], bool] | None = None, group_of: Callable[[str], object] | None = None,
                 nest=None) -> set[str]:
    """Shorten every long exec chain of a graph into branches joined by a Merge, and give
    back an exec wire to each chunk left with only param wires (restore_exec_wires).

    Args:
        stage: The stage to author on.
        scene: The scene the chunks live in.
        prims: Maps prim path to prim, every node of the graph.
        chunks: Maps prim path to live chunk.
        scope: Only chains of these nodes. None: all.
        is_locked: Takes a prim path and returns whether its node must not change (it comes
            from a layer this file does not own).
        group_of: As find_chains takes it.
        nest: The context to create a Merge in (engine.nest_target).

    Returns:
        Prim paths of every chunk whose wiring changed, the Merges' included; empty when
        nothing did.
    """
    scope = None if scope is None else set(scope)

    def movable(path: str) -> bool:
        chunk = chunks.get(path)
        return chunk is not None and not (is_locked and is_locked(path)) and is_movable(chunk)

    def footprint_of(path: str) -> Footprints:
        return chunk_footprints(chunks[path])

    touched: set[str] = set()
    live = {path: prim for path, prim in prims.items() if path in chunks}
    for chain in find_chains(live, movable, scope, group_of, _feeds_missing(stage, prims, chunks)):
        wires = param_wires(live)
        for wire, to in source_wires(chain, wires, chunks):
            _rewire_param(stage, chunks, wire, to)
            touched.add(wire.node)
        wires = param_wires(live)
        index = {node: i for i, node in enumerate(chain)}
        wired_to = {node: {w.source for w in wires.get(node, ()) if index.get(w.source, len(chain)) < index[node]}
                    for node in chain}
        # A chunk whose params read a chunk above it in the chain starts a branch from that
        # chunk, exec wire and all.
        fed_from = {node: max(wired_to[node], key=index.__getitem__) for node in chain[1:] if wired_to[node]}
        runs = split_at(plan_runs(chain, footprint_of, wired_to.__getitem__), fed_from)
        if not worth_splitting(chain, runs, wired_to.__getitem__):
            continue
        split = split_chain(stage, scene, live, chain, runs, nest, fed_from, wired_to.__getitem__)
        if split is None:
            break
        touched |= split.touched
        merge_prim = stage.GetPrimAtPath(Sdf.Path(split.merge))
        if merge_prim.IsValid():
            live[split.merge] = merge_prim
    touched |= restore_exec_wires(stage, scene, live, chunks, movable, scope, group_of)
    return touched


def split_long_chains(stage: Usd.Stage, scene, prims: dict, chunks: dict, seeds=None, is_locked=None,
                      group_of=None, nest=None) -> set[str]:
    """Rewire the long exec chains a layout pass reaches as short branches into a Merge.

    What L does before it lays out (split_chains): the scene cooks the same, the
    chains are shorter. The caller recooks the context afterwards, as after any rewire.

    Args:
        stage: The stage to author on.
        scene: The scene the chunks live in.
        prims: Maps prim path to prim, every node of the graph.
        chunks: Maps prim path to live chunk.
        seeds: As for engine.layout_graph: only the chains of these nodes and what they connect to.
        is_locked: Takes a prim path and returns whether its node must not change.
        group_of: Takes a prim path and returns the backdrop it sits in; a chain is not
            split across backdrops.
        nest: The context a new Merge goes into, from `engine.nest_target`.

    Returns:
        Prim paths of every chunk whose wiring changed, the Merges' included.
    """
    if scene is None or not prims:
        return set()
    return split_chains(stage, scene, prims, chunks, scope=engine.layout_reach(prims, seeds), is_locked=is_locked,
                        group_of=group_of, nest=nest)
