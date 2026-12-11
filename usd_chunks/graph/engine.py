"""The node graph as data: nodes, ports and edges, with no toolkit attached.

It depends on `chunk_naming` for the chunk vocabulary and on `chunk_stage` for the live
session a disconnect keeps in step.

`chunk_qt_nodegraph` grew the graph *model* and the Qt *view* together, but only
superficially -- the connection logic reads three fields off a port item, and the port
typing is pure functions over `Sdf.ValueTypeNames` and the param classes. Everything this
module needs (`chunk_stage`, `chunk_core`, `chunk`, `chunk_notice`, `chunk_registry`,
`chunk_flags`) imports zero Qt, so the model can be lifted out whole.

What that buys, in the order it pays off:

- **A second frontend.** Flet, ImGui, QML, a Houdini panel or a web view can render the
  same graph without reimplementing what a port is or which wires are legal.
- **An offline port schema.** "What ports does this chunk have, and of what type" becomes
  answerable from `main()` alone -- no stage, no window -- which is the catalog an agent
  needs to compose a network, and the metadata a marketplace listing can advertise.
- **Headless connection validity.** Whether a wire is legal can be answered before
  anything cooks, so an agent-authored graph is validated rather than merely plausible.

The split is deliberately *identity, not geometry*: this module says a port exists, what it
is called and what type it carries. Where the dot lands on screen stays with the view,
because in Qt that derives from live widget geometry.
"""
from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pxr import Gf, Sdf, Usd

from usd_chunks import chunk_core as core
from usd_chunks import chunk_utils
from usd_chunks import chunk_naming, chunk_registry
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.graph import backdrops, branches
from usd_chunks.graph import layout as chunk_graph_layout
from usd_chunks import chunk_stage

if TYPE_CHECKING:  # pragma: no cover -- typing only: chunk_scene imports this module
    from usd_chunks import chunk_scene

logger = logging.getLogger(__name__)

#: Port types. Tokens rather than an enum because they are already persisted as strings in
#: the Qt view's colour table and read by name in ~40 places.
PORT_EXEC = "exec"
PORT_FLOAT = "float"
PORT_INT = "int"
PORT_BOOL = "bool"
PORT_STRING = "string"
PORT_COLOR = "color"
PORT_VECTOR = "vector"

INPUTS_PREFIX = chunk_naming.INPUTS_PREFIX
EXEC_INPUT = chunk_naming.EXEC_INPUT
EXEC_OUTPUT = chunk_naming.EXEC_OUTPUT
CHUNKS_ROOT = chunk_naming.CHUNKS_ROOT

#: The prim type a chunk is, and the root scope, both taken from chunk_stage rather than
#: spelled out again -- renaming either there should not leave the graph quietly finding
#: nothing. Bound directly, not via getattr with a fallback: a fallback would paper over
#: exactly the rename it is supposed to catch.
CHUNK_TYPENAME = chunk_naming.CHUNK_PRIM_TYPENAME
CHUNK_TYPE_ATTR = chunk_naming.CHUNK_TYPE_ATTR

#: Chunk prims are found with this rather than the default predicate: a disabled chunk is
#: an INACTIVE prim and still belongs on the graph, drawn greyed.
INCLUDE_INACTIVE = Usd.PrimIsDefined & ~Usd.PrimIsAbstract


def sdf_to_port_type(sdf_type_name) -> str:
    """A USD attribute type as the port token that carries it."""
    if sdf_type_name in (Sdf.ValueTypeNames.Color3f, Sdf.ValueTypeNames.Color4f):
        return PORT_COLOR
    if sdf_type_name in (Sdf.ValueTypeNames.Bool,):
        return PORT_BOOL
    if sdf_type_name in (Sdf.ValueTypeNames.String, Sdf.ValueTypeNames.Token,
                         Sdf.ValueTypeNames.Asset):
        return PORT_STRING
    if sdf_type_name in (Sdf.ValueTypeNames.Int, Sdf.ValueTypeNames.Int2,
                         Sdf.ValueTypeNames.Int3, Sdf.ValueTypeNames.Int4):
        return PORT_INT
    if sdf_type_name in (Sdf.ValueTypeNames.Float2, Sdf.ValueTypeNames.Float3,
                         Sdf.ValueTypeNames.Float4):
        return PORT_VECTOR
    return PORT_FLOAT


def iter_connectable_params(obj: core.ChunkCommon):
    """Every param that has a port, recursing into groups. A vector counts as one param.

    Args:
        obj: The chunk or group to walk.

    Yields:
        Each connectable param, in the order the chunk declares them.
    """
    for param in obj.get_my_params():
        if isinstance(param, (core.ChunkParamBase, core.ChunkVectorBase)):
            if param_port_type(param) is not None:
                yield param
        else:
            yield from iter_connectable_params(param)


def iter_all_vectors(obj: core.ChunkCommon):
    """Every ChunkVectorBase under a chunk or group."""
    for param in obj.get_my_params():
        if isinstance(param, core.ChunkVectorBase):
            yield param
        elif not isinstance(param, core.ChunkParamBase):
            yield from iter_all_vectors(param)


def param_port_type(param) -> str | None:
    """The port type for a param's evaluate_type().

    Args:
        param: The param or vector to type.

    Returns:
        A PORT_* token, or None if the param gets no port (buttons, labels, ...).
    """
    param_type = param.evaluate_type()
    # Compared with ==: VECTOR | FLOAT_SLIDER also contains every bit of COLOR_PICKER.
    if param_type == ChunkFlags.ParamType.COLOR_PICKER:
        return PORT_COLOR
    if ChunkFlags.ParamType.VECTOR in param_type:
        return PORT_VECTOR
    if ChunkFlags.ParamType.BOOL in param_type:
        return PORT_BOOL
    if ChunkFlags.ParamType.STRING in param_type and param_type != ChunkFlags.ParamType.LABEL:
        return PORT_STRING
    if ChunkFlags.ParamType.INT in param_type:
        return PORT_INT
    if ChunkFlags.ParamType.FLOAT in param_type:
        return PORT_FLOAT
    return None


@dataclass(frozen=True)
class PortRef:
    """One connection point: which node, which attribute, what it carries.

    `attr_path` is the full `/path/to/prim.inputs:name`, which is what the Qt view already
    keys its port items by and what a connection in USD names -- so a frontend can round
    trip through this without inventing an identifier scheme of its own.
    """

    node_path: str
    attr_path: str
    port_type: str
    is_input: bool
    #: The exact param the port stands for, when the view knows it. A list-group row has the
    #: same attribute name as its template and as every other row, so the name alone would
    #: wire the template -- which no widget shows -- instead of the row that was dragged to.
    param: Any = field(default=None, compare=False, repr=False)

    @property
    def name(self) -> str:
        """The bare param name, which is what a label shows."""
        return self.attr_path.rsplit(":", 1)[-1]

    @property
    def param_name(self) -> str:
        """The name get_param answers to, namespaces included.

        A param inside a page group is `inputs:Base:base_color` in USD and `Base.base_color`
        to the chunk. `name` is the last segment and is right for a label; it is wrong for
        a lookup, which is why both exist.

        Qt is inconsistent about this: its connect path uses the last segment while its
        disconnect path uses the dotted form, so one of the two is wrong for a grouped param.
        Unifying the two call sites is the fix; changing what either one resolves to is a
        separate decision.
        """
        suffix = self.attr_path.split(".", 1)[-1]
        for prefix in ("inputs:", "outputs:"):
            if suffix.startswith(prefix):
                return suffix[len(prefix):].replace(":", ".")
        return suffix.replace(":", ".")

    @property
    def is_exec(self) -> bool:
        """Whether this is an exec port rather than a typed param port."""
        suffix = self.attr_path.split(".", 1)[-1]
        return chunk_naming.is_exec_input_name(suffix) or suffix == EXEC_OUTPUT


@dataclass(frozen=True)
class EdgeRef:
    """One wire, named by the attributes at each end.

    A connection in USD is owned by the CONSUMER -- the downstream `inputs:` attribute
    holds the path of what feeds it -- but it is drawn from the producer's output dot. The
    source path here is already rewritten to `outputs:`, so a view can render it directly.
    """

    src_attr_path: str
    dst_attr_path: str
    is_exec: bool
    expression: str | None = None

    @property
    def src_node_path(self) -> str:
        """Prim path of the node the wire comes from."""
        return self.src_attr_path.split(".", 1)[0]

    @property
    def dst_node_path(self) -> str:
        """Prim path of the node the wire goes into."""
        return self.dst_attr_path.split(".", 1)[0]


@dataclass(frozen=True)
class NodeHelp:
    """What a node's "?" shows about the module it was made from -- see node_help.

    Data, not markup: each frontend lays it out its own way. `text` is for one that only
    has plain text.
    """

    description: str
    # (label, comma-joined items), only for the lists the module fills in.
    needs: tuple[tuple[str, str], ...]
    # "category / module", "" when neither is set.
    source: str

    @property
    def text(self) -> str:
        """All of it as plain text, a blank line between the parts."""
        parts = [self.description, "\n".join(f"{label}: {items}" for label, items in self.needs),
                 self.source]
        return "\n\n".join(p for p in parts if p)


def resolve_graph_nodes(stage: Usd.Stage, root_path: str = CHUNKS_ROOT) -> list[Usd.Prim]:
    """The chunk prims that are nodes of the graph rooted at `root_path`.

    Inactive prims are included: a disabled chunk stays on the graph, greyed, rather than
    vanishing and taking its wires with it.

    Args:
        stage: The stage to read.
        root_path: Prim path of the context whose direct children are the nodes.

    Returns:
        The Chunk-typed children of `root_path`, or an empty list if it does not exist.
    """
    root = stage.GetPrimAtPath(Sdf.Path(root_path))
    if not root or not root.IsValid():
        return []
    return [prim for prim in root.GetFilteredChildren(INCLUDE_INACTIVE)
            if prim.GetTypeName() == CHUNK_TYPENAME]


def iter_ports(prim: Usd.Prim, chunk=None) -> list[PortRef]:
    """Every port a node presents: the exec pair, then one in/out pair per typed param.

    Works from the prim alone. When a chunk object is given, ports are typed from its params
    instead.

    Args:
        prim: The node's chunk prim.
        chunk: The live chunk object for the prim, if there is one.

    Returns:
        The node's ports, exec pair first.
    """
    if not prim or not prim.IsValid():
        return []
    path = str(prim.GetPath())
    ports: list[PortRef] = [
        PortRef(path, f"{path}.{EXEC_INPUT}", PORT_EXEC, True),
        PortRef(path, f"{path}.{EXEC_OUTPUT}", PORT_EXEC, False),
    ]

    # Extra exec slots: a merge grows inputs:chunk1, chunk2 ... as branches are wired.
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name != EXEC_INPUT and chunk_naming.is_exec_input_name(name):
            ports.append(PortRef(path, f"{path}.{name}", PORT_EXEC, True))

    if chunk is not None:
        for param in iter_connectable_params(chunk):
            port_type = param_port_type(param)
            ports.append(PortRef(path, f"{path}.inputs:{param.name}", port_type, True))
            ports.append(PortRef(path, f"{path}.outputs:{param.name}", port_type, False))
        return ports

    # No chunk: fall back to whatever USD declares, typed from the attribute.
    #
    # Both directions per param, not just the one that happens to be authored. A param is
    # connectable either way, and USD only carries the side that has a value or a
    # connection -- so a node feeding its primpath_location downstream has inputs: on disk
    # and no outputs: at all. Deriving ports from the attributes alone then loses the port
    # the wire starts at, and the wire silently does not draw.
    seen = {p.attr_path for p in ports}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name in (EXEC_INPUT, EXEC_OUTPUT) or chunk_naming.is_exec_input_name(name):
            continue
        if not (name.startswith("inputs:") or name.startswith("outputs:")):
            continue
        bare = name.split(":", 1)[1]
        port_type = sdf_to_port_type(attr.GetTypeName())
        for prefix, is_input in (("inputs:", True), ("outputs:", False)):
            attr_path = f"{path}.{prefix}{bare}"
            if attr_path not in seen:
                seen.add(attr_path)
                ports.append(PortRef(path, attr_path, port_type, is_input))
    return ports


def build_edges(prims: dict[str, Usd.Prim], chunks: dict | None = None,
                show_param_edges: bool = True) -> list[EdgeRef]:
    """Every wire between the given nodes, read off USD.

    Args:
        prims: Maps prim path to prim. A connection pointing outside this set (a node in
            another context, or one already deleted) is dropped rather than drawn into
            nothing.
        chunks: Maps prim path to live chunk, used to type param ports.
        show_param_edges: False returns exec wires only.

    Returns:
        One EdgeRef per wire.
    """
    chunks = chunks or {}
    edges: list[EdgeRef] = []
    for path, prim in prims.items():
        if not prim or not prim.IsValid():
            continue
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if not name.startswith("inputs:"):
                continue
            is_exec = chunk_naming.is_exec_input_name(name)
            if not is_exec and not show_param_edges:
                continue

            expression = None
            chunk = chunks.get(path)
            if chunk is not None:
                try:
                    param = chunk.get_param(name[len("inputs:"):])
                    raw = getattr(param, "raw_value", None) if param else None
                    if isinstance(raw, str) and chunk_utils.has_expression(raw):
                        expression = raw
                except Exception:
                    expression = None

            for conn in attr.GetConnections():
                if str(conn.GetPrimPath()) not in prims:
                    continue
                # Drawn from the producer's OUTPUT dot even though the connection names
                # whatever attribute the consumer was wired to.
                src = str(conn).replace(".inputs:", ".outputs:", 1)
                edges.append(EdgeRef(src, f"{path}.{name}", is_exec, expression))
    return edges


def build_adjacency(edges: list[EdgeRef], exec_only: bool = True) -> dict[str, list[str]]:
    """{node path: [downstream node paths]} -- the shape a layout or a walk wants."""
    out: dict[str, list[str]] = {}
    for edge in edges:
        if exec_only and not edge.is_exec:
            continue
        out.setdefault(edge.src_node_path, []).append(edge.dst_node_path)
    return out


#: Where a node sits and how big it is, as UsdUINodeGraphNodeAPI records it. Position lives
#: in USD rather than in a per-frontend save file precisely so that two frontends showing
#: the same stage show the same graph -- move a node in Qt and the Flet view agrees.
POS_ATTR = "ui:nodegraph:node:pos"
SIZE_ATTR = "ui:nodegraph:node:size"

DEFAULT_NODE_SIZE = (200.0, 90.0)


def node_position(prim: Usd.Prim, default: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    """The node position USD stores for a prim, or `default` if none is authored."""
    attr = prim.GetAttribute(POS_ATTR)
    value = attr.Get() if attr and attr.HasAuthoredValue() else None
    return (float(value[0]), float(value[1])) if value is not None else default


def graph_position(prim: Usd.Prim | None) -> tuple[float, float]:
    """A prim's node position in CANVAS space: USD is Y-up, a canvas is Y-down.

    node_position returns what USD stores; this returns what a graph draws. The flip is
    defined once here so that every canvas frontend renders the same file the same way up.

    Args:
        prim: The node's chunk prim.

    Returns:
        (x, y) with Y pointing down, or (0, 0) for a missing prim.
    """
    if prim is None or not prim.IsValid():
        return (0.0, 0.0)
    x, y = node_position(prim)
    return (x, -y)


def node_size(prim: Usd.Prim, default: tuple[float, float] = DEFAULT_NODE_SIZE) -> tuple[float, float]:
    """The node size USD stores for a prim, or `default` if none is authored."""
    attr = prim.GetAttribute(SIZE_ATTR)
    value = attr.Get() if attr and attr.HasAuthoredValue() else None
    return (float(value[0]), float(value[1])) if value is not None else default


#: estimated_node_size's numbers, fitted to Qt node bodies measured in usdview (2026-11-05,
#: 32 nodes of 22 chunk types, most within 10 %): pixels for the header, per param row, per
#: group heading and per vector part. A text box is about as tall as eight rows.
_EST_WIDTH, _EST_BASE, _EST_ROW, _EST_GROUP, _EST_VECTOR_PART, _EST_TEXT_ROWS = 260.0, 76.0, 22.0, 30.0, 24.0, 8


def estimated_node_size(chunk: core.ChunkCommon) -> tuple[float, float]:
    """About how big the Qt graph draws chunk's node, with no widget to measure.

    Args:
        chunk: The chunk.

    Returns:
        (width, height).
    """
    def height(container) -> float:
        total = 0.0
        for p in container.get_my_params():
            if p.has_state(ChunkFlags.State.HIDDEN):
                continue
            if isinstance(p, core.ChunkVectorBase):
                total += _EST_ROW + _EST_VECTOR_PART * len(p.get_my_params())
            elif isinstance(p, core.ChunkGroupBase):
                total += _EST_GROUP
                if not p.has_state(ChunkFlags.State.COLLAPSED):
                    total += height(p)
            elif isinstance(p, core.ChunkParamBase) and p.get_type() == ChunkFlags.ParamType.TEXTEDIT:
                total += _EST_ROW * _EST_TEXT_ROWS
            else:
                total += _EST_ROW
        return total

    return _EST_WIDTH, _EST_BASE + height(chunk)


def node_label(prim: Usd.Prim) -> str:
    """The text a node's header shows: the prim name."""
    return prim.GetName()


def node_kind(prim: Usd.Prim) -> str:
    """The chunk module a node was made from, or "" if the prim does not say."""
    attr = prim.GetAttribute("info:chunkType")
    return str(attr.Get()) if attr and attr.Get() else ""


def node_help(chunk) -> NodeHelp | None:
    """What a node's "?" badge shows: its module's description, what it requires (only the
    lists it fills in), then its category and module.

    Args:
        chunk: The chunk the node draws.

    Returns:
        The help, or None when the module documents and requires nothing (no badge then).
    """
    cfg = chunk.get_config() if hasattr(chunk, "get_config") else None
    if cfg is None:
        return None
    description = chunk_registry.clean_description(cfg.description)
    needs = tuple((label, ", ".join(items)) for label, items in (
        ("Requirements", cfg.requirements),
        ("Optional", getattr(cfg, "optional_requirements", None) or []),
        ("Required modules", cfg.required_modules)) if items)
    if not description and not needs:
        return None
    source = " / ".join(s for s in (cfg.category, cfg.module) if s)
    return NodeHelp(description, needs, source)


def search_nodes(prims: dict[str, Usd.Prim], query: str, names: bool = True, types: bool = True) -> list[str]:
    """The nodes matching query, best first -- what the graph's search steps through.

    A node answers to its name and, more weakly, to its chunk type: "scatter" finds every
    Scatter Points node, and a node named "Scatter" first. Ranked as the chunk menu ranks
    (chunk_registry.match_score); nodes that match equally well go top to bottom, then
    left to right, as they sit on the canvas.

    Args:
        prims: Maps prim path to chunk prim, for the nodes in view.
        query: What was typed.
        names: Match node names.
        types: Match chunk types.

    Returns:
        The matching prim paths, best first; empty for an empty query, or with both off.
    """
    scored = []
    for path, prim in prims.items():
        label = node_label(prim) if names else ""
        kinds = (node_kind(prim),) if types else ()
        if score := chunk_registry.match_score(query, label, kinds):
            x, y = graph_position(prim)
            scored.append((-score, y, x, path))
    scored.sort()
    return [s[-1] for s in scored]


def is_disabled(prim: Usd.Prim) -> bool:
    """A disabled chunk is an inactive prim; it stays on the graph, drawn greyed."""
    return not prim.IsActive()


def read_graph(stage: Usd.Stage, root_path: str = CHUNKS_ROOT, chunks: dict | None = None):
    """Everything a view needs to draw one context: nodes, their ports, and the wires.

    A frontend calls this and then only draws -- no USD walking, no port typing, no
    connection rules of its own.

    Args:
        stage: The stage to read.
        root_path: Prim path of the context to read.
        chunks: Maps prim path to live chunk, used to type param ports.

    Returns:
        (prims_by_path, {path: [PortRef]}, [EdgeRef]).
    """
    prims = {str(p.GetPath()): p for p in resolve_graph_nodes(stage, root_path)}
    chunks = chunks or {}
    ports = {path: iter_ports(prim, chunks.get(path)) for path, prim in prims.items()}
    return prims, ports, build_edges(prims, chunks)


def contexts(stage: Usd.Stage) -> list[str]:
    """Every prim path holding Chunk prims, outermost first.

    A chunkgroup is both a node in its parent's graph and a graph of its own, so a file has
    several of these and they nest.

    The search is seeded with CHUNKS_ROOT plus any Chunk prim sitting directly at the
    stage's root. A tab context's prim_path can be authored anywhere, and one set to a
    root-level path (say "/Tab1") puts every chunk under it with no /chunks intermediate at
    all; seeding from CHUNKS_ROOT alone would never discover that tab or anything in it.

    Args:
        stage: The stage to search.

    Returns:
        Context prim paths, outermost first.
    """
    root_level = [str(p.GetPath())
                  for p in stage.GetPseudoRoot().GetFilteredChildren(INCLUDE_INACTIVE)
                  if p.GetTypeName() == CHUNK_TYPENAME]
    found, pending = [], [CHUNKS_ROOT] + root_level
    while pending:
        root = pending.pop(0)
        nodes = resolve_graph_nodes(stage, root)
        if not nodes:
            continue
        found.append(root)
        pending += [str(p.GetPath()) for p in nodes]
    return found


def default_context(stage: Usd.Stage) -> str:
    """The innermost context on the outermost chain -- which graph to open.

    A file whose top level holds nothing but one chunkgroup is asking to be opened inside
    it, the same way double-clicking that group in Qt dives into it. Every frontend needs
    this the moment it opens a file it did not author: `add_chunk` routes a context-less
    chunk into the scene's default chunkgroup, so a network read back at CHUNKS_ROOT shows
    one group and none of the work.

    Args:
        stage: The stage being opened.

    Returns:
        Prim path of the context to show first.
    """
    available = contexts(stage)
    context = available[0] if available else CHUNKS_ROOT
    while True:
        nodes = resolve_graph_nodes(stage, context)
        if len(nodes) == 1 and str(nodes[0].GetPath()) in available:
            context = str(nodes[0].GetPath())
            continue
        return context


def can_connect(a: PortRef, b: PortRef) -> bool:
    """Whether a wire between these two ports is legal.

    The types must match exactly, one end must be an input and the other an output, and
    they cannot belong to the same node. Exact rather than convertible: an int into a float
    port looks harmless and the param system would coerce it, but the Qt view refuses it,
    and an engine more permissive than any frontend would let one frontend author graphs
    another considers invalid.

    Args:
        a: One end of the proposed wire.
        b: The other end, in either order.

    Returns:
        True if the two may be wired together.
    """
    if a.port_type != b.port_type:
        return False
    if a.is_input == b.is_input:
        return False
    return a.node_path != b.node_path


# ---------------------------------------------------------------------------
# Mutating operations
#
# These author USD and return a GraphChange saying what moved. They deliberately do NOT
# redraw, recook or touch a view: that is the caller's business, and keeping it out is what
# lets the same op serve a Qt scene and a Flet canvas.


@dataclass
class GraphChange:
    """What a mutation touched, so a view can react without re-deriving it.

    `touched_nodes` holds prim paths whose chunk may need recooking -- the caller maps them
    back to chunk objects, because which of them matter depends on the active view.
    """

    edges_dirty: bool = True
    touched_nodes: set[str] = None
    exec_changed: bool = False
    #: Set when the wire was authored but its expression could not be written -- the
    #: connection stands, the value will not resolve through it until the text is fixed.
    expression_error: str = ""

    def __post_init__(self):
        """Give each instance its own empty `touched_nodes` set."""
        if self.touched_nodes is None:
            self.touched_nodes = set()


def _clear_connections(stage: Usd.Stage, attr: Usd.Attribute) -> None:
    """Clear a connection wherever an opinion for it exists, not just in the edit layer.

    A connection may have been authored under a different Edit Target, or before any Edit
    Target chunk ran; clearing only the current layer silently no-ops and leaves the
    original opinion composed in as a stale, seemingly undeletable wire.

    Delegates to ChunkStageSync when a session is live, because that path also keeps the
    session's own bookkeeping in step. Without one it does the work itself -- ChunkStageSync
    returns silently when uninitialised, so a frontend that reads a stage rather than
    joining a session got a disconnect that reported success and changed nothing.
    """
    sync = chunk_stage.ChunkStageSync()
    if getattr(sync, "initialized", False) and getattr(sync, "_stage", None) is stage:
        sync.clear_attr_connections(attr)
        return
    for layer in stage.GetLayerStack(includeSessionLayers=True):
        spec = layer.GetAttributeAtPath(attr.GetPath())
        if spec and spec.connectionPathList.explicitItems:
            with Usd.EditContext(stage, layer):
                attr.ClearConnections()


def set_param_visibly(chunk_obj, param, value) -> None:
    """Set a param's value so its widget hears about it, even on a blocked chunk.

    A chunk created by dropping a wire into empty space is blocked the moment it is made
    (view-driven execution: nothing is wired to it yet), and a blocked chunk suppresses its
    own param notices -- so a deferred connect could author the expression, have it resolve
    correctly, and still leave the field on the node showing nothing at all.

    Unblocking for the write is what makes the widget update, and `_executing` is what keeps
    that from running the module: set_blocked suppresses per-param VALUE_CHANGED notices as
    well as execution, while _executing suppresses only chunk_notice's reserved
    module.execute() dispatch.

    Args:
        chunk_obj: The chunk that owns `param`.
        param: The param to set.
        value: The new value.
    """
    # getattr, not a bare call: in Qt this only ever saw a real ChunkBase, but connect()
    # is handed whatever the caller's chunk dict holds. An object that cannot be blocked
    # does not need any of the dance below.
    is_blocked = getattr(chunk_obj, "is_blocked", None)
    if not callable(is_blocked) or not is_blocked():
        param.value = value
        return
    prev_executing = getattr(chunk_obj, "_executing", False)
    chunk_obj._executing = True
    chunk_obj.set_blocked(False)
    try:
        param.value = value
    finally:
        chunk_obj.set_blocked(True)
        chunk_obj._executing = prev_executing


def is_list_row(param) -> bool:
    """Whether param is a row of a list group rather than a param of its own."""
    return isinstance(param, core.ProxyParam)


def _write_wire_expression(src: PortRef, dst: PortRef, chunks: dict) -> str:
    """Write the @Node.param@ expression a typed wire stands for onto its destination param.

    A param that validates its value can reject the text (a prim-path LineEdit wants a real
    path). The wire stands either way, so the error is returned for the view to show.

    Returns:
        The error text, or "" if none.
    """
    dst_chunk = chunks.get(dst.node_path)
    if dst_chunk is None:
        return ""
    param = dst.param if dst.param is not None else dst_chunk.get_param(dst.name)
    if param is None:
        return ""
    src_node_name = Sdf.Path(src.attr_path).GetPrimPath().name
    # A row shares its template's name, so it is read by index; the bare name would read
    # the template, which no widget shows and nothing moves.
    src_name = (core.list_row_ref(src.param) if is_list_row(src.param) else None) or src.name
    try:
        set_param_visibly(dst_chunk, param, f"@{src_node_name}.{src_name}@")
    except Exception as exc:  # noqa: BLE001 -- the wire stands either way
        return f"{type(exc).__name__}: {exc}"
    return ""


def connect(stage: Usd.Stage, a: PortRef, b: PortRef, chunks: dict | None = None) -> GraphChange | None:
    """Wire two ports.

    Order does not matter: whichever end is the input becomes the destination, since a USD
    connection is owned by the consumer.

    Args:
        stage: The stage to author on.
        a: One end of the wire.
        b: The other end.
        chunks: Maps prim path to live chunk; a param wire also authors an expression on
            the destination chunk.

    Returns:
        What changed, or None if the pair is not connectable.
    """
    if not can_connect(a, b):
        return None
    chunks = chunks or {}
    src, dst = (b, a) if a.is_input else (a, b)

    if is_list_row(dst.param):
        # Every row shares its template's attribute name, so a row has no attribute of its
        # own to hold a connection. Its wire is the expression text alone, which
        # chunk_stage saves per row with the list's array.
        return GraphChange(touched_nodes={dst.node_path},
                           expression_error=_write_wire_expression(src, dst, chunks))

    dst_attr = stage.GetAttributeAtPath(Sdf.Path(dst.attr_path))
    if not (dst_attr and dst_attr.IsValid()):
        # An unconnected node has no inputs:chunk attribute yet -- it is created on first
        # wiring rather than up front, so it has to be created here.
        prim = stage.GetPrimAtPath(Sdf.Path(dst.attr_path).GetPrimPath())
        if not prim.IsValid():
            return None
        # Typed like the param, not as text: the wire's expression is text, but it goes
        # beside a number attribute's value (chunk_utils.store_expression_text), and a
        # String attr made here refused every plain number typed in once the wire was gone.
        if dst.port_type == PORT_EXEC:
            sdf_type = Sdf.ValueTypeNames.Token
        else:
            sdf_type = (dst.param is not None and chunk_stage.param_sdf_type(dst.param)) \
                or Sdf.ValueTypeNames.String
        dst_attr = prim.CreateAttribute(dst.attr_path.rsplit(".", 1)[-1], sdf_type, custom=False)
        if not dst_attr.IsValid():
            return None

    # An exec connection references outputs:chunk; a typed param connection references the
    # source's INPUTS:param, not its outputs -- the output dot is a drawing convention, the
    # connection names where the value actually lives.
    if src.port_type == PORT_EXEC:
        src_conn_path = Sdf.Path(src.attr_path)
    else:
        src_conn_path = Sdf.Path(src.attr_path.replace(".outputs:", ".inputs:", 1))

    # Bookkeeping follows the Edit Target: update in place where a spec already exists,
    # otherwise resolve where a new one belongs, rather than trusting the ambient target.
    home = chunk_utils.get_attr_home_layer(dst_attr)
    target = home or chunk_utils.get_bookkeeping_layer(stage, chunks.get(dst.node_path))
    with Usd.EditContext(stage, target):
        dst_attr.SetConnections([src_conn_path])

    # A typed wire also writes the expression that makes the value resolve at runtime.
    expression_error = _write_wire_expression(src, dst, chunks) if src.port_type != PORT_EXEC else ""
    return GraphChange(touched_nodes={dst.node_path},
                       exec_changed=src.port_type == PORT_EXEC,
                       expression_error=expression_error)


def disconnect(stage: Usd.Stage, port: PortRef, prims: dict, chunks: dict | None = None,
               heal: bool = True) -> GraphChange:
    """Clear a port's connections, healing the exec chain across the gap.

    Detaching a node from the middle of an exec chain rewires its successor to its
    predecessor, so removing one node does not sever everything downstream of it.

    Args:
        stage: The stage to author on.
        port: The port whose connections are cleared.
        prims: Maps prim path to prim for the nodes in view.
        chunks: Maps prim path to live chunk.
        heal: False cuts just the one wire. That is what dragging a wire off an input
            means: healing there would take A -> B -> View, rewire View to A and leave B
            dangling, so the wire the user pulled off would look like it had jumped onto
            the next node down the chain.

    Returns:
        What changed.
    """
    chunks = chunks or {}
    touched = {port.node_path}
    if port.is_input and is_list_row(port.param):
        # A row's wire is only its expression (see connect).
        port.param.value = port.param.default_value
        return GraphChange(touched_nodes=touched)

    attr = stage.GetAttributeAtPath(Sdf.Path(port.attr_path))
    if not (attr and attr.IsValid()):
        # No attr under the port's own name: a wire typed into a param in a group is only
        # its expression, connected on inputs:<group>:<name>. Resetting the param drops it.
        if port.port_type != PORT_EXEC and port.is_input and _unwire_param(port, chunks):
            return GraphChange(touched_nodes=touched)
        return GraphChange(edges_dirty=False, touched_nodes=set())

    if port.port_type == PORT_EXEC and heal:
        out_attr_path = f"{port.node_path}.{EXEC_OUTPUT}"
        for path, prim in prims.items():
            # Every exec slot, not only inputs:chunk -- a merge fed through slot 2 is just
            # as much a successor, and skipping it would leave that slot pointing at a node
            # the user just detached.
            for succ_attr in chunk_naming.iter_exec_inputs(prim):
                if not any(str(c) == out_attr_path for c in succ_attr.GetConnections()):
                    continue
                predecessors = attr.GetConnections()
                if predecessors:
                    succ_attr.SetConnections(list(predecessors))
                else:
                    succ_attr.ClearConnections()
                touched.add(path)
                break

    _clear_connections(stage, attr)

    if port.port_type != PORT_EXEC and port.is_input:
        _unwire_param(port, chunks, always=True)

    return GraphChange(touched_nodes=touched, exec_changed=port.port_type == PORT_EXEC)


MERGE_MODULE = "merge"


def _feeds(stage: Usd.Stage, upstream: str, node: str) -> bool:
    """Whether upstream reaches node through any wire, exec or data."""
    seen, todo = set(), [node]
    while todo:
        path = todo.pop()
        if path == upstream:
            return True
        if path in seen:
            continue
        seen.add(path)
        prim = stage.GetPrimAtPath(Sdf.Path(path))
        if not prim.IsValid():
            continue
        for attr in prim.GetAttributes():
            if attr.GetName().startswith(INPUTS_PREFIX):
                todo.extend(str(conn.GetPrimPath()) for conn in attr.GetConnections())
    return False


def join_merge(stage: Usd.Stage, scene, merge: str, branches,
               at: int | None = None) -> tuple[GraphChange | None, str]:
    """Wire branches into a Merge, in the order given.

    What dropping exec wires on a Merge means -- one, or one from each selected node. By
    default they go in after the slots already wired, so the branches that were there keep
    their strength. A branch that is the Merge, already feeds it, or is fed by it (a loop)
    is left out and the rest still go in.

    Args:
        stage: The stage to author on.
        scene: The scene the chunks live in.
        merge: Prim path of the Merge.
        branches: Prim paths of the chunks to join, strongest first.
        at: The slot the first of them takes instead, the branches from there on each
            moving down to make room: they outrank what was in that slot and below.

    Returns:
        (what changed, error message); the change is None and the message says why when
        not one branch was wired.
    """
    prim = stage.GetPrimAtPath(Sdf.Path(merge))
    if not chunk_stage.is_merge_prim(prim):
        return None, "that is not a Merge"
    slots = [[str(c.GetPrimPath()) for c in a.GetConnections()]
             for a in chunk_naming.iter_exec_inputs(prim) if a.GetConnections()]
    fed = {path for slot in slots for path in slot}
    joined, error = [], "nothing to join"
    for branch in dict.fromkeys(branches):
        if branch == merge or branch in fed:
            error = "the chunk already feeds that Merge"
        elif _feeds(stage, merge, branch):
            error = "the chunk is downstream of that Merge; joining it in would make a loop"
        else:
            joined.append(branch)
    if not joined:
        return None, error
    start = len(slots) if at is None else max(0, min(at, len(slots)))
    # Rewritten from start down: the joined branches, then whatever they pushed down.
    for index, sources in enumerate([[b] for b in joined] + slots[start:], start):
        for n, source in enumerate(sources):
            chunk_stage.connect_exec(stage, scene, source, merge,
                                     input_name=chunk_naming.exec_input_name(index), append=n > 0)
    return GraphChange(touched_nodes={merge, *joined}, exec_changed=True), ""


def merge_into_wire(stage: Usd.Stage, scene, wire: EdgeRef, branch, usd_pos,
                    nest=None) -> tuple[GraphChange | None, str]:
    """Join a branch into an exec wire A -> B through a Merge: A and branch -> Merge -> B.

    What dropping a node's exec output onto a wire means. The branch goes in below A, so
    it wins over A the way a node chained after A would: in a Merge the bottom slot is the
    strongest. A wire that already enters a Merge gets the branch in A's slot instead of a
    second Merge in front of it, A and the weaker slots moving up one.

    Args:
        stage: The stage to author on.
        scene: The scene the Merge is created in.
        wire: The exec wire dropped onto.
        branch: Prim path of the chunk whose exec output was dropped, or a list of them
            (strongest first) for wires dropped from several selected nodes at once. A
            chunk on the wire or downstream of it is left out.
        usd_pos: Where a new Merge goes, in USD coordinates.
        nest: The context to create it in, from `nest_target`.

    Returns:
        (what changed, error message); the change is None and the message says why when
        nothing was wired.
    """
    src, dst = wire.src_node_path, wire.dst_node_path
    if not wire.is_exec:
        return None, "only an exec wire takes a Merge"
    wanted, error = [], ""
    for path in ([branch] if isinstance(branch, str) else branch):
        if path in (src, dst):
            error = "the chunk is already on that wire"
        elif _feeds(stage, dst, path):
            error = "the chunk is downstream of that wire; joining it in would make a loop"
        else:
            wanted.append(path)
    if not wanted:
        return None, error or "nothing to join"

    dst_prim = stage.GetPrimAtPath(Sdf.Path(dst))
    if chunk_stage.is_merge_prim(dst_prim):
        slot_names = [a.GetName() for a in chunk_naming.iter_exec_inputs(dst_prim) if a.GetConnections()]
        name = Sdf.Path(wire.dst_attr_path).name
        return join_merge(stage, scene, dst, wanted,
                          at=slot_names.index(name) if name in slot_names else None)

    module = chunk_registry.ChunkRegistry().get_chunk_module(MERGE_MODULE)
    if module is None:
        return None, "no Merge chunk is registered"
    created, error = create_from_entry(
        scene, chunk_registry.MenuEntry(module=module, namespace=("Merge",)), usd_pos, nest)
    if error or not created:
        return None, error or "the Merge was not created"
    merge = chunk_stage.get_chunk_prim_path(created[0])

    chunk_stage.connect_exec(stage, scene, src, merge, input_name=chunk_naming.exec_input_name(0))
    joined, _ = join_merge(stage, scene, merge, wanted, at=0)
    # Swap A for the Merge in B's slot, leaving any other wire stacked on it in place.
    dst_attr = stage.GetAttributeAtPath(Sdf.Path(wire.dst_attr_path))
    src_conn = Sdf.Path(wire.src_attr_path)
    wanted = [Sdf.Path(f"{merge}.{EXEC_OUTPUT}") if c == src_conn else c
              for c in dst_attr.GetConnections()]
    home = chunk_utils.get_attr_home_layer(dst_attr)
    target = home or chunk_utils.get_bookkeeping_layer(stage, None)
    with Usd.EditContext(stage, target):
        dst_attr.SetConnections(wanted)
    chunk_stage.reconcile_edit_targets(stage, scene)
    return GraphChange(touched_nodes={merge, dst, *joined.touched_nodes}, exec_changed=True), ""


def swap_exec_slots(stage: Usd.Stage, a: PortRef, b: PortRef) -> GraphChange | None:
    """Swap what two exec input slots of one node are wired to.

    How a Merge's branches are reordered: slot order is what decides whose opinion wins.
    A wire dragged from one occupied slot to another lands as a swap, not a replace, which
    would drop the branch that was there.

    Args:
        stage: The stage to author on.
        a: One exec input slot.
        b: Another exec input slot of the same node.

    Returns:
        What changed, or None when the two are not both wired exec inputs of one node.
    """
    if a.node_path != b.node_path or a.attr_path == b.attr_path or not (a.is_exec and b.is_exec
                                                                        and a.is_input and b.is_input):
        return None
    attrs = [stage.GetAttributeAtPath(Sdf.Path(p.attr_path)) for p in (a, b)]
    if not all(attr and attr.IsValid() and attr.GetConnections() for attr in attrs):
        return None
    conns = [list(attr.GetConnections()) for attr in attrs]
    # Each slot keeps the layer it lives in; only what it points at changes.
    for attr, wanted in zip(attrs, reversed(conns)):
        home = chunk_utils.get_attr_home_layer(attr) or chunk_utils.get_bookkeeping_layer(stage, None)
        with Usd.EditContext(stage, home):
            attr.SetConnections(wanted)
    return GraphChange(touched_nodes={a.node_path}, exec_changed=True)


def _unwire_param(port: PortRef, chunks: dict, always: bool = False) -> bool:
    """Put the param behind an input port back to its default.

    Args:
        port: The input port.
        chunks: Maps prim path to live chunk.
        always: Reset it even when it holds no expression.

    Returns:
        True when the param was reset.
    """
    chunk = chunks.get(port.node_path)
    param = chunk.get_param(port.param_name) if chunk is not None else None
    if param is None:
        return False
    raw = getattr(param, "raw_value", None)
    if not (always or (isinstance(raw, str) and chunk_utils.has_expression(raw))):
        return False
    param.value = param.default_value
    return True


def iter_copyable_params(chunk: core.ChunkCommon):
    """`iter_connectable_params`, minus anything flagged State.HIDDEN or TRANSIENT.

    A HIDDEN param is a chunk module's own internal bookkeeping, never meant for a user to
    see or set directly -- e.g. chunks/usd/layer.py's _new_layer_id/_layer_name_used/
    _parent_layer_id, which cache identifiers for the anon Sdf.Layer *that specific chunk
    instance* created. Copying those verbatim onto a pasted chunk hands it the ORIGINAL
    instance's cached identifier; since that layer is still alive (Sdf.Layer.Find succeeds
    process-wide, not scoped to this chunk), the pasted chunk's own next execute() silently
    adopts and reuses the original's real layer object instead of creating an independent one
    of its own -- the two nodes end up secretly sharing state. Any chunk module using a
    HIDDEN param the same way has the identical hazard, so the exclusion lives at this
    shared, module-agnostic level rather than as a layer-specific special case.

    Deliberately a separate generator from `iter_connectable_params` itself (used elsewhere
    for port placement) rather than changing what that one yields -- copy/paste is the only
    caller that needs this narrower set.

    Args:
        chunk: The chunk or group to walk.

    Yields:
        Each param whose value a copy carries over.
    """
    for param in iter_connectable_params(chunk):
        # TRANSIENT is session state (see ParamFlags.TRANSIENT): a copy rebuilds its own.
        if param.has_state(ChunkFlags.State.HIDDEN) or chunk_stage.is_transient_param(param):
            continue
        yield param


def iter_chunk_param_paths(chunk: core.ChunkCommon, prefix: str = ""):
    """(dotted path, param) for everything under `chunk`, groups included."""
    for param in chunk.get_my_params():
        path = f"{prefix}{param.name}"
        yield path, param
        if isinstance(param, core.ChunkGroupBase):
            yield from iter_chunk_param_paths(param, f"{path}.")


# ---------------------------------------------------------------------------
# Clipboard
#
# The format a copied selection travels in, and the snapshot/restore logic around it.
# Moved here from chunk_qt_nodegraph, which is where it grew: none of it was ever Qt --
# the only toolkit reference was a QPointF holding a relative position, now a plain
# tuple. Both frontends share the model AND the module-level clipboard below, so a
# selection copied in one can be pasted in the other.
#
# What deliberately did NOT move is materialization. Qt defers wiring pasted edges
# through a QTimer because its proxy widgets are built in batches and the new nodes'
# ports do not exist yet; Flet builds its bodies synchronously and needs no such dance.
# The shape of a paste is toolkit business, the shape of a CLIPBOARD is not.
# ---------------------------------------------------------------------------

class ClipboardNode:
    """One copied chunk, as the clipboard stores it.

    Args:
        module_name: The chunk module to recreate it from.
        values: Param values in `iter_copyable_params` order.
        rel_pos: Position relative to the copied selection's top-left corner.
        children: A copied ChunkGroup's nested chunks.
        child_edges: The wiring between `children`.
        list_sizes: (param path, row count) for each of the chunk's list groups.
        lofts: (child index, inner attribute) for each param a group publishes.
        name: The name the chunk had.
        disabled: Whether the chunk was disabled.
        collapsed: Whether its node was collapsed.

    Attributes:
        module_name: The chunk module to recreate it from.
        name: The name the chunk had. A paste keeps it (made unique by add_chunk if it is
            still taken), so moving nodes into a group does not turn "Materials" back into
            "Python".
        values: Param values in `iter_copyable_params` order.
        list_sizes: How many rows each of the chunk's list groups held. Values alone are not
            enough: a freshly created chunk starts with zero rows, so there is nothing for
            the positional zip to pair them against and every row is silently dropped.
        rel_pos: Position relative to the copied selection's top-left corner.
        children: Only non-empty for a ChunkGroup: its nested sub-chunks, so copying,
            duplicating or cutting a group takes its whole contents along instead of
            pasting an empty group. A child's rel_pos is relative to the *group's own
            children's* top-left, not the top-level selection's.
        child_edges: The wiring between `children`.
        lofts: Params this group publishes on its own interface, as (child index, the inner
            attribute lofted). A loft is not a wire between two children, so it is not a
            ClipboardEdge: it points UP from a child to the group itself, and the copy has to
            re-loft rather than re-connect -- the pasted group has no such param until
            something lofts one.
        disabled: Whether the chunk was disabled.
        collapsed: Whether its node was collapsed; None when not recorded. A pasted node
            opened when its copy was collapsed came out several times taller than the copy,
            over whatever sat below it.
    """
    __slots__ = ("module_name", "values", "rel_pos", "children", "child_edges", "list_sizes",
                 "lofts", "name", "disabled", "collapsed")

    def __init__(
        self, module_name: str, values: list, rel_pos: tuple[float, float],
        children: list[ClipboardNode] | None = None,
        child_edges: list[ClipboardEdge] | None = None,
        list_sizes: list[tuple[str, int]] | None = None,
        lofts: list[tuple[int, str]] | None = None,
        name: str = "",
        disabled: bool = False,
        collapsed: bool | None = None,
    ):
        self.module_name = module_name
        self.name = name
        self.disabled = disabled
        self.collapsed = collapsed
        self.values = values
        self.list_sizes = list_sizes or []
        self.rel_pos = rel_pos
        self.children: list[ClipboardNode] = children or []
        self.child_edges: list[ClipboardEdge] = child_edges or []
        self.lofts: list[tuple[int, str]] = lofts or []


class ClipboardEdge:
    """A wire between two copied nodes, referenced by index into the node clipboard.

    Indices rather than prim paths: a not-yet-pasted node has no path at copy time, and
    paths change on every paste anyway.

    Args:
        src_index: Clipboard index of the node the wire comes from.
        src_attr: Source attribute in ChunkPortItem-suffix form ("outputs:chunk",
            "outputs:tx", ...), not raw Sdf connection-target form -- see
            `iter_prim_connections`.
        dst_index: Clipboard index of the node the wire goes into.
        dst_attr: Destination attribute, in the same suffix form ("inputs:tx", ...).
    """

    __slots__ = ("src_index", "src_attr", "dst_index", "dst_attr")

    def __init__(self, src_index: int, src_attr: str, dst_index: int, dst_attr: str):
        self.src_index = src_index
        self.src_attr = src_attr
        self.dst_index = dst_index
        self.dst_attr = dst_attr


def iter_prim_connections(prim: Usd.Prim):
    """Every real `inputs:*` connection on a prim, in ChunkPortItem suffix form for both ends.

    Independent of the "Show param connections" view toggle (unlike
    ChunkGraphScene._build_edges, which only builds what is currently drawn), since
    copy/paste needs every real connection, not just the visible ones. Takes a bare Usd.Prim
    rather than a ChunkNodeItem so it also works for a ChunkGroup's children, which have no
    live Qt node at all unless someone has dived into that group.

    Args:
        prim: The chunk prim to read.

    Yields:
        (dst_attr_suffix, src_prim_path, src_attr_suffix), e.g. ("inputs:tx", "/a/b",
        "outputs:tx").
    """
    if not prim.IsValid():
        return
    for attr in prim.GetAttributes():
        attr_name = attr.GetName()
        if not attr_name.startswith("inputs:"):
            continue
        for conn_path in attr.GetConnections():
            src_prim_path = str(conn_path.GetPrimPath())
            if chunk_stage.is_exec_input_name(attr_name):
                # Exec connections point straight at the source's outputs:chunk already.
                src_attr_suffix = conn_path.name
            else:
                # Typed connections normally point at the source's OWN inputs:param (see
                # ChunkGraphView._author_connection), but an expression referencing an
                # OUTPUT-flagged param authors the target as outputs:param directly (see
                # ChunkBase.data_changed's use_out branch in chunk_core). Normalize BOTH to
                # the ChunkPortItem-suffix "outputs:param" form used on both ends elsewhere
                # -- strip whichever namespace prefix is actually present rather than
                # assuming inputs: (blindly slicing len("inputs:") off an already-outputs:
                # target left a stray leading colon -> "outputs::param" -> a malformed
                # Sdf.Path that resolved to <>, crashing SetConnections on paste).
                bare = conn_path.name.split(":", 1)[-1]
                src_attr_suffix = "outputs:" + bare
            yield attr_name, src_prim_path, src_attr_suffix


def iter_group_children(chunk: core.ChunkBase, scene_sender: chunk_scene.SceneSender, stage: Usd.Stage):
    """The direct children of a ChunkGroup: leaf chunks and nested sub-groups alike.

    Leaf chunks are found via get_context(), which walks the real Python ownership chain.
    Nested sub-groups need a second lookup: get_context() returns self for any
    CONTEXT-flagged chunk (see ChunkGraphScene._rebuild_nodes's own "c is not context"
    guard), and a sub-group is always added as a top-level scene entry, never actually owned
    by its structural parent. This mirrors _rebuild_nodes's combined lookup --
    get_context() equality plus a get_context_for_prim_path() scan of the group's USD
    children -- so a ChunkGroup nested inside another ChunkGroup is still found. View chunks
    are excluded: they are not content worth duplicating, matching the top-level
    selection's own exclusion.

    Args:
        chunk: The ChunkGroup.
        scene_sender: The scene the group lives in.
        stage: The stage holding the group's prim.

    Returns:
        The group's direct children.
    """
    by_path: dict[str, core.ChunkBase] = {
        chunk_stage.get_chunk_prim_path(c): c
        for c in scene_sender.get_chunks()
        if c.get_context() == chunk and c is not chunk and not chunk_stage.is_view_chunk(c)
    }
    root_prim = stage.GetPrimAtPath(Sdf.Path(chunk.prim_path)) if chunk.prim_path else None
    if root_prim is not None and root_prim.IsValid():
        for prim in root_prim.GetFilteredChildren(INCLUDE_INACTIVE):
            path = str(prim.GetPath())
            if path in by_path:
                continue
            ctx_chunk = scene_sender.get_context_for_prim_path(path)
            if ctx_chunk is not None and not chunk_stage.is_view_chunk(ctx_chunk):
                by_path[path] = ctx_chunk
    return list(by_path.values())


def snapshot_chunk_node(
    chunk: core.ChunkBase, scene_sender: chunk_scene.SceneSender, stage: Usd.Stage, rel_pos: tuple[float, float]
) -> ClipboardNode | None:
    """Build a ClipboardNode for `chunk`, recursing into its children if it is a ChunkGroup.

    Shared by the top-level selection snapshot and by each recursive level of group
    contents.

    Args:
        chunk: The chunk to snapshot.
        scene_sender: The scene the chunk lives in.
        stage: The stage holding the chunk's prim.
        rel_pos: The chunk's position relative to the selection's top-left.

    Returns:
        The snapshot, or None for a chunk with no module (nothing to recreate it from --
        e.g. a bare exec 'dot').
    """
    cfg = chunk.get_config()
    module_name = cfg.module if cfg else None
    if not module_name:
        return None
    clip_node = ClipboardNode(
        module_name, snapshot_param_values(chunk), rel_pos,
        list_sizes=snapshot_list_sizes(chunk), name=chunk.name,
        disabled=chunk.has_state(ChunkFlags.State.DISABLED),
        collapsed=chunk.has_state(ChunkFlags.State.COLLAPSED),
    )
    # Children only for a chunkgroup. A chunk that builds its own children (AMD MaterialX
    # Library's Reference and BindMaterial) makes them again when the copy cooks, so
    # copying them as well pasted every one twice -- and the chunk, finding its own by
    # name, drove one set while the other sat there fighting it.
    if not chunk_stage.is_chunkgroup(chunk):
        return clip_node

    children = iter_group_children(chunk, scene_sender, stage)
    child_prims: dict[str, Usd.Prim] = {}
    child_pos: dict[str, tuple[float, float]] = {}
    for child in children:
        path = chunk_stage.get_chunk_prim_path(child)
        prim = stage.GetPrimAtPath(Sdf.Path(path))
        child_prims[path] = prim
        child_pos[path] = graph_position(prim)
    if child_pos:
        min_x = min(p[0] for p in child_pos.values())
        min_y = min(p[1] for p in child_pos.values())
    else:
        min_x = min_y = 0.0

    kept_index: dict[str, int] = {}
    for child in children:
        path = chunk_stage.get_chunk_prim_path(child)
        pos = child_pos[path]
        child_clip = snapshot_chunk_node(
            child, scene_sender, stage, (pos[0] - min_x, pos[1] - min_y)
        )
        if child_clip is None:
            continue
        kept_index[path] = len(clip_node.children)
        clip_node.children.append(child_clip)

    for child in children:
        path = chunk_stage.get_chunk_prim_path(child)
        dst_index = kept_index.get(path)
        prim = child_prims.get(path)
        if dst_index is None or prim is None:
            continue
        for dst_attr, src_prim_path, src_attr in iter_prim_connections(prim):
            if src_prim_path == chunk.prim_path:
                # A LOFT, not a wire to a sibling: the inner attr points up at the group's
                # own interface. Dropping it as "outside the copied children" is what left a
                # duplicated group with none of the params it published.
                clip_node.lofts.append((dst_index, dst_attr))
                continue
            src_index = kept_index.get(src_prim_path)
            if src_index is None:
                continue  # source outside this group's copied children -- wire dropped
            clip_node.child_edges.append(ClipboardEdge(src_index, src_attr, dst_index, dst_attr))

    return clip_node


def snapshot_list_sizes(chunk: core.ChunkCommon) -> list[tuple[str, int]]:
    """How many rows each list group on `chunk` holds, keyed by param path.

    A list group's rows are created at runtime, so a pasted chunk has none of them and the
    positional value snapshot has nothing to land on -- a copied Sublayer would come out
    with an empty list and no path, and the same for every other chunk built on a list
    group.

    Args:
        chunk: The chunk to read.

    Returns:
        (param path, row count) for each list group.
    """
    sizes: list[tuple[str, int]] = []
    for path, param in iter_chunk_param_paths(chunk):
        if isinstance(param, core.ChunkListGroupBase):
            sizes.append((path, param.size))
    return sizes


def apply_list_sizes(chunk: core.ChunkCommon, sizes: list[tuple[str, int]]) -> None:
    """Grow each list group back before any value is applied, so the rows exist to take them."""
    for path, size in sizes:
        param = chunk.get_param(path)
        if isinstance(param, core.ChunkListGroupBase) and param.size != size:
            try:
                param.size = size
            except Exception:
                # A list whose size cannot be set (driven by something else, or a module
                # that has changed shape since the copy) should not abort the paste.
                continue


def apply_name(chunk: core.ChunkCommon, item: ClipboardNode) -> None:
    """Give a pasted chunk the name it was copied with, before it is added to a scene.

    Before, not after: add_chunk is what makes a taken name unique, and renaming an added
    chunk is a rename of its prim.

    Args:
        chunk: The freshly created chunk.
        item: The clipboard entry it was made from.
    """
    name = getattr(item, "name", "")
    if name and chunk.name != name:
        chunk.name = name


def apply_clipboard_node(chunk: core.ChunkBase, item: ClipboardNode) -> None:
    """Give a pasted chunk its copied name, list rows and values.

    Call it before the chunk is added to a scene. Rows come before values, because a list
    group starts empty and its values need the rows to land in.

    Args:
        chunk: The freshly created chunk.
        item: The clipboard entry it was made from.
    """
    apply_name(chunk, item)
    apply_list_sizes(chunk, getattr(item, "list_sizes", []))
    apply_param_values(chunk, item.values)


def apply_node_states(chunk: core.ChunkBase, item: ClipboardNode) -> None:
    """Disable a pasted chunk if the copy was disabled, and collapse or open its node as
    the copy's was.

    Call it right after add_chunk and before anything cooks. Set any earlier, add_chunk
    clears it again.

    Args:
        chunk: The pasted chunk, already added to a scene.
        item: The clipboard entry it was made from.
    """
    if getattr(item, "disabled", False):
        chunk.set_state(ChunkFlags.State.DISABLED)
    collapsed = getattr(item, "collapsed", None)
    if collapsed is True:
        chunk.set_state(ChunkFlags.State.COLLAPSED)
    elif collapsed is False:
        chunk.unset_state(ChunkFlags.State.COLLAPSED)


def snapshot_param_values(chunk: core.ChunkCommon) -> list:
    """Positional snapshot of every copyable param's value, in `iter_copyable_params` order.

    Two instances of the same chunk module build their param tree in the same code order,
    so a plain positional zip (see `apply_param_values`) is enough to pair them back up --
    no param-path bookkeeping needed.

    Args:
        chunk: The chunk to read.

    Returns:
        The values, in walk order.
    """
    return [p.value for p in iter_copyable_params(chunk)]


def apply_param_values(chunk: core.ChunkCommon, values: list) -> None:
    """Set a snapshot's values back onto a chunk, pairing them by position.

    A value that cannot be re-applied as-is (e.g. a stale expression string for a wire that
    was not copied with it) leaves that param at its default rather than aborting the paste.

    Args:
        chunk: The chunk to write to.
        values: Values from `snapshot_param_values` on a chunk of the same module.
    """
    for param, value in zip(iter_copyable_params(chunk), values):
        try:
            param.value = value
        except Exception:
            # A param whose value can't be re-applied as-is (e.g. a stale expression string
            # for a wire that wasn't copied along with it) shouldn't abort the rest of the
            # paste -- leave it at its default and move on.
            continue


#: The clipboard itself. Module level, and shared: a selection copied in the Qt graph can
#: be pasted in the Flet one, because both now speak the same ClipboardNode/ClipboardEdge.
node_clipboard: list = []
edge_clipboard: list = []


# ---------------------------------------------------------------------------
# The frontend contract
# ---------------------------------------------------------------------------


@runtime_checkable
class GraphFrontend(Protocol):
    """What a graph frontend has to be able to do, whatever it draws with.

    This exists because the second frontend silently lacked half of the first one, and
    nothing said so. Qt and Flet had eleven operations with the same meaning under eleven
    different names -- `_delete_selected` and `delete_selected`,
    `_copy_selected_to_clipboard` and `copy_selection` -- and exactly two names in common.
    A third frontend (QML, ImGui, a web client) had nothing to read but the Qt file, which
    is 5000 lines and mostly Qt.

    **Scope.** These are the verbs. Drawing and input are deliberately absent: they have no
    shared shape. Flet computes `shapes()` and positions bodies in a Stack; Qt builds
    QGraphicsItems that place themselves; QML would bind a model to delegates. Requiring
    any one of those shapes would smuggle a toolkit's design into the contract. So the rule
    is: if it decides *what happens to the graph* it belongs here, and if it decides *what
    appears on screen* it does not.

    **Why a Protocol and not an ABC.** ABCMeta cannot be mixed into a PySide6 class -- the
    metaclasses conflict outright. The usual workaround (a metaclass deriving from both)
    does construct, but Shiboken's __call__ skips the abstract-method check, so an
    incomplete Qt frontend instantiates happily. A contract that appears to be enforced but
    is not is worse than none, so enforcement lives in a conformance test instead
    (tests/test_graph_frontend_contract.py), which checks names AND signatures.

    **Names.** Taken from the Flet implementation, because Qt's equivalents are private and
    inconsistently phrased, not because Flet is the reference. A Qt adapter conforms by
    delegating.

    Implementations are also expected to hold `context` (the prim path of the graph being
    shown) and `selected_nodes` (a set of prim paths), but a Protocol cannot usefully
    require plain attributes on classes that may compute them, so they are documented here
    rather than declared.
    """

    # -- selection ---------------------------------------------------------

    def set_selection(self, paths, add: bool = False) -> None:
        """Select these node paths, replacing the selection unless `add`.

        Must mirror onto each chunk's ChunkFlags.State.SELECTED bit: the shared operations
        read the bit, not a frontend attribute, so a selection kept privately is invisible
        to them.

        Args:
            paths: Prim paths of the nodes to select.
            add: True adds to the current selection instead of replacing it.
        """

    def selected_chunks(self) -> list:
        """The selected chunks, as chunk objects."""

    # -- editing -----------------------------------------------------------

    def delete_selected(self) -> None:
        """Delete the selected chunks, healing the exec chain closed behind them."""

    def toggle_disable_selected(self) -> None:
        """Flip DISABLED on the selection. A disabled chunk stays visible, greyed."""

    def collapse_selected_or_all(self) -> None:
        """Collapse the selection, or the whole graph when nothing is selected.

        One direction for the whole set: anything still expanded collapses, and only a set
        that is already entirely collapsed expands again. Chunkgroups are skipped -- a
        collapsed one hides the control that expands it -- and so are views, which have no
        body to collapse.
        """

    def copy_selection(self) -> None:
        """Snapshot the selection into chunk_graph.node_clipboard/edge_clipboard.

        The clipboard is shared between frontends, so a copy here must be pasteable
        anywhere: put ClipboardNode/ClipboardEdge in those two module-level lists rather
        than inventing a private format.
        """

    def cut_selection(self) -> None:
        """Copy, then delete."""

    def paste_at(self, x: float, y: float, nodes=None, edges=None) -> None:
        """Materialize the clipboard at a layout point, wire it, and select the result.

        Wires with both ends in the clipboard are recreated between the new nodes; a wire
        with only one end copied is dropped rather than reattached to the original.

        Args:
            x: Layout x of the paste's top-left.
            y: Layout y of the paste's top-left.
            nodes: Clipboard nodes to paste; None pastes the shared clipboard.
            edges: Clipboard edges to recreate; None uses the shared clipboard.
        """

    def duplicate_selection(self) -> None:
        """Copy and paste in one step at an offset, WITHOUT touching the clipboard."""

    def group_selection(self) -> None:
        """Put the selection in a new chunkgroup, which takes its place in the exec chain.

        The boundary must be read before anything is removed: deleting the selection heals
        the chain closed, after which nothing records what used to attach where.
        """

    def create_chunk(self, entry, x: float, y: float) -> None:
        """Create one ChunkRegistry MenuEntry's chunk(s) at a layout point.

        Takes an entry rather than a module name so variants work, and takes no menu: how
        the user picks the entry is the frontend's business.

        Args:
            entry: The menu entry to create.
            x: Layout x of the new node.
            y: Layout y of the new node.
        """

    # -- navigation --------------------------------------------------------

    def can_dive(self, path: str) -> bool:
        """Whether `path` is a subnet the user may navigate into.

        Must key on chunk_stage.is_chunkgroup, not on the CONTEXT flag: a chunk-in-chunk
        carries CONTEXT too and is an implementation detail, not a subnet.

        Args:
            path: Prim path of the node.

        Returns:
            True if the node can be dived into.
        """

    def dive_into(self, path: str) -> None:
        """Show the inside of that chunkgroup as the graph.

        Whatever this does, creating a chunk afterwards must land INSIDE the group --
        add_chunk parents to the scene's current context, which navigating does not set by
        itself.

        Args:
            path: Prim path of the chunkgroup.
        """

    def dive_out(self) -> None:
        """Back up to the enclosing graph. A no-op at the top."""

    # -- views -------------------------------------------------------------

    def active_slot(self) -> int:
        """Which view slot drives execution here; 0 for none."""

    def set_active_slot(self, slot: int) -> None:
        """Switch the driving view and recook.

        Must go through chunk_stage.recook_for_view -- a highlight is not a view switch --
        and must persist to chunk:activeView on the context prim, clearing rather than
        writing a 0, so the choice survives a save and is seen by other frontends.

        Args:
            slot: The view slot to activate, or 0 for none.
        """

    # -- viewport ----------------------------------------------------------

    def frame(self, paths) -> None:
        """Fit those nodes in the viewport."""


#: The verbs a conformance test checks. Kept as data so a test can report exactly what a
#: new frontend is missing instead of failing on the first absent name.
GRAPH_FRONTEND_METHODS = (
    "set_selection", "selected_chunks",
    "delete_selected", "toggle_disable_selected", "collapse_selected_or_all",
    "copy_selection", "cut_selection", "paste_at", "duplicate_selection",
    "group_selection", "create_chunk",
    "can_dive", "dive_into", "dive_out",
    "active_slot", "set_active_slot",
    "frame",
)


# ---------------------------------------------------------------------------
# Operations
#
# The toolkit-free half of what a frontend's edit commands do. Both frontends had
# their own copy of each of these, identical line for line, because they grew in Qt
# and were rewritten from scratch for Flet.
#
# Materialization is NOT here, and that is deliberate rather than unfinished. Qt
# defers wiring a paste through a QTimer because its ports arrive in deferred proxy
# batches, guards a window with chunk._executing, and blocks pasted chunks when the
# context has an active view; Flet builds synchronously and needs none of it. The
# steps that differ are the whole of the difference, so a shared materialize would be
# a function with a Qt branch and a Flet branch inside it.
# ---------------------------------------------------------------------------


def exec_boundary(stage: Usd.Stage, inside: set[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """The exec wires crossing into and out of `inside`.

    A consumer's input slot matters: a merge fed by the selection through inputs:chunk1
    must get its replacement in inputs:chunk1, not in inputs:chunk where another branch
    already is.

    Read this BEFORE removing anything. Deleting a selection heals the exec chain closed as
    it goes, so afterwards nothing records what used to attach where, and a group put in its
    place has nothing to reconnect to.

    Args:
        stage: The stage to read.
        inside: Prim paths of the selection.

    Returns:
        (feeds, consumers). A feed is a source prim path; a consumer is (prim path, exec
        input name). Order is preserved and duplicates dropped: the first wire found wins,
        so re-wiring is deterministic rather than set-ordered.
    """
    feeds: list[str] = []
    consumers: list[tuple[str, str]] = []
    for prim in stage.TraverseAll():
        if prim.GetTypeName() != CHUNK_TYPENAME:
            continue
        path = str(prim.GetPath())
        for attr in chunk_stage.iter_exec_inputs(prim):
            for conn in attr.GetConnections():
                source = str(conn.GetPrimPath())
                if path in inside and source not in inside and source not in feeds:
                    feeds.append(source)
                elif source in inside and path not in inside:
                    slot = (path, attr.GetName())
                    if slot not in consumers:
                        consumers.append(slot)
    return feeds, consumers


def attach_group(stage: Usd.Stage, scene, group_path: str, feeds: list[str],
                 consumers: list[tuple[str, str]]) -> None:
    """Wire a new group in where the selection it replaced used to be.

    Every feed goes onto the group's one exec input, stacked rather than each replacing the
    last. Every consumer gets the group in the same slot the selection fed.

    Args:
        stage: The stage to author on.
        scene: The scene the group lives in.
        group_path: Prim path of the new group.
        feeds: Source prim paths, from `exec_boundary`.
        consumers: (prim path, exec input name) pairs, from `exec_boundary`.
    """
    for source in feeds:
        chunk_stage.connect_exec(stage, scene, source, group_path, append=True)
    for consumer, input_name in consumers:
        chunk_stage.connect_exec(stage, scene, group_path, consumer, input_name=input_name)


def snapshot_selection(chunks: dict, prims: dict, positions: dict, scene, stage,
                       selected: set[str]):
    """Snapshot the selected nodes and the wires between them for the clipboard.

    A wire with only one end selected is DROPPED, not recreated against the original
    outside node. Copying half a chain and having the copy silently wire itself into the
    original's upstream is worse than copying half a chain.

    View chunks are excluded: they are per-context slot machinery, not content, and a
    second view in a slot that already has one is meaningless.

    Args:
        chunks: Maps prim path to live chunk.
        prims: Maps prim path to prim.
        positions: Maps prim path to node position.
        scene: The scene the chunks live in.
        stage: The stage holding their prims.
        selected: Prim paths of the selection.

    Returns:
        (clipboard nodes, clipboard edges). Positions are relative to the selection's
        top-left, so a paste lands as a shape rather than at whatever absolute coordinates
        the originals had.
    """
    chosen = [p for p in selected if p in prims and p in positions]
    chosen = [p for p in chosen
              if p not in chunks or not chunk_stage.is_view_chunk(chunks[p])]
    if not chosen:
        return [], []

    min_x = min(positions[p][0] for p in chosen)
    min_y = min(positions[p][1] for p in chosen)
    nodes, index = [], {}
    for path in chosen:
        chunk = chunks.get(path)
        if chunk is None:
            continue
        rel = (positions[path][0] - min_x, positions[path][1] - min_y)
        clip = snapshot_chunk_node(chunk, scene, stage, rel)
        if clip is None:
            continue  # no module behind it -- nothing to recreate it from
        index[path] = len(nodes)
        nodes.append(clip)

    edges = []
    for path in chosen:
        dst_index = index.get(path)
        if dst_index is None:
            continue
        for dst_attr, src_path, src_attr in iter_prim_connections(prims[path]):
            src_index = index.get(src_path)
            if src_index is None:
                continue
            edges.append(ClipboardEdge(src_index, src_attr, dst_index, dst_attr))
    return nodes, edges


def delete_chunks(chunks) -> int:
    """Delete these chunks.

    request_delete heals the exec chain closed as it removes each one, so callers that
    need to know what was attached must read exec_boundary first.

    Args:
        chunks: The chunks to delete.

    Returns:
        How many chunks were asked for.
    """
    chunks = list(chunks)
    for chunk in chunks:
        chunk.request_delete()
    return len(chunks)


def layout_adjacency(prims: dict) -> tuple[dict, dict]:
    """Upstream and downstream neighbours of each node, from EVERY connection on these prims.

    Exec and typed data alike, and independent of whether a frontend is currently drawing
    param wires: a layout should account for every real connection, not only the ones
    visible.

    Args:
        prims: Maps prim path to prim.

    Returns:
        (up_of, down_of), keyed by prim path and scoped to `prims`, which is what
        chunk_graph_layout requires of its callers.
    """
    up_of: dict = {}
    down_of: dict = {}
    for path, prim in prims.items():
        if not prim.IsValid():
            continue
        for attr in prim.GetAttributes():
            if not attr.GetName().startswith(INPUTS_PREFIX):
                continue
            for conn in attr.GetConnections():
                source = str(conn.GetPrimPath())
                if source == path or source not in prims:
                    continue
                up_of.setdefault(path, set()).add(source)
                down_of.setdefault(source, set()).add(path)
    return up_of, down_of


def layout_graph(prims: dict, size_of, current_pos, seeds=None, is_locked=None, origin=None) -> dict:
    """Compute an auto-layout for the graph, or for a selection and what it connects to.

    The computation only: growing a selection to its connected subgraph, scoping the
    adjacency to what is being laid out, and running chunk_graph_layout. APPLYING the
    result is the frontend's, because that is where they genuinely differ -- Qt calls
    setPos on an item, Flet writes its positions dict, and ImGui hands the coordinates to
    the node editor.

    Args:
        prims: Maps prim path to prim.
        size_of: Takes a prim path and returns the node's (width, height); only a frontend
            knows how big a node ended up.
        current_pos: Takes a prim path and returns the node's current (x, y).
        seeds: Narrows the pass to those nodes and everything connected to them -- "layout
            selected". None lays out everything.
        is_locked: Takes a prim path and returns whether the node must not move. Defaults to
            "nothing is locked": Qt pins nodes whose prim comes from a referenced layer, and
            the other frontends have no such concept yet.
        origin: The (x, y) the layout starts at, top left. None: where the nodes are.

    Returns:
        {prim path: (x, y)} for the nodes that should move.
    """
    node_ids, scoped_up, scoped_down = _layout_scope(prims, seeds)
    if not node_ids:
        return {}
    return chunk_graph_layout.layout_positions(
        node_ids, size_of, is_locked or (lambda path: False), current_pos,
        scoped_up, scoped_down, origin=origin,
        input_order=layout_input_order(prims, scoped_up, current_pos),
        anchor_of=layout_anchor(prims, size_of),
    )


def layout_input_order(prims: dict, up_of: dict, current_pos):
    """What a layout reads a node's inputs in: the order its ports run, top to bottom.

    Exec slots first, in the order they are drawn: a Merge's weakest (highest) slot at the
    top and slot 0 at the bottom, any other node's slot 0 first. Then the nodes wired to its
    params, top to bottom as they are now.

    Args:
        prims: Maps prim path to prim.
        up_of: Upstream neighbours of each node, as the layout scopes them.
        current_pos: Takes a prim path and returns the node's current (x, y).

    Returns:
        A function from a prim path to its upstream neighbours in order.
    """
    def order(path: str) -> list[str]:
        ups = up_of.get(path, set())
        prim = prims.get(path)
        slots = chunk_naming.iter_exec_inputs(prim) if prim is not None else []
        if prim is not None and chunk_stage.is_merge_prim(prim):
            slots = list(reversed(slots))
        found = [str(conn.GetPrimPath()) for attr in slots for conn in attr.GetConnections()]
        found = [p for p in dict.fromkeys(found) if p in ups]
        rest = sorted(ups.difference(found), key=lambda p: (current_pos(p)[1], p))
        return found + rest
    return order


def layout_anchor(prims: dict, size_of):
    """How far below a node's top its wires attach: the middle of a round node (a Merge, a
    Dot), else the middle of the header.

    Args:
        prims: Maps prim path to prim.
        size_of: Takes a prim path and returns the node's (width, height).

    Returns:
        A function from a prim path to that height.
    """
    def anchor(path: str) -> float:
        height = size_of(path)[1]
        prim = prims.get(path)
        if prim is not None and prim.IsValid():
            kind = prim.GetAttribute(chunk_naming.CHUNK_TYPE_ATTR)
            if kind and kind.Get() in (MERGE_MODULE, "dot"):
                return height / 2
        return min(chunk_graph_layout.ANCHOR, height / 2)
    return anchor


def split_long_chains(stage: Usd.Stage, scene, prims: dict, chunks: dict, seeds=None, is_locked=None,
                      group_of=None, nest=None) -> set[str]:
    """Rewire the long exec chains a layout pass reaches as short branches into a Merge.

    What L does before it lays out (branches.split_chains): the scene cooks the same, the
    chains are shorter. The caller recooks the context afterwards, as after any rewire.

    Args:
        stage: The stage to author on.
        scene: The scene the chunks live in.
        prims: Maps prim path to prim, every node of the graph.
        chunks: Maps prim path to live chunk.
        seeds: As for layout_graph: only the chains of these nodes and what they connect to.
        is_locked: Takes a prim path and returns whether its node must not change.
        group_of: Takes a prim path and returns the backdrop it sits in; a chain is not
            split across backdrops.
        nest: The context a new Merge goes into, from `nest_target`.

    Returns:
        Prim paths of every chunk whose wiring changed, the Merges' included.
    """
    if scene is None or not prims:
        return set()
    node_ids, _, _ = _layout_scope(prims, seeds)
    return branches.split_chains(stage, scene, prims, chunks, scope=node_ids, is_locked=is_locked,
                                 group_of=group_of, nest=nest)


def layout_reach(prims: dict, seeds=None) -> list[str]:
    """The nodes a layout pass moves: seeds and everything wired to them, or all with none.

    Args:
        prims: Maps prim path to prim.
        seeds: As for layout_graph.

    Returns:
        Their prim paths.
    """
    return _layout_scope(prims, seeds)[0]


def _layout_scope(prims: dict, seeds=None, keep_together: Iterable[Iterable[str]] = ()):
    """The nodes a layout pass moves, and the wiring between just those.

    Args:
        prims: Maps prim path to prim.
        seeds: Narrows the pass to those nodes and everything wired to them. None: all.
        keep_together: Sets of nodes that are laid out all or none (a backdrop's nodes).

    Returns:
        (node ids, upstream map, downstream map).
    """
    up_of, down_of = layout_adjacency(prims)
    if seeds:
        wanted = chunk_graph_layout.grow_to_connected_subgraph(list(seeds), up_of, down_of) & set(prims)
        for together in keep_together:
            together = set(together) & set(prims)
            if together & wanted:
                wanted |= together
    else:
        wanted = set(prims)
    node_ids = sorted(wanted)
    scoped_up = {node: {u for u in up_of.get(node, ()) if u in wanted} for node in node_ids}
    scoped_down = {node: {d for d in down_of.get(node, ()) if d in wanted} for node in node_ids}
    return node_ids, scoped_up, scoped_down


@dataclass
class LayoutBoxes:
    """Backdrops a layout keeps whole (chunk_graph_layout.layout_nested).

    Attributes:
        boxes: Backdrop id -> chunk_graph_layout.Box: the nodes and backdrops directly in it.
        inner_origin: Where a backdrop's contents start, from its top-left corner.
        pad: Space between a backdrop's contents and its right and bottom edges.
    """

    boxes: dict[str, chunk_graph_layout.Box]
    inner_origin: tuple[float, float]
    pad: float

    def nodes_under(self, box_id: str) -> list[str]:
        """Every node in a backdrop, in the backdrops inside it too."""
        box = self.boxes[box_id]
        found = list(box.nodes)
        for child in box.children:
            found += self.nodes_under(child)
        return found


def layout_graph_with_boxes(prims: dict, size_of, current_pos, boxes: LayoutBoxes, seeds=None,
                            is_locked=None, inside: str | None = None, obstacles=()) -> tuple[dict, dict]:
    """layout_graph, keeping every backdrop whole, backdrops inside backdrops too.

    A selection that reaches a backdrop's nodes lays out all of them, so none is pulled out.

    Args:
        prims: Maps prim path to prim.
        size_of: Takes a prim path and returns the node's (width, height).
        current_pos: Takes a prim path and returns the node's current (x, y).
        boxes: The backdrops and what is in each.
        seeds: As for layout_graph. Ignored with `inside`.
        is_locked: As for layout_graph.
        inside: A backdrop id: lay out only what is in it, and fit it around that.
        obstacles: (x, y, w, h) rects nothing may land on.

    Returns:
        ({prim path: (x, y)} for the nodes that move, {backdrop id: (x, y, w, h)} for the
        backdrops that move or are resized).
    """
    nested = {c for box in boxes.boxes.values() for c in box.children}
    outermost = [b for b in boxes.boxes if b not in nested]
    together = [boxes.nodes_under(b) for b in outermost]
    node_ids, scoped_up, scoped_down = _layout_scope(prims, None if inside else seeds, together)
    if not node_ids:
        return {}, {}
    return chunk_graph_layout.layout_nested(
        node_ids, size_of, is_locked or (lambda path: False), current_pos, scoped_up, scoped_down,
        boxes.boxes, boxes.inner_origin, boxes.pad, inside=inside, obstacles=obstacles,
        input_order=layout_input_order(prims, scoped_up, current_pos),
        anchor_of=layout_anchor(prims, size_of),
    )


def context_chunk(scene, chunks: dict, context: str):
    """The chunk of the context shown at prim path `context`, or None at the top level.

    `chunks` is a frontend's graph nodes by prim path, which leaves out a loaded file's
    outermost chunkgroup -- a node in no graph, yet the context a network opens on. Looking
    only there gave None for it, and None means the top level: every chunk in the file.

    Args:
        scene: The scene, or None.
        chunks: Prim path -> chunk, as a frontend keeps them.
        context: Prim path of the context.

    Returns:
        The context's chunk, or None.
    """
    found = chunks.get(context)
    if found is None and scene is not None:
        found = scene.get_context_for_prim_path(context)
    return found


def nest_target(chunk):
    """The context new chunks should be parented to, or None to leave them at the root.

    add_chunk parents to the scene's current context, which navigating into a group does
    not set -- so without this a node created inside a group silently lands outside it.
    Pushing and restoring is SceneSender.creating_in's job; this only answers which.

    Args:
        chunk: The chunk of the context being shown, or None at the top level.

    Returns:
        `chunk` if it is a group, else None.
    """
    if chunk is not None and chunk_stage.is_group_chunk(chunk):
        return chunk
    return None


def menu_entries() -> list:
    """Every chunk the registry offers, as frontend-agnostic MenuEntry objects.

    Discovery walks the filesystem and imports arbitrary chunk modules, so it can fail for
    environmental reasons; a frontend should show an empty menu rather than die. Narrowed
    from bare Exception so a bug in menu building still surfaces.

    Returns:
        The menu entries, or an empty list if discovery failed.
    """
    try:
        return chunk_registry.ChunkRegistry().get_menu_entries()
    except (AttributeError, RuntimeError, OSError):
        logger.exception("could not build the chunk menu")
        return []


def materialize(scene, nodes, to_usd, nest=None) -> dict:
    """Create clipboard nodes through `scene`.

    Qt does NOT use this. Its paste defers wiring through a QTimer because its ports
    arrive in deferred proxy batches, guards a window with chunk._executing, and blocks
    pasted chunks when the context has an active view. Those steps are the difference, so
    it keeps its own.

    Args:
        scene: The scene to add the chunks to.
        nodes: The clipboard nodes.
        to_usd: to_usd(rel_x, rel_y) converts a clipboard entry's relative position into
            the coordinates USD stores -- the one part that genuinely differs, because each
            frontend has its own canvas origin and Y convention.
        nest: The context the nodes go into, or None for the whole graph: where
            hold_until_wired looks for a view or Output.

    Returns:
        {clipboard index: chunk} for each node that was created.
    """
    registry = chunk_registry.ChunkRegistry()
    made = {}
    for index, item in enumerate(nodes):
        module = registry.get_chunk_module(item.module_name)
        if module is None:
            continue
        chunks = module.create() if module.loaded else module.load()
        if not chunks:
            continue
        primary = chunks[0]
        apply_clipboard_node(primary, item)
        hold_until_wired(scene, nest, chunks)
        with chunk_stage.creating_at(to_usd(item.rel_pos[0], item.rel_pos[1])):
            for chunk in chunks:
                scene.add_chunk(chunk)
        apply_node_states(primary, item)
        made[index] = primary
    return made


# ---------------------------------------------------------------------------
# Shared frontend operations, part two
#
# Everything below was written three times over -- once each in Flet, ImGui and Blender --
# and in every case the three copies were the same algorithm with a different coordinate
# convention and a different status string bolted on. Qt keeps its own for the reasons the
# section above records; these are for the synchronous frontends.
#
# The shape each one takes: the engine does the part that touches chunks and USD and hands
# back a plain result, the frontend does the part that touches its canvas. So a function
# here never reloads, never saves and never sets a status -- it returns what the caller
# needs in order to do those things itself.
# ---------------------------------------------------------------------------


def apply_selection(chunks: dict, paths, current=None, add: bool = False) -> set[str]:
    """Mirror a selection onto the chunks' SELECTED bit.

    The bit rather than a frontend attribute: the shared operations ask the chunks what is
    selected instead of being handed a list by whichever frontend happened to call them, so
    a selection kept privately would be invisible to them.

    Presentation only -- chunk_scheduler.propagate_presentation -- so selecting cooks
    nothing.

    Args:
        chunks: Maps prim path to live chunk.
        paths: Prim paths to select.
        current: The current selection, used when `add` is True.
        add: True adds to `current` instead of replacing it.

    Returns:
        The resulting set of selected paths.
    """
    paths = set(paths)
    if add and current:
        paths |= set(current)
    for path, chunk in chunks.items():
        try:
            if path in paths:
                chunk.set_state(ChunkFlags.State.SELECTED)
            else:
                chunk.unset_state(ChunkFlags.State.SELECTED)
        except AttributeError:
            # A chunk object that does not carry state bits at all. Narrow on purpose: a
            # bare Exception here hid a misspelled state method for a whole frontend's
            # worth of commits, and deselection silently never happened.
            continue
    return paths


def chunks_for(chunks: dict, paths) -> list:
    """The chunk objects behind these paths, in the dict's order."""
    paths = set(paths)
    return [c for p, c in chunks.items() if p in paths]


def copy_to_clipboard(nodes, edges) -> int:
    """Put a snapshot on the shared clipboard.

    The engine's own lists, assigned into rather than rebound, so a selection copied in one
    frontend can be pasted in another -- all four read these same two objects.

    Args:
        nodes: Clipboard nodes, from `snapshot_selection`.
        edges: Clipboard edges, from `snapshot_selection`.

    Returns:
        How many nodes were copied.
    """
    node_clipboard[:] = list(nodes)
    edge_clipboard[:] = list(edges)
    # This copy holds no backdrops: one copied before it must not paste with it.
    backdrops.clipboard.clear()
    return len(node_clipboard)


def toggle_disabled(chunks) -> int:
    """Flip DISABLED on each of these chunks.

    A disabled chunk stays on the graph, drawn greyed -- hiding it would lose the shape of
    the network the user is reasoning about.

    Args:
        chunks: The chunks to toggle.

    Returns:
        How many chunks were touched.
    """
    chunks = list(chunks)
    for chunk in chunks:
        if chunk.has_state(ChunkFlags.State.DISABLED):
            chunk.unset_state(ChunkFlags.State.DISABLED)
        else:
            chunk.set_state(ChunkFlags.State.DISABLED)
    return len(chunks)


def collapse_or_expand(chunks, selected) -> int:
    """Collapse the selected chunks, or all of them when nothing is selected -- Qt's C.

    One direction for the lot: if anything in the set is still expanded they all collapse,
    and only a set that is already entirely collapsed expands again. Toggling each node on
    its own would turn a mixed graph into the negative of itself.

    Subnets are left alone -- a collapsed chunkgroup hides the control that expands it --
    and so are views, which have no body, and are what happens to be selected after a
    graph auto-creates one: counting one made a bare C read the graph as already collapsed.

    Args:
        chunks: The chunks of the graph being shown.
        selected: The selected ones among them.

    Returns:
        How many chunks were touched.
    """
    nodes = [c for c in chunks
             if not chunk_stage.is_subnet(c) and not chunk_stage.is_view_chunk(c)]
    chosen = {id(c) for c in selected}
    targets = [c for c in nodes if id(c) in chosen] or nodes
    if not targets:
        return 0
    collapse = any(not c.has_state(ChunkFlags.State.COLLAPSED) for c in targets)
    for chunk in targets:
        if collapse:
            chunk.set_state(ChunkFlags.State.COLLAPSED)
        else:
            chunk.unset_state(ChunkFlags.State.COLLAPSED)
    return len(targets)


def write_position(prim: Usd.Prim | None, x: float, y: float, owner=None) -> None:
    """Persist a node position, in the coordinates USD stores.

    The counterpart of graph_position. The conversion stays with the caller, since a canvas
    knows its own origin and Y sign; the authoring does not.

    Authors through the attr's own existing home layer, or owner's bookkeeping layer for a
    first-time write -- never bare, which relies on the stage's ambient Edit Target. That
    target moves as chunks are created and edited, so a position pulled from the canvas
    right after another node was authored would land in THAT node's layer instead of each
    node's own -- a procedural layer that then gets cleared and regenerated, snapping the
    other nodes back to (0, 0). chunk_qt_nodegraph._write_pos_to_usd and the view-node
    position write in ensure_view_slot follow the same rule.

    Args:
        prim: The node's chunk prim.
        x: USD x.
        y: USD y.
        owner: The chunk whose bookkeeping layer takes a first-time write.
    """
    if prim is None or not prim.IsValid():
        return
    stage = prim.GetStage()
    attr = prim.GetAttribute(POS_ATTR)
    home = chunk_utils.get_attr_home_layer(attr) if attr else None
    target = home or chunk_utils.get_bookkeeping_layer(stage, owner)
    with Usd.EditContext(stage, target):
        if not attr:
            attr = prim.CreateAttribute(POS_ATTR, Sdf.ValueTypeNames.Float2)
        attr.Set(Gf.Vec2f(float(x), float(y)))


def selection_origin(positions: dict, paths) -> tuple[float, float] | None:
    """The top-left of these nodes, or None if none of them have a position.

    Where a duplicate should land is this plus an offset, and the offset's *direction* is a
    canvas convention -- Y-down in Qt and Flet, Y-up in Blender -- so it stays with the
    caller.

    Args:
        positions: Maps prim path to node position.
        paths: Prim paths of the nodes.

    Returns:
        (min x, min y), or None.
    """
    chosen = [p for p in paths if p in positions]
    if not chosen:
        return None
    return (min(positions[p][0] for p in chosen),
            min(positions[p][1] for p in chosen))


def rewire_pasted(stage: Usd.Stage, created: dict, edges, chunks: dict | None = None) -> int:
    """Re-create the copied wires among freshly pasted chunks.

    Ports are read off the stage rather than out of a frontend's cache, so this works
    before a reload, and typed param wires are recreated as well as exec ones.

    The pasted chunks are merged into `chunks` before connecting. `connect` resolves the
    destination's bookkeeping layer and authors its expression through that dict, and the
    destination of a pasted wire is by definition a chunk that did not exist when the
    caller built it.

    Args:
        stage: The stage to author on.
        created: {clipboard index: chunk}, from `materialize`.
        edges: The clipboard edges.
        chunks: Maps prim path to live chunk for the nodes already in view.

    Returns:
        How many wires were made.
    """
    merged = dict(chunks or {})
    ports: dict = {}
    for index, chunk in created.items():
        path = chunk_stage.get_chunk_prim_path(chunk)
        prim = stage.GetPrimAtPath(Sdf.Path(path))
        if not (prim and prim.IsValid()):
            continue
        merged[path] = chunk
        ports[index] = (path, {p.attr_path: p for p in iter_ports(prim, chunk)})

    made = 0
    for edge in edges or ():
        src = ports.get(edge.src_index)
        dst = ports.get(edge.dst_index)
        if src is None or dst is None:
            continue  # one end was not pasted; dropped rather than wired to the original
        a = src[1].get(f"{src[0]}.{edge.src_attr}")
        b = dst[1].get(f"{dst[0]}.{edge.dst_attr}")
        if a is not None and b is not None and connect(stage, a, b, merged) is not None:
            made += 1
    return made


def paste_nodes(scene, stage: Usd.Stage, nodes, edges, to_usd, nest=None,
                chunks: dict | None = None) -> dict:
    """Materialize clipboard nodes and re-wire them.

    Qt does NOT use this, for the reasons `materialize` records. The caller still owns
    saving, refreshing its chunk dict, reloading and selecting what landed.

    Args:
        scene: The scene to add the chunks to.
        stage: The stage to author on.
        nodes: The clipboard nodes.
        edges: The clipboard edges.
        to_usd: Converts a relative clipboard position to USD coordinates; see
            `materialize`.
        nest: The context to create the chunks in, from `nest_target`.
        chunks: Maps prim path to live chunk for the nodes already in view.

    Returns:
        {clipboard index: chunk} for each node that was created.
    """
    if not nodes or scene is None:
        return {}
    with scene.creating_in(nest):
        made = materialize(scene, nodes, to_usd=to_usd, nest=nest)
    rewire_pasted(stage, made, edges, chunks)
    return made


def hold_until_wired(scene, context, chunks) -> None:
    """Block new chunks before they are added, when a view or Output drives their graph.

    Only what the active view or Output reaches cooks, and a new node is wired to nothing.
    Blocked after adding is too late: add_chunk renames it to a unique name, and a change on
    an unblocked chunk cooks it -- a pasted Reference composed its asset in, to be hidden
    by the recook that follows. Qt's create blocks the same way (create_chunk_from_entry).
    The frontend's recook once it is wired in (recook_active) unblocks and cooks it.

    Views and groups are left alone, as in Qt: a view is a marker, and a group is its own
    cook domain. A graph nothing drives (no view, no Output) cooks everything.

    Args:
        scene: The scene.
        context: The context the chunks go into, or None for the whole graph.
        chunks: The chunks about to be added.
    """
    if not (context_has_view(scene, context) or context_has_output(scene, context)):
        return
    for chunk in chunks:
        if not chunk_stage.is_view_chunk(chunk) and not chunk_stage.is_group_chunk(chunk):
            chunk.set_blocked(True)


# Lives in chunk_stage, where the gizmo's auto-created Transform can reach it too; the
# graph's callers keep these names.
start_collapsed = chunk_stage.start_collapsed
has_collapsible_body = chunk_stage.has_collapsible_body


@dataclass
class CollapsedPorts:
    """What a collapsed node shows of its params: see collapsed_ports."""

    #: (param, show its input end, show its output end), in param order, one per wired param.
    rows: list = field(default_factory=list)
    #: A "+" on the input side: a wire dropped there picks one of pick_candidates.
    plus_in: bool = False
    #: A "+" on the output side: clicked, it picks one of output_choices to drag a wire from.
    plus_out: bool = False


def collapsed_ports(chunk, fed: set[str], feeding: set[str]) -> CollapsedPorts:
    """Which ports a collapsed node shows, for any frontend to draw.

    Only the wired end of a wired param: a param that feeds something downstream has no
    use for its input dot there. The rest stay reachable through a "+" on each side that
    has any left -- so nothing needs opening to wire it.

    Args:
        chunk: The collapsed chunk.
        fed: Names of its params with a wire coming in.
        feeding: Names of its params with a wire going out.
    """
    result = CollapsedPorts()
    unfed = unfeeding = False
    for param in iter_connectable_params(chunk):
        name = param.name
        is_fed = name in fed
        if is_list_row(param):
            # A row's wire is only its expression (see connect), and every row shares its
            # template's name: by name, one wired row would show a port on all of them.
            is_fed = chunk_utils.is_expression_text(getattr(param, "raw_value", None))
        unfed |= not is_fed
        unfeeding |= name not in feeding
        if is_fed or name in feeding:
            result.rows.append((param, is_fed, name in feeding))
    if has_collapsible_body(chunk):
        result.plus_in, result.plus_out = unfed, unfeeding
    return result


def param_menu_label(param, chunk) -> str:
    """A param's name under the groups it sits in, for a menu that lists a node's params.

    A Transform's tx, ty and rx are all labelled "X"; this gives "Translate › X".
    """
    parts, owner = [param.get_label()], param.get_owner()
    while owner is not None and owner is not chunk and not isinstance(owner, core.ChunkBase):
        if hasattr(owner, "get_label"):  # a group; the containers between have no label
            parts.insert(0, owner.get_label())
        owner = owner.get_owner() if hasattr(owner, "get_owner") else None
    return " › ".join(parts)


def pick_candidates(chunk, node_path: str, src: PortRef) -> list[PortRef]:
    """The params of a node a wire from src could land on: same type, opposite direction.

    What a wire dropped on a collapsed node (or its input "+") offers. Exec wires are not
    offered: a node's exec ports always show, collapsed or not.
    """
    if src.port_type == PORT_EXEC:
        return []
    prefix = "outputs:" if src.is_input else "inputs:"
    refs = []
    for param in iter_connectable_params(chunk):
        if param_port_type(param) != src.port_type:
            continue
        ref = PortRef(node_path, f"{node_path}.{prefix}{param.name}", src.port_type,
                      not src.is_input, param=param)
        if can_connect(src, ref):
            refs.append(ref)
    return refs


def output_choices(chunk, node_path: str) -> list[PortRef]:
    """Every param of a node a wire could start from: what its output "+" offers."""
    return [
        PortRef(node_path, f"{node_path}.outputs:{param.name}", ptype, False, param=param)
        for param in iter_connectable_params(chunk)
        if (ptype := param_port_type(param)) is not None and ptype != PORT_EXEC
    ]


@dataclass(frozen=True)
class PlusRef:
    """A collapsed node's "+": the place a wire meets a node before a param is picked.

    Stands where a PortRef would at one end of a wire, so a frontend can carry either
    through the same drag and ask plus_menu what to offer when one end is a "+".
    """

    node_path: str
    is_input: bool


def is_collapsed(chunk) -> bool:
    """Whether a chunk's node is drawn collapsed: COLLAPSED, and a body to fold away."""
    return (chunk is not None and chunk.has_state(ChunkFlags.State.COLLAPSED)
            and has_collapsible_body(chunk))


def collapsed_node_ports(chunk, node_path: str, ports: list[PortRef],
                         edges: list[EdgeRef]) -> tuple[list[PortRef], bool, bool]:
    """A collapsed node's ports as read_graph gave them, cut down to what it shows.

    Every exec port (the chain stays visible), and the wired end of each wired param
    (collapsed_ports). For a frontend that holds read_graph's ports and edges rather than
    its own record of which params are wired.

    Returns:
        (the ports to draw, a "+" on the input side, a "+" on the output side)
    """
    fed, feeding = set(), set()
    for edge in edges:
        if edge.is_exec:
            continue
        if edge.dst_node_path == node_path:
            fed.add(edge.dst_attr_path.rsplit(":", 1)[-1])
        if edge.src_node_path == node_path:
            feeding.add(edge.src_attr_path.rsplit(":", 1)[-1])
    shown = collapsed_ports(chunk, fed, feeding)
    keep = set()
    for param, show_in, show_out in shown.rows:
        if show_in:
            keep.add(f"{node_path}.inputs:{param.name}")
        if show_out:
            keep.add(f"{node_path}.outputs:{param.name}")
    visible = [p for p in ports if p.port_type == PORT_EXEC or p.attr_path in keep]
    return visible, shown.plus_in, shown.plus_out


def plus_menu(chunk, plus: PlusRef, other: PortRef | None = None) -> list[PortRef]:
    """What to offer when a wire meets a collapsed node's "+".

    With the port at the wire's other end: the node's params that port can join
    (pick_candidates -- an input "+" lists inputs, an output "+" lists outputs, both of the
    other end's type). With none, because the other end is a "+" too: every param this
    "+" could stand for, so the frontend asks this side first and the other one after.
    """
    if other is not None:
        return pick_candidates(chunk, plus.node_path, other)
    if not plus.is_input:
        return output_choices(chunk, plus.node_path)
    return [
        PortRef(plus.node_path, f"{plus.node_path}.inputs:{param.name}", ptype, True, param=param)
        for param in iter_connectable_params(chunk)
        if (ptype := param_port_type(param)) is not None and ptype != PORT_EXEC
    ]


def plus_as_exec(a, b) -> tuple[Any, Any]:
    """A wire's ends, with a "+" that an exec wire landed on swapped for its node's exec port.

    A collapsed node's exec port and its "+" sit a few pixels apart (in Blender, two 9 px
    sockets 1 px apart at Home zoom), so a wire meant to chain the node often lands on the
    "+". The "+" offers params only, and an exec wire is never one (pick_candidates), so the
    drop did nothing but say "nothing there takes that wire". Chaining the node is the one
    thing an exec wire can mean there.

    Args:
        a, b: The wire's ends, each a PortRef or a PlusRef.

    Returns:
        (a, b), with a "+" replaced by its node's exec input or output when the other end is
        an exec port of the opposite direction on another node; otherwise as given.
    """
    for plus, other in ((a, b), (b, a)):
        if (isinstance(plus, PlusRef) and isinstance(other, PortRef) and other.port_type == PORT_EXEC
                and other.is_input != plus.is_input and other.node_path != plus.node_path):
            name = EXEC_INPUT if plus.is_input else EXEC_OUTPUT
            port = PortRef(plus.node_path, f"{plus.node_path}.{name}", PORT_EXEC, plus.is_input)
            return (port, b) if plus is a else (a, port)
    return a, b


def plus_step(chunks: dict, a, b) -> tuple[list[PortRef], Any] | None:
    """What to ask when a wire joins a and b and at least one end is a "+".

    The answer is a list to pick from and what the pick then joins: pick one, and join it
    to the second item the same way (which may ask again, when both ends were a "+").
    With both ends a "+", the output side is asked first. An empty list means nothing on
    that node can take the wire -- a "+" joined to a port of its own direction, or two
    "+"s on one node.

    Args:
        chunks: {prim path: chunk}, to find each "+"'s chunk.
        a, b: The wire's ends, each a PortRef or a PlusRef.

    Returns:
        (choices, the other end), or None when neither end is a "+" and the two can be
        connected as they are.
    """
    a_plus, b_plus = isinstance(a, PlusRef), isinstance(b, PlusRef)
    if not (a_plus or b_plus):
        return None
    if a_plus and b_plus:
        if a.node_path == b.node_path or a.is_input == b.is_input:
            return [], b
        out, inp = (b, a) if a.is_input else (a, b)
        chunk = chunks.get(out.node_path)
        return (plus_menu(chunk, out) if chunk is not None else []), inp
    plus, other = (a, b) if a_plus else (b, a)
    if other.is_input == plus.is_input or other.node_path == plus.node_path:
        return [], other
    chunk = chunks.get(plus.node_path)
    return (plus_menu(chunk, plus, other) if chunk is not None else []), other


def create_from_entry(scene, entry, usd_pos, nest=None) -> tuple[list, str]:
    """Create one menu entry's chunk(s) at a USD position.

    The sequence every frontend runs: set the position hook chunk_stage reads while a chunk
    is being added, add through the scene so the normal load path authors the prim, then
    clear it. Writing a prim directly would skip the registration the rest of the framework
    relies on.

    A chunk module is arbitrary user code, so this can fail in ways no frontend can
    anticipate -- but not in EVERY way: KeyboardInterrupt and SystemExit must still travel,
    and a bare Exception would hide real bugs behind a status line.

    Args:
        scene: The scene to add to.
        entry: The menu entry to create.
        usd_pos: Where the node goes, in USD coordinates.
        nest: The context to create the chunks in, from `nest_target`.

    Returns:
        (created chunks, error message); the message is "" on success.
    """
    if scene is None:
        return [], "no chunk session; cannot create"
    try:
        with chunk_stage.creating_at(usd_pos, loft=False), scene.creating_in(nest):
            created = entry.create()
            hold_until_wired(scene, nest, created)
            start_collapsed(created)
            for chunk in created:
                scene.add_chunk(chunk)
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        logger.exception("could not create %s", getattr(entry, "module_name", entry))
        return [], f"create failed: {type(exc).__name__}: {exc}"
    return created, ""


def group_into_chunkgroup(stage: Usd.Stage, scene, chunks: dict, prims: dict,
                          positions: dict, selected, to_usd) -> tuple[str, int]:
    """Put the selection in a new chunkgroup that takes its place in the exec chain.

    The sequence a user would otherwise do by hand: read the boundary, cut, make a group,
    paste inside it, then wire the group in where the selection used to be. The boundary is
    read BEFORE anything is removed, because deleting heals the exec chain closed as it
    goes and afterwards nothing records what used to attach where.

    The chunks pasted inside are wired to each other with connect_exec directly rather than
    through ports: they are inside a group the caller is not showing, so they have no ports
    there to look up. The caller saves, refreshes its chunk dict and reloads.

    Args:
        stage: The stage to author on.
        scene: The scene the chunks live in.
        chunks: Maps prim path to live chunk.
        prims: Maps prim path to prim.
        positions: Maps prim path to node position.
        selected: Prim paths of the selection.
        to_usd: Converts a relative clipboard position to USD coordinates; see
            `materialize`.

    Returns:
        (group prim path, how many nodes moved), or ("", 0) when there was nothing to do.
    """
    chosen = [p for p in selected if p in prims and p in positions]
    if not chosen or scene is None:
        return "", 0

    centre_x = sum(positions[p][0] for p in chosen) / len(chosen)
    centre_y = sum(positions[p][1] for p in chosen) / len(chosen)
    feeds, consumers = exec_boundary(stage, set(chosen))

    nodes, edges = snapshot_selection(chunks, prims, positions, scene, stage, set(chosen))
    if not nodes:
        return "", 0
    delete_chunks(chunks_for(chunks, chosen))

    registry = chunk_registry.ChunkRegistry()
    module = registry.get_chunk_module(chunk_naming.CHUNKGROUP_MODULE)
    made = (module.create() if module.loaded else module.load()) if module else None
    if not made:
        logger.error("no chunkgroup module registered; the selection has been deleted")
        return "", 0
    group = made[0]
    with chunk_stage.creating_at(to_usd(centre_x, centre_y)):
        scene.add_chunk(group)
    group_path = chunk_stage.get_chunk_prim_path(group)

    # Pasting inside the group: pointing the scene's current context at it is what diving
    # in before a paste amounts to.
    with scene.creating_in(group):
        pasted = materialize(
            scene, nodes,
            to_usd=lambda rel_x, rel_y: to_usd(centre_x + rel_x, centre_y + rel_y), nest=group)

    for edge in edges:
        src, dst = pasted.get(edge.src_index), pasted.get(edge.dst_index)
        if src is None or dst is None:
            continue
        if not (edge.src_attr == EXEC_OUTPUT and chunk_naming.is_exec_input_name(edge.dst_attr)):
            continue  # a typed param wire, not an exec one
        chunk_stage.connect_exec(stage, scene, chunk_stage.get_chunk_prim_path(src),
                                 chunk_stage.get_chunk_prim_path(dst),
                                 input_name=edge.dst_attr, append=True)

    attach_group(stage, scene, group_path, feeds, consumers)
    return group_path, len(nodes)


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------


def can_dive(chunks: dict, path: str) -> bool:
    """Whether `path` is a subnet the user may navigate into.

    Keyed on is_subnet, never on the CONTEXT flag. Both a chunkgroup and a chunk-in-chunk
    (AMDMaterialXLibrary, which creates `reference` and `bind_material` as an implementation
    detail) carry CONTEXT, so the flag cannot tell them apart, and only the chunkgroup may be
    dived into. A chunk hosting a referenced network (chunk_stage.is_network_host) is a
    subnet too.

    Args:
        chunks: Maps prim path to live chunk.
        path: Prim path of the node.

    Returns:
        True if the node can be dived into.
    """
    chunk = chunks.get(path)
    return chunk is not None and chunk_stage.is_subnet(chunk)


def parent_context(context: str, available) -> str | None:
    """The context enclosing this one, or None at the top.

    Walks up until it finds a path that actually holds chunks, rather than assuming the
    parent prim is a graph: a single rsplit lands on the group's own parent scope, which is
    a context only sometimes.

    Args:
        context: Prim path of the current context.
        available: Every context path, from `contexts`.

    Returns:
        The enclosing context's prim path, or None.
    """
    if not context or context == CHUNKS_ROOT:
        return None
    available = set(available)
    parent = context.rsplit("/", 1)[0]
    while parent:
        if parent in available:
            return parent
        if "/" not in parent.lstrip("/"):
            break
        parent = parent.rsplit("/", 1)[0]
    return CHUNKS_ROOT if CHUNKS_ROOT in available else None


# ---------------------------------------------------------------------------
# View and Output nodes
#
# The active view drives execution while there is one: chunk_stage.recook_for_view cooks
# its upstream tree and blocks everything else. With no active view a context cooks to its
# Output. A context with neither cooks NOTHING, which is why every frontend gives it an
# Output on open (default_view_slot -> ensure_default_output).
# ---------------------------------------------------------------------------

VIEW_MODULE = "view"
OUTPUT_MODULE = "output"
VIEW_SLOT_ATTR = "view:slot"
ACTIVE_VIEW_ATTR = chunk_naming.ACTIVE_VIEW_ATTR
VIEW_SLOTS = (1, 2)

#: The number a person picks the Output by (key 1, "Output [1]"). The view slots follow it,
#: see view_number.
OUTPUT_NUMBER = 1


def view_number(slot: int) -> int:
    """The number a view slot shows as and is picked by: its key, label and name.

    The Output is 1, so slot 1 is View 2 and slot 2 is View 3. Only the display moves:
    view:slot and chunk:activeView keep the slot, so files saved before read the same.

    Args:
        slot: A view slot, one of VIEW_SLOTS.

    Returns:
        The slot's number.
    """
    return slot + OUTPUT_NUMBER


def context_has_view(scene, context) -> bool:
    """True when this context -- or the whole graph, if context is None -- has a view."""
    return any(
        chunk_stage.is_view_chunk(chunk) and (context is None or chunk.get_context() == context)
        for chunk in scene.get_chunks()
    )


def free_view_slot(stage: Usd.Stage, parent_path: str) -> int | None:
    """The lowest unused slot among this container's views.

    Scoped to the container, not the stage: each graph has its own slots 1-2. A global
    scan runs out of slots once a few contexts have views, which made "Set View" silently
    do nothing and numbered the View{slot} names across contexts.
    """
    used = set()
    for prim in _views_in(stage, parent_path):
        slot = prim.GetAttribute(VIEW_SLOT_ATTR).Get()
        if slot is not None:
            used.add(slot)
    return next((slot for slot in VIEW_SLOTS if slot not in used), None)


def existing_view_slot_for(stage: Usd.Stage, target_prim_path: str) -> int | None:
    """The slot of a view already wired to this prim, if there is one."""
    for prim in stage.Traverse():
        if prim.GetTypeName() != CHUNK_TYPENAME or prim.GetAttribute(CHUNK_TYPE_ATTR).Get() != VIEW_MODULE:
            continue
        exec_in = prim.GetAttribute(EXEC_INPUT)
        if not (exec_in and exec_in.IsValid()):
            continue
        for conn in exec_in.GetConnections():
            if str(conn.GetPrimPath()) == target_prim_path:
                return prim.GetAttribute(VIEW_SLOT_ATTR).Get()
    return None


def _view_in_slot(stage: Usd.Stage, parent_path: str, slot: int) -> Usd.Prim | None:
    """The view holding `slot` in this container, or None."""
    for prim in _views_in(stage, parent_path):
        if prim.GetAttribute(VIEW_SLOT_ATTR).Get() == slot:
            return prim
    return None


def _views_in(stage: Usd.Stage, parent_path: str):
    """The view prims directly in one container.

    Slots are per container, so only its children can hold one -- reading those, rather than
    walking the whole stage for the few that match, keeps the cost to the graph's own size.
    Children by the default predicate, the same prims Traverse would have reached there.
    """
    parent = stage.GetPrimAtPath(parent_path) if parent_path else None
    for prim in parent.GetChildren() if parent else ():
        if prim.GetTypeName() == CHUNK_TYPENAME and prim.GetAttribute(CHUNK_TYPE_ATTR).Get() == VIEW_MODULE:
            yield prim


def _rewire_view(stage: Usd.Stage, view_prim: Usd.Prim, target_prim_path: str) -> None:
    """Point an existing view's (or Output's) exec input at `target_prim_path`."""
    exec_in = view_prim.GetAttribute(EXEC_INPUT)
    if not (exec_in and exec_in.IsValid()):
        exec_in = view_prim.CreateAttribute(EXEC_INPUT, Sdf.ValueTypeNames.Token, custom=False)
    # Update in place where the wire already lives, as connect() does.
    home = chunk_utils.get_attr_home_layer(exec_in)
    layer = home or chunk_utils.get_bookkeeping_layer(stage, None)
    with Usd.EditContext(stage, layer):
        exec_in.SetConnections([Sdf.Path(f"{target_prim_path}.{EXEC_OUTPUT}")])


def create_view_for(stage: Usd.Stage, scene, target_prim_path: str,
                    slot: int | None = None) -> int | None:
    """Create a view node wired to `target_prim_path`.

    All USD and registry work -- no toolkit -- so every frontend creates views the same way.

    Args:
        stage: The stage to author on.
        scene: The scene to add the view chunk to.
        target_prim_path: Prim path of the node to view.
        slot: The slot to put the view in ("Set View 2/3"). When that slot already has a
            view in this container, that view is re-pointed at the target instead of a
            second one being made. None takes the lowest free slot.

    Returns:
        The view's slot, or None if the target is missing or is itself a view. With no
        `slot`, a view already wired to that prim gives its EXISTING slot back rather than
        a duplicate being made, so a caller can simply activate what it gets either way.
    """
    target = stage.GetPrimAtPath(Sdf.Path(target_prim_path))
    if not target.IsValid():
        return None
    if target.GetAttribute(CHUNK_TYPE_ATTR).Get() == VIEW_MODULE:
        return None

    parent_path = str(Sdf.Path(target_prim_path).GetParentPath())
    if slot is not None:
        if slot not in VIEW_SLOTS:
            return None
        holder = _view_in_slot(stage, parent_path, slot)
        if holder is not None:
            _rewire_view(stage, holder, target_prim_path)
            return slot
    else:
        existing = existing_view_slot_for(stage, target_prim_path)
        if existing is not None:
            return existing
        slot = free_view_slot(stage, parent_path)
        if slot is None:
            return None

    registry = chunk_registry.ChunkRegistry()
    module = registry.get_chunk_module(VIEW_MODULE)
    if module is None:
        return None
    made = module.create() if module.loaded else module.load()
    if not made:
        return None
    view_chunk = made[0]
    view_chunk.name = f"View{view_number(slot)}"
    view_chunk.set_state(ChunkFlags.State.COLLAPSED)

    # Read the target's position BEFORE add_chunk: adding fires CHUNK_LOADED, which a
    # frontend may answer by rebuilding its graph.
    target_x, target_y = node_position(target)

    _add_to_graph_of(scene, view_chunk, target_prim_path)
    view_path = f"{chunk_stage._resolve_chunk_root(view_chunk)}/{view_chunk.name}"
    view_prim = stage.GetPrimAtPath(Sdf.Path(view_path))
    if not view_prim.IsValid():
        return None

    # First-time bookkeeping for a fresh chunk -- its exec wiring, slot marker and
    # position -- so it belongs wherever this chunk's Edit Target resolves to, not
    # wherever the stage's ambient edit target happens to point.
    with Usd.EditContext(stage, chunk_utils.get_bookkeeping_layer(stage, view_chunk)):
        exec_in = view_prim.GetAttribute(EXEC_INPUT)
        if not (exec_in and exec_in.IsValid()):
            exec_in = view_prim.CreateAttribute(EXEC_INPUT, Sdf.ValueTypeNames.Token,
                                                custom=False)
        exec_in.SetConnections([Sdf.Path(f"{target_prim_path}.{EXEC_OUTPUT}")])

        slot_attr = view_prim.CreateAttribute(VIEW_SLOT_ATTR, Sdf.ValueTypeNames.Int,
                                              custom=True)
        slot_attr.SetVariability(Sdf.VariabilityUniform)
        slot_attr.Set(slot)

        pos = view_prim.GetAttribute(POS_ATTR)
        if not pos:
            pos = view_prim.CreateAttribute(POS_ATTR, Sdf.ValueTypeNames.Float2)
        pos.Set(Gf.Vec2f(float(target_x) + 280.0, float(target_y) + 80.0))
    return slot


def context_has_output(scene, context) -> bool:
    """True when this context -- or the whole graph, if context is None -- has an Output."""
    return any(
        chunk_stage.is_output_chunk(chunk) and (context is None or chunk.get_context() == context)
        for chunk in scene.get_chunks()
    )


def _add_to_graph_of(scene, chunk, target_prim_path: str) -> None:
    """Add `chunk` to the graph `target_prim_path` is in.

    add_chunk parents to the scene's current context, which the Blender, Flet and ImGui
    graphs do not set when they dive. So a View or Output made for a chunk inside a group
    landed at the top level, wired across the group's edge, and the group had none of its
    own.

    Args:
        scene: The scene to add the chunk to.
        chunk: The new chunk.
        target_prim_path: Prim path of the chunk it is made for.
    """
    parent_path = str(Sdf.Path(target_prim_path).GetParentPath())
    group = nest_target(scene.get_context_for_prim_path(parent_path))
    with scene.creating_in(group) if group is not None else contextlib.nullcontext():
        scene.add_chunk(chunk)


def create_output_for(stage: Usd.Stage, scene, target_prim_path: str) -> str | None:
    """Create the Output of target_prim_path's graph, wired from it.

    All USD and registry work -- no toolkit -- so every frontend creates Outputs the same way.

    Args:
        stage: The stage to author on.
        scene: The scene to add the Output chunk to.
        target_prim_path: Prim path of the node that ends the chain.

    Returns:
        The Output's prim path, or None if the target is missing or is itself terminal, or
        there is no Output module.
    """
    target = stage.GetPrimAtPath(Sdf.Path(target_prim_path))
    if not target.IsValid():
        return None
    if target.GetAttribute(CHUNK_TYPE_ATTR).Get() in (VIEW_MODULE, OUTPUT_MODULE):
        return None

    module = chunk_registry.ChunkRegistry().get_chunk_module(OUTPUT_MODULE)
    if module is None:
        return None
    made = module.create() if module.loaded else module.load()
    if not made:
        return None
    output_chunk = made[0]
    output_chunk.set_state(ChunkFlags.State.COLLAPSED)

    # Read the target's position BEFORE add_chunk: adding fires CHUNK_LOADED, which a
    # frontend may answer by rebuilding its graph.
    target_x, target_y = node_position(target)

    _add_to_graph_of(scene, output_chunk, target_prim_path)
    output_path = chunk_stage.get_chunk_prim_path(output_chunk)
    output_prim = stage.GetPrimAtPath(Sdf.Path(output_path))
    if not output_prim.IsValid():
        return None

    # As for a view: first-time bookkeeping belongs where this chunk's Edit Target
    # resolves, not wherever the stage's ambient edit target points.
    with Usd.EditContext(stage, chunk_utils.get_bookkeeping_layer(stage, output_chunk)):
        exec_in = output_prim.GetAttribute(EXEC_INPUT)
        if not (exec_in and exec_in.IsValid()):
            exec_in = output_prim.CreateAttribute(EXEC_INPUT, Sdf.ValueTypeNames.Token,
                                                  custom=False)
        exec_in.SetConnections([Sdf.Path(f"{target_prim_path}.{EXEC_OUTPUT}")])

        pos = output_prim.GetAttribute(POS_ATTR)
        if not pos:
            pos = output_prim.CreateAttribute(POS_ATTR, Sdf.ValueTypeNames.Float2)
        pos.Set(Gf.Vec2f(float(target_x) + 280.0, float(target_y)))
    return output_path


def set_output_for(stage: Usd.Stage, scene, context, target_prim_path: str) -> str | None:
    """Wire context's Output from target_prim_path ("Set Output"), making one if it has none.

    A graph composed from several departments has an Output per layer; the strongest one is
    re-pointed, as the one this file is most likely to own.

    Args:
        stage: The stage to author on.
        scene: The scene the context lives in.
        context: The graph's context chunk, or None for the top level.
        target_prim_path: Prim path of the node that now ends the chain.

    Returns:
        The Output's prim path, or None if the target is missing or is itself a view or an
        Output.
    """
    target = stage.GetPrimAtPath(Sdf.Path(target_prim_path))
    if not target.IsValid() or target.GetAttribute(CHUNK_TYPE_ATTR).Get() in (VIEW_MODULE, OUTPUT_MODULE):
        return None
    output = chunk_stage.strongest_output(stage, scene, context)
    if output is None:
        return create_output_for(stage, scene, target_prim_path)
    output_prim = stage.GetPrimAtPath(Sdf.Path(chunk_stage.get_chunk_prim_path(output)))
    if not output_prim.IsValid():
        return None
    _rewire_view(stage, output_prim, target_prim_path)
    return str(output_prim.GetPath())


def ensure_default_output(stage: Usd.Stage, scene, context) -> str | None:
    """Give this context an Output if it has neither an Output nor a view.

    A context with neither cooks nothing, so this is what makes a new network run. A file
    saved before Outputs, with only views, is left as it is: its active view still drives it.

    Args:
        stage: The stage to author on.
        scene: The scene the context lives in.
        context: The context's chunk.

    Returns:
        The new Output's prim path, or None if there was nothing to do.
    """
    if context_has_output(scene, context) or context_has_view(scene, context):
        return None
    tails = chunk_stage.exec_tails(stage, scene, context)
    if not tails:
        return None
    return create_output_for(stage, scene, chunk_stage.get_chunk_prim_path(tails[0]))


def ensure_default_view(stage: Usd.Stage, scene, context) -> int | None:
    """Give this context a view if it has none, wired to the end of its exec chain.

    A context with no view cooks nothing, so this is what makes a freshly opened network
    actually run.

    Args:
        stage: The stage to author on.
        scene: The scene the context lives in.
        context: The context's chunk.

    Returns:
        The slot to activate, or None if there was nothing to do.
    """
    if context_has_view(scene, context):
        return None
    tails = chunk_stage.exec_tails(stage, scene, context)
    if not tails:
        return None
    return create_view_for(stage, scene, chunk_stage.get_chunk_prim_path(tails[0]))


def context_prim(stage: Usd.Stage, context: str) -> Usd.Prim | None:
    """The prim a context's view state lives on, or None."""
    if not stage or not context:
        return None
    prim = stage.GetPrimAtPath(Sdf.Path(context))
    return prim if prim and prim.IsValid() else None


def read_active_slot(stage: Usd.Stage, context: str) -> int:
    """The view slot driving execution in this context, 0 for none.

    Stored as chunk:activeView on the CONTEXT prim, which is where every frontend reads and
    writes -- so a file saved with slot 2 active opens on slot 2 in any of them. Slots are
    per context: a tab view and a group view can both be slot 1 without colliding.

    Args:
        stage: The stage to read.
        context: Prim path of the context.

    Returns:
        The active slot, or 0.
    """
    prim = context_prim(stage, context)
    if prim is None:
        return 0
    attr = prim.GetAttribute(ACTIVE_VIEW_ATTR)
    return int(attr.Get() or 0) if attr and attr.IsValid() else 0


def write_active_slot(stage: Usd.Stage, context: str, slot: int) -> None:
    """Record which slot is active, or clear the opinion when slot is 0.

    Cleared rather than written as a 0: an authored 0 and an absent attribute would
    otherwise be two spellings of "no active view", and only one of them survives a
    composition arc.

    Args:
        stage: The stage to author on.
        context: Prim path of the context.
        slot: The active slot, or 0 for none.
    """
    prim = context_prim(stage, context)
    if prim is None:
        return
    if slot:
        attr = prim.GetAttribute(ACTIVE_VIEW_ATTR)
        if not (attr and attr.IsValid()):
            attr = prim.CreateAttribute(ACTIVE_VIEW_ATTR, Sdf.ValueTypeNames.Int,
                                        custom=True)
        attr.Set(int(slot))
    elif (attr := prim.GetAttribute(ACTIVE_VIEW_ATTR)) and attr.IsValid():
        prim.RemoveProperty(ACTIVE_VIEW_ATTR)


def activate_view_slot(stage: Usd.Stage, scene, context: str, chunks: dict,
                       slot: int) -> tuple[bool, str]:
    """Switch which view drives execution, and recook.

    The cooking is chunk_stage.recook_for_view, the same call the Qt graph makes: it blocks
    and mutes everything outside the active view's upstream tree, so this is a real
    execution switch rather than a highlight.

    The slot is resolved BEFORE anything is written, so switching to an empty slot never
    persists a slot with no view behind it.

    Args:
        stage: The stage to author on.
        scene: The scene the context lives in.
        context: Prim path of the context.
        chunks: Maps prim path to live chunk.
        slot: The slot to activate, or 0 for none.

    Returns:
        (changed, status). `changed` is False only when nothing was written, so a caller
        knows whether it needs to save. A recook that raises still counts as changed: the
        slot is authored by then.
    """
    if context_prim(stage, context) is None or scene is None:
        return False, "no context to switch views in"
    context_chunk = chunks.get(context)
    view_chunk = None
    if slot:
        view_chunk = chunk_stage.find_view_chunk_for_slot(slot, stage, scene, context_chunk)
        if view_chunk is None:
            return False, f"no view in slot {slot}"

    write_active_slot(stage, context, slot)
    try:
        chunk_stage.recook_for_view(stage, scene, context_chunk, view_chunk)
    except Exception as exc:  # noqa: BLE001
        # Deliberately wide, and one of the few left that is: a recook executes the stale chunks
        # upstream of the view, which is arbitrary user code and can raise anything. Losing
        # the window because one chunk is broken would be worse than reporting it. Logged
        # as well as returned, or the traceback is gone for good.
        logger.exception("recook failed while switching view slot")
        return True, f"recook failed: {type(exc).__name__}"
    return True, f"view {slot} active" if slot else "no active view"


def recook_active(stage: Usd.Stage, scene, context: str, chunks: dict) -> str:
    """Recook a context to what drives it now, after a structural change.

    What drives a context is its active view, or with none its Output. A wire, a deleted
    node or a new one changes what that reaches, and recook_for_view is what follows it:
    it unblocks and cooks what is newly reached, and blocks and mutes what is not, so only
    the view's tree cooks. Qt runs it after every structural edit (_recook_active_view);
    this is the same step for the frontends that share the engine. Without it, a node
    wired in after a view switch stayed blocked, and an unwired one cooked on every edit.

    Args:
        stage: The stage.
        scene: The scene the context lives in.
        context: Prim path of the context.
        chunks: Prim path -> chunk, as a frontend keeps them.

    Returns:
        A status message if the recook failed, else "".
    """
    if scene is None or context_prim(stage, context) is None:
        return ""
    owner = context_chunk(scene, chunks, context)
    slot = read_active_slot(stage, context)
    view = chunk_stage.find_view_chunk_for_slot(slot, stage, scene, owner) if slot else None
    try:
        chunk_stage.recook_for_view(stage, scene, owner, view)
    except Exception as exc:  # noqa: BLE001
        # Wide for the reason activate_view_slot's is: a recook runs user modules.
        logger.exception("recook failed after a graph change")
        return f"recook failed: {type(exc).__name__}"
    return ""


def new_view_slot(stage: Usd.Stage, scene, context_chunk,
                  target_path: str | None = None) -> int | None:
    """Wire a view to `target_path`, or to the end of the chain when it is None.

    Slot allocation is scoped to the container and a view already wired to the target is
    reused rather than duplicated -- see create_view_for.

    Args:
        stage: The stage to author on.
        scene: The scene the context lives in.
        context_chunk: The context's chunk.
        target_path: Prim path of the node to view, or None for the chain's tail.

    Returns:
        The view's slot, or None if nothing was created.
    """
    if scene is None:
        return None
    if target_path is None:
        return ensure_default_view(stage, scene, context_chunk)
    return create_view_for(stage, scene, target_path)


def default_view_slot(stage: Usd.Stage, scene, context: str,
                      context_chunk) -> tuple[int | None, bool]:
    """The view to give a context on open -- none, now that a context gets an Output.

    A context with neither an Output nor a view gets an Output (ensure_default_output),
    and is recooked to it here, so there is no slot to activate. A view is only made when
    no Output module is registered.

    ensure_default_view returns the EXISTING slot when a view is already wired to the tail,
    so a file that already records a slot must not have it activated again -- that would
    reset whichever view the user had chosen.

    Without a view nothing cooks at all, so a network would open looking correct and do
    nothing.

    Args:
        stage: The stage to author on.
        scene: The scene the context lives in.
        context: Prim path of the context.
        context_chunk: The context's chunk.

    Returns:
        (slot, activate). slot is None when there is nothing to do; `activate` is False when
        the file already records a slot.
    """
    if scene is None:
        return None, False
    if context_has_output(scene, context_chunk):
        return None, False
    try:
        made = ensure_default_output(stage, scene, context_chunk)
        if made is not None:
            chunk_stage.recook_for_view(stage, scene, context_chunk, None)
            return None, False
    except (AttributeError, KeyError, RuntimeError, ValueError):
        logger.exception("could not create a default Output")
        return None, False
    already = read_active_slot(stage, context)
    try:
        slot = ensure_default_view(stage, scene, context_chunk)
    except (AttributeError, KeyError, RuntimeError, ValueError):
        logger.exception("could not create a default view")
        return None, False
    if slot is None:
        return None, False
    return slot, not already
