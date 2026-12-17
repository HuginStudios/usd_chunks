"""Regression coverage for collapsing a node (or the whole chunk) leaving its typed
(inputs:/outputs:) ports in a sane, non-overlapping state.

Before this fix, ChunkNodeItem._place_param_ports_collapsed placed EVERY connectable
param's ports at the exact same point -- header centre, which is also where the exec
in/out ports already live -- so a collapsed node with any params at all stacked its exec
ports, every param's input port, and every param's output port three-deep on two single
pixels. Whichever port item happened to be topmost in z-order ate all hover/click, so a
real wire could look like it had landed on an entirely different port than it actually
had, and the node never grew past header height to make room for any of it either.
"""

from __future__ import annotations

import time

import pytest
from pxr import Usd
from PySide6 import QtCore, QtWidgets

from usd_chunks import chunk as chunk_mod
from usd_chunks.chunk_stage import get_chunk_prim_path, initialize as _chunk_usd_init
from usd_chunks import chunk_registry
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.frontends.qt.factory import ChunkWidgetDocker
from usd_chunks.frontends.qt.widgets import ContainerWidget
from usd_chunks.frontends.qt import nodegraph
from usd_chunks.graph import engine as chunk_graph

from chunk_stubs import register_stub_module
from qt_wait import pump_until


class _DummyScene(SceneSender):
    def get_stage(self):
        return None

    def get_selected_prims(self):
        return []


def _mk(mod, scene):
    cs = mod.create() if mod.loaded else mod.load()
    for c in cs:
        scene.add_chunk(c)
    return cs[0]


def _pump(qapp, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()



@pytest.fixture
def graph(qapp):
    """Fresh stage per test -- this file is small enough that per-test isolation (see
    tests/test_dragdrop_import.py's fixture docstring for the leak this trades off
    against) is worth it over sharing state across collapse/expand transitions."""
    stage = Usd.Stage.CreateInMemory()

    class _StageScene(_DummyScene):
        def get_stage(self):
            return stage

    scene = _StageScene()
    reg = chunk_registry.ChunkRegistry()
    reg.initialize(scene, "pytest")
    lm = chunk_registry.ChunkLayerManager()
    lm.initialize(stage)
    _chunk_usd_init(stage, scene)

    docker = ChunkWidgetDocker()
    docker.resize(500, 600)
    docker.show()
    qapp.processEvents()

    return qapp, reg, scene, docker


def _wire_tx(gv, a, b):
    a_path = str(a.prim.GetPath())
    b_path = str(b.prim.GetPath())
    pump_until(QtWidgets.QApplication.instance(),
                lambda: a.get_port(f"{a_path}.outputs:tx") and b.get_port(f"{b_path}.inputs:tx"))
    a_out = a.get_port(f"{a_path}.outputs:tx")
    b_in = b.get_port(f"{b_path}.inputs:tx")
    assert a_out is not None and b_in is not None, "typed ports must exist by now"
    gv._author_connection(a_out, b_in)
    gv.scene()._build_edges()


def test_collapsing_an_unwired_node_leaves_no_typed_ports(graph) -> None:
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("transform")
    chunk = _mk(mod, scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)

    chunk.set_state(ChunkFlags.State.COLLAPSED)
    _pump(qapp, 0.2)

    assert node._height == nodegraph._NODE_HEADER_H
    assert node._typed_ports == []


def test_a_node_collapsed_before_its_proxy_settles_keeps_its_body_hidden(graph) -> None:
    """Regression: a chunk collapsed the instant it's created (e.g. restored already-COLLAPSED
    from a saved scene) has its state set before ChunkNodeItem's own STATE_CHANGED listener
    exists to react to it -- there is no transition to trigger _set_collapsed's hide.

    create_proxy() itself is aware of this (checks has_state(COLLAPSED) directly rather than
    relying on the notice), but the node's own height settling shortly after fires
    ChunkGraphScene._on_heights_settled -> ChunkGraphView._apply_lod -> set_body_visible(True)
    for every node in view range, and that path used to force every proxy visible regardless
    of collapse state -- silently undoing create_proxy()'s hide a moment later and leaving the
    node showing its full param body outside its own (correctly small) header-height box."""
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("transform")
    chunk = _mk(mod, scene)
    # Collapse immediately, before processEvents() lets the node/proxy get built at all.
    chunk.set_state(ChunkFlags.State.COLLAPSED)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)  # long enough for the proxy to build and heights to settle

    assert node._height == nodegraph._NODE_HEADER_H
    # A folded node builds no body until it is opened; one that has a body keeps it hidden.
    assert node._proxy is None or not node._proxy.isVisible()


def test_collapsing_a_wired_node_keeps_the_connected_ports_off_the_exec_ports(graph) -> None:
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("transform")
    a, b = _mk(mod, scene), _mk(mod, scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node_a = gv.scene()._nodes[get_chunk_prim_path(a)]
    node_b = gv.scene()._nodes[get_chunk_prim_path(b)]
    _pump(qapp, 0.3)

    _wire_tx(gv, node_a, node_b)

    node_b.chunk.set_state(ChunkFlags.State.COLLAPSED)
    _pump(qapp, 0.2)

    # The node must have grown past a bare header to make room for the connected port.
    assert node_b._height > nodegraph._NODE_HEADER_H

    tx_in = node_b.get_port(f"{node_b.prim.GetPath()}.inputs:tx")
    assert tx_in is not None, "the connected param's port must still exist while collapsed"
    assert tx_in.pos().y() != node_b._exec_in_port.pos().y(), (
        "a connected data port must not land on the exec port's own position"
    )


def test_collapsing_a_node_with_two_connected_inputs_does_not_stack_their_ports(graph) -> None:
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("transform")
    a, b = _mk(mod, scene), _mk(mod, scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node_a = gv.scene()._nodes[get_chunk_prim_path(a)]
    node_b = gv.scene()._nodes[get_chunk_prim_path(b)]
    _pump(qapp, 0.3)

    a_path = str(node_a.prim.GetPath())
    b_path = str(node_b.prim.GetPath())

    _wire_tx(gv, node_a, node_b)
    a_ty_out = node_a.get_port(f"{a_path}.outputs:ty")
    b_ty_in = node_b.get_port(f"{b_path}.inputs:ty")
    assert a_ty_out is not None and b_ty_in is not None
    gv._author_connection(a_ty_out, b_ty_in)
    gv.scene()._build_edges()

    node_b.chunk.set_state(ChunkFlags.State.COLLAPSED)
    _pump(qapp, 0.2)

    tx_in = node_b.get_port(f"{b_path}.inputs:tx")
    ty_in = node_b.get_port(f"{b_path}.inputs:ty")
    assert tx_in is not None and ty_in is not None
    # tx, ty and the exec-in port all share the same side (x=0) -- collapsing must not
    # collapse them onto the same point too.
    positions = {p.pos().y() for p in (tx_in, ty_in, node_b._exec_in_port)}
    assert len(positions) == 3


def _container_for(node, group):
    """The real ContainerWidget backing an inner Group param, found the way the actual
    minimize button lives -- not the chunk-level state API, which (per live testing) does
    not reliably drive the same collapse path a real click does."""
    for w in node._proxy.widget().findChildren(ContainerWidget):
        if w.group is group:
            return w
    return None


def _expanded_container(qapp, node, group):
    """The group's ContainerWidget, expanded and settled.

    scatter_points ships its param groups collapsed (it is a tall chunk), so a test about
    *collapsing* one has to open it first -- otherwise the click below is a no-op and the
    params never get the ports the test is checking.
    """
    container = _container_for(node, group)
    assert container is not None
    if not container.minimize_button.isChecked():
        container.minimize_button.setChecked(True)
        _pump(qapp, 0.3)
    return container


def test_collapsing_an_inner_group_hides_its_unconnected_params_ports(graph) -> None:
    """The design half of the report: a param whose group just collapsed has nothing to
    point a port at and no wire that needs one, so it should not draw one at all --
    matching how a fully collapsed node already treats its own unwired params."""
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("scatter_points")
    chunk = _mk(mod, scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)

    var_group = chunk.get_param("Variation")
    assert var_group is not None, "scatter_points must still have a Variation group with 2+ params"
    container = _expanded_container(qapp, node, var_group)

    container.minimize_button.setChecked(False)  # the real click path: toggled -> set_expanded
    _pump(qapp, 0.3)

    node_path = str(node.prim.GetPath())
    assert node.get_port(f"{node_path}.inputs:scale_min") is None
    assert node.get_port(f"{node_path}.inputs:scale_max") is None


def test_collapsing_an_inner_group_updates_immediately_and_spaces_wired_ports(graph) -> None:
    """The timing half of the report: the rebuild must not depend on some unrelated later
    event (e.g. deselecting the node, which _set_collapsed's own branch happens to also
    kick a rebuild for) -- collapsing the group itself must be enough on its own. And two
    params sharing that group's collapsed anchor must not land on each other's port."""
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("scatter_points")
    a = _mk(reg.get_chunk_module("transform"), scene)
    chunk = _mk(mod, scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node_a = gv.scene()._nodes[get_chunk_prim_path(a)]
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)

    node_path = str(node.prim.GetPath())
    a_path = str(node_a.prim.GetPath())
    var_group = chunk.get_param("Variation")
    assert var_group is not None
    container = _expanded_container(qapp, node, var_group)
    a_out = node_a.get_port(f"{a_path}.outputs:tx")
    scale_min_in = node.get_port(f"{node_path}.inputs:scale_min")
    scale_max_in = node.get_port(f"{node_path}.inputs:scale_max")
    assert a_out is not None and scale_min_in is not None and scale_max_in is not None
    gv._author_connection(a_out, scale_min_in)
    a_out2 = node_a.get_port(f"{a_path}.outputs:ty")
    assert a_out2 is not None
    gv._author_connection(a_out2, scale_max_in)
    gv.scene()._build_edges()

    height_before = node._height
    container.minimize_button.setChecked(False)
    _pump(qapp, 0.3)  # no deselect anywhere in this test
    pump_until(qapp, lambda: node._height < height_before)

    scale_min_in = node.get_port(f"{node_path}.inputs:scale_min")
    scale_max_in = node.get_port(f"{node_path}.inputs:scale_max")
    assert scale_min_in is not None and scale_max_in is not None, "connected params must keep a port"
    assert scale_min_in.pos().y() != scale_max_in.pos().y(), "must not stack on the shared group anchor"
    assert node._height < height_before, "the node must shrink once the group collapses"


def test_a_plain_hidden_param_gets_no_floating_port(graph) -> None:
    """Regression: reported live -- a fresh Layer node showed two extra ports well
    below the node's own body, disconnected from anything drawn.

    _place_param_ports's rewrite for the collapsed-group case (see the other tests in
    this file) accidentally dropped the widget.isVisible() check for every OTHER param --
    Layer's Index field (insert_index) is HIDDEN by default (only shown once
    Insert == "Index"), is not inside any group at all, so _nearest_collapsed_group finds
    nothing for it, and it fell straight into the "just use the widget's own position"
    branch. Qt stops laying out a hidden widget, so that position is stale/meaningless
    rather than just off-screen -- which is exactly what put a port floating below the
    node. A param hidden for a reason that isn't a collapsed group must fall back to the
    nearest visible ContainerWidget ancestor (skipping entirely if there isn't one, as a
    top-level hidden param like this has none), same as it did before that rewrite.

    Layer's Insert mode is gone (its layer goes where its chunk is wired); Sublayer and the
    Default Prim field it shows when off are the same value-driven hide and show."""
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("layer")
    chunk = _mk(mod, scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)

    sublayer = chunk.get_param("sublayer")
    assert sublayer is not None and sublayer.value is True, "Default Prim starts hidden by default"

    node_path = str(node.prim.GetPath())
    assert node.get_port(f"{node_path}.inputs:default_prim") is None
    assert node.get_port(f"{node_path}.outputs:default_prim") is None

    # Nothing left over from the hidden field should sit outside the node's own body.
    for port in node._typed_ports:
        y = port.pos().y()
        assert 0 <= y <= node._height, f"{port.attr_path} floats outside the node at y={y}"


def test_a_param_re_hiding_drops_its_port_without_needing_deselect(graph) -> None:
    """Regression: reported live -- switching Layer's Insert from Append to Index
    (showing the Index field) and back to Append (hiding it again) left the Index port
    on screen until something unrelated (deselecting the node) forced a fresh layout
    pass. Showing it worked fine; only re-hiding didn't update promptly.

    Nothing previously told ChunkNodeItem that a plain param's own HIDDEN state had
    changed -- PARAM_ADDED/PARAM_REMOVED cover new/removed params, and a group's own
    toggle_anim.finished covers a *group* collapsing, but a param hidden directly via
    set_state(HIDDEN) (no group, no animation involved) had nothing wired to it at all,
    leaving it dependent on geometryChanged happening to fire from the resulting Qt
    layout change -- which, like the group-collapse case, does not reliably happen for a
    widget disappearing specifically.

    Layer's Insert mode is gone (its layer goes where its chunk is wired); Sublayer and the
    Default Prim field it shows when off are the same value-driven hide and show."""
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("layer")
    chunk = _mk(mod, scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)

    node_path = str(node.prim.GetPath())
    sublayer = chunk.get_param("sublayer")
    assert sublayer is not None

    sublayer.value = False
    pump_until(qapp, lambda: node.get_port(f"{node_path}.inputs:default_prim") is not None)
    assert node.get_port(f"{node_path}.inputs:default_prim") is not None, "Default Prim must appear once shown"

    sublayer.value = True
    _pump(qapp, 0.3)  # no deselect anywhere in this test

    assert node.get_port(f"{node_path}.inputs:default_prim") is None, "Default Prim must disappear once re-hidden"
    assert node.get_port(f"{node_path}.outputs:default_prim") is None


_GF = (
    ChunkFlags.GroupFlags.COLLAPSABLE
    | ChunkFlags.GroupFlags.LABELED
    | ChunkFlags.GroupFlags.FRAMED
)


def _nested_group_module():
    """A chunk whose folded Outer group holds a collapsable Inner group with two params.

    Outer starts collapsed, so its contents -- Inner's ContainerWidget included -- are
    only built on first expand (ContainerWidget.ensure_children_built), after the node's
    proxy already exists.
    """
    module = register_stub_module()

    def main():
        c = chunk_mod.Chunk(module.module_name)
        outer = chunk_mod.Group("Outer", flags=_GF)
        inner = chunk_mod.Group("Inner", flags=_GF)
        inner.add_param(chunk_mod.Slider("wired", "Wired", default_value=1.0))
        inner.add_param(chunk_mod.Slider("unwired", "Unwired", default_value=1.0))
        outer.add_param(inner)
        outer.set_state(ChunkFlags.State.COLLAPSED)
        c.add_param(outer)
        return c

    module.module.main = main
    return module


def test_collapsing_a_group_built_after_the_proxy_moves_its_ports(graph) -> None:
    """Regression: reported live on V-Ray settings -- opening a folded group and then
    collapsing a group nested in it left every port where its params used to be.

    The node hooked each group's toggle_anim.finished only for the groups that existed
    when its proxy was built, and a nested group in a folded one is built later, on the
    parent's first expand. Its collapse never asked for a port rebuild, so the unwired
    param kept a port and the wired one stayed below the group's header.
    """
    qapp, reg, scene, docker = graph
    src = _mk(reg.get_chunk_module("transform"), scene)
    chunk = _mk(_nested_group_module(), scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node_src = gv.scene()._nodes[get_chunk_prim_path(src)]
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)

    inner = chunk.get_param("Inner")
    assert inner is not None
    assert _container_for(node, inner) is None, "Inner must not be built while Outer is folded"
    _expanded_container(qapp, node, chunk.get_param("Outer"))
    inner_container = _expanded_container(qapp, node, inner)

    node_path = str(node.prim.GetPath())
    src_out = node_src.get_port(f"{node_src.prim.GetPath()}.outputs:tx")
    wired_in = node.get_port(f"{node_path}.inputs:wired")
    assert src_out is not None and wired_in is not None
    gv._author_connection(src_out, wired_in)
    gv.scene()._build_edges()
    assert node.get_port(f"{node_path}.inputs:unwired") is not None

    height_before = node._height
    inner_container.minimize_button.setChecked(False)
    pump_until(qapp, lambda: node._height < height_before)

    assert node._height < height_before, "the node must shrink once Inner collapses"
    assert node.get_port(f"{node_path}.inputs:unwired") is None, "an unwired param drops its port"
    wired_in = node.get_port(f"{node_path}.inputs:wired")
    assert wired_in is not None, "a wired param keeps its port"
    header_y = nodegraph._NODE_HEADER_H + inner_container.mapTo(
        node._proxy.widget(), inner_container.rect().center()
    ).y()
    assert abs(wired_in.pos().y() - header_y) <= inner_container.height(), (
        "the wired port must sit at Inner's header"
    )


def _hidden_in_group_module():
    """A chunk whose open Material group shows one param and hides another, as a menu that shows only
    the boxes its choice reads does. Loose is hidden too, in no group."""
    module = register_stub_module()

    def main():
        c = chunk_mod.Chunk(module.module_name)
        group = chunk_mod.Group("Material", flags=_GF)
        group.add_param(chunk_mod.Slider("shown", "Shown", default_value=1.0))
        group.add_param(chunk_mod.Slider("wired", "Wired", default_value=1.0))
        hidden = chunk_mod.Slider("hidden", "Hidden", default_value=1.0)
        hidden.set_state(ChunkFlags.State.HIDDEN)
        group.add_param(hidden)
        c.add_param(group)
        loose = chunk_mod.Slider("loose", "Loose", default_value=1.0)
        loose.set_state(ChunkFlags.State.HIDDEN)
        c.add_param(loose)
        return c

    module.module.main = main
    return module


def test_a_hidden_param_in_an_open_group_has_no_port_unless_wired(graph) -> None:
    """Regression: a param hidden on its own inside an open group kept a port, parked at the middle of
    the group: a stray dot beside whichever row sat there. Unwired, it has nothing to point at, as in a
    collapsed group; wired, it keeps its port so the wire still lands."""
    qapp, reg, scene, docker = graph
    src = _mk(reg.get_chunk_module("transform"), scene)
    chunk = _mk(_hidden_in_group_module(), scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node_src = gv.scene()._nodes[get_chunk_prim_path(src)]
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)

    node_path = str(node.prim.GetPath())
    pump_until(qapp, lambda: node.get_port(f"{node_path}.inputs:shown") is not None)
    assert node.get_port(f"{node_path}.inputs:shown") is not None
    assert node.get_port(f"{node_path}.inputs:hidden") is None, "an unwired hidden param has no port"
    assert node.get_port(f"{node_path}.outputs:hidden") is None

    src_out = node_src.get_port(f"{node_src.prim.GetPath()}.outputs:tx")
    wired_in = node.get_port(f"{node_path}.inputs:wired")
    assert src_out is not None and wired_in is not None
    gv._author_connection(src_out, wired_in)
    gv.scene()._build_edges()
    chunk.get_param("wired").set_state(ChunkFlags.State.HIDDEN)
    _pump(qapp, 0.3)
    assert node.get_port(f"{node_path}.inputs:wired") is not None, "a wired hidden param keeps its port"


def _float_ref(node_path: str, attr: str, param=None) -> chunk_graph.PortRef:
    return chunk_graph.PortRef(
        node_path, f"{node_path}.{attr}", chunk_graph.PORT_FLOAT, attr.startswith("inputs:"), param=param
    )


def _edge_into(gv, port) -> bool:
    return any(edge.dst_port is port for edge in gv.scene()._edges)


def test_wiring_a_hidden_param_from_elsewhere_gives_it_a_port(graph) -> None:
    """Regression: a param already hidden when it got wired, by a script or an expression rather than a
    drag in this view, had no port for the wire to be drawn into, so the wire never showed. Cutting it
    left the port behind, the stray dot again."""
    qapp, reg, scene, docker = graph
    src = _mk(reg.get_chunk_module("transform"), scene)
    chunk = _mk(_hidden_in_group_module(), scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)

    node_path = str(node.prim.GetPath())
    src_path = get_chunk_prim_path(src)
    stage = gv.scene()._stage
    chunks = {src_path: src, node_path: chunk}
    hidden_ref = _float_ref(node_path, "inputs:hidden", chunk.get_param("hidden"))
    assert node.get_port(hidden_ref.attr_path) is None
    assert chunk_graph.connect(stage, _float_ref(src_path, "outputs:tx"), hidden_ref, chunks) is not None

    pump_until(qapp, lambda: node.get_port(hidden_ref.attr_path) is not None)
    port = node.get_port(hidden_ref.attr_path)
    assert port is not None, "a hidden param wired from elsewhere gets its port"
    pump_until(qapp, lambda: _edge_into(gv, node.get_port(hidden_ref.attr_path)))
    assert _edge_into(gv, node.get_port(hidden_ref.attr_path)), "the wire is drawn into it"

    prims = {path: n.prim for path, n in gv.scene()._nodes.items()}
    chunk_graph.disconnect(stage, hidden_ref, prims, chunks, heal=False)
    pump_until(qapp, lambda: node.get_port(hidden_ref.attr_path) is None)
    assert node.get_port(hidden_ref.attr_path) is None, "cut, it drops its port again"


def test_a_pasted_wire_into_a_hidden_param_lands(graph) -> None:
    """Regression: copy and paste dropped a wire into a param hidden on the pasted node. A pasted node
    has no wires yet when its ports are placed, so the hidden param had no port to wire to."""
    qapp, reg, scene, docker = graph
    src = _mk(reg.get_chunk_module("transform"), scene)
    chunk = _mk(_hidden_in_group_module(), scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    _pump(qapp, 0.3)

    node_path = get_chunk_prim_path(chunk)
    src_path = get_chunk_prim_path(src)
    chunks = {src_path: src, node_path: chunk}
    hidden_ref = _float_ref(node_path, "inputs:hidden", chunk.get_param("hidden"))
    assert chunk_graph.connect(gv.scene()._stage, _float_ref(src_path, "outputs:tx"), hidden_ref, chunks)
    _pump(qapp, 0.3)

    scene.set_selected_chunks([src, chunk])
    gv._copy_selected_to_clipboard()
    pasted = gv._paste_clipboard_at(QtCore.QPointF(400, 400))
    copy = next(c for c in pasted if c.get_param("hidden") is not None)
    src_copy = next(c for c in pasted if c is not copy)
    copy_path = get_chunk_prim_path(copy)
    pump_until(qapp, lambda: gv.scene()._nodes.get(copy_path) is not None)
    copy_node = gv.scene()._nodes[copy_path]
    attr_path = f"{copy_path}.inputs:hidden"
    pump_until(qapp, lambda: _edge_into(gv, copy_node.get_port(attr_path)))
    conns = copy_node.prim.GetAttribute("inputs:hidden").GetConnections()
    assert [str(c.GetPrimPath()) for c in conns] == [get_chunk_prim_path(src_copy)], "the pasted wire is authored"
    assert copy_node.get_port(attr_path) is not None, "the pasted hidden param has its port"
    assert _edge_into(gv, copy_node.get_port(attr_path)), "and the wire is drawn into it"



def test_a_port_rebuild_while_zoomed_out_keeps_the_ports(graph) -> None:
    """Regression: a port rebuild while far zoom hid the body (a param shown or hidden, a wire made
    from a script) read a body with no layout and dropped every typed port. Zooming back in did not
    bring them back."""
    qapp, reg, scene, docker = graph
    chunk = _mk(reg.get_chunk_module("transform"), scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)
    pump_until(qapp, node.is_height_settled)
    names = sorted(port.attr_path for port in node._typed_ports)
    assert names, "an open Transform has typed ports"

    node.set_body_visible(False)
    assert node._lod_simple, "the body must be down for far zoom"
    node._rebuild_typed_ports()
    assert sorted(port.attr_path for port in node._typed_ports) == names, "zoomed out, the ports stay"

    node.set_body_visible(True)
    _pump(qapp, 0.5)
    assert sorted(port.attr_path for port in node._typed_ports) == names, "zoomed in, the ports are all there"


def _wire_hidden(qapp, gv, src, chunk, pairs) -> None:
    """Wire src's outputs into chunk's hidden params from outside the view, as a script does."""
    src_path, node_path = get_chunk_prim_path(src), get_chunk_prim_path(chunk)
    chunks = {src_path: src, node_path: chunk}
    for out_name, in_name in pairs:
        dst = _float_ref(node_path, f"inputs:{in_name}", chunk.get_param(in_name))
        assert chunk_graph.connect(gv.scene()._stage, _float_ref(src_path, f"outputs:{out_name}"), dst, chunks)
    node = gv.scene()._nodes[node_path]
    pump_until(qapp, lambda: all(node.get_port(f"{node_path}.inputs:{name}") for _, name in pairs))


def test_a_wired_hidden_param_in_no_group_keeps_its_port(graph) -> None:
    """Regression: a wired param hidden in no group had no group to anchor its port at, so it got no
    port and its wire vanished. It sits at the top of the body instead."""
    qapp, reg, scene, docker = graph
    src = _mk(reg.get_chunk_module("transform"), scene)
    chunk = _mk(_hidden_in_group_module(), scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)
    node_path = str(node.prim.GetPath())
    assert node.get_port(f"{node_path}.inputs:loose") is None, "unwired, it has no port"

    _wire_hidden(qapp, gv, src, chunk, [("tx", "loose")])

    port = node.get_port(f"{node_path}.inputs:loose")
    assert port is not None, "wired, it has a port for the wire to land on"
    assert nodegraph._NODE_HEADER_H <= port.pos().y() <= node._height, "inside the body"
    pump_until(qapp, lambda: _edge_into(gv, node.get_port(f"{node_path}.inputs:loose")))
    assert _edge_into(gv, node.get_port(f"{node_path}.inputs:loose"))


def test_wired_hidden_params_in_one_group_do_not_share_a_port(graph) -> None:
    """Regression: every wired hidden param in a group had its port at the group's middle, maybe on a
    shown row's port, and two of them stacked on one pixel, where the top one takes every click. The
    first sits on the group's header, which has no port of its own; the next ones step down from it."""
    qapp, reg, scene, docker = graph
    src = _mk(reg.get_chunk_module("transform"), scene)
    chunk = _mk(_hidden_in_group_module(), scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)
    node_path = str(node.prim.GetPath())

    def y(name):
        return node.get_port(f"{node_path}.inputs:{name}").pos().y()

    _wire_hidden(qapp, gv, src, chunk, [("ty", "hidden")])
    assert abs(y("hidden") - y("shown")) >= nodegraph._PORT_RADIUS * 2, "not on the shown row's port"

    chunk.get_param("wired").set_state(ChunkFlags.State.HIDDEN)
    _pump(qapp, 0.3)
    _wire_hidden(qapp, gv, src, chunk, [("tx", "wired")])
    assert abs(y("hidden") - y("wired")) >= nodegraph._PORT_RADIUS * 2, "two wired hidden params must not stack"


def test_wiring_a_param_in_a_folded_group_from_elsewhere_gives_it_a_port(graph) -> None:
    """Regression: a param in a folded group of an open node has a port only while it is wired, and a
    wire made from a script gave it none, so the wire was not drawn."""
    qapp, reg, scene, docker = graph
    src = _mk(reg.get_chunk_module("transform"), scene)
    chunk = _mk(_nested_group_module(), scene)
    qapp.processEvents()
    gv = docker.tab_widget.get_current_graph_view()
    node = gv.scene()._nodes[get_chunk_prim_path(chunk)]
    _pump(qapp, 0.3)
    node_path = str(node.prim.GetPath())
    assert chunk.get_param("Outer").has_state(ChunkFlags.State.COLLAPSED)
    assert node.get_port(f"{node_path}.inputs:wired") is None, "unwired in a folded group, it has no port"

    _wire_hidden(qapp, gv, src, chunk, [("tx", "wired")])

    assert node.get_port(f"{node_path}.inputs:wired") is not None, "wired, it has a port on the group's header"
    pump_until(qapp, lambda: _edge_into(gv, node.get_port(f"{node_path}.inputs:wired")))
    assert _edge_into(gv, node.get_port(f"{node_path}.inputs:wired"))
