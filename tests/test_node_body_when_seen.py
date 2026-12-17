"""A node's body is built when the view would first show it, not with the graph.

A 300-chunk graph opened in usdview with none of its nodes on screen built 252 bodies, 31 s,
to show none of them: the view draws a node far off screen, or zoomed out past bodies, flat.
"""
from __future__ import annotations

import time

from PySide6 import QtCore
from pxr import Gf, UsdUI

from usd_chunks.chunk_stage import get_chunk_prim_path
from usd_chunks.frontends.qt import nodegraph

from tests.test_node_collapse_ports import _pump, graph  # noqa: F401 -- graph is a fixture

_FAR = 50000.0


def _near_and_far(graph):  # noqa: F811
    """Two Transforms: one where the view is, one far off to the right."""
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("transform")
    near, far = ((mod.create() if mod.loaded else mod.load())[0] for _ in range(2))
    scene.add_chunk(near)
    scene.add_chunk(far)
    _pump(qapp, 0.6)
    far_prim = scene.get_stage().GetPrimAtPath(get_chunk_prim_path(far))
    UsdUI.NodeGraphNodeAPI(far_prim).CreatePosAttr().Set(Gf.Vec2f(_FAR, 0))
    # As an opened file has it: the graph makes the far node where it already is. A new
    # chunk's node is made where new nodes go, before its position is set.
    view = docker.tab_widget.get_current_graph_view()
    gscene = view.scene()
    gscene.removeItem(gscene._nodes.pop(get_chunk_prim_path(far)))
    gscene._rebuild_nodes()
    _pump(qapp, 0.6)
    nodes = gscene._nodes
    near_node, far_node = nodes[get_chunk_prim_path(near)], nodes[get_chunk_prim_path(far)]
    view.centerOn(near_node)
    view._apply_lod()
    _pump(qapp, 0.6)
    return view, near_node, far_node


def test_a_node_off_screen_waits_for_its_body_at_the_height_it_will_have(graph):  # noqa: F811
    _, near_node, far_node = _near_and_far(graph)

    assert near_node._proxy is not None, "on screen: built as before"
    assert far_node.pos().x() == _FAR
    assert far_node._proxy is None and far_node._body_deferred, "off screen: not built"
    # The same kind of chunk at the same width: it borrows the measured height.
    assert far_node._height == near_node._full_height


def test_bringing_the_node_into_view_builds_its_body(graph):  # noqa: F811
    qapp = graph[0]
    view, near_node, far_node = _near_and_far(graph)

    view.centerOn(far_node)
    view._apply_lod()
    end = time.monotonic() + 2.0
    while far_node._proxy is None and time.monotonic() < end:
        qapp.processEvents()
    _pump(qapp, 0.6)

    assert far_node._proxy is not None
    assert far_node._height == near_node._height, "laid out like its twin"
    assert far_node.get_port(f"{far_node.prim.GetPath()}.inputs:ty") is not None, "every param has a port"


def test_an_estimate_counts_a_row_per_param_shown(graph):  # noqa: F811
    _, _, far_node = _near_and_far(graph)
    far_node.scene()._body_heights.clear()  # nothing like it built: estimate from its params

    rows = nodegraph._count_body_rows(nodegraph._body_layout_key(far_node.chunk))
    assert rows > 3
    assert far_node._estimated_body_height() == (
        nodegraph._NODE_HEADER_H + rows * nodegraph._EST_ROW_H + nodegraph._NODE_BODY_BOTTOM)


def test_a_waiting_node_moved_into_view_builds_its_body(graph):  # noqa: F811
    # A paste or a drop makes the node where new nodes go, then moves it under the mouse.
    qapp = graph[0]
    _, near_node, far_node = _near_and_far(graph)
    assert far_node._proxy is None

    far_node.setPos(near_node.pos() + QtCore.QPointF(near_node._width + 40, 0))
    end = time.monotonic() + 2.0
    while far_node._proxy is None and time.monotonic() < end:
        qapp.processEvents()

    assert far_node._proxy is not None
