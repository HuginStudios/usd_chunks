"""A folded node builds its body of params when it is first opened, not with the graph.

Building a node's body was most of what a graph cost to open: 0.1-0.3 s a node in usdview,
seconds for the first dive into a group, for bodies a folded node never shows.
"""
from __future__ import annotations

from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_stage import get_chunk_prim_path
from usd_chunks.frontends.qt import nodegraph

from tests.test_node_collapse_ports import _pump, graph  # noqa: F401 -- graph is a fixture


def _folded_pair(graph):  # noqa: F811
    """Two Transforms folded before their nodes exist, the second's tx wired to the first's."""
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("transform")
    a, b = ((mod.create() if mod.loaded else mod.load())[0] for _ in range(2))
    for chunk in (a, b):
        # Before the add, as a new chunk starts folded (chunk_stage.start_collapsed).
        chunk.set_state(ChunkFlags.State.COLLAPSED)
        scene.add_chunk(chunk)
    b.get_param("tx").value = f"@{a.name}.tx@"
    _pump(qapp, 0.5)
    nodes = docker.tab_widget.get_current_graph_view().scene()._nodes
    return a, b, nodes[get_chunk_prim_path(a)], nodes[get_chunk_prim_path(b)]


def test_a_folded_node_has_its_wired_ports_and_no_body(graph):  # noqa: F811
    _, _, node_a, node_b = _folded_pair(graph)

    assert node_a._proxy is None and node_b._proxy is None
    assert node_b.get_port(f"{node_b.prim.GetPath()}.inputs:tx") is not None
    assert node_a.get_port(f"{node_a.prim.GetPath()}.outputs:tx") is not None
    assert node_b._height > nodegraph._NODE_HEADER_H, "room for the wired port"


def test_opening_a_folded_node_builds_its_body_and_folding_hides_it(graph):  # noqa: F811
    qapp = graph[0]
    _, b, _, node_b = _folded_pair(graph)

    b.unset_state(ChunkFlags.State.COLLAPSED)
    _pump(qapp, 0.5)
    assert node_b._proxy is not None and node_b._proxy.isVisible()
    assert node_b._height > nodegraph._NODE_HEADER_H + 40, "as tall as its body"
    assert node_b.get_port(f"{node_b.prim.GetPath()}.inputs:ty") is not None, "every param has a port"

    b.set_state(ChunkFlags.State.COLLAPSED)
    _pump(qapp, 0.3)
    assert not node_b._proxy.isVisible()
    assert node_b.get_port(f"{node_b.prim.GetPath()}.inputs:ty") is None
    assert node_b.get_port(f"{node_b.prim.GetPath()}.inputs:tx") is not None
