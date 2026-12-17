"""A number's new value, or what a cook writes, does not rebuild the graph's wires.

Every stage change rebuilt every wire and port of the graph. A turntable's keyed param, a
new value at each frame, rebuilt them four times a frame: more time than the cook. Wires are
made of the chunk prims' connections and expressions, which neither touches.
"""
from __future__ import annotations

from pxr import Gf, Sdf, UsdUI

from tests.test_copy_paste import _make_nodes, _pump, graph  # noqa: F401 -- graph is a fixture
from usd_chunks.chunk_stage import connect_exec, get_chunk_prim_path


def _counting(gv) -> list:
    scene = gv.scene()
    calls: list = []
    request = scene._request_build_edges
    scene._request_build_edges = lambda: (calls.append(1), request())[1]
    return calls


def _wires_into(scene, node, name: str) -> list:
    path = f"{node.prim.GetPath()}.inputs:{name}"
    return [e for e in scene._edges if e.dst_port.attr_path == path]


def test_a_number_on_a_chunk_prim_or_what_a_cook_writes_rebuilds_no_wire(graph):  # noqa: F811
    qapp, _, scene, _ = graph
    _, gv, _, nodes = _make_nodes(graph, n=2)
    _pump(qapp, 0.5)
    stage = scene.get_stage()
    made = stage.DefinePrim("/World/box", "Xform")
    size = made.CreateAttribute("size", Sdf.ValueTypeNames.Double)
    pos = UsdUI.NodeGraphNodeAPI(nodes[1].prim).CreatePosAttr()
    _pump(qapp, 0.2)
    calls = _counting(gv)
    for value in (2.0, 3.0):
        pos.Set(Gf.Vec2f(value, value))  # a node moved: a number on the chunk prim
        pos.Set(Gf.Vec2f(value, 0.0), 5.0)
        size.Set(value)  # a cook's result
        stage.DefinePrim(f"/World/box/part{int(value)}", "Xform")
        _pump(qapp, 0.2)
    assert calls == []


def test_a_slider_set_and_the_cook_it_runs_rebuild_no_wire(graph):  # noqa: F811
    """A masked cook runs on a stage of its own, on the scene's root layer, which resyncs '/'
    as the cook ends: the graph took that for the scene's and rebuilt every wire."""
    qapp = graph[0]
    _, gv, chunks, _ = _make_nodes(graph, n=2)
    tx = chunks[1].get_param("tx")
    tx.value = 1.0  # makes its attribute: a new property, which does rebuild
    _pump(qapp, 0.5)
    calls = _counting(gv)
    for value in (2.0, 3.0, 4.0):
        tx.value = value
        _pump(qapp, 0.2)
    assert calls == []


def test_a_connection_or_a_new_param_rebuilds_the_wires(graph):  # noqa: F811
    qapp = graph[0]
    _, gv, chunks, nodes = _make_nodes(graph, n=2)
    chunks[1].get_param("tx").value = 1.0
    _pump(qapp, 0.5)
    calls = _counting(gv)
    tx = nodes[1].prim.GetAttribute("inputs:translate_grp:tx")
    tx.AddConnection(nodes[0].prim.GetPath().AppendProperty("outputs:translate_grp:tx"))
    _pump(qapp, 0.2)
    assert calls, "a connection made"
    calls.clear()
    nodes[1].prim.CreateAttribute("inputs:extra", Sdf.ValueTypeNames.Float)
    _pump(qapp, 0.2)
    assert calls, "a param added"
    note = nodes[1].prim.CreateAttribute("inputs:note", Sdf.ValueTypeNames.String)
    _pump(qapp, 0.2)
    calls.clear()
    note.Set(f"@{chunks[0].name}.tx@")
    _pump(qapp, 0.2)
    assert calls, "a string, which can be an expression"


def test_an_expression_typed_or_taken_away_still_rebuilds_the_wires(graph):  # noqa: F811
    qapp = graph[0]
    _, gv, chunks, nodes = _make_nodes(graph, n=2)
    _pump(qapp, 0.5)
    tx = chunks[1].get_param("tx")
    tx.value = f"@{chunks[0].name}.tx@"
    _pump(qapp, 0.5)
    assert len(_wires_into(gv.scene(), nodes[1], "tx")) == 1, "the wire is drawn with no rebuild asked for"
    tx.value = 0.0
    _pump(qapp, 0.5)
    assert _wires_into(gv.scene(), nodes[1], "tx") == []


def test_a_wire_made_by_a_script_is_drawn(graph):  # noqa: F811
    qapp, _, scene, _ = graph
    _, gv, chunks, nodes = _make_nodes(graph, n=2)
    _pump(qapp, 0.5)
    connect_exec(scene.get_stage(), scene, get_chunk_prim_path(chunks[0]), get_chunk_prim_path(chunks[1]))
    _pump(qapp, 0.5)
    assert len(_wires_into(gv.scene(), nodes[1], "chunk")) == 1
