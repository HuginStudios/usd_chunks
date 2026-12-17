"""A node's body is built where it goes: top-level, styled while still empty.

It used to be built under a shared hidden widget, moved out to no parent and styled after
the move. The move and the late sheet each made Qt re-resolve the style of every widget in
the body: in usdview a third of the time to build the bodies of a 14-node group.
"""
from __future__ import annotations

from collections import Counter

import pytest

from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_stage import get_chunk_prim_path

from tests.test_node_collapse_ports import _pump, graph  # noqa: F401 -- graph is a fixture

QtCore = pytest.importorskip("PySide6.QtCore")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from usd_chunks.frontends.qt.widgets import ChunkWidget  # noqa: E402

# What Qt sends a widget each time it re-resolves its style.
_RESTYLE = frozenset({QtCore.QEvent.Type.PaletteChange, QtCore.QEvent.Type.FontChange,
                      QtCore.QEvent.Type.StyleChange, QtCore.QEvent.Type.ParentChange})


class _Restyles(QtCore.QObject):
    """Counts restyle events application-wide while installed."""

    def __init__(self):
        super().__init__()
        self.seen = Counter()

    def eventFilter(self, _obj, event):  # noqa: N802 - Qt's name
        if event.type() in _RESTYLE:
            self.seen[event.type()] += 1
        return False

    def __enter__(self):
        QtWidgets.QApplication.instance().installEventFilter(self)
        return self

    def __exit__(self, *_):
        QtWidgets.QApplication.instance().removeEventFilter(self)


def _folded_transform(graph):  # noqa: F811
    qapp, reg, scene, docker = graph
    mod = reg.get_chunk_module("transform")
    chunk = (mod.create() if mod.loaded else mod.load())[0]
    chunk.set_state(ChunkFlags.State.COLLAPSED)
    scene.add_chunk(chunk)
    _pump(qapp, 0.5)
    node = docker.tab_widget.get_current_graph_view().scene()._nodes[get_chunk_prim_path(chunk)]
    assert node._proxy is None, "folded: no body yet"
    return chunk, node


def test_building_a_body_in_the_graph_costs_no_more_restyling_than_building_it_alone(graph):  # noqa: F811
    chunk, node = _folded_transform(graph)

    with _Restyles() as in_graph:
        chunk.unset_state(ChunkFlags.State.COLLAPSED)  # opening the node builds its body
    assert node._proxy is not None
    with _Restyles() as alone:
        body = ChunkWidget(chunk, for_proxy=True)
    body.deleteLater()

    total_alone, total_in_graph = sum(alone.seen.values()), sum(in_graph.seen.values())
    assert total_alone > 0
    assert total_in_graph <= total_alone * 1.1, (in_graph.seen, alone.seen)


def test_a_body_is_never_a_window_of_its_own(graph):  # noqa: F811
    chunk, node = _folded_transform(graph)
    chunk.unset_state(ChunkFlags.State.COLLAPSED)
    body = node._chunk_widget

    assert body.parentWidget() is None, "QGraphicsProxyWidget takes only a top-level widget"
    assert body.testAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
    assert not body.testAttribute(QtCore.Qt.WidgetAttribute.WA_QuitOnClose), \
        "an open body must not keep the host running once its main window closes"
    assert node._proxy.widget() is body
