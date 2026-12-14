"""A graph node with a long readout is as tall as its rows, with no blank block below them.

Seen in the node graph: a readout that wrapped over several lines left the node body much
taller than its rows. The node sized its body with adjustSize(), which measures a body that
holds wrapping text at the width the body would like rather than the width it has. The rows
ask for next to no width, so the readout was measured one word to a line.
"""
from __future__ import annotations

import pytest
from pxr import Usd
from PySide6 import QtCore

from usd_chunks import chunk as chunk_mod
from usd_chunks import chunk_registry
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.chunk_stage import get_chunk_prim_path, initialize as _chunk_usd_init
from usd_chunks.frontends.qt.factory import ChunkWidgetDocker
from usd_chunks.frontends.qt.widgets import ChunkLabelWidget, LabeledWidget

from chunk_stubs import register_stub_module
from qt_wait import pump_until

LONG = "the last cook wrote a readout long enough to wrap over many lines " * 4


class _Scene(SceneSender):
    def __init__(self, stage):
        super().__init__()
        self._stage = stage

    def get_stage(self):
        return self._stage

    def get_selected_prims(self):
        return []


@pytest.fixture
def docker(qapp):
    stage = Usd.Stage.CreateInMemory()
    scene = _Scene(stage)
    chunk_registry.ChunkRegistry().initialize(scene, "pytest")
    chunk_registry.ChunkLayerManager().initialize(stage)
    _chunk_usd_init(stage, scene)
    docker = ChunkWidgetDocker()
    docker.resize(900, 700)
    docker.show()
    qapp.processEvents()
    yield scene, docker
    docker.close()
    docker.deleteLater()


def _readout_module():
    """A chunk with a readout between two sliders, like most chunks that report a cook."""
    module = register_stub_module()

    def main():
        c = chunk_mod.Chunk(module.module_name)
        c.add_param(chunk_mod.Slider("before", "Before", default_value=1.0))
        c.add_param(chunk_mod.Label("readout", "not run yet", default_value="not run yet"))
        c.add_param(chunk_mod.Slider("after", "After", default_value=1.0))
        return c

    module.module.main = main
    return module


def _settled(qapp, node):
    """Wait out the node's debounced re-measure (its port rebuild)."""
    pump_until(qapp, lambda: False, seconds=0.3)
    pump_until(qapp, lambda: not node._port_rebuild_timer.isActive())


def _blank_below_rows(body):
    """How far the body reaches below the bottom of its last row."""
    rows = [r for r in body.findChildren(LabeledWidget) if r.isVisible()]
    bottom = max(r.mapTo(body, QtCore.QPoint(0, r.height())).y() for r in rows)
    return body.height() - bottom


def test_a_long_readout_leaves_no_blank_block_below_the_rows(qapp, docker):
    scene, docker = docker
    module = _readout_module()
    c = module.load()[0]
    scene.add_chunk(c)
    view = docker.tab_widget.get_current_graph_view()
    assert pump_until(qapp, lambda: get_chunk_prim_path(c) in view.scene()._nodes)
    node = view.scene()._nodes[get_chunk_prim_path(c)]
    assert pump_until(qapp, lambda: node._proxy is not None)
    _settled(qapp, node)
    body = node._proxy.widget()
    margin = _blank_below_rows(body)  # the body's own bottom margin, with one line of text

    # As a cook does: the readout gets its text after the node is built.
    c.get_param("readout").value = LONG
    _settled(qapp, node)

    label = body.findChild(ChunkLabelWidget)
    assert label.height() >= 3 * label.fontMetrics().height(), "the readout wraps"
    assert _blank_below_rows(body) == margin, "no blank block below the rows"
    assert body.height() == body.heightForWidth(body.width()), "as tall as its rows at its width"
