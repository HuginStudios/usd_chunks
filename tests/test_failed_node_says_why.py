"""A node whose cook failed says why when you hover over it.

It used to turn red and say only that the cook had failed or been cancelled. The reason went
to the console, which an artist in usdview does not see: a Melt on a scatter of trees asked
for 273 GB of memory and looked like it just did not work.
"""
from __future__ import annotations

import pytest
from pxr import Usd

from usd_chunks import chunk as chunk_mod
from usd_chunks import chunk_cook, chunk_registry
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.chunk_stage import get_chunk_prim_path, initialize as _chunk_usd_init
from usd_chunks.cook_errors import CookBlocked, CookCancelled
from usd_chunks.frontends.qt.factory import ChunkWidgetDocker

from chunk_stubs import register_stub_module
from qt_wait import pump_until

ERRORS = {
    "memory": MemoryError("Unable to allocate 273. GiB for an array"),
    "path": ValueError("no mesh at </World/trees>"),
    "bare": ZeroDivisionError(),
    "long": RuntimeError("x" * 5000),
    "cancelled": CookCancelled(),
    "blocked": CookBlocked("/A is made by A, which isn't wired above B."),
}


class _Scene(SceneSender):
    def __init__(self, stage):
        super().__init__()
        self._stage = stage

    def get_stage(self):
        return self._stage

    def get_selected_prims(self):
        return []


@pytest.fixture
def failing(qapp):
    """A node that fails its cook with the error its param names, and its graph item."""
    stage = Usd.Stage.CreateInMemory()
    scene = _Scene(stage)
    chunk_registry.ChunkRegistry().initialize(scene, "pytest")
    chunk_registry.ChunkLayerManager().initialize(stage)
    _chunk_usd_init(stage, scene)
    docker = ChunkWidgetDocker()
    docker.show()
    qapp.processEvents()

    def main():
        c = chunk_mod.Chunk("Fails")
        c.add_param(chunk_mod.LineEdit("error", "Error", default_value=""))
        return c

    def execute(node):
        if error := ERRORS.get(node.get_param("error").value):
            raise error

    c = register_stub_module(main=main, execute=execute).load()[0]
    scene.add_chunk(c)
    view = docker.tab_widget.get_current_graph_view()
    assert pump_until(qapp, lambda: get_chunk_prim_path(c) in view.scene()._nodes)

    def fail(name):
        try:
            c.get_param("error").value = name
        except Exception:  # noqa: BLE001 - a failed cook raises to whoever set the param
            pass
        return c, view.scene()._nodes[get_chunk_prim_path(c)].toolTip()

    yield fail
    docker.close()
    docker.deleteLater()


def test_the_node_says_what_the_cook_raised(failing):
    chunk, tip = failing("memory")
    assert "Its last cook failed: Unable to allocate 273. GiB for an array" in tip
    assert chunk_cook.cook_problem(chunk).startswith("Its last cook failed: Unable to allocate")


def test_another_failure_replaces_the_reason(failing):
    failing("memory")
    _, tip = failing("path")
    assert "no mesh at &lt;/World/trees&gt;" in tip, "a prim path is not taken for a tag"
    assert "273" not in tip


def test_a_cook_that_works_clears_it(failing):
    failing("memory")
    chunk, tip = failing("")
    assert "failed" not in tip and chunk_cook.cook_problem(chunk) is None


def test_an_error_with_no_text_is_named_and_a_long_one_is_cut(failing):
    assert "Its last cook failed: ZeroDivisionError" in failing("bare")[1]
    assert 600 < len(failing("long")[1]) < 800


def test_cancelled_and_blocked_say_so(failing):
    assert "Its last cook was cancelled." in failing("cancelled")[1]
    assert "/A is made by A, which isn&#x27;t wired above B." in failing("blocked")[1]
