"""A keyed param says so on its row.

The field shows the param's plain value -- the keys are baked across their range by the
chunk -- so without a mark a keyed slider looks exactly like any other. Its value field turns
green, as a keyed param's does in Houdini, and the tooltip lists the key frames.
"""
from __future__ import annotations

from pxr import Usd
from PySide6 import QtGui, QtWidgets
from test_expression_indicator import _chunk_with_slider, _label_for, _Scene, _scene

from usd_chunks import chunk, chunk_registry, chunk_stage
from usd_chunks.frontends.qt.widgets import (
    ChunkParamWidgetBase,
    ChunkWidget,
    LabeledWidget,
    NumberField,
    refresh_key_marks,
)


def _field_for(widget, param):
    """The row's number field for param."""
    for field in widget.findChildren(NumberField):
        parent = field.parentWidget()
        while parent is not None and getattr(parent, "param", None) is not param:
            parent = parent.parentWidget()
        if parent is not None:
            return field
    raise AssertionError("no number field found for the param")


def test_an_unkeyed_param_is_not_marked(qapp) -> None:
    _, scene = _scene()
    c, slider = _chunk_with_slider(scene, 20.0)

    field = _field_for(ChunkWidget(c), slider)

    assert not field.property("chunkKeyed")


def test_a_key_colours_the_field_and_lists_its_frames(qapp) -> None:
    _, scene = _scene()
    c, slider = _chunk_with_slider(scene, 20.0)
    widget = ChunkWidget(c)
    field, label = _field_for(widget, slider), _label_for(widget, slider)

    chunk.set_key(slider, 40, 0.0)
    chunk.set_key(slider, 55, 35.0)

    assert field.property("chunkKeyed"), "the field must say the param is keyed"
    assert field.toolTip() == "Keyed at frames 40, 55"
    assert label.toolTip() == "Keyed at frames 40, 55"


def test_clearing_the_last_key_clears_the_mark(qapp) -> None:
    _, scene = _scene()
    c, slider = _chunk_with_slider(scene, 20.0)
    field = _field_for(ChunkWidget(c), slider)
    chunk.set_key(slider, 40, 0.0)
    chunk.set_key(slider, 55, 35.0)

    chunk.clear_key(slider, 40)
    assert field.property("chunkKeyed")
    assert field.toolTip() == "Keyed at frame 55"

    chunk.clear_key(slider, 55)
    assert not field.property("chunkKeyed")
    assert field.toolTip() == ""


class _TimelineScene(_Scene):
    """A host whose timeline is on `frame`."""

    frame = 1.0

    def get_current_frame(self):
        return self.frame


def test_the_field_is_brighter_on_a_keys_own_frame(qapp) -> None:
    """As Houdini's: on a key, between keys, and back as the timeline moves."""
    stage = Usd.Stage.CreateInMemory()
    scene = _TimelineScene(stage)
    chunk_registry.ChunkRegistry().initialize(scene, "pytest")
    chunk_registry.ChunkLayerManager().initialize(stage)
    chunk_stage.initialize(stage, scene)
    c, slider = _chunk_with_slider(scene, 20.0)
    field = _field_for(ChunkWidget(c), slider)

    scene.frame = 40.0
    chunk.set_key(slider, 40, 0.0)
    chunk.set_key(slider, 55, 35.0)
    assert field.property("chunkOnKey"), "the timeline is on a key"

    scene.frame = 47.0
    refresh_key_marks()
    assert field.property("chunkKeyed") and not field.property("chunkOnKey")

    scene.frame = 55.0
    refresh_key_marks()
    assert field.property("chunkOnKey")


def _row_for(widget, param):
    for row in widget.findChildren(LabeledWidget):
        if isinstance(row.widget, ChunkParamWidgetBase) and row.widget.param is param:
            return row
    raise AssertionError("no row found for the param")


def _right_click(row, monkeypatch, choose=None) -> list:
    """Open the row's menu on its field; pick the action labelled `choose`. The labels offered."""
    offered = []

    def _exec(menu, *args):
        offered.extend(a.text() for a in menu.actions() if a.text())
        return next((a for a in menu.actions() if a.text() == choose), None)

    monkeypatch.setattr(QtWidgets.QMenu, "exec_", _exec)
    at = row.widget.geometry().center()
    row.contextMenuEvent(QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Reason.Mouse, at))
    return offered


def _timeline_scene(frame):
    stage = Usd.Stage.CreateInMemory()
    scene = _TimelineScene(stage)
    scene.frame = frame
    chunk_registry.ChunkRegistry().initialize(scene, "pytest")
    chunk_registry.ChunkLayerManager().initialize(stage)
    chunk_stage.initialize(stage, scene)
    return scene


def test_right_click_keys_the_value_at_the_current_frame(qapp, monkeypatch) -> None:
    scene = _timeline_scene(40.0)
    c, slider = _chunk_with_slider(scene, 20.0)
    row = _row_for(ChunkWidget(c), slider)

    offered = _right_click(row, monkeypatch, choose="Set Key at Frame 40")

    assert "Set Key at Frame 40" in offered
    assert chunk.get_keys(slider) == [(40.0, 20.0)]


def test_on_a_key_the_menu_replaces_and_clears_it(qapp, monkeypatch) -> None:
    scene = _timeline_scene(40.0)
    c, slider = _chunk_with_slider(scene, 20.0)
    row = _row_for(ChunkWidget(c), slider)
    chunk.set_key(slider, 40, 5.0)

    offered = _right_click(row, monkeypatch, choose="Clear Key at Frame 40")

    assert {"Replace Key at Frame 40", "Clear Key at Frame 40", "Clear All Keys (1)"} <= set(offered)
    assert chunk.get_keys(slider) == []


def test_an_expression_is_not_keyable(qapp, monkeypatch) -> None:
    """Keyed and driven are one or the other: a wired param offers no keys."""
    scene = _timeline_scene(40.0)
    src, src_param = _chunk_with_slider(scene, 12.5)
    src.name, src_param.name = "src", "intensity"
    dst, slider = _chunk_with_slider(scene, "@src.intensity@")
    row = _row_for(ChunkWidget(dst), slider)

    offered = _right_click(row, monkeypatch)

    assert not any("Key" in label for label in offered)
