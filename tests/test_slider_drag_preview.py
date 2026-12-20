"""A slider drag is a drag: the chunks below cook a preview, and a slow chain waits for rest.

Dragging Terrain's Height on an island cooked the whole island on every step the handle
moved: 30 s a step, the slider frozen, the steps queued behind each other. A slider drag
now opens a drag as a handle drag does, so a slow chunk below may cook a preview
(chunk.preview_cook) and cooks in full on release; and once a step takes longer than
SLIDER_FOLLOW, the drag cooks only where the mouse rests and where it is let go.
"""

from __future__ import annotations

from chunk_stubs import register_stub_module
from pxr import Sdf, UsdGeom
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from usd_chunks import Scene, chunk
from usd_chunks.frontends.qt import widgets
from usd_chunks.frontends.qt.widgets import ChunkSliderWidget

TARGET = "/World/target"


def _main():
    c = chunk.Chunk("Height")
    c.add_param(chunk.Slider("size", min_value=0.0, max_value=10.0, default_value=1.0))
    return c


def _write(node):
    prim = UsdGeom.Xform.Define(node.get_stage(), TARGET).GetPrim()
    prim.CreateAttribute("size", Sdf.ValueTypeNames.Double).Set(float(node.get_param("size").value))


def _chain(scene):
    """A chunk with a slider and a slow chunk below it, which logs (preview?, size) per cook."""
    cooks = []

    def below(node):
        prim = node.get_stage().GetPrimAtPath(TARGET)
        cooks.append((chunk.preview_cook(node), prim.GetAttribute("size").Get() if prim else None))

    top = register_stub_module(main=_main, execute=_write).load()[0]
    slow = register_stub_module(execute=below).load()[0]
    scene.add_chunk(top)
    scene.add_chunk(slow)
    scene.connect(top, slow)
    scene.set_output(slow)
    cooks.clear()
    return top, cooks


class _Mouse:
    """Press on a slider's handle, move it right in steps, release."""

    def __init__(self, widget):
        self.slider = widget.slider
        option = QtWidgets.QStyleOptionSlider()
        self.slider.initStyleOption(option)
        self.at = self.slider.style().subControlRect(
            QtWidgets.QStyle.ComplexControl.CC_Slider, option, QtWidgets.QStyle.SubControl.SC_SliderHandle,
            self.slider).center()
        self.x = 0

    def _send(self, kind, button, buttons):
        p = QtCore.QPointF(self.at + QtCore.QPoint(self.x, 0))
        QtWidgets.QApplication.sendEvent(
            self.slider, QtGui.QMouseEvent(kind, p, p, button, buttons, QtCore.Qt.KeyboardModifier.NoModifier))

    def press(self):
        self._send(QtCore.QEvent.Type.MouseButtonPress, QtCore.Qt.MouseButton.LeftButton,
                   QtCore.Qt.MouseButton.LeftButton)

    def move(self, steps):
        for _ in range(steps):
            self.x += 6
            self._send(QtCore.QEvent.Type.MouseMove, QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton)

    def release(self):
        self._send(QtCore.QEvent.Type.MouseButtonRelease, QtCore.Qt.MouseButton.LeftButton,
                   QtCore.Qt.MouseButton.NoButton)


def _widget(c):
    widget = ChunkSliderWidget(c.get_param("size"))
    widget.resize(300, 24)
    widget.show()
    return widget


def test_the_chunks_below_a_slider_drag_cook_previews_and_the_release_cooks_them_in_full(qapp):
    with Scene() as scene:
        top, cooks = _chain(scene)
        widget = _widget(top)
        mouse = _Mouse(widget)
        mouse.press()
        mouse.move(5)
        during = list(cooks)
        mouse.release()

        assert len(during) > 1 and all(preview for preview, _ in during), during
        assert cooks[len(during):] == [(False, top.get_param("size").value)], \
            "the release cooks the previewed chunk once, in full, at the value let go"
        widget.deleteLater()


def test_a_slow_drag_cooks_where_the_mouse_rests_and_where_it_is_let_go(qapp, monkeypatch):
    monkeypatch.setattr(widgets, "SLIDER_FOLLOW", -1.0)  # every cook counts as slow
    with Scene() as scene:
        top, cooks = _chain(scene)
        widget = _widget(top)
        mouse = _Mouse(widget)
        mouse.press()
        mouse.move(6)
        assert len(cooks) == 1, "the first step cooks, to find out it is slow; the rest wait"
        QtTest.QTest.qWait(widgets.SLIDER_REST + 150)
        assert len(cooks) == 2 and cooks[-1] == (True, top.get_param("size").value), "it cooks where it rests"
        mouse.move(4)
        assert len(cooks) == 2
        mouse.release()
        assert cooks[2:] == [(False, top.get_param("size").value)]

        # The next drag on it knows: nothing until it rests or is let go.
        mouse.press()
        mouse.move(5)
        assert len(cooks) == 3
        mouse.release()
        assert cooks[3:] == [(False, top.get_param("size").value)]
        widget.deleteLater()


def test_letting_go_where_it_rested_cooks_the_preview_again_in_full(qapp, monkeypatch):
    monkeypatch.setattr(widgets, "SLIDER_FOLLOW", -1.0)
    with Scene() as scene:
        top, cooks = _chain(scene)
        widget = _widget(top)
        mouse = _Mouse(widget)
        mouse.press()
        mouse.move(3)
        QtTest.QTest.qWait(widgets.SLIDER_REST + 150)
        rested = len(cooks)
        mouse.release()
        assert cooks[rested:] == [(False, top.get_param("size").value)]
        widget.deleteLater()


def test_edits_in_the_number_field_preview_then_cook_in_full_once_they_pause(qapp):
    """Typing or stepping a slider's number field: each edit a preview, then one full cook."""
    with Scene() as scene:
        top, cooks = _chain(scene)
        widget = ChunkSliderWidget(top.get_param("size"))
        widget.show()
        for value in (2.0, 3.0, 4.0):
            widget.spin_box.setValue(value)
        assert cooks and all(preview for preview, _ in cooks), cooks
        assert cooks[-1][1] == 4.0
        cooks.clear()
        QtTest.QTest.qWait(widgets.SPIN_SETTLE + 200)
        assert cooks == [(False, 4.0)], cooks
        widget.deleteLater()
