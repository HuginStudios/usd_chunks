"""An OUTPUT param shows its label and, when it is a number, the number alone.

Most chunks flag a result with `flags=OUTPUT` alone, which replaces a Slider's default
LABELED. Built from that, the Params tab and the node body showed a greyed slider with no
name: its handle stuck near 0 (the max is in the millions) and a number beside it, so it
read like a broken control rather than a result. The panel now always names an output and
shows a numeric one as its number, with no slider track.
"""
from __future__ import annotations

import pytest
from PySide6 import QtCore, QtWidgets

from usd_chunks import chunk, chunk_registry
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.frontends.qt.widgets import ChunkParamWidgetBase, ChunkWidget, LabeledWidget
from qt_wait import pump_until

_PF = chunk.ChunkFlags.ParamFlags


class _Scene(SceneSender):
    def get_stage(self):
        return None

    def get_selected_prims(self):
        return []


@pytest.fixture(autouse=True)
def _registry():
    chunk_registry.ChunkRegistry().initialize(_Scene(), "pytest")


def _chunk() -> chunk.Chunk:
    c = chunk.Chunk("Counts")
    c.add_param(chunk.Slider("budget", "Budget", default_value=10.0))
    # As CAD Import and Poly Reduce declare theirs: OUTPUT alone, so no LABELED.
    c.add_param(chunk.Slider("out_triangles", "Triangles Out", is_int=True, max_value=100_000_000,
                             flags=_PF.OUTPUT))
    c.add_param(chunk.Slider("result", "Result", flags=_PF.OUTPUT))
    c.add_param(chunk.Spinbox("out_spin", "Spin Out", flags=_PF.OUTPUT))
    return c


def _row(panel: ChunkWidget, name: str) -> LabeledWidget:
    return next(r for r in panel.findChildren(LabeledWidget)
                if isinstance(r.widget, ChunkParamWidgetBase) and r.widget.param.name == name)


def _shown(panel: ChunkWidget, qapp) -> None:
    panel.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
    panel.setFixedWidth(260)
    panel.show()
    pump_until(qapp, lambda: False, seconds=0.2)


@pytest.fixture(params=[False, True], ids=["params tab", "node body"])
def panel(request, qapp):
    c = _chunk()
    widget = ChunkWidget(c, for_proxy=request.param)
    try:
        _shown(widget, qapp)
        yield widget
    finally:
        widget.close()
        widget.deleteLater()


def test_an_output_without_the_labeled_flag_still_shows_its_label(panel) -> None:
    for name, text in (("out_triangles", "Triangles Out"), ("result", "Result"), ("out_spin", "Spin Out")):
        row = _row(panel, name)
        assert row.label is not None, f"{name}: no label"
        assert row.label.text() == text
        assert row.label.isVisibleTo(panel), f"{name}: label hidden"


def test_a_numeric_output_shows_its_number_without_a_slider_track(panel, qapp) -> None:
    triangles = _row(panel, "out_triangles").widget
    triangles.param.value = 12_345_678
    qapp.processEvents()
    assert not triangles.slider.isVisibleTo(panel), "an output has no slider track to drag"
    assert triangles.spin_box.isVisibleTo(panel)
    assert triangles.spin_box.text() == "12345678"
    # Nothing to type into, and wide enough for a count in the millions.
    assert triangles.spin_box.isReadOnly()
    assert triangles.spin_box.width() >= triangles.spin_box.fontMetrics().horizontalAdvance("12345678")


def test_a_numeric_output_spinbox_has_no_arrows(panel) -> None:
    spin = _row(panel, "out_spin").widget
    assert spin.isReadOnly()
    assert spin.buttonSymbols() == QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons


def test_a_label_output_and_an_output_vectors_parts_get_no_label_of_their_own(qapp) -> None:
    c = chunk.Chunk("Readouts")
    # A Label's label is its placeholder text; a second copy above it would say it twice.
    c.add_param(chunk.Label("status", "not cooked yet", flags=_PF.OUTPUT))
    # The vector names its parts; an unlabeled template stays unlabeled.
    c.add_param(chunk.Vector("size", "Size", param=chunk.Slider(flags=_PF.NONE), length=3, is_output=True))
    panel = ChunkWidget(c)
    try:
        assert _row(panel, "status").label is None
        for part in "abc":  # a part is named for its template (unnamed here) and suffix
            row = _row(panel, part)
            assert row.label is None, f"{part}: labelled"
            assert row.widget.slider.isHidden(), f"{part}: an output part still has its track"
    finally:
        panel.close()
        panel.deleteLater()


def test_an_input_slider_keeps_its_track(panel) -> None:
    budget = _row(panel, "budget").widget
    assert budget.slider.isVisibleTo(panel)
    assert not budget.spin_box.isReadOnly()
    assert budget.isEnabled()
