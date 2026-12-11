"""A Label's value wins over its placeholder label, whenever the widget is built.

Reported on the Physics Drive chunk: its readout said "no target yet" while the drive was
plainly working. The chunk cooks during scene load, before its widget exists; the widget's
setup then wrote the value and, straight after, the label over it -- and a Label shows one
string, so the placeholder won and nothing repainted it later.
"""

from __future__ import annotations

from pxr import Usd

from usd_chunks import chunk, chunk_registry
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.chunk_stage import initialize as _chunk_usd_init
from usd_chunks.frontends.qt.widgets import ChunkLabelWidget
from PySide6 import QtCore, QtWidgets


class _Scene(SceneSender):
    def __init__(self, stage):
        super().__init__()
        self._stage = stage

    def get_stage(self):
        return self._stage

    def get_selected_prims(self):
        return []


def _label(qapp, value):
    stage = Usd.Stage.CreateInMemory()
    scene = _Scene(stage)
    chunk_registry.ChunkRegistry().initialize(scene, "pytest")
    _chunk_usd_init(stage, scene)
    c = chunk.Chunk("Readout")
    readout = chunk.Label("readout", "no target yet", default_value="no target yet")
    c.add_param(readout)
    scene.add_chunk(c)
    if value is not None:
        readout.value = value
    return ChunkLabelWidget(readout), readout


def test_a_value_set_before_the_widget_existed_is_what_it_shows(qapp):
    widget, _ = _label(qapp, "Mantle: spins 90 rpm about Y")
    assert widget.text() == "Mantle: spins 90 rpm about Y"


def test_an_untouched_label_still_shows_its_placeholder(qapp):
    widget, _ = _label(qapp, None)
    assert widget.text() == "no target yet"


def test_a_later_value_still_updates_it(qapp):
    widget, readout = _label(qapp, None)
    readout.value = "cooked"
    qapp.processEvents()
    assert widget.text() == "cooked"


def test_a_long_readout_wraps_instead_of_being_cut_off(qapp):
    """A solver's error named a file, and only "simulation failed: C:" and the first folder or
    two showed; the rest was cut off at the panel edge."""
    message = r"simulation failed: C:\Users\artist\Desktop\usdbundle_26.05\Python\python.exe: No module named x"
    widget, _ = _label(qapp, message)
    assert widget.wordWrap()
    line = widget.fontMetrics().height()
    assert widget.heightForWidth(160) >= 3 * line, "the path breaks across lines, not just at spaces"
    assert widget.get_value() == message, "what the widget reports is the exact text"


def test_the_panel_keeps_asking_a_wrapped_label_its_height(qapp):
    """The panel sets every param widget's size policy fresh; a wrapped label's height for its
    width has to survive that, or the layout never makes the row taller."""
    widget, _ = _label(qapp, "a long readout " * 20)
    widget.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Minimum)
    assert widget.sizePolicy().hasHeightForWidth()


def test_a_wrapped_label_shrinks_when_wider_or_shorter(qapp):
    """Reported in the node graph: a readout already set when its node was built kept the height its
    text needed at the narrow width it was first laid out at -- a tall empty block round three lines.
    Qt's heightForWidth never answers less than the minimum height, so a minimum height taken from it
    could only grow."""
    widget, readout = _label(qapp, "a long readout " * 20)
    widget.show()
    widget.resize(100, 40)
    qapp.processEvents()
    narrow = widget.minimumHeight()

    widget.resize(400, 40)
    qapp.processEvents()
    assert widget.minimumHeight() < narrow, "wider, the wrapped text needs fewer lines"

    readout.value = "short"
    qapp.processEvents()
    assert widget.minimumHeight() <= widget.fontMetrics().height() + 2, "one line of text, one line high"


class _LayoutRequests(QtCore.QObject):
    """Counts the layout requests a widget gets."""

    def __init__(self, watched):
        super().__init__(watched)
        self.count = 0
        watched.installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802 - Qt's name
        if event.type() == QtCore.QEvent.Type.LayoutRequest:
            self.count += 1
        return False


def test_a_wrapped_label_asks_for_no_layout_when_nothing_changed(qapp):
    """A node in the graph rebuilds its ports on every layout request inside it. Fitting the
    height cleared the minimum and set it back, a layout request each time, even when only
    the row's height changed or the same text was set again."""
    body = QtWidgets.QWidget()
    body.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
    layout = QtWidgets.QVBoxLayout(body)
    widget, _ = _label(qapp, "a long readout " * 20)
    layout.addWidget(widget)
    try:
        body.resize(150, 400)
        body.show()
        qapp.processEvents()
        requests = _LayoutRequests(body)

        widget.resize(widget.width(), widget.height() + 10)
        widget.setText(widget.get_value())
        qapp.processEvents()
        assert requests.count == 0
    finally:
        body.close()
        body.deleteLater()
