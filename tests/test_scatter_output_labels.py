"""Scatter Points names the two numbers it reports, on its node and in the Params tab.

"Instances Made" and "Prototypes Used" had no label flag, so the node ended in two bare
sliders reading 2164 and 3, and nothing said what they were.
"""
from __future__ import annotations

import pytest
from PySide6 import QtWidgets

from usd_chunks import Scene
from usd_chunks.frontends.qt.widgets import ChunkWidget, LabeledWidget


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize("for_proxy", [False, True], ids=["params tab", "node"])
def test_the_reported_numbers_have_their_labels(app, for_proxy):
    with Scene.new() as scene:
        scatter = scene.create.scatter_points()
        panel = ChunkWidget(scatter, for_proxy=for_proxy)
        labels = {}
        for row in panel.findChildren(LabeledWidget):
            param = getattr(row.widget, "param", None)
            if param is not None and param.name in ("out_count", "out_prototypes"):
                labels[param.name] = row.label.text() if row.label is not None else None
        panel.close()
        assert labels == {"out_count": "Instances Made", "out_prototypes": "Prototypes Used"}
