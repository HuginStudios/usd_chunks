"""In usdview, a frame change reads the frame the timeline moved to, not the one it left.

usd_chunks connected to usdview's frame slider while usdview was still building its window,
before usdview connects its own slot that sets dataModel.currentFrame. Qt calls slots in
the order they were connected, so ours ran first and read the frame the slider was leaving:
a key set at frame 200 showed at 199 scrubbing back, one at frame 1 at frame 2 scrubbing on.

usdview's window is not built here: the scene proxy is made without its constructor, over a
real QSlider, and usdview's slot is a stand-in connected where usdview connects its own:
after the plugin is set up, before usdview's startup is over.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

# pxr.Usdviewq ships with a full USD build, not with the usd-core wheel CI installs.
pytest.importorskip("pxr.Usdviewq", reason="usdview is not part of the usd-core wheel")

from pxr import Usd  # noqa: E402
from pxr.Usdviewq.qt import QtWidgets  # noqa: E402

from usd_chunks import key_bake  # noqa: E402
from usd_chunks.hosts import usdview as usdview_host  # noqa: E402
from usd_chunks.hosts.usdview import UsdviewScene  # noqa: E402


def test_a_frame_change_reads_the_frame_the_slider_moved_to(qapp, monkeypatch) -> None:
    slider = QtWidgets.QSlider()
    samples = [float(f) for f in range(1, 201)]
    slider.setRange(0, len(samples) - 1)
    data_model = SimpleNamespace(currentFrame=Usd.TimeCode(samples[0]))

    scene = UsdviewScene.__new__(UsdviewScene)
    scene.usdviewAPI = SimpleNamespace(dataModel=data_model)
    seen = []
    monkeypatch.setattr(key_bake, "frame_changed", lambda s: seen.append(s.get_current_frame()))
    after_startup = []
    monkeypatch.setattr(usdview_host, "_after_startup", after_startup.append)

    scene._follow_frame_slider(slider)  # the plugin, while usdview builds its window
    slider.valueChanged.connect(  # usdview's _setFrameIndex, connected later in its constructor
        lambda index: setattr(data_model, "currentFrame", Usd.TimeCode(samples[index])))
    for fn in after_startup:  # usdview is up
        fn()

    slider.setValue(199)  # frame 200
    slider.setValue(198)  # scrubbed back to 199
    slider.setValue(0)  # frame 1
    slider.setValue(1)  # on to 2
    assert seen == [200.0, 199.0, 1.0, 2.0]
