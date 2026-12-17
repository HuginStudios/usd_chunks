"""usdview refreshes its panels when a drag ends, not on every change it makes.

usdview refreshed every panel (prim tree, property view with the selected prim's world
bounding box, metadata, layer stack, composition) after each stage change, and a dragged
slider changes the stage on every mouse move. Now the viewport redraws on every change; while
a mouse button is held the panels wait (refreshing every MAX_WAIT_S), and they refresh QUIET_S
after the last change once it is let go.

usdview's window is not built here: a stand-in controller carries what the throttle uses,
wired the way usdview's AppController wires its own (a zero-interval single-shot timer whose
timeout runs _resetGUI; updateGUI starts it).
"""
from __future__ import annotations

import time

import pytest

# pxr.Usdviewq ships with a full USD build, not with the usd-core wheel CI installs.
pytest.importorskip("pxr.Usdviewq", reason="usdview is not part of the usd-core wheel")

from pxr.Usdviewq.qt import QtCore  # noqa: E402

from usd_chunks.hosts.usdview import panel_refresh  # noqa: E402

QUIET_S = 0.1
MAX_WAIT_S = 0.4


class _View:
    def __init__(self) -> None:
        self.updates = 0

    def update(self) -> None:
        self.updates += 1


class _AppController(QtCore.QObject):
    """What usdview's AppController has that the throttle touches."""

    def __init__(self) -> None:
        super().__init__()
        self.resets = 0
        self._hasPrimResync = False
        self._stageView = _View()
        self._guiResetTimer = QtCore.QTimer(self)
        self._guiResetTimer.setInterval(0)
        self._guiResetTimer.setSingleShot(True)
        self._guiResetTimer.timeout.connect(self._resetGUI)

    def _resetGUI(self) -> None:  # usdview's refreshes the panels, then draws the viewport
        self.resets += 1
        self._hasPrimResync = False
        self._stageView.update()

    def updateGUI(self) -> None:  # what each stage change calls (_updateForStageChanges)
        self._guiResetTimer.start()


def _pump(seconds: float = 0.0) -> None:
    end = time.monotonic() + seconds
    while True:
        QtCore.QCoreApplication.processEvents()
        if time.monotonic() >= end:
            return
        time.sleep(0.005)


def _drag_step(ctrl, busy_s: float) -> None:
    """One mouse move of a drag: the stage changes, then the node graph and the cook keep the
    event loop busy for busy_s (deferred work), then the next move is waiting."""
    ctrl.updateGUI()
    QtCore.QTimer.singleShot(0, lambda: time.sleep(busy_s))
    _pump(0.01)


@pytest.fixture
def mouse(monkeypatch):
    held = {"down": False}
    monkeypatch.setattr(panel_refresh, "_mouse_held", lambda: held["down"])
    return held


@pytest.fixture
def ctrl(qapp, monkeypatch, mouse):
    monkeypatch.setattr(panel_refresh, "QUIET_S", QUIET_S)
    monkeypatch.setattr(panel_refresh, "MAX_WAIT_S", MAX_WAIT_S)
    ctrl = _AppController()
    ctrl.throttle = panel_refresh.PanelRefreshThrottle.install(ctrl)  # kept, as the host keeps it
    assert ctrl.throttle is not None
    return ctrl


def test_a_drag_redraws_each_step_and_refreshes_the_panels_once_it_ends(ctrl, mouse, monkeypatch) -> None:
    monkeypatch.setattr(panel_refresh, "MAX_WAIT_S", 10.0)  # this drag is about its end, not its length
    mouse["down"] = True
    # Each step busier than QUIET_S, as in a big scene: a quiet spell never comes on its own.
    for _ in range(3):
        _drag_step(ctrl, QUIET_S * 1.5)
    assert ctrl._stageView.updates == 3  # the viewport redrew each one
    assert ctrl.resets == 0  # the panels waited

    mouse["down"] = False  # let go
    _pump(QUIET_S + 0.1)
    assert ctrl.resets == 1  # one refresh for the whole drag
    assert ctrl._stageView.updates == 3  # and no second draw of the last step


def test_a_long_drag_still_refreshes_the_panels_now_and_then(ctrl, mouse) -> None:
    mouse["down"] = True
    end = time.monotonic() + 2.5 * MAX_WAIT_S
    while time.monotonic() < end:
        _drag_step(ctrl, 0.01)
    assert ctrl.resets == 2  # at MAX_WAIT_S and 2 x MAX_WAIT_S, not once per change


def test_a_change_without_the_mouse_reaches_the_panels(ctrl) -> None:
    ctrl.updateGUI()  # a typed value, a script
    _pump(QUIET_S + 0.1)
    assert ctrl.resets == 1
    assert ctrl._stageView.updates == 1  # drawn once, as before


def test_the_refresh_draws_when_prims_came_or_went(ctrl) -> None:
    ctrl._hasPrimResync = True  # usdview may resolve the selection's highlight again
    ctrl.updateGUI()
    _pump(QUIET_S + 0.1)
    assert ctrl._stageView.updates == 2
    assert "update" not in vars(ctrl._stageView)  # the stand-in is gone again


def test_a_refresh_during_a_long_drag_draws_the_viewport(ctrl, mouse) -> None:
    mouse["down"] = True
    _drag_step(ctrl, 0.0)
    _pump(MAX_WAIT_S + 0.05)
    updates = ctrl._stageView.updates
    _drag_step(ctrl, 0.0)  # past MAX_WAIT_S: refreshes at once, without its own draw first
    assert ctrl.resets == 1
    assert ctrl._stageView.updates == updates + 1  # so the refresh's draw is the one


def test_a_usdview_without_that_timer_is_left_alone(qapp) -> None:
    ctrl = _AppController()
    ctrl._guiResetTimer.timeout.disconnect(ctrl._resetGUI)
    assert panel_refresh.PanelRefreshThrottle.install(ctrl) is None
    assert panel_refresh.PanelRefreshThrottle.install(QtCore.QObject()) is None
