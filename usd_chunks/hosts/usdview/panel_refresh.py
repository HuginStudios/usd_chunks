"""Refresh usdview's panels when a drag ends, not on every change it makes.

usdview refreshes every panel after each change to the stage: the prim tree, the property
view, the metadata, layer stack and composition views. The property view shows computed rows
for the selected prim, among them its world bounding box, so with the root selected each
refresh measures the whole stage again. A slider dragged on a chunk changes the stage on every
mouse move, and each change paid for that refresh before the next one could start.

The viewport still redraws on every change. While a mouse button is held (a slider or a
gizmo dragged) the panels wait, refreshing at least every MAX_WAIT_S; once it is let go they
refresh QUIET_S after the last change. A change made without the mouse (a typed value, a
script) reaches them QUIET_S after it, as before but for that wait.
"""
from __future__ import annotations

import logging
import time
import warnings

from pxr.Usdviewq.qt import QtCore, QtGui

logger = logging.getLogger(__name__)

#: The panels refresh this long after the last change, once no mouse button is held, in seconds.
QUIET_S = 0.1
#: During a drag the panels still refresh at least this often, in seconds.
MAX_WAIT_S = 1.0


def _mouse_held() -> bool:
    """Whether a mouse button is down: a drag that will change the stage again."""
    return QtGui.QGuiApplication.mouseButtons() != QtCore.Qt.MouseButton.NoButton


def _no_redraw(*_args) -> None:
    """Stands in for the viewport's update() while a refresh must not draw it again."""


class PanelRefreshThrottle:
    """Stands between usdview's coalescing timer and the panel refresh it runs (_resetGUI).

    usdview starts that timer on every stage change (updateGUI), and its timeout refreshed
    the panels and redrew the viewport. Here the timeout redraws the viewport and leaves the
    panels to a refresh that waits for the drag to end. A quiet spell alone does not say that:
    after a change the node graph and the cook can keep the event loop busy for longer than
    QUIET_S, and the next mouse move is already waiting behind them.
    """

    def __init__(self, app_ctrl) -> None:
        self._app_ctrl = app_ctrl
        #: When the oldest change the panels do not show yet came, on time.monotonic().
        self._pending_since: float | None = None
        #: The viewport was asked to draw after the newest change: the refresh need not again.
        self._redrawn = False
        self._quiet = QtCore.QTimer()
        self._quiet.setSingleShot(True)
        self._quiet.timeout.connect(self._on_quiet)

    @classmethod
    def install(cls, app_ctrl) -> PanelRefreshThrottle | None:
        """Put a throttle between app_ctrl's GUI reset timer and its _resetGUI.

        Returns:
            The throttle, or None where this usdview has no such timer or slot, which is
            then left as it was. Keep the throttle: the timer does not keep it alive.
        """
        timer = getattr(app_ctrl, "_guiResetTimer", None)
        reset = getattr(app_ctrl, "_resetGUI", None)
        if timer is None or reset is None:
            return None
        # PySide 6.9 warns and returns False where it is not connected; older ones raise.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                disconnected = timer.timeout.disconnect(reset) is not False
            except (RuntimeError, TypeError):
                disconnected = False
        if not disconnected:
            logger.debug("usdview's GUI reset timer is not wired to _resetGUI; panels not throttled")
            return None
        throttle = cls(app_ctrl)
        timer.timeout.connect(throttle.on_change)
        return throttle

    def on_change(self) -> None:
        """The stage changed (usdview's timer fired): redraw now, refresh the panels later."""
        now = time.monotonic()
        if self._pending_since is None:
            self._pending_since = now
        if now - self._pending_since >= MAX_WAIT_S:
            self._redrawn = False
            self.refresh()
            return
        view = getattr(self._app_ctrl, "_stageView", None)
        if view is not None:
            view.update()
            self._redrawn = True
        self._quiet.start(int(QUIET_S * 1000))

    def _on_quiet(self) -> None:
        """QUIET_S after the last change: refresh, unless a drag is still going on."""
        if self._pending_since is None:
            return
        if _mouse_held() and time.monotonic() - self._pending_since < MAX_WAIT_S:
            self._quiet.start(int(QUIET_S * 1000))
            return
        self.refresh()

    def refresh(self) -> None:
        """Refresh every panel now (usdview's _resetGUI), and the viewport unless it already
        shows the newest change."""
        self._quiet.stop()
        self._pending_since = None
        # usdview stops its own timer as its window closes (_cleanAndClose) and tears the
        # stage down after; a refresh still waiting here must not run into that.
        window = getattr(self._app_ctrl, "_mainWindow", None)
        if window is not None and not window.isVisible():
            return
        redrawn, self._redrawn = self._redrawn, False
        view = getattr(self._app_ctrl, "_stageView", None)
        # _resetGUI ends by drawing the viewport, which already shows the newest change: a
        # second draw of the same frame. Kept after prims came or went, where usdview may
        # resolve the selection's highlight again (updateSelection).
        if not redrawn or view is None or getattr(self._app_ctrl, "_hasPrimResync", True):
            self._app_ctrl._resetGUI()
            return
        own = vars(view).get("update")
        view.update = _no_redraw  # read by _resetGUI's self._stageView.update(); Qt's own calls go to C++
        try:
            self._app_ctrl._resetGUI()
        finally:
            if own is not None:
                view.update = own
            else:
                del view.update
