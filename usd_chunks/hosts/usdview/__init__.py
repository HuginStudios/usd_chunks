"""Custom modules for the Usdview UI Framework.

This module provides a framework for dynamically loading and managing custom UI modules
"""
from __future__ import annotations

import logging

from pxr import Plug, Tf, Usd, Gf, Sdf, UsdGeom
from pxr.Usdviewq.plugin import PluginContainer
from pxr.Usdviewq import usdviewApi as UsdviewModule
from pxr.Usdviewq.qt import QtCore, QtGui

from usd_chunks import chunk_notice, chunk_registry, chunk_scene, configure_logging, shader_defs
from usd_chunks.frontends.qt import factory as chunk_qt
from usd_chunks.frontends.qt import window_state as chunk_window_state
from usd_chunks.frontends.qt import layer_stack as chunk_qt_layer_stack
from usd_chunks.frontends.qt import undo as chunk_qt_undo
from usd_chunks.frontends.qt import autosave as chunk_qt_autosave
from usd_chunks.frontends.qt import widgets as chunk_qt_widgets
from usd_chunks import chunk_stage, key_bake
from usd_chunks.hosts.usdview.panel_refresh import PanelRefreshThrottle


logger = logging.getLogger(__name__)

#: The C++ usd-undo plugin's usdview plug-in. When it is loaded it owns Ctrl+Z.
_USD_UNDO_PLUGIN = "undo.plugins.usdview"


def _prim_clipping(prim):
    """`(near, far)` of a camera prim, or None when there is no such camera to read."""
    try:
        clip = UsdGeom.Camera(prim).GetClippingRangeAttr().Get()
    except Exception:  # noqa: BLE001 - a stand-in, a dead prim: nothing to put on
        return None
    if clip is None:
        return None
    return (float(clip[0]), float(clip[1]))


def _clip_overrides(free_cam):
    """The free camera's near/far overrides as `(near, far)`, None each where it has none."""
    return (getattr(free_cam, "overrideNear", None), getattr(free_cam, "overrideFar", None))


def _set_clip_overrides(free_cam, clip):
    """Put `(near, far)` on the free camera as its overrides; None clears them both.

    Straight onto the FreeCamera, like the fov: its override setters emit nothing, so this
    is never mistaken for a camera move.
    """
    near, far = clip if clip is not None else (None, None)
    if not hasattr(free_cam, "overrideNear"):
        return
    if _clip_overrides(free_cam) != (near, far):
        free_cam.overrideNear = near
        free_cam.overrideFar = far


#: What a free camera's lens is made of. usdview copies every one of these from a camera prim
#: it switches away from, so every one is put back.
_LENS_FIELDS = (
    "focalLength",
    "horizontalAperture",
    "verticalAperture",
    "horizontalApertureOffset",
    "verticalApertureOffset",
    "fStop",
)


def _lens(free_cam):
    """The free camera's lens, one value per `_LENS_FIELDS`, or None when it has none."""
    gf_cam = getattr(free_cam, "_camera", None)
    if gf_cam is None:
        return None
    return tuple(getattr(gf_cam, field) for field in _LENS_FIELDS)


def _set_lens(free_cam, lens):
    """Put `lens` on the free camera; nothing is written or emitted when it already wears it.

    Onto its Gf.Camera, as FreeCamera has no setter for the offsets or the f-stop, so the two
    signals its own lens setters send are sent here, once.
    """
    if lens is None or _lens(free_cam) in (None, lens):
        return
    for field, value in zip(_LENS_FIELDS, lens):
        setattr(free_cam._camera, field, value)
    free_cam.signalFrustumChanged.emit()
    free_cam.signalFrustumSettingsChanged.emit()


def _set_free_camera_up(free_cam, is_z_up: bool) -> None:
    """Make usdview's free camera tumble around the other up axis, kept where it is.

    usdview gives a free camera its up axis when it builds one, which it does when a stage
    opens, so an up axis changed later (a Stage Settings chunk) went unseen until the file
    was opened again. The camera keeps its position, its focus point and its lens; its roll
    is dropped, so it stands upright on the new axis the way a new camera would.
    """
    if getattr(free_cam, "_isZUp", is_z_up) == is_z_up:
        return
    free_cam._pushToCameraTransform()  # a tumble not yet drawn is in the angles only
    # As FreeCamera.__init__ sets them: a rotation about X takes its Y-up maths to Z-up.
    yz_up = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), -90)) if is_z_up else Gf.Matrix4d(1.0)
    free_cam._isZUp = is_z_up
    free_cam._YZUpMatrix = yz_up
    free_cam._YZUpInvMatrix = yz_up.GetInverse()
    free_cam._pullFromCameraTransform()  # its angles, read again against the new axis
    free_cam._rotPsi = 0.0
    free_cam._cameraTransformDirty = True
    free_cam.signalFrustumChanged.emit()


class UsdviewScene(chunk_scene.SceneSender):
    """This class is responsible for sending some UsdView related notices. In other DCC's, this class should not be used
    TODO: Make this abstract and move implementation to a UsdView related location
    """

    # The node graph recooks for the active view as soon as it opens a file.
    load_cooks_active_views_only = True
    is_app = True
    #: (prim, path) of the camera the viewport looks through, as last seen valid
    #: (_track_viewed_camera). The path is kept apart: an expired prim can't give it.
    _viewed_camera: tuple | None = None
    #: The ObjectsChanged listener on the open stage that watches its up axis (_listen_to_stage).
    _stage_listener = None
    #: A _follow_up_axis call is waiting on the event loop.
    _up_axis_check_queued = False
    #: Holds usdview's panel refreshes back until a drag ends (panel_refresh). Held
    #: here: a signal connected to a plain object's method does not keep the object alive.
    _panel_throttle = None

    def __init__(self, usdviewAPI: UsdviewModule.UsdviewApi):
        self.usdviewAPI: UsdviewModule.UsdviewApi = usdviewAPI

        # Usdview stubs are not up to date, so need to ignore typing
        data_model = self.usdviewAPI.dataModel

        selection_model = data_model.selection  # type: ignore
        selection_model.signalPrimSelectionChanged.connect(self.primSelectionChangedCallback)
        selection_model.signalPropSelectionChanged.connect(self.propSelectionChangedCallback)

        view_settings = data_model.viewSettings  # type: ignore
        view_settings.signalSettingChanged.connect(self._on_view_settings_changed)

        data_model.signalStageReplaced.connect(self._on_stage_replaced)  # type: ignore

        self._current_cam = None

        # Adds a delay to the set_viewport_camera as a workaround to remove thread racing.
        # Initialised here as well as on first use: _on_view_settings_changed reads it to tell
        # a free camera we caused to be rebuilt from one the user owns, and that runs on any
        # view setting change, long before anything asks for a viewport camera.
        self._snap_prim = None
        #: The path of _snap_prim, taken when it was handed over. The snap lands 150ms later,
        #: and a cook in between that re-authors the camera (the Camera chunk's own button
        #: cooks it) leaves the handle expired; the path finds the prim it became.
        self._snap_path = None
        #: The user's own free-camera lens (see _lens), held across usdview rebuilding it.
        self._free_camera_lens = None
        #: The user's own free-camera near/far overrides (None each when usdview's defaults),
        #: held for the same reason; while our prim is viewed the free camera wears the prim's.
        self._free_camera_clip = None
        #: Set by release_viewport_camera: the next free camera usdview builds is the first
        #: one after our prim let go of the view, and gets the user's lens put back.
        self._restore_lens = False
        self._camera_snap_timer = QtCore.QTimer()
        self._camera_snap_timer.setSingleShot(True)
        self._camera_snap_timer.timeout.connect(self._on_snap_timer)
        #: True while set_viewport_renderer_settings is setting the delegate, so the settings
        #: a chunk sent are not reported back to it as the user's (_watch_renderer_settings).
        self._setting_viewport_renderer = False
        #: Quick saves of the open network and their recovery (docs/node-graph-basics.md).
        self.autosave = chunk_qt_autosave.AutosaveController()

        super().__init__()

        self._watch_renderer_settings(self._get_stage_view())
        self._listen_to_stage(self.get_stage())

        # A deleted chunk can take the camera the viewport is looking through with it.
        self._deleted_listener = chunk_notice.NoticeConnection(
            self._on_chunk_deleted, chunk_notice.ChunkNoticeAlias.CHUNK_DELETED, globally=True
        )

        # Shift+F: usdview's own F frames the selection, this one only turns to face it.
        self._look_at_shortcut = QtGui.QShortcut(
            QtGui.QKeySequence("Shift+F"), self.usdviewAPI.qMainWindow, self.look_at_selection
        )

        # A keyed param's field is brighter on a key's own frame: re-marked as the timeline
        # moves, scrubbed or played. The slider is what every frame change goes through.
        app_ctrl = getattr(self.usdviewAPI, "_UsdviewApi__appController", None)
        frame_slider = getattr(getattr(app_ctrl, "_ui", None), "frameSlider", None)
        if frame_slider is not None:
            self._follow_frame_slider(frame_slider)
        # usdview refreshes every panel on each stage change, dozens of times a second while a
        # slider is dragged. Once usdview is up: it wires its timer in its constructor.
        if app_ctrl is not None:
            _after_startup(lambda: setattr(self, "_panel_throttle", PanelRefreshThrottle.install(app_ctrl)))

    def _follow_frame_slider(self, frame_slider) -> None:
        """Have _on_frame_slider run on each frame change, after usdview's own slot.

        usdview's slot sets dataModel.currentFrame, which get_current_frame reads. This runs
        while usdview is still building its window, before it connects that slot, and Qt
        calls slots in the order they were connected: connected here, ours read the frame
        the slider was leaving, and a key at frame 200 showed at 199 scrubbing back. So it
        connects once usdview is up.
        """
        _after_startup(lambda: frame_slider.valueChanged.connect(self._on_frame_slider))

    def _on_frame_slider(self, _index: int) -> None:
        """The timeline moved. Keyed params take the keys' value at the new frame, as a slider
        moved by hand: their chunks and the chunks below cook (key_bake). Then the fields
        are re-marked."""
        key_bake.frame_changed(self)
        chunk_qt_widgets.refresh_key_marks()

    def get_current_frame(self) -> float:
        # usdview keeps a Usd.TimeCode, which float() refuses: the keyed-row marks and a
        # drag's auto-key both read the frame that way, and both did nothing in usdview.
        return self.usdviewAPI.dataModel.currentFrame.GetValue()

    def get_end_frame(self) -> float:
        return self.usdviewAPI.dataModel.frameRangeEnd

    def get_start_frame(self) -> float:
        return self.usdviewAPI.dataModel.frameRangeBegin

    def set_current_frame(self, frame: float):
        appCtrl = self.usdviewAPI._UsdviewApi__appController
        appCtrl.setFrame(frame)
        QtCore.QCoreApplication.processEvents()

    def set_end_frame(self, frame: float):
        stage = self.get_stage()
        if not stage:
            return

        appCtrl = getattr(self.usdviewAPI, "_UsdviewApi__appController")
        with Usd.EditContext(self.get_stage(), stage.GetSessionLayer()):
            stage.SetMetadata("endFrame", frame)
            self.usdviewAPI.dataModel.frameRangeEnd = frame
            appCtrl.realEndTimeCode = frame
        appCtrl._UpdateTimeSamples()

    def set_start_frame(self, frame: float):
        stage = self.get_stage()
        if not stage:
            return

        appCtrl = getattr(self.usdviewAPI, "_UsdviewApi__appController")
        with Usd.EditContext(self.get_stage(), stage.GetSessionLayer()):
            stage.SetMetadata("startFrame", frame)
            self.usdviewAPI.dataModel.frameRangeBegin = frame
            appCtrl.realStartTimeCode = frame
        appCtrl._UpdateTimeSamples()

    def should_install_package(self, package_name: str) -> bool:
        return chunk_qt.confirm_dial(f"Install package dependency {package_name}?")

    def should_install_packages(self, packages, chunk_name: str) -> bool:
        if chunk_notice._loading_stage is not None:
            # Not while a scene loads. The dialog runs its own event loop, and usdview's
            # queued work then runs on a half-loaded stage: opening a scene with an RBD
            # Solver crashed in the prim tree (_resizePrimView). Say no for now, so the
            # chunk loads without it, and ask once the load is over.
            QtCore.QTimer.singleShot(
                0, QtCore.QCoreApplication.instance(), lambda: self._ask_after_load(packages, chunk_name)
            )
            return False
        target = chunk_registry.ChunkDependencyManager().target_dir()
        return chunk_qt.confirm_dial(
            f"OK to install {', '.join(packages)} for chunk {chunk_name}?",
            title="Missing chunk dependencies",
            detail=f"pip will install into {target}. Without it the chunk cannot load.",
        )

    def _ask_after_load(self, packages, chunk_name: str) -> None:
        """Ask about packages a chunk missed while the scene was loading, and install on a yes."""
        if chunk_notice._loading_stage is not None:
            QtCore.QTimer.singleShot(
                100, QtCore.QCoreApplication.instance(), lambda: self._ask_after_load(packages, chunk_name)
            )
            return
        deps = chunk_registry.ChunkDependencyManager()
        if chunk_qt.confirm_dial(
            f"OK to install {', '.join(packages)} for chunk {chunk_name}?",
            title="Missing chunk dependencies",
            detail=f"pip will install into {deps.target_dir()}. The scene is already open, so "
            f"reopen it afterwards to load {chunk_name} with them.",
        ) and deps.install(packages, chunk_name):
            logger.info("Installed %s for %s. Reopen the scene to load it.", ", ".join(packages), chunk_name)

    def run_install(self, packages, chunk_name: str, run):
        if chunk_notice._loading_stage is not None:
            # Not behind the progress dialog while a scene loads: its event loop crashes
            # usdview the same way the question did (see should_install_packages). With
            # USD_CHUNK_AUTO_INSTALL=1 nothing is asked, so the install lands here mid-load.
            # Run pip in place instead; usdview just waits for it.
            logger.info("Installing %s for chunk %s...", ", ".join(packages), chunk_name)
            return run()
        return chunk_qt.progress_dial(
            "Installing chunk dependencies",
            f"Installing {', '.join(packages)} for chunk {chunk_name}...",
            run,
        )

    def primSelectionChangedCallback(self, added, removed):
        if not added and not removed:
            return
        return super().primSelectionChangedCallback()

    def get_stage(self) -> Usd.Stage:
        return self.usdviewAPI.stage  # type: ignore

    def call_later(self, fn, delay: float = 0.0):
        """QTimer.singleShot on the application, so a worker thread's call lands on the main
        thread's loop -- a bare singleShot from a thread with no loop never fires."""
        cancelled = []

        def fire():
            if not cancelled:
                fn()

        QtCore.QTimer.singleShot(max(0, int(delay * 1000)), QtCore.QCoreApplication.instance(), fire)
        return lambda: cancelled.append(True)

    def get_host(self) -> tuple[str, str]:
        # usdview ships with USD, so its version is USD's: (0, 26, 5) -> "0.26.5".
        return "usdview", ".".join(str(part) for part in Usd.GetVersion())

    def get_selected_prims(self) -> list[Usd.Prim]:
        return self.usdviewAPI.selectedPrims  # type: ignore

    def select_prims(self, paths) -> bool:
        stage = self.get_stage()
        if not stage:
            return False
        # usdview's selection raises on a path with no prim behind it, so only real ones go in.
        targets = [p for p in (Sdf.Path(str(p)) for p in paths) if stage.GetPrimAtPath(p)]
        if not targets:
            return False
        selection = self.usdviewAPI.dataModel.selection  # type: ignore
        # One selection-changed signal for the lot, not one per path.
        with selection.batchPrimChanges:
            selection.clearPrims()
            for path in targets:
                selection.addPrimPath(path)
        return True

    def get_selected_property(self) -> Usd.Property:
        return self.usdviewAPI.property  # type: ignore

    def _get_ctrl(self):
        try:
            return self.usdviewAPI._UsdviewApi__appController
        except Exception:
            return None

    def refresh_timeline(self, start: float, end: float) -> None:
        ctrl = self._get_ctrl()
        if ctrl:
            try:
                ctrl.realStartTimeCode = start
                ctrl.realEndTimeCode = end
                ctrl._UpdateTimeSamples()
            except Exception:
                pass

    def _get_stage_view(self):
        ctrl = self._get_ctrl()
        return getattr(ctrl, "_stageView", None) if ctrl else None

    def _watch_renderer_settings(self, view) -> None:
        """Report the renderer settings usdview's own UI sets, so a chunk can follow them.

        usdview's Hydra Settings menu and its More... dialog both go through
        StageView.SetRendererSetting, and nothing else is told: the Render Settings chunk
        kept showing what it last sent while the delegate ran on what the menu set. Wrapped
        on the instance, so every caller goes through it; settings a chunk sends
        (set_viewport_renderer_settings) are left out, as that chunk already has them.
        """
        if view is None or getattr(view, "_usd_chunks_settings_watched", False):
            return
        set_setting = view.SetRendererSetting
        scene = self

        def watched_set_setting(key, value):
            set_setting(key, value)
            if not scene._setting_viewport_renderer:
                renderer_id = str(view.GetCurrentRendererId() or "")
                scene.viewportRendererSettingsChangedCallback(renderer_id, {str(key): value})

        view.SetRendererSetting = watched_set_setting
        view._usd_chunks_settings_watched = True

    def get_viewport_renderer(self) -> str:
        view = self._get_stage_view()
        if view is None:
            return ""
        try:
            return str(view.GetCurrentRendererId() or "")
        except Exception:
            return ""

    def set_viewport_renderer_settings(self, settings) -> None:
        """Hand settings to the delegate usdview is drawing with.

        StageView.SetRendererSetting is the same call usdview's own Hydra Settings menu
        makes, so this reaches the delegate exactly where the built-in UI does. The two
        are kept in step: the menu is rebuilt afterwards to show these values, and what
        the menu sets comes back as VIEWPORT_RENDERER_SETTINGS_CHANGED
        (_watch_renderer_settings).

        Each call redraws the viewport, so the mapping handed in is expected to hold
        only what actually changed. One bad setting is skipped rather than abandoning
        the rest: keys come from what a delegate said it accepts, but a value can still
        be one it refuses.
        """
        view = self._get_stage_view()
        if view is None:
            return
        self._watch_renderer_settings(view)

        # The key as a str: Tf.Token has no Python binding (the binding converts str), and
        # building one raised for every setting -- caught below, so nothing ever reached
        # the delegate.
        self._setting_viewport_renderer = True
        try:
            for key, value in settings.items():
                try:
                    view.SetRendererSetting(str(key), value)
                except Exception as exc:  # noqa: BLE001 - a value this delegate will not take
                    logger.debug("Could not set renderer setting %s=%r: %s", key, value, exc)
        finally:
            self._setting_viewport_renderer = False

        # usdview reads its Hydra Settings checkboxes from the delegate only when it builds
        # the menu (on a renderer switch), so rebuild it to show what was just set.
        ctrl = self._get_ctrl()
        try:
            ctrl._configureRendererSettings()
        except Exception as exc:  # noqa: BLE001 - a usdview without that menu
            logger.debug("Could not refresh usdview's Hydra Settings menu: %s", exc)

    def _get_free_camera(self):
        app = self.usdviewAPI._UsdviewApi__appController
        return app._dataModel.viewSettings.freeCamera

    def get_active_camera(self):
        free_cam = self._get_free_camera()
        if free_cam is None:
            return None
        return free_cam.computeGfCamera(Gf.BBox3d())

    def look_at(self, point) -> None:
        free_cam = self._get_free_camera()
        if free_cam is None:
            # A camera prim is in view; usdview makes a free camera from it when navigated.
            stage_view = self._get_stage_view()
            if stage_view is None:
                return
            stage_view.switchToFreeCamera(False)
            free_cam = self._get_free_camera()
            if free_cam is None:
                return
        cam = free_cam.computeGfCamera(Gf.BBox3d())
        eye = cam.frustum.position
        if (Gf.Vec3d(*point) - eye).GetLength() < 1e-9:
            return
        up = Gf.Vec3d(0, 0, 1) if UsdGeom.GetStageUpAxis(self.get_stage()) == UsdGeom.Tokens.z else Gf.Vec3d(0, 1, 0)
        if abs(Gf.Dot((Gf.Vec3d(*point) - eye).GetNormalized(), up)) > 0.9999:
            up = cam.frustum.ComputeUpVector()
        # The camera's own transform, then the free camera reads its angles back from it.
        free_cam._camera.transform = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(*point), up).GetInverse()
        free_cam._pullFromCameraTransform()
        free_cam.signalFrustumChanged.emit()

    def _set_viewport_camera(self, prim):
        app = self.usdviewAPI._UsdviewApi__appController
        app._dataModel.viewSettings.cameraPrim = prim

    def set_viewport_camera(self, prim) -> None:
        # Before pointing the viewport at a prim, while the free camera is still the user's
        # own. From here on usdview rebuilds it from that prim on every navigation, so this is
        # the last moment its lens means anything.
        self._remember_free_camera_lens()
        self._snap_prim = prim
        self._snap_path = prim.GetPath()
        self._camera_snap_timer.start(150)

    def _remember_free_camera_lens(self) -> None:
        """Snapshot the free camera's lens, but only while it is genuinely the user's.

        Skipped whenever a camera prim is already in view, because the free camera is then a
        copy of *that* camera and remembering it would bake the leak in permanently instead of
        undoing it -- the lock re-asserts the prim after every move, so this is called
        repeatedly while a chunk camera is up. Skipped just the same mid-navigation while our
        prim holds the lock: usdview has switched to a free camera for the drag, but that
        camera was built from the prim and wears its lens, not the user's.
        """
        if self._snap_prim is not None:
            return
        try:
            if self.usdviewAPI.dataModel.viewSettings.cameraPrim is not None:
                return
            free_cam = self._get_free_camera()
            lens = _lens(free_cam)
        except Exception:  # noqa: BLE001 - a lens is never worth raising into the host over
            return
        if lens is not None:
            self._free_camera_lens = lens
        self._free_camera_clip = _clip_overrides(free_cam)

    def _track_viewed_camera(self) -> None:
        """Keep looking through a camera prim a cook re-authored.

        A Camera chunk's cook clears its layer and writes the camera again, so the prim
        usdview holds expires. usdview then drops it during the cook and goes back to the free
        camera: changing fStop threw the view out of the camera. When the camera in view goes
        because its handle expired (not because the user picked another), the prim at the same
        path is put back once the cook has finished.
        """
        try:
            prim = self.usdviewAPI.dataModel.viewSettings.cameraPrim
        except Exception:  # noqa: BLE001 - usdview is shutting down
            return
        if isinstance(prim, Usd.Prim) and prim.IsValid():
            self._viewed_camera = (prim, prim.GetPath())
            return
        lost, self._viewed_camera = self._viewed_camera, None
        if prim is None and lost is not None and not lost[0].IsValid() and self._snap_prim is None:
            path = lost[1]
            QtCore.QTimer.singleShot(0, lambda: self._restore_viewed_camera(path))

    def _restore_viewed_camera(self, path: Sdf.Path) -> None:
        """Look through the camera at path again, if the view is still on the free camera."""
        try:
            if self.usdviewAPI.dataModel.viewSettings.cameraPrim is not None:
                return  # the user picked one meanwhile
        except Exception:  # noqa: BLE001 - usdview is shutting down
            return
        stage = self.get_stage()
        prim = stage.GetPrimAtPath(path) if stage else None
        if prim and prim.IsValid() and prim.IsA(UsdGeom.Camera):
            self._set_viewport_camera(prim)

    def _on_view_settings_changed(self):
        self._track_viewed_camera()
        current_cam = self._get_free_camera()

        if current_cam == self._current_cam:
            if self._restore_lens:
                # usdview can let go of our prim without building a new free camera: unlocking
                # cooks the chunk, the cook expires the prim, and usdview drops it and shows the
                # free camera it built while the lock held -- wearing the prim's lens. Next tick,
                # as switchToFreeCamera emits here too, before it hands its new camera over.
                QtCore.QTimer.singleShot(0, self._restore_lens_in_view)
            return

        if self._current_cam is not None:
            self._current_cam.signalFrustumChanged.disconnect(self.activeCameraChangedCallback)

        if current_cam is not None:
            self._current_cam = current_cam
            # Before connecting, deliberately: a lens put back emits signalFrustumChanged, and
            # hearing our own correction come back as a camera move would write the prim and
            # re-arm the snap, i.e. the very loop this is here to break.
            self._reconcile_free_camera_lens(current_cam)
            self._current_cam.signalFrustumChanged.connect(self.activeCameraChangedCallback)

    def _reconcile_free_camera_lens(self, free_cam) -> None:
        """Keep the user's own free-camera lens across usdview rebuilding it.

        usdview cannot tumble a camera prim, so any navigation while one is the viewport
        camera calls `switchToFreeCamera()`, which builds a **new** FreeCamera with
        `FreeCamera.FromGfCamera()` -- copying that prim's focal length and aperture. With
        `lock_to_freecam` re-asserting the prim after every move, that happens on every
        navigation, so the user's navigation lens is repainted with the chunk camera's each
        time -- a 50mm on a 13.3mm aperture makes the free camera a 15-degree telephoto.

        Which way to go is decided by whether a prim of ours is being viewed. If none is, this
        free camera is the user's and its lens is the thing worth remembering. If one is, the
        rebuild is a consequence of our own snapping, and the copied lens is left exactly as
        usdview made it.

        Left, not undone. Putting the user's lens back on every rebuild would make the lock
        pop: every navigation would start by zooming out to the user's lens, and every pause
        would end with a snap back in to the prim's. While the lock
        holds, the free camera IS the chunk camera being flown -- seeing its lens is the
        point -- so the two must agree, and the copy usdview makes is the agreement. The
        user's own lens comes back once, on the first rebuild after release_viewport_camera.

        Clipping is the one thing the copy does *not* carry, so it is put on here. FromGfCamera
        takes the prim's clippingRange along, but the very next computeGfCamera resets near and
        far to usdview's defaults unless the free camera holds an override -- so a camera
        clipped at 0.1..50 in the prim was flown at 1..2000000 the moment the user dragged.
        The prim's range goes on as the override, and the user's own overrides (the Camera >
        Set Clipping dialog) come back with their lens on release.
        """
        if self._snap_prim is not None:
            _set_clip_overrides(free_cam, _prim_clipping(self._snap_prim))
            return

        if self._restore_lens:
            self._put_users_lens_back(free_cam)
            return

        self._free_camera_lens = _lens(free_cam)
        self._free_camera_clip = _clip_overrides(free_cam)

    def _put_users_lens_back(self, free_cam) -> None:
        """Put the user's remembered lens and clipping on `free_cam`; the release is then paid."""
        self._restore_lens = False
        _set_lens(free_cam, self._free_camera_lens)
        _set_clip_overrides(free_cam, self._free_camera_clip)

    def _restore_lens_in_view(self) -> None:
        """Put the user's lens back on the free camera in view, if a release still owes it."""
        if not self._restore_lens or self._snap_prim is not None:
            return
        try:
            if self.usdviewAPI.dataModel.viewSettings.cameraPrim is not None:
                return  # still through the prim; the free camera built on navigation gets it
            free_cam = self._get_free_camera()
        except Exception:  # noqa: BLE001 - usdview is shutting down
            return
        if free_cam is not None:
            self._put_users_lens_back(free_cam)

    def release_viewport_camera(self) -> None:
        """Our prim stops asserting itself as the viewport camera.

        The view is left where it is -- still through the prim, until the user navigates --
        but from here on the free camera is the user's again, so the lens remembered at
        set_viewport_camera goes back on the first one in view. Idempotent: the camera chunk
        calls this from a callback that also fires on every camera move.
        """
        if self._snap_prim is None:
            return
        self._camera_snap_timer.stop()
        self._snap_prim = None
        self._snap_path = None
        # Unconditional, not waiting on a remembered lens: the prim's clipping was put on by us,
        # so even a user whose lens was never learned needs it taken off again.
        # A lens never learned is still left alone -- see _set_lens.
        self._restore_lens = True

    def _on_snap_timer(self):
        # IsValid: the stage can be closed between the snap being queued and this firing
        # (File > Open, or usdview's --quitAfterStartup), and usdview raises on an expired
        # prim -- which, from a timer slot, takes the application down with it.
        if self._snap_prim is None:
            return
        if not self._snap_prim.IsValid():
            stage = self.get_stage()
            prim = stage.GetPrimAtPath(self._snap_path) if stage and self._snap_path else None
            if prim is None or not prim.IsValid():
                return
            self._snap_prim = prim
        self._set_viewport_camera(self._snap_prim)

    def _on_chunk_deleted(self, notice, sender) -> None:
        # Next tick: the prim goes after the notice.
        QtCore.QTimer.singleShot(0, self._drop_dead_camera)

    def _drop_dead_camera(self) -> None:
        """Go back to the free camera if the camera prim in view no longer exists."""
        try:
            prim = self.usdviewAPI.dataModel.viewSettings.cameraPrim
        except Exception:  # noqa: BLE001 - usdview is shutting down
            return
        if prim is None or prim.IsValid():
            return
        self.release_viewport_camera()
        stage_view = self._get_stage_view()
        if stage_view is not None:
            stage_view.switchToFreeCamera(False)

    def _listen_to_stage(self, stage) -> None:
        """Watch stage for a change to its up axis; stop watching the stage before it."""
        if self._stage_listener is not None:
            self._stage_listener.Revoke()
        self._stage_listener = (
            Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._on_objects_changed, stage) if stage else None
        )

    def _on_objects_changed(self, notice, sender) -> None:
        # The up axis is metadata on the pseudo-root: a change to it lands on "/" as info-only,
        # and a layer swapped in under the stage resyncs "/".
        # A cook can resync "/" many times over; one check waits at a time.
        if self._up_axis_check_queued:
            return
        root = Sdf.Path.absoluteRootPath
        if root in notice.GetChangedInfoOnlyPaths() or root in notice.GetResyncedPaths():
            self._up_axis_check_queued = True
            self.call_later(self._follow_up_axis)

    def _follow_up_axis(self) -> None:
        """Have the viewport follow the stage's up axis when it has changed since usdview read it.

        usdview reads it once per opened stage (StageView._stageReplaced) into _stageIsZup,
        which the free cameras it builds later and its default dome light also go by.
        """
        self._up_axis_check_queued = False
        stage = self.get_stage()
        view = self._get_stage_view()
        if stage is None or view is None or not hasattr(view, "_stageIsZup"):
            return
        is_z_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
        if view._stageIsZup == is_z_up:
            return
        view._stageIsZup = is_z_up
        free_cam = self._get_free_camera()
        if free_cam is not None:
            _set_free_camera_up(free_cam, is_z_up)
        view.update()

    def _on_stage_replaced(self):
        stage = self.get_stage()
        self._listen_to_stage(stage)
        self.autosave.close()
        if stage is None:
            self.notify_stage_replaced(None)
            return

        def start():
            if self.get_stage() is not stage:
                return  # another file opened while the prompt was up; its own signal loads it
            self.notify_stage_replaced(stage)
            self.autosave.attach(self)

        # Quick saves of the file to offer: ask first, load the chunks after (deferred).
        # None: the chunks load now, as they always did.
        chunk_qt_autosave.start_after_recovery(self.autosave, stage, start, _after_startup)


def _after_startup(fn) -> None:
    """Run fn on the main thread from the application's own event loop, once usdview is up.

    The recovery prompt is a modal dialog, and one shown while usdview is still opening a
    stage lets its queued work run on a half-built window (see should_install_packages).
    usdview pumps events itself while it starts up (processEvents, before the first draw),
    and a timer fires in there too, with no event loop running yet: loopLevel() is 0 until
    app.exec() starts. So wait for that.
    """
    app = QtCore.QCoreApplication.instance()

    def attempt():
        if QtCore.QThread.currentThread().loopLevel() < 1:
            QtCore.QTimer.singleShot(50, app, attempt)
            return
        try:
            fn()
        except Exception:  # noqa: BLE001 - from a timer slot, an exception takes usdview down
            logger.exception("Opening the network after the quick-save prompt failed")

    QtCore.QTimer.singleShot(0, app, attempt)


def launch_chunks(usdviewApi) -> None:
    """Launch the UI Creator plugin.

    Args:
        usdviewApi: The Usdview API instance to use for module creation.
    """
    # The order of these does not matter. We can initialize the QT widgets before the ChunkRegistry since
    # the QT widget subscribes to the CHUNK_LOADED notice, and will add chunks when that notice is received.

    scene = UsdviewScene(usdviewApi)

    chunk_qt.build_chunk_docker(usdviewApi.qMainWindow)
    # After the dock exists, before the stage is built: restoreState can only place docks
    # that are already there, and doing it here means the window is the right size for the
    # first thing drawn into it rather than after.
    chunk_window_state.install(usdviewApi.qMainWindow)
    chunk_registry.ChunkRegistry().initialize(scene, "chunk_usdview")
    stage = usdviewApi.stage
    if stage is None:
        # usdview opens the file after its plugins: the chunks load from _on_stage_replaced.
        chunk_stage.initialize(stage, scene)
    else:
        def start():
            chunk_stage.initialize(stage, scene)
            scene.autosave.attach(scene)

        chunk_qt_autosave.start_after_recovery(scene.autosave, stage, start, _after_startup)
    # The first chunk menu otherwise pays for building the shader registry (seconds).
    shader_defs.warm_registry_in_background()


class ChunksPluginContainer(PluginContainer):
    def openModuleSettings(self, usdviewApi):
        dial = chunk_qt.ChunkModuleLoader(usdviewApi.qMainWindow)
        dial.show()

    def reloadChunks(self, usdviewApi):
        chunk_stage.ChunkStageSync().reload_chunks()

    def saveLayers(self, usdviewApi):
        reg = chunk_stage.ChunkLayerManager()
        # flt = "*.usda *.usd *.usdc"
        if not (path := chunk_qt.file_dial(directory=True)):
            return

        reg.save_layers(path)

    def saveScene(self, usdviewApi):
        """The "nice save flow" -- the chunk graph plus correct up-axis/units.
        See chunk_qt.save_scene_dialog.
        """
        chunk_qt.save_scene_dialog()

    def toggleAutosave(self, usdviewApi):
        """Auto Quick Save. A checkable menu entry does its work in its toggled signal
        (chunk_qt_autosave.configure_toggle_action); this is the fallback for a usdview
        whose menu would not hand over the QAction."""
        if getattr(self, "_autosaveAction", None) is not None:
            return
        if chunk_qt_autosave.env_off():
            logger.warning("Auto Quick Save is %s", chunk_qt_autosave.ENV_OFF_TOOLTIP)
            return
        on = not chunk_qt_autosave.user_enabled()
        chunk_qt_autosave.set_user_enabled(on)
        logger.warning("Auto Quick Save is now %s", "on" if on else "off")

    def _setup_autosave_action(self, action) -> None:
        """Make the Auto Quick Save menu entry a checkbox, when the QAction can be reached."""
        if not hasattr(action, "setCheckable"):
            usdview_api = getattr(self, "_usdviewApi", None)
            window = getattr(usdview_api, "qMainWindow", None)
            action = chunk_qt_autosave.find_action(window.menuBar()) if window is not None else None
        self._autosaveAction = action
        if action is not None:
            chunk_qt_autosave.configure_toggle_action(action)

    def saveChunkGroup(self, usdviewApi):
        """Export the current chunk graph as one clean, portable USD layer.
        See chunk_qt.save_chunkgroup_dialog.
        """
        chunk_qt.save_chunkgroup_dialog()

    def importChunk(self, usdviewApi):
        reg = chunk_registry.ChunkRegistry()

        flt = "*" + chunk_registry.PY_MODULE_EXT
        if file := chunk_qt.file_dial(flt, create_new=False):
            reg.import_chunk(file)

    def openLayerStack(self, usdviewApi):
        """Open the global Layer Stack inspector window."""
        # Keep a reference so the window isn't garbage-collected while open.
        self._layerStackWin = chunk_qt_layer_stack.open_window(usdviewApi)

    def registerPlugins(self, plugRegistry, plugCtx) -> None:
        """Register the UI Creator plugin with the plugin registry.

        Args:
            plugRegistry: The plugin registry to register the UI Creator plugin with.
            plugCtx: The Usdview API instance to use for module creation.
        """
        configure_logging()
        self._openModuleSettingsCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.openModuleSettings", "Modules", self.openModuleSettings
        )
        self._saveLayersCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.saveLayers", "Save Layers", self.saveLayers
        )

        self._saveSceneCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.saveScene", "Save Scene", self.saveScene
        )

        self._saveChunkGroupCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.saveChunkGroup", "Save ChunkGroup", self.saveChunkGroup
        )

        self._importChunkCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.importChunk", "Import Module", self.importChunk
        )

        self._reloadChunkCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.reloadChunk", "Reload Chunks", self.reloadChunks
        )

        self._layerStackCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.openLayerStack", "Layer Stack", self.openLayerStack
        )

        self._autosaveCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.autosave", chunk_qt_autosave.ACTION_TEXT, self.toggleAutosave
        )

        self._usdviewApi = plugCtx
        launch_chunks(plugCtx)
        self._register_undo(plugRegistry, plugCtx)

    def _register_undo(self, plugRegistry, usdviewApi) -> None:
        """Edit > Undo / Redo for chunk edits (docs/undo.md) -- unless usd-undo is loaded.

        Both would claim Ctrl+Z in the Edit menu, and Qt fires neither of two actions that
        share a shortcut. usd-undo undoes every edit, chunks' included, so it wins.
        """
        self._undo = None
        if Plug.Registry().GetPluginWithName(_USD_UNDO_PLUGIN) is not None:
            logger.info("usd-undo is loaded: it owns Ctrl+Z, usd_chunks adds no undo")
            return
        self._undo, self._undo_watcher = chunk_qt_undo.install(usdviewApi.stage)
        usdviewApi.dataModel.signalStageReplaced.connect(  # type: ignore
            lambda: self._undo.retrack(usdviewApi.stage))
        self._undoCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.undo", "Undo", lambda _api: self._undo.undo())
        self._redoCommand = plugRegistry.registerCommandPlugin(
            "ChunksPlugin.redo", "Redo", lambda _api: self._undo.redo())

    def configureView(self, plugRegistry, plugUIBuilder) -> None:
        if getattr(self, "_undo", None) is not None:  # unset if registerPlugins failed early
            edit = plugUIBuilder.findOrCreateMenu("Edit")
            edit.addItem(self._undoCommand, "Ctrl+Z")
            edit.addItem(self._redoCommand, "Ctrl+Shift+Z")
            edit.addSeparator()
        menu = plugUIBuilder.findOrCreateMenu("Chunks")
        menu.addItem(self._openModuleSettingsCommand)
        menu.addItem(self._importChunkCommand)
        menu.addSeparator()
        menu.addItem(self._saveLayersCommand)
        menu.addSeparator()
        menu.addItem(self._saveSceneCommand)
        menu.addItem(self._saveChunkGroupCommand)
        self._setup_autosave_action(menu.addItem(self._autosaveCommand))
        menu.addSeparator()
        menu.addItem(self._layerStackCommand)
        menu.addItem(self._reloadChunkCommand, "SHIFT+R")


Tf.Type.Define(ChunksPluginContainer)
