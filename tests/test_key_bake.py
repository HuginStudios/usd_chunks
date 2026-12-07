"""Keys on any param, as Houdini evaluates animated parameters (key_bake): a keyed param reads
the keys' value at the host's current frame, a frame change cooks its chunk as a new value
does, and an export writes it at every frame of the stage's frame range.

A camera's focal length keyed from 24 to 85 mm zooms, though the Camera chunk knows nothing
of keys.
"""
from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from usd_chunks import Scene, chunk, key_bake

CAM = "/World/cam"


@pytest.fixture
def camera():
    with Scene.new() as scene:
        settings = scene.create.stage_settings(up_axis="Z", meters_per_unit=1.0)
        cam = scene.create.camera(settings, primpath_location=CAM)
        scene.set_output(cam)
        cam.get_param("focalLength").value = 50.0
        yield scene, cam


def _focal(stage, frame=Usd.TimeCode.Default()) -> float:
    """Focal length in millimetres: UsdGeom.Camera keeps tenths of a scene unit, and a metre
    scene's tenth is 100 mm."""
    return UsdGeom.Camera(stage.GetPrimAtPath(CAM)).GetFocalLengthAttr().Get(frame) * 100.0


def _zoom(cam) -> None:
    chunk.set_key(cam.get_param("focalLength"), 1, 24.0)
    chunk.set_key(cam.get_param("focalLength"), 11, 85.0)


def _frame_range(scene, start, end) -> None:
    """The stage's frame range, as Stage Settings sets it."""
    settings = next(c for c in scene.get_chunks() if c.get_param("start_frame") is not None)
    settings.get_param("start_frame").value = start
    settings.get_param("end_frame").value = end


def _at_frame(scene, monkeypatch, frame) -> None:
    """The host's timeline moves to frame."""
    monkeypatch.setattr(scene, "get_current_frame", lambda: frame, raising=False)
    key_bake.frame_changed(scene)


def _samples(stage, name="focalLength") -> list:
    return stage.GetPrimAtPath(CAM).GetAttribute(name).GetTimeSamples()


def test_without_a_timeline_the_slider_is_cooked(camera) -> None:
    """A script's Scene has no current frame: the chunk cooks with its sliders' values."""
    scene, cam = camera
    _zoom(cam)
    assert _samples(scene.get_stage()) == []
    assert _focal(scene.get_stage()) == pytest.approx(50.0, rel=1e-4)


def test_live_it_cooks_at_the_current_frame(camera, monkeypatch) -> None:
    scene, cam = camera
    _zoom(cam)
    stage = scene.get_stage()
    _at_frame(scene, monkeypatch, 6.0)
    assert _focal(stage) == pytest.approx(54.5, rel=1e-4), "linear between the keys"

    _at_frame(scene, monkeypatch, 30.0)
    assert _focal(stage) == pytest.approx(85.0, rel=1e-4), "held after the last key"
    assert _samples(stage) == [], "the stage holds the current frame: no samples"
    focal = cam.get_param("focalLength")
    assert focal.value == pytest.approx(85.0), "the param reads the frame's value"
    assert focal.raw_value == pytest.approx(50.0), "the slider keeps its value"


def _count_cooks(cam, monkeypatch) -> list:
    """The frames the Camera module's execute ran at."""
    module = cam.get_chunk_module().module
    real = module.execute
    ran = []

    def counted(node):
        ran.append(node.get_param("focalLength").value)
        real(node)

    monkeypatch.setattr(module, "execute", counted)
    return ran


def test_each_frame_played_cooks(camera, monkeypatch) -> None:
    """A frame change is a new value: the chunk cooks, as for a slider moved by hand."""
    scene, cam = camera
    _zoom(cam)
    ran = _count_cooks(cam, monkeypatch)
    for frame in (6.0, 7.0, 6.0, 7.0):
        _at_frame(scene, monkeypatch, frame)
    assert ran == pytest.approx([54.5, 24.0 + 61.0 * 0.6] * 2, rel=1e-4)
    assert _focal(scene.get_stage()) == pytest.approx(24.0 + 61.0 * 0.6, rel=1e-4)


def test_a_frame_with_the_same_values_cooks_nothing(camera, monkeypatch) -> None:
    """After the last key the values hold: moving on changes no value, so nothing cooks."""
    scene, cam = camera
    _zoom(cam)
    ran = _count_cooks(cam, monkeypatch)
    for frame in (11.0, 12.0, 20.0):
        _at_frame(scene, monkeypatch, frame)
    assert ran == pytest.approx([85.0])
    assert _focal(scene.get_stage()) == pytest.approx(85.0, rel=1e-4)


def test_a_new_key_cooks_the_current_frame(camera, monkeypatch) -> None:
    scene, cam = camera
    _zoom(cam)
    _at_frame(scene, monkeypatch, 6.0)
    chunk.set_key(cam.get_param("focalLength"), 11, 100.0)
    assert cam.get_param("focalLength").value == pytest.approx(24.0 + 76.0 / 2)
    assert _focal(scene.get_stage()) == pytest.approx(24.0 + 76.0 / 2, rel=1e-4)


def test_export_writes_every_frame_of_the_stage_range(camera, tmp_path, monkeypatch) -> None:
    scene, cam = camera
    _zoom(cam)
    _frame_range(scene, 1, 12)
    _at_frame(scene, monkeypatch, 6.0)
    out = tmp_path / "zoom.usda"
    scene.export(str(out))

    exported = Usd.Stage.Open(str(out))
    attr = exported.GetPrimAtPath(CAM).GetAttribute("focalLength")
    assert attr.GetTimeSamples() == [float(f) for f in range(1, 13)]
    assert _focal(exported, 1) == pytest.approx(24.0, rel=1e-4)
    assert _focal(exported, 6) == pytest.approx(54.5, rel=1e-4)
    assert _focal(exported, 12) == pytest.approx(85.0, rel=1e-4)
    assert exported.GetPrimAtPath(CAM).GetAttribute("fStop").GetNumTimeSamples() == 0
    assert _samples(scene.get_stage()) == [], "afterwards the stage holds the current frame again"
    assert _focal(scene.get_stage()) == pytest.approx(54.5, rel=1e-4)


def test_a_turn_is_exported_at_every_frame(camera, tmp_path) -> None:
    """0 and 360 degrees are the same matrix: only a sample per frame turns."""
    scene, cam = camera
    chunk.set_key(cam.get_param("rz"), 1, 0.0)
    chunk.set_key(cam.get_param("rz"), 9, 360.0)
    _frame_range(scene, 1, 9)
    out = tmp_path / "turn.usda"
    scene.export(str(out))

    exported = Usd.Stage.Open(str(out))
    xform = UsdGeom.Xformable(exported.GetPrimAtPath(CAM))
    m = xform.ComputeLocalToWorldTransform(Usd.TimeCode(5))
    assert m.TransformDir((1, 0, 0))[0] == pytest.approx(-1.0, abs=1e-4), "half way round at frame 5"


def _cooks_by_name(cam, monkeypatch) -> list:
    """The names of the Camera chunks whose execute ran, in order."""
    module = cam.get_chunk_module().module
    real = module.execute
    ran = []

    def counted(node):
        ran.append(node.name)
        real(node)

    monkeypatch.setattr(module, "execute", counted)
    return ran


def test_export_does_not_cook_a_chunk_below_that_reads_nothing_keyed(camera, tmp_path, monkeypatch) -> None:
    """A chunk below the keyed one that reads none of what it changes keeps its layer at every
    frame (skip_cook), as on a frame change: it is not cooked once a frame."""
    scene, cam = camera
    other = scene.create.camera(cam, primpath_location="/World/other", name="Other")
    scene.set_output(other)
    _zoom(cam)
    _frame_range(scene, 1, 12)
    ran = _cooks_by_name(cam, monkeypatch)
    out = tmp_path / "zoom.usda"
    scene.export(str(out))

    assert "Other" not in ran, ran
    assert ran.count(cam.name) >= 12, "the keyed one cooks at each frame"
    exported = Usd.Stage.Open(str(out))
    assert _focal(exported, 6) == pytest.approx(54.5, rel=1e-4)
    assert exported.GetPrimAtPath("/World/other").GetAttribute("focalLength").GetNumTimeSamples() == 0


def test_export_cooks_a_chunk_below_wired_to_a_keyed_param(camera, tmp_path, monkeypatch) -> None:
    """Wired to the keyed param, the chunk below changes with it: it cooks at each frame."""
    scene, cam = camera
    other = scene.create.camera(cam, primpath_location="/World/other", name="Other")
    scene.set_output(other)
    other.get_param("focalLength").value = f"@{cam.name}.focalLength@"
    _zoom(cam)
    _frame_range(scene, 1, 12)
    out = tmp_path / "zoom.usda"
    scene.export(str(out))

    exported = Usd.Stage.Open(str(out))
    focal = exported.GetPrimAtPath("/World/other").GetAttribute("focalLength")
    assert focal.GetTimeSamples() == [float(f) for f in range(1, 13)]
    assert focal.Get(6) * 100.0 == pytest.approx(54.5, rel=1e-4)


def test_a_param_wired_to_a_keyed_one_animates(camera, monkeypatch) -> None:
    scene, cam = camera
    driver = scene.create.camera(cam, primpath_location="/World/driver", name="Driver")
    scene.set_output(driver)
    chunk.set_key(driver.get_param("focusDistance"), 1, 2.0)
    chunk.set_key(driver.get_param("focusDistance"), 9, 6.0)
    cam.get_param("focusDistance").value = "@Driver.focusDistance@"
    _at_frame(scene, monkeypatch, 5.0)

    focus = scene.get_stage().GetPrimAtPath(CAM).GetAttribute("focusDistance")
    assert focus.Get(Usd.TimeCode(5)) == pytest.approx(4.0)


def test_clearing_the_keys_cooks_the_slider_again(camera, monkeypatch) -> None:
    scene, cam = camera
    _zoom(cam)
    _at_frame(scene, monkeypatch, 6.0)
    _at_frame(scene, monkeypatch, 7.0)
    chunk.clear_keys(cam.get_param("focalLength"))
    assert _samples(scene.get_stage()) == []
    assert _focal(scene.get_stage(), 6) == pytest.approx(50.0, rel=1e-4)


def test_the_slider_and_the_keys_stay_apart(camera, monkeypatch) -> None:
    scene, cam = camera
    param = cam.get_param("focalLength")
    chunk.set_key(param, 1, 24.0)
    chunk.set_key(param, 3, 35.0)
    _at_frame(scene, monkeypatch, 2.0)
    assert param.value == pytest.approx(29.5)
    assert param.raw_value == pytest.approx(50.0)
    assert chunk.get_keys(param) == [(1.0, 24.0), (3.0, 35.0)]


def test_a_transform_wired_to_a_keyed_param_turns(monkeypatch) -> None:
    """Transform has no key code: its keyed rotation, through a wire, is cooked at the frame."""
    with Scene.new() as scene:
        settings = scene.create.stage_settings(up_axis="Z", meters_per_unit=1.0)
        driver = scene.create.transform(settings, primpath_location="/World/a", name="Driver")
        spin = scene.create.transform(driver, primpath_location="/World/b", name="Spin")
        scene.set_output(spin)
        stage = scene.get_stage()
        stage.DefinePrim("/World/a", "Xform")
        stage.DefinePrim("/World/b", "Xform")
        chunk.set_key(driver.get_param("rz"), 1, 0.0)
        chunk.set_key(driver.get_param("rz"), 5, 90.0)
        spin.get_param("rz").value = "@Driver.rz@"
        _at_frame(scene, monkeypatch, 5.0)

        m = UsdGeom.Xformable(stage.GetPrimAtPath("/World/b")).ComputeLocalToWorldTransform(Usd.TimeCode(5))
        assert m.TransformDir((1, 0, 0))[1] == pytest.approx(1.0, abs=1e-4), "turned 90 degrees at frame 5"
