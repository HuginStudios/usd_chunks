"""A keyed param is a param whose value is the keys' value at the current frame.

A frame change is a change of that value, as moving the slider by hand is: the chunk cooks,
and the chunks below it cook with it. A grid whose width and depth are keyed, scattered
over by Scatter Points: scrubbing the timeline scatters over the grid of that frame.
"""
from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from usd_chunks import Scene, chunk, chunk_widget_api, key_bake


def _at_frame(scene, monkeypatch, frame) -> None:
    """The host's timeline moves to frame."""
    monkeypatch.setattr(scene, "get_current_frame", lambda: frame, raising=False)
    key_bake.frame_changed(scene)


def _spread(points) -> float:
    xs = [p[0] for p in points]
    return max(xs) - min(xs)


def _scatter_spread(stage, time=Usd.TimeCode.Default()) -> float:
    return _spread(UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/sc")).GetPositionsAttr().Get(time))


@pytest.fixture
def scattered():
    """A grid keyed from 1 x 1 at frame 1 to 10 x 10 at frame 11, scattered over."""
    with Scene.new() as scene:
        ground = scene.create.mesh(prim_path="/World/ground", mesh_type="grid", name="ground")
        leaf = scene.create.mesh(ground, prim_path="/World/leaf", mesh_type="cube", name="leaf")
        scatter = scene.create.scatter_points(
            leaf, name="sc", inst_path="/World/sc", max_count=400, seed=1, auto_spacing=False,
            spacing=0.2, **{"prototypes.0.proto_path": "/World/leaf"})
        scene.set(scatter, surface_prim="/World/ground")
        scene.set_output(scatter)
        for name in ("width1", "height2"):
            chunk.set_key(ground.get_param(name), 1, 1.0)
            chunk.set_key(ground.get_param(name), 11, 10.0)
        yield scene, ground, scatter


def test_a_keyed_param_reads_its_value_at_the_current_frame(scattered, monkeypatch) -> None:
    scene, ground, _ = scattered
    width = ground.get_param("width1")
    _at_frame(scene, monkeypatch, 6.0)
    assert width.value == pytest.approx(5.5)
    _at_frame(scene, monkeypatch, 11.0)
    assert width.value == pytest.approx(10.0)


def test_the_chunks_below_a_keyed_one_follow_the_frame(scattered, monkeypatch) -> None:
    """The scatter reads the grid of the frame: it is cooked as for a slider moved by hand."""
    scene, _, _ = scattered
    stage = scene.get_stage()
    _at_frame(scene, monkeypatch, 1.0)
    small = _scatter_spread(stage)
    _at_frame(scene, monkeypatch, 11.0)
    large = _scatter_spread(stage)
    assert small < 1.0 < 5.0 < large
    _at_frame(scene, monkeypatch, 1.0)
    assert _scatter_spread(stage) == pytest.approx(small), "back at frame 1, the same scatter"


def test_a_frame_change_keeps_the_saved_slider_value(scattered, monkeypatch) -> None:
    """The keys decide the value while there is a frame; the slider in the file stays."""
    scene, ground, _ = scattered
    width = ground.get_param("width1")
    _at_frame(scene, monkeypatch, 6.0)
    attr = scene.get_stage().GetAttributeAtPath(width._param_attr_path)
    assert attr.Get(Usd.TimeCode.Default()) == pytest.approx(1.0)
    assert width.raw_value == pytest.approx(1.0)
    assert chunk.get_keys(width) == [(1.0, 1.0), (11.0, 10.0)]


def test_without_a_timeline_the_sliders_are_cooked(scattered) -> None:
    scene, ground, _ = scattered
    assert ground.get_param("width1").value == pytest.approx(1.0)
    assert _scatter_spread(scene.get_stage()) < 1.0


def test_export_samples_the_chunks_below_a_keyed_one(scattered, tmp_path) -> None:
    scene, _, _ = scattered
    settings = scene.create.stage_settings(scene.get_chunk("sc"), start_frame=1, end_frame=11)
    scene.set_output(settings)
    out = tmp_path / "grown.usda"
    scene.export(str(out))
    exported = Usd.Stage.Open(str(out))
    assert _scatter_spread(exported, 1) < 1.0
    assert _scatter_spread(exported, 11) > 5.0
    assert _scatter_spread(scene.get_stage()) < 1.0, "the network is back on its sliders"


def test_setting_a_keyed_params_value_sets_its_slider(scattered, monkeypatch) -> None:
    """A script setting a keyed param changes its slider; the keys still decide the frame."""
    scene, ground, _ = scattered
    width = ground.get_param("width1")
    _at_frame(scene, monkeypatch, 6.0)
    width.value = 3.0
    assert width.raw_value == pytest.approx(3.0)
    assert width.value == pytest.approx(5.5)
    assert chunk.get_keys(width) == [(1.0, 1.0), (11.0, 10.0)]


class _Field(chunk_widget_api.ChunkParamWidgetBase):
    """A param's field with no UI toolkit: what it shows, and a value typed into it."""

    def __init__(self, param) -> None:
        self.shown = None
        super().__init__(param)
        self.setup_chunk_widget()

    def get_value(self):
        return self.shown

    def set_value(self, value) -> None:
        self.shown = value

    def set_label(self, text) -> None:
        pass

    def set_icon(self, icon) -> None:
        pass

    def set_param_layout(self, layout_flags) -> None:
        pass

    def set_hidden(self, val) -> None:
        pass

    def set_enabled(self, val) -> None:
        pass

    def update_from_state(self) -> None:
        pass


def test_a_keyed_field_shows_the_frame_and_typing_into_it_keys_it(scattered, monkeypatch) -> None:
    scene, ground, _ = scattered
    width = ground.get_param("width1")
    field = _Field(width)
    assert field.shown == pytest.approx(1.0), "no timeline: the slider"
    _at_frame(scene, monkeypatch, 6.0)
    assert field.shown == pytest.approx(5.5), "the field follows the frame"

    field.value_changed(7.0)
    assert chunk.get_keys(width) == [(1.0, 1.0), (6.0, 7.0), (11.0, 10.0)], "keyed at the frame"
    assert width.raw_value == pytest.approx(1.0), "the slider stays"
    assert field.shown == pytest.approx(7.0)
    assert _scatter_spread(scene.get_stage()) > 5.5, "the grid and the scatter below it follow"

    field.value_changed(7.0)
    assert len(chunk.get_keys(width)) == 3, "what it shows already: no key"


def test_an_unkeyed_field_sets_its_slider_at_a_frame(scattered, monkeypatch) -> None:
    scene, _, scatter = scattered
    seed = scatter.get_param("seed")
    field = _Field(seed)
    _at_frame(scene, monkeypatch, 6.0)
    field.value_changed(3)
    assert seed.value == 3
    assert not chunk.get_keys(seed)
