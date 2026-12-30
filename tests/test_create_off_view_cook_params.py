"""A chunk made outside the active view takes, at create, the params its cook builds.

A Light builds its schema inputs (intensity, color, ...) in its cook. Made below the network's
output it cooks at once and `scene.create.light(intensity=...)` worked; made on a branch the
output doesn't show, it was blocked and never cooked, so the same call raised "Light has no
param 'intensity'; its params are: primpath_location, light_type". An agent building a room
with an output already set met this on every light.
"""
from __future__ import annotations

import pytest

from usd_chunks import Scene


def _off_view(scene):
    settings = scene.create.stage_settings(up_axis="Z")
    scene.set_output(scene.create.usd_cube(settings))
    return settings


def test_a_light_off_the_view_takes_its_intensity_at_create() -> None:
    with Scene.new() as scene:
        settings = _off_view(scene)
        light = scene.create.light(settings, light_type="DomeLight", intensity=0.5, name="NightDome")
        assert light.get_param("intensity").value == 0.5


def test_a_param_it_does_not_have_still_raises() -> None:
    with Scene.new() as scene:
        settings = _off_view(scene)
        with pytest.raises(KeyError, match="no param 'no_such_param'"):
            scene.create.light(settings, light_type="DomeLight", no_such_param=1.0)
