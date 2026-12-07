"""A group that was removed is gone from name lookups too, so a rebuilt group's params are found.

A chunk that rebuilds a group when it cooks (mtlx_shader, building its definition's
inputs) left the old group's params in the name lookup chain: get_param("base_color") and
scene.set() found the old param first, an orphan no cook reads, and the value set went
nowhere: a script "set" a colour that never changed.
"""

from __future__ import annotations

import pytest
from pxr import Gf

from usd_chunks import Scene, chunk, shader_defs


def _group_with(name: str, param_name: str, value: float):
    group = chunk.Group(name)
    slider = chunk.Slider(param_name)
    slider.value = value
    group.add_param(slider)
    return group, slider


def test_a_rebuilt_group_is_found_by_name_not_the_one_it_replaced():
    root = chunk.Group("root")
    old_group, old = _group_with("Base", "base_color", 0.8)
    root.add_param(old_group)
    assert root.get_param("base_color") is old

    root.remove_param_or_group(old_group)
    assert root.get_param("base_color") is None, "removed with its group"

    new_group, new = _group_with("Base", "base_color", 0.5)
    root.add_param(new_group)
    assert root.get_param("base_color") is new
    assert root.get_param("Base.base_color") is new


def test_a_nested_group_removed_from_its_parent_is_gone_from_the_grandparent_too():
    root = chunk.Group("root")
    outer = chunk.Group("outer")
    inner, leaf = _group_with("inner", "leaf", 1.0)
    outer.add_param(inner)
    root.add_param(outer)
    assert root.get_param("leaf") is leaf
    outer.remove_param_or_group(inner)
    assert root.get_param("leaf") is None


def test_clear_drops_the_nested_params_as_well():
    root = chunk.Group("root")
    group, _ = _group_with("Base", "base_color", 0.8)
    root.add_param(group)
    root.children.clear()
    assert root.get_param("base_color") is None


@pytest.mark.skipif(
    "mtlx" not in shader_defs.available_source_types(),
    reason="this USD has no MaterialX shader definitions (no usdMtlx plugin)",
)
def test_setting_a_materialx_shaders_colour_reaches_the_shader():
    with Scene.new() as scene:
        ball = scene.create.sphere(name="ball")
        shader = scene.create.mtlx_shader(ball)
        scene.set_output(shader)
        surface = "ND_standard_surface_surfaceshader"
        scene.set(shader, nodedef=surface)
        # Switching the definition away and back rebuilds the lofted page groups.
        scene.set(shader, nodedef="ND_UsdPreviewSurface_surfaceshader")
        scene.set(shader, nodedef=surface)
        scene.set(shader, base_color=(0.0, 1.0, 0.0))
        assert tuple(shader.get_param("base_color").value) == pytest.approx((0.0, 1.0, 0.0))
        values = [
            prim.GetAttribute("inputs:base_color").Get()
            for prim in scene.get_stage().Traverse()
            if prim.GetAttribute("inputs:base_color")
        ]
        assert values and all(Gf.IsClose(Gf.Vec3f(v), Gf.Vec3f(0, 1, 0), 1e-6) for v in values)
