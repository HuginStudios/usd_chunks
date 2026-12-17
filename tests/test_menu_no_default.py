"""A Menu declared without a default_value starts at its first item, without a warning.

Light and Prim declare their type menus with menu_items only. Their default was then "", which
is not an item, so every new Light or Prim logged "light_type: '' is not one of [...]; using
'DiskLight'" while doing exactly what was meant. A value that names no item still warns.
"""
from __future__ import annotations

import logging

from usd_chunks import Scene, chunk


def test_a_new_light_starts_at_its_first_type_without_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="usd_chunks"), Scene.new() as scene:
        light = scene.create.light()
        prim = scene.create.prim()

        assert light.get_param("light_type").value == "DiskLight"
        assert prim.get_param("prim_type").value == "Xform"
    assert "is not one of" not in caplog.text, caplog.text


def test_a_value_that_names_no_item_still_warns(caplog):
    menu = chunk.Menu("kind", "Kind", menu_items=["A", "B"])
    with caplog.at_level(logging.WARNING, logger="usd_chunks"):
        menu.value = "C"

    assert menu.value == "A"
    assert "'C' is not one of" in caplog.text
