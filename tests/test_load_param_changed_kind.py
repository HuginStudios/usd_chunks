"""A saved value for a param that is now a list or a group does not stop the open.

A chunk can turn a param into a list in a later version: Physics Author's Parts was one text
box, a line per kind of part, and is now a list, a row per part, under the same name. A
network saved with the text box holds `inputs:Mass:parts` as a string. Opened with the new
chunk, that name finds the list, which has no attribute to connect a value to, and the
AttributeError stopped the whole open: every chunk in the file was lost, not only the one.
"""
from __future__ import annotations

import logging

from chunk_stubs import register_stub_module
from pxr import Sdf

from usd_chunks import Scene, chunk
from usd_chunks.chunk_stage import get_chunk_prim_path


def _module():
    def main():
        c = chunk.Chunk("Changed Kind")
        settings = chunk.Group("settings", "Settings")
        rows = chunk.ListGroup("rows", "Rows")
        rows.add_param(chunk.Slider("value", "Value", default_value=0.0))
        settings.add_params([rows, chunk.Slider("scale", "Scale", default_value=1.0)])
        c.add_param(settings)
        return c

    return register_stub_module(main=main)


def test_a_saved_value_for_what_is_now_a_list_is_skipped_and_said(tmp_path, caplog) -> None:
    path = tmp_path / "net.usda"
    with Scene.new() as scene:
        (node,) = _module().load()
        scene.add_chunk(node)
        scene.set(node, scale=2.0)
        prim_path = get_chunk_prim_path(node)
        scene.save(str(path))

    # What the older chunk saved: text, where the list is now.
    layer = Sdf.Layer.FindOrOpen(str(path))
    spec = layer.GetPrimAtPath(prim_path)
    Sdf.AttributeSpec(spec, "inputs:settings:rows", Sdf.ValueTypeNames.String).default = "compressor 8 kg"
    layer.Save()

    with caplog.at_level(logging.WARNING), Scene.open(str(path)) as scene:
        (node,) = [c for c in scene.get_chunks() if get_chunk_prim_path(c) == prim_path]
        assert node.get_param("scale").value == 2.0, "the chunk's other values still load"
        assert node.get_param("rows").size == 0
    assert any("settings:rows" in r.getMessage() and "list" in r.getMessage() for r in caplog.records)
