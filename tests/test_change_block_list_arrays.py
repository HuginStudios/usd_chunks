"""Rows filled in a change block are written to USD once per field, with every row in.

Each row field set writes its field's whole array, so filling N rows field by field wrote N
arrays per field. Inside a change block the write waits for the block's end: a Wedge's rows,
set by a script, were most of a furniture generator's build.
"""

from __future__ import annotations

import pytest

from usd_chunks import Scene, chunk


def _arrays(scene, wedge) -> dict:
    """The Wedge's row arrays on its chunk prim, by field name."""
    prim = next(p for p in scene.get_stage().TraverseAll()
                if p.GetName() == wedge.name and str(p.GetPath()).startswith("/chunks/"))
    return {a.GetName().rsplit(":", 1)[-1]: list(a.Get()) for a in prim.GetAttributes()
            if a.GetName().endswith((":r_name", ":r_min"))}


def _fill(table, rows) -> None:
    table.size = len(rows)
    for i, (name, low) in enumerate(rows):
        table.get_indexed_param("r_name", i).value = name
        table.get_indexed_param("r_min", i).value = low


def test_rows_filled_in_a_block_are_all_written():
    with Scene() as scene:
        wedge = scene.create.wedge(name="Variation")
        rows = [("width", 0.4), ("depth", 0.5), ("height", 0.8)]
        with chunk.change_block():
            _fill(wedge.get_param("range_rows"), rows)
        arrays = _arrays(scene, wedge)
        assert arrays["r_name"] == [n for n, _ in rows]
        assert arrays["r_min"] == pytest.approx([low for _, low in rows])  # a float[] array


def test_rows_removed_in_the_same_block_are_left_out():
    """The array is read when the block ends, not from the row that asked for the write."""
    with Scene() as scene:
        wedge = scene.create.wedge(name="Variation")
        table = wedge.get_param("range_rows")
        with chunk.change_block():
            _fill(table, [("width", 0.4), ("depth", 0.5), ("height", 0.8)])
            table.size = 2
        assert _arrays(scene, wedge)["r_name"] == ["width", "depth"]


def test_a_row_set_outside_a_block_is_written_straight_away():
    with Scene() as scene:
        wedge = scene.create.wedge(name="Variation")
        _fill(wedge.get_param("range_rows"), [("width", 0.4)])
        assert _arrays(scene, wedge)["r_name"] == ["width"]
