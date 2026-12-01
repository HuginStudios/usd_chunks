"""A colour in a list row is saved with the file.

List rows are saved as one array per field, typed from the rows' values. The type map
knew bool, int, float and str, and a colour row holds an (r, g, b) tuple, so the field
was never written: a Wedge's Colour row lost its Min and Max Colour on save, and
`usdchunks sweep` then sampled the whole colour cube -- a floor meant to run from dark
asphalt to sand came out sky blue and lime green.
"""
from __future__ import annotations

import pytest

from usd_chunks import Scene

LOW, HIGH = (0.03, 0.03, 0.03), (0.5, 0.45, 0.42)


def _rows(wedge):
    rows = wedge.get_param("range_rows")
    return [{name: rows.get_indexed_param(rows.get_param(name), i).value
             for name in ("r_name", "r_kind", "r_col_min", "r_col_max")} for i in range(rows.size)]


def test_a_wedge_colour_row_keeps_its_bounds_through_a_save(tmp_path):
    path = tmp_path / "net.usda"
    with Scene.new(path=str(path)) as scene:
        scene.add("wedge", range_rows=[
            {"r_name": "height", "r_kind": "Number", "r_min": 1.0, "r_max": 9.0},
            {"r_name": "floor", "r_kind": "Colour", "r_col_min": LOW, "r_col_max": HIGH},
        ])
        scene.save()

    with Scene.open(str(path)) as scene:
        wedge = next(c for c in scene.get_chunks() if c.get_config().module == "wedge")
        floor = next(r for r in _rows(wedge) if r["r_name"] == "floor")
        assert floor["r_kind"] == "Colour"
        assert tuple(floor["r_col_min"]) == pytest.approx(LOW)
        assert tuple(floor["r_col_max"]) == pytest.approx(HIGH)
        height = next(r for r in _rows(wedge) if r["r_name"] == "height")
        assert tuple(height["r_col_max"]) == pytest.approx((1.0, 1.0, 1.0)), "the default, for a number row"
