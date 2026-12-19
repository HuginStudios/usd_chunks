"""FOLD_ROWS: a list whose rows each fold to their header, folded to start with.

A list of many long rows (the steps of an Edit Mesh, each a dozen fields) is a wall of
fields. With FOLD_ROWS each row is a labeled, collapsable group that starts collapsed: one
line per row, opened one at a time.
"""
from __future__ import annotations

from usd_chunks import chunk
from usd_chunks.chunk_flags import ChunkFlags

Flags = ChunkFlags.GroupFlags


def _rows(flags):
    rows = chunk.ListGroup("rows", "Rows", flags=flags)
    rows.add_param(chunk.Slider("value", default_value=0.0))
    rows.size = 2
    return rows


def test_rows_of_a_fold_rows_list_have_a_header_and_start_folded() -> None:
    rows = _rows(Flags.LABELED | Flags.LIST | Flags.FOLD_ROWS)
    for i, row in enumerate(rows.proxy_params):
        assert Flags.LABELED in row.flags and Flags.COLLAPSABLE in row.flags
        assert row.has_state(ChunkFlags.State.COLLAPSED)
        assert row.get_label() == str(i)        # its number until the chunk names it
    rows.size = 3                                # a row added later folds too
    assert rows.proxy_params[2].has_state(ChunkFlags.State.COLLAPSED)
    rows.proxy_params[1].label = "1  Extrude"
    assert rows.proxy_params[1].get_label() == "1  Extrude"


def test_rows_of_a_plain_list_stay_open_and_unlabeled() -> None:
    rows = _rows(Flags.LABELED | Flags.LIST)
    for row in rows.proxy_params:
        assert row.flags == Flags.NONE
        assert not row.has_state(ChunkFlags.State.COLLAPSED)
