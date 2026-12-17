"""A group inside a list row: each row's values in it save and open again.

A list's rows hold proxies of the list's params. A group among them was copied into every
row, but the params inside it saved under the template's name, so every row wrote the
same attribute and a reopened network read one value for all rows (or none).
"""
from __future__ import annotations

import pytest

from usd_chunks import chunk, chunk_undo
from usd_chunks.chunk_script import Scene

from chunk_stubs import register_stub_module


def _main():
    c = chunk.Chunk("rowgroups")
    rows = chunk.ListGroup("rows")
    rows.add_param(chunk.Slider("plain", default_value=0.0))
    rules = chunk.Group("rules", "Rules")
    rules.add_param(chunk.Slider("inner", default_value=0.0))
    rows.add_param(rules)
    c.add_param(rows)
    return c


def _row(c, name, i):
    return c.get_param("rows").get_indexed_param(name, i)


def _inner(c, i):
    return _row(c, "rules", i).get_param("inner")


def test_each_row_keeps_its_own_value_in_a_group(tmp_path) -> None:
    path = tmp_path / "net.usda"
    with Scene() as scene:
        module = register_stub_module(main=_main)
        (c,) = module.load()
        scene.add_chunk(c)
        c.get_param("rows").size = 3
        for i, v in enumerate((1.0, 2.0, 3.0)):
            _row(c, "plain", i).value = v * 10
            _inner(c, i).value = v
        assert [_inner(c, i).value for i in range(3)] == [1.0, 2.0, 3.0]
        scene.save(str(path))

    with Scene.open(str(path)) as scene:
        (c,) = [x for x in scene.get_chunks() if x.get_param("rows") is not None]
        assert c.get_param("rows").size == 3
        assert [_row(c, "plain", i).value for i in range(3)] == [10.0, 20.0, 30.0]
        assert [_inner(c, i).value for i in range(3)] == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("field", ["plain", "rules.inner"])
def test_undo_puts_a_row_value_back(field) -> None:
    """Undo writes the chunk prim's array back; the row has to follow, as a plain param does.
    Reported in usdview: Edit > Undo left a Scatter Points prototype row's Scale as edited."""
    with Scene() as scene:
        module = register_stub_module(main=_main)
        (c,) = module.load()
        scene.add_chunk(c)
        rows = c.get_param("rows")
        rows.size = 2

        def row(i):
            return _inner(c, i) if field == "rules.inner" else _row(c, "plain", i)

        row(0).value, row(1).value = 1.0, 2.0
        history = chunk_undo.History(scene.get_stage())
        history.listen()
        try:
            start = history.key()
            row(1).value = 9.0
            edited = history.key()
            assert edited != start

            assert history.move_to(start)
            assert [row(0).value, row(1).value] == [1.0, 2.0]
            assert history.move_to(edited)
            assert [row(0).value, row(1).value] == [1.0, 9.0]
        finally:
            history.close()


@pytest.mark.parametrize("before", [0, 2])
def test_undo_takes_an_added_row_away_and_redo_brings_it_back(before) -> None:
    """Undo of a new row (a click in Edit Instances, a Prototypes row added) put the arrays
    back, but the list kept the row: the edit stayed, holding the template's defaults."""
    with Scene() as scene:
        module = register_stub_module(main=_main)
        (c,) = module.load()
        scene.add_chunk(c)
        rows = c.get_param("rows")
        rows.size = before
        for i in range(before):
            _row(c, "plain", i).value = float(i + 1)
        history = chunk_undo.History(scene.get_stage())
        history.listen()
        try:
            start = history.key()
            with chunk.change_block():
                rows.size = before + 1
                _row(c, "plain", before).value = 7.0
            added = history.key()
            assert added != start

            assert history.move_to(start)
            assert rows.size == before
            assert [_row(c, "plain", i).value for i in range(before)] == [float(i + 1) for i in range(before)]
            assert history.move_to(added)
            assert rows.size == before + 1
            assert _row(c, "plain", before).value == 7.0
        finally:
            history.close()


@pytest.mark.parametrize("how", ["remove_index", "size"])
def test_a_row_taken_away_stays_away_after_a_save(tmp_path, how) -> None:
    """Taking a row away wrote nothing: the arrays kept it, and it came back on reopen."""
    path = tmp_path / "net.usda"
    with Scene() as scene:
        module = register_stub_module(main=_main)
        (c,) = module.load()
        scene.add_chunk(c)
        rows = c.get_param("rows")
        rows.size = 3
        for i in range(3):
            _row(c, "plain", i).value = float(i + 1)
        if how == "remove_index":
            rows.remove_index(1)  # the Params panel's delete button
        else:
            rows.size = 2
        kept = [_row(c, "plain", i).value for i in range(2)]
        scene.save(str(path))

    with Scene.open(str(path)) as scene:
        (c,) = [x for x in scene.get_chunks() if x.get_param("rows") is not None]
        assert c.get_param("rows").size == 2
        assert [_row(c, "plain", i).value for i in range(2)] == kept
