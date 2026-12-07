"""A text field hidden when its panel was built shows again with its row.

A list whose rows carry a text field the chunk hides until a switch is on (Scatter Points'
Rules Per Row: Fields, Keep Away From, Stay Near) showed only the field's label once the
switch went on: the box to type in stayed hidden in every row that existed when the panel
was built. A LineEdit applies its hidden state to itself when it is built, and the row's
state notice reached the row, not the field.
"""
from __future__ import annotations

import pytest
from pxr import Usd

from usd_chunks import chunk, chunk_registry, chunk_stage
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.frontends.qt.widgets import ChunkParamWidgetBase, ChunkWidget, LabeledWidget

HIDDEN = chunk.ChunkFlags.State.HIDDEN


class _Scene(SceneSender):
    def __init__(self, stage):
        super().__init__()
        self._stage = stage

    def get_stage(self):
        return self._stage

    def get_selected_prims(self):
        return []


@pytest.fixture()
def scene(qapp):
    stage = Usd.Stage.CreateInMemory()
    scene = _Scene(stage)
    chunk_registry.ChunkRegistry().initialize(scene, "pytest")
    chunk_registry.ChunkLayerManager().initialize(stage)
    chunk_stage.initialize(stage, scene)
    return scene


def _rows_of(built, name):
    """(row, field) for every shown param called *name* in *built*."""
    return [(row, row.widget) for row in built.findChildren(LabeledWidget)
            if isinstance(row.widget, ChunkParamWidgetBase) and row.widget.param.name == name]


@pytest.mark.parametrize("hide_first", [True, False], ids=["hidden-then-rows", "rows-then-hidden"])
@pytest.mark.parametrize("rows", [1, 3])
def test_a_list_field_hidden_at_build_shows_with_its_row(scene, qapp, rows, hide_first):
    node = chunk.Chunk("dst")
    table = chunk.ListGroup("table", "Table", flags=chunk.ChunkFlags.GroupFlags.LIST)
    table.add_param(chunk.LineEdit("where", "Where", flags=chunk.ChunkFlags.ParamFlags.LABELED))
    table.add_param(chunk.Slider("amount", "Amount", flags=chunk.ChunkFlags.ParamFlags.LABELED))
    if hide_first:
        table.get_param("where").set_state(HIDDEN)
        table.get_param("amount").set_state(HIDDEN)
    table.size = rows
    node.add_param(table)
    if not hide_first:
        # As a chunk's main() does: the rows exist, then the switch's default hides them.
        table.get_param("where").set_state(HIDDEN)
        table.get_param("amount").set_state(HIDDEN)
    scene.add_chunk(node)

    built = ChunkWidget(node)
    built.show()
    qapp.processEvents()
    fields = _rows_of(built, "where")
    assert len(fields) == rows
    assert not any(row.isVisibleTo(built) for row, _f in fields)

    # Shown the way a chunk's own switch shows it: on the list's template param.
    table.get_param("where").unset_state(HIDDEN)
    table.get_param("amount").unset_state(HIDDEN)
    qapp.processEvents()
    assert all(row.isVisibleTo(built) for row, _f in fields), "the row came back"
    assert all(field.isVisibleTo(built) for _r, field in fields), "a row shows its label but not its box"
    assert all(row.isVisibleTo(built) and field.isVisibleTo(built) for row, field in _rows_of(built, "amount"))

    table.get_param("where").set_state(HIDDEN)
    qapp.processEvents()
    assert not any(row.isVisibleTo(built) for row, _f in _rows_of(built, "where"))
    built.close()
