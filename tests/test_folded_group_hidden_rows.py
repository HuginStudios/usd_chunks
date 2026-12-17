"""A hidden param in a folded group stays hidden when the group is first opened.

A folded group builds its rows only when it is first opened (ContainerWidget's
defer_collapsed_children), and then its panel is on screen. Qt reports a row made under a
widget on screen as hidden until its layout shows it, so the row skipped its own hide and
the layout then showed it: every hidden param in the group showed. Seen with a menu that
hides the boxes its choice does not read (Scatter Points' Proxy hides Proxy Share while it
is Off, in a group that starts folded).
"""
from __future__ import annotations

import pytest
from pxr import Usd

from usd_chunks import chunk, chunk_registry, chunk_stage
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.frontends.qt.widgets import ChunkWidget, ContainerWidget, LabeledWidget

HIDDEN = chunk.ChunkFlags.State.HIDDEN
COLLAPSED = chunk.ChunkFlags.State.COLLAPSED
FOLDS = chunk.ChunkFlags.GroupFlags.COLLAPSABLE | chunk.ChunkFlags.GroupFlags.LABELED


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


def _sync_mode(node):
    """Show only the amount the mode reads, as Poly Reduce and Scatter Points do."""
    mode = node.get_param("mode").value
    for name, wanted in (("keep_percent", "Percent"), ("target_count", "Count")):
        param = node.get_param(name)
        if mode == wanted:
            param.unset_state(HIDDEN)
        else:
            param.set_state(HIDDEN)


def _mode_changed(owner, notice, sender):
    _sync_mode(owner.get_chunk() or owner)


def _build(scene):
    """A chunk with a folded group holding a menu, the two amounts it picks between, a param
    of each common kind hidden on its own, and a hidden group."""
    node = chunk.Chunk("reduce")
    folded = chunk.Group("folded", "Folded", flags=FOLDS)
    folded.add_param(chunk.Menu("mode", "Mode", menu_items=["Percent", "Count"], default_value="Percent"))
    folded.add_param(chunk.Slider("keep_percent", "Keep %", default_value=25.0))
    folded.add_param(chunk.Slider("target_count", "Target", default_value=5000, is_int=True))
    hidden_alone = [
        chunk.LineEdit("path", "Path", flags=chunk.ChunkFlags.ParamFlags.LABELED),
        chunk.Checkbox("check", "Check", default_value=False),
        chunk.Label("note", "note", default_value="note"),
        chunk.Group("inner", "Inner", flags=FOLDS),
    ]
    hidden_alone[-1].add_param(chunk.Slider("inside", "Inside", default_value=1.0))
    folded.add_params(hidden_alone)
    for param in hidden_alone:
        param.set_state(HIDDEN)
    folded.set_state(COLLAPSED)
    node.add_param(folded)
    node.add_callback(_mode_changed, sender=folded.get_param("mode"))
    _sync_mode(node)
    scene.add_chunk(node)
    return node


def _open_panel(qapp, node):
    """The chunk's panel on screen, and its folded group."""
    panel = ChunkWidget(node)
    panel.resize(400, 600)
    panel.show()
    qapp.processEvents()
    box = next(b for b in panel.findChildren(ContainerWidget) if b.group.name == "folded")
    assert not box._children_built, "the group builds its rows when it is first opened"
    return panel, box


def _unfold(qapp, box):
    box.minimize_button.setChecked(True)  # what clicking its header does
    qapp.processEvents()


def _shown(box):
    """The names of the params whose rows show in the group, directly in it."""
    return {row._model.name for row in box.findChildren(LabeledWidget)
            if row.parentWidget() is box.content and row.isVisible()}


def test_hidden_params_stay_hidden_when_a_folded_group_opens(scene, qapp):
    node = _build(scene)
    panel, box = _open_panel(qapp, node)
    try:
        _unfold(qapp, box)
        assert _shown(box) == {"mode", "keep_percent"}
    finally:
        panel.close()
        panel.deleteLater()


def test_a_choice_made_while_folded_shows_when_it_opens(scene, qapp):
    node = _build(scene)
    panel, box = _open_panel(qapp, node)
    try:
        node.get_param("mode").value = "Count"
        _unfold(qapp, box)
        assert _shown(box) == {"mode", "target_count"}
    finally:
        panel.close()
        panel.deleteLater()


def test_rows_hidden_at_opening_show_and_hide_again(scene, qapp):
    """Hiding the rows at opening must not keep them hidden for good."""
    node = _build(scene)
    panel, box = _open_panel(qapp, node)
    try:
        _unfold(qapp, box)
        node.get_param("mode").value = "Count"
        for name in ("path", "check", "note", "inner"):
            node.get_param(name).unset_state(HIDDEN)
        qapp.processEvents()
        assert _shown(box) == {"mode", "target_count", "path", "check", "note", "inner"}
        path_row = next(row for row in box.findChildren(LabeledWidget) if row._model.name == "path")
        assert path_row.widget.isVisible(), "a row shows its label but not its box"

        node.get_param("mode").value = "Percent"
        node.get_param("path").set_state(HIDDEN)
        qapp.processEvents()
        assert _shown(box) == {"mode", "keep_percent", "check", "note", "inner"}
    finally:
        panel.close()
        panel.deleteLater()
