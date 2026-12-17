"""An edit made after undoing a param back to its default is saved, and is an undo step.

Found in the browser editor: change a param, Ctrl+Z, change it again. The view followed, but
the network file kept no value for it, so the edit was gone after a save and reopen, and Ctrl+Z
skipped it (and every later edit of that param) to go further back.

The first change makes the param's attribute on the chunk prim and binds the param to it. The
undo puts the prim back as it was, without that attribute, but the param stayed bound to it:
ChunkStageSync._sync_param_input took the binding to mean "already written", and data_changed
wrote to an attribute that was no longer there, which does nothing.
"""
from __future__ import annotations

import logging

from usd_chunks import chunk_cook, chunk_undo
from usd_chunks.chunk_script import Scene


def test_an_edit_after_an_undo_is_saved_and_undoable(tmp_path):
    logging.disable(logging.WARNING)
    try:
        with Scene.new() as scene:
            cube = scene.create.cube(prim_path="/geo/box", width=1.0)
            chunk_cook.pull_all()
            undo = chunk_undo.UndoStack(scene.get_stage())
            width = cube.get_param("width")

            def edit(value):
                undo.note_input()
                width.value = value
                chunk_cook.pull_all()

            edit(2.0)
            assert undo.undo()
            assert width.value == 1.0
            edit(3.0)
            edit(4.0)

            path = tmp_path / "network.usda"
            scene.save(str(path))
            assert "float inputs:cube:width = 4" in path.read_text(), "the edit is in the file"

            assert undo.undo()
            assert width.value == 3.0, "Ctrl+Z goes back one edit, not to before all of them"
            undo.close()
    finally:
        logging.disable(logging.NOTSET)


def test_a_vector_edit_after_an_undo_is_saved_and_undoable(tmp_path):
    """The same for a vector param (Transform's aim point), which binds through its own sync."""
    logging.disable(logging.WARNING)
    try:
        with Scene.new() as scene:
            cube = scene.create.cube(prim_path="/geo/box")
            xform = scene.create.transform(cube, primpath_location=cube.get_param("prim_path"))
            chunk_cook.pull_all()
            undo = chunk_undo.UndoStack(scene.get_stage())
            aim = xform.get_param("aim_point")

            def edit(value):
                undo.note_input()
                aim.value = value
                chunk_cook.pull_all()

            edit((1.0, 0.0, 0.0))
            assert undo.undo()
            edit((2.0, 0.0, 0.0))
            edit((3.0, 0.0, 0.0))

            path = tmp_path / "network.usda"
            scene.save(str(path))
            assert "float3 inputs:aim_grp:aim_point = (3, 0, 0)" in path.read_text()

            assert undo.undo()
            assert tuple(aim.value) == (2.0, 0.0, 0.0)
            undo.close()
    finally:
        logging.disable(logging.NOTSET)
