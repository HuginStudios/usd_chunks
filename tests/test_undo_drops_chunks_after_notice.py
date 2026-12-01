"""An undo lets the chunk system react once the change is in, not while USD hands it round.

Blender crashed: Ctrl+G, Tab into the group, Ctrl+Z, then Ctrl+Z in the 3D view. Undoing
the group takes its chunk prims out and puts the grouped chunks' prims back, and the chunk
system answered inside the stage's ObjectsChanged notice: it deleted the chunks that left,
loaded the ones that came back and cooked them. Each of those edits the layers; with a
second stage on the same layers (Blender has one) USD saw the edits out of order --
"Concurrent changes to layer(s)" -- loaded chunks twice, and Pcp crashed. A listener that
raised in there also left the history on the old step, so the next undo replayed from the
wrong place.

Run in a subprocess: on the bug, the process segfaults rather than failing an assert.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

from pxr import Sdf, Tf, Usd

from usd_chunks import chunk_undo

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = textwrap.dedent("""
    import sys
    from pxr import Tf, Usd
    from usd_chunks import Scene, chunk_stage, chunk_undo
    from usd_chunks.graph import engine as chunk_graph

    with Scene.new() as scene:
        stage = scene.get_stage()
        a = scene.create.mesh(mesh_type="cube", name="A")
        b = scene.create.transform(a, name="B")
        c = scene.create.transform(b, name="C")
        scene.create.transform(c, name="D")
        # A second stage on the same layers, as Blender keeps one.
        other = Usd.Stage.Open(stage.GetRootLayer(), stage.GetSessionLayer())
        other.Traverse()
        undo = chunk_undo.UndoStack(stage)
        context = chunk_graph.default_context(stage)
        chunks = {chunk_stage.get_chunk_prim_path(ch): ch for ch in scene.get_chunks()}
        prims, _, _ = chunk_graph.read_graph(stage, context, chunks)
        positions = {p: chunk_graph.node_position(prim) for p, prim in prims.items()}
        before = sorted(ch.name for ch in scene.get_chunks())
        undo.note_input()
        chunk_graph.group_into_chunkgroup(stage, scene, chunks, prims, positions, set(prims),
                                          to_usd=lambda x, y: (x, y))
        grouped = sorted(ch.name for ch in scene.get_chunks())
        for action, want in (("undo", before), ("redo", grouped), ("undo", before)):
            undo.note_input()
            mark = Tf.Error.Mark()
            getattr(undo, action)()
            errors = [e.commentary for e in mark.GetErrors()]
            assert not [e for e in errors if "Concurrent" in e], errors
            names = sorted(ch.name for ch in scene.get_chunks())
            assert names == want, (action, names, want)
    print("OK")
""")


def test_undoing_a_group_with_a_second_stage_open_neither_crashes_nor_doubles_chunks(tmp_path):
    env = dict(os.environ, USD_CHUNK_DIRS=os.path.join(REPO, "chunks"),
               PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    run = subprocess.run([sys.executable, "-c", SCRIPT], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=300)
    tail = (run.stdout + run.stderr)[-3000:]
    assert run.returncode == 0, tail
    assert "OK" in run.stdout, tail


def _def_chunk(layer, path, size):
    spec = Sdf.CreatePrimInLayer(layer, path)
    spec.specifier, spec.typeName = Sdf.SpecifierDef, "Chunk"
    Sdf.AttributeSpec(spec, "inputs:size", Sdf.ValueTypeNames.Double).default = size


def test_a_restore_a_listener_complains_about_still_moves_the_history():
    stage = Usd.Stage.CreateInMemory()
    root = stage.GetRootLayer()
    _def_chunk(root, "/chunks/G", 1.0)
    history = chunk_undo.History(stage)
    history.listen()
    try:
        start = history.key()
        root.GetAttributeAtPath("/chunks/G.inputs:size").default = 5.0
        edited = history.key()

        def complain(_notice, _sender):
            raise RuntimeError("a chunk failed to cook as it reloaded")

        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, complain, stage)
        try:
            assert history.move_to(start)
        finally:
            listener.Revoke()

        assert root.GetAttributeAtPath("/chunks/G.inputs:size").default == 1.0
        assert history.key() == start, "the layers are at the start; so is the history"
        assert history.move_to(edited)
        assert root.GetAttributeAtPath("/chunks/G.inputs:size").default == 5.0
    finally:
        history.close()


def test_redo_after_a_failed_listener_does_not_replay_from_the_wrong_step():
    """The step after the one restored is reachable: the history did not stay behind."""
    stage = Usd.Stage.CreateInMemory()
    root = stage.GetRootLayer()
    _def_chunk(root, "/chunks/G", 1.0)
    history = chunk_undo.History(stage)
    history.listen()
    try:
        start = history.key()
        for size in (2.0, 3.0):
            root.GetAttributeAtPath("/chunks/G.inputs:size").default = size
        last = history.key()
        def fail(_notice, _sender):
            raise RuntimeError("cook failed")

        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, fail, stage)
        try:
            history.move_to(start)
        finally:
            listener.Revoke()
        assert history.move_to(last)
        assert root.GetAttributeAtPath("/chunks/G.inputs:size").default == 3.0
    finally:
        history.close()
