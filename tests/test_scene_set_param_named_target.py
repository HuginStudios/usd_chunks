"""scene.set(chunk, target=...) sets a chunk's param named `target`.

Scene.set took the chunk as a parameter named `target`, so for the eight chunks with a
param of that name (Emit, Attach, Frame Camera, Snap To Surface, ...) `set(c, target="/b")`
raised "got multiple values for argument 'target'". create.emit(target=...) worked; only
a later set failed: the browser editor's Script window and the MCP set tool hit it.
"""

from __future__ import annotations

from usd_chunks import Scene


def test_set_reaches_a_param_named_target() -> None:
    with Scene() as scene:
        snap = scene.create.snap_to_surface(target="/a")
        scene.set(snap, target="/b")
        assert snap.get_param("target").value == "/b"
