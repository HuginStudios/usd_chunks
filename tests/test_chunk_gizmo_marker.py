"""A manipulator drawn as a shape (`marker`): a target the chunk authors, visible and
clickable while its chunk is selected, as a one-number handle is.

A locator a chunk authors as a target is drawn by nothing in the scene: without a marker it
could only be found by selecting a prim no one can see.
"""
from __future__ import annotations

import pytest
from chunk_stubs import register_stub_module

from usd_chunks import Scene, chunk
from usd_chunks.gizmo import runtime as chunk_gizmo


def test_a_manipulator_takes_a_marker() -> None:
    gizmo = chunk.Gizmo("target", type="translate", driver="target", marker="cube")
    assert gizmo.marker == "cube"


@pytest.mark.parametrize("kwargs, message", [
    (dict(type="cube", marker="cube"), "marker is for a manipulator"),
    (dict(type="translate", marker="pyramid"), "unknown marker"),
])
def test_a_bad_marker_fails_at_load(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        chunk.Gizmo("target", driver="target", **kwargs)


def _main():
    c = chunk.Chunk("Reach")
    c.add_param(chunk.LineEdit("primpath_location", "Location", default_value="/World/robot"))
    c.add_param(chunk.Vector("target", "Target", param=chunk.Slider(), length=3, default_value=(0.0, 0.0, 0.0)))
    return c


def _gizmos(node):
    return [chunk.Gizmo("target", type="translate", driver="target", marker="cube",
                        anchor="/World/robot/ik_target")]


def _execute(node):
    node.get_stage().DefinePrim("/World/robot/ik_target", "Xform")


def test_the_marker_is_recorded_and_read_back() -> None:
    """A host reads it off the chunk prim's record, as it reads the type."""
    with Scene() as scene:
        module = register_stub_module(main=_main, gizmos=_gizmos, execute=_execute)
        (c,) = module.load()
        scene.add_chunk(c)
        c._cook()

        stage = scene.get_stage()
        prim = chunk_gizmo._chunk_prim(stage, c)
        (desc,) = [d for d in chunk_gizmo.resolve_gizmos(prim) if d.name == "target"]
        assert desc.type == "translate"
        assert desc.marker == "cube"
