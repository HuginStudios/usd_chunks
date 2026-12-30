"""A Vector made with no name gets no port and no ill-formed attribute path, and a warning.

A port is the attribute inputs:<name>. A Vector with no name ("", the next one "1") made
the paths .inputs: and .inputs:1, which USD rejects: every cook logged "Ill-formed SdfPath"
from the key lookup, and the graph drew ports nothing could be wired to. Snap's
front/back toggles are such Vectors. Its values can't be stored either, so the chunk's
author is told to name it.
"""
from __future__ import annotations

import logging
import sys

import pytest

from usd_chunks import Scene, chunk_registry
from usd_chunks.chunk_stage import get_chunk_prim_path
from usd_chunks.graph import engine

_MODULE = '''
from __future__ import annotations

from usd_chunks import chunk


def main():
    node = chunk.Chunk("Unnamed Vectors")
    node.add_param(chunk.Vector(param=chunk.Slider(), suffixes="XY", length=2))
    node.add_param(chunk.Vector(param=chunk.Slider(), suffixes="UV", length=2))
    node.add_param(chunk.Vector("size", param=chunk.Slider(), suffixes="WH", length=2))
    return node


def execute(node):
    pass


def config():
    return chunk.DefaultConfig(category="Test", description="Two unnamed Vectors and a named one.")
'''


@pytest.fixture
def module(tmp_path):
    path = tmp_path / "unnamed_vectors.py"
    path.write_text(_MODULE, encoding="utf-8")
    yield chunk_registry.ChunkModule(module_name=path.stem, module_file=path)
    sys.modules.pop(path.stem, None)


def test_an_unnamed_vector_has_no_port(module, capfd, caplog) -> None:
    with Scene.new() as scene, caplog.at_level(logging.WARNING, logger="usd_chunks.chunk"):
        node = scene.place(module.load()[0], [], None)
        scene.set(node, W=2.0)
        scene.cook(node)
        prim = scene.get_stage().GetPrimAtPath(get_chunk_prim_path(node))
        ports = [p.attr_path.split(".")[-1] for p in engine.iter_ports(prim, node)]

    assert [p for p in ports if not p.endswith(":chunk")] == ["inputs:size", "outputs:size"]
    assert "Ill-formed SdfPath" not in capfd.readouterr().err
    assert "A Vector (X/Y) was made with no name" in caplog.text
    assert "(W/H)" not in caplog.text
