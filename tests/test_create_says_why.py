"""Creating a chunk whose module can't load says why, instead of creating nothing in silence.

A module that fails to import (a library this Python lacks, a syntax error) is still listed in
the create menu: its config() is read without importing it. Picking it made no node, and
create_from_entry returned no error either, so a frontend showed nothing at all. The log
said only "Could not load module None": the name was read after it had been cleared.
"""
from __future__ import annotations

import contextlib
import logging
import sys

import pytest

from usd_chunks import chunk_registry
from usd_chunks.graph import engine as chunk_graph

_MODULE = '''
import not_a_real_package_for_this_test

from usd_chunks import chunk


def main():
    return chunk.Chunk("Needs A Library")


def config():
    return chunk.DefaultConfig(category="Test", description="Needs a library this Python lacks.")
'''


class _Scene:
    """Only what create_from_entry calls; adding a chunk would be the bug."""

    @contextlib.contextmanager
    def creating_in(self, nest):
        yield

    def add_chunk(self, chunk):
        raise AssertionError("nothing loaded, so nothing should be added")

    def get_chunks(self):
        return []


@pytest.fixture
def entry(tmp_path):
    path = tmp_path / "needs_a_library.py"
    path.write_text(_MODULE, encoding="utf-8")
    module = chunk_registry.ChunkModule(module_name=path.stem, module_file=path)
    yield chunk_registry.MenuEntry(module=module, namespace=("Test", "Needs A Library"))
    sys.modules.pop(path.stem, None)


def test_a_module_that_cannot_load_gives_its_reason(entry, caplog):
    with caplog.at_level(logging.WARNING, logger="usd_chunks"):
        created, error = chunk_graph.create_from_entry(_Scene(), entry, (0.0, 0.0))

    assert created == []
    assert "Needs A Library" in error
    assert "not_a_real_package_for_this_test" in error, error
    assert "Could not load module needs_a_library" in caplog.text
    assert "Could not load module None" not in caplog.text
