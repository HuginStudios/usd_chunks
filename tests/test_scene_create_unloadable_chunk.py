"""scene.create.<chunk>() on a chunk whose module can't load says why.

In the browser editor `scene.create.terrain()` failed with "not enough values to unpack
(expected at least 1, got 0)": the module needs pyfastnoiselite, which isn't there, and
nothing said so. The Tab menu said it; a script, and so the AI, got only the unpacking error.
"""

from __future__ import annotations

import sys

import pytest

from usd_chunks import Scene, chunk_registry

_MODULE = '''
from usd_chunks import chunk
import no_such_package_for_this_test


def main():
    return chunk.Chunk("Needs A Package")


def config():
    return chunk.DefaultConfig(category="Test", requirements=["no_such_package_for_this_test>=1"],
                               description="Needs a package that isn't there.")
'''


@pytest.fixture
def module_file(tmp_path):
    path = tmp_path / "needs_a_package.py"
    path.write_text(_MODULE, encoding="utf-8")
    yield path
    sys.modules.pop(path.stem, None)


def test_creating_a_chunk_that_cant_load_says_why(module_file, monkeypatch):
    monkeypatch.setenv("USD_CHUNK_AUTO_INSTALL", "0")
    with Scene() as scene:
        registry = chunk_registry.ChunkRegistry()
        registry.register_module(chunk_registry.ChunkModule(module_name=module_file.stem, module_file=module_file))
        try:
            with pytest.raises(RuntimeError) as raised:
                scene.create.needs_a_package()
        finally:
            # The registry is shared by every test in this process: leave no stranger in it.
            registry.registered_modules.pop(module_file.stem, None)
        assert scene.get_chunks() == [] or all(c.name != "NeedsAPackage" for c in scene.get_chunks())
    message = str(raised.value)
    assert "could not load" in message and "no_such_package_for_this_test" in message
