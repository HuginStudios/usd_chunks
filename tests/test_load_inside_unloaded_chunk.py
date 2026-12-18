"""A chunk saved inside a chunk that can't load stays where the file put it.

The browser editor opened a kitchen network whose AMD MaterialX Library chunks needed a
package still installing. Each library's Reference and BindMaterial walked past their
unloaded host to the graph above it and were defined there anew: four unwired pairs at
/Kitchen_Layout, held and blocked. usdview made the same copies. It takes an open with the
stage sync already up, as usdview and the browser have it and as a reload does: a script's
first Scene.open defines no prim while loading.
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

_NETWORK = """#usda 1.0

def Chunk "Net"
{
    def Chunk "Host"
    {
        uniform token info:chunkType = "%(host)s"
        uniform token outputs:chunk

        def Chunk "Inner"
        {
            uniform token info:chunkType = "transform"
            uniform token outputs:chunk
        }
    }
}
"""


@pytest.fixture
def failing_module(tmp_path, monkeypatch):
    monkeypatch.setenv("USD_CHUNK_AUTO_INSTALL", "0")
    path = tmp_path / "needs_a_package_inside.py"
    path.write_text(_MODULE, encoding="utf-8")
    registry = chunk_registry.ChunkRegistry()
    with Scene():  # the stage sync is up, as it is for every open after a session's first
        registry.register_module(chunk_registry.ChunkModule(module_name=path.stem, module_file=path))
    yield path.stem
    # The registry is shared by every test in this process: leave no stranger in it.
    registry.registered_modules.pop(path.stem, None)
    sys.modules.pop(path.stem, None)


@pytest.mark.parametrize("host", ["failing", "missing"])
def test_a_chunk_inside_an_unloaded_chunk_gets_no_new_prim(tmp_path, failing_module, host):
    network = tmp_path / "net.usda"
    host_type = failing_module if host == "failing" else "no_module_registers_this_type"
    network.write_text(_NETWORK % {"host": host_type}, encoding="utf-8")

    with Scene.open(str(network)) as scene:
        stage = scene.get_stage()
        assert not stage.GetPrimAtPath("/Net/Inner"), "Inner was given a new home beside its host"
        assert stage.GetPrimAtPath("/Net/Host/Inner")
        assert not stage.GetRootLayer().GetPrimAtPath("/Net/Inner")
