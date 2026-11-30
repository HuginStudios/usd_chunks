"""optional_requirements: packages only some cooks need, asked for when a cook needs them.

URDF Import declared trimesh and pycollada as requirements, so adding one asked to install
both, though a robot of STL meshes (a TurtleBot3, an SO-101) reads neither: only DAE, OBJ
and glTF meshes go through trimesh. A requirement is installed when the module loads; an
optional one is not, and the cook that needs it asks with chunk.require_packages.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from usd_chunks import chunk, chunk_registry, cook_cache

SOURCE = '''
from usd_chunks import chunk
import numpy
try:
    import fakemesh
except ImportError:
    fakemesh = None


def main():
    return chunk.Chunk("Optional")


def config():
    return chunk.DefaultConfig(
        requirements=["numpy>=2,<3"],
        optional_requirements=["fakemesh>=1,<2"],
    )
'''


@pytest.fixture
def module(tmp_path):
    path = tmp_path / "optional_chunk.py"
    path.write_text(SOURCE, encoding="utf-8")
    made = chunk_registry.ChunkModule(module_name=path.stem, module_file=path)
    chunk_registry._pre_load_module(SOURCE, {}, made)
    return made


@pytest.fixture
def asked(monkeypatch):
    """What the dependency manager is asked to install, answered from `missing`."""
    deps = chunk_registry.ChunkDependencyManager()
    monkeypatch.setattr(deps, "initialized", True, raising=False)
    calls, missing = [], []

    def install_packages(self, requirements, chunk_name=""):
        calls.append((list(requirements), chunk_name))
        return [r for r in requirements if r in missing]

    monkeypatch.setattr(chunk_registry.ChunkDependencyManager, "install_packages", install_packages)
    return SimpleNamespace(calls=calls, missing=missing)


def test_loading_installs_the_requirements_and_not_the_optional_ones(module, asked):
    module._install_deps()
    assert asked.calls == [(["numpy>=2,<3"], "optional_chunk")]


def test_an_optional_requirement_counts_as_declared(module):
    """`usdchunks deps` and a recipe's manifest: imported and declared, so not flagged."""
    assert module.config.optional_requirements == ["fakemesh>=1,<2"]
    assert chunk_registry.declared_requirements(module) == ["numpy>=2,<3", "fakemesh>=1,<2"]
    assert chunk_registry.undeclared_imports(module) == []


def test_a_cook_asks_for_what_it_needs_naming_its_chunk(asked):
    node = SimpleNamespace(get_chunk_module=lambda: SimpleNamespace(module_name="urdf_import"))
    assert chunk.require_packages(node, ["fakemesh>=1,<2"])
    assert asked.calls == [(["fakemesh>=1,<2"], "urdf_import")]
    asked.missing.append("fakemesh>=1,<2")
    assert not chunk.require_packages(node, ["fakemesh>=1,<2"]), "declined or installing later"


def test_a_cook_on_a_worker_thread_does_not_ask(asked):
    """The host's question is a dialog; opened off the main thread it would crash Qt."""
    node = SimpleNamespace(get_chunk_module=lambda: SimpleNamespace(module_name="m"))
    answers = []
    worker = threading.Thread(target=lambda: answers.append(
        chunk.require_packages(node, ["fakemesh-not-installed>=1"])))
    worker.start()
    worker.join()
    assert answers == [False] and asked.calls == []


def test_the_cache_key_sees_an_optional_package_installed_mid_session(module, monkeypatch):
    """A DAE robot cooked before trimesh was in has no meshes. Keyed as before the install,
    the cache read that result back after it."""
    installed = {"numpy": "2.1.0"}
    monkeypatch.setattr(module, "installed_packages", lambda: dict(installed))
    monkeypatch.setattr(cook_cache, "_PACKAGES", {})
    assert cook_cache._packages(module) == (("numpy", "2.1.0"),)
    installed["fakemesh"] = "1.4"
    assert cook_cache._packages(module) == (("fakemesh", "1.4"), ("numpy", "2.1.0"))
    assert cook_cache._packages(module) == (("fakemesh", "1.4"), ("numpy", "2.1.0")), "now kept"
