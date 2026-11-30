"""Opening a second network must not ask to install what is installed.

initialize() runs again on every stage reload (each network opened or started with New).
It emptied the package cache, while `_listed` -- "pip list has run this process" -- stayed
True, so nothing filled the cache again. A chunk that loaded for the first time after that
read its packages as missing: Blender asked to install numpy, which it ships (2.3.4), on
opening a network with a Mesh, and the dialog took the keyboard from the node editor.
"""
from __future__ import annotations

import pytest

from usd_chunks import chunk_registry


@pytest.fixture()
def deps(monkeypatch, tmp_path):
    """A manager on a dependency folder of our own; update_cache counted, no pip."""
    monkeypatch.setenv("USD_CHUNK_DEPENDENCY_DIR", str(tmp_path))
    mgr = chunk_registry.ChunkDependencyManager()
    had = {k: mgr.__dict__[k] for k in ("initialized", "package_dir", "_cache") if k in mgr.__dict__}
    for key in ("initialized", "package_dir", "_cache"):
        mgr.__dict__.pop(key, None)

    cls = chunk_registry.ChunkDependencyManager
    listed = []

    def update_cache(self):
        listed.append(True)
        self._cache["pytest"].add(pytest.__version__)

    monkeypatch.setattr(cls, "update_cache", update_cache)
    monkeypatch.setattr(cls, "_write_cache", lambda self: None)
    monkeypatch.setattr(chunk_registry, "_run_pip", lambda *a, **k: pytest.fail("pip was invoked"))
    monkeypatch.setattr(cls, "_declined", set())
    monkeypatch.setattr(cls, "_listed", False)
    asked = []
    monkeypatch.setattr(
        cls, "should_install_packages",
        lambda self, packages, chunk_name="": asked.append((list(packages), chunk_name)) or False,
    )
    yield mgr, asked, listed
    for key in ("initialized", "package_dir", "_cache"):
        mgr.__dict__.pop(key, None)
    mgr.__dict__.update(had)


def test_a_second_initialize_keeps_what_is_known_to_be_installed(deps):
    mgr, asked, listed = deps
    mgr.initialize()
    assert mgr.install_packages(["pytest>=1"], "mesh") == []
    assert listed == [True]

    mgr.initialize()  # the next network opens
    assert mgr.install_packages(["pytest>=1"], "mesh") == [], "installed, so not missing"
    assert asked == [], "nothing asked for"
    assert listed == [True], "and no second pip list"
