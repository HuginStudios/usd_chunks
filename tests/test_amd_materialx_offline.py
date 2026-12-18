"""AMD MaterialX Library: no network and no cached catalog is a status, not a cook error.

Offline, or in a browser that can't call the library, the catalog lookup raised out of
execute(), and the cook error took the whole open down with it (Scene.open raised).
"""
from __future__ import annotations

import pytest
import requests
from pxr import Usd, UsdGeom

from usd_chunks import chunk_registry
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.chunk_stage import initialize as _chunk_usd_init


class _Scene(SceneSender):
    def __init__(self, stage):
        super().__init__()
        self._stage = stage

    def get_stage(self):
        return self._stage

    def get_selected_prims(self):
        return []


@pytest.fixture
def offline_library(tmp_path, monkeypatch):
    """A library node with a picked material, no network and an empty cache folder."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, "/cube")
    scene = _Scene(stage)
    reg = chunk_registry.ChunkRegistry()
    reg.initialize(scene, "pytest")
    chunk_registry.ChunkLayerManager().initialize(stage)
    _chunk_usd_init(stage, scene)

    module = reg.get_chunk_module("AMDMaterialXLibrary")
    made = module.create() if module.loaded else module.load()
    live = module.module  # the copy the registry cooks with
    monkeypatch.setattr(live, "_load_catalog", lambda node: None)
    monkeypatch.setattr(live, "_results_by_title", {})

    def no_network(*_args, **_kwargs):
        raise requests.exceptions.ConnectionError("no network")

    monkeypatch.setattr(live.requests, "get", no_network)
    for c in made:
        scene.add_chunk(c)
    node = made[0]
    node.get_param("cache_dir").value = str(tmp_path / "empty_cache")
    node.get_param("target_primpath").value = "/cube"
    return live, node


def test_a_picked_material_with_no_network_cooks_to_a_status(offline_library):
    live, node = offline_library
    node.get_param("picked_title").value = "Chrome"

    live.execute(node)  # raised ConnectionError before the fix

    assert node.get_param("status").value.startswith("Catalog lookup failed")
    assert not live._child_of_type(node, "bind_material")
