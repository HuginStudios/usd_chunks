"""A network whose saved file path is missing still opens.

Reported in the browser editor: dropping chunkgroups/examples/variant_switch.usda on its own (its
./assets/ folder left behind) opened nothing: "ValueError: path for attribute value does not
exist". A file param that must name an existing file (FILE_EXISTING) refused the saved value
while loading, and that aborted the whole open. The same happens on the desktop for any network
moved or opened on another machine.

Now the open goes on: the param keeps its saved path (so a save doesn't lose it) and a warning
names the chunk and the file. Setting a missing file by hand is still refused.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pytest

from usd_chunks.chunk_script import Scene

EXAMPLE = Path(__file__).resolve().parents[1] / "chunkgroups" / "examples" / "variant_switch.usda"


@pytest.fixture
def without_assets(tmp_path):
    path = tmp_path / "variant_switch.usda"
    shutil.copy(EXAMPLE, path)
    return path


def test_the_network_opens_and_keeps_the_path(without_assets, caplog):
    with caplog.at_level(logging.WARNING, logger="usd_chunks"), Scene.open(str(without_assets)) as scene:
        chunks = {c.name: c for c in scene.get_chunks()}
        reference = chunks["Reference"]
        names = set(chunks)

        assert {"Prim", "AddVariants", "Reference"} <= names
        assert reference.get_param("file_path").value == "./assets/asset_A.usd"
        assert "./assets/asset_A.usd does not exist" in caplog.text
        assert "Reference" in caplog.text

        with pytest.raises(ValueError, match="nowhere.usd does not exist"):
            reference.get_param("file_path").value = "./assets/nowhere.usd"

        scene.save(str(without_assets))
    assert 'file_path = "./assets/asset_A.usd"' in without_assets.read_text(), "a save keeps the path"
