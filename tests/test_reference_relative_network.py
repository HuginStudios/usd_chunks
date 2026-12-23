"""A Reference pointed at a network file by a path relative to the network hosts it.

A relative file path is from the network's folder, as in any USD file. The Reference chunk
asked whether the file was a network with the path as written, so from the working
directory: it found no file, took the network for scene content and namespaced it under
/<file name>. The group's chunks then looked for their prims under that namespace, found
none, and the network made nothing where it should.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from pxr import UsdGeom

from usd_chunks import Scene

STAIRS = Path(__file__).resolve().parent.parent / "examples" / "groups" / "spiral_stairs.usda"


@pytest.mark.parametrize("file_path", ["groups/spiral_stairs.usda", "./groups/spiral_stairs.usda"])
def test_a_relative_path_hosts_the_network(tmp_path, file_path) -> None:
    (tmp_path / "groups").mkdir()
    shutil.copy(STAIRS, tmp_path / "groups" / STAIRS.name)
    with Scene.new(path=str(tmp_path / "net.usda")) as scene:
        last = scene.create.stage_settings(meters_per_unit=1.0, up_axis="Y", default_prim="World")
        stairs = scene.create.reference(last, file_path=file_path, name="Stairs",
                                        Stairs_dest_path="/World/stairs", Stairs_copies=3)
        scene.set_output(stairs)
        assert stairs.get_param("primpath_location").value == "", "a hosted network takes no namespace"
        steps = scene.get_stage().GetPrimAtPath("/World/stairs").GetChildren()
        assert len([p for p in steps if p.IsActive() and p.IsA(UsdGeom.Cube)]) == 3


def test_exporting_it_warns_of_no_missing_file(tmp_path, capfd) -> None:
    """export() strips the chunks from an anonymous, flattened copy of the scene. Opened
    without the scene's resolver context, the relative path to the hosted network was not
    found and USD warned "Could not open asset" for it, though the result was right."""
    (tmp_path / "groups").mkdir()
    shutil.copy(STAIRS, tmp_path / "groups" / STAIRS.name)
    with Scene.new(path=str(tmp_path / "net.usda")) as scene:
        last = scene.create.stage_settings(meters_per_unit=1.0, up_axis="Y", default_prim="World")
        scene.set_output(scene.create.reference(last, file_path="groups/spiral_stairs.usda", name="Stairs",
                                                Stairs_dest_path="/World/stairs", Stairs_copies=3))
        capfd.readouterr()
        scene.export(str(tmp_path / "out.usda"))
    assert "Could not open asset" not in capfd.readouterr().err
