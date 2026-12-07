"""A copy's asset paths still find their files.

A material referenced from a file in another folder (a MaterialX library's, its textures beside
it) has texture paths written relative to that file. Copied into the chunk's layer as written,
they were relative to the wrong place: the copy's textures were missing.
"""
from __future__ import annotations

import os

from pxr import Sdf, Usd, UsdShade

from usd_chunks import Scene


def _library(folder) -> str:
    """A look file in its own folder, its shader's texture in textures/ beside it."""
    (folder / "textures").mkdir(parents=True)
    (folder / "textures" / "wood.png").write_bytes(b"")
    stage = Usd.Stage.CreateInMemory()
    UsdShade.Material.Define(stage, "/Wood")
    shader = UsdShade.Shader.Define(stage, "/Wood/tex")
    shader.CreateIdAttr("UsdUVTexture")
    shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("textures/wood.png"))
    layers = shader.GetPrim().CreateAttribute("layers", Sdf.ValueTypeNames.AssetArray)
    layers.Set(Sdf.AssetPathArray([Sdf.AssetPath("textures/wood.png")]))
    layers.Set(Sdf.AssetPathArray([Sdf.AssetPath("textures/wood.png")]), 1.0)
    path = str(folder / "wood.usda")
    stage.GetRootLayer().Export(path)
    return path


def test_a_copied_materials_textures_are_still_found(tmp_path) -> None:
    look = _library(tmp_path / "library")
    texture = os.path.normcase(str(tmp_path / "library" / "textures" / "wood.png"))
    with Scene.new() as scene:
        stage = scene.get_stage()
        stage.DefinePrim("/World/look").GetReferences().AddReference(look, "/Wood")
        copy = scene.create.duplicate_prim(source_prim="/World/look", dest_path="/World/copy", name="Copy")
        scene.set_output(copy)
        shader = stage.GetPrimAtPath("/World/copy/tex")
        assert os.path.normcase(shader.GetAttribute("inputs:file").Get().resolvedPath) == texture
        for time in (Usd.TimeCode.Default(), 1.0):
            [layer] = shader.GetAttribute("layers").Get(time)
            assert os.path.normcase(layer.resolvedPath) == texture, time
