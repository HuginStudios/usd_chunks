"""A view cooks the chain above a chunk that loaded as a placeholder.

A network opened where one of its chunks has no module (a package missing, a chunk
renamed, a folder not on USD_CHUNK_DIRS) loads that chunk as a placeholder. The view's
cook list walked back from the view only through wires into chunks, so it stopped at the
placeholder: everything above it was left out and muted, and the view showed nothing of
it. Live-reported in the browser editor: a terrain network opened where Flatten Ground
was missing drew an empty viewport.
"""

from __future__ import annotations

from pxr import Sdf, UsdGeom

from usd_chunks import Scene, chunk_registry
from usd_chunks.chunk_stage import recook_for_view, view_cook_list


def _network_with_a_missing_middle(tmp_path) -> str:
    path = str(tmp_path / "missing.usda")
    with Scene() as scene:
        mesh = scene.create.mesh(prim_path="/World/box", mesh_type="cube")
        middle = scene.create.subdivide(mesh, prim_path="/World/box", levels=1)
        moved = scene.create.transform(middle, primpath_location="/World/box", tx=3.0)
        scene.set_output(moved)
        scene.save(path)
    # Subdivide's module goes missing: its prim loads as a placeholder.
    layer = Sdf.Layer.FindOrOpen(path)
    found: list[Sdf.Path] = []
    layer.Traverse("/chunks", lambda p: found.append(p) if p.name == "Subdivide" else None)
    layer.GetAttributeAtPath(found[0].AppendProperty("info:chunkType")).default = "no_module_registers_this"
    layer.Save()
    return path


def test_the_view_cooks_what_is_wired_above_a_placeholder(tmp_path) -> None:
    path = _network_with_a_missing_middle(tmp_path)
    scene = Scene.open(path)
    try:
        stage = scene.get_stage()
        chunks = {c.name: c for c in scene.get_chunks()}
        assert "Subdivide" not in chunks, "setup: the missing chunk loads as a placeholder"
        sender = chunk_registry.ChunkRegistry().scene
        output = chunks["Output"]
        assert [c.name for c in view_cook_list(output, stage, sender)] == ["Mesh", "Transform"]

        recook_for_view(stage, sender, output.get_context(), output)
        box = stage.GetPrimAtPath("/World/box")
        assert box and box.IsDefined(), "the Mesh above the placeholder is on the stage"
        assert UsdGeom.Xformable(box).GetLocalTransformation().ExtractTranslation()[0] == 3.0
    finally:
        scene.close()
