"""A first cook defines the parents of its prims as a cook that sees only what is above it.

A chunk's first cook runs on the whole scene, where a branch beside it may have defined
/World already: its Define then wrote only `over "World"`. Inside chunk.change_block() each
chunk cooks once as it is made, so Mesh B, made after Mesh A but merged before it, kept that
`over` -- and the Transform below B, which does not see A's branch, was blocked: "/World/rocks/b
is made by A, which isn't wired above MoveB".
"""

from __future__ import annotations

import pytest
from pxr import Sdf, UsdGeom

from usd_chunks import Scene, chunk, chunk_cook, chunk_registry
from usd_chunks.chunk_flags import ChunkFlags

# Every chunk cooks: this is about cooks, not what the cache reads back.
pytestmark = pytest.mark.usefixtures("cooks_not_read_back")


_MOVE = {"a": -1.0, "b": 1.0}


def _rocks(scene, merged: str, box: bool = False):
    """Rocks a then b, each a Sphere and a Transform, made in a change block and merged in the
    order given; a Box on a third branch, lifted below the Merge, if asked. The Spheres."""
    with chunk.change_block():
        moved, meshes = {}, {}
        for name in "ab":
            meshes[name] = scene.create.sphere(name=name.upper(), prim_path=f"/World/rocks/{name}")
            moved[name] = scene.create.transform(meshes[name], name=f"Move{name.upper()}",
                                                 primpath_location=f"/World/rocks/{name}", tx=_MOVE[name])
        branches = [moved[name] for name in merged]
        if box:
            branches.append(scene.create.cube(name="Box", prim_path="/World/box"))
        last = scene.create.merge(*branches, name="Merge")
        if box:
            last = scene.create.transform(last, name="Lift", primpath_location="/World/box", tz=2.0)
    scene.set_output(last)
    scene.cook(last)
    return meshes


def _world(mesh):
    return chunk_registry.ChunkLayerManager().get_layer(mesh).GetPrimAtPath("/World").specifier


def test_a_mesh_made_before_its_sibling_but_merged_after_it_defines_its_parents():
    with Scene() as scene:
        meshes = _rocks(scene, merged="ba")

        assert not {c.name for c in scene.get_chunks() if c.has_state(ChunkFlags.State.FAILED)}
        stage = scene.get_stage()
        for name, x in _MOVE.items():
            prim = stage.GetPrimAtPath(f"/World/rocks/{name}")
            assert prim.IsDefined()
            assert UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()[0] == pytest.approx(x)
        # B's layer stands on its own: nothing above it, or on an earlier branch, defines /World.
        assert _world(meshes["b"]) == Sdf.SpecifierDef


def test_an_edit_after_the_merge_keeps_the_parents_and_cooks_only_what_is_below(monkeypatch):
    """Merged after A, B's edit cooks where A defines /World, and its Define writes an `over`:
    its `def` stays, and is no change. Reported as /World changed, it cooked the Box on the
    branch beside it, and everything below the Merge, on the first edit."""
    with Scene() as scene:
        meshes = _rocks(scene, merged="ab", box=True)
        cooked = []
        run = chunk_cook._run
        monkeypatch.setattr(chunk_cook, "_run", lambda c, *a, **k: (cooked.append(c.name), run(c, *a, **k))[1])

        scene.set(meshes["b"], radius1=0.6)

        assert cooked == ["B", "MoveB", "Merge"]
        assert _world(meshes["b"]) == Sdf.SpecifierDef
        assert scene.get_stage().GetPrimAtPath("/World/rocks/b").IsDefined()
