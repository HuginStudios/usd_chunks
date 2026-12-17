"""A cook read back from the cook cache defines the parents of its prims as a cook would.

Whether a cook's `/World` is a `def` or an `over` depends on whether something else defined
it already, which no cache key holds. Two Meshes under /World/rocks: the first to cook
defines /World, the second holds an `over`. Read back where the order is the other way
round, the first chunk's layer held only an `over`, its rock was not defined on the stage
of what is above it, and the Transform below it was blocked, blaming the other Mesh.
"""

from __future__ import annotations

import pytest
from pxr import Sdf, UsdGeom

from usd_chunks import Scene, chunk, chunk_registry, cook_cache
from usd_chunks.chunk_flags import ChunkFlags


@pytest.fixture(autouse=True)
def _cache_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cook_cache"))
    monkeypatch.delenv(cook_cache.ENV, raising=False)
    # Every cook is stored, as on a loaded machine where a sphere takes longer than the floor.
    monkeypatch.setattr(cook_cache, "_MIN_COOK_S", 0.0)


_MOVE = {"a": -1.0, "b": 1.0}


def _rocks(scene, order: str, radius: float = 0.5) -> dict:
    """A Mesh -> Transform per rock in order, merged in that order: {name: Mesh chunk}."""
    meshes, moved = {}, []
    with chunk.change_block():
        for name in order:
            meshes[name] = scene.create.sphere(name=f"Rock{name.upper()}", prim_path=f"/World/rocks/{name}",
                                               radius1=radius)
            moved.append(scene.create.transform(meshes[name], name=f"Move{name.upper()}",
                                                primpath_location=f"/World/rocks/{name}", tx=_MOVE[name]))
        merge = scene.create.merge(*moved, name="Merge")
    scene.set_output(merge)
    scene.cook(merge)
    return meshes


def _parents(mesh) -> tuple:
    """The specifiers the Mesh's own layer holds for /World and /World/rocks."""
    layer = chunk_registry.ChunkLayerManager().get_layer(mesh)
    return tuple(layer.GetPrimAtPath(path).specifier for path in ("/World", "/World/rocks"))


def _failed(scene) -> set[str]:
    return {c.name for c in scene.get_chunks() if c.has_state(ChunkFlags.State.FAILED)}


def _assert_rocks_in_place(scene) -> None:
    stage = scene.get_stage()
    assert not _failed(scene)
    for name, x in _MOVE.items():
        prim = stage.GetPrimAtPath(f"/World/rocks/{name}")
        assert prim.IsDefined()
        assert UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()[0] == pytest.approx(x)


def test_siblings_read_back_in_the_other_order_define_their_parents_as_a_cook_would(monkeypatch):
    with Scene() as scene:
        _rocks(scene, "ab")  # stored: a defines /World, b holds an over

    with Scene() as scene:
        meshes = _rocks(scene, "ba")  # read back, b first now
        read_back = {name: _parents(mesh) for name, mesh in meshes.items()}
        _assert_rocks_in_place(scene)

    monkeypatch.setenv(cook_cache.ENV, "0")
    with Scene() as scene:
        meshes = _rocks(scene, "ba")
        cooked = {name: _parents(mesh) for name, mesh in meshes.items()}
    assert cooked["b"] == (Sdf.SpecifierDef, Sdf.SpecifierDef)
    assert read_back == cooked


def test_a_value_read_back_by_a_diff_cook_defines_its_parents_too():
    with Scene() as scene:
        _rocks(scene, "ab")  # stored: b at radius 0.5 holds an over

    with Scene() as scene:
        meshes = _rocks(scene, "ba", radius=0.6)  # cooked, b first
        scene.set(meshes["b"], radius1=0.5)  # read back into its layer by the diff cook
        _assert_rocks_in_place(scene)
        assert _parents(meshes["b"]) == (Sdf.SpecifierDef, Sdf.SpecifierDef)


def test_a_parent_defined_above_when_stored_is_defined_when_read_back_alone():
    """Stored under a Grid that defines /World, read back with nothing above it."""
    with Scene() as scene:
        with chunk.change_block():
            ground = scene.create.grid(name="Ground", prim_path="/World/ground")
            rock = scene.create.sphere(ground, name="Rock", prim_path="/World/rocks/a")
        scene.set_output(rock)
        scene.cook()
        assert _parents(rock) == (Sdf.SpecifierOver, Sdf.SpecifierDef), "stored with the Grid's /World"

    with Scene() as scene:
        with chunk.change_block():
            rock = scene.create.sphere(name="Rock", prim_path="/World/rocks/a")
            move = scene.create.transform(rock, name="Move", primpath_location="/World/rocks/a", tx=1.0)
        scene.set_output(move)
        scene.cook()
        assert not _failed(scene)
        assert scene.get_stage().GetPrimAtPath("/World/rocks/a").IsDefined()
        assert _parents(rock) == (Sdf.SpecifierDef, Sdf.SpecifierDef)
