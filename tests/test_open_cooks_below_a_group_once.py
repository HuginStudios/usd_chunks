"""Opening a network cooks a chunk below a chunkgroup once, after the group's inside.

A load runs its roots one by one, the chunks around a group before the ones inside it, and
nothing is wired from a group's input to what is inside it. So the solve from the first root
ran on past the group: a chunk below it cooked before the group's inside, on what was there,
and again once the inside cooked -- a turntable below two groups, three times on every open.
"""
from __future__ import annotations

from usd_chunks import Scene, chunk_cook

from tests.test_group_inside_follows_upstream import _network, _size, _step


def test_a_chunk_below_a_group_cooks_once_on_open(tmp_path, monkeypatch) -> None:
    # The open cache would restore the saved result instead of cooking at all.
    monkeypatch.setenv("USD_CHUNKS_OPEN_CACHE", "0")
    cooks: list = []
    path = str(tmp_path / "net.usda")
    with Scene() as scene:
        _network(scene, cooks)
        scene.save(path)
    cooks.clear()
    with Scene.open(path) as scene:
        assert sorted(cooks) == ["Below", "Make", "Other", "Read"], "each once"
        assert cooks.index("Read") < cooks.index("Below"), "the group's inside first"
        assert _size(scene, "/d") == 3.0


def test_a_chunk_below_a_nested_group_and_another_group_cooks_once_on_open(tmp_path, monkeypatch) -> None:
    """Make -> Outer[Inner[Read]] and Make -> Side[Other], both into Below."""
    monkeypatch.setenv("USD_CHUNKS_OPEN_CACHE", "0")
    cooks: list = []
    path = str(tmp_path / "net.usda")
    with Scene() as scene:
        (make,) = _step("Make", cooks, "", "/a").load()
        scene.add_chunk(make)
        outer = scene.create.chunkgroup(make, name="Outer")
        with outer:
            inner = scene.create.chunkgroup(name="Inner")
            with inner:
                (read,) = _step("Read", cooks, "/a", "/b").load()
                scene.add_chunk(read)
                scene.set_output(read)
            scene.set_output(inner)
        side = scene.create.chunkgroup(make, name="Side")
        with side:
            (other,) = _step("Other", cooks, "/a", "/c").load()
            scene.add_chunk(other)
            scene.set_output(other)
        merge = scene.create.merge(outer, side, name="Both")
        (below,) = _step("Below", cooks, "/b", "/d").load()
        scene.add_chunk(below)
        scene.connect(merge, below)
        scene.set_output(below)
        chunk_cook.cook_all(scene.get_chunks())
        scene.save(path)
    cooks.clear()
    with Scene.open(path) as scene:
        assert cooks.count("Below") == 1, cooks
        assert cooks.index("Below") > max(cooks.index("Read"), cooks.index("Other"))
        assert _size(scene, "/d") == 3.0
