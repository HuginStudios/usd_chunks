"""A chunk wired to a keyed param that another chunk makes on load bakes from those keys.

A chunk can make params in its CHUNK_LOADED callback; a chunk wired to one (@Motion.reach@)
bakes that param's keys. Reopened, the network came back with the wired chunk baked as if
nothing were keyed, twice over: the load's cook ran before the param existed
and nothing cooked it again once the wire resolved, and every key lookup during a load found
nothing (the key store waited for the end of the load). Opening the file now gives what was
saved, with no cook of one's own.
"""
from __future__ import annotations

import pytest
from pxr import Sdf

from chunk_stubs import register_stub_module

from usd_chunks import Scene, chunk
from usd_chunks import chunk_notice, chunk_stage


def _make_level(owner, _notice, _sender) -> None:
    if owner.get_param("level") is None:
        owner.add_param(chunk.Slider("level", "Level", min_value=-100.0, max_value=100.0))


def _lofter_main():
    c = chunk.Chunk("Lofter")
    c.add_callback(_make_level, notice_alias=chunk_notice.ChunkNoticeAlias.CHUNK_LOADED)
    return c


def _reader_main():
    c = chunk.Chunk("Reader")
    c.add_param(chunk.Slider("level", "Level", min_value=-100.0, max_value=100.0))
    return c


def _reader_execute(node) -> None:
    """Writes the wired param's value at frame 5, read from its source's keys."""
    prim = node.get_stage().DefinePrim("/World/out", "Xform")
    prim.CreateAttribute("level", Sdf.ValueTypeNames.Double).Set(
        float(chunk.value_at(node.get_param("level"), 5)))


def _out(scene) -> float:
    return scene.get_stage().GetPrimAtPath("/World/out").GetAttribute("level").Get()


def test_a_chunk_wired_to_a_param_made_on_load_cooks_with_its_keys(tmp_path) -> None:
    path = str(tmp_path / "net.usda")
    with Scene.new() as scene:
        lofter_module = register_stub_module(main=_lofter_main, execute=lambda node: None)
        reader_module = register_stub_module(main=_reader_main, execute=_reader_execute)
        lofter = lofter_module.load()[0]
        scene.add_chunk(lofter)
        assert lofter.get_param("level") is not None, "made in CHUNK_LOADED"
        reader = reader_module.load()[0]
        scene.add_chunk(reader)
        scene.connect(lofter, reader)
        scene.set_output(reader)
        chunk.set_key(lofter.get_param("level"), 1, 0.0)
        chunk.set_key(lofter.get_param("level"), 11, 10.0)
        reader.get_param("level").value = "@Lofter.level@"
        reader.execute()
        assert _out(scene) == pytest.approx(4.0)
        scene.save(path)

    with Scene.open(path) as scene:
        assert _out(scene) == pytest.approx(4.0), "the load cooks the reader with the keys"


def _maker_main():
    return chunk.Chunk("Maker")


def _maker_execute(node) -> None:
    """Makes its param in its cook, as Pose Articulation makes a slider per joint, and writes
    the param's value at frame 5."""
    if node.get_param("level") is None:
        node.add_param(chunk.Slider("level", "Level", min_value=-100.0, max_value=100.0))
    _reader_execute(node)


def test_a_param_made_in_the_cook_gets_its_wire_and_cooks_with_it(tmp_path) -> None:
    """The load gives a param the chunk makes in its own cook its saved value -- here a wire
    to a keyed param -- only after that cook, which ran with the default. Pose Articulation's
    jaw wired to a keyed param opened unanimated, the gripper shut throughout."""
    path = str(tmp_path / "net.usda")
    with Scene.new() as scene:
        source = register_stub_module(main=_reader_main, execute=lambda node: None).load()[0]
        source.name = "Source"
        scene.add_chunk(source)
        maker = register_stub_module(main=_maker_main, execute=_maker_execute).load()[0]
        scene.add_chunk(maker)
        scene.connect(source, maker)
        scene.set_output(maker)
        maker.execute()
        chunk.set_key(source.get_param("level"), 1, 0.0)
        chunk.set_key(source.get_param("level"), 11, 10.0)
        maker.get_param("level").value = "@Source.level@"
        maker.execute()
        assert _out(scene) == pytest.approx(4.0)
        scene.save(path)

    with Scene.open(path) as scene:
        assert _out(scene) == pytest.approx(4.0), "cooked again once its wire came back"


def test_keys_are_found_while_the_first_network_opens(tmp_path, monkeypatch) -> None:
    """A host opening a file at startup loads it before the stage sync is initialized; a
    second Scene.open in one process does not, as the sync stays initialized from the first.
    The first is what usdview does: put the sync back as it is then."""
    path = str(tmp_path / "net.usda")
    with Scene.new() as scene:
        module = register_stub_module(main=_reader_main, execute=_reader_execute)
        reader = module.load()[0]
        scene.add_chunk(reader)
        scene.set_output(reader)
        chunk.set_key(reader.get_param("level"), 1, 0.0)
        chunk.set_key(reader.get_param("level"), 11, 10.0)
        reader.execute()
        scene.save(path)

    monkeypatch.setattr(chunk_stage.ChunkStageSync(), "initialized", False)
    with Scene.open(path) as scene:
        assert _out(scene) == pytest.approx(4.0), "the load's cook read the keys"
