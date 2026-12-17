"""An edit above a chunkgroup reaches the chunks inside it that read what it changed.

A group has no module. The solve marked it stale and stopped there, and only the next view
recook (diving in or out of a group, a wire, a view switch) cooked its inside: every chunk
in it, read what changed or not. Until then a Scatter inside a group kept the ground it
scattered on before the ground grew. An edit inside a group marked the group stale the same
way, so the next view recook cooked the whole group again.
"""
from __future__ import annotations

from chunk_stubs import register_stub_module
from pxr import Sdf

from usd_chunks import Scene, chunk, chunk_cook, chunk_stage


def _step(name: str, cooks: list, source: str, target: str):
    """Writes target.size: the size at source, plus its add param."""

    def main():
        c = chunk.Chunk(name)
        c.add_param(chunk.LineEdit("source", default_value=source, flags=chunk.ChunkFlags.ParamFlags.PRIM_PATHS))
        c.add_param(chunk.Slider("add", default_value=1.0))
        return c

    def execute(node):
        cooks.append(node.name)
        stage = node.get_stage()
        path = node.get_param("source").value
        prim = stage.GetPrimAtPath(path) if path else None
        size = prim.GetAttribute("size").Get() if prim else 0.0
        made = stage.DefinePrim(target, "Xform")
        made.CreateAttribute("size", Sdf.ValueTypeNames.Double).Set((size or 0.0) + node.get_param("add").value)

    return register_stub_module(main=main, execute=execute)


def _network(scene, cooks: list) -> dict:
    """Make (/a) -> Group[Read (/a -> /b), Other (-> /c)] -> Below (/b -> /d)."""
    made = {}

    def add(name, source, target):
        (made[name],) = _step(name, cooks, source, target).load()
        scene.add_chunk(made[name])
        return made[name]

    add("Make", "", "/a")
    group = scene.create.chunkgroup(made["Make"], name="Group")
    with group:
        add("Other", "", "/c")
        add("Read", "/a", "/b")
        scene.connect(made["Other"], made["Read"])
        scene.set_output(made["Read"])
    add("Below", "/b", "/d")
    scene.connect(group, made["Below"])
    scene.set_output(made["Below"])
    chunk_cook.cook_all(scene.get_chunks())
    made["Group"] = group
    return made


def _size(scene, path: str) -> float:
    return scene.get_stage().GetPrimAtPath(path).GetAttribute("size").Get()


def test_an_edit_above_a_group_reaches_a_chunk_inside_that_reads_it() -> None:
    cooks: list = []
    with Scene() as scene:
        made = _network(scene, cooks)
        assert made["Read"].get_context() is made["Group"], "precondition: Read is inside the group"
        cooks.clear()
        made["Make"].get_param("add").value = 10.0
        assert _size(scene, "/b") == 11.0, "Read kept the /a it read before the edit"
        assert _size(scene, "/d") == 12.0, "Below kept the /b it read before the edit"
        assert cooks == ["Make", "Read", "Below"], "each once, in order, and not Other, which reads nothing above"


def test_a_view_recook_after_an_edit_above_or_in_a_group_cooks_nothing(monkeypatch) -> None:
    """The edit has cooked all it reaches: a dive out of the group has nothing left to cook."""
    cooks: list = []
    with Scene() as scene:
        made = _network(scene, cooks)
        for name in ("Make", "Read", "Other"):
            made[name].get_param("add").value = 5.0
            cooks.clear()
            chunk_stage.recook_for_view(scene.get_stage(), scene, None, None)
            assert cooks == [], f"after an edit to {name}"


def test_an_edit_above_a_group_reaches_a_chunk_in_a_group_inside_it() -> None:
    cooks: list = []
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
        scene.set_output(outer)
        chunk_cook.cook_all(scene.get_chunks())
        assert read.get_context() is inner, "precondition: Read is in the inner group"
        cooks.clear()
        make.get_param("add").value = 10.0
        assert _size(scene, "/b") == 11.0
        assert cooks == ["Make", "Read"]
        cooks.clear()
        chunk_stage.recook_for_view(scene.get_stage(), scene, None, None)
        assert cooks == []
