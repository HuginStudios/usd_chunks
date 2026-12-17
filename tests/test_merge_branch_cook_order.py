"""A Merge's branches cook in the order they are wired in, not the order they were made in.

Nothing is wired between two branches of a Merge, so the cook queue ordered them by depth
alone, and chunks at the same depth cooked in the order they were made. A Transform made
before the Cube it moves cooked first when the scene was opened again, found no box, and
moved nothing. The branches now cook as a View cooks them: the Merge's last input first and
its first input last, so the first input sees what the others made.
"""
from __future__ import annotations

import pytest
from chunk_stubs import register_stub_module
from pxr import Sdf, UsdGeom

from usd_chunks import Scene, chunk, chunk_cook, chunk_stage
from usd_chunks.chunk_flags import ChunkFlags


def _box_z(scene) -> float:
    prim = scene.get_stage().GetPrimAtPath("/geo/box")
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()[2]


@pytest.mark.parametrize("transform_made_first", [True, False])
def test_a_merges_first_input_cooks_after_the_others_once_reopened(tmp_path, transform_made_first) -> None:
    path = str(tmp_path / "merge.usda")
    with Scene() as scene:
        if transform_made_first:
            move = scene.create.transform(name="Move", primpath_location="/geo/box")
            box = scene.create.cube(name="Box", prim_path="/geo/box")
        else:
            box = scene.create.cube(name="Box", prim_path="/geo/box")
            move = scene.create.transform(name="Move", primpath_location="/geo/box")
        scene.set_output(scene.create.merge(box, move, name="Merge"))
        scene.set(move, tz=5.0)
        assert _box_z(scene) == 5.0
        scene.save(path)

    with Scene.open(path) as scene:
        assert _box_z(scene) == 5.0, "the Transform cooked before the Cube and found no box"


# ------------------------------------------------------------------------------------------
# Branches of different lengths, where one reads what an earlier one makes
# ------------------------------------------------------------------------------------------


def _step(name: str, cooks: list, *, source: str = "", target: str = "", add: float = 1.0):
    """Writes target.size: the size at source, plus its add param."""

    def main():
        c = chunk.Chunk(name)
        c.add_param(chunk.LineEdit("source", default_value=source, flags=chunk.ChunkFlags.ParamFlags.PRIM_PATHS))
        c.add_param(chunk.Slider("add", default_value=add))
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


def _two_branches(scene, cooks: list) -> dict:
    """Make -> Grow -> GrowMore on the top branch, Read on the one below it."""
    made = {}
    for name, source, target in (("Make", "", "/a"), ("Grow", "/a", "/a"), ("GrowMore", "/a", "/a"),
                                 ("Read", "/a", "/b")):
        (c,) = _step(name, cooks, source=source, target=target).load()
        scene.add_chunk(c)
        made[name] = c
    for up, down in (("Make", "Grow"), ("Grow", "GrowMore")):
        scene.connect(made[up], made[down])
    scene.set_output(scene.create.merge(made["GrowMore"], made["Read"], name="Merge"))
    chunk_cook.cook_all(scene.get_chunks())
    cooks.clear()
    return made


def _b(scene) -> float:
    return scene.get_stage().GetPrimAtPath("/b").GetAttribute("size").Get()


def test_a_branch_cooks_after_all_of_the_branch_before_it() -> None:
    """By depth alone Read, the first chunk of its branch, cooked before Grow and GrowMore."""
    cooks: list = []
    with Scene() as scene:
        _two_branches(scene, cooks)
        chunk_cook.cook_all(scene.get_chunks())
        assert [n for n in cooks if n != "Merge"] == ["Make", "Grow", "GrowMore", "Read"]
        assert _b(scene) == 4.0


def test_an_edit_reaches_a_later_branch_that_reads_it() -> None:
    cooks: list = []
    with Scene() as scene:
        made = _two_branches(scene, cooks)
        made["Make"].get_param("add").value = 10.0
        assert _b(scene) == 13.0, "Read kept the size it saw before the edit"
        assert cooks.count("Read") == 1


def test_what_is_below_the_merge_cooks_after_a_later_branch_the_edit_reaches() -> None:
    """The edit's own solve reached Below, Read's cook came after it: Below was always one
    edit behind."""
    cooks: list = []
    with Scene() as scene:
        made = {}
        for name, source, target in (("Make", "", "/a"), ("Read", "/a", "/b"), ("Below", "/b", "/c"),
                                     ("Last", "/c", "/d")):
            (made[name],) = _step(name, cooks, source=source, target=target).load()
            scene.add_chunk(made[name])
        scene.connect(scene.create.merge(made["Make"], made["Read"], name="Merge"), made["Below"])
        scene.connect(made["Below"], made["Last"])
        scene.set_output(made["Last"])
        chunk_cook.cook_all(scene.get_chunks())
        for size in (10.0, 20.0):
            cooks.clear()
            made["Make"].get_param("add").value = size
            stage = scene.get_stage()
            assert [stage.GetPrimAtPath(p).GetAttribute("size").Get() - size for p in ("/a", "/b", "/c", "/d")] == [
                0.0, 1.0, 2.0, 3.0]
            assert cooks == ["Make", "Read", "Below", "Last"], "each once, and in that order"


def test_disabling_a_chunk_reaches_a_later_branch_that_reads_it() -> None:
    cooks: list = []
    with Scene() as scene:
        made = _two_branches(scene, cooks)
        made["GrowMore"].set_state(ChunkFlags.State.DISABLED)
        assert _b(scene) == 3.0
        made["GrowMore"].unset_state(ChunkFlags.State.DISABLED)
        assert _b(scene) == 4.0


def test_an_edit_does_not_cook_a_branch_that_does_not_read_it_or_comes_before() -> None:
    cooks: list = []
    with Scene() as scene:
        made = _two_branches(scene, cooks)
        made["Read"].get_param("source").value = ""
        cooks.clear()
        made["Make"].get_param("add").value = 10.0
        assert "Read" not in cooks, "it no longer reads /a"
        cooks.clear()
        made["Read"].get_param("add").value = 5.0
        assert not {"Make", "Grow", "GrowMore"} & set(cooks), "the branch above it does not see it"


@pytest.mark.parametrize("with_output", [True, False])
def test_a_longer_branch_does_not_win_over_a_later_one_once_reopened(tmp_path, with_output) -> None:
    """Both branches write the box's colour. With no Output the layers were ranked by depth,
    and the longer branch won although the Merge's last input is the strongest."""
    path = str(tmp_path / "ranked.usda")

    def colour(scene) -> float:
        return UsdGeom.Gprim(scene.get_stage().GetPrimAtPath("/geo/box")).GetDisplayColorAttr().Get()[0][0]

    with Scene() as scene:
        box = scene.create.cube(name="Box", prim_path="/geo/box")
        red = scene.create.set_display_color(box, name="Red", prim_path="/geo/box", color_r=1.0)
        red = scene.create.transform(red, name="Move", primpath_location="/geo/box", ty=1.0)
        dark = scene.create.set_display_color(name="Dark", prim_path="/geo/box", color_r=0.0)
        merge = scene.create.merge(red, dark, name="Merge")
        if with_output:
            scene.set_output(merge)
        chunk_cook.cook_all(scene.get_chunks())  # Dark was made before a wire let it see the box
        scene.create.cube(name="Extra", prim_path="/geo/extra")
        assert colour(scene) == 0.0, "a chunk made later ranked the layers by depth again"
        scene.save(path)
    with Scene.open(path) as scene:
        assert colour(scene) == 0.0, "Dark is below Red: its branch is the later one"


# ------------------------------------------------------------------------------------------
# Groups on a Merge's branches
# ------------------------------------------------------------------------------------------


def test_an_edit_in_one_group_does_not_cook_the_group_on_the_other_branch(monkeypatch) -> None:
    """A group has no module, so it read as reading everything: each cook on one branch marked
    the group on the other stale, and the next view recook (diving out of a group does one)
    cooked every chunk inside it. With two groups, each marked the other: every view recook
    cooked the whole network."""
    with Scene() as scene:
        ground = scene.create.cube(name="Ground", prim_path="/World/ground")
        groups = []
        for side in ("Left", "Right"):
            group = scene.create.chunkgroup(ground, name=side)
            with group:
                box = scene.create.cube(name=f"{side}Box", prim_path=f"/World/{side}")
                scene.set_output(scene.create.transform(box, name=f"{side}Move", primpath_location=f"/World/{side}"))
            groups.append(group)
        scene.set_output(scene.create.merge(*groups, name="Merge"))
        moves = {c.name: c for c in scene.get_chunks() if c.name.endswith("Move")}
        cooked: list = []
        run = chunk_cook._run
        monkeypatch.setattr(chunk_cook, "_run", lambda c, *a, **k: (cooked.append(c.name), run(c, *a, **k))[1])
        for edited, other in (("Left", "Right"), ("Right", "Left")):
            cooked.clear()
            scene.set(moves[f"{edited}Move"], tx=1.0)
            chunk_stage.recook_for_view(scene.get_stage(), scene, None, None)
            assert not [n for n in cooked if n.startswith(other)], f"an edit in {edited} cooked {cooked}"
