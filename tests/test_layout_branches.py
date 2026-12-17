"""Auto-layout (L): wires never run backwards, chains are straight rows, and a long chain of
chunks that do not build on each other becomes short branches into a Merge that cooks the
same scene.
"""
from __future__ import annotations

import time

import pytest
from pxr import Sdf, UsdGeom
from PySide6 import QtWidgets

from usd_chunks import Scene, chunk_naming, chunk_stage, skip_cook
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_registry import ChunkLayerManager
from usd_chunks.frontends.qt.nodegraph import ChunkGraphScene, ChunkGraphView
from usd_chunks.graph import branches, engine
from usd_chunks.graph.branches import (
    Footprints,
    columns,
    merged_runs,
    plan_runs,
    split_at,
    split_long_chains,
    worth_splitting,
)
from usd_chunks.graph.layout import layout_positions

SIZE = (100.0, 50.0)


def _lay(up: dict[str, list[str]], ids: list[str], sizes: dict | None = None) -> dict:
    """Lay out a graph given as {node: [inputs, top to bottom]}."""
    up_sets = {n: set(us) for n, us in up.items()}
    down: dict[str, set[str]] = {}
    for n, us in up.items():
        for u in us:
            down.setdefault(u, set()).add(n)
    sizes = sizes or {}
    return layout_positions(
        ids, lambda n: sizes.get(n, SIZE), lambda n: False, lambda n: (0.0, 0.0), up_sets, down,
        input_order=lambda n: list(up.get(n, [])),
    )


def _wires(up: dict[str, list[str]]):
    return [(u, n) for n, us in up.items() for u in us]


def test_no_wire_runs_backwards() -> None:
    # Diamond and a long detour: d is fed by b directly and through c1 -> c2 -> c3.
    up = {"b": ["a"], "c1": ["b"], "c2": ["c1"], "c3": ["c2"], "d": ["b", "c3"], "e": ["d", "x"]}
    ids = ["a", "b", "c1", "c2", "c3", "d", "e", "x"]
    placed = _lay(up, ids)
    for src, dst in _wires(up):
        assert placed[src][0] + SIZE[0] < placed[dst][0], f"{src} -> {dst} runs backwards"


def test_a_chain_is_one_straight_row() -> None:
    up = {"b": ["a"], "c": ["b"], "d": ["c"]}
    placed = _lay(up, ["a", "b", "c", "d"])
    assert len({y for _, y in placed.values()}) == 1


def test_branches_into_a_merge_stack_in_port_order_without_overlap() -> None:
    # Three branches of different lengths into m, top port first.
    up = {"a2": ["a1"], "b2": ["b1"], "b3": ["b2"], "m": ["a2", "b3", "c1"]}
    ids = ["a1", "a2", "b1", "b2", "b3", "c1", "m"]
    placed = _lay(up, ids)
    assert placed["a2"][1] < placed["b3"][1] < placed["c1"][1]
    # Each branch is a straight row.
    assert placed["a1"][1] == placed["a2"][1]
    assert placed["b1"][1] == placed["b2"][1] == placed["b3"][1]
    # The merge sits between its first and last input.
    assert placed["a2"][1] <= placed["m"][1] <= placed["c1"][1]
    rects = [(x, y, *SIZE) for x, y in placed.values()]
    for i, (ax, ay, aw, ah) in enumerate(rects):
        for bx, by, bw, bh in rects[i + 1:]:
            assert not (ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah)


def test_branches_pack_tighter_than_one_row_per_node() -> None:
    """Four one-node branches into a merge take four rows, not four columns."""
    up = {"m": ["a", "b", "c", "d"], "out": ["m"]}
    placed = _lay(up, ["a", "b", "c", "d", "m", "out"])
    xs = {placed[n][0] for n in "abcd"}
    assert len(xs) == 1, "a branch nothing feeds sits just left of the merge"


def test_a_long_wire_keeps_its_row_clear() -> None:
    """A short branch beside a long one: no node of it sits on the long one's wire."""
    # Long: l1 -> l2 -> l3 -> l4 -> m. Short: s1 -> s2 -> m, fed from l1 so it starts left.
    up = {"l2": ["l1"], "l3": ["l2"], "l4": ["l3"], "s1": ["l1"], "s2": ["s1"], "m": ["s2", "l4"]}
    ids = ["l1", "l2", "l3", "l4", "s1", "s2", "m"]
    placed = _lay(up, ids)
    # s2's wire to m runs at s2's height through the columns between; nothing of the long
    # branch may sit across it.
    wire_y = placed["s2"][1] + 24.0
    for n in ("l2", "l3", "l4"):
        x, y = placed[n]
        if x > placed["s2"][0]:
            assert not (y <= wire_y <= y + SIZE[1]), f"{n} sits on s2's wire"


# ---------------------------------------------------------------------------
# plan_runs
# ---------------------------------------------------------------------------

def _p(*paths: str) -> frozenset:
    return frozenset(Sdf.Path(p) for p in paths)


def test_independent_chunks_each_start_a_branch() -> None:
    fps = {"cube": Footprints(_p(), _p("/geo/cube")), "ball": Footprints(_p(), _p("/geo/ball")),
           "light": Footprints(_p("/lights/l"), _p("/lights/l"))}
    assert plan_runs(["cube", "ball", "light"], fps.__getitem__) == [["cube"], ["ball"], ["light"]]


def test_a_chunk_joins_the_branch_it_reads() -> None:
    fps = {"cube": Footprints(_p(), _p("/geo/cube")), "move": Footprints(_p("/geo/cube"), _p("/geo/cube")),
           "ball": Footprints(_p(), _p("/geo/ball"))}
    assert plan_runs(["cube", "move", "ball"], fps.__getitem__) == [["cube", "move"], ["ball"]]


def test_reading_above_or_below_a_written_prim_builds_on_it() -> None:
    fps = {"cube": Footprints(_p(), _p("/geo/cube")), "all": Footprints(_p("/geo"), _p("/geo/sum"))}
    assert plan_runs(["cube", "all"], fps.__getitem__) == [["cube", "all"]]


def test_a_chunk_moves_up_to_the_branch_it_builds_on() -> None:
    fps = {"cube": Footprints(_p(), _p("/geo/cube")), "ball": Footprints(_p(), _p("/geo/ball")),
           "colour": Footprints(_p("/geo/cube"), _p("/geo/cube"))}
    assert plan_runs(["cube", "ball", "colour"], fps.__getitem__) == [["cube", "colour"], ["ball"]]


def test_a_chunk_does_not_move_past_one_that_reads_what_it_writes() -> None:
    # "snap" reads the cube, so moving "colour" (which writes the cube) above it would
    # change what snap sees.
    fps = {"cube": Footprints(_p(), _p("/geo/cube")), "snap": Footprints(_p("/geo/cube/pivot"), _p("/geo/ball")),
           "light": Footprints(_p(), _p("/lights/l")),
           "colour": Footprints(_p("/geo/cube"), _p("/geo/cube"))}
    runs = plan_runs(["cube", "light", "snap", "colour"], fps.__getitem__)
    order = [n for run in runs for n in run]
    assert order.index("snap") < order.index("colour")


def test_an_unknown_chunk_stays_where_it_is_and_nothing_moves_past_it() -> None:
    fps = {"cube": Footprints(_p(), _p("/geo/cube")), "ball": Footprints(_p(), _p("/geo/ball")),
           "odd": Footprints(None, None), "colour": Footprints(_p("/geo/cube"), _p("/geo/cube"))}
    runs = plan_runs(["cube", "ball", "odd", "colour"], fps.__getitem__)
    assert runs == [["cube"], ["ball", "odd", "colour"]]


def test_a_split_must_make_the_chain_shorter() -> None:
    assert not worth_splitting(["a", "b"], [["a"], ["b"]])
    assert not worth_splitting(["a", "b", "c"], [["a", "b"], ["c"]])
    assert worth_splitting(["a", "b", "c"], [["a"], ["b"], ["c"]])


def test_a_chunk_never_moves_above_the_chunk_its_params_are_wired_to() -> None:
    # "colour" builds on the cube's branch only, but its params read "ball": it stays below.
    fps = {"cube": Footprints(_p(), _p("/geo/cube")), "ball": Footprints(_p(), _p("/geo/ball")),
           "colour": Footprints(_p("/geo/cube"), _p("/geo/cube"))}
    wired = {"colour": {"ball"}}
    runs = plan_runs(["cube", "ball", "colour"], fps.__getitem__, lambda n: wired.get(n, ()))
    assert runs == [["cube"], ["ball", "colour"]]


def test_a_param_wired_chunk_starts_a_branch_a_column_right_of_its_source() -> None:
    runs = split_at([["box", "lift", "paint", "turn"]], {"lift", "paint", "turn"})
    assert runs == [["box"], ["lift"], ["paint"], ["turn"]]
    wired = {"lift": {"box"}, "paint": {"box"}, "turn": {"box"}}
    # box, then lift/paint/turn beside each other, then the Merge: three columns, not four.
    assert columns(runs, lambda n: wired.get(n, ())) == 3
    assert worth_splitting(["box", "lift", "paint", "turn"], runs, lambda n: wired.get(n, ()))
    assert not worth_splitting(["box", "lift", "paint"], runs[:3], lambda n: wired.get(n, ()))


def test_a_branch_the_next_one_reads_by_param_stays_out_of_the_merge() -> None:
    runs = [["box"], ["lift"], ["paint"], ["lamp"]]
    wired = {"lift": {"box"}, "paint": {"box"}}
    # box is cooked through lift's wire; paint reads box too, but box is not paint's branch
    # above it, so only box leaves.
    assert merged_runs(runs, lambda n: wired.get(n, ())) == [1, 2, 3]


# ---------------------------------------------------------------------------
# split_long_chains on a real network
# ---------------------------------------------------------------------------

def _scene_prims(stage) -> str:
    """Every prim outside the network, with its attribute values."""
    lines = []
    for prim in stage.TraverseAll():
        path = prim.GetPath()
        if any(stage.GetPrimAtPath(p).GetTypeName() in ("Chunk", "ChunkGroup")
               for p in path.GetAncestorsRange()) or path.pathString.startswith("/chunks"):
            continue
        lines.append(f"{path} {prim.GetTypeName()} {prim.IsActive()}")
        lines.extend(f"  {a.GetName()} = {a.Get()}" for a in sorted(prim.GetAttributes(), key=lambda a: a.GetName()))
    return "\n".join(lines)


def _graph(scene, any_chunk):
    stage = scene.get_stage()
    root = str(stage.GetPrimAtPath(chunk_stage.get_chunk_prim_path(any_chunk)).GetParent().GetPath())
    prims = {str(p.GetPath()): p for p in engine.resolve_graph_nodes(stage, root)}
    chunks = {chunk_stage.get_chunk_prim_path(c): c for c in scene.get_chunks()}
    return stage, root, prims, chunks


def _sources(prim) -> list[list[str]]:
    return [[c.GetPrimPath().name for c in a.GetConnections()] for a in chunk_naming.iter_exec_inputs(prim)]


def _build(scene):
    box = scene.create.cube(name="Box", prim_path="/geo/box", width=2.0)
    lift = scene.create.transform(box, name="Lift", primpath_location="/geo/box", ty=3.0)
    ball = scene.create.sphere(lift, name="Ball", prim_path="/geo/ball")
    shift = scene.create.transform(ball, name="Shift", primpath_location="/geo/ball", tx=2.0)
    paint = scene.create.set_display_color(shift, name="Paint", prim_path="/geo/box", color_r=1.0)
    lamp = scene.create.light(paint, name="Lamp")
    scene.set_output(lamp)
    return box


@pytest.mark.usefixtures("cooks_not_read_back")
def test_l_splits_a_long_chain_into_branches_that_cook_the_same(tmp_path) -> None:
    with Scene.new() as scene:
        box = _build(scene)
        stage, root, prims, chunks = _graph(scene, box)
        before = _scene_prims(stage)

        touched = split_long_chains(stage, scene, prims, chunks)
        assert touched
        engine.recook_active(stage, scene, root, chunks)
        assert _scene_prims(stage) == before

        stage, root, prims, chunks = _graph(scene, box)
        merges = [p for p in prims.values() if chunk_stage.is_merge_prim(p)]
        assert len(merges) == 1
        # Top to bottom: the box with what builds on it (Paint moved up beside it), the ball,
        # the lamp; slot 0, the bottom, is the strongest.
        assert _sources(merges[0]) == [["Lamp"], ["Shift"], ["Paint"]]
        by_name = {p.GetName(): p for p in prims.values()}
        assert _sources(by_name["Paint"]) == [["Lift"]]
        assert _sources(by_name["Shift"]) == [["Ball"]]
        assert _sources(by_name["Output"]) == [[merges[0].GetName()]]

        # Pressing L again changes nothing more.
        assert split_long_chains(stage, scene, prims, chunks) == set()

        # And it still cooks the same once saved and opened again.
        path = str(tmp_path / "split.usda")
        scene.save(path)
    with Scene.open(path) as scene:
        assert _scene_prims(scene.get_stage()) == before


@pytest.mark.usefixtures("cooks_not_read_back")
def test_a_chain_into_a_merge_slot_gives_that_slot_its_branches() -> None:
    with Scene.new() as scene:
        a = scene.create.cube(name="A", prim_path="/geo/a")
        b = scene.create.cube(name="B", prim_path="/geo/b")
        c = scene.create.cube(name="C", prim_path="/geo/c")
        d = scene.create.cube(b, name="D", prim_path="/geo/d")
        e = scene.create.cube(d, name="E", prim_path="/geo/e")
        f = scene.create.cube(e, name="F", prim_path="/geo/f")
        scene.set_output(scene.create.merge(a, f, c, name="Join"))
        stage, root, prims, chunks = _graph(scene, a)
        before = _scene_prims(stage)

        touched = split_long_chains(stage, scene, prims, chunks)
        engine.recook_active(stage, scene, root, chunks)
        assert touched
        assert _scene_prims(stage) == before
        stage, root, prims, chunks = _graph(scene, a)
        assert len([p for p in prims.values() if chunk_stage.is_merge_prim(p)]) == 1
        join = next(p for p in prims.values() if p.GetName() == "Join")
        # merge(a, f, c) put c in slot 0 and a in slot 2; the chain B -> D -> E -> F took
        # slot 1 and now fills it with its four branches, strongest (F) first.
        assert _sources(join) == [["C"], ["F"], ["E"], ["D"], ["B"], ["A"]]


def test_a_chain_of_chunks_that_build_on_each_other_is_left_alone() -> None:
    with Scene.new() as scene:
        box = scene.create.cube(name="Box", prim_path="/geo/box")
        up = scene.create.transform(box, primpath_location="/geo/box", ty=1.0)
        turn = scene.create.transform(up, primpath_location="/geo/box", ry=30.0)
        scene.set_output(scene.create.set_display_color(turn, prim_path="/geo/box", color_g=1.0))
        stage, _root, prims, chunks = _graph(scene, box)
        assert split_long_chains(stage, scene, prims, chunks) == set()


def test_split_and_layout_leave_no_wire_running_backwards() -> None:
    with Scene.new() as scene:
        box = _build(scene)
        stage, _root, prims, chunks = _graph(scene, box)
        split_long_chains(stage, scene, prims, chunks)
        stage, _root, prims, chunks = _graph(scene, box)
        placed = engine.layout_graph(prims, lambda p: (250.0, 90.0), lambda p: engine.graph_position(prims[p]))
        up_of, _ = engine.layout_adjacency(prims)
        for dst, ups in up_of.items():
            for src in ups:
                assert placed[src][0] + 250.0 < placed[dst][0]
        # Five columns: the two-chunk branches, the Merge, the Output -- not seven in a row.
        assert len({x for x, _ in placed.values()}) <= 5


def test_pressing_l_in_the_graph_splits_and_lays_out(qapp) -> None:
    """The graph view's L: rewire, redraw, recook, then lay out once the Merge has a node."""
    def spin(ms: int) -> None:
        end = time.monotonic() + ms / 1000
        while time.monotonic() < end:
            QtWidgets.QApplication.processEvents()

    with Scene() as scene:
        box = _build(scene)
        stage = scene.get_stage()
        before = _scene_prims(stage)
        graph = ChunkGraphScene()
        view = ChunkGraphView()
        view.setScene(graph)
        try:
            graph.build(stage, scene, box.get_context())
            spin(300)
            view._layout_selected_or_all()
            spin(500)
            merges = [p for p, n in graph._nodes.items() if chunk_stage.is_merge_prim(n.prim)]
            assert len(merges) == 1, "the Merge has a node once L is done"
            # Every chunk is collapsed to its header before it is measured and placed.
            for name in ("Box", "Lift", "Ball", "Shift", "Paint", "Lamp"):
                node = next(n for n in graph._nodes.values() if n.chunk.name == name)
                assert node.chunk.has_state(ChunkFlags.State.COLLAPSED), name
            heights = {n.chunk.name: n.boundingRect().height() for n in graph._nodes.values()}
            assert heights["Box"] < 100, heights
            assert _scene_prims(stage) == before
            prims = {p: n.prim for p, n in graph._nodes.items()}
            up_of, _ = engine.layout_adjacency(prims)
            for dst, ups in up_of.items():
                for src in ups:
                    left = graph._nodes[src]
                    assert left.pos().x() + left.boundingRect().width() < graph._nodes[dst].pos().x()
        finally:
            view.deleteLater()
            graph.deleteLater()


def _wired_chain(scene):
    """Box -> Lift -> Paint -> Turn -> Lamp, each of the middle three reading the box's path
    through the param of the chunk before it."""
    box = scene.create.cube(name="Box", prim_path="/geo/box")
    lift = scene.create.transform(box, name="Lift", primpath_location=box.get_param("prim_path"), ty=3.0)
    paint = scene.create.set_display_color(lift, name="Paint", prim_path=lift.get_param("primpath_location"),
                                           color_r=1.0)
    turn = scene.create.transform(paint, name="Turn", primpath_location=paint.get_param("prim_path"), ry=45.0)
    lamp = scene.create.light(turn, name="Lamp")
    scene.set_output(lamp)
    return box, lift, paint, turn


def _param_sources(prim) -> list[str]:
    return [str(c).rsplit("/", 1)[-1] for a in prim.GetAttributes()
            if a.GetName().startswith("inputs:") and not chunk_naming.is_exec_input_name(a.GetName())
            for c in a.GetConnections()]


def test_param_wires_and_exec_wires_go_back_to_their_source(tmp_path, caplog) -> None:
    with Scene.new() as scene:
        box, lift, paint, turn = _wired_chain(scene)
        stage, root, prims, chunks = _graph(scene, box)
        before = _scene_prims(stage)

        assert split_long_chains(stage, scene, prims, chunks)
        engine.recook_active(stage, scene, root, chunks)
        assert _scene_prims(stage) == before

        stage, root, prims, chunks = _graph(scene, box)
        by_name = {p.GetName(): p for p in prims.values()}
        # Each reads the box's path from the box itself, not through the chunk before it.
        assert paint.get_param("prim_path").raw_value == "@Box.prim_path@"
        assert turn.get_param("primpath_location").raw_value == "@Box.prim_path@"
        for name in ("Lift", "Paint", "Turn"):
            assert _param_sources(by_name[name]) == ["Box.inputs:prim_path"]
            # Its exec wire comes from the box too.
            assert _sources(by_name[name]) == [["Box"]], name
        # The box is above all three, so it takes no slot of the Merge.
        merge = next(p for p in prims.values() if chunk_stage.is_merge_prim(p))
        assert _sources(merge) == [["Lamp"], ["Turn"], ["Paint"], ["Lift"]]

        assert split_long_chains(stage, scene, prims, chunks) == set()
        path = str(tmp_path / "wired.usda")
        scene.save(path)
    with Scene.open(path) as scene:
        assert _scene_prims(scene.get_stage()) == before
    # A branch after Lift's in the Merge edits the box Lift reads: that is a chunk below it,
    # as it was in the chain, not a missing wire.
    said = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert not [m for m in said if "wired above" in m or "is blocked" in m], said


def test_a_param_that_does_more_than_pass_a_value_on_is_not_rewired() -> None:
    with Scene.new() as scene:
        box, lift, paint, turn = _wired_chain(scene)
        scene.set(paint, prim_path="@Lift.primpath_location@")
        scene.set(turn, primpath_location="/geo/box")  # typed, not wired
        stage, _root, prims, chunks = _graph(scene, box)
        chain = branches.find_chains(prims, lambda p: p in chunks and branches.is_movable(chunks[p]))[0]
        wires = branches.param_wires(prims)
        found = {(w.node.rsplit("/", 1)[-1], to.source.rsplit("/", 1)[-1])
                 for w, to in branches.source_wires(chain, wires, chunks)}
        assert found == {("Paint", "Box")}


def _ty(stage) -> float:
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/geo/box"))
    return xf.ComputeLocalToWorldTransform(0).ExtractTranslation()[1]


def test_a_param_wire_alone_puts_its_source_above_it_after_reopen(tmp_path, caplog) -> None:
    """Live a param wire was a dependency (reconcile_dag_dependencies); reopened it was not,
    and Lift, wired to Box by its prim path alone, was blocked from the box it moves."""
    with Scene.new() as scene:
        box = scene.create.cube(name="Box", prim_path="/geo/box")
        lift = scene.create.transform(box, name="Lift", primpath_location=box.get_param("prim_path"), ty=3.0)
        scene.set_output(lift)
        stage, root, prims, chunks = _graph(scene, box)
        lift_path = chunk_stage.get_chunk_prim_path(lift)
        engine._clear_connections(stage, prims[lift_path].GetAttribute(chunk_naming.EXEC_INPUT))
        assert not any(_sources(prims[lift_path]))
        engine.recook_active(stage, scene, root, chunks)
        assert _ty(stage) == 3.0
        path = str(tmp_path / "param_only.usda")
        scene.save(path)
    with Scene.open(path) as scene:
        reopened = next(c for c in scene.get_chunks() if c.name == "Lift")
        assert "Box" in [c.name for c in skip_cook.upstream_chunks(reopened)]
        assert _ty(scene.get_stage()) == 3.0
    said = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert not [m for m in said if "wired above" in m or "is blocked" in m], said


def test_l_gives_back_the_exec_wire_a_chunk_with_only_param_wires_lost() -> None:
    with Scene.new() as scene:
        box, lift, paint, turn = _wired_chain(scene)
        stage, root, prims, chunks = _graph(scene, box)
        assert split_long_chains(stage, scene, prims, chunks)
        lift_path = chunk_stage.get_chunk_prim_path(lift)
        engine._clear_connections(stage, prims[lift_path].GetAttribute(chunk_naming.EXEC_INPUT))
        stage, root, prims, chunks = _graph(scene, box)
        assert lift_path in split_long_chains(stage, scene, prims, chunks)
        assert _sources(prims[lift_path]) == [["Box"]]


_LOOKS = """#usda 1.0
def Scope "looks"
{
    def Material "red"
    {
    }
}
"""


@pytest.mark.parametrize("cooks", ["once, opened from a file", "from the cook cache"])
def test_a_chunk_stays_below_what_it_looks_up_by_an_unmarked_path(tmp_path, monkeypatch, cooks) -> None:
    """Bind Material's material path is not marked as a prim path, so only the cook knows it was
    read. A first cook did not say, nor one read back from the cache: Bind moved up beside the
    box, above the chunk that makes the material, and bound nothing."""
    path = str(tmp_path / "bind.usda")
    with Scene.new() as scene:
        last = box = scene.create.cube(name="Box", prim_path="/geo/box")
        for i in range(3):
            last = scene.create.sphere(last, name=f"Ball{i}", prim_path=f"/geo/ball{i}")
        last = scene.create.inline_usd(last, name="Looks", code=_LOOKS)
        last = scene.create.bind_material(last, name="Bind", material_path="/looks/red", primpath_location="/geo/box")
        scene.set_output(last)
        scene.save(path)
    with Scene.open(path) as scene:
        box = next(c for c in scene.get_chunks() if c.name == "Box")
        stage, root, prims, chunks = _graph(scene, box)

        def bound() -> list:
            return stage.GetPrimAtPath("/geo/box").GetRelationship("material:binding").GetTargets()

        assert bound() == [Sdf.Path("/looks/red")]
        if cooks == "from the cook cache":
            for chunk in chunks.values():
                if (layer := ChunkLayerManager().get_layer(chunk)) is not None:
                    skip_cook.restored(chunk, layer)
        split_long_chains(stage, scene, prims, chunks)
        engine.recook_active(stage, scene, root, chunks)
        for chunk in scene.get_chunks():
            chunk.execute()
        assert bound() == [Sdf.Path("/looks/red")]


@pytest.mark.usefixtures("cooks_not_read_back")
def test_a_chain_read_halfway_by_a_chunk_outside_it_keeps_what_that_chunk_gets() -> None:
    """Only Tint is shown, and it reaches the chain through a param wire to Lift: Ball, above
    Lift, is in the scene because of that wire. Moved onto a branch of its own it was lost."""
    with Scene.new() as scene:
        ball = scene.create.sphere(name="Ball", prim_path="/geo/ball")
        box = scene.create.cube(ball, name="Box", prim_path="/geo/box")
        lift = scene.create.transform(box, name="Lift", primpath_location="/geo/box", ty=3.0)
        cone = scene.create.sphere(lift, name="Unused", prim_path="/geo/unused")
        for i in range(3):
            cone = scene.create.sphere(cone, name=f"Unused{i}", prim_path=f"/geo/unused{i}")
        tint = scene.create.set_display_color(name="Tint", prim_path=lift.get_param("primpath_location"), color_r=1.0)
        scene.set_output(tint)
        stage, root, prims, chunks = _graph(scene, box)
        engine.recook_active(stage, scene, root, chunks)
        before = _scene_prims(stage)
        assert "/geo/ball" in before

        touched = split_long_chains(stage, scene, prims, chunks)
        engine.recook_active(stage, scene, root, chunks)
        assert _scene_prims(stage) == before
        # What comes after Lift is seen by nothing outside the chain, and still splits.
        assert {Sdf.Path(p).name for p in touched} >= {"Unused0", "Unused1", "Unused2"}


@pytest.mark.parametrize("drawn", [True, False], ids=["missing node drawn", "missing node not drawn"])
def test_a_chain_into_a_chunk_that_is_not_installed_still_feeds_it_once_it_is(tmp_path, drawn) -> None:
    """The node of a missing chunk type is not drawn, and L did not wire the Merge to it. Only
    the last branch fed it, and the rest was gone once the chunk was installed."""
    path, missing = tmp_path / "net.usda", tmp_path / "missing.usda"
    with Scene.new() as scene:
        ball = scene.create.sphere(name="Ball0", prim_path="/geo/ball0")
        for i in range(1, 6):
            ball = scene.create.sphere(ball, name=f"Ball{i}", prim_path=f"/geo/ball{i}")
        paint = scene.create.set_display_color(ball, name="Paint", prim_path="/geo/ball5", color_r=1.0)
        scene.set_output(paint)
        before = _scene_prims(scene.get_stage())
        scene.save(str(path))
    text = path.read_text(encoding="utf-8")
    assert text.count('"set_display_color"') == 1
    missing.write_text(text.replace('"set_display_color"', '"not_installed"'), encoding="utf-8")

    with Scene.open(str(missing)) as scene:
        stage, root, prims, chunks = _graph(scene, next(iter(scene.get_chunks())))
        nodes = prims if drawn else {p: prim for p, prim in prims.items() if p in chunks}
        assert len(nodes) < len(prims) or drawn
        split_long_chains(stage, scene, nodes, chunks)
        scene.save(str(missing))
    text = missing.read_text(encoding="utf-8")
    assert text.count('"not_installed"') == 1
    path.write_text(text.replace('"not_installed"', '"set_display_color"'), encoding="utf-8")
    with Scene.open(str(path)) as scene:
        assert _scene_prims(scene.get_stage()) == before


@pytest.mark.parametrize("whole_prim", [False, True], ids=["position changed", "whole node changed"])
def test_nodes_move_back_when_the_same_change_takes_a_node_away(qapp, whole_prim) -> None:
    """Undoing L removes the Merge and puts every other node back in one change. The graph
    rebuilt for the Merge and left the rest where L had put them. A node that also loses a
    slot L had added is reported as changed as a whole, its position not named."""
    with Scene() as scene:
        box = _build(scene)
        stage = scene.get_stage()
        graph = ChunkGraphScene()
        try:
            graph.build(stage, scene, box.get_context())
            QtWidgets.QApplication.processEvents()
            node = next(n for n in graph._nodes.values() if n.chunk is box)
            gone = next(n for n in graph._nodes.values() if n.chunk.name == "Lamp").prim
            with Sdf.ChangeBlock():
                node.prim.GetAttribute("ui:nodegraph:node:pos").Set((700.0, -300.0))
                if whole_prim:
                    schemas = Sdf.TokenListOp.Create(prependedItems=["NodeGraphNodeAPI", "CollectionAPI:test"])
                    node.prim.SetMetadata("apiSchemas", schemas)
                gone.SetActive(False)
            assert (node.pos().x(), node.pos().y()) == (700.0, 300.0)
        finally:
            graph.deleteLater()
