"""The `points` handle: a dot on each point of a mesh, clicked to pick points.

The chunk says where the points are (gizmo_points) and, when only it can read its selection
text, which are picked (gizmo_picked). The host draws the cubes, works out the pick, and
sends the picked set back with apply_points, which lands in the driven param as selection
text: "points 3 7-9".
"""
from __future__ import annotations

import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks import chunk, chunk_registry
from usd_chunks.chunk_core import ChunkConfig, ChunkFlags
from usd_chunks.chunk_scene import SceneSender
from usd_chunks.chunk_stage import _CHUNKS_ROOT
from usd_chunks.gizmo import runtime as chunk_gizmo
from chunk_prim_authoring import _author_prim

from chunk_stubs import attach_stub_module

SQUARE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]


class _DummyScene(SceneSender):
    def get_stage(self):
        return None

    def get_selected_prims(self):
        return []


def _stage(path: str = "/World/Quad") -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in SQUARE])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

    class _StagedScene(_DummyScene):
        def get_stage(self):
            return stage

    chunk_registry.ChunkRegistry().initialize(_StagedScene(), "pytest")
    return stage


def _picker(**hooks):
    c = chunk.Chunk("Picker")
    c.add_param(chunk.LineEdit("prim_path", "Mesh", default_value="/World/Quad",
                               flags=ChunkFlags.ParamFlags.LABELED))
    c.add_param(chunk.LineEdit("group", "Group", default_value=""))
    c._config = ChunkConfig(module="picker", gizmos=[
        chunk.Gizmo("pick", type="points", anchor="prim_path", driver=["group"]),
    ])
    attach_stub_module(c, **hooks)
    return c


# ---------------------------------------------------------------------------
# the declaration
# ---------------------------------------------------------------------------

def test_a_points_handle_drives_one_text_param() -> None:
    with pytest.raises(ValueError, match="drives 1 text param"):
        chunk.Gizmo("pick", type="points", driver=["a", "b", "c"])


def test_a_points_handle_authors_its_type_and_driver() -> None:
    stage = _stage()
    c = _picker()
    _author_prim(stage, c)
    prim = stage.GetPrimAtPath(f"{_CHUNKS_ROOT}/{c.name}")

    assert prim.GetAttribute("ui:gizmo:pick:type").Get() == "points"
    conns = prim.GetAttribute("ui:gizmo:pick:driver").GetConnections()
    assert [str(p).rsplit(":", 1)[-1] for p in conns] == ["group"]


# ---------------------------------------------------------------------------
# selection text
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("indices, text", [
    ([3], "points 3"),
    ([0, 1, 2, 7], "points 0-2 7"),
    ([9, 2, 3, 2], "points 2-3 9"),
    ([], "points"),
])
def test_points_text_writes_runs_as_ranges(indices, text) -> None:
    assert chunk_gizmo.points_text(indices) == text
    assert chunk_gizmo.parse_points(text) == sorted(set(indices))


def test_only_numbers_after_a_points_word_are_points() -> None:
    assert chunk_gizmo.parse_points("faces 1 2 points 4-5 roof 8") == [4, 5]
    assert chunk_gizmo.parse_points("roof") == []
    assert chunk_gizmo.parse_points("") == []


# ---------------------------------------------------------------------------
# where the dots go, and which are lit
# ---------------------------------------------------------------------------

def test_without_a_hook_the_dots_sit_on_the_anchor_prims_points() -> None:
    _stage()
    c = _picker()

    assert list(chunk_gizmo.handle_points(c, "pick")) == [Gf.Vec3f(*p) for p in SQUARE]


def test_the_chunk_says_where_its_points_are() -> None:
    _stage()
    moved = [(x, y, 2.0) for x, y, _z in SQUARE]
    c = _picker(gizmo_points=lambda node, gizmo: moved if gizmo == "pick" else None)

    assert list(chunk_gizmo.handle_points(c, "pick")) == [Gf.Vec3f(*p) for p in moved]


def test_a_failing_points_hook_falls_back_to_the_prim() -> None:
    _stage()

    def broken(node, gizmo):
        raise RuntimeError("no mesh")

    c = _picker(gizmo_points=broken)

    assert len(chunk_gizmo.handle_points(c, "pick")) == 4


def test_picked_points_read_the_params_text() -> None:
    _stage()
    c = _picker()
    c.get_param("group").value = "points 1-2"

    assert list(chunk_gizmo.picked_points(c, "pick")) == [1, 2]


def test_the_chunk_answers_for_text_only_it_can_read() -> None:
    _stage()
    c = _picker(gizmo_picked=lambda node, gizmo: [3, 0])
    c.get_param("group").value = "top"

    assert list(chunk_gizmo.picked_points(c, "pick")) == [0, 3]


# ---------------------------------------------------------------------------
# write-back
# ---------------------------------------------------------------------------

def test_a_pick_lands_in_the_param_as_selection_text() -> None:
    _stage()
    c = _picker()

    chunk_gizmo.apply_points(c, "pick", [2, 0, 1])

    assert c.get_param("group").value == "points 0-2"


def test_a_pick_by_chunk_prim_path_and_an_unknown_handle() -> None:
    _stage()
    c = _picker()

    with pytest.raises(ValueError, match="declares no gizmo"):
        chunk_gizmo.apply_points(c, "nope", [1])
    with pytest.raises(ValueError, match="No chunk"):
        chunk_gizmo.apply_points("/nowhere/at/all", "pick", [1])


# ---------------------------------------------------------------------------
# big meshes and the falloff
# ---------------------------------------------------------------------------

def test_a_numpy_answer_comes_back_as_vt_arrays_whole() -> None:
    np = pytest.importorskip("numpy")
    _stage()
    many = np.random.default_rng(1).random((200_000, 3))
    c = _picker(gizmo_points=lambda node, gizmo: many,
                gizmo_picked=lambda node, gizmo: np.arange(5, 10))

    points = chunk_gizmo.handle_points(c, "pick")
    assert len(points) == 200_000
    assert np.allclose(np.asarray(points), many, atol=1e-6)
    assert list(chunk_gizmo.picked_points(c, "pick")) == [5, 6, 7, 8, 9]


def _soft_picker():
    c = chunk.Chunk("SoftPicker")
    c.add_param(chunk.LineEdit("prim_path", "Mesh", default_value="/World/Quad",
                               flags=ChunkFlags.ParamFlags.LABELED))
    c.add_param(chunk.LineEdit("group", "Group", default_value="points 1"))
    c.add_param(chunk.Slider("radius", "Radius", default_value=0.5, min_value=0.0, max_value=10.0))
    c._config = ChunkConfig(module="soft_picker", gizmos=[
        chunk.Gizmo("pick", type="points", anchor="prim_path", driver=["group", "radius"]),
    ])
    attach_stub_module(c)
    return c


def test_a_points_handle_may_drive_a_falloff_radius() -> None:
    _stage()
    c = _soft_picker()

    assert chunk_gizmo.falloff_radius(c, "pick") == pytest.approx(0.5)
    assert chunk_gizmo.apply_falloff(c, "pick", 2.5)
    assert c.get_param("radius").value == pytest.approx(2.5)
    assert c.get_param("group").value == "points 1"  # the pick is kept


def test_a_pick_keeps_the_falloff_and_a_radius_never_goes_below_zero() -> None:
    _stage()
    c = _soft_picker()

    chunk_gizmo.apply_points(c, "pick", [0, 3])
    assert c.get_param("group").value == "points 0 3"
    assert c.get_param("radius").value == pytest.approx(0.5)
    chunk_gizmo.apply_falloff(c, "pick", -1.0)
    assert c.get_param("radius").value == pytest.approx(0.0)


def test_without_a_second_param_there_is_no_falloff() -> None:
    _stage()
    c = _picker()

    assert chunk_gizmo.falloff_radius(c, "pick") is None
    assert not chunk_gizmo.apply_falloff(c, "pick", 1.0)


def test_the_chunk_can_show_its_edges_with_the_dots() -> None:
    _stage()
    c = _picker(gizmo_edges=lambda node, gizmo: (SQUARE, [(0, 1), (1, 2), (2, 3), (3, 0)]))

    points, pairs = chunk_gizmo.handle_edges(c, "pick")
    assert len(points) == 4 and list(pairs) == [0, 1, 1, 2, 2, 3, 3, 0]
    assert chunk_gizmo.handle_edges(_picker(), "pick") is None


def test_a_points_handle_can_show_its_faces_as_triangles() -> None:
    """The faces its dots and edges hide behind: a quad and a triangle, fanned into three."""
    _stage()
    c = _picker(gizmo_faces=lambda node, gizmo: ([*SQUARE, (0.5, 2.0, 0.0)], [4, 3], [0, 1, 2, 3, 3, 2, 4]))

    points, corners = chunk_gizmo.handle_faces(c, "pick")
    assert len(points) == 5
    assert list(corners) == [0, 1, 2, 0, 2, 3, 3, 2, 4]
    assert chunk_gizmo.handle_faces(_picker(), "pick") is None


def test_fan_triangles_leaves_out_faces_of_fewer_than_three_corners() -> None:
    assert chunk_gizmo.fan_triangles([2, 5], [7, 8, 0, 1, 2, 3, 4]) == [0, 1, 2, 0, 2, 3, 0, 3, 4]
