"""Keys on a `points` handle: Blender's E, S, R, K over the picked dots.

The chunk says which keys its handle answers (gizmo_keys). A key pressed in the viewport goes
to gizmo_key, which makes its change and answers what the mouse drags now; each move writes
through apply_key, and end_key says whether the drag was kept (gizmo_key_done).
"""
from __future__ import annotations

import pytest

from usd_chunks import chunk
from usd_chunks.chunk_core import ChunkConfig, ChunkFlags
from usd_chunks.gizmo import runtime as chunk_gizmo
from chunk_stubs import attach_stub_module
from test_chunk_gizmo_points import _stage


def _keyed(**hooks):
    c = chunk.Chunk("Keyed")
    c.add_param(chunk.LineEdit("prim_path", "Mesh", default_value="/World/Quad",
                               flags=ChunkFlags.ParamFlags.LABELED))
    c.add_param(chunk.LineEdit("group", "Group", default_value=""))
    c.add_param(chunk.Slider("distance", "Distance", default_value=0.0, min_value=-10.0, max_value=10.0))
    for n in ("tx", "ty", "tz"):
        c.add_param(chunk.Slider(n, n, default_value=0.0, min_value=-10.0, max_value=10.0))
    c.add_param(chunk.LineEdit("line", "Line", default_value=""))
    c._config = ChunkConfig(module="keyed", gizmos=[
        chunk.Gizmo("pick", type="points", anchor="prim_path", driver=["group"]),
    ])
    attach_stub_module(c, **hooks)
    return c


def test_no_hook_answers_no_keys() -> None:
    _stage()
    c = _keyed()
    assert chunk_gizmo.handle_keys(c, "pick") == []
    assert chunk_gizmo.press_key(c, "pick", "E") is None


def test_the_keys_come_back_upper_case() -> None:
    _stage()
    c = _keyed(gizmo_keys=lambda node, gizmo: ["e", "s"])
    assert chunk_gizmo.handle_keys(c, "pick") == ["E", "S"]


def test_a_key_makes_its_change_and_says_what_the_mouse_drags() -> None:
    _stage()
    seen = []

    def gizmo_key(node, gizmo, key):
        seen.append(key)
        node.get_param("group").value = "faces 0"
        return {"kind": "distance", "params": ["distance"], "origin": (0.5, 0.5, 0), "axis": (0, 0, 1),
                "label": "Extrude", "keys": ["x"]}

    c = _keyed(gizmo_key=gizmo_key)
    drag = chunk_gizmo.press_key(c, "pick", "e")
    assert seen == ["E"]
    assert c.get_param("group").value == "faces 0"
    assert drag == {"kind": "distance", "params": ("distance",), "label": "Extrude", "keys": ["X"],
                    "origin": (0.5, 0.5, 0.0), "axis": (0.0, 0.0, 1.0), "start": 0.0}


def test_a_drag_naming_a_param_the_chunk_lacks_fails_at_the_key() -> None:
    _stage()
    c = _keyed(gizmo_key=lambda node, gizmo, key: {"kind": "distance", "params": ["nope"]})
    with pytest.raises(ValueError, match="nope"):
        chunk_gizmo.press_key(c, "pick", "E")


def test_an_unknown_kind_fails() -> None:
    _stage()
    c = _keyed(gizmo_key=lambda node, gizmo, key: {"kind": "spin", "params": ["distance"]})
    with pytest.raises(ValueError, match="kind"):
        chunk_gizmo.press_key(c, "pick", "E")


def test_a_number_goes_into_the_param() -> None:
    _stage()
    c = _keyed()
    chunk_gizmo.apply_key(c, "pick", ("distance",), 0.75)
    assert c.get_param("distance").value == pytest.approx(0.75)


def test_a_vector_goes_one_part_per_param() -> None:
    _stage()
    c = _keyed()
    chunk_gizmo.apply_key(c, "pick", ("tx", "ty", "tz"), (1.0, 2.0, 3.0))
    assert [c.get_param(n).value for n in ("tx", "ty", "tz")] == pytest.approx([1.0, 2.0, 3.0])


def test_text_goes_into_the_param() -> None:
    _stage()
    c = _keyed()
    chunk_gizmo.apply_key(c, "pick", ("line",), "0 0 0; 1 1 0")
    assert c.get_param("line").value == "0 0 0; 1 1 0"


def test_inside_a_drag_the_last_value_lands_by_release() -> None:
    _stage()
    c = _keyed()
    c.start_gizmo()
    for d in (0.1, 0.2, 0.3):
        chunk_gizmo.apply_key(c, "pick", ("distance",), d)
    c.stop_gizmo()
    assert c.get_param("distance").value == pytest.approx(0.3)


@pytest.mark.parametrize("accepted", [True, False])
def test_end_key_tells_the_chunk_whether_it_was_kept(accepted) -> None:
    _stage()
    seen = []
    c = _keyed(gizmo_key_done=lambda node, gizmo, key, kept: seen.append((gizmo, key, kept)))
    chunk_gizmo.end_key(c, "pick", "e", accepted)
    assert seen == [("pick", "E", accepted)]


def test_a_rotate_drag_drives_three_angles_about_an_optional_axis() -> None:
    _stage()
    c = _keyed(gizmo_key=lambda node, gizmo, key: {"kind": "rotate", "params": ["tx", "ty", "tz"],
                                                    "start": (0, 10, 0)})
    drag = chunk_gizmo.press_key(c, "pick", "R")
    assert drag["axis"] is None and drag["start"] == (0.0, 10.0, 0.0)
    c = _keyed(gizmo_key=lambda node, gizmo, key: {"kind": "rotate", "params": ["tx"]})
    with pytest.raises(ValueError, match="three"):
        chunk_gizmo.press_key(c, "pick", "R")


def _turn(euler):
    from pxr import Gf
    x, y, z = euler
    return Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), x) * Gf.Rotation(Gf.Vec3d(0, 1, 0), y)
                                   * Gf.Rotation(Gf.Vec3d(0, 0, 1), z))


@pytest.mark.parametrize("start", [(0.0, 0.0, 0.0), (20.0, -35.0, 50.0), (-70.0, 10.0, 130.0)])
@pytest.mark.parametrize("axis", [(0.0, 0.0, 1.0), (1.0, 2.0, -0.5)])
def test_rotate_euler_turns_after_the_start(start, axis) -> None:
    from pxr import Gf
    turned = chunk_gizmo.rotate_euler(start, axis, 33.0)
    want = _turn(start) * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*axis), 33.0))
    got = _turn(turned)
    for i in range(3):
        for j in range(3):
            assert got[i][j] == pytest.approx(want[i][j], abs=1e-9)
    assert chunk_gizmo.rotate_euler(start, axis, 0.0) == pytest.approx(start)


def test_the_keys_by_chunk_prim_path_as_a_host_asks(monkeypatch) -> None:
    # A viewport host knows the handle by its chunk prim, not the chunk object.
    _stage()
    c = _keyed(gizmo_keys=lambda node, gizmo: ["e"])
    monkeypatch.setattr(chunk_gizmo, "chunk_at_prim_path",
                        lambda path: c if str(path) == "/chunks/Keyed" else None)
    assert chunk_gizmo.handle_keys("/chunks/Keyed", "pick") == ["E"]
    assert chunk_gizmo.handle_keys("/nowhere", "pick") == []


def test_a_hovered_dot_shows_the_chunks_lines_flat() -> None:
    np = pytest.importorskip("numpy")
    _stage()
    seen = []

    def gizmo_hover(node, gizmo, index):
        seen.append(index)
        return np.array([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]])

    c = _keyed(gizmo_hover=gizmo_hover)
    lines = chunk_gizmo.hover_lines(c, "pick", 3)
    assert seen == [3] and len(lines) == 4 and tuple(lines[1]) == (1.0, 0.0, 0.0)


def test_no_hover_hook_or_a_failing_one_shows_nothing() -> None:
    _stage()
    assert chunk_gizmo.hover_lines(_keyed(), "pick", 0) is None
    assert chunk_gizmo.hover_lines(_keyed(gizmo_hover=lambda node, gizmo, index: 1 / 0), "pick", 0) is None
    lists = _keyed(gizmo_hover=lambda node, gizmo, index: [[(0, 0, 0), (0, 0, 1)]])
    assert len(chunk_gizmo.hover_lines(lists, "pick", 0)) == 2
