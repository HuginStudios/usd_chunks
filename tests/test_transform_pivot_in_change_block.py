"""A Transform made with its pivot and its rotation at once turns about that pivot, in a change block too.

Moving the pivot of a Transform that is in the scene keeps the object where it is: translate takes up the
difference. Inside a change block the pivot sliders' callbacks wait for the block to end, so they ran with the
rotation already set and shifted translate as though the pivot had been dragged under it. A drop scene that
placed parts that way put a mallet drawn 7.7 m from its own origin 10 m away, off the floor.

The line between giving a pivot and moving it is the chunk joining the scene, not its first cook: a lazy Scene
has not cooked when a script moves the pivot, and with the open cache on a reopened chunk never cooks at all.
"""
from __future__ import annotations

import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks import Scene, chunk, cook_cache, open_cache
from usd_chunks.gizmo import runtime as chunk_gizmo


@pytest.fixture
def scene():
    with Scene(host_name="pytest") as scene:
        yield scene


@pytest.fixture
def cached(monkeypatch, tmp_path):
    """The open cache on, as users have it (conftest turns it off for every test).

    Returns the names of the chunks whose result a reopen read back, without cooking them.
    """
    monkeypatch.setenv(open_cache.ENV, "1")
    monkeypatch.setenv(cook_cache.ENV, "1")
    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv("USD_CHUNK_AUTO_INSTALL", "0")
    read_back = []
    restored = open_cache.restored

    def spy(chunk_obj, *args, **kwargs):
        read_back.append(chunk_obj.name)
        return restored(chunk_obj, *args, **kwargs)

    monkeypatch.setattr(open_cache, "restored", spy)
    return read_back


def _make(scene):
    cube = scene.create.cube(prim_path="/thing")
    # The rotation before the pivot: the order a script's keyword arguments can come in.
    return scene.create.transform(cube, primpath_location="/thing", rz=90.0, tx=-4.0, px=5.0, py=0.0, pz=0.0)


def _world(scene) -> Gf.Matrix4d:
    prim = scene.get_stage().GetPrimAtPath("/thing")
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def _same(a: Gf.Matrix4d, b: Gf.Matrix4d) -> bool:
    return all(abs(a[i][j] - b[i][j]) < 1e-6 for i in range(4) for j in range(4))


@pytest.mark.parametrize("in_block", [False, True], ids=["one by one", "in a change block"])
def test_a_transform_made_with_its_pivot_turns_about_it(scene, in_block) -> None:
    if in_block:
        with chunk.change_block():
            place = _make(scene)
    else:
        place = _make(scene)
    scene.set_output(place)

    assert place.get_param("tx").value == pytest.approx(-4.0)
    assert tuple(_world(scene).Transform(Gf.Vec3d(5.0, 0.0, 0.0))) == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)


def test_moving_the_pivot_of_a_made_transform_still_keeps_the_object_in_place(scene) -> None:
    with chunk.change_block():
        place = _make(scene)
    scene.set_output(place)
    before = _world(scene)

    scene.set(place, px=2.0)
    scene.set_output(place)

    assert _same(before, _world(scene))
    assert place.get_param("tx").value != pytest.approx(-4.0)       # translate took up the move


@pytest.mark.parametrize("lazy", [False, True], ids=["cooking as it goes", "lazy"])
def test_a_script_that_moves_the_pivot_builds_the_same_scene_lazy_or_not(lazy) -> None:
    """In a lazy Scene nothing has cooked yet when the script moves the pivot, and that is still a move."""
    with Scene(host_name="pytest", lazy=lazy) as scene:
        cube = scene.create.cube(prim_path="/thing")
        place = scene.create.transform(cube, primpath_location="/thing", rz=90.0)
        scene.set_output(place)

        scene.set(place, px=5.0)
        scene.cook(place)

        assert (place.get_param("tx").value, place.get_param("ty").value) == pytest.approx((-5.0, 5.0))
        assert tuple(_world(scene).Transform(Gf.Vec3d(1.0, 0.0, 0.0))) == pytest.approx((0.0, 1.0, 0.0), abs=1e-6)


def _move_the_slider(scene, place) -> None:
    scene.set(place, px=6.0)


def _drag_the_handle(scene, place) -> None:
    # The host hands over the world point under the mouse; (6, 0, 0) in the cube's own space.
    assert chunk_gizmo.apply_offset(place, "transform", _world(scene).Transform(Gf.Vec3d(6.0, 0.0, 0.0)))


def _center_the_pivot(scene, place) -> None:
    place.get_param("center_pivot").click()         # the cube's middle, wherever that is


@pytest.mark.parametrize("move, moved_to", [
    (_move_the_slider, (6.0, 0.0, 0.0)),
    (_drag_the_handle, (6.0, 0.0, 0.0)),
    (_center_the_pivot, None),
], ids=["slider", "handle", "Center Pivot"])
def test_moving_the_pivot_after_a_cached_reopen_keeps_the_object_in_place(cached, tmp_path, move, moved_to) -> None:
    """With the open cache on, a reopened Transform reads its result back and never cooks. Its first pivot move
    still starts from the saved pivot: the slider took it as a pivot being given and moved the prim; the handle
    and Center Pivot compensated from zero."""
    path = str(tmp_path / "pivot.usda")
    scene = Scene.new(path=path)
    cube = scene.create.cube(prim_path="/thing", name="Cube")
    scene.set_output(scene.create.transform(cube, primpath_location="/thing", rz=90.0, px=5.0, name="Place"))
    scene.save(path)
    open_cache.wait()

    scene = Scene.open(path)
    place = scene.get_chunk("Place")
    assert "Place" in cached                        # read back: its execute() never ran
    before = _world(scene)

    move(scene, place)
    scene.set_output(place)

    now = [place.get_param(name).value for name in ("px", "py", "pz")]
    if moved_to is None:
        assert now != pytest.approx((5.0, 0.0, 0.0))
    else:
        assert now == pytest.approx(moved_to)
    assert _same(before, _world(scene))
