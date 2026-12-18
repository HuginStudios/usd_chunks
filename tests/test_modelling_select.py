"""Select, Group Edit and Delete: picking writes named groups, and Delete keeps UVs and groups in step."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks import chunk_undo
from usd_chunks.chunk_script import Scene
from usd_chunks.gizmo import runtime as chunk_gizmo


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _group(stage, path):
    """(element, sorted indices) of a group: a GeomSubset, or for edges the mesh's edge attribute."""
    subset = UsdGeom.Subset(stage.GetPrimAtPath(path))
    if subset:
        return subset.GetElementTypeAttr().Get(), sorted(subset.GetIndicesAttr().Get())
    mesh_path, _, name = path.rpartition("/")
    attr = stage.GetPrimAtPath(mesh_path).GetAttribute(f"modelling:edges:{name}")
    assert attr and attr.HasAuthoredValue(), f"no group at {path}"
    return "edge", sorted(attr.Get())


def _mesh(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return mesh, list(mesh.GetFaceVertexCountsAttr().Get()), list(mesh.GetPointsAttr().Get())


def _top_face(stage, path):
    """The cube face whose points all sit at the top."""
    mesh, counts, points = _mesh(stage, path)
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    top_y = max(p[1] for p in points)
    start = 0
    for face, n in enumerate(counts):
        if all(abs(points[i][1] - top_y) < 1e-6 for i in indices[start : start + n]):
            return face
        start += n
    raise AssertionError("no top face")


def test_facing_up_picks_the_top_of_a_cube(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    select = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top")
    stage = scene.get_stage()

    top = _top_face(stage, "/cube")
    assert _group(stage, "/cube/top") == ("face", [top])
    assert "1 face" in select.get_param("readout").value
    # Shown on the mesh itself: the picked face orange, the rest the mesh's own colour.
    colours = _colours(stage, "/cube")
    assert colours.shape == (6, 3)
    assert np.allclose(colours[top], (1.0, 0.42, 0.0))
    assert not np.allclose(np.delete(colours, top, axis=0), (1.0, 0.42, 0.0))


def _colours(stage, path):
    """The mesh's displayColor values, (n, 3); empty when it has none."""
    value = UsdGeom.Gprim(stage.GetPrimAtPath(path)).GetDisplayColorPrimvar().ComputeFlattened()
    return np.asarray(value if value is not None else [], dtype=float).reshape(-1, 3)


def test_show_off_leaves_the_colour_alone(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    before = _colours(stage, "/cube")
    scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)
    assert np.allclose(_colours(stage, "/cube"), before)


def test_the_highlight_goes_once_a_chunk_below_changes_the_mesh(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    stage = scene.get_stage()
    before = _colours(stage, "/cube")
    pick = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top")
    again = scene.add("select_elements", pick, prim_path="/cube", picked="faces 0", group="other")
    assert np.allclose(_colours(stage, "/cube")[0], (1.0, 0.42, 0.0))
    assert (np.abs(_colours(stage, "/cube") - (1.0, 0.42, 0.0)).sum(axis=1) < 1e-6).sum() == 1  # only the newest
    scene.add("delete_elements", again, prim_path="/cube", group="other")
    after = _colours(stage, "/cube")
    assert after.shape == before.shape  # the cube's own colour (here, none) is back
    assert np.allclose(after, before)


def test_a_box_picks_the_points_inside_it(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    scene.add("select_elements", cube, prim_path="/cube", method="Box", element="Points", group="upper",
              py=2.0, ny=-0.5, px=2.0, nx=2.0, pz=2.0, nz=2.0)
    stage = scene.get_stage()
    _mesh_, _counts, points = _mesh(stage, "/cube")

    element, ids = _group(stage, "/cube/upper")
    assert element == "point"
    assert ids == sorted(i for i, p in enumerate(points) if p[1] > 0.5)


def test_a_sphere_picks_by_distance_from_its_centre(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=5, dimy1=5)
    scene.add("select_elements", grid, prim_path="/grid", method="Sphere", element="Points", group="middle",
              sphere_radius=0.1)
    element, ids = _group(scene.get_stage(), "/grid/middle")
    assert element == "point" and len(ids) == 1  # the one point at the centre


def test_typed_numbers_and_edges_are_picked(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=4, dimy1=4)
    select = scene.add("select_elements", grid, prim_path="/grid", picked="faces 0-2 5")
    stage = scene.get_stage()
    assert _group(stage, "/grid/selected") == ("face", [0, 1, 2, 5])

    select.get_param("group").value = "rails"
    select.get_param("picked").value = "edges 0/1"
    select.get_param("element").value = "Edges"
    element, ids = _group(stage, "/grid/rails")
    assert element == "edge" and ids == [0, 1]
    assert not stage.GetPrimAtPath("/grid/rails")  # an attribute, not a GeomSubset


def test_a_bad_pick_reports_and_does_not_raise(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    select = scene.add("select_elements", grid, prim_path="/grid", picked="nosuchgroup")
    assert "no group called 'nosuchgroup'" in select.get_param("readout").value
    select.get_param("picked").value = "faces 9999"
    assert "past the last one" in select.get_param("readout").value


def test_nothing_picked_yet_writes_an_empty_group(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    scene.add("select_elements", grid, prim_path="/grid")
    assert _group(scene.get_stage(), "/grid/selected") == ("face", [])


def test_no_mesh_is_not_an_error(scene):
    select = scene.add("select_elements")
    assert select.get_param("readout").value == "pick a mesh"


def _click(select, world_point):
    """What the viewport brush does for one click: open the bracket, one sample, close it."""
    select.start_gizmo()
    chunk_gizmo.apply_stroke(select, "pick", [(Gf.Vec3d(*world_point), 1.0, Gf.Vec3d(0, 1, 0))])
    select.stop_gizmo()


def test_clicking_a_face_adds_it_and_is_one_undo_step(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3, width1=2.0, height2=2.0)
    select = scene.add("select_elements", grid, prim_path="/grid")
    stage = scene.get_stage()
    undo = chunk_undo.UndoStack(stage)
    try:
        undo.note_input()
        _click(select, (-0.5, 0.0, -0.5))
        first = select.get_param("picked").value
        assert first.startswith("faces ")
        assert len(_group(stage, "/grid/selected")[1]) == 1

        undo.note_input()
        _click(select, (0.5, 0.0, 0.5))
        assert len(_group(stage, "/grid/selected")[1]) == 2

        assert undo.undo()
        assert select.get_param("picked").value == first
        assert undo.redo()
        assert len(_group(stage, "/grid/selected")[1]) == 2
    finally:
        undo.close()


def test_remove_mode_takes_a_clicked_face_away(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3, width1=2.0, height2=2.0)
    select = scene.add("select_elements", grid, prim_path="/grid", picked="faces 0-3")
    select.get_param("pick_mode").value = "Remove"
    before = _group(scene.get_stage(), "/grid/selected")[1]
    _click(select, (-0.5, 0.0, -0.5))
    after = _group(scene.get_stage(), "/grid/selected")[1]
    assert len(after) == len(before) - 1


def test_a_changed_mesh_above_warns_that_picked_numbers_may_be_wrong(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    select = scene.add("select_elements", grid, prim_path="/grid")
    _click(select, (0.0, 0.0, 0.0))
    assert "changed" not in select.get_param("readout").value
    grid.get_param("dimx1").value = 6
    assert "changed since the pick" in select.get_param("readout").value


def test_a_field_picks_where_a_primvar_is_in_range(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    # rest is a vertex primvar every Mesh writes: pick the points whose rest y is above 0.5.
    stage = scene.get_stage()
    points = _mesh(stage, "/cube")[2]
    scene.add("select_elements", cube, prim_path="/cube", method="Field", element="Points", field="rest",
              field_min=0.3, field_max=10.0)
    expected = sorted(i for i, p in enumerate(points) if (p[0] + p[1] + p[2]) / 3 >= 0.3)
    assert _group(stage, "/cube/selected") == ("point", expected)


@pytest.mark.parametrize(
    ("operation", "b", "expected"),
    [
        ("Add", "faces 3", [0, 1, 3]),
        ("Subtract", "faces 1", [0]),
        ("Intersect", "faces 1 2", [1]),
        ("Invert", "", [2, 3]),
    ],
)
def test_group_edit_combines_groups(scene, operation, b, expected):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    select = scene.add("select_elements", grid, prim_path="/grid", group="a", picked="faces 0 1")
    scene.add("group_edit", select, prim_path="/grid", group_a="a", operation=operation, group_b=b, group="out")
    assert _group(scene.get_stage(), "/grid/out") == ("face", expected)


def test_group_edit_grows_and_shrinks_by_rings(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=6, dimy1=6)  # 5 x 5 faces
    select = scene.add("select_elements", grid, prim_path="/grid", group="a", picked="faces 12")
    edit = scene.add("group_edit", select, prim_path="/grid", group_a="a", operation="Grow", group="out")
    stage = scene.get_stage()
    assert len(_group(stage, "/grid/out")[1]) == 5  # the middle face and the four across its edges

    edit.get_param("steps").value = 2
    assert len(_group(stage, "/grid/out")[1]) == 13

    edit.get_param("operation").value = "Shrink"
    select.get_param("picked").value = "*"
    edit.get_param("steps").value = 1
    assert len(_group(stage, "/grid/out")[1]) == 9  # the 3 x 3 inside the border


def test_delete_removes_faces_and_keeps_uvs_and_groups_in_step(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)  # 4 faces, 9 points
    pick = scene.add("select_elements", grid, prim_path="/grid", group="gone", picked="faces 0")
    keep = scene.add("select_elements", pick, prim_path="/grid", group="last", picked="faces 3")
    scene.add("delete_elements", keep, prim_path="/grid", group="gone")
    stage = scene.get_stage()
    mesh, counts, points = _mesh(stage, "/grid")

    assert counts == [4, 4, 4]
    assert len(points) == 8  # the corner point only the deleted face used is gone
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    assert len(st.ComputeFlattened()) == 12  # one per face corner left
    assert _group(stage, "/grid/last") == ("face", [2])  # face 3 is now face 2
    assert _group(stage, "/grid/gone") == ("face", [])


def test_delete_keep_only_and_hide(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="faces 1 2")
    delete = scene.add("delete_elements", pick, prim_path="/grid", keep=True)
    stage = scene.get_stage()
    assert _mesh(stage, "/grid")[1] == [4, 4]

    delete.get_param("how").value = "Hide"
    mesh, counts, _points = _mesh(stage, "/grid")
    assert counts == [4, 4, 4, 4]
    assert list(mesh.GetHoleIndicesAttr().Get()) == [0, 3]


def test_delete_with_nothing_picked_leaves_the_mesh_alone(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    pick = scene.add("select_elements", grid, prim_path="/grid")
    delete = scene.add("delete_elements", pick, prim_path="/grid")
    assert _mesh(scene.get_stage(), "/grid")[1] == [4, 4, 4, 4]
    assert delete.get_param("readout").value == "nothing to delete"


def test_clear_empties_the_pick(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    select = scene.add("select_elements", grid, prim_path="/grid", picked="faces 0 1")
    select.get_param("clear").click()
    assert select.get_param("picked").value == ""
    assert _group(scene.get_stage(), "/grid/selected") == ("face", [])


def test_a_second_pick_over_a_colour_a_chunk_blocked_does_not_crash(scene):
    """Delete blocks displayColor when there was none under a pick; a later pick read the block."""
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=4, dimy1=4)
    first = scene.add("select_elements", grid, prim_path="/grid", group="a", picked="faces 0")
    gone = scene.add("delete_elements", first, prim_path="/grid", group="a")
    second = scene.add("select_elements", gone, prim_path="/grid", group="b", picked="faces 1")
    last = scene.add("delete_elements", second, prim_path="/grid", group="b")
    assert last.get_param("readout").value == "deleted 1 face"
    assert len(_mesh(scene.get_stage(), "/grid")[1]) == 7


def test_rest_with_a_wrong_element_size_comes_out_as_one_value_per_point(scene):
    """Mesh writes rest with elementSize set to the point count; carried as is, it no longer fit."""
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="faces 0", show=False)
    scene.add("delete_elements", pick, prim_path="/grid", group="selected")
    mesh, _counts, points = _mesh(scene.get_stage(), "/grid")
    rest = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("rest")
    assert rest.GetElementSize() == 1
    assert len(rest.ComputeFlattened()) == len(points)


@pytest.mark.parametrize("name", ["face", "points", "edges", "all"])
def test_a_group_named_like_a_selection_word_is_that_group(scene, name):
    """A Select whose group was called 'face' (128 faces, said its readout) gave Inset nothing."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    pick = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group=name, show=False)
    inset = scene.add("inset", pick, prim_path="/cube", group=name, amount=0.1)
    assert inset.get_param("readout").value == "inset 1 face"
    assert len(_mesh(scene.get_stage(), "/cube")[1]) == 10


def test_a_selection_word_with_numbers_after_it_still_means_numbers(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=4, dimy1=4)
    pick = scene.add("select_elements", grid, prim_path="/grid", group="faces", picked="faces 0-3", show=False)
    again = scene.add("select_elements", pick, prim_path="/grid", group="b", picked="faces 5", show=False)
    assert _group(scene.get_stage(), "/grid/b") == ("face", [5])
    again.get_param("picked").value = "faces ^0"
    assert _group(scene.get_stage(), "/grid/b") == ("face", [])  # '^0' is a number too, not the group


def test_a_chunk_that_changes_nothing_logs_a_warning(scene, caplog):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    pick = scene.add("select_elements", grid, prim_path="/grid", group="none", show=False)
    with caplog.at_level("WARNING"):
        inset = scene.add("inset", pick, prim_path="/grid", group="none")
        moved = scene.add("move_points", inset, prim_path="/grid", group="none", ty=1.0)
        scene.add("extrude", moved, prim_path="/grid", group="nosuchgroup")
    assert inset.get_param("readout").value == "no faces to inset"
    assert moved.get_param("readout").value == "'none' has no points"
    text = caplog.text
    assert "no faces to inset" in text and "'none' has no points" in text and "no group called 'nosuchgroup'" in text


def test_a_box_away_from_the_origin_takes_negative_distances(scene):
    """+X 1.5 and -X -0.5: x from 0.5 to 1.5, a box that doesn't hold the origin."""
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=5, dimy1=5, width1=4.0, height2=4.0)
    box = scene.add("select_elements", grid, prim_path="/grid", method="Box", element="Points", group="side",
                    px=1.5, nx=-0.5, py=1.0, ny=1.0, pz=10.0, nz=10.0)
    assert all(box.get_param(n).min_value < 0 for n in ("px", "nx", "py", "ny", "pz", "nz"))  # so in the UI too
    _mesh_, _counts, points = _mesh(scene.get_stage(), "/grid")
    element, ids = _group(scene.get_stage(), "/grid/side")
    assert ids == sorted(i for i, p in enumerate(points) if 0.5 <= p[0] <= 1.5)
    assert ids and all(points[i][0] == pytest.approx(1.0) for i in ids)
