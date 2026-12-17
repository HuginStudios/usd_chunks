"""Separate splits a group of faces off into its own mesh prim, or each piece into one."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _mesh(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    assert mesh, f"no mesh at {path}"
    return (np.asarray(mesh.GetPointsAttr().Get(), dtype=float), list(mesh.GetFaceVertexCountsAttr().Get()),
            list(mesh.GetFaceVertexIndicesAttr().Get()))


def test_the_group_moves_to_its_own_mesh_with_its_uvs_and_groups(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    uvs = scene.add("uv_project", cube, prim_path="/cube")
    top = scene.add("select_elements", uvs, prim_path="/cube", method="Facing", group="top", show=False)
    node = scene.add("separate", top, prim_path="/cube", group="top")
    stage = scene.get_stage()

    _points, counts, _indices = _mesh(stage, "/cube")
    assert len(counts) == 5
    points, counts, indices = _mesh(stage, "/cube_top")
    assert counts == [4] and len(points) == 4 and np.allclose(points[:, 1], 1.0)
    st = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/cube_top")).GetPrimvar("st")
    assert st and len(st.ComputeFlattened()) == 4  # one UV per corner, carried
    assert sorted(UsdGeom.Subset(stage.GetPrimAtPath("/cube_top/top")).GetIndicesAttr().Get()) == [0]
    assert node.get_param("readout").value == "moved 1 face to /cube_top"


def test_keep_in_mesh_copies_instead(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    top = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)
    scene.add("separate", top, prim_path="/cube", group="top", dest_path="/lid", keep=True)
    stage = scene.get_stage()
    assert len(_mesh(stage, "/cube")[1]) == 6
    assert len(_mesh(stage, "/lid")[1]) == 1


def test_each_piece_becomes_its_own_mesh(scene):
    """Faces 0-1 touch, face 3 stands alone: two planks."""
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=5, dimy1=2, width1=4.0)
    pick = scene.add("select_elements", grid, prim_path="/grid", group="planks", picked="faces 0 1 3", show=False)
    node = scene.add("separate", pick, prim_path="/grid", group="planks", dest_path="/Ship/planks", each_piece=True)
    stage = scene.get_stage()
    assert stage.GetPrimAtPath("/Ship").GetTypeName() == "Xform"
    assert stage.GetPrimAtPath("/Ship/planks").GetTypeName() == "Xform"
    assert len(_mesh(stage, "/Ship/planks/planks_00")[1]) == 2
    assert len(_mesh(stage, "/Ship/planks/planks_01")[1]) == 1
    assert len(_mesh(stage, "/grid")[1]) == 1  # face 2, left behind
    assert node.get_param("readout").value == "moved 3 faces to 2 pieces under /Ship/planks"


def test_the_new_mesh_keeps_the_transform_and_material(scene):
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/part")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 5, 2])
    mesh.AddTranslateOp().Set(Gf.Vec3d(0, 3, 0))
    material = UsdShade.Material.Define(stage, "/mat")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    scene.add("separate", prim_path="/part", group="faces 1", dest_path="/part_b")

    part_b = stage.GetPrimAtPath("/part_b")
    assert UsdGeom.Xformable(part_b).GetLocalTransformation().ExtractTranslation() == Gf.Vec3d(0, 3, 0)
    bound = UsdShade.MaterialBindingAPI(part_b).ComputeBoundMaterial()[0]
    assert bound and bound.GetPath() == Sdf.Path("/mat")
    assert len(_mesh(stage, "/part")[1]) == 1


def test_a_chunk_below_can_work_on_the_new_mesh(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    top = scene.add("select_elements", cube, prim_path="/cube", method="Facing", group="top", show=False)
    split = scene.add("separate", top, prim_path="/cube", group="top", dest_path="/lid")
    scene.add("move_points", split, prim_path="/lid", group="", ty=0.5)
    assert np.allclose(_mesh(scene.get_stage(), "/lid")[0][:, 1], 1.5)


@pytest.mark.parametrize("dest", ["/cube", "/cube/inside", "not a path"])
def test_a_destination_on_or_under_the_mesh_is_refused(scene, dest):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    node = scene.add("separate", cube, prim_path="/cube", group="faces 0", dest_path=dest)
    assert "can't be the new prim" in node.get_param("readout").value
    assert len(_mesh(scene.get_stage(), "/cube")[1]) == 6


# -- Split Along: a mesh split along a knife line --------------------------------------------


def _cut_grid(scene, z=0.3):
    """A 4 x 4 grid of faces, cut edge to edge along z = 0.3 by Knife Cut ('cut_edges')."""
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=5, dimy1=5, width1=4.0, height2=4.0)
    return scene.add("knife_cut", grid, prim_path="/grid", line=f"-2.5 0 {z}; 2.5 0 {z}")


def test_split_along_takes_the_whole_side_a_rough_pick_touches(scene):
    knife = _cut_grid(scene)
    # One face on the far side of the line, and one split face's piece beyond it: the whole side comes.
    pick = scene.add("select_elements", knife, prim_path="/grid", method="Box", group="rough", show=False,
                     px=2.0, nx=2.0, py=1.0, ny=1.0, pz=2.0, nz=-1.5)
    node = scene.add("separate", pick, prim_path="/grid", group="rough", split_along="cut_edges",
                     dest_path="/grid_far")
    stage = scene.get_stage()
    far, _counts, _indices = _mesh(stage, "/grid_far")
    near, _counts, _indices = _mesh(stage, "/grid")
    assert np.isclose(far[:, 2].min(), 0.3) and np.isclose(far[:, 2].max(), 2.0)
    assert np.isclose(near[:, 2].max(), 0.3) and np.isclose(near[:, 2].min(), -2.0)
    assert node.get_param("readout").value.startswith("moved")


def test_split_along_with_each_piece_splits_the_mesh_in_two(scene):
    knife = _cut_grid(scene)
    scene.add("separate", knife, prim_path="/grid", group="*", split_along="cut_edges", dest_path="/halves",
              each_piece=True)
    stage = scene.get_stage()
    a, _c, _i = _mesh(stage, "/halves/halves_00")
    b, _c, _i = _mesh(stage, "/halves/halves_01")
    sides = sorted([(a[:, 2].min(), a[:, 2].max()), (b[:, 2].min(), b[:, 2].max())])
    assert np.allclose(sides, [(-2.0, 0.3), (0.3, 2.0)])
    assert not stage.GetPrimAtPath("/halves/halves_02")


def test_split_along_a_missing_edge_group_says_so(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    node = scene.add("separate", grid, prim_path="/grid", group="*", split_along="cut_edges")
    assert "no edge group 'cut_edges'" in node.get_param("readout").value
    assert not scene.get_stage().GetPrimAtPath("/grid_all")
