"""A material bound to a face group shows on those faces.

Renderers read a GeomSubset's binding only when the subset is in the 'materialBind' family.
Select Elements and Edit Mesh write their groups with no family, so a Preview Surface bound to
a group (a creature's cheeks in its body mesh) was bound but never drawn.
"""

from __future__ import annotations

from pxr import UsdGeom, UsdShade

from usd_chunks import Scene


def test_a_preview_surface_on_a_face_group_puts_it_in_the_material_bind_family() -> None:
    with Scene() as scene:
        cube = scene.create.mesh(mesh_type="cube", prim_path="/cube")
        top = scene.create.select_elements(cube, prim_path="/cube", method="Facing", group="top", show=False)
        scene.create.preview_surface(top, primpath_location="/cube", diffuse_color=(0.5, 0.8, 0.7))
        scene.create.preview_surface(top, primpath_location="/cube/top", diffuse_color=(1, 0.5, 0.6))
        stage = scene.get_stage()
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/cube"))
        bound = UsdShade.MaterialBindingAPI(mesh).GetMaterialBindSubsets()
        assert [s.GetPrim().GetName() for s in bound] == ["top"]
        top_material = UsdShade.MaterialBindingAPI(bound[0].GetPrim()).ComputeBoundMaterial()[0]
        mesh_material = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]
        assert top_material and top_material.GetPath() != mesh_material.GetPath()


def test_a_group_already_in_a_family_keeps_it() -> None:
    with Scene() as scene:
        stage = scene.get_stage()
        mesh = UsdGeom.Mesh.Define(stage, "/m")
        subset = UsdGeom.Subset.Define(stage, "/m/part")
        subset.CreateFamilyNameAttr("partition")
        scene.create.preview_surface(primpath_location="/m/part", diffuse_color=(1, 0, 0))
        assert subset.GetFamilyNameAttr().Get() == "partition"
