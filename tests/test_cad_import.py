"""CAD Import: the structure a converter is actually judged on.

Turning B-rep into triangles is the easy half, and every converter does it. What separates
a useful CAD import from a dump of meshes is what survives the trip -- the assembly tree,
which components are the same part placed twice, and the colours that are the only material
intent a STEP file carries. Those are what these pin.

The reading tests build their own STEP file with OCCT's own writer rather than committing a
binary fixture: the file is then small, readable, regenerable, and -- the point -- authored
with known names, a known colour and a part deliberately placed twice, so an assertion about
instancing is an assertion about something we put there on purpose.

The authoring tests need no OCP at all. The USD half of this chunk is reachable without the
wheel, and it is the half with the composition rules in it, so it is tested unconditionally.
"""

from __future__ import annotations

import importlib
import math
import shutil
from collections import Counter

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from usd_chunks import Scene, chunk, cook_cache, sdf_authoring

try:
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeSphere,
    )
    from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool
except ImportError:  # cadquery-ocp is optional; step_file skips before it needs these
    pass

ci = importlib.import_module("chunks.modelling.cad_import")

needs_ocp = pytest.mark.skipif(not ci._HAS_OCP, reason="needs cadquery-ocp")


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------


def _cube_proto(name="part", colour=(0.5, 0.5, 0.5), faces=6, uvs=True):
    """A stand-in tessellated part: `faces` triangles, one colour, no real geometry.

    The authoring half never looks at where the points are, only at how many arrays there
    are and what is authored around them, so a plausible shape would only be scenery.
    """
    points = [Gf.Vec3f(i, 0.0, 0.0) for i in range(faces * 3)]
    indices = list(range(faces * 3))
    return ci._Proto(
        name=name,
        points=points,
        counts=[3] * faces,
        indices=indices,
        face_colors=[colour] * faces,
        uvs=[Gf.Vec2f(i * 0.5, i * 0.25) for i in range(faces * 3)] if uvs else [],
    )


def _author(stage, scene_protos, roots, instance=True, scale=1.0, keep_hierarchy=True,
            texture_size=0.0):
    """Run the chunk's authoring half the way execute() does, and hand back the counters."""
    root = Sdf.Path("/Asset")
    stage.DefinePrim(root, "Xform")
    scope = root.AppendChild("Prototypes")
    ci.prototype_scope(stage, scope)

    writer = sdf_authoring.Writer(stage)
    counters = {"parts": 0, "uses": [p.uses for p in scene_protos]}
    with Sdf.ChangeBlock():
        paths, taken = [], set()
        for proto in scene_protos:
            path = scope.AppendChild(ci._unique(proto.name, taken))
            ci._author_proto(writer, path, proto, scale, texture_size)
            paths.append(path)

        taken = set()
        if keep_hierarchy:
            for node in roots:
                ci._author_node(writer, root, node, paths, instance, scale, taken, counters)
        else:
            flat: list = []
            for node in roots:
                ci._flatten(node, Gf.Matrix4d(1.0), flat)
            for leaf in flat:
                ci._author_node(writer, root, leaf, paths, instance, scale, taken, counters)
    return counters


def _placed(name, proto, matrix=None, children=None):
    return ci._Node(
        name=name,
        matrix=matrix if matrix is not None else Gf.Matrix4d(1.0),
        proto=proto,
        children=list(children or []),
    )


# ---------------------------------------------------------------------------
# authoring -- no OCP required
# ---------------------------------------------------------------------------


def test_the_prototype_is_hidden_but_its_placements_are_not() -> None:
    """The shared copy must not render on its own -- only through its references.

    It is an ordinary prim, hidden by the scope above it. That the invisibility does *not*
    travel down the reference onto the placement is the whole reason it is authored there,
    so both halves are asserted together.
    """
    stage = Usd.Stage.CreateInMemory()
    proto = _cube_proto()
    proto.uses = 1
    _author(stage, [proto], [_placed("a", 0)])

    prim = stage.GetPrimAtPath("/Asset/Prototypes/part")
    assert prim.GetSpecifier() == Sdf.SpecifierDef
    assert not prim.IsAbstract()
    assert UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible
    assert stage.GetPrimAtPath("/Asset/Prototypes/part/mesh").IsA(UsdGeom.Mesh)

    placement = stage.GetPrimAtPath("/Asset/a")
    assert UsdGeom.Imageable(placement).ComputeVisibility() == UsdGeom.Tokens.inherited


def test_a_part_placed_twice_is_instanced_and_a_part_placed_once_is_not() -> None:
    """Instancing where it pays, and not where it only costs the ability to override."""
    stage = Usd.Stage.CreateInMemory()
    repeated, lonely = _cube_proto("repeated"), _cube_proto("lonely")
    repeated.uses, lonely.uses = 2, 1
    _author(stage, [repeated, lonely], [_placed("a", 0), _placed("b", 0), _placed("c", 1)])

    assert stage.GetPrimAtPath("/Asset/a").IsInstance()
    assert stage.GetPrimAtPath("/Asset/b").IsInstance()
    assert not stage.GetPrimAtPath("/Asset/c").IsInstance()


def test_instancing_off_still_shares_the_mesh_through_a_reference() -> None:
    """Turning instancing off buys back per-placement overrides, not a duplicated mesh."""
    stage = Usd.Stage.CreateInMemory()
    proto = _cube_proto()
    proto.uses = 2
    _author(stage, [proto], [_placed("a", 0), _placed("b", 0)], instance=False)

    assert not any(p.IsInstance() for p in stage.Traverse())
    for name in ("a", "b"):
        prim = stage.GetPrimAtPath(f"/Asset/{name}")
        assert prim.GetPrim().HasAuthoredReferences()
        assert stage.GetPrimAtPath(f"/Asset/{name}/mesh").IsA(UsdGeom.Mesh)


def test_a_placement_with_its_own_colour_is_not_instanced() -> None:
    """A per-placement colour cannot survive instancing, so the colour wins.

    Nothing inside an instance can be overridden, so authoring the override *and* marking
    the prim instanceable would silently drop the colour. Left un-instanced, both hold.
    """
    stage = Usd.Stage.CreateInMemory()
    proto = _cube_proto()
    proto.uses = 2
    plain = _placed("plain", 0)
    tinted = _placed("tinted", 0)
    tinted.color = (1.0, 0.0, 0.0)
    _author(stage, [proto], [plain, tinted])

    assert stage.GetPrimAtPath("/Asset/plain").IsInstance()
    assert not stage.GetPrimAtPath("/Asset/tinted").IsInstance()
    colour = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/Asset/tinted")).GetPrimvar("displayColor")
    assert tuple(colour.Get()[0]) == pytest.approx((1.0, 0.0, 0.0))


def test_flattening_keeps_every_part_where_it_was() -> None:
    """Dropping the hierarchy must move nothing -- the parent's transform is composed in."""
    child_matrix = Gf.Matrix4d().SetTranslate(Gf.Vec3d(1.0, 0.0, 0.0))
    parent_matrix = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), 90.0))
    tree = ci._Node(
        name="group", matrix=parent_matrix,
        children=[_placed("leaf", 0, child_matrix)],
    )

    nested = Usd.Stage.CreateInMemory()
    proto = _cube_proto()
    proto.uses = 1
    _author(nested, [proto], [tree])

    flat = Usd.Stage.CreateInMemory()
    proto_flat = _cube_proto()
    proto_flat.uses = 1
    _author(flat, [proto_flat], [tree], keep_hierarchy=False)

    assert flat.GetPrimAtPath("/Asset/leaf")
    assert not flat.GetPrimAtPath("/Asset/group")

    def world(stage, path):
        return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )

    nested_world = world(nested, "/Asset/group/leaf")
    flat_world = world(flat, "/Asset/leaf")
    for row in range(4):
        for col in range(4):
            assert nested_world[row][col] == pytest.approx(flat_world[row][col], abs=1e-9)


def test_one_colour_is_constant_and_several_become_uniform_plus_subsets() -> None:
    """A colour per face is the only material intent STEP carries, so it becomes bindable."""
    stage = Usd.Stage.CreateInMemory()
    plain = _cube_proto("plain", colour=(0.2, 0.3, 0.4), faces=4)
    mixed = _cube_proto("mixed", faces=4)
    mixed.face_colors = [(1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    plain.uses = mixed.uses = 1
    _author(stage, [plain, mixed], [_placed("a", 0), _placed("b", 1)])

    single = UsdGeom.PrimvarsAPI(
        stage.GetPrimAtPath("/Asset/Prototypes/plain/mesh")
    ).GetPrimvar("displayColor")
    assert single.GetInterpolation() == UsdGeom.Tokens.constant
    assert len(single.Get()) == 1

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/Prototypes/mixed/mesh"))
    many = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("displayColor")
    assert many.GetInterpolation() == UsdGeom.Tokens.uniform
    assert len(many.Get()) == 4

    # Findable on the prototype itself, which is the point of it being an ordinary prim
    # rather than a class: under a class every descendant is abstract and the default child
    # predicate hides the subsets from this very query.
    subsets = UsdGeom.Subset.GetAllGeomSubsets(mesh)
    assert len(UsdGeom.Subset.GetAllGeomSubsets(
        UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/b/mesh"))
    )) == 2
    assert len(subsets) == 2
    for subset in subsets:
        assert subset.GetFamilyNameAttr().Get() == "materialBind"
        assert subset.GetElementTypeAttr().Get() == UsdGeom.Tokens.face
    assert sorted(len(s.GetIndicesAttr().Get()) for s in subsets) == [2, 2]


def test_meshes_are_not_subdivided() -> None:
    """The default scheme would round off every edge the CAD kernel was told to keep."""
    stage = Usd.Stage.CreateInMemory()
    proto = _cube_proto()
    proto.uses = 1
    _author(stage, [proto], [_placed("a", 0)])

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/Prototypes/part/mesh"))
    assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none
    assert mesh.GetExtentAttr().Get() is not None


def test_sibling_names_never_collide() -> None:
    """Two CAD parts may share a name; two USD siblings may not."""
    taken: set = set()
    assert [ci._unique(n, taken) for n in ("bolt", "bolt", "bolt")] == ["bolt", "bolt_2", "bolt_3"]
    assert ci._unique("2 bad/name", set()).isidentifier()


def test_bounds_come_from_the_points_not_a_box_per_part() -> None:
    """A part turned 45 degrees: the box of its own corners, turned with it, reaches 1.41
    up where the part reaches 0.71, and Bottom Middle would then sit below the part."""
    proto = ci._Proto(name="tri", points=[Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)],
                      counts=[3], indices=[0, 1, 2], face_colors=[None])
    turned = (Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 45.0))
              * Gf.Matrix4d().SetTranslate(Gf.Vec3d(5, 0, 0)))
    bounds = ci._bounds(ci._Scene(protos=[proto], roots=[_placed("a", 0, matrix=turned)]))

    half = 0.5 ** 0.5
    assert bounds.GetMin() == pytest.approx(Gf.Vec3d(5 - half, 0, 0), abs=1e-6)
    assert bounds.GetMax() == pytest.approx(Gf.Vec3d(5 + half, half, 0), abs=1e-6)

    shift = ci._origin_shift(bounds, "Bottom Middle", 1)
    assert shift.ExtractTranslation() == pytest.approx(Gf.Vec3d(-5, 0, 0), abs=1e-6)
    assert ci._origin_shift(bounds, "As In File", 1) is None


def test_an_origin_that_is_not_a_menu_item_moves_nothing() -> None:
    """An @Node.param@ expression hands Origin its text as written, not as the menu item:
    "as in file" fell through to Centre."""
    bounds = Gf.Range3d(Gf.Vec3d(1, 1, 1), Gf.Vec3d(3, 3, 3))
    assert ci._origin_shift(bounds, "as in file", 1) is None
    assert ci._origin_shift(bounds, "", 1) is None
    assert ci._origin_shift(bounds, "Centre", 1).ExtractTranslation() == pytest.approx(Gf.Vec3d(-2, -2, -2))


def test_a_point_that_is_not_a_number_is_left_out_of_the_bounds() -> None:
    """One NaN point made the bounds NaN, and Origin then moved nothing, without a word."""
    nan = float("nan")
    proto = ci._Proto(name="tri", points=[Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 2, 3), Gf.Vec3f(nan, 0, 0)],
                      counts=[3], indices=[0, 1, 2], face_colors=[None])
    scene = ci._Scene(protos=[proto], roots=[_placed("a", 0), _placed("b", 0)])
    bounds = ci._bounds(scene)
    assert bounds.GetMin() == pytest.approx(Gf.Vec3d(0, 0, 0))
    assert bounds.GetMax() == pytest.approx(Gf.Vec3d(1, 2, 3))
    assert scene.non_finite == 2, "one bad point, placed twice"


# ---------------------------------------------------------------------------
# reading -- needs the OCCT wheel
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def step_file(tmp_path_factory):
    """A STEP assembly written by OCCT itself: two placements of one part, plus a red pin.

    Built in millimetres, which is what STEP files are overwhelmingly written in, so the
    unit conversion has something real to do.
    """
    pytest.importorskip("OCP", reason="needs cadquery-ocp")

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    doc = app.NewDocument(TCollection_ExtendedString("BinXCAF"), doc)[0]
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    bracket = shape_tool.AddShape(BRepPrimAPI_MakeBox(100.0, 50.0, 20.0).Shape(), False)
    pin = shape_tool.AddShape(BRepPrimAPI_MakeCylinder(20.0, 60.0).Shape(), False)
    TDataStd_Name.Set_s(bracket, TCollection_ExtendedString("Bracket"))
    TDataStd_Name.Set_s(pin, TCollection_ExtendedString("Pin"))
    color_tool.SetColor(
        pin, Quantity_Color(0.8, 0.1, 0.1, Quantity_TOC_RGB), XCAFDoc_ColorType.XCAFDoc_ColorSurf
    )

    def at(x, y, z):
        trsf = gp_Trsf()
        trsf.SetTranslation(gp_Vec(x, y, z))
        return TopLoc_Location(trsf)

    # A THIRD product, geometrically identical to the bracket but added separately, so it
    # gets its own PRODUCT in the file. This is how most CAD packages export a part used
    # several times, and XCAF has no way to know it is the same thing.
    twin = shape_tool.AddShape(BRepPrimAPI_MakeBox(100.0, 50.0, 20.0).Shape(), False)
    TDataStd_Name.Set_s(twin, TCollection_ExtendedString("Bracket_copy"))

    assembly = shape_tool.NewShape()
    TDataStd_Name.Set_s(assembly, TCollection_ExtendedString("Widget"))
    for label, name, where in (
        (bracket, "left", at(0, 0, 0)),
        (bracket, "right", at(200, 0, 0)),
        (pin, "pin", at(0, 0, 100)),
        (twin, "twin", at(0, 200, 0)),
    ):
        component = shape_tool.AddComponent(assembly, label, where)
        TDataStd_Name.Set_s(component, TCollection_ExtendedString(name))
    shape_tool.UpdateAssemblies()

    path = tmp_path_factory.mktemp("cad") / "widget.stp"
    writer = STEPCAFControl_Writer()
    writer.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs)
    writer.Write(str(path))
    return str(path)


@pytest.fixture(scope="module")
def widget(step_file):
    return ci._extract(step_file, ci._Settings(0.1, True, 30.0, False))


@needs_ocp
def test_the_assembly_tree_and_its_names_survive(widget) -> None:
    assert len(widget.roots) == 1
    root = widget.roots[0]
    assert root.name == "Widget"
    assert [child.name for child in root.children] == ["left", "right", "pin", "twin"]


@needs_ocp
def test_the_same_part_placed_twice_is_tessellated_once(widget) -> None:
    """The whole reason to read XCAF rather than the plain shape reader."""
    left, right = widget.roots[0].children[:2]
    assert left.proto == right.proto


@needs_ocp
def test_identical_geometry_exported_as_two_products_becomes_one_prototype(widget) -> None:
    """The case that actually decides whether instancing does anything on a real file.

    XCAF identity alone sees `Bracket` and `Bracket_copy` as two unrelated parts, because in
    the file they are. Only the geometry digest collapses them -- and on a real assembly that
    is the difference between instancing sixteen bolts and instancing none of them.
    """
    assert len(widget.protos) == 2  # the box (x3 placements) and the pin

    box = max(widget.protos, key=lambda proto: proto.uses)
    assert box.uses == 3

    left, right, _pin, twin = widget.roots[0].children
    assert left.proto == right.proto == twin.proto


def _proto_of(widget, name):
    node = next(n for n in widget.roots[0].children if n.name == name)
    return widget.protos[node.proto]


@needs_ocp
def test_colour_survives_the_round_trip(widget) -> None:
    pin_colours = {c for c in _proto_of(widget, "pin").face_colors if c is not None}
    assert len(pin_colours) == 1
    assert next(iter(pin_colours)) == pytest.approx((0.8, 0.1, 0.1), abs=1e-3)


@needs_ocp
def test_millimetres_in_metres_out(widget) -> None:
    """A 100 mm box is 0.1 in a metres stage, not 100 -- the commonest CAD import bug."""
    box = _proto_of(widget, "left")
    span = max(p[0] for p in box.points) - min(p[0] for p in box.points)
    assert span == pytest.approx(0.1, abs=1e-6)


@needs_ocp
def test_placements_keep_their_own_transforms(widget) -> None:
    left, right, pin, _twin = widget.roots[0].children
    assert left.matrix.ExtractTranslation() == pytest.approx(Gf.Vec3d(0, 0, 0), abs=1e-9)
    assert right.matrix.ExtractTranslation() == pytest.approx(Gf.Vec3d(0.2, 0, 0), abs=1e-6)
    assert pin.matrix.ExtractTranslation() == pytest.approx(Gf.Vec3d(0, 0, 0.1), abs=1e-6)


@needs_ocp
def test_faces_are_not_welded_together(widget) -> None:
    """Each B-rep face keeps its own vertices, which is what creases the edges for free.

    A welded box has 8 points. This one must have 24 -- six faces of four -- or a renderer
    averaging normals across the corners would round the box off.
    """
    box = _proto_of(widget, "left")
    assert len(box.points) == 24
    assert len(box.counts) == 12


@needs_ocp
def test_a_file_that_is_not_there_is_reported_not_raised() -> None:
    with pytest.raises(RuntimeError):
        ci._extract("no_such_file.stp", ci._Settings(0.1, True, 30.0, False))


# ---------------------------------------------------------------------------
# a mesh that passes a simulator's mesh checks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pointed(tmp_path_factory):
    """A ball and a cone. OCCT meshes a sphere's poles and a cone's tip with several nodes on
    one spot, and the triangles between them have no area."""
    pytest.importorskip("OCP", reason="needs cadquery-ocp")
    writer = STEPControl_Writer()
    writer.Transfer(BRepPrimAPI_MakeSphere(20.0).Shape(), STEPControl_StepModelType.STEPControl_AsIs)
    writer.Transfer(BRepPrimAPI_MakeCone(20.0, 0.0, 40.0).Shape(), STEPControl_StepModelType.STEPControl_AsIs)
    path = tmp_path_factory.mktemp("cad") / "pointed.stp"
    writer.Write(str(path))
    return ci._extract(str(path), ci._Settings(0.01, True, 20.0, False))


def _authored(proto, scale):
    """The prototype's mesh as `_author_mesh` writes it at *scale*: its points, its triangles'
    corners, and its st values and their interpolation (None, None with no UVs)."""
    stage = Usd.Stage.CreateInMemory()
    _author(stage, [proto], [_placed("a", 0)], scale=scale, texture_size=1.0)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/Asset/Prototypes/{ci._unique(proto.name, set())}/mesh"))
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    return (
        mesh.GetPointsAttr().Get(),
        [indices[i:i + 3] for i in range(0, len(indices), 3)],
        st.Get() if st else None,
        st.GetInterpolation() if st else None,
    )


def _flat(points, corners) -> list:
    """The triangles a float32 mesh check finds no area in: two corners on one spot, or a
    cross product that is zero. (Its length is not used: squaring underflows on a tiny one.)"""
    flat = []
    for a, b, c in corners:
        cross = Gf.Cross(points[b] - points[a], points[c] - points[a])
        if points[a] == points[b] or points[b] == points[c] or points[a] == points[c] or cross == Gf.Vec3f(0.0):
            flat.append((a, b, c))
    return flat


@needs_ocp
@pytest.mark.parametrize("scale", [1.0, 100.0, 1000.0, 1 / 0.0254, 3.7])
def test_no_triangle_without_area_and_no_unused_point(pointed, scale) -> None:
    """NVIDIA's asset validator warns on a face with no area and fails a mesh with a point
    no face uses. Area is measured as it measures it: float32, the corners in written order,
    on the mesh as authored, so at the stage's scale (100 in a centimetre stage, 1/0.0254 in an
    inch one). Its manifold rule is kept too: no point at the end of more than two open edges."""
    assert len(pointed.protos) == 2
    for proto in pointed.protos:
        points, corners, st, _interpolation = _authored(proto, scale)
        flat = _flat(points, corners)
        assert not flat, f"{len(flat)} triangles with no area"
        assert {i for abc in corners for i in abc} == set(range(len(points))), "a point no triangle uses"
        assert len(st) == (len(corners) * 3 if proto.uv_face_varying else len(points))
        assert len(proto.face_colors) == len(proto.counts)

        edges = Counter(tuple(sorted(edge)) for a, b, c in corners for edge in ((a, b), (b, c), (c, a)))
        open_ends = Counter(point for edge, faces in edges.items() if faces == 1 for point in edge)
        assert max(open_ends.values(), default=0) <= 2, "a point at the end of more than two open edges"


@needs_ocp
def test_a_node_no_triangle_uses_is_left_out() -> None:
    """Some flat faces in real STEP files come out of OCCT's mesher with boundary nodes no
    triangle uses. A face made by hand stands in for them: node 4 is in no triangle, and node
    5 sits on node 2, so the only triangle using it has no area."""
    triangulation = Poly_Triangulation(5, 2, True)
    for i, (x, y) in enumerate([(0, 0), (1, 0), (0, 1), (2, 2), (1, 0)], start=1):
        triangulation.SetNode(i, gp_Pnt(x, y, 0.0))
        triangulation.SetUVNode(i, gp_Pnt2d(x, y))
    triangulation.SetTriangle(1, Poly_Triangle(1, 2, 3))
    triangulation.SetTriangle(2, Poly_Triangle(2, 5, 3))

    points, triangles, written = ci._face_mesh(triangulation, gp_Trsf(), False)
    assert [tuple(p) for p in points] == [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    assert triangles == [(0, 1, 2)]
    assert written == [(1, 2, 3)]
    assert ci._face_mesh(triangulation, gp_Trsf(), True)[1] == [(0, 2, 1)], "a reversed face winds the other way"
    assert len(ci._face_uvs(triangulation, points, triangles, written)) == 3


@needs_ocp
def test_a_triangle_with_no_area_is_closed_up_not_left_as_a_slit() -> None:
    """A sphere's pole as OCCT meshes it: a node per triangle at the pole (1 and 2 on one
    spot), with a triangle of no area between them. Dropping only that triangle leaves its
    neighbours with no shared edge; closing it up makes node 2 node 1, and they share 1-4."""
    triangulation = Poly_Triangulation(5, 3, True)
    for i, (x, y, z) in enumerate([(0, 0, 1), (0, 0, 1), (1, 0, 0), (0, 1, 0), (-1, 0, 0)], start=1):
        triangulation.SetNode(i, gp_Pnt(x, y, z))
        triangulation.SetUVNode(i, gp_Pnt2d(i, 0))
    triangulation.SetTriangle(1, Poly_Triangle(1, 3, 4))
    triangulation.SetTriangle(2, Poly_Triangle(1, 4, 2))
    triangulation.SetTriangle(3, Poly_Triangle(2, 4, 5))

    points, triangles, written = ci._face_mesh(triangulation, gp_Trsf(), False)
    assert len(points) == 4
    assert triangles == [(0, 1, 2), (0, 2, 3)]
    assert written == [(1, 3, 4), (2, 4, 5)]


@needs_ocp
def test_a_triangle_kept_still_has_area_once_scaled_to_the_stage() -> None:
    """The points are multiplied by the stage's scale after this check and rounded to float32
    again. Two pole nodes one float32 step apart (x = 0.12 m and the next float up) are apart
    in metres, so the sliver between them had area there; at 100 (a centimetre stage) both
    are 12.0 and it had none. They are close enough to count as one spot, so the sliver is
    closed up like any other."""
    pole = float(np.float32(0.12))
    beside = float(np.nextafter(np.float32(pole), np.float32(1.0)))
    triangulation = Poly_Triangulation(5, 3, True)
    for i, xyz in enumerate([(pole, 0, 0), (beside, 0, 0), (0, 0.1, 0), (0, 0, 0.1), (0, -0.1, 0)], start=1):
        triangulation.SetNode(i, gp_Pnt(*xyz))
        triangulation.SetUVNode(i, gp_Pnt2d(i, 0))
    triangulation.SetTriangle(1, Poly_Triangle(1, 3, 4))
    triangulation.SetTriangle(2, Poly_Triangle(1, 4, 2))
    triangulation.SetTriangle(3, Poly_Triangle(2, 4, 5))

    points, triangles, _written = ci._face_mesh(triangulation, gp_Trsf(), False)
    proto = ci._Proto(name="part", points=points, counts=[3] * len(triangles),
                      indices=[i for abc in triangles for i in abc], face_colors=[None] * len(triangles))
    authored, corners, _st, _interpolation = _authored(proto, 100.0)
    assert not _flat(authored, corners), "a triangle with no area as authored"
    assert corners == [[0, 1, 2], [0, 2, 3]], "the wedges either side share an edge"


@needs_ocp
def test_a_closed_up_pole_keeps_each_wedge_its_own_uv() -> None:
    """OCCT puts a sphere's pole in twice, at u=0 and at u=2*pi, and each wedge uses the
    nearer. Closed up into one point, the wedge by u=2*pi must keep its pole corner at 2*pi:
    taking the point's u=0 stretches it across the whole texture."""
    triangulation = Poly_Triangulation(5, 3, True)
    nodes = [((0, 0, 1), (0.0, 1.0)), ((0, 0, 1), (2 * math.pi, 1.0)),
             ((1, 0, 0), (0.5, 0.0)), ((0, 1, 0), (math.pi, 0.0)), ((-1, 0, 0), (2 * math.pi - 0.5, 0.0))]
    for i, (xyz, uv) in enumerate(nodes, start=1):
        triangulation.SetNode(i, gp_Pnt(*xyz))
        triangulation.SetUVNode(i, gp_Pnt2d(*uv))
    triangulation.SetTriangle(1, Poly_Triangle(1, 3, 4))
    triangulation.SetTriangle(2, Poly_Triangle(1, 4, 2))
    triangulation.SetTriangle(3, Poly_Triangle(2, 4, 5))

    points, triangles, written = ci._face_mesh(triangulation, gp_Trsf(), False)
    uvs = ci._face_uvs(triangulation, points, triangles, written)
    assert triangles[0][0] == triangles[1][0], "one point at the pole"
    assert uvs[0][0] == 0.0, "the first wedge's pole corner is at u=0"
    assert uvs[3][0] > uvs[5][0] > uvs[4][0], "the last wedge's pole corner is past its others, at 2*pi"


@needs_ocp
def test_a_sphere_keeps_its_texture_round_the_pole(pointed) -> None:
    """The ball, end to end. OCCT splits the pole's wedges between its two pole nodes at
    half a turn, so no wedge spans more than about half the texture's width; with one UV at
    the closed-up pole, the wedges by the seam spanned all of it."""
    ball = next(proto for proto in pointed.protos if min(p[2] for p in proto.points) < 0.0)
    points, corners, uvs, interpolation = _authored(ball, 1.0)

    def u(face, k):
        return uvs[face * 3 + k if interpolation == UsdGeom.Tokens.faceVarying else corners[face][k]][0]

    top = max(p[2] for p in points)
    width = max(uv[0] for uv in uvs) - min(uv[0] for uv in uvs)
    spans = [
        max(u(f, k) for k in range(3)) - min(u(f, k) for k in range(3))
        for f, abc in enumerate(corners) if any(points[i][2] == top for i in abc)
    ]
    assert len(spans) > 8
    assert max(spans) < 0.75 * width, f"a wedge at the pole spans {max(spans) / width:.0%} of the texture"
    assert interpolation == UsdGeom.Tokens.faceVarying, "the pole point has a UV per wedge"


# ---------------------------------------------------------------------------
# UVs
# ---------------------------------------------------------------------------


def test_no_st_primvar_when_uvs_are_turned_off() -> None:
    stage = Usd.Stage.CreateInMemory()
    proto = _cube_proto()
    proto.uses = 1
    _author(stage, [proto], [_placed("a", 0)], texture_size=0.0)

    mesh = stage.GetPrimAtPath("/Asset/Prototypes/part/mesh")
    assert not UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")


def test_st_is_authored_per_vertex() -> None:
    """One UV per point, with no index array -- which only works because faces are unwelded.

    Every point belongs to exactly one face, so `vertex` carries the same information a
    `faceVarying` primvar would at half the size.
    """
    stage = Usd.Stage.CreateInMemory()
    proto = _cube_proto()
    proto.uses = 1
    _author(stage, [proto], [_placed("a", 0)], texture_size=1.0)

    st = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/Asset/Prototypes/part/mesh")).GetPrimvar("st")
    assert st
    assert st.GetInterpolation() == UsdGeom.Tokens.vertex
    assert st.GetTypeName() == Sdf.ValueTypeNames.TexCoord2fArray
    assert len(st.Get()) == len(proto.points)
    assert not st.GetIndicesAttr().HasAuthoredValue()


def test_texture_size_is_metres_per_tile() -> None:
    """Halving the tile size doubles the UVs, so the texture repeats twice as often."""
    values = {}
    for size in (1.0, 0.5):
        stage = Usd.Stage.CreateInMemory()
        proto = _cube_proto()
        proto.uses = 1
        _author(stage, [proto], [_placed("a", 0)], texture_size=size)
        st = UsdGeom.PrimvarsAPI(
            stage.GetPrimAtPath("/Asset/Prototypes/part/mesh")
        ).GetPrimvar("st")
        values[size] = st.Get()[-1]

    assert values[0.5][0] == pytest.approx(values[1.0][0] * 2.0)
    assert values[0.5][1] == pytest.approx(values[1.0][1] * 2.0)


@needs_ocp
def test_uvs_measure_surface_distance_in_metres(widget) -> None:
    """The claim the whole rescaling exists to make, checked against a known shape.

    OCCT hands back each face's UVs in its surface's own parameter domain, whose scale is
    arbitrary -- on a real part the metres-per-UV-unit varied by 204x between faces. After
    rescaling, a UV unit is a metre of surface everywhere. The bracket is a 100x50x20 mm box,
    so its faces must measure 0.1, 0.05 and 0.02 in UV space and nothing else.
    """
    box = _proto_of(widget, "left")
    assert len(box.uvs) == len(box.points)

    spans = set()
    for face in range(len(box.counts) // 2):  # two triangles per box face
        corners = [box.indices[face * 6 + k] for k in range(6)]
        us = [box.uvs[i][0] for i in corners]
        vs = [box.uvs[i][1] for i in corners]
        spans.add((round(max(us) - min(us), 4), round(max(vs) - min(vs), 4)))

    for width, height in spans:
        assert {width, height} <= {0.1, 0.05, 0.02}, f"unexpected face span {width}x{height}"
    assert len(spans) == 3  # 100x50, 100x20 and 50x20, each appearing twice


@needs_ocp
def test_every_point_gets_a_uv_even_without_a_parameterisation(widget) -> None:
    """The arrays must stay the same length whatever the surface offered, or `vertex`
    interpolation is invalid and the mesh will not load."""
    for proto in widget.protos:
        assert len(proto.uvs) == len(proto.points)


@pytest.fixture(scope="module")
def bolts(tmp_path_factory):
    """A red bolt placed three times, the third painted blue on its component.

    The colour on the part itself is how most CAD packages export one, and it is already in
    the bolt's prototype; only the blue is a colour of one placement.
    """
    pytest.importorskip("OCP", reason="needs cadquery-ocp")

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    doc = app.NewDocument(TCollection_ExtendedString("BinXCAF"), doc)[0]
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    bolt = shape_tool.AddShape(BRepPrimAPI_MakeCylinder(4.0, 30.0).Shape(), False)
    TDataStd_Name.Set_s(bolt, TCollection_ExtendedString("Bolt"))
    color_tool.SetColor(bolt, Quantity_Color(0.8, 0.1, 0.1, Quantity_TOC_RGB), XCAFDoc_ColorType.XCAFDoc_ColorGen)

    assembly = shape_tool.NewShape()
    TDataStd_Name.Set_s(assembly, TCollection_ExtendedString("Bolts"))
    for i, name in enumerate(("a", "b", "blue")):
        trsf = gp_Trsf()
        trsf.SetTranslation(gp_Vec(20.0 * i, 0.0, 0.0))
        component = shape_tool.AddComponent(assembly, bolt, TopLoc_Location(trsf))
        TDataStd_Name.Set_s(component, TCollection_ExtendedString(name))
        if name == "blue":
            color_tool.SetColor(component, Quantity_Color(0.1, 0.1, 0.8, Quantity_TOC_RGB),
                                XCAFDoc_ColorType.XCAFDoc_ColorGen)
    shape_tool.UpdateAssemblies()

    path = tmp_path_factory.mktemp("cad") / "bolts.stp"
    writer = STEPCAFControl_Writer()
    writer.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs)
    writer.Write(str(path))
    return ci._extract(str(path), ci._Settings(0.1, True, 30.0, False))


@needs_ocp
def test_a_coloured_part_placed_twice_is_still_instanced(bolts) -> None:
    """The part's own colour is in its prototype: only a component's own colour is a
    per-placement override. Counting the part's colour as one left every coloured part
    un-instanced, which on a real assembly is nearly every part."""
    a, b, blue = bolts.roots[0].children
    assert a.color is None and b.color is None
    assert blue.color == pytest.approx((0.1, 0.1, 0.8), abs=1e-3)

    stage = Usd.Stage.CreateInMemory()
    _author(stage, bolts.protos, bolts.roots)
    assert stage.GetPrimAtPath("/Asset/Bolts/a").IsInstanceable()
    assert stage.GetPrimAtPath("/Asset/Bolts/b").IsInstanceable()
    assert not stage.GetPrimAtPath("/Asset/Bolts/blue").IsInstanceable(), "its own colour wins"


@needs_ocp
@pytest.mark.parametrize("in_block", [False, True])
def test_a_scripted_location_is_kept(step_file, in_block) -> None:
    """Picking a file fills in the location from its name, but never over one that was set.

    Inside a change_block the file's notice arrives after the script set both values, and
    used to put /widget back over the script's /World/Widget.
    """
    with Scene.new() as scene:
        def make():
            return scene.create.cad_import(file_path=step_file, primpath_location="/World/Widget")

        if in_block:
            with chunk.change_block():
                cad = make()
        else:
            cad = make()
        scene.set_output(cad)
        scene.commit()
        assert cad.get_param("primpath_location").value == "/World/Widget"
        assert scene.get_stage().GetPrimAtPath("/World/Widget/Widget/left")


@needs_ocp
def test_picking_another_file_still_renames_a_filled_in_location(step_file, tmp_path) -> None:
    other = tmp_path / "gearbox.stp"
    shutil.copy(step_file, other)
    with Scene.new() as scene:
        cad = scene.create.cad_import(file_path=step_file)
        assert cad.get_param("primpath_location").value == "/widget"
        cad.get_param("file_path").value = str(other)
        assert cad.get_param("primpath_location").value == "/gearbox"
        cad.get_param("primpath_location").value = "/World/Mine"
        cad.get_param("file_path").value = step_file
        assert cad.get_param("primpath_location").value == "/World/Mine", "a location set by hand stays"


@needs_ocp
def test_a_revision_with_the_same_name_keeps_the_location(step_file, tmp_path) -> None:
    """A new revision of widget.stp, from another folder, is still /widget, not /widget_1.

    The cooked /widget is this chunk's own import; counting it as taken moved the root, and
    every chunk downstream that reads /widget lost the assembly.
    """
    revision = tmp_path / "rev2" / "widget.stp"
    revision.parent.mkdir()
    shutil.copy(step_file, revision)
    with Scene.new() as scene:
        cad = scene.create.cad_import(file_path=step_file)
        scene.set_output(cad)
        assert scene.get_stage().GetPrimAtPath("/widget")
        cad.get_param("file_path").value = str(revision)
        assert cad.get_param("primpath_location").value == "/widget"
        assert scene.get_stage().GetPrimAtPath("/widget/Widget/left")


@needs_ocp
@pytest.mark.parametrize("keep_hierarchy", [True, False])
def test_origin_moves_the_assembly_onto_the_location(step_file, keep_hierarchy) -> None:
    """The widget runs -20..300 mm in x, -20..250 in y and 0..160 in z, its origin at a corner.
    Bottom Middle puts the middle of its base on /W's origin, Centre the middle of its bounds,
    As In File leaves it; "bottom" is along the stage's up axis."""
    found = {}
    for origin in ("As In File", "Bottom Middle", "Centre"):
        with Scene.new() as scene:
            cad = scene.create.cad_import(file_path=step_file, primpath_location="/W", origin=origin,
                                          keep_hierarchy=keep_hierarchy)
            scene.set_output(cad)
            stage = scene.get_stage()
            up = 1 if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y else 2
            metres = UsdGeom.GetStageMetersPerUnit(stage)
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            placed = [p for p in stage.GetPrimAtPath("/W").GetChildren() if p.GetName() != "Prototypes"]
            box = Gf.Range3d()
            for prim in placed:
                box.UnionWith(cache.ComputeWorldBound(prim).ComputeAlignedRange())
            found[origin] = (Gf.Vec3d(box.GetMin()) * metres, Gf.Vec3d(box.GetMax()) * metres, up)

    low, high, up = found["As In File"]
    assert low == pytest.approx(Gf.Vec3d(-0.02, -0.02, 0.0), abs=1e-6)
    assert high == pytest.approx(Gf.Vec3d(0.3, 0.25, 0.16), abs=1e-6)

    low, high, up = found["Bottom Middle"]
    middle = (low + high) / 2
    assert low[up] == pytest.approx(0.0, abs=1e-6)
    assert [middle[axis] for axis in range(3) if axis != up] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert high - low == pytest.approx(Gf.Vec3d(0.32, 0.27, 0.16), abs=1e-6), "moved, not resized"

    low, high, _up = found["Centre"]
    assert (low + high) / 2 == pytest.approx(Gf.Vec3d(0, 0, 0), abs=1e-6)


@needs_ocp
def test_origin_without_numpy_says_so(step_file, monkeypatch) -> None:
    """numpy works out the bounds. Without it Bottom Middle raised AttributeError on None;
    it now says what is missing, as a missing reader does."""
    monkeypatch.setenv(cook_cache.ENV, "0")  # a cached result would skip the cook this test changes
    with Scene.new() as scene:
        cad = scene.create.cad_import(file_path=step_file, primpath_location="/W")
        scene.set_output(cad)
        monkeypatch.setattr(cad.get_chunk_module().module, "np", None)
        cad.get_param("origin").value = "Bottom Middle"
        assert "numpy is not installed" in cad.get_param("readout").value


@needs_ocp
def test_the_readout_counts_points_left_out_of_origin(step_file, monkeypatch) -> None:
    nan = float("nan")
    proto = ci._Proto(name="tri", points=[Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 2, 3), Gf.Vec3f(nan, 0, 0)],
                      counts=[3], indices=[0, 1, 2], face_colors=[None])
    monkeypatch.setenv(cook_cache.ENV, "0")  # a cached result would skip the cook this test changes
    with Scene.new() as scene:
        cad = scene.create.cad_import(primpath_location="/W", origin="Centre")
        monkeypatch.setattr(cad.get_chunk_module().module, "_extract",
                            lambda *_: ci._Scene(protos=[proto], roots=[_placed("a", 0)]))
        cad.get_param("file_path").value = step_file
        scene.set_output(cad)
        assert "Origin left out 1 NaN/inf point" in cad.get_param("readout").value
        cad.get_param("origin").value = "As In File"
        assert "NaN" not in cad.get_param("readout").value, "only when Origin moves the parts"
