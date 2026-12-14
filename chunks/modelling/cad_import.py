"""CAD Import chunk -- a STEP or IGES assembly read straight into the stage as USD.

The geometry half is OpenCASCADE (`cadquery-ocp`, the OCCT kernel as a binary wheel), read
through **XCAF** rather than the plain shape reader. That distinction is the whole point of
this chunk: `STEPControl_Reader` hands back one anonymous blob of B-rep, while
`STEPCAFControl_Reader` fills a document that still knows the assembly tree, the part names,
the per-part and per-face colours, and -- crucially -- *which components are the same part
placed twice*. Conversion is the commodity; the structure is what is worth having.

So the four things a converter usually throws away all survive here:

* **Hierarchy.** Every assembly node becomes an `Xform`, every component a child of it, each
  carrying its own local matrix. A CAD tree arrives as a USD tree, not as a flat bag of
  meshes with baked transforms.
* **Instancing.** A part is tessellated *once*, into a prim under an invisible `Prototypes`
  scope, and every placement of it is an internal reference to that prim. Where a part is
  used more than once those references are marked `instanceable`, so a hundred identical
  screws cost one mesh. Parts are matched both by XCAF's own identity *and* by a digest of
  the tessellated geometry, since plenty of exporters give each occurrence of a bolt its own
  PRODUCT. What the digest does **not** yet catch is the exporter that also bakes each
  placement into the part's own coordinates: those copies are the same shape sitting at
  different positions and rotations, so their points differ and the digest separates them.
  Catching those needs rigid-transform matching (a rotation-invariant signature, then Kabsch
  against a candidate, then folding the recovered transform into the placement) and is not
  implemented -- on a file exported that way, expect one prototype per occurrence. Note also
  that direct material binding does not compose inside an instanceable prim: bind through a
  `UsdCollection` (the `collection` chunk) when you need per-instance materials.
* **Colour, as something you can bind to.** STEP carries a colour per face, not a material.
  Faces are grouped by colour into `GeomSubset`s in the `materialBind` family, so the
  colours become the handles a material library binds against -- the shiny-black region of a
  part is already a subset waiting for a MaterialX surface. `displayColor` is authored too
  (constant when the part is one colour, `uniform` when it is not) so it looks right before
  anyone binds anything.
* **UVs with even texel density.** OCCT gives each node its position in the surface's own
  parameter domain, which is free but unusable as it stands: a cylinder's u is an angle in
  radians while a plane's is a length in metres, so on one real part the metres-per-UV-unit
  varied by 204x between faces. Each face is rescaled by its own 3D-area-to-UV-area ratio,
  which brings that spread to about 2x and makes one UV unit one metre of surface. A tiling
  material then has consistent texel density over the whole part -- and without any UVs at
  all, a textured MaterialX surface renders as a flat colour, which is what these are for.
  `Texture Size` says how many metres one tile covers. This is not an atlas: faces are
  independent islands that overlap, right for a repeating material and wrong for baking.

**Points are deliberately not welded across face boundaries.** Each B-rep face contributes
its own vertices, so a renderer computing normals averages them *within* a face and creases
*between* faces. That is exactly the CAD look -- smooth cylinders, sharp edges -- for free,
with no authored normals to go stale. `subdivisionScheme` is set to `none` for the same
reason: the default would round every hard edge off. What OCCT's mesher leaves that is not
surface is dropped, face by face: triangles with no area (a sphere's pole, a cone's tip),
judged at any scale the points are later authored at, and nodes no triangle uses. Mesh
checks such as NVIDIA's asset validator reject both. A part with a pole gets its UVs per face
corner, so each triangle round the pole keeps its own.

Units: the file is read with OCCT's target unit set to metres, so whatever the STEP declares
is converted for us, and the result is then divided by the stage's `metersPerUnit`. The
`Extra Scale` slider exists only for files that lie about their units, which in CAD is not
rare.

Origin: a CAD file's origin is wherever its designer left it, sometimes metres from the part.
`Bottom Middle` moves the assembly so the middle of its base sits on the location's origin,
along the stage's up axis, as a SimReady asset has it; `Centre` uses the middle of its
bounds. The bounds come from every placed point, and the move goes on the top-level
placements, so the prototypes and the tree stay as they were. Physics wants it too: a rigid
body whose parts sit metres from its origin is one some solvers cannot step (Newton's MuJoCo
Warp goes NaN on one).

Tessellation is cached against the file's mtime and the three meshing params, so changing
Extra Scale, Origin, or the hierarchy and instancing toggles, re-authors without re-meshing.
That matters: meshing a real assembly is the slow part, and OCCT through Python bindings is
not fast.

**DXF** goes through `ezdxf` instead, and lands in the same intermediate form, so everything
above about prototypes, instancing, colour subsets and caching applies unchanged. A DXF has
no assembly tree, but it has the next best thing: a *block* is a part defined once and an
`INSERT` is a placement of it, with its own matrix, nested to any depth. So blocks become
prototypes and inserts become references -- a drawing with two hundred chairs is one chair
mesh. Model space is split by layer, one Xform per layer, since the layer is how a drafter
organises a drawing. Layers that are off or frozen are left out, as AutoCAD leaves them out.

What comes through: `MESH`, polyface and polygon-mesh `POLYLINE`s, `3DFACE`, `SOLID` and
`TRACE` as meshes; `3DSOLID`, `REGION`, `BODY` and the surface entities as meshes when their
ACIS data is all flat faces; lines, arcs, circles, ellipses, splines and polylines as linear
`BasisCurves`, flattened to the same Linear Deflection as a B-rep edge. ACIS bodies with
curved faces (a modelled cylinder, a fillet) cannot be meshed without the ACIS kernel, and
text, hatches and dimensions are annotation; all of those are skipped and *counted* in the
readout, never dropped silently. For curved solids, export STEP from the CAD package.

A DXF face has no reliable winding, so its meshes are `doubleSided`; and with no surface
parameterisation to borrow, its UVs are a planar projection of each triangle onto the axis
plane it faces most, in metres -- still one UV unit per metre, still islands. Units come from
`$INSUNITS`; a drawing that declares none is taken as millimetres (inches if `$MEASUREMENT`
says imperial), which is what Extra Scale is for when that guess is wrong.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from collections import Counter
from dataclasses import dataclass, field, replace

from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt

from usd_chunks import chunk, chunk_utils, sdf_authoring

try:
    import numpy as np
except ImportError:  # pragma: no cover - comes with both readers: ezdxf needs it, and so does OCP's vtk
    np = None

logger = logging.getLogger(__name__)

try:
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.IGESCAFControl import IGESCAFControl_Reader
    from OCP.Interface import Interface_Static
    from OCP.Quantity import Quantity_Color
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.collections import Sequence_TDF_Label
    from OCP.TDF import TDF_Label, TDF_Tool
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_Orientation, TopAbs_ShapeEnum
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import (
        XCAFDoc_ColorTool,
        XCAFDoc_ColorType,
        XCAFDoc_DocumentTool,
        XCAFDoc_ShapeTool,
    )

    #: Surface colour first, then the generic one -- XCAF stores a shape's colour under
    #: either. Built here rather than at module scope so the module still imports, and the
    #: chunk still appears with a 'not installed' readout, on a machine with no OCP.
    _COLOR_TYPES = (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen)
    _HAS_OCP = True
except ImportError:  # pragma: no cover - exercised only on a machine without the wheel
    _COLOR_TYPES = ()
    _HAS_OCP = False

try:
    import ezdxf
    from ezdxf import disassemble, recover
    from ezdxf import units as dxf_units
    from ezdxf.acis import api as acis
    from ezdxf.colors import aci2rgb
    from ezdxf.math import BoundingBox
    from ezdxf.math.triangulation import mapbox_earcut_3d

    _HAS_EZDXF = True
except ImportError:  # pragma: no cover - exercised only on a machine without ezdxf
    _HAS_EZDXF = False


_PF = chunk.ChunkFlags.ParamFlags
_GF = (
    chunk.ChunkFlags.GroupFlags.COLLAPSABLE
    | chunk.ChunkFlags.GroupFlags.LABELED
    | chunk.ChunkFlags.GroupFlags.FRAMED
)

#: What the file browser will open. STEP is the safe assumption everywhere; IGES comes free
#: because it is the same XCAF reader underneath; DXF is ezdxf's.
_EXTENSIONS = [".step", ".stp", ".STEP", ".STP", ".iges", ".igs", ".IGES", ".IGS", ".dxf", ".DXF"]

#: The Origin menu: which point of the assembly goes on the location's origin.
_ORIGINS = ("As In File", "Bottom Middle", "Centre")

#: Tessellated scenes, keyed by the chunk layer's identifier. See `_fingerprint` -- only the
#: file and the meshing params are in the key, so the cheap params re-author without
#: re-meshing.
_CACHE: dict = {}


@dataclass
class _Proto:
    """One tessellated part, authored once and referenced by every placement of it."""

    name: str
    points: list
    counts: list
    indices: list
    #: (r, g, b) per face, or None where that face carried no colour.
    face_colors: list
    #: Surface distance in metres, one per point (one per face corner if `uv_face_varying`).
    #: See `_face_uvs`.
    uvs: list = field(default_factory=list)
    uses: int = 0
    #: Linework, authored as one linear BasisCurves beside the mesh. DXF only.
    curve_points: list = field(default_factory=list)
    curve_counts: list = field(default_factory=list)
    #: (r, g, b) per curve, or None.
    curve_colors: list = field(default_factory=list)
    #: A face with no reliable winding (DXF) has to render from both sides.
    double_sided: bool = False
    #: `uvs` hold one value per face corner, not per point. A DXF mesh shares points between
    #: faces, while each face gets its own planar projection. A STEP or IGES part does where
    #: `_face_mesh` closed up a pole or tip into one point that the triangles round it see at
    #: different UVs.
    uv_face_varying: bool = False


@dataclass
class _Node:
    """A node of the assembly tree: an Xform, a part placement, or both."""

    name: str
    matrix: Gf.Matrix4d
    proto: int | None = None
    color: tuple | None = None
    children: list = field(default_factory=list)


@dataclass
class _Scene:
    protos: list
    roots: list
    #: Set when the file read, or a part of it, did not work out.
    note: str = ""
    #: What was left out, e.g. "12 TEXT, 3 HATCH" -- shown in the readout.
    skipped: str = ""
    #: Every placed point's bounds, in metres: see `_bounds`. Worked out once, when needed.
    bounds: Gf.Range3d | None = None
    #: Placed points left out of `bounds` for being NaN or infinite -- shown in the readout.
    non_finite: int = 0


@dataclass
class _Settings:
    linear_deflection: float
    relative: bool
    angular_deflection: float
    parallel: bool


# ---------------------------------------------------------------------------
# OpenCASCADE side: file -> _Scene
# ---------------------------------------------------------------------------


def _ascii(ext_string) -> str:
    """An OCCT `TCollection_ExtendedString` as a Python str, whatever the binding offers."""
    for attempt in (
        lambda: TCollection_AsciiString(ext_string).ToCString(),
        lambda: TCollection_AsciiString(ext_string, ord("_")).ToCString(),
        lambda: str(ext_string.ToExtString()),
    ):
        try:
            return attempt()
        except Exception:
            continue
    return ""


def _as_face(shape):
    """Downcast a `TopoDS_Shape` to a face. OCCT 8.0's binding dropped the `_s` suffix."""
    caster = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    return caster(shape)


def _label_name(label) -> str:
    attr = TDataStd_Name()
    try:
        if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
            return _ascii(attr.Get()).strip()
    except Exception:
        pass
    return ""


def _label_entry(label) -> str:
    """The label's `0:1:1:3`-style document path -- a stable identity for a prototype."""
    entry = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, entry)
    return entry.ToCString()


def _shape_color(color_tool, shape) -> tuple | None:
    """The colour attached to a `TopoDS_Shape` -- a solid, a face, or a whole part."""
    col = Quantity_Color()
    for ctype in _COLOR_TYPES:
        if color_tool.GetColor(shape, ctype, col):
            return (col.Red(), col.Green(), col.Blue())
    return None


def _label_color(label) -> tuple | None:
    """The colour attached to a document label.

    A separate function because the instance method takes a `TopoDS_Shape` and *only* a
    shape: handing it a `TDF_Label` raises TypeError rather than returning False, so the
    two lookups cannot share a code path. The label form is the static one.
    """
    col = Quantity_Color()
    for ctype in _COLOR_TYPES:
        if XCAFDoc_ColorTool.GetColor_s(label, ctype, col):
            return (col.Red(), col.Green(), col.Blue())
    return None


def _coloured_faces(color_tool, shape, fallback):
    """Yield every face of *shape* with the colour that applies to it.

    STEP hangs colour wherever the exporting CAD package felt like it, and on a real
    assembly that is usually the **solid**, not the face -- which is why looking only at
    faces finds nothing on a file that plainly has a dozen colours in it. So solids are
    walked first and each one's colour becomes the fallback for its own faces, with a face's
    own colour still winning where it has one. The second pass picks up faces that belong to
    no solid (open shells and loose surfaces), which the first pass cannot reach.
    """
    solids = TopExp_Explorer(shape, TopAbs_ShapeEnum.TopAbs_SOLID)
    while solids.More():
        solid = solids.Current()
        solid_colour = _shape_color(color_tool, solid) or fallback
        faces = TopExp_Explorer(solid, TopAbs_ShapeEnum.TopAbs_FACE)
        while faces.More():
            face = _as_face(faces.Current())
            yield face, (_shape_color(color_tool, face) or solid_colour)
            faces.Next()
        solids.Next()

    loose = TopExp_Explorer(shape, TopAbs_ShapeEnum.TopAbs_FACE, TopAbs_ShapeEnum.TopAbs_SOLID)
    while loose.More():
        face = _as_face(loose.Current())
        yield face, (_shape_color(color_tool, face) or fallback)
        loose.Next()


def _matrix_of(location) -> Gf.Matrix4d:
    """A `TopLoc_Location` as a USD row-major matrix."""
    trsf = location.Transformation()
    m = Gf.Matrix4d(1.0)
    for row in range(3):
        for col in range(3):
            # OCCT's Value() is 1-based and row-major; USD's Matrix4d is row-vector
            # convention, so the rotation block transposes on the way in.
            #
            # Assigned with the TUPLE subscript. `m[col][row] = x` looks equivalent and is
            # not: Gf.Matrix4d.__getitem__ with a single index hands back a *copy* of the
            # row, so that form writes into a temporary and is silently discarded, leaving
            # the identity. Nothing raises, and a CAD file whose components all sit at the
            # identity -- which is most of them, since many exporters bake each placement
            # into its part's geometry -- reads back perfectly, so the bug hides until a
            # file arrives that does use component placements.
            m[col, row] = trsf.Value(row + 1, col + 1)
        m[3, row] = trsf.Value(row + 1, 4)
    return m


def _open_document(path: str):
    """Read *path* into an XCAF document and return its shape and colour tools."""
    # GetApplication_s is what registers XCAF's document drivers; without it the transfer
    # below reports success into a document that holds no shapes. The format has to be one
    # OCCT actually knows -- the legacy "MDTV-XCAF" is not registered in 8.0, and a document
    # made with it reads back empty rather than failing. NewDocument hands the real document
    # back in a tuple rather than filling the one it is given, so take what it returns.
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    returned = app.NewDocument(TCollection_ExtendedString("BinXCAF"), doc)
    if isinstance(returned, tuple) and returned:
        doc = returned[0]

    suffix = os.path.splitext(path)[1].lower()
    if suffix in (".iges", ".igs"):
        reader = IGESCAFControl_Reader()
    else:
        reader = STEPCAFControl_Reader()
        # Metres out, whatever the file declares in, so everything downstream -- the absolute
        # deflection included -- is in one known unit. This has to come *after* the reader is
        # constructed: the static does not exist until the STEP reader's class initialises,
        # and setting it before returns False and silently leaves the default of millimetres.
        Interface_Static.SetCVal_s("xstep.cascade.unit", "M")

    reader.SetColorMode(True)
    reader.SetNameMode(True)
    reader.SetLayerMode(True)

    if reader.ReadFile(path) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError(f"OpenCASCADE could not read {os.path.basename(path)}")
    if not reader.Transfer(doc):
        raise RuntimeError(f"nothing transferred out of {os.path.basename(path)}")

    main = doc.Main()
    return XCAFDoc_DocumentTool.ShapeTool_s(main), XCAFDoc_DocumentTool.ColorTool_s(main)


#: How flat a triangle may be and still count as having area, as a fraction of its largest
#: coordinate: 32 float32 steps. See `_face_mesh`.
_FLAT = 2.0**-19


def _face_mesh(triangulation, trsf, reversed_face: bool) -> tuple[list, list, list]:
    """One face's points and triangles, without triangles that cover no area or unused nodes.

    OCCT's mesher leaves two things in a face that a mesh check rejects. NVIDIA's asset
    validator, for one, fails a mesh with points no face uses and warns on faces with no
    area. The first: triangles with no area, where several nodes sit on one spot (a sphere's
    pole, a cone's tip, a degenerate B-spline edge). The second: on some flat faces, nodes on
    the boundary that no triangle uses. Both go here, before the points are numbered.

    A triangle with two corners on one spot is closed up, not just dropped: the later node
    becomes the earlier one wherever it is used, so the triangles either side share an edge
    again. Dropped alone, it leaves a slit whose ends touch four open edges, which the same
    validator counts as non-manifold. Each corner still takes the UV of the node it was
    written with (see `_face_uvs`), so the wedges round a pole keep their own UVs. Nodes on
    one spot that share no such triangle, like the two sides of a seam, stay apart. A flat
    triangle whose corners are all apart, a sliver along a line, is only dropped, which
    leaves a crack no wider than the sliver. OCCT's mesher was not seen to make one.

    "No area" has to hold for the mesh as authored, and that is not these points: Extra
    Scale and the stage's metersPerUnit multiply them later and round them to float32 again,
    which can put two corners one float32 step apart onto one spot. So the test leaves room
    for that. Two corners no farther apart than `_FLAT` times the triangle's largest
    coordinate are on one spot, and a triangle no higher than that above its longest edge has
    no area. That is
    32 float32 steps (about 2 µm on a part 1 m from its origin), more than rounding at any
    scale and a float32 cross product, as a mesh check takes it, can lose.

    Args:
        triangulation: The face's `Poly_Triangulation`.
        trsf: The face location's `gp_Trsf`, which puts the nodes in the part's space.
        reversed_face: Whether the face is reversed, so its triangles are wound the other way.

    Returns:
        (points, triangles, written): the positions of the nodes kept; the kept triangles as
        corner triples indexing those; and for each kept triangle, the 1-based triangulation
        nodes it was written with, before any was closed up.
    """
    every_point = []
    for i in range(1, triangulation.NbNodes() + 1):
        node = triangulation.Node(i).Transformed(trsf)
        every_point.append(Gf.Vec3f(node.X(), node.Y(), node.Z()))
    # The tests in doubles, on the float32 points: exact, so only the authoring rounds.
    exact = [Gf.Vec3d(point) for point in every_point]
    size = [max(abs(point[0]), abs(point[1]), abs(point[2])) for point in every_point]

    same_as = list(range(len(every_point)))

    def kept(node: int) -> int:
        root = node
        while same_as[root] != root:
            root = same_as[root]
        while same_as[node] != root:  # point the whole chain at the root, for the next call
            same_as[node], node = root, same_as[node]
        return root

    def has_area(a: int, b: int, c: int) -> bool:
        ab, ac = exact[b] - exact[a], exact[c] - exact[a]
        longest = max(ab.GetLength(), ac.GetLength(), (ac - ab).GetLength())
        return Gf.Cross(ab, ac).GetLength() > _FLAT * max(size[a], size[b], size[c]) * longest

    # A triangle with area has no two corners on one spot (each edge is longer than its
    # height), so only the flat ones are looked at for corners to close up.
    corners = []
    for i in range(1, triangulation.NbTriangles() + 1):
        tri = triangulation.Triangle(i)
        a, b, c = tri.Value(1) - 1, tri.Value(2) - 1, tri.Value(3) - 1
        if reversed_face:
            b, c = c, b
        area = has_area(a, b, c)
        corners.append(((a, b, c), area))
        if area:
            continue
        near = _FLAT * max(size[a], size[b], size[c])
        for x, y in ((a, b), (b, c), (a, c)):
            if (exact[x] - exact[y]).GetLength() <= near:
                x, y = sorted((kept(x), kept(y)))
                same_as[y] = x

    triangles = []
    written = []
    for abc, area in corners:
        a, b, c = (kept(node) for node in abc)
        if (a, b, c) != abc:  # a corner was closed up, here or in a neighbour: test again
            area = a != b and b != c and a != c and has_area(a, b, c)
        if area:
            triangles.append((a, b, c))
            written.append(abc)

    used = sorted({corner for triangle in triangles for corner in triangle})
    renumbered = {old: new for new, old in enumerate(used)}
    return (
        [every_point[i] for i in used],
        [(renumbered[a], renumbered[b], renumbered[c]) for a, b, c in triangles],
        [(a + 1, b + 1, c + 1) for a, b, c in written],
    )


def _face_uvs(triangulation, points: list, triangles: list, written: list) -> list:
    """This face's UVs, one per triangle corner, rescaled so one UV unit is one metre of surface.

    OCCT hands back each node's position in the *surface's own* parameter domain, which is
    free but not directly usable: a cylinder's u is an angle in radians while a plane's is a
    length in metres, so on one real part the metres-per-UV-unit varies by two orders of
    magnitude (measured: 204x across 637 faces). A tiling texture mapped through that shows
    up 200 times coarser on one face than its neighbour.

    So each face is rescaled by its own ratio of 3D area to UV area, which is the average
    metres-per-UV-unit over the face, and shifted to start at its own origin. Every face then
    carries surface distance in metres and a tiling material has consistent texel density
    across the whole part, which is what makes the UVs worth having.

    Two things this deliberately is not. It is not an atlas: each face is an independent
    island in an unbounded space and islands overlap, which is exactly right for a repeating
    material and exactly wrong for baking, where a packer is needed instead. And it does not
    make textures continuous ACROSS a face boundary -- the faces are separate islands, so a
    directional pattern can step at an edge. For the brushed metals, castings and noise that
    CAD parts are shown in, neither matters.

    Each corner takes the UV of the node its triangle was written with, which is not always
    the node it stands on now. At a sphere's pole OCCT puts two nodes, one at u=0 and one
    at u=2*pi, and each wedge uses the nearer; `_face_mesh` closes them up into one point, but
    the wedges keep their own UVs, or the wedges beside the seam would stretch across the
    whole texture.

    A face whose surface has no parameterisation to offer comes back at (0, 0); nothing
    downstream has to care, because the array still lines up one-to-one with the corners.

    Args:
        triangulation: The face's `Poly_Triangulation`, which holds the UV of every node.
        points: The face's points, as `_face_mesh` returns them.
        triangles: The face's triangles, as corner triples indexing `points`.
        written: The 1-based nodes each triangle was written with, as `_face_mesh` returns them.

    Returns:
        One `Gf.Vec2f` per corner, in the order of `triangles`.
    """
    if not triangulation.HasUVNodes():
        return [Gf.Vec2f(0.0, 0.0)] * (3 * len(triangles))

    raw = {}
    for node in {node for abc in written for node in abc}:
        uv = triangulation.UVNode(node)
        raw[node] = (uv.X(), uv.Y())
    area_3d = 0.0
    area_uv = 0.0
    for (a, b, c), (n0, n1, n2) in zip(triangles, written):
        p0, p1, p2 = points[a], points[b], points[c]
        area_3d += Gf.Cross(p1 - p0, p2 - p0).GetLength() * 0.5
        (u0, v0), (u1, v1), (u2, v2) = raw[n0], raw[n1], raw[n2]
        area_uv += abs((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)) * 0.5

    scale = math.sqrt(area_3d / area_uv) if area_uv > 1e-20 and area_3d > 1e-20 else 1.0
    min_u = min(u for u, _v in raw.values())
    min_v = min(v for _u, v in raw.values())
    uvs = {node: Gf.Vec2f((u - min_u) * scale, (v - min_v) * scale) for node, (u, v) in raw.items()}
    return [uvs[node] for abc in written for node in abc]


def _tessellate(shape_tool, color_tool, label, settings: _Settings) -> _Proto | None:
    """Mesh one part in its own local space, faces kept as separate vertex islands."""
    shape = shape_tool.GetShape_s(label)
    if shape is None or shape.IsNull():
        return None

    BRepMesh_IncrementalMesh(
        shape,
        settings.linear_deflection,
        settings.relative,
        math.radians(settings.angular_deflection),
        settings.parallel,
    )

    points: list = []
    counts: list = []
    indices: list = []
    face_colors: list = []
    # One UV per point, and one per corner for a part where a point needs two.
    uvs: list = []
    corner_uvs: list = []
    two_uvs = False

    part_colour = _label_color(label) or _shape_color(color_tool, shape)

    for face, colour in _coloured_faces(color_tool, shape, part_colour):
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is None:
            continue

        reversed_face = face.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        face_points, triangles, written = _face_mesh(triangulation, location.Transformation(), reversed_face)
        if not triangles:
            continue

        base = len(points)
        points.extend(face_points)
        for a, b, c in triangles:
            indices.extend((base + a, base + b, base + c))
        counts.extend([3] * len(triangles))
        face_colors.extend([colour] * len(triangles))

        face_uvs = _face_uvs(triangulation, face_points, triangles, written)
        corner_uvs.extend(face_uvs)
        point_uvs: list = [None] * len(face_points)
        for corner, uv in zip((corner for triangle in triangles for corner in triangle), face_uvs):
            if point_uvs[corner] is None:
                point_uvs[corner] = uv
            elif point_uvs[corner] != uv:
                two_uvs = True  # a closed-up pole: the wedges round it see it at different UVs
        uvs.extend(point_uvs)

    if not counts:
        return None

    name = _label_name(label) or "part"
    return _Proto(
        name=name, points=points, counts=counts, indices=indices, face_colors=face_colors,
        uvs=corner_uvs if two_uvs else uvs, uv_face_varying=two_uvs,
    )


def _geometry_digest(proto: _Proto) -> str:
    """A content hash of a tessellated part: same shape, same colours, same digest.

    Coordinates are rounded before hashing. Two occurrences of one part tessellate through
    identical code from identical B-rep and do come out bit-identical, but rounding costs
    nothing and stops a last-bit difference from quietly splitting a prototype in two.
    """
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(repr(proto.counts).encode())
    hasher.update(repr(proto.indices).encode())
    for point in proto.points:
        hasher.update(b"%.9f,%.9f,%.9f;" % (point[0], point[1], point[2]))
    for colour in proto.face_colors:
        hasher.update(b"-" if colour is None else b"%.5f,%.5f,%.5f;" % colour)
    if proto.curve_counts:
        hasher.update(b"curves" + repr(proto.curve_counts).encode())
        for point in proto.curve_points:
            hasher.update(b"%.9f,%.9f,%.9f;" % (point[0], point[1], point[2]))
        for colour in proto.curve_colors:
            hasher.update(b"-" if colour is None else b"%.5f,%.5f,%.5f;" % colour)
    return hasher.hexdigest()


def _is_dxf(path: str) -> bool:
    return os.path.splitext(path)[1].lower() == ".dxf"


def _extract(path: str, settings: _Settings) -> _Scene:
    """Read *path* into a _Scene, through ezdxf for a DXF and OpenCASCADE for the rest."""
    if _is_dxf(path):
        return _extract_dxf(path, settings)
    return _extract_xcaf(path, settings)


def _extract_xcaf(path: str, settings: _Settings) -> _Scene:
    """Walk the XCAF assembly tree, tessellating each distinct part exactly once."""
    shape_tool, color_tool = _open_document(path)

    protos: list = []
    by_entry: dict = {}
    by_geometry: dict = {}

    def proto_for(label) -> int | None:
        entry = _label_entry(label)
        if entry in by_entry:
            return by_entry[entry]
        proto = _tessellate(shape_tool, color_tool, label, settings)
        index = None
        if proto is not None:
            # Two routes to the same prototype. XCAF's own identity catches a part the file
            # genuinely *references* twice; the geometry digest catches the far commoner
            # case of a part exported as a separate PRODUCT per occurrence, which is what a
            # bolt used sixteen times usually looks like coming out of a mid-range CAD
            # package. Without the second one, "instance repeated parts" finds nothing to do
            # on most real files. Colour is part of the digest, so two identical shapes
            # finished differently stay separate prototypes.
            digest = _geometry_digest(proto)
            index = by_geometry.get(digest)
            if index is None:
                index = len(protos)
                protos.append(proto)
                by_geometry[digest] = index
        by_entry[entry] = index
        return index

    def walk(label, name: str, matrix: Gf.Matrix4d, instance_label=None) -> _Node | None:
        node = _Node(name=name, matrix=matrix, color=None)
        if instance_label is not None:
            # A component may override the colour of the part it places; that override is
            # what makes an otherwise identical part a different-looking one. The part's own
            # colour is not one: _tessellate bakes it into the prototype, and counting it
            # here kept every coloured part from being instanced.
            override = _label_color(instance_label)
            if override is not None and override != _label_color(label):
                node.color = override

        if XCAFDoc_ShapeTool.IsAssembly_s(label):
            components = Sequence_TDF_Label()
            XCAFDoc_ShapeTool.GetComponents_s(label, components)
            for i in range(1, components.Length() + 1):
                component = components.Value(i)
                target = component
                if XCAFDoc_ShapeTool.IsReference_s(component):
                    referred = TDF_Label()
                    XCAFDoc_ShapeTool.GetReferredShape_s(component, referred)
                    target = referred
                child_name = _label_name(component) or _label_name(target) or f"part_{i}"
                child = walk(
                    target,
                    child_name,
                    _matrix_of(XCAFDoc_ShapeTool.GetLocation_s(component)),
                    instance_label=component,
                )
                if child is not None:
                    node.children.append(child)
            return node if node.children else None

        node.proto = proto_for(label)
        if node.proto is None:
            return None
        protos[node.proto].uses += 1
        return node

    free_shapes = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(free_shapes)
    roots: list = []
    for i in range(1, free_shapes.Length() + 1):
        label = free_shapes.Value(i)
        name = _label_name(label) or f"root_{i}"
        root = walk(label, name, _matrix_of(XCAFDoc_ShapeTool.GetLocation_s(label)))
        if root is not None:
            roots.append(root)

    note = "" if roots else "the file read, but held no meshable solids"
    return _Scene(protos=protos, roots=roots, note=note)


# ---------------------------------------------------------------------------
# ezdxf side: DXF file -> _Scene
# ---------------------------------------------------------------------------

#: Entities that are one or two faces of a mesh in their own right.
_DXF_FACES = frozenset({"3DFACE", "SOLID", "TRACE"})
#: Entities holding ACIS data, meshable only where every face is flat.
_DXF_ACIS = frozenset({"3DSOLID", "BODY", "REGION", "SURFACE", "EXTRUDEDSURFACE", "LOFTEDSURFACE",
                       "REVOLVEDSURFACE", "SWEPTSURFACE", "PLANESURFACE"})
#: Linework. A POLYLINE is here only when it is not a polyface or polygon mesh.
_DXF_CURVES = frozenset({"LINE", "ARC", "CIRCLE", "ELLIPSE", "SPLINE", "LWPOLYLINE", "POLYLINE", "HELIX"})
#: Nesting deeper than this is a block that (indirectly) inserts itself.
_DXF_MAX_DEPTH = 64


def _dxf_unit(doc) -> float:
    """Metres per drawing unit: `$INSUNITS` when the drawing says, otherwise a guess."""
    insunits = doc.header.get("$INSUNITS", 0)
    if insunits:
        try:
            return dxf_units.conversion_factor(insunits, dxf_units.InsertUnits.Meters)
        except Exception:
            logger.info("DXF declares units %s, which ezdxf cannot convert; assuming mm", insunits)
    # Unitless is the norm for a drawing that started as a template from long ago, and in
    # practice those are millimetres -- or inches, where the drawing says it is imperial.
    return 0.0254 if doc.header.get("$MEASUREMENT", 1) == 0 else 0.001


def _dxf_rgb(true_colour, aci: int) -> tuple | None:
    if true_colour is not None:
        return tuple(c / 255.0 for c in true_colour)
    if 1 <= aci <= 255:
        return tuple(c / 255.0 for c in aci2rgb(aci))
    return None


class _DxfReader:
    """One DXF drawing as a _Scene: blocks are the parts, INSERTs their placements."""

    def __init__(self, doc, settings: _Settings):
        self.doc = doc
        self.unit = _dxf_unit(doc)
        self.settings = settings
        self.protos: list = []
        self.by_geometry: dict = {}
        #: block name -> (prototype index or None, the INSERTs nested in it)
        self.blocks: dict = {}
        self.skipped: Counter = Counter()
        self.hidden: set = set()
        self.layer_colours: dict = {}
        for layer in doc.layers:
            # Layer names are case-insensitive in DXF, and drawings do mix the cases.
            key = layer.dxf.name.lower()
            if layer.is_off() or layer.is_frozen():
                self.hidden.add(key)
            # An off layer stores its colour negated.
            self.layer_colours[key] = _dxf_rgb(layer.rgb, abs(layer.color))

    # -- colour --------------------------------------------------------------

    def colour(self, entity, in_block: bool) -> tuple | None:
        """The entity's own colour, its layer's, or None where it takes the placement's."""
        if entity.rgb is not None:
            return _dxf_rgb(entity.rgb, 0)
        aci = entity.dxf.color
        if aci == 256:  # BYLAYER
            layer = entity.dxf.layer
            # Layer 0 inside a block is the drafter's way of saying "whatever the insert is".
            if in_block and layer == "0":
                return None
            return self.layer_colours.get(layer.lower())
        return _dxf_rgb(None, aci)  # 0 is BYBLOCK, which comes back None too

    # -- geometry ------------------------------------------------------------

    def face(self, proto: _Proto, corners: list, colour) -> None:
        """One face, as point indices into *proto* that are already there."""
        points = [proto.points[i] for i in corners]
        # Newell's normal: right for any planar polygon, and good enough for a warped quad.
        normal = Gf.Vec3f(0.0)
        for i, p in enumerate(points):
            q = points[(i + 1) % len(points)]
            normal += Gf.Vec3f((p[1] - q[1]) * (p[2] + q[2]), (p[2] - q[2]) * (p[0] + q[0]),
                               (p[0] - q[0]) * (p[1] + q[1]))
        if normal.GetLength() < 1e-20:
            return
        # Planar UVs on the axis plane this face faces most, in metres. Per corner, since
        # the point is shared with neighbours that may face another way.
        axis = max(range(3), key=lambda i: abs(normal[i]))
        u, v = ((1, 2), (2, 0), (0, 1))[axis]
        proto.uvs.extend(Gf.Vec2f(p[u], p[v]) for p in points)
        proto.uv_face_varying = True
        proto.indices.extend(corners)
        proto.counts.append(len(corners))
        proto.face_colors.append(colour)

    def mesh(self, proto: _Proto, vertices, faces, colour) -> None:
        """A mesh as the file has it: points shared between faces, quads kept as quads.

        A DXF mesh's topology is the modeller's, so it is kept: welded points are what
        lets a renderer smooth a cushion, and what a modeller expects to find when it
        selects an edge. Only faces of more than four corners are triangulated, and
        through ear clipping, since a fan from one corner goes wrong on a concave one.
        """
        vertices = list(vertices)
        remap: dict = {}

        def point(i: int) -> int:
            # Only the points a face uses, so a polyface's unused vertices do not come along.
            if i not in remap:
                v = vertices[i]
                remap[i] = len(proto.points)
                proto.points.append(Gf.Vec3f(v.x * self.unit, v.y * self.unit, v.z * self.unit))
            return remap[i]

        for face in faces:
            ring = []
            for i in face:
                if not ring or not vertices[i].isclose(vertices[ring[-1]]):
                    ring.append(i)
            if len(ring) > 1 and vertices[ring[-1]].isclose(vertices[ring[0]]):
                ring.pop()
            if len(ring) < 3:
                continue
            if len(ring) <= 4:
                self.face(proto, [point(i) for i in ring], colour)
                continue
            by_position = {vertices[i].round(9): i for i in ring}
            for tri in mapbox_earcut_3d([vertices[i] for i in ring]):
                self.face(proto, [point(by_position[v.round(9)]) for v in tri], colour)

    def polygon(self, proto: _Proto, vertices, colour) -> None:
        vertices = list(vertices)
        self.mesh(proto, vertices, [range(len(vertices))], colour)

    def curve(self, proto: _Proto, entity, colour) -> bool:
        path = disassemble.make_primitive(entity).path
        if path is None:
            return False
        for sub in path.sub_paths() if path.has_sub_paths else [path]:
            deflection = self.settings.linear_deflection
            if self.settings.relative:
                box = BoundingBox(sub.control_vertices())
                distance = deflection * (box.size.magnitude if box.has_data else 1.0)
            else:
                distance = deflection / self.unit
            points = list(sub.flattening(max(distance, 1e-9), segments=16))
            if len(points) < 2:
                continue
            proto.curve_points.extend(Gf.Vec3f(p.x * self.unit, p.y * self.unit, p.z * self.unit)
                                      for p in points)
            proto.curve_counts.append(len(points))
            proto.curve_colors.append(colour)
        return True

    def add(self, proto: _Proto, entity, kind: str, colour) -> bool:
        """Add one entity to *proto*; False when it is not something this reader brings in."""
        if kind in _DXF_FACES:
            self.polygon(proto, entity.wcs_vertices(), colour)
            return True
        if kind in _DXF_ACIS:
            before = len(proto.counts)
            for body in acis.load_dxf(entity):
                for mesh in acis.mesh_from_body(body):
                    self.mesh(proto, mesh.vertices, mesh.faces, colour)
            return len(proto.counts) > before
        if kind == "MESH" or (kind == "POLYLINE" and (entity.is_poly_face_mesh or entity.is_polygon_mesh)):
            mesh = disassemble.make_primitive(entity).mesh
            if mesh is None:
                return False
            self.mesh(proto, mesh.vertices, mesh.faces, colour)
            return True
        if kind in _DXF_CURVES:
            return self.curve(proto, entity, colour)
        return False

    def collect(self, entities, name: str, in_block: bool) -> tuple:
        """The geometry among *entities* as one prototype, and the INSERTs among them."""
        proto = _Proto(name=name, points=[], counts=[], indices=[], face_colors=[], double_sided=True)
        inserts = []
        for entity in entities:
            if entity.dxf.get("layer", "0").lower() in self.hidden:
                continue
            kind = entity.dxftype()
            if kind == "INSERT":
                inserts.append(entity)
                continue
            try:
                added = self.add(proto, entity, kind, self.colour(entity, in_block))
            except Exception:
                # ACIS with curved faces lands here, as does any entity ezdxf cannot make
                # sense of; one bad entity must not cost the rest of the drawing.
                logger.debug("DXF %s %s not imported", kind, entity.dxf.get("handle", "?"), exc_info=True)
                added = False
            if not added:
                self.skipped[kind] += 1
        return proto, inserts

    def register(self, proto: _Proto) -> int | None:
        if not proto.counts and not proto.curve_counts:
            return None
        digest = _geometry_digest(proto)
        index = self.by_geometry.get(digest)
        if index is None:
            index = len(self.protos)
            self.protos.append(proto)
            self.by_geometry[digest] = index
        return index

    # -- structure -----------------------------------------------------------

    def block(self, name: str) -> tuple:
        if name not in self.blocks:
            # Placeholder first: a block that inserts itself then finds nothing to recurse into.
            self.blocks[name] = (None, [])
            layout = self.doc.blocks.get(name)
            if layout is not None:
                proto, inserts = self.collect(layout, name, in_block=True)
                self.blocks[name] = (self.register(proto), inserts)
        return self.blocks[name]

    def matrix(self, m) -> Gf.Matrix4d:
        # ezdxf's Matrix44 is row-major with row vectors, the same convention as USD, so it
        # goes across as it is; only the translation is in drawing units.
        rows = [list(row) for row in m.rows()]
        rows[3][:3] = [value * self.unit for value in rows[3][:3]]
        return Gf.Matrix4d(*[value for row in rows for value in row])

    def node(self, name: str, matrix: Gf.Matrix4d, proto: int | None, inserts: list, depth: int) -> _Node | None:
        node = _Node(name=name, matrix=matrix)
        children = [child for insert in inserts for child in self.place(insert, depth)]
        if proto is not None:
            self.protos[proto].uses += 1
            if children:
                # An instanceable prim ignores children authored under it, so a block with
                # both its own geometry and nested blocks keeps the geometry a level down.
                children.insert(0, _Node(name="geometry", matrix=Gf.Matrix4d(1.0), proto=proto))
            else:
                node.proto = proto
        node.children = children
        return node if node.proto is not None or node.children else None

    def place(self, insert, depth: int) -> list:
        if depth >= _DXF_MAX_DEPTH:
            return []
        name = insert.dxf.name
        proto, nested = self.block(name)
        # MINSERT: a rows x columns array of the block, each its own placement.
        placements = list(insert.multi_insert()) if insert.mcount > 1 else [insert]
        nodes = []
        for placement in placements:
            node = self.node(name, self.matrix(placement.matrix44()), proto, nested, depth + 1)
            if node is not None:
                nodes.append(node)
        return nodes

    def scene(self) -> _Scene:
        by_layer: dict = {}
        for entity in self.doc.modelspace():
            by_layer.setdefault(entity.dxf.get("layer", "0"), []).append(entity)

        roots = []
        for layer, entities in by_layer.items():
            proto, inserts = self.collect(entities, layer, in_block=False)
            node = self.node(layer, Gf.Matrix4d(1.0), self.register(proto), inserts, 0)
            if node is not None:
                roots.append(node)

        skipped = ", ".join(f"{count:,} {kind}" for kind, count in self.skipped.most_common())
        note = "" if roots else "the drawing read, but held no meshes or linework in model space"
        return _Scene(protos=self.protos, roots=roots, note=note, skipped=skipped)


def _extract_dxf(path: str, settings: _Settings) -> _Scene:
    try:
        doc = ezdxf.readfile(path)
    except ezdxf.DXFStructureError:
        # A file some exporter wrote slightly wrong; recover is slower but forgiving.
        doc, _auditor = recover.readfile(path)
    return _DxfReader(doc, settings).scene()


# ---------------------------------------------------------------------------
# USD side: _Scene -> prims
# ---------------------------------------------------------------------------


def _unique(name: str, taken: set) -> str:
    base = Tf.MakeValidIdentifier(name) or "part"
    candidate = base
    suffix = 1
    while candidate in taken:
        suffix += 1
        candidate = f"{base}_{suffix}"
    taken.add(candidate)
    return candidate


def prototype_scope(stage, path: Sdf.Path):
    """The Scope the shared parts live under, marked so it is never drawn.

    The invisibility is authored HERE, on the scope, and not on the prototypes themselves.
    A reference composes the opinions at and below the prim it targets, so an opinion on
    this scope -- an ancestor of every prototype -- is not carried across to the placements;
    they take their visibility from their own ancestors and render normally. Put it on a
    prototype instead and every placement of it would inherit the invisibility.
    """
    scope = UsdGeom.Scope.Define(stage, path)
    UsdGeom.Imageable(scope).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return scope


def _author_proto(writer: sdf_authoring.Writer, path: Sdf.Path, proto: _Proto, scale: float,
                  texture_size: float = 0.0) -> None:
    """One Xform holding one Mesh -- the shared half of every placement.

    An ordinary `def`, not a `class`. A class prim is the traditional way to hold something
    meant only to be referenced, but everything beneath one is abstract, and abstract prims
    are filtered out of the default child predicate -- so a prototype's own GeomSubsets
    become invisible to `UsdGeom.Subset.GetAllGeomSubsets` and to anything else that walks
    children normally. Keeping them concrete and hiding the scope above them costs nothing
    and leaves the prototypes inspectable with the ordinary APIs.

    Written as specs (sdf_authoring), inside the caller's change block: an assembly has
    thousands of parts, and through the Usd API every attribute is a recomposition.
    """
    writer.define(path, "Xform")
    if proto.counts:
        _author_mesh(writer, path, proto, scale, texture_size)
    if proto.curve_counts:
        _author_curves(writer, path, proto, scale)


def _display_color(spec, colours: list) -> None:
    """displayColor: constant when everything is one colour, uniform when it is not."""
    distinct = {c for c in colours if c is not None}
    if len(distinct) == 1:
        sdf_authoring.primvar(spec, "displayColor", Sdf.ValueTypeNames.Color3fArray,
                              Vt.Vec3fArray([Gf.Vec3f(*next(iter(distinct)))]), UsdGeom.Tokens.constant)
    elif len(distinct) > 1:
        fallback = Gf.Vec3f(0.5, 0.5, 0.5)
        sdf_authoring.primvar(
            spec, "displayColor", Sdf.ValueTypeNames.Color3fArray,
            Vt.Vec3fArray([Gf.Vec3f(*c) if c is not None else fallback for c in colours]),
            UsdGeom.Tokens.uniform,
        )


def _author_curves(writer: sdf_authoring.Writer, path: Sdf.Path, proto: _Proto, scale: float) -> None:
    """The prototype's linework, as one linear BasisCurves beside its mesh."""
    curves = writer.define(path.AppendChild("curves"), "BasisCurves")
    points = Vt.Vec3fArray([Gf.Vec3f(p[0] * scale, p[1] * scale, p[2] * scale) for p in proto.curve_points])
    sdf_authoring.attribute(curves, "points", Sdf.ValueTypeNames.Point3fArray, points)
    sdf_authoring.attribute(curves, "curveVertexCounts", Sdf.ValueTypeNames.IntArray,
                            Vt.IntArray(proto.curve_counts))
    sdf_authoring.attribute(curves, "type", Sdf.ValueTypeNames.Token, UsdGeom.Tokens.linear, uniform=True)
    sdf_authoring.attribute(curves, "extent", Sdf.ValueTypeNames.Float3Array,
                            UsdGeom.PointBased.ComputeExtent(points))
    _display_color(curves, proto.curve_colors)


def _author_mesh(writer: sdf_authoring.Writer, path: Sdf.Path, proto: _Proto, scale: float,
                 texture_size: float) -> None:
    mesh = writer.define(path.AppendChild("mesh"), "Mesh")

    points = Vt.Vec3fArray([Gf.Vec3f(p[0] * scale, p[1] * scale, p[2] * scale) for p in proto.points])
    sdf_authoring.attribute(mesh, "points", Sdf.ValueTypeNames.Point3fArray, points)
    sdf_authoring.attribute(mesh, "faceVertexCounts", Sdf.ValueTypeNames.IntArray, Vt.IntArray(proto.counts))
    sdf_authoring.attribute(mesh, "faceVertexIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray(proto.indices))
    # Without this the default catmullClark would round off every edge the CAD kernel was
    # asked to keep sharp.
    sdf_authoring.attribute(mesh, "subdivisionScheme", Sdf.ValueTypeNames.Token, UsdGeom.Tokens.none,
                            uniform=True)
    sdf_authoring.attribute(mesh, "extent", Sdf.ValueTypeNames.Float3Array,
                            UsdGeom.PointBased.ComputeExtent(points))
    if proto.double_sided:
        sdf_authoring.attribute(mesh, "doubleSided", Sdf.ValueTypeNames.Bool, True, uniform=True)

    # `vertex`, not `faceVarying`: points are never welded across face boundaries, so every
    # point already belongs to exactly one face and one UV. That is half the data of a
    # faceVarying primvar and needs no index array.
    # A DXF mesh shares points between faces that project differently, so its UVs are
    # one per face corner instead. So are those of a part whose pole was closed up into one
    # point (see `_face_uvs`).
    if proto.uv_face_varying:
        interpolation, expected = UsdGeom.Tokens.faceVarying, len(proto.indices)
    else:
        interpolation, expected = UsdGeom.Tokens.vertex, len(proto.points)
    if texture_size > 0.0 and proto.uvs and len(proto.uvs) == expected:
        repeats = 1.0 / texture_size
        sdf_authoring.primvar(
            mesh, "st", Sdf.ValueTypeNames.TexCoord2fArray,
            Vt.Vec2fArray([Gf.Vec2f(uv[0] * repeats, uv[1] * repeats) for uv in proto.uvs]),
            interpolation,
        )

    distinct = {c for c in proto.face_colors if c is not None}
    _display_color(mesh, proto.face_colors)

    # Colour groups as bindable subsets: in STEP the colour IS the material assignment, so
    # these are the handles a shading library binds against later. What
    # UsdGeom.Subset.CreateGeomSubset authors, with no family type.
    if len(distinct) > 1:
        taken: set = set()
        for colour in sorted(distinct):
            faces = [i for i, c in enumerate(proto.face_colors) if c == colour]
            name = _unique("mat_" + "".join(f"{int(round(c * 255)):02x}" for c in colour), taken)
            subset = writer.define(path.AppendChild("mesh").AppendChild(name), "GeomSubset")
            sdf_authoring.attribute(subset, "elementType", Sdf.ValueTypeNames.Token, UsdGeom.Tokens.face,
                                    uniform=True)
            sdf_authoring.attribute(subset, "indices", Sdf.ValueTypeNames.IntArray, Vt.IntArray(faces))
            sdf_authoring.attribute(subset, "familyName", Sdf.ValueTypeNames.Token, "materialBind",
                                    uniform=True)


def _author_node(writer: sdf_authoring.Writer, parent: Sdf.Path, node: _Node, proto_paths: list,
                 settings_instanceable: bool, scale: float, taken: set, counters: dict) -> None:
    path = parent.AppendChild(_unique(node.name, taken))
    spec = writer.define(path, "Xform")

    matrix = Gf.Matrix4d(node.matrix)
    translation = matrix.ExtractTranslation()
    matrix.SetTranslateOnly(translation * scale)
    if not Gf.IsClose(matrix, Gf.Matrix4d(1.0), 1e-12):
        sdf_authoring.transform(spec, matrix)

    if node.proto is not None:
        writer.reference(spec, proto_paths[node.proto])
        counters["parts"] += 1
        # Instancing only earns its keep where the part is placed more than once, and it
        # costs the ability to override anything inside -- including the per-placement colour
        # a component label may carry.
        shared = counters["uses"][node.proto] > 1
        if settings_instanceable and shared and node.color is None:
            spec.instanceable = True
        elif node.color is not None:
            sdf_authoring.primvar(spec, "displayColor", Sdf.ValueTypeNames.Color3fArray,
                                  Vt.Vec3fArray([Gf.Vec3f(*node.color)]), UsdGeom.Tokens.constant)

    child_taken: set = set()
    for child in node.children:
        _author_node(writer, path, child, proto_paths, settings_instanceable, scale, child_taken, counters)


def _flatten(node: _Node, matrix: Gf.Matrix4d, out: list) -> None:
    combined = node.matrix * matrix
    if node.proto is not None:
        out.append(_Node(name=node.name, matrix=combined, proto=node.proto, color=node.color))
    for child in node.children:
        _flatten(child, combined, out)


def _bounds(scene: _Scene) -> Gf.Range3d:
    """The assembly's bounds in metres, from every placed point.

    Every point, not a box per part: a box turned with its part reaches past the part (a
    bar at 45 degrees gets a box 1.4 times as tall), and the bottom of the assembly would
    then sit below its lowest point. Kept on the scene, so a change of Origin is free.

    Args:
        scene: The tessellated file.

    Returns:
        The bounds, empty when nothing is placed.
    """
    if scene.bounds is not None:
        return scene.bounds
    flat: list = []
    for tree in scene.roots:
        _flatten(tree, Gf.Matrix4d(1.0), flat)
    # One part's points at a time: every part of a big assembly in float64 at once is a lot.
    placements: dict = {}
    for leaf in flat:
        placements.setdefault(leaf.proto, []).append(leaf.matrix)
    lowest, highest = np.full(3, np.inf), np.full(3, -np.inf)
    scene.non_finite = 0
    for index, matrices in placements.items():
        proto = scene.protos[index]
        points = np.asarray(Vt.Vec3fArray(proto.points + proto.curve_points), dtype=np.float64).reshape(-1, 3)
        if not len(points):
            continue
        for matrix in matrices:
            matrix = np.asarray(matrix)
            placed = points @ matrix[:3, :3] + matrix[3, :3]
            # One NaN point would make the bounds NaN, and Origin then move nothing.
            finite = np.isfinite(placed).all(axis=1)
            if not finite.all():
                scene.non_finite += int(len(finite) - finite.sum())
                placed = placed[finite]
            if len(placed):
                lowest = np.minimum(lowest, placed.min(axis=0))
                highest = np.maximum(highest, placed.max(axis=0))
    scene.bounds = Gf.Range3d(Gf.Vec3d(*lowest), Gf.Vec3d(*highest)) if np.all(np.isfinite(lowest)) else Gf.Range3d()
    return scene.bounds


def _origin_shift(bounds: Gf.Range3d, origin: str, up: int) -> Gf.Matrix4d | None:
    """The move that puts the chosen point of the assembly on its root's origin.

    Args:
        bounds: The assembly's bounds, in metres (`_bounds`).
        origin: An Origin menu item: "As In File", "Bottom Middle" or "Centre".
        up: The stage's up axis, 1 for Y or 2 for Z: "bottom" is along it.

    Returns:
        The translation to put after every top-level placement, in metres, or None when
        nothing moves. Nothing moves for a value that is no menu item, too: an @Node.param@
        expression hands its text over as written, and "as in file" fell through to Centre.
    """
    if origin not in ("Bottom Middle", "Centre") or bounds.IsEmpty():
        return None
    point = Gf.Vec3d(bounds.GetMidpoint())
    if origin == "Bottom Middle":
        point[up] = bounds.GetMin()[up]
    return Gf.Matrix4d().SetTranslate(-point)


# ---------------------------------------------------------------------------
# Chunk
# ---------------------------------------------------------------------------


def _fingerprint(path: str, settings: _Settings) -> tuple:
    try:
        stat = os.stat(path)
        stamp = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        stamp = (0, 0)
    return (
        path,
        stamp,
        settings.linear_deflection,
        settings.relative,
        settings.angular_deflection,
        settings.parallel,
    )


def _report(node, note: str, parts: int = 0, triangles: int = 0) -> None:
    if readout := node.get_param("readout"):
        readout.value = note
    if out_parts := node.get_param("out_parts"):
        out_parts.value = parts
    if out_tris := node.get_param("out_triangles"):
        out_tris.value = triangles


def file_changed(owner, notice, sender):
    """Suggest a prim path from the file name, the way the Reference chunk does."""
    param = notice.data
    _chunk = param.get_chunk()
    if not _chunk:
        return

    file_param = _chunk.get_param("file_path")
    cad_path = file_param.value if file_param else None
    if not cad_path:
        return

    primpath_param = _chunk.get_param("primpath_location")
    if not primpath_param or chunk_utils.has_expression(primpath_param.raw_value or ""):
        return
    # Only over a location this callback filled in, or none. Inside a change_block this
    # notice arrives after a script has set both values, and filling in then threw the
    # script's location away.
    if primpath_param.value and primpath_param.value != getattr(primpath_param, "filled_in", None):
        return

    asset_name = Tf.MakeValidIdentifier(os.path.splitext(os.path.basename(cad_path))[0])
    suggestion = f"/{asset_name}"
    # A revision with the same file name keeps its root: the prim already there is this
    # chunk's own import, not a clash, and the chunks downstream read it at that path.
    if suggestion != primpath_param.value:
        suggestion = chunk_utils.get_unique_path(param.get_stage(), suggestion)
    primpath_param.value = suggestion
    primpath_param.filled_in = primpath_param.value


def execute(node):
    stage = node.get_stage()

    layer = node.get_edit_context()
    if not layer:
        return

    is_f = chunk.is_param_t(float)
    is_b = chunk.is_param_t(bool)

    given = node.get_param("file_path").value
    if not given:
        _report(node, "pick a STEP, IGES or DXF file")
        return
    if _is_dxf(given):
        if not _HAS_EZDXF:
            _report(node, "ezdxf is not installed — pip install ezdxf")
            return
    elif not _HAS_OCP:
        _report(node, "cadquery-ocp is not installed — pip install cadquery-ocp")
        return
    # Found as USD finds a file: a relative path is from the network's folder.
    cad_path = chunk.resolve_file(node, given)
    if not os.path.isfile(cad_path):
        _report(node, f"no such file: {os.path.basename(given)}")
        return

    settings = _Settings(
        linear_deflection=node.get_param("linear_deflection", is_f).value,
        relative=node.get_param("relative_deflection", is_b).value,
        angular_deflection=node.get_param("angular_deflection", is_f).value,
        parallel=node.get_param("parallel", is_b).value,
    )

    fingerprint = _fingerprint(cad_path, settings)
    cached = _CACHE.get(node.get_layer_identifier())
    if cached is not None and cached[0] == fingerprint:
        scene = cached[1]
    else:
        try:
            scene = _extract(cad_path, settings)
        except Exception as exc:
            logger.exception("CAD import failed")
            _report(node, f"read failed: {exc}")
            return
        if len(_CACHE) > 32:
            # A deleted chunk leaves its tessellation behind, and a CAD scene is not small.
            _CACHE.clear()
        _CACHE[node.get_layer_identifier()] = (fingerprint, scene)

    if not scene.roots:
        _report(node, scene.note or "nothing to import")
        return

    raw_path = node.get_param("primpath_location").value
    if not raw_path:
        _report(node, "set a location to import to")
        return

    scale = node.get_param("extra_scale", is_f).value / UsdGeom.GetStageMetersPerUnit(stage)
    texture_size = node.get_param("texture_size", is_f).value if node.get_param("generate_uvs", is_b).value else 0.0
    keep_hierarchy = node.get_param("keep_hierarchy", is_b).value
    instance_parts = node.get_param("instance_parts", is_b).value

    if keep_hierarchy:
        tops = list(scene.roots)
    else:
        tops = []
        for tree in scene.roots:
            _flatten(tree, Gf.Matrix4d(1.0), tops)
    origin = node.get_param("origin").value
    moves = origin in _ORIGINS[1:]
    if moves and np is None:
        _report(node, "numpy is not installed — pip install numpy")
        return
    up = 1 if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y else 2
    shift = _origin_shift(_bounds(scene), origin, up) if moves else None
    if shift is not None:
        tops = [replace(top, matrix=top.matrix * shift) for top in tops]

    counters = {"parts": 0, "uses": [p.uses for p in scene.protos]}

    with Usd.EditContext(stage, chunk_utils.edit_target(stage, layer)):
        primpath_param = node.get_param("primpath_location")
        for target_path in chunk_utils.author_in_variant_contexts(stage, primpath_param):
            root = chunk_utils.define_with_ancestors(stage, target_path, "Xform")
            root_path = root.GetPath()

            proto_scope = root_path.AppendChild("Prototypes")
            prototype_scope(stage, proto_scope)
            writer = sdf_authoring.Writer(stage)
            with Sdf.ChangeBlock():
                proto_paths = []
                taken: set = set()
                for proto in scene.protos:
                    proto_path = proto_scope.AppendChild(_unique(proto.name, taken))
                    _author_proto(writer, proto_path, proto, scale, texture_size)
                    proto_paths.append(proto_path)

                taken = set()
                for top in tops:
                    _author_node(writer, root_path, top, proto_paths, instance_parts, scale, taken, counters)

    # Triangles, not faces: a DXF keeps its quads, and a quad is two.
    unique_by_proto = [sum(p.counts) - 2 * len(p.counts) for p in scene.protos]
    triangles = sum(n * p.uses for n, p in zip(unique_by_proto, scene.protos))
    unique = sum(unique_by_proto)
    shared = f", {unique:,} unique" if unique != triangles else ""
    curves = sum(len(p.curve_counts) * p.uses for p in scene.protos)
    extra = f" · {curves:,} curves" if curves else ""
    if scene.skipped:
        extra += f" · skipped {scene.skipped}"
    if moves and scene.non_finite:
        extra += f" · Origin left out {scene.non_finite:,} NaN/inf point{'s' if scene.non_finite != 1 else ''}"
    _report(
        node,
        f"{counters['parts']:,} parts · {len(scene.protos):,} distinct · {triangles:,} tris{shared}{extra}",
        parts=counters["parts"],
        triangles=triangles,
    )


def main():
    cad_chunk = chunk.Chunk("CAD Import")

    file_browser = chunk.FileBrowser("file_path", "CAD File", extensions=_EXTENSIONS)
    # Open, never save: this chunk only ever reads the file it is pointed at.
    file_browser.set_flag(_PF.FILE_EXISTING)
    file_browser.add_callback(file_changed)
    cad_chunk.add_param(file_browser)

    cad_chunk.add_param(
        chunk.LineEdit(
            "primpath_location",
            "Insert to location",
            tooltip="Where the assembly's root Xform goes. Filled in from the file name\n"
            "when you pick one.",
        )
    )

    cad_chunk.add_param(
        chunk.Label(
            "readout",
            "nothing imported yet",
            default_value="nothing imported yet",
            tooltip="What the last import produced.",
        )
    )

    tessellation = chunk.Group("Tessellation", icon="grid", flags=_GF)
    tessellation.add_params(
        [
            chunk.Slider(
                "linear_deflection",
                "Linear Deflection",
                min_value=0.0001,
                max_value=0.5,
                default_value=0.01,
                tooltip="How far the triangles may sag away from the true B-rep surface —\n"
                "the tessellation rate. Smaller is finer and slower.\n"
                "Relative: a fraction of each edge's own size, so small parts in a\n"
                "big assembly still get enough triangles. Absolute: metres.\n"
                "For a DXF this is how finely arcs, circles and splines are flattened.",
            ),
            chunk.Checkbox(
                "relative_deflection",
                "Relative",
                default_value=True,
                tooltip="Scale the deflection by each edge's size instead of taking it as an\n"
                "absolute distance. Leave this on for an assembly whose parts differ\n"
                "wildly in size; turn it off when you want one guaranteed tolerance.",
            ),
            chunk.Slider(
                "angular_deflection",
                "Angular Deflection",
                min_value=1.0,
                max_value=60.0,
                default_value=20.0,
                tooltip="Largest angle, in degrees, between neighbouring facets around a\n"
                "curve. This is what stops a small hole from becoming a hexagon\n"
                "however tight the linear deflection is.",
            ),
            chunk.Checkbox(
                "parallel",
                "Parallel Meshing",
                default_value=True,
                tooltip="Mesh faces on all cores. Off is slower but deterministic in its\n"
                "memory use, which matters on a very large assembly.",
            ),
        ]
    )
    cad_chunk.add_param(tessellation)

    structure = chunk.Group("Structure", icon="layers", flags=_GF)
    structure.add_params(
        [
            chunk.Checkbox(
                "keep_hierarchy",
                "Keep Assembly Hierarchy",
                default_value=True,
                tooltip="Mirror the CAD assembly tree as nested Xforms. Off flattens every\n"
                "part directly under the root with its transform baked into place —\n"
                "simpler to select, but the structure is gone.",
            ),
            chunk.Checkbox(
                "instance_parts",
                "Instance Repeated Parts",
                default_value=True,
                tooltip="Mark a placement instanceable when the same part appears more than\n"
                "once. A hundred identical fasteners then cost one mesh. Note that\n"
                "direct material binding does not compose inside an instance — bind\n"
                "through a collection instead.",
            ),
            chunk.Checkbox(
                "generate_uvs",
                "Generate UVs",
                default_value=True,
                tooltip="Author an `st` primvar from each B-rep face's own surface\n"
                "parameterisation, rescaled so texel density is even across the part.\n"
                "Needed by any material with texture maps in it -- without UVs a\n"
                "tiling MaterialX surface renders as a flat colour. A DXF has no\n"
                "parameterisation, so its faces get a planar projection in metres.",
            ),
            chunk.Slider(
                "texture_size",
                "Texture Size (m)",
                min_value=0.001,
                max_value=10.0,
                default_value=0.25,
                tooltip="How much of the real part one tile of the texture covers, in\n"
                "metres. 0.25 means a repeating material tiles every 250 mm. This is\n"
                "the knob that decides whether a brushed-metal finish reads as\n"
                "machining marks or as corduroy.",
            ),
            chunk.Slider(
                "extra_scale",
                "Extra Scale",
                min_value=0.0001,
                max_value=1000.0,
                default_value=1.0,
                tooltip="Multiplier applied on top of the file's declared units, which are\n"
                "already converted to the stage's units. Only needed when a file\n"
                "lies about what it is in — which, in CAD, happens.",
            ),
            chunk.Menu(
                "origin",
                "Origin",
                menu_items=list(_ORIGINS),
                default_value=_ORIGINS[0],
                tooltip="Which point of the assembly sits on the location's origin.\n"
                "As In File: the CAD file's own origin, which can be far from the part.\n"
                "Bottom Middle: the middle of its base, along the stage's up axis, as a\n"
                "SimReady asset has it: it stands on the ground where it is put, and a\n"
                "rigid body on the location has its parts round its origin.\n"
                "Centre: the middle of its bounds.",
            ),
        ]
    )
    cad_chunk.add_param(structure)

    out_parts = chunk.Slider(
        "out_parts",
        "Parts Out",
        is_int=True,
        max_value=100_000_000,
        flags=_PF.OUTPUT,
        tooltip="Read-only. Part placements the last import authored.",
    )
    out_parts.set_state(chunk.ChunkFlags.State.DISABLED)
    cad_chunk.add_param(out_parts)

    out_triangles = chunk.Slider(
        "out_triangles",
        "Triangles Out",
        is_int=True,
        max_value=1_000_000_000,
        flags=_PF.OUTPUT,
        tooltip="Read-only. Triangles in the imported assembly, counting every placement.",
    )
    out_triangles.set_state(chunk.ChunkFlags.State.DISABLED)
    cad_chunk.add_param(out_triangles)

    return cad_chunk


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="cube",
        requirements=["cadquery-ocp>=7.8,<9", "ezdxf>=1.1", "numpy>=1.24,<3"],
        cache_cook=True,
        description=(
            """
        Imports STEP, IGES or DXF CAD files as USD, keeping hierarchy, instancing and colours.

        Imports a STEP or IGES assembly as USD through OpenCASCADE's XCAF reader, or
        a DXF drawing through ezdxf.

        Keeps the three things a converter usually drops: the assembly hierarchy (as
        nested Xforms), part instancing (a repeated part is tessellated once into a
        prim under an invisible Prototypes scope, and each placement references it),
        and per-face colour (as GeomSubsets in the materialBind family, ready for a
        material library to bind against).

        Points are not welded across B-rep face boundaries, so renderer-computed
        normals smooth within a face and crease between them — curved surfaces stay
        smooth and machined edges stay sharp with no authored normals.

        Origin moves the whole assembly so the middle of its base (or of its bounds)
        sits on the location's origin, as a SimReady asset has it, instead of wherever
        the CAD file put its origin.

        A DXF's blocks become the instanced parts and its INSERTs their placements,
        with model space split into one Xform per layer. Meshes, 3D faces and
        flat-faced ACIS solids come in as meshes, lines/arcs/splines as BasisCurves.
        Curved ACIS solids, text, hatches and dimensions are skipped and counted.
        """
        ),
    )
