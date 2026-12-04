"""The sweep: does the tube sit on the curve, and are its UVs usable.

The motivating measurement, for anyone wondering why this chunk exists at all: rendering the
same BasisCurves with and without a `primvars:st`, through the three delegates in the 26.05
bundle, Storm's two images differ and V-Ray's and Cycles' are pixel-identical. Curves cannot
be textured there. A Mesh with st can, V-Ray included.
"""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

from usd_chunks import Scene, chunk_registry
from usd_chunks.chunk_scene import SceneSender


class _DummyScene(SceneSender):
    def get_stage(self):
        return None

    def get_selected_prims(self):
        return []


chunk_registry.ChunkRegistry().initialize(_DummyScene(), "pytest")
ctm = importlib.import_module("chunks.modelling.curves_to_mesh")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _line(n=8, length=7.0):
    """A straight run along +X, which makes every expectation checkable by hand."""
    return np.stack([
        np.linspace(0.0, length, n),
        np.zeros(n),
        np.zeros(n),
    ], axis=1)


def _arc(n=24, radius=5.0):
    """A quarter turn in XY -- a curve with real curvature for the frame to cope with."""
    t = np.linspace(0.0, math.pi / 2.0, n)
    return np.stack([np.cos(t) * radius, np.sin(t) * radius, np.zeros(n)], axis=1)


def _sweep_one(points, radius=0.5, sides=6, uv_mode=ctm._UV_PER_STRAND, tiling=1.0,
               kind=UsdGeom.Tokens.linear, around=1.0):
    # build_mesh takes radii; _read_strands is what halves authored widths into them.
    radii = np.full(len(points), radius)
    return ctm.build_mesh([(points, radii)], kind, UsdGeom.Tokens.bspline,
                          sides, 4, uv_mode, tiling, 1.0, around)


def _curves_prim(stage, path="/World/Curves", points=None, widths=None,
                 kind=UsdGeom.Tokens.linear):
    points = _line() if points is None else points
    curves = UsdGeom.BasisCurves.Define(stage, path)
    curves.CreateTypeAttr().Set(kind)
    if kind == UsdGeom.Tokens.cubic:
        curves.CreateBasisAttr().Set(UsdGeom.Tokens.bspline)
    curves.CreateWrapAttr().Set(UsdGeom.Tokens.nonperiodic)
    curves.CreateCurveVertexCountsAttr().Set([len(points)])
    curves.CreatePointsAttr().Set([Gf.Vec3f(*p) for p in points])
    curves.CreateWidthsAttr().Set(widths or [1.0] * len(points))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    return curves


# ---------------------------------------------------------------------------
# the tube is where the curve is
# ---------------------------------------------------------------------------

def test_a_swept_tube_surrounds_the_line_it_came_from() -> None:
    built = _sweep_one(_line(), radius=0.5)
    points = built[0]

    assert points is not None and len(points)
    # Every vertex is exactly one radius from the axis it was swept along.
    distance = np.linalg.norm(points[:, 1:], axis=1)
    assert distance == pytest.approx(0.5, abs=1e-6)
    # And it spans the line's own length, no further.
    assert points[:, 0].min() == pytest.approx(0.0, abs=1e-6)
    assert points[:, 0].max() == pytest.approx(7.0, abs=1e-6)


def test_a_cubic_curve_is_evaluated_not_swept_along_its_control_points() -> None:
    """A B-spline does not pass through its CVs. Sweeping the hull directly puts the mesh
    beside the curve the renderer draws -- worst at the ends, which is where Vine pins its
    roots. The give-away is the span: the evaluated centreline of an unpinned spline is
    strictly shorter than its control polygon."""
    points = _line(n=8, length=7.0)
    built = _sweep_one(points, radius=0.1, kind=UsdGeom.Tokens.cubic)

    span = built[0][:, 0].max() - built[0][:, 0].min()
    assert span < 7.0 - 0.5, "the hull was swept verbatim; the basis was never evaluated"
    assert span > 3.0, "evaluation collapsed the curve"


def test_a_pinned_cubic_curve_reaches_its_ends() -> None:
    """Vine triples its end control points so the spline reaches where the vine grew. The
    sweep has to reproduce that, or every vine lifts off the wall at the root."""
    line = _line(n=6, length=5.0)
    pinned = np.concatenate([line[:1], line[:1], line, line[-1:], line[-1:]])
    built = _sweep_one(pinned, radius=0.1, kind=UsdGeom.Tokens.cubic)

    assert built[0][:, 0].min() == pytest.approx(0.0, abs=1e-3)
    assert built[0][:, 0].max() == pytest.approx(5.0, abs=1e-3)


# ---------------------------------------------------------------------------
# UVs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("line", [_line(), _arc()], ids=["line", "arc"])
def test_a_tube_faces_outward(line) -> None:
    """Each face's winding (right-handed) points away from the curve it was swept round. An
    inside-out tube shades dark in a renderer and is pushed inward by anything that moves
    points along their normals (a displacement, Solidify)."""
    points, _normals, _st, counts, indices = _sweep_one(line, radius=0.5, sides=8)
    quads = points[indices.reshape(-1, 4)]
    facing = np.cross(quads[:, 1] - quads[:, 0], quads[:, 2] - quads[:, 0])
    centre = quads.mean(axis=1)
    nearest = line[np.argmin(((centre[:, None] - line[None]) ** 2).sum(-1), axis=1)]
    assert ((facing * (centre - nearest)).sum(-1) > 0).all()


def test_u_runs_once_around_the_tube_without_a_reversed_seam() -> None:
    """The seam ring is duplicated so u can run a clean 0..1. Sharing one vertex there would
    make it hold both ends at once and the texture would run backwards down that column."""
    sides = 8
    built = _sweep_one(_line(), sides=sides)
    st = built[2]

    ring = st[:sides + 1]
    assert ring[:, 0] == pytest.approx(np.linspace(0.0, 1.0, sides + 1))


def test_v_runs_nose_to_tail_over_each_strand() -> None:
    built = _sweep_one(_line(length=7.0), uv_mode=ctm._UV_PER_STRAND)
    v = built[2][:, 1]

    assert v.min() == pytest.approx(0.0)
    assert v.max() == pytest.approx(1.0)


def test_by_length_keeps_texel_density_across_strands_of_different_length() -> None:
    """Per Strand gives every strand the whole texture, so a long one is stretched. By Length
    measures in scene units instead, which is the point of having the choice."""
    short = _sweep_one(_line(length=2.0), uv_mode=ctm._UV_BY_LENGTH)[2][:, 1].max()
    long = _sweep_one(_line(length=8.0), uv_mode=ctm._UV_BY_LENGTH)[2][:, 1].max()

    assert short == pytest.approx(2.0, abs=1e-5)
    assert long == pytest.approx(8.0, abs=1e-5)
    assert long / short == pytest.approx(4.0, rel=1e-4)


def test_tiling_multiplies_the_repeats() -> None:
    once = _sweep_one(_line(), uv_mode=ctm._UV_PER_STRAND, tiling=1.0)[2][:, 1].max()
    thrice = _sweep_one(_line(), uv_mode=ctm._UV_PER_STRAND, tiling=3.0)[2][:, 1].max()

    assert thrice / once == pytest.approx(3.0)


def test_proportional_keeps_one_tile_square() -> None:
    """The default, and the reason it is the default: at a vine's proportions Per Strand
    squeezes the whole texture into a strand twelve times longer than it is round, which
    reads as no texture at all rather than as a stretched one. Proportional measures v in
    circumferences, so a tile covers a square patch of surface.
    """
    radius, length = 0.2, 15.0
    built = _sweep_one(_line(length=length), radius=radius, uv_mode=ctm._UV_PROPORTIONAL)
    st = built[2]

    circumference = 2.0 * math.pi * radius
    # u spans one wrap (the circumference); v should span the length measured in those same
    # circumferences, so the two axes share a scale.
    assert st[:, 0].max() == pytest.approx(1.0)
    assert st[:, 1].max() == pytest.approx(length / circumference, rel=1e-4)


def test_proportional_is_the_default_the_chunk_offers() -> None:
    assert ctm._UV_MODES[0] == ctm._UV_PROPORTIONAL


def test_repeats_around_wraps_the_texture_more_than_once() -> None:
    once = _sweep_one(_line(), around=1.0)[2][:, 0].max()
    twice = _sweep_one(_line(), around=2.0)[2][:, 0].max()

    assert once == pytest.approx(1.0)
    assert twice == pytest.approx(2.0)


def test_there_is_one_uv_per_point() -> None:
    """st is authored at vertex interpolation, so a mismatch is a malformed mesh rather than
    a wrong-looking one."""
    built = _sweep_one(_arc(), sides=5)
    points, _normals, st, _counts, _indices = built

    assert len(st) == len(points)


# ---------------------------------------------------------------------------
# the frame
# ---------------------------------------------------------------------------

def test_the_cross_section_does_not_spin_as_the_curve_turns() -> None:
    """The naive frame -- rebuilt per sample from a fixed up-vector -- twists around a bend,
    and a texture shows that up immediately as a barber pole. The rotation-minimising frame
    turns only as much as the curve forces it to."""
    points = _arc(n=40)
    tangents, normals, _ = ctm._frames(points)

    # Consecutive normals stay as close together as the tangents do: no extra roll.
    normal_turn = np.degrees(np.arccos(np.clip(
        np.einsum("ij,ij->i", normals[:-1], normals[1:]), -1.0, 1.0)))
    tangent_turn = np.degrees(np.arccos(np.clip(
        np.einsum("ij,ij->i", tangents[:-1], tangents[1:]), -1.0, 1.0)))

    assert normal_turn.max() <= tangent_turn.max() + 1e-6


def test_the_frame_stays_orthonormal_all_the_way_along() -> None:
    points = _arc(n=30)
    tangents, normals, binormals = ctm._frames(points)

    assert np.abs(np.einsum("ij,ij->i", tangents, normals)).max() < 1e-6
    assert np.abs(np.linalg.norm(normals, axis=1) - 1.0).max() < 1e-6
    assert np.abs(np.linalg.norm(binormals, axis=1) - 1.0).max() < 1e-6


def test_a_repeated_point_does_not_break_the_frame() -> None:
    """Vine pins its ends by tripling them, so duplicated samples are the normal case here,
    not an edge one -- and a zero-length segment has no direction to build a frame from."""
    line = _line(n=5)
    doubled = np.concatenate([line[:1], line[:1], line, line[-1:], line[-1:]])

    built = _sweep_one(doubled, radius=0.3)

    assert built is not None
    assert np.isfinite(built[0]).all(), "the frame produced NaNs on a zero-length segment"


# ---------------------------------------------------------------------------
# topology
# ---------------------------------------------------------------------------

def test_every_face_is_a_quad_and_indexes_a_real_point() -> None:
    built = _sweep_one(_arc(n=12), sides=7)
    points, _n, _st, counts, indices = built

    assert set(counts.tolist()) == {4}
    assert len(indices) == len(counts) * 4
    assert indices.min() >= 0
    assert indices.max() < len(points)


def test_two_strands_come_back_as_one_mesh_with_separate_tubes() -> None:
    """Indices of the second strand have to be offset past the first, or its faces reach back
    into the wrong tube and the mesh folds in on itself."""
    a = _line(n=6)
    b = _line(n=6) + np.array([0.0, 10.0, 0.0])
    radii = np.full(6, 0.5)
    built = ctm.build_mesh([(a, radii), (b, radii)], UsdGeom.Tokens.linear,
                           UsdGeom.Tokens.bspline, 6, 4, ctm._UV_PER_STRAND, 1.0, 1.0)

    points, _n, _st, _counts, indices = built
    assert indices.max() < len(points)
    # The two tubes stay a strand apart rather than being welded together.
    assert points[:, 1].max() - points[:, 1].min() > 9.0


def test_width_scale_multiplies_the_radius() -> None:
    radii = np.full(8, 1.0)
    thin = ctm.build_mesh([(_line(), radii)], UsdGeom.Tokens.linear, UsdGeom.Tokens.bspline,
                          6, 4, ctm._UV_PER_STRAND, 1.0, 1.0)[0]
    thick = ctm.build_mesh([(_line(), radii)], UsdGeom.Tokens.linear, UsdGeom.Tokens.bspline,
                           6, 4, ctm._UV_PER_STRAND, 1.0, 3.0)[0]

    assert np.linalg.norm(thick[:, 1:], axis=1).max() == pytest.approx(
        np.linalg.norm(thin[:, 1:], axis=1).max() * 3.0)


# ---------------------------------------------------------------------------
# reading the curves off a stage
# ---------------------------------------------------------------------------

def test_widths_are_read_whatever_interpolation_they_were_authored_at() -> None:
    stage = Usd.Stage.CreateInMemory()
    curves = _curves_prim(stage)
    curves.GetWidthsAttr().Set([2.0])
    curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)

    strands, _kind, _basis = ctm._read_strands(curves.GetPrim())

    assert len(strands) == 1
    assert strands[0][1] == pytest.approx(1.0)  # radius, so half the width


def test_a_curve_under_a_transform_is_swept_where_it_appears() -> None:
    """The Mesh is authored without a transform of its own, so the sweep has to bake the
    curve's. A tube that ignored it would land at the origin while the curve is elsewhere."""
    stage = Usd.Stage.CreateInMemory()
    group = UsdGeom.Xform.Define(stage, "/World")
    group.AddTranslateOp().Set(Gf.Vec3d(100.0, 0.0, 0.0))
    curves = _curves_prim(stage, "/World/Curves")

    strands, _kind, _basis = ctm._read_strands(curves.GetPrim())

    assert strands[0][0][:, 0].min() == pytest.approx(100.0)


def test_a_scaled_group_scales_the_tube_too() -> None:
    stage = Usd.Stage.CreateInMemory()
    group = UsdGeom.Xform.Define(stage, "/World")
    group.AddScaleOp().Set(Gf.Vec3f(2.0, 2.0, 2.0))
    curves = _curves_prim(stage, "/World/Curves")

    strands, _kind, _basis = ctm._read_strands(curves.GetPrim())

    # width 1.0 -> radius 0.5, doubled by the group.
    assert strands[0][1] == pytest.approx(1.0)


def test_every_curves_prim_under_the_pick_is_found() -> None:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    _curves_prim(stage, "/World/A")
    _curves_prim(stage, "/World/B")

    found = ctm._curve_prims(stage.GetPrimAtPath("/World"), recurse=True)
    assert len(found) == 2
    assert ctm._curve_prims(stage.GetPrimAtPath("/World"), recurse=False) == []


# ---------------------------------------------------------------------------
# what is deliberately NOT authored
# ---------------------------------------------------------------------------

def test_the_mesh_carries_no_normals_because_v_ray_drops_uvs_when_it_does() -> None:
    """Not an oversight to tidy up later, so it is pinned here.

    hdVRay stops reading a mesh's primvars when `normals` is authored alongside
    subdivisionScheme=none: the texture silently vanishes and the surface renders its
    fallback colour -- the exact symptom this chunk exists to cure. Measured by rendering
    the same swept vine five ways and diffing against an untextured render: st at vertex,
    varying and faceVarying interpolation all fail while normals are present, and both
    dropping the normals and letting the mesh subdivide fix it.

    So the choice is smooth shading or textures, and textures are the point. `sides` is what
    governs how round the tube looks instead.
    """
    stage = Usd.Stage.CreateInMemory()
    built = _sweep_one(_arc(n=10), sides=8)
    ctm._author(stage, "/World/Mesh", built, None)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Mesh"))

    # HasAuthoredValue, not HasAttribute: `normals` is declared by the Mesh schema, so it
    # answers True whether or not anything ever wrote to it.
    assert not mesh.GetNormalsAttr().HasAuthoredValue(), (
        "authoring normals here is what stops V-Ray texturing the tube"
    )
    assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none


def test_the_authored_mesh_has_st_at_vertex_interpolation() -> None:
    stage = Usd.Stage.CreateInMemory()
    built = _sweep_one(_arc(n=10), sides=8)
    ctm._author(stage, "/World/Mesh", built, None)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Mesh"))

    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    assert st and st.HasValue()
    assert st.GetInterpolation() == UsdGeom.Tokens.vertex
    assert len(st.Get()) == len(mesh.GetPointsAttr().Get())


def test_the_curves_colour_carries_over_so_the_tube_is_not_suddenly_grey() -> None:
    stage = Usd.Stage.CreateInMemory()
    source = _curves_prim(stage, "/World/Src")
    source.CreateDisplayColorAttr().Set([Gf.Vec3f(0.18, 0.42, 0.15)])
    built = _sweep_one(_line(), sides=6)

    ctm._author(stage, "/World/Mesh", built, source.GetPrim())

    colour = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Mesh")).GetDisplayColorAttr().Get()
    assert colour and tuple(colour[0]) == pytest.approx((0.18, 0.42, 0.15))


# ---------------------------------------------------------------------------
# the chunk as the host builds it
# ---------------------------------------------------------------------------

def test_execute_can_find_every_param_it_reads() -> None:
    """The sweep maths had tests from the start; main() did not, and a rename that landed in
    execute() but not in main() left every cook raising AttributeError on a None param. The
    unit tests all called build_mesh directly and saw none of it.

    So: build the chunk the way the registry does, and check each name execute() asks for is
    actually there.
    """
    module = chunk_registry.ChunkRegistry().get_chunk_module("curves_to_mesh")
    chunk_obj = (module.create() if module.loaded else module.load())[0]

    for name in ("curves_prim", "primpath_location", "readout", "out_mesh",
                 "sides", "segments", "width_scale", "recurse",
                 "uv_mode", "tiles_along", "tiles_around"):
        assert chunk_obj.get_param(name) is not None, f"execute() reads {name!r}, main() has no such param"


def test_a_cook_with_no_curves_picked_says_so_instead_of_raising() -> None:
    """The first thing that happens to this chunk is being added with nothing wired in."""
    module = chunk_registry.ChunkRegistry().get_chunk_module("curves_to_mesh")
    chunk_obj = (module.create() if module.loaded else module.load())[0]

    # No stage: execute has to bail on its own guard rather than reach for a param.
    ctm.execute(chunk_obj)


# ---------------------------------------------------------------------------
# Ribbon: a flat strip on the ground
# ---------------------------------------------------------------------------

def _ribbon(points, radius=2.0, up=(0.0, 0.0, 1.0)):
    radii = np.full(len(points), radius)
    return ctm.build_mesh([(points, radii)], UsdGeom.Tokens.linear, UsdGeom.Tokens.bspline,
                          6, 4, ctm._UV_PROPORTIONAL, 1.0, 1.0, 1.0, ctm._PROFILE_RIBBON, up)


def _ground_arc(n=40, radius=20.0):
    a = np.linspace(0.0, 1.5 * math.pi, n)
    return np.stack([radius * np.cos(a), radius * np.sin(a), np.zeros(n)], axis=1)


def test_a_ribbon_lies_flat_the_curves_width_wide() -> None:
    points, _normals, _st, counts, indices = _ribbon(_ground_arc())
    assert np.allclose(points[:, 2], 0.0)                     # level all the way round
    r = np.hypot(points[:, 0], points[:, 1])
    # 4 wide, either side of the curve (a polyline arc, so within a chord's sag)
    assert np.allclose(r[0::2], 18.0, atol=0.01) and np.allclose(r[1::2], 22.0, atol=0.01)
    assert (counts == 4).all() and indices.max() < len(points)


def test_a_ribbon_faces_the_sky() -> None:
    points, _normals, _st, counts, indices = _ribbon(_ground_arc())
    quads = points[indices.reshape(-1, 4)]
    n = np.cross(quads[:, 1] - quads[:, 0], quads[:, 2] - quads[:, 0])
    assert (n[:, 2] > 0).all()


def test_a_ribbon_runs_u_across_and_v_along_with_square_tiles() -> None:
    points, _normals, st, _counts, _indices = _ribbon(_line(n=11, length=40.0), radius=2.0)
    assert set(np.round(st[:, 0], 6)) == {0.0, 1.0}
    assert st[:, 1].max() == pytest.approx(40.0 / 4.0)         # one tile per width


def test_a_ribbon_follows_a_y_up_stage() -> None:
    line = _line(n=5, length=10.0)
    flat = np.stack([line[:, 0], np.zeros(len(line)), line[:, 1]], axis=1)  # along x/z
    points, *_ = _ribbon(flat, radius=1.0, up=(0.0, 1.0, 0.0))
    assert np.allclose(points[:, 1], 0.0)


# ---------------------------------------------------------------------------
# cooked through the Scene API: the vine-to-mesh workflow
# ---------------------------------------------------------------------------

#: Two linear strands, still and with growth, plus a time-sampled copy that grows between
#: frames 1 and 3 -- what a Vine writes with Animate Growth on.
_CURVES = """#usda 1.0
def BasisCurves "Still"
{
    uniform token type = "linear"
    int[] curveVertexCounts = [3, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (0, 2, 0)]
    float[] widths = [0.2, 0.2, 0.2, 0.2, 0.2] (interpolation = "vertex")
    float[] primvars:growth = [0, 0.5, 1, 0, 1] (interpolation = "vertex")
}

def BasisCurves "Growing"
{
    uniform token type = "linear"
    int[] curveVertexCounts = [3]
    int[] curveVertexCounts.timeSamples = {1: [], 2: [2], 3: [3]}
    point3f[] points = [(0, 0, 5), (1, 0, 5), (2, 0, 5)]
    point3f[] points.timeSamples = {1: [], 2: [(0, 0, 5), (1, 0, 5)], 3: [(0, 0, 5), (1, 0, 5), (2, 0, 5)]}
    float[] widths = [0.2, 0.2, 0.2] (interpolation = "vertex")
    float[] widths.timeSamples = {1: [], 2: [0.2, 0.2], 3: [0.2, 0.2, 0.2]}
}
"""


def _cooked(**params):
    scene = Scene.new()
    curves = scene.create.inline_usd(code=_CURVES)
    tube = scene.create.curves_to_mesh(curves, primpath_location="/Tube", **params)
    return scene, tube


def test_the_swept_curves_are_hidden_so_they_are_not_drawn_twice() -> None:
    scene, _tube = _cooked(curves_prim="/Still")
    with scene:
        stage = scene.get_stage()
        assert UsdGeom.Imageable(stage.GetPrimAtPath("/Still")).ComputeVisibility() == UsdGeom.Tokens.invisible
        assert UsdGeom.Imageable(stage.GetPrimAtPath("/Tube")).ComputeVisibility() == UsdGeom.Tokens.inherited


def test_hide_curves_off_leaves_them_showing() -> None:
    scene, _tube = _cooked(curves_prim="/Still", hide_source=False)
    with scene:
        visibility = UsdGeom.Imageable(scene.get_stage().GetPrimAtPath("/Still")).ComputeVisibility()
        assert visibility == UsdGeom.Tokens.inherited


def test_the_mesh_is_there_even_with_nothing_to_sweep() -> None:
    """A material bound to the Mesh output has to find a prim before anything is painted."""
    scene, tube = _cooked(curves_prim="/Nothing")
    with scene:
        mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/Tube"))
        assert mesh and len(mesh.GetPointsAttr().Get()) == 0
        assert tube.get_param("out_mesh").value == "/Tube"


def test_the_growth_primvar_comes_across_one_value_per_point() -> None:
    scene, _tube = _cooked(curves_prim="/Still", sides=4)
    with scene:
        mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/Tube"))
        growth = UsdGeom.PrimvarsAPI(mesh).GetPrimvar(ctm.GROWTH_PRIMVAR)
        values = np.asarray(growth.Get())
        assert growth.GetInterpolation() == UsdGeom.Tokens.vertex
        assert len(values) == len(mesh.GetPointsAttr().Get())
        # Ring by ring, from the root of the first strand: 0, then 0.5, then 1.
        assert values[:5].tolist() == [0.0] * 5 and values[5:10].tolist() == [0.5] * 5


def test_animated_curves_give_an_animated_mesh() -> None:
    scene, tube = _cooked(curves_prim="/Growing")
    with scene:
        points = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/Tube")).GetPointsAttr()
        assert points.GetTimeSamples() == [1.0, 2.0, 3.0]
        assert len(points.Get(1)) == 0
        assert 0 < len(points.Get(2)) < len(points.Get(3))
        assert np.array_equal(np.asarray(points.Get(3)), np.asarray(points.Get()))
        assert "3 frames" in tube.get_param("readout").value
