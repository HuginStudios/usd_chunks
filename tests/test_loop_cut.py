"""Loop Cut slices a whole mesh across an axis, through triangles and n-gons too, so a Profile Solid can be bent."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _read(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return (np.asarray(mesh.GetPointsAttr().Get(), dtype=float), list(mesh.GetFaceVertexCountsAttr().Get()),
            list(mesh.GetFaceVertexIndicesAttr().Get()))


def _closed(counts, indices):
    half, start = set(), 0
    for n in counts:
        face = indices[start : start + n]
        start += n
        half.update(zip(face, face[1:] + face[:1]))
    return all((b, a) in half for a, b in half)


def _crossing(points, counts, indices, axis, at):
    """How many faces straddle the plane at `at` on `axis` (points on both sides of it)."""
    out, start = 0, 0
    for n in counts:
        c = points[indices[start : start + n], axis]
        start += n
        out += bool(c.min() < at - 1e-6 and c.max() > at + 1e-6)
    return out


# A leaf with no edge near the X axis: Profile Solid's caps are triangles, so no ring of quads crosses X.
LEAF = "0 0, 0.3 0.12, 0.6 0.2, 0.9 0.12, 1.2 0, 0.9 -0.12, 0.6 -0.2, 0.3 -0.12"


def test_along_with_no_ring_of_quads_slices_the_profile_solid_instead(scene):
    """'no ring of quads across edges along X' on a Profile Solid leaf (the mirror's leaves): nothing to bend.
    It slices it now, through the caps' triangles, and says so."""
    leaf = scene.add("profile_solid", prim_path="/leaf", outline=LEAF, plane="XY", depth=0.02)
    cut = scene.add("loop_cut", leaf, prim_path="/leaf", along="X", cuts=11)
    assert cut.get_param("readout").value.endswith(
        "faces (sliced across X: no ring of quads runs round the mesh across it)")
    points, counts, indices = _read(scene.get_stage(), "/leaf")
    assert _closed(counts, indices)
    for k in range(1, 12):  # every slice cuts right through: no face straddles it
        at = 1.2 * k / 12
        assert _crossing(points, counts, indices, 0, at) == 0
        assert np.isclose(points[:, 0], at).sum() >= 4  # round the outline, front and back
    bend = scene.add("deform", cut, prim_path="/leaf", mode="Bend", axis="X", amount=90.0, direction=90.0)
    bent = _read(scene.get_stage(), "/leaf")[0]
    assert bend.get_param("readout").value.startswith("bend on")
    assert bent[:, 2].max() > 0.5  # curled up towards +Z, a quarter circle of 1.2 m


def test_slice_cuts_through_where_rings_would_stop(scene):
    """With a straight run along X in the outline, a ring of side quads is found, but it stops at the caps'
    triangles: the readout says to use Slice; with Slice on, every face is cut through."""
    outline = "0 0, 0.4 0.1, 0.8 0.1, 1.2 0, 0.8 -0.1, 0.4 -0.1"
    leaf = scene.add("profile_solid", prim_path="/leaf", outline=outline, plane="XY", depth=0.02)
    rings = scene.add("loop_cut", leaf, prim_path="/leaf", along="X", cuts=3)
    assert "turn on Slice" in rings.get_param("readout").value
    rings.get_param("slice").value = True
    assert rings.get_param("readout").value.endswith("faces (sliced across X)")
    points, counts, indices = _read(scene.get_stage(), "/leaf")
    assert _closed(counts, indices)
    assert all(_crossing(points, counts, indices, 0, 1.2 * k / 4) == 0 for k in (1, 2, 3))


def test_slice_on_a_box_matches_a_loop_cut_and_offset_places_slices_by_distance(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    sliced = scene.add("loop_cut", cube, prim_path="/cube", along="Y", cuts=3, slice=True)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert counts == [4] * 18 and _closed(counts, indices)
    assert sorted(np.unique(np.round(points[:, 1], 6))) == [0.0, 0.25, 0.5, 0.75, 1.0]
    sliced.get_param("offset").value = 0.1
    sliced.get_param("cuts").value = 2
    sliced.get_param("mirrored").value = True
    points = _read(scene.get_stage(), "/cube")[0]
    assert sorted(np.unique(np.round(points[:, 1], 6))) == [0.0, 0.1, 0.2, 0.8, 0.9, 1.0]


def test_slice_needs_an_axis(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    cut = scene.add("loop_cut", cube, prim_path="/cube", slice=True)
    assert cut.get_param("readout").value == "Slice needs an axis: set Along to X, Y or Z"


def test_at_places_loops_at_exact_coordinates_on_a_mesh_that_has_loops_already(scene):
    """A second cut by Offset on a mesh with loops cuts every stretch between them (the box bot's body went
    to 40k faces that way). At puts one loop at each coordinate asked for, and the readout gives the faces."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    first = scene.add("loop_cut", cube, prim_path="/cube", along="Y", cuts=2)
    multiplied = scene.add("loop_cut", first, prim_path="/cube", along="Y", offset=0.05)
    points = _read(scene.get_stage(), "/cube")[0]
    assert len(np.unique(np.round(points[:, 1], 6))) > 5  # a loop in every stretch, not one
    multiplied.get_param("offset").value = 0.0
    multiplied.get_param("at").value = "0.2, 0.9"
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert np.unique(np.round(points[:, 1], 6)) == pytest.approx([0.0, 0.2, 1 / 3, 2 / 3, 0.9, 1.0])
    assert counts == [4] * 22 and _closed(counts, indices)
    assert multiplied.get_param("readout").value == "8 new edges at Y 0.2 0.9, 14 -> 22 faces"


def test_at_says_what_it_could_not_cut(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    cut = scene.add("loop_cut", cube, prim_path="/cube", along="X", at="0.25 1.4")
    assert cut.get_param("readout").value.endswith("; 1.4 not inside the mesh (-0.5 to 0.5 on X)")
    cut.get_param("at").value = "2"
    assert cut.get_param("readout").value.startswith("nothing to cut at X 2")
    cut.get_param("along").value = "Any"
    assert cut.get_param("readout").value == "At needs an axis: set Along to X, Y or Z"
    cut.get_param("at").value = "top"
    assert cut.get_param("readout").value.startswith("At takes numbers")
