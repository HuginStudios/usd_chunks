"""Profile Solid makes a closed, outward-facing prism from a 2D outline, concave or not, with groups."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from usd_chunks.chunk_script import Scene

# A banana: an excavator boom's side, bent down at the knee (concave on top).
BANANA = "0 0, 0.3 -0.1, 1.2 1.1, 2.2 0.9, 2.2 1.2, 1.1 1.5, 0.15 0.25, -0.05 0.2"


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _read(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return (np.asarray(mesh.GetPointsAttr().Get(), dtype=float), list(mesh.GetFaceVertexCountsAttr().Get()),
            list(mesh.GetFaceVertexIndicesAttr().Get()))


def _shape(points, counts, indices):
    """(open half-edges, volume): a closed outward mesh has none open and a positive volume."""
    half, start, volume = set(), 0, 0.0
    for n in counts:
        face = indices[start : start + n]
        start += n
        half.update(zip(face, face[1:] + face[:1]))
        for i in range(1, n - 1):
            volume += np.dot(points[face[0]], np.cross(points[face[i]], points[face[i + 1]])) / 6.0
    return [(a, b) for a, b in half if (b, a) not in half], volume


def _area(text):
    xy = np.asarray([float(v) for v in text.replace(",", " ").split()]).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    return abs(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


@pytest.mark.parametrize("outline", [BANANA, ", ".join(reversed(BANANA.split(", ")))])
def test_a_concave_outline_either_way_round_makes_a_closed_outward_solid(scene, outline) -> None:
    node = scene.create.profile_solid(prim_path="/m/side", outline=outline, depth=0.2)
    scene.set_output(node)
    points, counts, indices = _read(scene.get_stage(), "/m/side")
    open_edges, volume = _shape(points, counts, indices)
    assert not open_edges
    assert volume == pytest.approx(_area(BANANA) * 0.2, rel=1e-6)   # the caps cover the outline exactly
    assert points[:, 2].min() == pytest.approx(-0.1) and points[:, 2].max() == pytest.approx(0.1)
    assert "8 corners" in node.get_param("readout").value


@pytest.mark.parametrize("plane, axis", [("XY", 2), ("YZ", 0), ("ZX", 1)])
def test_the_plane_says_which_axis_it_is_pushed_along_and_front_faces_up_it(scene, plane, axis) -> None:
    scene.set_output(scene.create.profile_solid(prim_path="/m/p", outline="0 0, 1 0, 1 1, 0 1", depth=0.5,
                                                plane=plane, centred=False))
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/m/p")
    assert points[:, axis].min() == pytest.approx(0.0) and points[:, axis].max() == pytest.approx(0.5)
    assert _shape(points, counts, indices)[1] == pytest.approx(0.5)
    front = UsdGeom.Subset(stage.GetPrimAtPath("/m/p/front")).GetIndicesAttr().Get()
    start = np.cumsum([0] + counts)
    for f in front:
        face = indices[start[f] : start[f] + counts[f]]
        assert all(points[i, axis] == pytest.approx(0.5) for i in face)
    names = {s.GetPrim().GetName() for s in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(stage.GetPrimAtPath("/m/p")))}
    assert names == {"front", "back", "sides"}


def test_bevel_along_the_push_axis_rounds_the_profiles_corners(scene) -> None:
    last = scene.create.profile_solid(prim_path="/m/plate", outline="0 0, 1 0, 1 0.4, 0 0.4", depth=0.05)
    last = scene.create.bevel(last, prim_path="/m/plate", group="sides", along="Z", width=0.1, segments=4)
    scene.set_output(last)
    points, counts, indices = _read(scene.get_stage(), "/m/plate")
    assert not _shape(points, counts, indices)[0]
    # The corner at (1, 0.4) is gone: no point lies within the round's cut-off.
    assert np.hypot(points[:, 0] - 1.0, points[:, 1] - 0.4).min() > 0.02


@pytest.mark.parametrize("outline, says", [("0 0, 1 0", "three points"), ("0 0, 1 0, 2", "pairs"),
                                           ("0 0, 1 1, 2 2", "no area"),
                                           ("0 0, 2 2, 2 0, 0 1", "crosses itself")])
def test_an_outline_that_cant_make_a_solid_says_why(scene, outline, says) -> None:
    node = scene.create.profile_solid(prim_path="/m/bad", outline=outline)
    scene.set_output(node)
    assert says in node.get_param("readout").value
    assert not scene.get_stage().GetPrimAtPath("/m/bad")
