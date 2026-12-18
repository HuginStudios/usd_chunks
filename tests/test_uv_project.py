"""UV Project writes face-varying UVs by box, planar, cylinder or sphere, only on its group."""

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


def _st(stage, path):
    primvar = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(path)).GetPrimvar("st")
    return primvar.GetInterpolation(), np.asarray(primvar.ComputeFlattened(), dtype=float)


def _corner_points(stage, path):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    return points[list(mesh.GetFaceVertexIndicesAttr().Get())]


def test_box_uvs_use_world_size_on_every_side_of_a_cube(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube", width=2.0, height=2.0, depth=2.0)
    project = scene.add("uv_project", cube, prim_path="/cube", tile_size=2.0)
    interpolation, st = _st(scene.get_stage(), "/cube")
    assert interpolation == UsdGeom.Tokens.faceVarying
    assert len(st) == 24
    spans = [np.ptp(st[i : i + 4], axis=0) for i in range(0, 24, 4)]
    assert np.allclose(spans, 1.0)  # each 2 x 2 side is one 2-unit tile
    assert project.get_param("readout").value == "box UVs on 6 faces"


def test_planar_follows_the_positions_and_tile_size(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3, width1=4.0, height2=4.0)
    scene.add("uv_project", grid, prim_path="/grid", method="Planar", tile_size=4.0, offset_u=0.5, offset_v=0.5)
    stage = scene.get_stage()
    _interp, st = _st(stage, "/grid")
    corners = _corner_points(stage, "/grid")
    assert np.allclose(st[:, 0], corners[:, 0] / 4.0 + 0.5)
    assert np.allclose(st[:, 1], corners[:, 2] / 4.0 + 0.5)


def test_only_the_group_is_projected(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=3, dimy1=3)
    stage = scene.get_stage()
    _interp, before = _st(stage, "/grid")
    pick = scene.add("select_elements", grid, prim_path="/grid", picked="faces 0", show=False)
    scene.add("uv_project", pick, prim_path="/grid", group="selected", method="Planar", tile_size=0.1)
    _interp, after = _st(stage, "/grid")
    assert np.allclose(after[4:], before[4:])
    assert not np.allclose(after[:4], before[:4])


def test_cylinder_and_sphere_wrap_without_a_smear_at_the_seam(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball", dimx2=16, dimy2=8)
    project = scene.add("uv_project", ball, prim_path="/ball", method="Sphere")
    stage = scene.get_stage()
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/ball"))
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    for method in ("Sphere", "Cylinder"):
        project.get_param("method").value = method
        _interp, st = _st(stage, "/ball")
        start = 0
        for n in counts:
            assert np.ptp(st[start : start + n, 0]) < 0.25  # no face stretched across the whole map
            start += n


def test_rotate_turns_the_uvs(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=2, dimy1=2, width1=2.0, height2=2.0)
    scene.add("uv_project", grid, prim_path="/grid", method="Planar", tile_size=2.0, rotate=90.0)
    stage = scene.get_stage()
    _interp, st = _st(stage, "/grid")
    corners = _corner_points(stage, "/grid")
    assert np.allclose(st[:, 0], -corners[:, 2] / 2.0)
    assert np.allclose(st[:, 1], corners[:, 0] / 2.0)


def test_current_shape_projects_a_box_scaled_by_move_points_at_its_new_size(scene):
    """Mesh's rest is the 1 m cube; scaled to 8 m by Move Points, Rest still projects 1 m."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/plank")
    long = scene.add("move_points", cube, prim_path="/plank", group="", sx=8.0)
    uv = scene.add("uv_project", long, prim_path="/plank", method="Box", tile_size=1.0)
    stage = scene.get_stage()
    _interp, at_rest = _st(stage, "/plank")
    assert np.ptp(at_rest[:, 0]) == pytest.approx(1.0)  # one tile along the plank: the rest cube
    uv.get_param("shape").value = "Current"
    _interp, current = _st(stage, "/plank")
    assert np.ptp(current[:, 0]) == pytest.approx(8.0)  # one tile a metre


def test_rest_keeps_the_uvs_of_a_bend_below_straight(scene):
    """Projected at rest, a plank bent later keeps straight UVs: one tile a metre along it."""
    plank = scene.add("mesh", mesh_type="cube", prim_path="/plank", width=8.0, height=0.2, depth=0.2, dimx=17)
    bent = scene.add("deform", plank, prim_path="/plank", mode="Bend", axis="X", amount=90.0, direction=90.0,
                     range_start=0.5)
    uv = scene.add("uv_project", bent, prim_path="/plank", method="Box", tile_size=1.0)
    _interp, st = _st(scene.get_stage(), "/plank")
    assert np.ptp(st[:, 0]) == pytest.approx(8.0)
    uv.get_param("shape").value = "Current"  # the bent half is projected as it stands: shorter along X
    _interp, st = _st(scene.get_stage(), "/plank")
    assert np.ptp(st[:, 0]) < 7.0


def _grain_spans(stage, path):
    """For each face: (its centre, its normal axis, how far u and v change across it, how far x, y, z do)."""
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    _, st = _st(stage, path)
    out, at = [], 0
    for c in counts:
        p, uv = pts[idx[at:at + c]], st[at:at + c]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        out.append((p.mean(0), int(np.argmax(np.abs(n))), np.ptp(uv, axis=0), np.ptp(p, axis=0)))
        at += c
    return out


def test_grain_runs_along_each_pieces_longest_side(scene):
    """One mesh of two planks, one long in X, one long in Z: with Grain Along U, U runs along each plank's
    length on its long faces, whichever way it lies; the end faces keep their plain projection."""
    boxes = scene.add("boxes", prim_path="/planks", boxes="a: 0 0 0 1.0 0.04 0.1; b: 2 0 0 2.1 0.04 0.8")
    scene.add("uv_project", boxes, prim_path="/planks", tile_size=1.0, grain="Along U")
    for centre, normal, duv, dxyz in _grain_spans(scene.get_stage(), "/planks"):
        long = 0 if centre[0] < 1.5 else 2                 # plank a lies along X, plank b along Z
        if normal == long:
            continue                                      # end grain
        assert duv[0] == pytest.approx(dxyz[long], abs=1e-5)  # U spans the plank's length
        assert duv[1] < duv[0]


def test_grain_along_v_and_on_a_cylinder(scene):
    boxes = scene.add("boxes", prim_path="/plank", boxes="0 0 0 0.1 0.04 0.9")
    scene.add("uv_project", boxes, prim_path="/plank", tile_size=1.0, grain="Along V")
    for _, normal, duv, dxyz in _grain_spans(scene.get_stage(), "/plank"):
        if normal != 2:
            assert duv[1] == pytest.approx(0.9, abs=1e-5)   # V along the plank's length (Z)
    tube = scene.add("revolve", prim_path="/leg", profile="0 0, 0.04 0, 0.04 0.7, 0 0.7", segments=24)
    scene.add("uv_project", tube, prim_path="/leg", method="Cylinder", axis="Y", tile_size=1.0, grain="Along U")
    _, st = _st(scene.get_stage(), "/leg")
    assert np.ptp(st[:, 0]) == pytest.approx(0.7, abs=1e-4)  # U now runs along the leg


def test_grain_off_leaves_the_projection_as_it_was(scene):
    boxes = scene.add("boxes", prim_path="/p", boxes="0 0 0 0.1 0.04 0.9")
    scene.add("uv_project", boxes, prim_path="/p", tile_size=1.0)
    _, plain = _st(scene.get_stage(), "/p")
    s2 = Scene(Usd.Stage.CreateInMemory(), "pytest2")
    try:
        b2 = s2.add("boxes", prim_path="/p", boxes="0 0 0 0.1 0.04 0.9")
        s2.add("uv_project", b2, prim_path="/p", tile_size=1.0, grain="Off")
        _, off = _st(s2.get_stage(), "/p")
    finally:
        s2.close()
    assert np.allclose(plain, off)
