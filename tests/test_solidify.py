"""Solidify thickens a surface into a closed solid: a sheet into a plate, a closed mesh into a shell."""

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


def _faces(counts, indices):
    out, start = [], 0
    for n in counts:
        out.append(indices[start : start + n])
        start += n
    return out


def _closed_and_wound(counts, indices):
    half = {}
    for face in _faces(counts, indices):
        for a, b in zip(face, face[1:] + face[:1]):
            half[(a, b)] = half.get((a, b), 0) + 1
    return all(n == 1 and half.get((b, a)) == 1 for (a, b), n in half.items())


def _volume(points, counts, indices):
    total = 0.0
    for face in _faces(counts, indices):
        for i in range(1, len(face) - 1):
            total += np.dot(points[face[0]], np.cross(points[face[i]], points[face[i + 1]])) / 6.0
    return total


def _group(stage, path):
    return list(UsdGeom.Subset(stage.GetPrimAtPath(path)).GetIndicesAttr().Get())


@pytest.mark.parametrize("thickness", [0.1, -0.1])
def test_a_flat_grid_becomes_a_closed_plate_on_the_side_thickness_says(scene, thickness):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=4, dimy1=3)
    before = _read(scene.get_stage(), "/grid")
    node = scene.add("solidify", grid, prim_path="/grid", thickness=thickness)
    points, counts, indices = _read(scene.get_stage(), "/grid")
    area = np.prod(np.ptp(before[0], axis=0)[[0, 2]])
    border = 2 * (3 + 2)  # a 3 x 2 grid of quads has 10 border edges
    assert len(counts) == 2 * 6 + border
    assert _closed_and_wound(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(area * abs(thickness), rel=1e-6)
    ys = sorted({round(y, 6) for y in points[:, 1]})
    assert ys == pytest.approx(sorted([before[0][0, 1], before[0][0, 1] + thickness]))
    assert len(_group(scene.get_stage(), "/grid/solidify_back")) == 6
    assert len(_group(scene.get_stage(), "/grid/solidify_rim")) == border
    assert node.get_param("readout").value == f"6 -> {12 + border} faces, a rim of {border}"


def test_a_closed_sphere_becomes_a_hollow_shell(scene):
    ball = scene.add("mesh", mesh_type="sphere", prim_path="/ball")
    before = _read(scene.get_stage(), "/ball")
    node = scene.add("solidify", ball, prim_path="/ball", thickness=0.05)
    points, counts, indices = _read(scene.get_stage(), "/ball")
    assert len(counts) == 2 * len(before[1])
    assert _closed_and_wound(counts, indices)
    # The new outside is bigger, and the old surface now faces in: the shell's volume is the
    # difference, a thin wall.
    assert 0 < _volume(points, counts, indices) < 0.2 * _volume(*before)
    assert np.linalg.norm(points, axis=1).max() > np.linalg.norm(before[0], axis=1).max()
    assert node.get_param("readout").value.endswith("closed: a hollow shell")


def test_a_bent_sheet_keeps_its_thickness_round_the_bend(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid", dimx1=12, dimy1=3)
    bent = scene.add("deform", grid, prim_path="/grid", mode="Bend", axis="X", amount=90.0)
    before = _read(scene.get_stage(), "/grid")[0]
    scene.add("solidify", bent, prim_path="/grid", thickness=0.04)
    points, counts, indices = _read(scene.get_stage(), "/grid")
    assert _closed_and_wound(counts, indices)
    copies = points[len(before):]
    gap = np.linalg.norm(copies[:, None, :] - before[None, :, :], axis=2).min(axis=1)
    assert gap.min() > 0.036 and gap.max() < 0.044  # within a tenth of the thickness everywhere


def test_uvs_follow_the_copy_and_the_rim(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    uvs = scene.add("uv_project", grid, prim_path="/grid", method="Planar", axis="Y")
    scene.add("solidify", uvs, prim_path="/grid", thickness=0.1)
    stage = scene.get_stage()
    counts = _read(stage, "/grid")[1]
    st = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/grid")).GetPrimvar("st").ComputeFlattened())
    assert len(st) == sum(counts) and np.isfinite(st).all()


def test_no_thickness_leaves_the_mesh_alone(scene):
    grid = scene.add("mesh", mesh_type="grid", prim_path="/grid")
    before = _read(scene.get_stage(), "/grid")[1]
    node = scene.add("solidify", grid, prim_path="/grid", thickness=0.0)
    assert node.get_param("readout").value == "set a Thickness"
    assert _read(scene.get_stage(), "/grid")[1] == before
