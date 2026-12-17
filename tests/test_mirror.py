"""Mirror cuts a mesh at a plane, keeps one side, and copies it across, welded and closed."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom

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


# The cube runs -0.5..0.5 in X and Z and 0..1 in Y, so its middle in Y is 0.5.
@pytest.mark.parametrize(("direction", "origin"), [("+X to -X", 0.0), ("-X to +X", 0.0), ("+Y to -Y", 0.5),
                                                    ("-Y to +Y", 0.5), ("+Z to -Z", 0.0), ("-Z to +Z", 0.0)])
def test_a_whole_cube_is_cut_in_half_and_mirrored_back_whole(scene, direction, origin):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    before = _read(scene.get_stage(), "/cube")
    node = scene.add("mirror", cube, prim_path="/cube", direction=direction, origin=origin)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    # Four sides cut in half and the kept end, then their copies: ten quads, joined at the cut.
    assert counts == [4] * 10
    assert len(points) == 12
    assert _closed_and_wound(counts, indices)
    assert _volume(points, counts, indices) == pytest.approx(_volume(*before), abs=1e-6)
    assert np.allclose(points.min(axis=0), before[0].min(axis=0)) and np.allclose(points.max(axis=0), before[0].max(axis=0))
    assert _group(scene.get_stage(), "/cube/mirrored") == list(range(5, 10))
    assert node.get_param("readout").value == f"6 -> 10 faces, {direction}"


def test_an_extrude_on_one_side_shows_on_both(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    side = scene.add("select_elements", cube, prim_path="/cube", method="Facing", dx=1.0, dy=0.0, dz=0.0,
                     group="side", show=False)
    arm = scene.add("extrude", side, prim_path="/cube", group="side", distance=0.3, inset=0.1)
    scene.add("mirror", arm, prim_path="/cube", direction="+X to -X")
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    assert _closed_and_wound(counts, indices)
    assert points[:, 0].min() == pytest.approx(-0.8) and points[:, 0].max() == pytest.approx(0.8)
    # The extruded face and its copy are both in the group the extrude wrote.
    tops = _group(stage, "/cube/extruded")
    assert len(tops) == 2
    centres = [points[_faces(counts, indices)[f]].mean(axis=0)[0] for f in tops]
    assert sorted(centres) == pytest.approx([-0.8, 0.8])


def test_a_half_with_its_cap_on_the_plane_loses_the_cap_and_closes(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    half = scene.add("move_points", cube, prim_path="/cube", group="*", tx=0.5)  # its -X face now lies on x = 0
    scene.add("mirror", half, prim_path="/cube", direction="+X to -X")
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert counts == [4] * 10 and len(points) == 12
    assert _closed_and_wound(counts, indices)
    assert points[:, 0].min() == pytest.approx(-1.0) and points[:, 0].max() == pytest.approx(1.0)


@pytest.mark.parametrize(("weld", "faces", "shells"), [(0.001, 10, 1), (0.0001, 12, 2)])
def test_weld_joins_points_near_the_plane(scene, weld, faces, shells):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    half = scene.add("move_points", cube, prim_path="/cube", group="*", tx=0.5005)  # half a millimetre off the plane
    scene.add("mirror", half, prim_path="/cube", direction="+X to -X", weld=weld)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert len(counts) == faces
    assert _closed_and_wound(counts, indices)
    # Shells: points joined through faces.
    parent = list(range(len(points)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for face in _faces(counts, indices):
        for p in face[1:]:
            parent[root(p)] = root(face[0])
    assert len({root(i) for i in range(len(points))}) == shells


def test_uvs_on_a_copy_are_the_uvs_of_the_face_it_copies(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    uvs = scene.add("uv_project", cube, prim_path="/cube", method="Box", tile_size=1.0)
    scene.add("mirror", uvs, prim_path="/cube", direction="+X to -X")
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    st = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/cube")).GetPrimvar("st").ComputeFlattened())
    assert len(st) == sum(counts)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    faces = _faces(counts, indices)
    for f in _group(stage, "/cube/mirrored"):
        source = f - 5
        uv_copy = {tuple(np.round(points[p] * [-1, 1, 1], 5)): tuple(np.round(st[start[f] + i], 5))
                   for i, p in enumerate(faces[f])}
        uv_source = {tuple(np.round(points[p], 5)): tuple(np.round(st[start[source] + i], 5))
                     for i, p in enumerate(faces[source])}
        assert uv_copy == uv_source


def test_a_mesh_all_on_the_far_side_is_left_alone(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    away = scene.add("move_points", cube, prim_path="/cube", group="*", tx=-2.0)
    before = _read(scene.get_stage(), "/cube")
    node = scene.add("mirror", away, prim_path="/cube", direction="+X to -X")
    assert node.get_param("readout").value == "nothing on the kept side of the plane"
    after = _read(scene.get_stage(), "/cube")
    assert after[1] == before[1] and np.allclose(after[0], before[0])


def test_a_colour_per_face_under_a_pick_highlight_is_copied_with_the_faces(scene):
    stage = scene.get_stage()
    box = UsdGeom.Mesh.Define(stage, "/box")
    box.CreatePointsAttr([(x, y, z) for x in (-0.5, 0.5) for y in (0, 1) for z in (-0.5, 0.5)])
    box.CreateFaceVertexCountsAttr([4] * 6)
    box.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
    colour = UsdGeom.PrimvarsAPI(box).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                                                     UsdGeom.Tokens.uniform)
    colour.Set([(0.1 * i, 0.5, 0.2) for i in range(6)])
    pick = scene.add("select_elements", prim_path="/box", method="Pick", picked="faces 0", group="one", show=True)
    scene.add("mirror", pick, prim_path="/box", direction="+X to -X")
    counts = _read(stage, "/box")[1]
    values = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/box")).GetPrimvar("displayColor").Get())
    assert len(values) == len(counts) == 10
