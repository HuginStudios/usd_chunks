"""Bridge joins two patches of faces with a tube: closed, wound with the mesh, UVs carried."""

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


def _euler(points, counts, indices):
    edges = {tuple(sorted(e)) for face in _faces(counts, indices) for e in zip(face, face[1:] + face[:1])}
    return len(set(indices)) - len(edges) + len(counts)


def _volume(points, counts, indices):
    total = 0.0
    for face in _faces(counts, indices):
        for i in range(1, len(face) - 1):
            total += np.dot(points[face[0]], np.cross(points[face[i]], points[face[i + 1]])) / 6.0
    return total


def _folds(points, counts, indices):
    normals, faces_of = [], {}
    for f, face in enumerate(_faces(counts, indices)):
        p = points[face]
        n = sum(np.cross(p[i], p[(i + 1) % len(p)]) for i in range(len(p)))
        normals.append(n / max(np.linalg.norm(n), 1e-30))
        for a, b in zip(face, face[1:] + face[:1]):
            faces_of.setdefault((min(a, b), max(a, b)), []).append(f)
    return sum(np.dot(normals[f[0]], normals[f[1]]) < -0.5 for f in faces_of.values() if len(f) == 2)


def _block(scene):
    """A cube of 3 x 3 quads a side, with the middle face of its +X and -X sides as groups."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube", dimx=4, dimy=4, dimz=4)
    right = scene.add("select_elements", cube, prim_path="/cube", method="Box", px=0.6, nx=-0.45, py=0.6, ny=-0.4,
                      pz=0.1, nz=0.1, group="right", show=False)
    return scene.add("select_elements", right, prim_path="/cube", method="Box", px=-0.45, nx=0.6, py=0.6, ny=-0.4,
                     pz=0.1, nz=0.1, group="left", show=False)


def test_two_opposite_faces_bridged_make_a_tunnel_through_the_block(scene):
    last = _block(scene)
    before = _read(scene.get_stage(), "/cube")
    node = scene.add("bridge", last, prim_path="/cube", group_a="right", group_b="left", segments=3)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert node.get_param("readout").value == "bridged with 12 faces"
    assert _closed_and_wound(counts, indices)
    assert _euler(points, counts, indices) == 0  # a ring: one hole through it
    # The tunnel is the middle face's square, 1/3 a side, all the way through.
    assert _volume(points, counts, indices) == pytest.approx(_volume(*before) - (1 / 3) ** 2, abs=1e-6)
    assert len(counts) == len(before[1]) - 2 + 12


def test_curve_bows_a_handle_out_from_two_faces_on_one_side(scene):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube", dimx=4, dimy=6, dimz=4)
    top = scene.add("select_elements", cube, prim_path="/cube", method="Box", px=0.6, nx=-0.45, py=0.8, ny=-0.6,
                    pz=0.1, nz=0.1, group="top", show=False)
    low = scene.add("select_elements", top, prim_path="/cube", method="Box", px=0.6, nx=-0.45, py=0.4, ny=-0.2,
                    pz=0.1, nz=0.1, group="low", show=False)
    scene.add("bridge", low, prim_path="/cube", group_a="top", group_b="low", segments=8, curve=1.0)
    points, counts, indices = _read(scene.get_stage(), "/cube")
    assert _closed_and_wound(counts, indices)
    assert _euler(points, counts, indices) == 0
    assert _folds(points, counts, indices) == 0
    assert points[:, 0].max() > 0.75  # out past the side at x = 0.5
    tube = list(UsdGeom.Subset(scene.get_stage().GetPrimAtPath("/cube/bridge")).GetIndicesAttr().Get())
    assert len(tube) == 4 * 8


def test_uvs_run_along_the_tube_from_end_to_end(scene):
    last = _block(scene)
    uvs = scene.add("uv_project", last, prim_path="/cube", method="Box", tile_size=1.0)
    scene.add("bridge", uvs, prim_path="/cube", group_a="right", group_b="left", segments=2)
    stage = scene.get_stage()
    counts = _read(stage, "/cube")[1]
    st = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/cube")).GetPrimvar("st").ComputeFlattened())
    assert len(st) == sum(counts)
    assert np.isfinite(st).all()


@pytest.mark.parametrize(("a", "b", "says"), [
    ("faces 0", "faces 0", "share faces"),
    ("faces 0", "faces 1", "touch"),
    ("", "faces 3", "pick faces for both ends"),
    ("* faces ^0", "faces 0", "touch"),
])
def test_a_bridge_it_cannot_make_says_why_and_leaves_the_mesh(scene, a, b, says):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube", dimx=4, dimy=4, dimz=4)
    before = _read(scene.get_stage(), "/cube")
    node = scene.add("bridge", cube, prim_path="/cube", group_a=a, group_b=b)
    assert says in node.get_param("readout").value
    assert _read(scene.get_stage(), "/cube")[1] == before[1]


def _lofted(scene, segments=3, **kw):
    """On a cube of 5 x 5 quads a side: the right middle face (4 edges) bridged to the left
    middle face and the one above it (6 edges), both clear of the cube's edges."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube", dimx=6, dimy=6, dimz=6)
    right = scene.add("select_elements", cube, prim_path="/cube", method="Box", px=0.6, nx=-0.45, py=0.6, ny=-0.4,
                      pz=0.1, nz=0.1, group="right", show=False)
    tall = scene.add("select_elements", right, prim_path="/cube", method="Box", px=-0.45, nx=0.6, py=0.8,
                     ny=-0.4, pz=0.1, nz=0.1, group="tall", show=False)
    uvs = scene.add("uv_project", tall, prim_path="/cube", method="Box", tile_size=1.0)
    return scene.add("bridge", uvs, prim_path="/cube", group_a="right", group_b="tall", segments=segments, **kw)


@pytest.mark.parametrize("segments", [1, 3])
def test_ends_with_different_outlines_are_lofted(scene, segments):
    node = _lofted(scene, segments)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    assert _closed_and_wound(counts, indices)
    assert _euler(points, counts, indices) == 0  # still a ring
    assert _folds(points, counts, indices) == 0
    tube = list(UsdGeom.Subset(stage.GetPrimAtPath("/cube/bridge")).GetIndicesAttr().Get())
    sizes = [counts[f] for f in tube]
    # The rows between take the 6-point end's points: quads, 6 a row; triangles only at the 4-edge end.
    assert sizes.count(3) >= 2
    assert sizes.count(4) >= 6 * (segments - 1)
    assert "triangles (lofted)" in node.get_param("readout").value
    st = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/cube")).GetPrimvar("st").ComputeFlattened())
    assert len(st) == sum(counts) and np.isfinite(st).all()


def test_a_lofted_tunnel_keeps_its_rows_across_the_block(scene):
    _lofted(scene, segments=4)
    stage = scene.get_stage()
    points, counts, indices = _read(stage, "/cube")
    tube = set(UsdGeom.Subset(stage.GetPrimAtPath("/cube/bridge")).GetIndicesAttr().Get())
    used = sorted({i for f, face in enumerate(_faces(counts, indices)) if f in tube for i in face})
    inside = points[used][np.abs(points[used][:, 0]) < 0.49]  # the rows between, inside the block
    assert len(inside) == 3 * 6
    for x in np.unique(np.round(inside[:, 0], 6)):  # each row flat across the tunnel
        assert np.sum(np.isclose(inside[:, 0], x)) == 6


def test_twist_turns_a_lofted_end_a_point_at_a_time(scene):
    node = _lofted(scene, segments=2)
    first = _read(scene.get_stage(), "/cube")
    node.get_param("twist").value = 1
    second = _read(scene.get_stage(), "/cube")
    assert _closed_and_wound(second[1], second[2])
    assert not np.allclose(first[0], second[0])


def test_a_square_lofted_to_a_sixteen_sided_end(scene):
    """A block's top (4 edges) bridged to a round post's bottom (16), one mesh by Boolean union."""
    pytest.importorskip("manifold3d")
    last = scene.add("mesh", mesh_type="cube", prim_path="/part", width=1.0, height=0.5, depth=1.0)
    last = scene.add("mesh", last, mesh_type="tube", prim_path="/post", rows=2, cols=16, radius=0.3, height1=0.8,
                     caps=True)
    last = scene.add("move_points", last, prim_path="/post", group="", ty=1.3)
    last = scene.add("boolean", last, prim_path="/part", cutter="/post", operation="Union")
    last = scene.add("select_elements", last, prim_path="/part", method="Box", px=0.6, nx=0.6, py=0.55, ny=-0.45,
                     pz=0.6, nz=0.6, group="top", show=False)
    last = scene.add("select_elements", last, prim_path="/part", method="Box", px=0.4, nx=0.4, py=1.35, ny=-1.25,
                     pz=0.4, nz=0.4, group="under", show=False)
    node = scene.add("bridge", last, prim_path="/part", group_a="top", group_b="under", segments=6)
    points, counts, indices = _read(scene.get_stage(), "/part")
    assert node.get_param("readout").value == "bridged with 96 faces, 12 of them triangles (lofted)"
    assert _closed_and_wound(counts, indices)
    assert _euler(points, counts, indices) == 2  # one closed piece now
    assert _folds(points, counts, indices) == 0
    assert _volume(points, counts, indices) > 0.5 + np.pi * 0.09 * 0.8
