"""Melt joins parts (meshes, or instances of a scatter) into each other and into a ground with
a soft union of their distance fields, so the seams get a fillet."""
from __future__ import annotations

import sys

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdShade, Vt

from usd_chunks import Scene, chunk

pytest.importorskip("skimage")


def _two_balls(scene, blend, ground=False, ground_blend=0.4, lone=True):
    """Two touching balls (and a ground grid at y = 0 under them), melted."""
    with chunk.change_block():
        up = None
        if ground:
            up = scene.create.grid(prim_path="/World/ground", width1=8.0, height2=8.0, dimx1=24, dimy1=24,
                                   grid_checker=False)
        a = scene.create.sphere(up, prim_path="/World/rocks/a", dimx2=32, dimy2=16, radius1=1.0)
        a = scene.create.transform(a, primpath_location="/World/rocks/a", tx=-0.8, ty=0.6)
        b = scene.create.sphere(a, prim_path="/World/rocks/b", dimx2=32, dimy2=16, radius1=0.8)
        b = scene.create.transform(b, primpath_location="/World/rocks/b", tx=0.9, ty=0.5)
        melt = scene.create.melt(b, prim_path="/World/rocks", ground="/World/ground" if ground else "",
                                 output="/World/melted", blend=blend, ground_blend=ground_blend, resolution=40,
                                 lone=lone)
    scene.set_output(melt)
    scene.cook(melt)
    return melt


def _melted(stage, root="/World/melted"):
    return [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)
            and p.GetPath().pathString.startswith(root + "/")]


def _points(mesh):
    return np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)


def _waist_top(pts, x=0.15):
    """The highest point of the surface in a thin slice at *x*."""
    return pts[np.abs(pts[:, 0] - x) < 0.015][:, 1].max()


def test_two_touching_meshes_melt_into_one_and_the_crease_fills():
    tops = {}
    for blend in (0.0, 0.3):
        with Scene() as scene:
            stage = scene.get_stage()
            _two_balls(scene, blend)
            meshes = _melted(stage)
            assert len(meshes) == 1
            assert meshes[0].GetPrim().GetAttribute("melt:parts").Get() == ["/World/rocks/a", "/World/rocks/b"]
            for path in ("/World/rocks/a", "/World/rocks/b"):
                assert UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility() == UsdGeom.Tokens.invisible
            tops[blend] = _waist_top(_points(meshes[0]))
    # Between the balls the plain union dips to about 0.91; Blend fills the crease.
    assert tops[0.0] == pytest.approx(0.91, abs=0.03)
    assert tops[0.3] > tops[0.0] + 0.08


def test_a_rock_melts_into_the_ground_with_a_fillet_whose_edge_sinks_under_it():
    with Scene() as scene:
        stage = scene.get_stage()
        _two_balls(scene, 0.3, ground=True, ground_blend=0.4)
        (mesh,) = _melted(stage)
        pts = _points(mesh)
        # Ball a meets the ground (y = 0) in a circle of radius 0.8 round x = -0.8; past it, on
        # the far side from ball b, the fillet lifts the surface off the ground.
        ring = pts[(np.abs(pts[:, 2]) < 0.05) & (pts[:, 0] < -0.8 - 0.8 - 0.05) & (pts[:, 0] > -0.8 - 0.8 - 0.15)]
        assert len(ring) and ring[:, 1].max() > 0.03
        # The fillet's outer edge is the ground itself, sunk just under it; nothing far below.
        assert -0.1 < pts[:, 1].min() < 0.0
        # Only the fillet is kept, not the whole ground patch under the group.
        assert np.ptp(pts[:, 0]) < 5.0
        weight = np.asarray(UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("melt").Get())
        assert weight[pts[:, 1].argmax()] == pytest.approx(1.0)
        assert weight[pts[:, 1].argmin()] == pytest.approx(0.0, abs=0.05)


def test_lone_parts_off_leaves_a_rock_that_touches_nothing_else_alone():
    with Scene() as scene:
        stage = scene.get_stage()
        with chunk.change_block():
            g = scene.create.grid(prim_path="/World/ground", width1=8.0, height2=8.0, grid_checker=False)
            a = scene.create.sphere(g, prim_path="/World/rocks/a", radius1=1.0)
            a = scene.create.transform(a, primpath_location="/World/rocks/a", ty=0.6)
            melt = scene.create.melt(a, prim_path="/World/rocks", ground="/World/ground", output="/World/melted",
                                     lone=False)
        scene.set_output(melt)
        scene.cook(melt)
        assert not _melted(stage)
        assert UsdGeom.Imageable(stage.GetPrimAtPath("/World/rocks/a")).ComputeVisibility() != "invisible"
        scene.set(melt, lone=True)
        scene.cook(melt)
        assert len(_melted(stage)) == 1


def _scatter(stage, positions, scale=1.0, ids=True, invisible=None):
    inst = UsdGeom.PointInstancer.Define(stage, "/World/scatter")
    inst.CreatePrototypesRel().SetTargets(["/World/protos/ball"])
    inst.CreateProtoIndicesAttr(Vt.IntArray([0] * len(positions)))
    inst.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in positions]))
    inst.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(scale)] * len(positions)))
    if ids:
        inst.CreateIdsAttr(Vt.Int64Array(range(10, 10 + len(positions))))
    if invisible is not None:
        inst.CreateInvisibleIdsAttr(Vt.Int64Array(invisible))
    return inst


def _melt_scatter(scene, radius=0.5, **scatter):
    stage = scene.get_stage()
    proto = scene.create.sphere(prim_path="/World/protos/ball", dimx2=24, dimy2=12, radius1=radius)
    scene.cook(proto)
    inst = _scatter(stage, **scatter)
    melt = scene.create.melt(proto, prim_path="/World/scatter", output="/World/melted", blend=0.3, resolution=32)
    scene.set_output(melt)
    scene.cook(melt)
    return inst, melt


def test_touching_instances_melt_and_the_rest_stay_instances():
    with Scene() as scene:
        inst, _melt = _melt_scatter(scene, positions=[(0, 0, 0), (0.9, 0, 0), (5, 0, 0)])
        (mesh,) = _melted(scene.get_stage())
        assert mesh.GetPrim().GetAttribute("melt:parts").Get() == ["/World/scatter[0]", "/World/scatter[1]"]
        assert list(inst.GetPositionsAttr().Get()) == [Gf.Vec3f(5, 0, 0)]
        assert list(inst.GetIdsAttr().Get()) == [12]
        assert list(inst.GetScalesAttr().Get()) == [Gf.Vec3f(1.0)]
        assert list(inst.GetProtoIndicesAttr().Get()) == [0]
        pts = _points(mesh)
        assert pts[:, 0].min() == pytest.approx(-0.5, abs=0.05) and pts[:, 0].max() == pytest.approx(1.4, abs=0.05)


def test_without_ids_the_hidden_instances_keep_pointing_at_the_same_ones():
    with Scene() as scene:
        inst, _melt = _melt_scatter(scene, positions=[(0, 0, 0), (0.9, 0, 0), (5, 0, 0), (9, 0, 0)], ids=False,
                                    invisible=[3])
        assert list(inst.GetPositionsAttr().Get()) == [Gf.Vec3f(5, 0, 0), Gf.Vec3f(9, 0, 0)]
        assert list(inst.GetInvisibleIdsAttr().Get()) == [1]


def test_a_prototype_in_other_units_melts_at_its_placed_size():
    """A ball of radius 50 placed at a hundredth: the blend is in world units, not the ball's."""
    with Scene() as scene:
        _inst, melt = _melt_scatter(scene, radius=50.0, positions=[(0, 0, 0), (0.9, 0, 0)], scale=0.01)
        (mesh,) = _melted(scene.get_stage())
        pts = _points(mesh)
        assert pts[:, 0].min() == pytest.approx(-0.5, abs=0.05) and pts[:, 0].max() == pytest.approx(1.4, abs=0.05)
        # Melted, not just two balls side by side: the crease between them is filled.
        assert _waist_top(pts, x=0.45) > 0.3
        assert "2 of 2 parts" in melt.get_param("readout").value


def test_the_grounds_material_stays_bound_when_it_cooks_again():
    """A cook after an edit reads a stage of only the prims Melt names: the material is not on it."""
    with Scene() as scene:
        stage = scene.get_stage()
        with chunk.change_block():
            ground = scene.create.grid(prim_path="/World/ground", width1=8.0, height2=8.0, dimx1=24, dimy1=24,
                                       grid_checker=False)
            look = scene.create.preview_surface(ground, mat_path="/World/Looks/dirt", primpath_location="/World/ground")
            rock = scene.create.sphere(look, prim_path="/World/rocks/a", dimx2=32, dimy2=16, radius1=1.0)
            rock = scene.create.transform(rock, primpath_location="/World/rocks/a", ty=0.6)
            melt = scene.create.melt(rock, prim_path="/World/rocks", ground="/World/ground", output="/World/melted",
                                     blend=0.3, ground_blend=0.4, resolution=24)
        scene.set_output(melt)
        scene.cook(melt)

        def bound():
            material, _rel = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/World/melted")).ComputeBoundMaterial()
            return material.GetPath().pathString if material else None

        assert bound() == "/World/Looks/dirt"
        scene.set(melt, ground_blend=0.3)
        scene.cook(melt)
        assert bound() == "/World/Looks/dirt"


def test_dragging_one_rock_melts_only_that_rock_again(monkeypatch):
    """A drag cooks rough; the rocks it doesn't touch keep their full surface, through the release too."""
    with Scene() as scene:
        stage = scene.get_stage()
        with chunk.change_block():
            up = scene.create.grid(prim_path="/World/ground", width1=12.0, height2=8.0, dimx1=24, dimy1=24,
                                   grid_checker=False)
            moves = []
            for name, x in (("a", -3.0), ("b", 3.0)):
                path = f"/World/rocks/{name}"
                up = scene.create.sphere(up, prim_path=path, dimx2=32, dimy2=16, radius1=1.0)
                up = scene.create.transform(up, primpath_location=path, tx=x, ty=0.6)
                moves.append(up)
            melt = scene.create.melt(up, prim_path="/World/rocks", ground="/World/ground", output="/World/melted",
                                     blend=0.3, ground_blend=0.4, resolution=24)
        scene.set_output(melt)
        scene.cook(melt)

        def sizes():
            return {m.GetPrim().GetAttribute("melt:parts").Get()[0][-1]: len(m.GetPointsAttr().Get())
                    for m in _melted(stage)}

        full = sizes()
        assert set(full) == {"a", "b"}
        module = melt.get_chunk_module().module
        built, real = [], module._assemble

        def counted(pieces, *args):
            built.append(len(pieces))
            return real(pieces, *args)

        monkeypatch.setattr(module, "_assemble", counted)
        moves[0].start_gizmo()
        try:
            scene.set(moves[0], ty=0.7)
            scene.cook(melt)
            dragged = sizes()
            assert len(built) == 1
            assert dragged["b"] == full["b"]
            assert dragged["a"] < 0.5 * full["a"]  # rough: half the resolution
        finally:
            built.clear()
            moves[0].stop_gizmo()
        scene.cook(melt)
        assert len(built) == 1
        assert sizes()["a"] > 0.8 * full["a"]
        assert sizes()["b"] == full["b"]


def _matches_no_shortcuts(melt_module, monkeypatch, *args):
    """The clump step finds its surface by skipping blocks: check it against skipping none."""
    with monkeypatch.context() as m:
        m.setattr(melt_module, "_SLACK", 1e9)
        points, tris, _w = melt_module._melt_group(*args)
    got, got_tris, _w = melt_module._melt_group(*args)
    assert len(got_tris) == len(tris)
    np.testing.assert_allclose(got, points, atol=1e-5)


@pytest.mark.parametrize("scales", [((1, 1, 1), (0.7, 0.7, 0.7)), ((1, 0.15, 1), (1, 1, 0.15))],
                         ids=["round", "squashed"])
@pytest.mark.parametrize("ground", ["none", "terrain", "terrain that ends", "overhang"])
def test_skipping_empty_blocks_loses_no_surface(scales, ground, monkeypatch):
    with Scene() as scene:
        stage = scene.get_stage()
        melt = _two_balls(scene, 0.3)
        module = melt.get_chunk_module().module
        ball = UsdGeom.Mesh(stage.GetPrimAtPath("/World/rocks/a"))
        points, tris = module._triangles(ball, np.eye(4))
    half, n = (4.0 if ground != "terrain that ends" else 0.6), 40
    x, z = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n), indexing="ij")
    # The overhang is a wave pushed over sideways.
    push = 1.0 if ground == "overhang" else 0.0
    sheet = np.stack([x + push * np.sin(1.5 * x), 0.5 * np.sin(1.5 * x), z], axis=-1).reshape(-1, 3)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    faces = np.concatenate([np.stack([a, a + 1, a + n], axis=1), np.stack([a + 1, a + n + 1, a + n], axis=1)])
    below = None if ground == "none" else module._Ground(sheet, faces, np.array([0.0, 1.0, 0.0]))
    source = module._build_source(points, tris, 24, 2.0)
    parts = []
    for k, scale in enumerate(scales):
        matrix = np.diag([*scale, 1.0]).astype(float)
        matrix[3, :3] = (0.9 * k - 0.4, 0.35, 0.1 * k)
        parts.append(module._Part(0, matrix, f"/p{k}"))
        parts[-1].place(source)
    _matches_no_shortcuts(module, monkeypatch, [0, 1], parts, [source], below, 0.08, 0.3, 0.4)


def test_a_slightly_smaller_rock_rebuilds_no_shape_and_leaves_the_other_rock(monkeypatch):
    """The grids and the voxel follow the rocks' sizes in steps: exactly, any change of a
    scatter's scales or count built every shape again and melted every rock again."""
    with Scene() as scene:
        stage = scene.get_stage()
        with chunk.change_block():
            up = scene.create.grid(prim_path="/World/ground", width1=12.0, height2=8.0, dimx1=24, dimy1=24,
                                   grid_checker=False)
            moves = []
            for name, x in (("a", -3.0), ("b", 3.0)):
                path = f"/World/rocks/{name}"
                up = scene.create.sphere(up, prim_path=path, dimx2=32, dimy2=16, radius1=1.0)
                up = scene.create.transform(up, primpath_location=path, tx=x, ty=0.6)
                moves.append(up)
            melt = scene.create.melt(up, prim_path="/World/rocks", ground="/World/ground", output="/World/melted",
                                     blend=0.3, ground_blend=0.4, resolution=24)
        scene.set_output(melt)
        scene.cook(melt)
        assert len(_melted(stage)) == 2
        module = melt.get_chunk_module().module
        calls = []
        for name in ("_build_source", "_assemble"):
            real = getattr(module, name)
            monkeypatch.setattr(module, name, lambda *a, _n=name, _r=real: calls.append(_n) or _r(*a))
        scene.set(moves[0], sx=0.98, sy=0.98, sz=0.98)
        scene.cook(melt)
        assert calls == ["_assemble"]
        tops = sorted(_points(m)[:, 1].max() for m in _melted(stage))
        assert tops[1] == pytest.approx(1.6, abs=0.02)
        assert tops[1] - tops[0] == pytest.approx(0.02, abs=0.008)


def _row(scene, xs):
    """Balls in a row along x at *xs*, each overlapping the next (one clump), on a ground."""
    with chunk.change_block():
        up = scene.create.grid(prim_path="/World/ground", width1=16.0, height2=6.0, dimx1=48, dimy1=18,
                               grid_checker=False)
        moves = []
        for k, x in enumerate(xs):
            path = f"/World/rocks/r{k}"
            up = scene.create.sphere(up, prim_path=path, dimx2=24, dimy2=12, radius1=0.6)
            up = scene.create.transform(up, primpath_location=path, tx=x, ty=0.4)
            moves.append(up)
        melt = scene.create.melt(up, prim_path="/World/rocks", ground="/World/ground", output="/World/melted",
                                 blend=0.3, ground_blend=0.4, resolution=24)
    scene.set_output(melt)
    return melt, moves


def _open_edges(tris):
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _edge, count = np.unique(edges, axis=0, return_counts=True)
    return int((count == 1).sum())


def _apart(a, b):
    """How far the farthest point of either set is from the other set."""
    tree = pytest.importorskip("scipy.spatial").cKDTree
    return max(tree(a).query(b)[0].max(), tree(b).query(a)[0].max())


def test_moving_one_rock_of_a_clump_melts_again_only_the_tiles_it_reaches(monkeypatch):
    """A big clump melts in tiles: moving its end rock melts again only the tiles that rock
    reaches, and the clump comes out as a melt from scratch would."""
    with Scene() as scene:
        module = scene.create.melt().get_chunk_module().module
    # Small tiles, so the clump has many: set before the first cook, which is the create.
    monkeypatch.setattr(module, "_TILE", 16)
    xs = [0.9 * k - 4.95 for k in range(12)]
    got = {}
    for name in ("edited", "from scratch"):
        with Scene() as scene:
            stage = scene.get_stage()
            melt, moves = _row(scene, [*xs[:-1], xs[-1] + (0.15 if name == "from scratch" else 0.0)])
            scene.cook(melt)
            if name == "edited":
                tiles = sum(len(tiles) for tiles in module._MEMO[melt.get_layer_identifier()]["final"]["layout"].values())
                melted, real = [], module._melt_tile
                monkeypatch.setattr(module, "_melt_tile", lambda *a, _r=real: melted.append(a[8]) or _r(*a))
                scene.set(moves[-1], tx=xs[-1] + 0.15)
                scene.cook(melt)
                monkeypatch.setattr(module, "_melt_tile", real)
                # Only the tiles round the end rock.
                assert tiles > 20
                assert melted and len(melted) < 0.5 * tiles
            (mesh,) = _melted(stage)
            got[name] = (_points(mesh), np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3))
    (edited, edited_tris), (fresh, fresh_tris) = got["edited"], got["from scratch"]
    assert _apart(edited, fresh) < 1e-4
    # Welding two tiles drops a sliver where two corners are a hair apart: a few at most.
    assert abs(len(edited_tris) - len(fresh_tris)) <= 1e-3 * len(fresh_tris)
    assert _open_edges(edited_tris) == _open_edges(fresh_tris)


def _sheet(ground):
    """A ground sheet under a row of balls along x: wavy, ending half way, or pushed over into
    an overhang."""
    n = 50
    x, z = np.meshgrid(np.linspace(-5.0, 0.5 if ground == "terrain that ends" else 5.0, n),
                       np.linspace(-3.0, 3.0, n), indexing="ij")
    push = 1.0 if ground == "overhang" else 0.0
    sheet = np.stack([x + push * np.sin(1.5 * x), 0.5 * np.sin(1.5 * x), z], axis=-1).reshape(-1, 3)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    return sheet, np.concatenate([np.stack([a, a + 1, a + n], axis=1), np.stack([a + 1, a + n + 1, a + n], axis=1)])


@pytest.mark.parametrize("ground", ["none", "terrain", "terrain that ends", "overhang"])
def test_a_clump_melted_in_tiles_is_the_clump_melted_whole(ground, monkeypatch):
    """The tiles meet: melted tile by tile, a clump is the same surface as melted in one box,
    with no seam left open."""
    with Scene() as scene:
        stage = scene.get_stage()
        melt = _two_balls(scene, 0.3)
        module = melt.get_chunk_module().module
        ball = UsdGeom.Mesh(stage.GetPrimAtPath("/World/rocks/a"))
        points, tris = module._triangles(ball, np.eye(4))
    monkeypatch.setattr(module, "_TILE", 16)
    below = None if ground == "none" else module._Ground(*_sheet(ground), np.array([0.0, 1.0, 0.0]))
    up = None if below is None else below.up
    source = module._build_source(points, tris, 24, 2.0)
    parts = []
    for k in range(5):
        matrix = np.eye(4)
        matrix[3, :3] = (1.5 * k - 3.0, 0.35, 0.2 * k)
        parts.append(module._Part(0, matrix, f"/p{k}"))
        parts[-1].place(source)
    members, voxel, blend, ground_blend = list(range(5)), 0.08, 0.3, 0.4
    args = (members, parts, [source], below, voxel, blend, ground_blend)
    tiles = module._tiles(members, parts, voxel, blend, ground_blend, up)
    assert len(tiles) > 6
    whole = module._melt_group(*args)
    tiled = module._melt_group(*args, melted={"no tile": None})
    assert _apart(tiled[0], whole[0]) < 2e-3 * voxel
    # Welding two tiles drops a sliver where two corners are a hair apart: a few at most.
    assert abs(len(tiled[1]) - len(whole[1])) <= 1e-3 * len(whole[1])
    assert _open_edges(tiled[1]) == _open_edges(whole[1])


def test_no_fin_stands_where_a_sloping_ground_ends():
    """A rock on the edge of a ground that rises to where it ends: the melted surface is the rock,
    the ground and the fillet between them. The gaps past the ground's edge once read as its mean
    height, a steep slope along the edge, and a fin stood there a fifth of a metre off the rock."""
    with Scene() as scene:
        stage = scene.get_stage()
        melt = _two_balls(scene, 0.3)
        module = melt.get_chunk_module().module
        points, tris = module._triangles(UsdGeom.Mesh(stage.GetPrimAtPath("/World/rocks/a")), np.eye(4))
    n = 80
    x, z = np.meshgrid(np.linspace(-4.0, 0.0, n), np.linspace(-3.0, 3.0, n), indexing="ij")
    sheet = np.stack([x, x, z], axis=-1).reshape(-1, 3)  # rises along x, ends at x = 0
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    ground = module._Ground(sheet, np.concatenate([np.stack([a, a + 1, a + n], axis=1),
                                                   np.stack([a + 1, a + n + 1, a + n], axis=1)]),
                            np.array([0.0, 1.0, 0.0]))
    source = module._build_source(points, tris, 24, 2.0)
    part = module._Part(0, np.eye(4), "/p")
    part.place(source)
    verts = module._melt_group([0], [part], [source], ground, 0.04, 0.3, 0.4)[0]
    # Under the ground's edge the melted solid ends in a wall: the fin stood over the ground.
    height = np.minimum(verts[:, 0], 0.0)
    verts = verts[verts[:, 1] > height + 0.05]
    rock = np.abs(np.linalg.norm(verts, axis=1) - 1.0)  # the ball: radius 1 round the origin
    over = np.where(verts[:, 0] <= 0.0, (verts[:, 1] - verts[:, 0]) / np.sqrt(2.0), np.inf)
    # The fillet strays from both by under a tenth of a metre here; the fin stood 0.19 off.
    assert np.minimum(rock, over).max() < 0.12


def test_draft_melts_at_half_the_resolution_and_turning_it_off_brings_the_final_back(monkeypatch):
    """Turning Draft off melts nothing again when nothing moved: the final meshes were kept."""
    with Scene() as scene:
        stage = scene.get_stage()
        melt = _two_balls(scene, 0.3, ground=True)
        final = _points(_melted(stage)[0])
        module = melt.get_chunk_module().module
        melted, real = [], module._melt_tile
        monkeypatch.setattr(module, "_melt_tile", lambda *a, **k: melted.append(a[8]) or real(*a, **k))
        scene.set(melt, draft=True)
        scene.cook(melt)
        assert melted
        assert len(_points(_melted(stage)[0])) < 0.4 * len(final)
        assert "(draft)" in melt.get_param("readout").value
        melted.clear()
        scene.set(melt, draft=False)
        scene.cook(melt)
        assert not melted
        np.testing.assert_array_equal(_points(_melted(stage)[0]), final)
        assert "(draft)" not in melt.get_param("readout").value


def _leaves(stage, path, n=15000):
    """*n* loose triangles facing every way, as a tree's needles are."""
    rng = np.random.default_rng(1)
    middles = rng.uniform((-1, 1, -1), (1, 3, 1), (n, 1, 3))
    points = (middles + rng.normal(0.0, 0.02, (n, 3, 3))).reshape(-1, 3)
    with Usd.EditContext(stage, stage.GetRootLayer()):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * n)
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(3 * n, dtype=np.int32)))


def test_leaves_are_left_alone_and_the_node_says_why(monkeypatch):
    """A fir tree asked for 273 GB, and the node only turned red: "set the parts"."""
    with Scene() as scene:
        stage = scene.get_stage()
        _leaves(stage, "/World/rocks/tree")
        melt = _two_balls(scene, 0.3)
        assert len(_melted(stage)) == 1, "the rocks beside it still melt"
        said = melt.get_param("readout").value
        assert said.startswith("2 of 2 parts melted")
        assert "can't melt /World/rocks/tree: it is 15,000 loose pieces" in said
        tree = UsdGeom.Imageable(stage.GetPrimAtPath("/World/rocks/tree"))
        assert tree.ComputeVisibility() != UsdGeom.Tokens.invisible

        module = melt.get_chunk_module().module
        built = []
        monkeypatch.setattr(module, "_build_source", lambda points, *_a, _r=module._build_source: built.append(
            len(points)) or _r(points, *_a))
        melt.get_param("resolution").value = 30
        scene.cook(melt)
        assert 45000 not in built, "the tree is not tried again"
        assert "can't melt /World/rocks/tree" in melt.get_param("readout").value


def test_a_scatter_of_trees_is_named_by_what_was_scattered():
    with Scene() as scene:
        stage = scene.get_stage()
        _leaves(stage, "/trees/fir")
        with chunk.change_block():
            ground = scene.create.grid(prim_path="/World/ground", width1=8.0, height2=8.0, dimx1=8, dimy1=8,
                                       grid_checker=False)
            trees = scene.create.scatter_points(
                ground, surface_prim="/World/ground", inst_path="/World/trees", max_count=3, seed=1,
                prototypes=[{"proto_path": "/trees/fir", "proto_weight": 100.0}])
            melt = scene.create.melt(trees, prim_path="/World/trees", ground="/World/ground", output="/World/melted")
        scene.set_output(melt)
        scene.cook(melt)
        assert melt.get_param("readout").value == (
            "nothing to melt; can't melt fir: it is 15,000 loose pieces (leaves, needles?), not a solid thing like a rock")
        assert len(UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/trees")).GetProtoIndicesAttr().Get()) == 3


def _tree(stage, path, leaves=15000, radius=0.2, height=4.0):
    """A trunk open at both ends, flared into a root plate, under *leaves* loose triangles."""
    turn = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    rings = [(-0.05, 2.5 * radius), (0.02, 2.2 * radius), (0.15, 1.2 * radius), (0.4, radius), (height, radius)]
    trunk = np.array([(r * np.cos(a), y, r * np.sin(a)) for y, r in rings for a in turn])
    quads = [(k * 48 + i, (k + 1) * 48 + i, (k + 1) * 48 + (i + 1) % 48, k * 48 + (i + 1) % 48)
             for k in range(len(rings) - 1) for i in range(48)]
    trunk_tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    rng = np.random.default_rng(2)
    middles = rng.uniform((-1.5, 2.0, -1.5), (1.5, height, 1.5), (leaves, 1, 3))
    cards = (middles + rng.normal(0.0, 0.02, (leaves, 3, 3))).reshape(-1, 3)
    tris = np.concatenate([trunk_tris, len(trunk) + np.arange(3 * leaves).reshape(-1, 3)])
    with Usd.EditContext(stage, stage.GetRootLayer()):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.concatenate([trunk, cards]).astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * len(tris))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris.reshape(-1).astype(np.int32)))


def test_keep_parts_raises_the_ground_round_a_tree_and_leaves_the_tree():
    """A tree's trunk is open underneath and its leaves have no inside: only its foot is read."""
    with Scene() as scene:
        stage = scene.get_stage()
        _tree(stage, "/World/tree")
        ground = scene.create.grid(prim_path="/World/ground", width1=6.0, height2=6.0, dimx1=30, dimy1=30,
                                   grid_checker=False)
        melt = scene.create.melt(ground, prim_path="/World/tree", ground="/World/ground", output="/World/raised",
                                 keep=True, ground_blend=0.3, resolution=48)
        scene.set_output(melt)
        scene.cook(melt)
        assert melt.get_param("readout").value.startswith("1 of 1 parts kept, the ground raised round them in 1 mesh")
        tree = UsdGeom.Imageable(stage.GetPrimAtPath("/World/tree"))
        assert tree.ComputeVisibility() != UsdGeom.Tokens.invisible

        raised, = _melted(stage, "/World/raised")
        p = _points(raised)
        out = np.hypot(p[:, 0], p[:, 2])
        voxel = 1.0 / 48
        # It climbs the trunk by no more than Ground Blend (and two voxels, inside the bark), and
        # spreads no further than that round it.
        assert 0.1 < p[:, 1].max() < 0.3 + 3 * voxel
        assert p[:, 1].min() > -0.05 - 0.3
        assert out.max() < 0.5 + 0.3 + 3 * voxel
        # Highest at the bark, under the ground at its rim.
        top = p[:, 1] > p[:, 1].max() - voxel
        assert out[top].max() < 0.2 * 1.3
        assert (p[out > out.max() - voxel][:, 1] < 0.0).all()
        weight = np.asarray(UsdGeom.PrimvarsAPI(raised).GetPrimvar("melt").Get())
        assert weight[top].min() > 0.6 and weight[out > out.max() - voxel].max() < 0.1


def test_keep_parts_keeps_the_instances_of_a_scatter():
    with Scene() as scene:
        stage = scene.get_stage()
        _tree(stage, "/trees/fir", leaves=50)
        with chunk.change_block():
            ground = scene.create.grid(prim_path="/World/ground", width1=12.0, height2=12.0, dimx1=24, dimy1=24,
                                       grid_checker=False)
            trees = scene.create.scatter_points(
                ground, surface_prim="/World/ground", inst_path="/World/trees", max_count=5, seed=1, spacing=2.5,
                auto_spacing=False, scale_min=0.7, scale_max=1.4,
                prototypes=[{"proto_path": "/trees/fir", "proto_weight": 100.0}])
            melt = scene.create.melt(trees, prim_path="/World/trees", ground="/World/ground", output="/World/raised",
                                     keep=True, resolution=32)
        scene.set_output(melt)
        scene.cook(melt)
        places = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/trees")).GetPositionsAttr().Get()
        raised = [_points(m) for m in _melted(stage, "/World/raised")]
        assert len(places) == len(raised) == 5
        for place in places:
            assert min(np.hypot(*(p.mean(axis=0) - place)[[0, 2]]) for p in raised) < 0.2

        melt.get_param("keep").value = False
        scene.cook(melt)
        assert "can't melt" not in melt.get_param("readout").value
        assert not UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/trees")).GetPositionsAttr().Get()


def test_keep_parts_asks_for_a_ground():
    with Scene() as scene:
        melt = _two_balls(scene, 0.3)
        melt.get_param("keep").value = True
        scene.cook(melt)
        assert melt.get_param("readout").value.startswith("Keep Parts raises the ground round the parts: set the Ground")
        assert not _melted(scene.get_stage())


def test_the_winding_of_a_grid_matches_asking_point_by_point():
    with Scene() as scene:
        scene.create.melt()
    solid = sys.modules["solid_field"]
    turn, up = np.meshgrid(np.linspace(0, 2 * np.pi, 41)[:-1], np.linspace(-1.0, 1.0, 41), indexing="ij")
    points = np.stack([0.5 * np.cos(turn), up, 0.5 * np.sin(turn)], axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(40), np.arange(40), indexing="ij")
    a, b, c, d = ((i + di) % 40 * 41 + j + dj for di, dj in ((0, 0), (0, 1), (1, 1), (1, 0)))
    tris = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    p = points[tris]
    lo, step, shape = np.array([-1.0, -1.5, -1.0]), 0.1, (21, 31, 21)
    grid = solid.winding_grid(p.mean(axis=1), 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), lo, step, shape)
    nodes = lo + np.indices(shape).reshape(3, -1).T * step
    exact = solid.winding_numbers(nodes, points, tris)[:, 0]
    off = np.abs(np.hypot(nodes[:, 0], nodes[:, 2]) - 0.5) > 2 * step
    np.testing.assert_allclose(grid.ravel()[off], exact[off], atol=0.06)
    assert np.abs(exact[off]).max() > 0.8
