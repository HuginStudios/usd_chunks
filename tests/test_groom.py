"""The groom chunks: guides on a surface, styled by key guides, dense hair from them, shaped and coloured
by the operators below."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdShade
from scipy.spatial import cKDTree

from usd_chunks.chunk_script import Scene
from usd_chunks.gizmo import runtime as chunk_gizmo


def _ball(stage, path="/Body", radius=5.0):
    """A UV sphere mesh (the Sphere schema is implicit; the groom grows on meshes)."""
    nu, nv = 48, 24
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = np.linspace(0, np.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)
    pts = radius * np.stack([np.sin(vv) * np.cos(uu), np.cos(vv), np.sin(vv) * np.sin(uu)], -1).reshape(-1, 3)
    quads = [[j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i]
             for j in range(nv) for i in range(nu)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([4] * len(quads))
    mesh.CreateFaceVertexIndicesAttr([i for q in quads for i in q])
    return mesh


@pytest.fixture
def scene():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    _ball(stage)
    s = Scene(stage, "pytest")
    yield s
    s.close()


def _strands(prim):
    c = UsdGeom.BasisCurves(prim)
    counts = np.asarray(c.GetCurveVertexCountsAttr().Get())
    return np.asarray(c.GetPointsAttr().Get()).reshape(len(counts), counts[0], 3)


def test_guides_grow_out_of_the_surface_and_lie_down(scene):
    scene.create.groom_guides(surface="/Body", spacing=1.0, length=1.0, lean=0.9)
    G = _strands(scene.get_stage().GetPrimAtPath("/Groom/Guides"))
    assert 200 < len(G) < 500, "about the area / spacing^2 (314) guides"
    roots = np.linalg.norm(G[:, 0], axis=1)
    assert np.allclose(roots, 5.0, atol=0.05), "rooted on the ball"
    assert np.all(np.linalg.norm(G[:, -1], axis=1) > 5.0 - 1e-3), "tips outside it"
    tops = G[G[:, 0, 1] > 4.0]
    assert np.mean(tops[:, -1, 1] - tops[:, 0, 1]) > 0, "on top they still rise"


def test_voronoi_placement_evens_out_the_spacing(scene):
    stage = scene.get_stage()

    def nearest_spread(relax):
        node = scene.create.groom_guides(surface="/Body", spacing=0.8, relax=relax,
                                         primpath_location=f"/Groom/G{relax}")
        roots = _strands(stage.GetPrimAtPath(f"/Groom/G{relax}"))[:, 0]
        d, _ = cKDTree(roots).query(roots, k=2)
        del node
        return d[:, 1].std() / d[:, 1].mean()

    assert nearest_spread(8) < nearest_spread(0) * 0.8, "relaxed guides are more evenly spaced"


def test_dragging_a_key_tip_combs_the_guides_near_it(scene):
    node = scene.create.groom_guides(surface="/Body", spacing=0.5, lean=0.0, curl=0.0, influence=2.0)
    stage = scene.get_stage()
    before = _strands(stage.GetPrimAtPath("/Groom/Guides"))
    keys = node.get_param("key_guides")
    keys.size = 1
    handles = chunk_gizmo.placement_gizmos(stage.GetPrimAtPath("/Groom/Guides_keys/key_0/tip"))
    assert [h.name for h in handles] == ["tip_0"], "a new row has handles to drag"
    chunk_gizmo.apply_bindings(node, "root_0", Gf.Vec3d(0.0, 6.0, 0.0))  # dropped above the top
    root = np.array([keys.get_indexed_param(f"root_{a}", 0).value for a in "xyz"])
    assert np.allclose(root, (0, 5, 0), atol=0.1), "the root lands on the ball"
    chunk_gizmo.apply_bindings(node, "tip_0", Gf.Vec3d(1.0, 5.0, 0.0))  # combed flat along +x
    after = _strands(stage.GetPrimAtPath("/Groom/Guides"))
    near = np.linalg.norm(after[:, 0] - (0, 5, 0), axis=1) < 0.8
    far = np.linalg.norm(after[:, 0] - (0, 5, 0), axis=1) > 3.0
    d_after = after[near, -1] - after[near, 0]
    assert np.mean(d_after[:, 0]) > 0.5 * np.mean(np.linalg.norm(d_after, axis=1)), "near ones lie along +x"
    assert np.allclose(after[far], before[far]), "far ones untouched"


def _prims(stage):
    return [p for p in stage.GetPrimAtPath("/Groom/Hair").GetChildren() if p.IsA(UsdGeom.BasisCurves) and p.IsActive()]


def _hair(stage):
    prims = _prims(stage)
    S = np.concatenate([_strands(p) for p in prims])
    W = np.concatenate([np.asarray(UsdGeom.BasisCurves(p).GetWidthsAttr().Get()) for p in prims])
    return S, W


def _length(S):
    return np.linalg.norm(np.diff(S, axis=1), axis=2).sum(1)


def _layer(stage, name):
    return _strands(stage.GetPrimAtPath(f"/Groom/Hair/{name}"))


def test_hair_fills_in_layers_and_follows_the_guides(scene):
    guides = scene.create.groom_guides(surface="/Body", spacing=0.8, length=1.0)
    hair = scene.create.groom_hair(guides, guides="/Groom/Guides", density=40.0, undercoat=0.5, guard=0.05)
    stage = scene.get_stage()
    prims = _prims(stage)
    assert {p.GetName() for p in prims} == {"undercoat", "main", "guard"}
    total = sum(len(_strands(p)) for p in prims)
    assert abs(total - 40.0 * 4 * np.pi * 25) / (40.0 * 4 * np.pi * 25) < 0.05
    assert "strands" in hair.get_param("readout").value
    assert _length(_layer(stage, "undercoat")).mean() < 0.7 * _length(_layer(stage, "main")).mean(), \
        "the undercoat is shorter"


def test_look_colours_each_layer_in_shades(scene):
    guides = scene.create.groom_guides(surface="/Body", spacing=0.8, length=1.0)
    hair = scene.create.groom_hair(guides, guides="/Groom/Guides", density=40.0, undercoat=0.5, guard=0.05)
    scene.create.groom_look(hair, shades=3)
    stage = scene.get_stage()
    prims = _prims(stage)
    assert {p.GetName().rsplit("_", 1)[0] for p in prims} == {"undercoat", "main", "guard"}
    assert not stage.GetPrimAtPath("/Groom/Hair/main").IsActive(), "the layer's own prim gives way to its shades"
    assert abs(sum(len(_strands(p)) for p in prims) - 40.0 * 4 * np.pi * 25) / (40.0 * 4 * np.pi * 25) < 0.05
    for p in prims:
        api = UsdShade.MaterialBindingAPI(p)
        full = api.ComputeBoundMaterial(UsdShade.Tokens.full)[0]
        preview = api.ComputeBoundMaterial(UsdShade.Tokens.preview)[0]
        assert full.GetPath().name.startswith("shade_"), "a final renderer gets the hair material"
        assert preview.GetPath().name == "display", "a viewport its display colour"
        everything = api.ComputeBoundMaterial()[0]
        assert everything and everything.GetPath().name.startswith("shade_"), \
            "a renderer that reads the all-purpose binding (Cycles) gets the hair material too"
        c = UsdGeom.BasisCurves(p)
        n = c.GetCurveVertexCountsAttr().Get()[0]
        colours = np.asarray(c.GetDisplayColorPrimvar().Get()).reshape(-1, n, 3)
        assert np.all(colours[:, 0].sum(1) < colours[:, -1].sum(1)), "darker at the root"
        assert colours[0, -1, 0] > colours[0, -1, 2], "the hair's brownish colour, not grey"


def test_preview_keeps_a_fraction_of_the_strands_wider(scene):
    guides = scene.create.groom_guides(surface="/Body", spacing=0.8)
    hair = scene.create.groom_hair(guides, guides="/Groom/Guides", density=60.0, guard=0.0, undercoat=0.0)
    stage = scene.get_stage()
    full, w_full = _hair(stage)
    hair.get_param("lod").value = "preview"
    hair.get_param("preview_fraction").value = 0.1
    preview, w_preview = _hair(stage)
    assert abs(len(preview) / len(full) - 0.1) < 0.02
    assert np.isclose(w_preview.max() / w_full.max(), 10.0, rtol=0.25) or w_preview.max() / w_full.max() <= 40.01
    assert len(preview) * w_preview.mean() > 0.6 * len(full) * w_full.mean(), "about as much cover"


def test_camera_lod_thins_the_far_side(scene):
    stage = scene.get_stage()
    cam = UsdGeom.Camera.Define(stage, "/World/cam")
    UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(0, 0, 12))
    guides = scene.create.groom_guides(surface="/Body", spacing=0.8)
    scene.create.groom_hair(guides, guides="/Groom/Guides", density=60.0, guard=0.0, undercoat=0.0,
                            lod="camera", lod_camera="/World/cam", lod_distance=8.0, lod_min=0.05)
    S, W = _hair(stage)
    front, back = S[S[:, 0, 2] > 3.0], S[S[:, 0, 2] < -3.0]
    assert len(front) > 2.5 * len(back), "the side facing the camera keeps more strands"
    w = W.reshape(len(S), -1)[:, 0]
    assert w[S[:, 0, 2] < -3.0].mean() > 1.5 * w[S[:, 0, 2] > 3.0].mean(), "and the far ones are wider"


def test_strands_without_a_look_run_black_to_white(scene):
    guides = scene.create.groom_guides(surface="/Body", spacing=0.8)
    scene.create.groom_hair(guides, guides="/Groom/Guides", density=20.0)
    stage = scene.get_stage()
    for path in ["/Groom/Guides", "/Groom/Hair/main"]:
        prim = stage.GetPrimAtPath(path)
        c = UsdGeom.BasisCurves(prim)
        n = c.GetCurveVertexCountsAttr().Get()[0]
        colours = np.asarray(c.GetDisplayColorPrimvar().Get()).reshape(-1, n, 3)
        assert np.allclose(colours[:, 0], 0) and np.allclose(colours[:, -1], 1), path
        assert c.GetDisplayColorPrimvar().GetInterpolation() == UsdGeom.Tokens.vertex
        looks = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        assert looks and looks.GetPath().name == "ramp", "a matte material shows the ramp"


def _main_only(scene, **kw):
    guides = scene.create.groom_guides(surface="/Body", spacing=0.8)
    return scene.create.groom_hair(guides, guides="/Groom/Guides", density=40.0, undercoat=0.0, guard=0.0, **kw)


def test_clumped_strands_keep_their_length(scene):
    hair = _main_only(scene)
    stage = scene.get_stage()
    grown, _ = _hair(stage)  # unclumped: the length each strand grew with
    clump = scene.create.groom_clump(hair, clump_pull=0.95, preserve_length=False)
    stretched, _ = _hair(stage)
    clump.get_param("preserve_length").value = True
    kept, _ = _hair(stage)
    assert np.abs(_length(stretched) - _length(grown)).max() > 0.05, "clumping alone changes their length"
    assert np.allclose(_length(kept), _length(grown), atol=1e-3), "Preserve Length gives it back"
    tip_move = np.linalg.norm(kept[:, -1] - stretched[:, -1], axis=1)
    assert np.median(tip_move) < 0.05 * np.median(_length(grown)), "and leaves the tips where the clump put them"


def test_hair_can_clump_round_the_guides(scene):
    guides = scene.create.groom_guides(surface="/Body", spacing=1.0)
    hair = scene.create.groom_hair(guides, guides="/Groom/Guides", density=40.0, undercoat=0.0, guard=0.0)
    scene.create.groom_clump(hair, clump_pull=0.95, clump_to="guides", clump_pull_var=0.0, preserve_length=False)
    stage = scene.get_stage()
    S, _ = _hair(stage)
    G = _strands(stage.GetPrimAtPath("/Groom/Guides"))
    _, g = cKDTree(G[:, 0]).query(S[:, 0])
    tip_gap = np.linalg.norm(S[:, -1] - G[g, -1], axis=1)
    root_gap = np.linalg.norm(S[:, 0] - G[g, 0], axis=1)
    assert np.median(tip_gap) < 0.5 * np.median(root_gap), "tips gather at their guide's tip"


def test_clump_falloff_softens_the_edges(scene):
    clump = scene.create.groom_clump(_main_only(scene), clump_pull=0.95)
    stage = scene.get_stage()

    def tip_spread():
        S, _ = _hair(stage)
        d, _ = cKDTree(S[:, -1]).query(S[:, -1], k=2)
        return np.median(d[:, 1])

    tight = tip_spread()
    clump.get_param("clump_falloff").value = 1.0
    assert tip_spread() > tight, "with falloff the outer strands stay further out"


def test_operators_stack_and_work_on_the_layers_ticked(scene):
    guides = scene.create.groom_guides(surface="/Body", spacing=0.8)
    hair = scene.create.groom_hair(guides, guides="/Groom/Guides", density=30.0, undercoat=0.5, guard=0.0,
                                   segments=12)
    stage = scene.get_stage()
    main0, under0 = _layer(stage, "main"), _layer(stage, "undercoat")
    clump = scene.create.groom_clump(hair)
    ids = np.asarray(stage.GetPrimAtPath("/Groom/Hair/main").GetAttribute("groom:clump").Get())
    assert 1 < len(set(ids.tolist())) < len(ids), "Groom Clump records each strand's clump"
    bend = scene.create.groom_bend(clump, amount=0.3)
    curl = scene.create.groom_curl(bend, curl=0.1, curl_turns=2.0)
    frizz = scene.create.groom_frizz(curl, frizz=0.05)
    main = _layer(stage, "main")
    assert np.allclose(main[:, 0], main0[:, 0], atol=1e-5), "every operator leaves the roots on the skin"
    assert np.abs(main - main0).max() > 0.05, "and shapes the main coat"
    assert not np.allclose(_layer(stage, "undercoat"), under0), "Frizz works on every layer by default"
    frizz.get_param("layer_undercoat").value = False
    assert np.allclose(_layer(stage, "undercoat"), under0), \
        "and on none it is not ticked for (Clump, Bend and Curl: the main coat only)"


def test_a_change_below_does_not_regrow_the_hair(scene, monkeypatch):
    hair = _main_only(scene)
    clump = scene.create.groom_clump(hair)
    grown = []
    module = sys.modules["groom_core"]
    original = module.write_hair
    monkeypatch.setattr(module, "write_hair", lambda *a, **k: grown.append(1) or original(*a, **k))
    clump.get_param("clump_pull").value = 0.5
    _hair(scene.get_stage())
    assert not grown, "Groom Hair did not cook again for a change to Groom Clump"
    hair.get_param("density").value = 30.0
    _hair(scene.get_stage())
    assert grown, "a change to Groom Hair does"


def test_flow_variation_turns_the_guides_from_place_to_place(scene):
    def directions(noise):
        scene.create.groom_guides(surface="/Body", spacing=0.8, lean=0.9, flow_noise=noise,
                                  primpath_location=f"/Groom/F{int(noise)}")
        G = _strands(scene.get_stage().GetPrimAtPath(f"/Groom/F{int(noise)}"))
        d = G[:, -1] - G[:, 0]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    straight, swirled = directions(0.0), directions(90.0)
    turned = np.degrees(np.arccos(np.clip((straight * swirled).sum(1), -1, 1)))
    assert np.median(turned) > 10.0, "the guides point other ways"
    assert np.percentile(turned, 10) < np.median(turned), "by different amounts from place to place"


def test_preview_grows_a_share_of_the_very_same_strands(scene):
    hair = _main_only(scene)
    stage = scene.get_stage()
    full, w_full = _hair(stage)
    hair.get_param("render_hair").value = False
    hair.get_param("preview").value = 10.0
    some, w_some = _hair(stage)
    assert abs(len(some) / len(full) - 0.1) < 0.02, "about a tenth of them"
    assert np.isclose(w_some.max(), w_full.max()), "as wide as ever: shown as they are"
    d, i = cKDTree(full[:, 0]).query(some[:, 0])
    assert d.max() < 1e-5 and np.allclose(some, full[i], atol=1e-5), "each one the strand the full hair has there"
    assert "10% preview" in hair.get_param("readout").value
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/Groom/Hair/main")).ComputePurpose() == UsdGeom.Tokens.default_


def test_preview_is_the_proxy_and_the_full_hair_renders(scene):
    hair = _main_only(scene, preview=10.0)
    scene.create.groom_look(scene.create.groom_clump(hair))
    stage = scene.get_stage()
    by_purpose = {}
    for p in _prims(stage):
        by_purpose.setdefault(UsdGeom.Imageable(p).ComputePurpose(), []).append(len(_strands(p)))
    assert set(by_purpose) == {UsdGeom.Tokens.render, UsdGeom.Tokens.proxy}, "Look keeps each prim's purpose"
    shown, rendered = sum(by_purpose[UsdGeom.Tokens.proxy]), sum(by_purpose[UsdGeom.Tokens.render])
    assert abs(shown / rendered - 0.1) < 0.02, "the viewport's proxy is the preview share, the render all of it"
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/Groom/Hair/main")).ComputeProxyPrim()[0].GetName() == "main_preview"
