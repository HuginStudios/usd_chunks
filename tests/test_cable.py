"""Cable runs a fixed-length cable between two parts, through clips, following them as they move."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from usd_chunks import chunk
from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def _parts(scene, frames=0):
    """Two small Xforms 0.4 apart at y = 0.3; over `frames` frames the second moves 0.15 toward the first."""
    stage = scene.get_stage()
    a = UsdGeom.Xform.Define(stage, "/rig/a")
    b = UsdGeom.Xform.Define(stage, "/rig/b")
    a.AddTranslateOp().Set((-0.2, 0.3, 0.0))
    op = b.AddTranslateOp()
    if frames:
        stage.SetStartTimeCode(1)
        stage.SetEndTimeCode(frames)
        op.Set((0.2, 0.3, 0.0), 1)
        op.Set((0.05, 0.3, 0.0), frames)
    else:
        op.Set((0.2, 0.3, 0.0))
    post = UsdGeom.Xform.Define(stage, "/rig/post")
    post.AddTranslateOp().Set((0.0, 0.25, 0.1))


def _centre(stage, path, time=Usd.TimeCode.Default()):
    """The cable's centreline: the middle of each ring of the swept tube (10 sides, caps last)."""
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    pts = np.asarray(mesh.GetPointsAttr().Get(time), dtype=float)
    rings = pts[: (len(pts) // 10) * 10].reshape(-1, 10, 3)
    return rings.mean(axis=1)


def _length(line):
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _cable(scene, *after, **kw):
    params = dict(prim_path="/rig/a", from_direction="0 -1 0", to_path="/rig/b", to_direction="0 -1 0",
                  length=0.6, points=40, every_frame=False)
    params.update(kw)
    return scene.add("cable", *after, **params)


def test_hangs_between_its_ends_at_its_length_and_droops(scene):
    _parts(scene)
    node = _cable(scene)
    stage = scene.get_stage()
    out = node.get_param("out_cable").value
    assert out == f"/rig/{node.name}"
    line = _centre(stage, out + "/jacket")
    assert np.allclose(line[0], (-0.2, 0.3, 0.0), atol=2e-3)
    assert np.allclose(line[-1], (0.2, 0.3, 0.0), atol=2e-3)
    assert _length(line) == pytest.approx(0.6, rel=0.02)
    assert line[:, 1].min() < 0.3 - 0.1          # 0.6 of cable over a 0.4 gap hangs well below its ends
    assert "1 wire, 0.600 long" in node.get_param("readout").value


def test_leaves_each_socket_along_its_direction(scene):
    _parts(scene)
    node = _cable(scene, from_direction="1 0 0", length=0.7)
    line = _centre(scene.get_stage(), node.get_param("out_cable").value + "/jacket")
    first = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
    assert np.dot(first, (1.0, 0.0, 0.0)) > 0.99


def test_clips_hold_it_on_the_way(scene):
    _parts(scene)
    node = _cable(scene, clips="/rig/post 0 0 0", length=0.8)
    line = _centre(scene.get_stage(), node.get_param("out_cable").value + "/jacket")
    assert np.min(np.linalg.norm(line - (0.0, 0.25, 0.1), axis=1)) < 2e-3


def test_follows_moving_parts_frame_by_frame_and_keeps_its_length(scene):
    _parts(scene, frames=12)
    node = _cable(scene, every_frame=True)
    stage = scene.get_stage()
    jacket = node.get_param("out_cable").value + "/jacket"
    first, last = _centre(stage, jacket, 1), _centre(stage, jacket, 12)
    assert np.allclose(last[-1], (0.05, 0.3, 0.0), atol=2e-3)
    assert _length(first) == pytest.approx(0.6, rel=0.02)
    assert _length(last) == pytest.approx(0.6, rel=0.02)
    assert last[:, 1].min() < first[:, 1].min()  # ends closer together: it droops further
    assert "over 12 frames" in node.get_param("readout").value


def test_follows_a_part_a_keyed_transform_moves(scene):
    """A keyed chunk holds only the current frame on the stage: the cable has its frames sampled while it cooks."""
    stage = scene.get_stage()
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(12)
    UsdGeom.Xform.Define(stage, "/rig/a").AddTranslateOp().Set((-0.2, 0.3, 0.0))
    UsdGeom.Xform.Define(stage, "/rig/b")
    move = scene.add("transform", primpath_location="/rig/b", ty=0.3)
    chunk.set_key(move.get_param("tx"), 1, 0.2)
    chunk.set_key(move.get_param("tx"), 12, 0.05)
    node = _cable(scene, move, every_frame=True)
    jacket = node.get_param("out_cable").value + "/jacket"
    for frame, x in ((1, 0.2), (12, 0.05)):
        assert np.allclose(_centre(stage, jacket, frame)[-1], (x, 0.3, 0.0), atol=2e-3)
    assert _length(_centre(stage, jacket, 12)) == pytest.approx(0.6, rel=0.02)


def test_same_inputs_same_cable_bit_for_bit(scene):
    _parts(scene, frames=6)
    one = _cable(scene, every_frame=True, dest_path="/one")
    two = _cable(scene, every_frame=True, dest_path="/two")
    stage = scene.get_stage()
    for t in range(1, 7):
        a = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/one/jacket")).GetPointsAttr().Get(t))
        b = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/two/jacket")).GetPointsAttr().Get(t))
        assert np.array_equal(a, b)
    assert one.name != two.name


def test_flat_lead_has_a_wire_per_colour_and_plugs(scene):
    _parts(scene)
    node = _cable(scene, kind="Flat", wires=3, colours="brown red orange", from_plug="Servo", to_plug="USB-C")
    stage = scene.get_stage()
    out = node.get_param("out_cable").value
    for w in range(3):
        assert UsdGeom.Mesh(stage.GetPrimAtPath(f"{out}/wire_{w}"))
    plug = stage.GetPrimAtPath(f"{out}/plug_start")
    m = np.asarray(UsdGeom.Xformable(plug).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    assert np.allclose(m[3, :3], (-0.2, 0.3, 0.0), atol=1e-6)
    assert np.allclose(m[2, :3], (0.0, -1.0, 0.0), atol=1e-6)   # its length along the way the cable leaves
    assert stage.GetPrimAtPath(f"{out}/Looks/orange")


def test_too_short_says_so(scene):
    _parts(scene)
    node = _cable(scene, length=0.2)
    assert "shorter than the route" in node.get_param("readout").value


def test_slack_by_default_even_where_the_parts_are_furthest_apart(scene):
    _parts(scene, frames=8)
    stage = scene.get_stage()
    op = UsdGeom.Xformable(stage.GetPrimAtPath("/rig/b")).GetOrderedXformOps()[0]
    op.Set((0.5, 0.3, 0.0), 8)                   # moves away: the route is longest on the last frame
    node = _cable(scene, length=0.0, every_frame=True)
    assert "0.851 long" in node.get_param("readout").value  # 1.15 x (0.7 + 20 mm straight out of each end)
    assert "pulled" not in node.get_param("readout").value


def test_never_folds_at_a_clip(scene):
    _parts(scene)
    node = _cable(scene, clips="/rig/post 0 0 0", length=1.2, points=60)  # slack: it hangs from the clip
    line = _centre(scene.get_stage(), node.get_param("out_cable").value + "/jacket")
    d = np.diff(line, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    turn = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", d[:-1], d[1:]), -1.0, 1.0)))
    assert turn.max() < 40.0


def test_slack_sets_the_length_when_length_is_0(scene):
    _parts(scene)
    node = _cable(scene, length=0.0, slack=0.5)
    assert "0.660 long" in node.get_param("readout").value  # 1.5 x (0.4 + 20 mm straight out of each end)


def test_lies_on_a_part_it_avoids_instead_of_through_it(scene):
    _parts(scene)
    box = scene.add("mesh", mesh_type="cube", prim_path="/rig/box", width=0.2, height=0.1, depth=0.2)
    moved = scene.add("transform", box, primpath_location="/rig/box", ty=0.1)   # its top at y = 0.2
    one = _cable(scene, moved, dest_path="/through")
    over_node = _cable(scene, one, avoid="/rig/box", dest_path="/over")
    scene.set_output(over_node)
    stage = scene.get_stage()
    through, over = _centre(stage, "/through/jacket"), _centre(stage, "/over/jacket")
    above = np.abs(over[:, 0]) < 0.09
    assert through[np.abs(through[:, 0]) < 0.09, 1].min() < 0.19   # without: it hangs through the box
    assert over[above, 1].min() > 0.2 + 0.0017 - 2e-4               # with: on its top, a radius up
    assert _length(over) == pytest.approx(0.6, rel=0.02)


def test_a_still_rig_with_a_frame_range_writes_one_still_cable(scene):
    """Every Frame over a range where nothing moves: one value, no time samples, the first frame's cable."""
    _parts(scene)
    stage = scene.get_stage()
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(12)
    framed = _cable(scene, every_frame=True, dest_path="/framed")
    once = _cable(scene, every_frame=False, dest_path="/once")
    jacket = UsdGeom.Mesh(stage.GetPrimAtPath("/framed/jacket")).GetPointsAttr()
    assert jacket.GetNumTimeSamples() == 0
    assert np.array_equal(np.asarray(jacket.Get()),
                          np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/once/jacket")).GetPointsAttr().Get()))
    assert "still: nothing it follows moves" in framed.get_param("readout").value
    assert "still" not in once.get_param("readout").value


def test_a_still_rig_writes_its_plugs_once_too(scene):
    _parts(scene)
    stage = scene.get_stage()
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(12)
    _cable(scene, every_frame=True, dest_path="/framed", from_plug="USB-C")
    assert not UsdGeom.Xformable(stage.GetPrimAtPath("/framed/plug_start")).TransformMightBeTimeVarying()


def test_a_moving_part_still_bakes_every_frame(scene):
    _parts(scene, frames=12)
    node = _cable(scene, every_frame=True)
    points = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath(node.get_param("out_cable").value + "/jacket"))
    assert points.GetPointsAttr().GetNumTimeSamples() == 12
