"""RBD Solver: a flat collider (a glass pane, a label, a card) does not stop the build.

MuJoCo hulls every mesh collider and refuses the whole model when a mesh's points all lie in
one plane ("mesh has coplanar vertices"). One flat part in a CAD asset -- the glass in a
microwave door, one flat piece of a convex decomposition -- used to fail the solve for every
part. A flat or straight set of points is now made into a thin slab of the same outline.
"""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

import chunks.dynamics.rbd_solver as rbd_mod

if not rbd_mod._HAS_MUJOCO:
    pytest.skip("mujoco not installed", allow_module_level=True)

import mujoco  # noqa: E402

from test_rbd_general_colliders import _box_mesh, _drop, _stage  # noqa: E402

#: A 2 x 1 rectangle: a square has no main axes of its own, so its spans could come out diagonal.
QUAD = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def _spans(points):
    """The extent of a point set along its own three principal axes, largest first."""
    d = np.asarray(points, dtype=np.float64) - np.mean(points, axis=0)
    _, _, vt = np.linalg.svd(d, full_matrices=True)
    return sorted(np.ptp(d @ vt.T, axis=0), reverse=True)


def _quad_mesh(stage, path, centre, size, tilt=0.0):
    """A one-sided square of side `size`, flat in XY about `centre`, turned `tilt` degrees about X."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    h = size / 2.0
    mesh.GetPointsAttr().Set([Gf.Vec3f(-h, -h, 0), Gf.Vec3f(h, -h, 0), Gf.Vec3f(h, h, 0), Gf.Vec3f(-h, h, 0)])
    mesh.GetFaceVertexCountsAttr().Set([4])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    xf = UsdGeom.Xformable(mesh)
    xf.AddTranslateOp().Set(Gf.Vec3d(*centre))
    if tilt:
        xf.AddRotateXOp().Set(tilt)
    return mesh.GetPrim()


def test_a_flat_set_becomes_a_slab_a_hundredth_of_its_size_thick():
    slab = rbd_mod._thicken_flat(QUAD)
    big, mid, thin = _spans(slab)
    assert big == pytest.approx(2.0, rel=1e-5) and mid == pytest.approx(1.0, rel=1e-5)
    assert thin == pytest.approx(0.02, rel=1e-3)


def test_a_tilted_flat_set_is_thickened_along_its_own_normal():
    turn = np.array(Gf.Matrix3d(Gf.Rotation(Gf.Vec3d(1, 1, 0), 37.0)), dtype=np.float64)
    tilted = (QUAD.astype(np.float64) @ turn + [3.0, -2.0, 5.0]).astype(np.float32)
    big, mid, thin = _spans(rbd_mod._thicken_flat(tilted))
    assert big == pytest.approx(2.0, rel=1e-4) and mid == pytest.approx(1.0, rel=1e-4)
    assert thin == pytest.approx(0.02, rel=1e-2)


def test_a_straight_set_is_thickened_both_ways():
    line = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    big, mid, thin = _spans(rbd_mod._thicken_flat(line))
    assert big == pytest.approx(2.0, rel=1e-5)
    assert mid == pytest.approx(0.02, rel=1e-3) and thin == pytest.approx(0.02, rel=1e-3)


def test_a_solid_set_is_left_alone():
    box = np.array([[x, y, z] for x in (0, 1) for y in (0, 2) for z in (0, 0.3)], dtype=np.float32)
    assert rbd_mod._thicken_flat(box) is box


@pytest.mark.parametrize("approximation", ["convexHull", "convexDecomposition"])
def test_a_link_with_a_flat_collider_compiles(approximation):
    """The microwave door: a link whose glass is one flat sheet. MuJoCo refused the whole model."""
    stage = _stage()
    link = UsdGeom.Xform.Define(stage, "/robot/door").GetPrim()
    _box_mesh(stage, "/robot/door/frame", centre=(0.0, 0.0, 0.0), size=(40.0, 2.0, 30.0))
    glass = _quad_mesh(stage, "/robot/door/glass", centre=(0.0, 0.0, 0.0), size=25.0, tilt=90.0)
    for prim in (stage.GetPrimAtPath("/robot/door/frame"), glass):
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)

    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="door")
    body.add_freejoint()
    count = rbd_mod._add_link_geoms(spec, body, link, Gf.Matrix4d(1.0), 0.5, 0.02, 0.0)
    assert count >= 2
    for g in body.geoms:
        g.mass = 1.0 / count
    model = spec.compile()  # raised "mesh ... has coplanar vertices"
    assert model.ngeom == count


def test_a_flat_free_body_lands_on_the_table():
    """A label dropped as its own body, collided as its Convex Hull, rests on the table top.

    The table collides as a Box: a body this thin (1 mm) sinks into a Mesh collider's
    triangles whether it is a flat label or a solid 1 mm plate, which is a separate matter.
    """
    stage = _stage()
    _box_mesh(stage, "/table", centre=(0.0, 0.0, 50.0), size=(100.0, 100.0, 4.0))  # top at z=52
    _quad_mesh(stage, "/label", centre=(0.0, 0.0, 70.0), size=10.0)
    centres = _drop(stage, "/label", ["/table"], frames=36, shape_type="Convex Hull", collider_mode="Box")
    assert centres[-1][2] == pytest.approx(52.0, abs=0.5), f"label ended at z={centres[-1][2]:.2f}"


def test_flat_instances_land_on_the_ground():
    """Leaf cards scattered with a PointInstancer, collided as their Convex Hull."""
    stage = _stage()
    _quad_mesh(stage, "/protos/card/quad", centre=(0.0, 0.0, 0.0), size=4.0)
    inst = UsdGeom.PointInstancer.Define(stage, "/scatter")
    inst.GetPrototypesRel().SetTargets([Sdf.Path("/protos/card")])
    inst.GetPositionsAttr().Set([Gf.Vec3f(-10.0, 0.0, 30.0), Gf.Vec3f(10.0, 0.0, 30.0)])
    inst.GetProtoIndicesAttr().Set([0, 0])
    inst.GetScalesAttr().Set([Gf.Vec3f(1.0, 1.0, 1.0)] * 2)
    inst.GetOrientationsAttr().Set([Gf.Quath(1, 0, 0, 0)] * 2)

    layer = Sdf.Layer.CreateAnonymous("bake")
    stage.GetRootLayer().subLayerPaths.insert(0, layer.identifier)
    rbd_mod.simulate_mujoco_instancer(
        stage, inst.GetPrim(), layer, [], 24, 24.0, -981.0, 1.0, 20,
        [0, 0, 0], [0, 0, 0], 1, shape_type="Convex Hull", settle_only=True,
    )
    heights = [float(p[2]) for p in inst.GetPositionsAttr().Get()]
    assert all(h == pytest.approx(0.0, abs=0.5) for h in heights), f"cards ended at {heights}"
