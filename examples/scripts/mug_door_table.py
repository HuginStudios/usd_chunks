"""Model a mug, a door with a window and a table with only the modelling chunks.

Each is a short network: the mug is a tube hollowed with Select, Inset and Extrude, its rim
rounded with Bevel and a handle joined on with Boolean; the door is a slab with a recessed
panel (Inset, Extrude) and a window cut with Boolean; the table is a slab with Loop Cuts
near its ends, the four corner faces picked with Select and Group Edit, and legs extruded.

In usdview::

    from usd_chunks import Scene
    import mug_door_table
    mug_door_table.mug(Scene.current())

From a script: ``USD_CHUNK_DIRS=chunks python examples/scripts/mug_door_table.py [out_folder]``.
It writes mug.usda, door.usda, table.usda and showcase.usda (all three side by
side) into out_folder, or examples/scripts/out, and prints whether each mesh came
out closed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pxr import UsdGeom

from usd_chunks.chunk_script import Scene

HERE = Path(__file__).parent / "out"  # replaced by the folder given on the command line


def _check(stage, path, label):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    half, start, volume = set(), 0, 0.0
    for n in counts:
        face = indices[start : start + n]
        start += n
        half.update(zip(face, face[1:] + face[:1]))
        for i in range(1, n - 1):
            volume += np.dot(points[face[0]], np.cross(points[face[i]], points[face[i + 1]])) / 6.0
    open_edges = sum((b, a) not in half for a, b in half)
    print(f"{label}: {len(counts)} faces, {len(points)} points, open edges {open_edges}, volume {volume:.4f}")
    return open_edges, volume


def _after(chunk):
    return [chunk] if chunk is not None else []


def mug(scene, after=None):
    """Tube -> hollow it (Select top, Inset, Extrude down) -> round the rim (Bevel) -> handle (Boolean)."""
    body = scene.add("mesh", *_after(after), mesh_type="tube", prim_path="/Mug/body", rows=4, cols=32, radius=0.4, height1=1.0,
                     caps=True)
    top = scene.add("select_elements", body, prim_path="/Mug/body", method="Facing", group="top", show=False)
    lip = scene.add("inset", top, prim_path="/Mug/body", group="top", amount=0.05, mode="Region",
                    inner_group="opening", border_group="rim")
    hollow = scene.add("extrude", lip, prim_path="/Mug/body", group="opening", distance=-0.88, divisions=3,
                       top_group="inside_floor", side_group="inside_wall")
    rim = scene.add("bevel", hollow, prim_path="/Mug/body", group="rim", width=0.02, segments=3, angle=30.0)
    handle = scene.add("mesh", rim, mesh_type="torus", prim_path="/Mug/handle", torus_radius=0.24,
                       torus_tube_radius=0.05, torus_rings=32, torus_sides=12)
    stand = scene.add("transform", handle, primpath_location="/Mug/handle", rx=90.0, tx=0.42, ty=0.5)
    joined = scene.add("boolean", stand, prim_path="/Mug/body", cutter="/Mug/handle", operation="Union")
    last = scene.add("uv_project", joined, prim_path="/Mug/body", method="Cylinder", tile_size=0.5)
    return "/Mug/body", last


def door(scene, after=None):
    """Slab -> recessed panel (Select front, Inset, Extrude in) -> softened edges (Bevel) -> window (Boolean)."""
    slab = scene.add("mesh", *_after(after), mesh_type="cube", prim_path="/Door/slab", width=0.9, height=2.0, depth=0.06)
    front = scene.add("select_elements", slab, prim_path="/Door/slab", method="Facing", dx=0.0, dy=0.0, dz=1.0,
                      angle=10.0, group="front", show=False)
    edges = scene.add("bevel", front, prim_path="/Door/slab", width=0.008, segments=2, angle=30.0)
    panel = scene.add("inset", edges, prim_path="/Door/slab", group="front", amount=0.1, mode="Region",
                      inner_group="panel", border_group="frame")
    recess = scene.add("extrude", panel, prim_path="/Door/slab", group="panel", distance=-0.015, inset=0.01)
    glass = scene.add("mesh", recess, mesh_type="cube", prim_path="/Door/window", width=0.4, height=0.5, depth=0.4)
    place = scene.add("transform", glass, primpath_location="/Door/window", ty=1.25)
    hole = scene.add("boolean", place, prim_path="/Door/slab", cutter="/Door/window", operation="Difference")
    last = scene.add("uv_project", hole, prim_path="/Door/slab", method="Box", tile_size=1.0)
    return "/Door/slab", last


def _top_edge_across(stage, path, axis, target):
    """An edge on the slab's top running along `axis` across `target`, and Loop Cut's Position for it.

    Position runs from the edge's lower-numbered point, so it is worked out from that point.
    """
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    points = np.asarray(mesh.GetPointsAttr().Get())
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    start = 0
    top_y = points[:, 1].max()
    for n in counts:
        face = indices[start : start + n]
        start += n
        for a, b in zip(face, face[1:] + face[:1]):
            lo, hi = min(a, b), max(a, b)
            pa, pb = points[lo], points[hi]
            others = [k for k in range(3) if k != axis]
            if abs(pa[1] - top_y) > 1e-6 or abs(pb[1] - top_y) > 1e-6:
                continue
            if any(abs(pa[k] - pb[k]) > 1e-6 for k in others):
                continue
            if min(pa[axis], pb[axis]) < target < max(pa[axis], pb[axis]):
                return f"edges {lo}/{hi}", float((target - pa[axis]) / (pb[axis] - pa[axis]))
    raise RuntimeError(f"no top edge along {axis} across {target}")


def table(scene, after=None):
    """Slab -> Loop Cut near each end -> corners (Select, Group Edit) -> legs (Extrude) -> lift (Move Points)."""
    chain = scene.add("mesh", *_after(after), mesh_type="cube", prim_path="/Table/top", width=1.6, height=0.06,
                      depth=0.9)
    stage = scene.get_stage()
    for axis, target in ((0, -0.7), (0, 0.7), (2, -0.35), (2, 0.35)):
        edge, position = _top_edge_across(stage, "/Table/top", axis, target)
        chain = scene.add("loop_cut", chain, prim_path="/Table/top", edge=edge, position=position)
    under = scene.add("select_elements", chain, prim_path="/Table/top", method="Facing", dy=-1.0, group="under",
                      show=False)
    mid_x = scene.add("select_elements", under, prim_path="/Table/top", method="Box", group="mid_x", show=False,
                      px=0.7, nx=0.7, py=1.0, ny=1.0, pz=1.0, nz=1.0)
    mid_z = scene.add("select_elements", mid_x, prim_path="/Table/top", method="Box", group="mid_z", show=False,
                      px=1.0, nx=1.0, py=1.0, ny=1.0, pz=0.35, nz=0.35)
    no_x = scene.add("group_edit", mid_z, prim_path="/Table/top", group_a="under", operation="Subtract",
                     group_b="mid_x", group="feet_x", show=False)
    feet = scene.add("group_edit", no_x, prim_path="/Table/top", group_a="feet_x", operation="Subtract",
                     group_b="mid_z", group="feet", show=False)
    legs = scene.add("extrude", feet, prim_path="/Table/top", group="feet", distance=0.72, divisions=1,
                     mode="Each Face", top_group="leg_ends", side_group="legs")
    lift = scene.add("move_points", legs, prim_path="/Table/top", group="", ty=0.72)
    soft = scene.add("bevel", lift, prim_path="/Table/top", group="", width=0.006, segments=2, angle=30.0)
    last = scene.add("uv_project", soft, prim_path="/Table/top", method="Box", tile_size=0.5)
    return "/Table/top", last


def build(name, maker):
    path = HERE / f"{name}.usda"
    scene = Scene.new(path=str(path))
    try:
        prim, _last = maker(scene)
        stage = scene.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        result = _check(stage, prim, name)
        scene.save()
    finally:
        scene.close()
    return result


def showcase():
    """All three in one network, side by side, for pictures."""
    path = HERE / "showcase.usda"
    scene = Scene.new(path=str(path))
    try:
        last = None
        for maker, x in ((mug, -1.5), (door, 0.0), (table, 1.7)):
            prim, last = maker(scene, last)  # one chain, so the view cooks all three
            last = scene.add("transform", last, primpath_location=prim, tx=x)
        UsdGeom.SetStageUpAxis(scene.get_stage(), UsdGeom.Tokens.y)
        scene.save()
    finally:
        scene.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        HERE = Path(sys.argv[1])
    HERE.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, maker in (("mug", mug), ("door", door), ("table", table)):
        open_edges, volume = build(name, maker)
        ok = ok and volume > 0
    showcase()
    sys.exit(0 if ok else 1)
