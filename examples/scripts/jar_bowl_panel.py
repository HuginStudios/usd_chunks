"""Model a two-handled jar, a bowl and a panel with the newer modelling chunks.

The jar is a tube hollowed out (Select, Inset, Extrude), one handle bridged from two faces on
its side (Bridge), the second made by Mirror, its rim bevelled and the whole of it smoothed
(Subdivide with Smooth). The bowl is a sphere with its top deleted, given a wall (Solidify),
its rim bevelled and smoothed. The panel is a slanted slab with support loops a set distance
in from both ends (Loop Cut with Offset and Mirrored), a strip extruded between them.

In usdview::

    from usd_chunks import Scene
    import jar_bowl_panel
    jar_bowl_panel.jar(Scene.current())

From a script: ``USD_CHUNK_DIRS=chunks python examples/scripts/jar_bowl_panel.py [out_folder]``.
It writes jar.usda, bowl.usda, panel.usda and tools.usda (all three side by
side) into out_folder, or examples/scripts/out, and prints whether each mesh came
out closed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pxr import UsdGeom

from usd_chunks.chunk_script import Scene

sys.path.insert(0, str(Path(__file__).parent))
from mug_door_table import _after, _check  # noqa: E402

HERE = Path(__file__).parent / "out"  # replaced by the folder given on the command line


def jar(scene, after=None):
    """Tube -> hollow it -> a face high and low (Select) -> handle (Bridge) -> its twin (Mirror) -> Bevel, Smooth."""
    path = "/Jar/body"
    body = scene.add("mesh", *_after(after), mesh_type="tube", prim_path=path, rows=11, cols=16, radius=0.4,
                     height1=1.0, caps=True)
    top = scene.add("select_elements", body, prim_path=path, method="Facing", group="top", show=False)
    lip = scene.add("inset", top, prim_path=path, group="top", amount=0.05, mode="Region", border_group="rim")
    hollow = scene.add("extrude", lip, prim_path=path, group="inset", distance=-0.85)
    # One face high and one low on the +X side (the tube's rows are 0.1 high; a column starts at +X).
    high = scene.add("select_elements", hollow, prim_path=path, method="Box", px=0.6, nx=-0.3, py=0.78, ny=-0.72,
                     pz=0.1, nz=0.0, group="high", show=False)
    low = scene.add("select_elements", high, prim_path=path, method="Box", px=0.6, nx=-0.3, py=0.28, ny=-0.22,
                    pz=0.1, nz=0.0, group="low", show=False)
    handle = scene.add("bridge", low, prim_path=path, group_a="high", group_b="low", segments=12, curve=0.9)
    pair = scene.add("mirror", handle, prim_path=path, direction="+X to -X")
    rim = scene.add("bevel", pair, prim_path=path, group="rim", width=0.015, segments=2)
    last = scene.add("subdivide", rim, prim_path=path, levels=1, smooth=True)
    return path, last


def bowl(scene, after=None):
    """Sphere -> take its top off (Select, Delete) -> a wall (Solidify) -> round the rim (Bevel) -> Smooth."""
    path = "/Bowl/body"
    ball = scene.add("mesh", *_after(after), mesh_type="sphere", prim_path=path, radius1=0.5, dimx2=32, dimy2=16)
    upper = scene.add("select_elements", ball, prim_path=path, method="Box", px=1.0, nx=1.0, py=1.0, ny=-0.1,
                      pz=1.0, nz=1.0, group="upper", show=False)
    opened = scene.add("delete_elements", upper, prim_path=path, group="upper")
    wall = scene.add("solidify", opened, prim_path=path, thickness=-0.04)
    rim = scene.add("bevel", wall, prim_path=path, group="solidify_rim", width=0.012, segments=2, angle=20.0)
    smooth = scene.add("subdivide", rim, prim_path=path, levels=1, smooth=True)
    last = scene.add("move_points", smooth, prim_path=path, group="", ty=0.5)
    return path, last


def panel(scene, after=None):
    """Slab -> slant its top -> support loops 0.05 in from both ends (Loop Cut, Offset, Mirrored) -> a ridge."""
    path = "/Panel/slab"
    slab = scene.add("mesh", *_after(after), mesh_type="cube", prim_path=path, width=1.2, height=0.8, depth=0.12)
    points = np.asarray(UsdGeom.Mesh(scene.get_stage().GetPrimAtPath(path)).GetPointsAttr().Get())
    tops = [i for i, p in enumerate(points) if p[1] > 0.4]
    slant = scene.add("move_points", slab, prim_path=path, group="points " + " ".join(map(str, tops)), rz=12.0)
    # An upright edge: the lowest point and the one above it.
    low = int(np.argmin(points[:, 1] * 10 + points[:, 0] + points[:, 2] * 0.01))
    up = int(np.argmin(np.linalg.norm(points[:, [0, 2]] - points[low, [0, 2]], axis=1) + (points[:, 1] < 0.4) * 10))
    loops = scene.add("loop_cut", slant, prim_path=path, edge=f"edges {min(low, up)}/{max(low, up)}", offset=0.05,
                      mirrored=True)
    front = scene.add("select_elements", loops, prim_path=path, method="Facing", dx=0.0, dy=0.0, dz=1.0, angle=10.0,
                      group="front", show=False)
    strip = scene.add("select_elements", front, prim_path=path, method="Box", px=1.0, nx=1.0, py=0.68, ny=-0.12,
                      pz=1.0, nz=-0.05, group="strip", show=False)
    last = scene.add("extrude", strip, prim_path=path, group="strip", distance=0.03, inset=0.02)
    return path, last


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


def tools():
    """All three in one network, side by side, for pictures."""
    scene = Scene.new(path=str(HERE / "tools.usda"))
    try:
        last = None
        for maker, x in ((jar, -1.6), (bowl, 0.0), (panel, 1.5)):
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
    for name, maker in (("jar", jar), ("bowl", bowl), ("panel", panel)):
        open_edges, volume = build(name, maker)
        ok = ok and open_edges == 0 and volume > 0
    tools()
    sys.exit(0 if ok else 1)
