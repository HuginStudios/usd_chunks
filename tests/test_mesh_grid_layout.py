"""A Mesh grid's layout: points row by row, faces cell by cell, st at each corner.

The grid is built with numpy rather than a Python loop per point (a 700 x 700 terrain grid
took over 2 s); these pin down the layout the loop made, so terrain chunks that index the
grid's points keep reading the same points.
"""
from __future__ import annotations

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from usd_chunks import Scene


def _grid(up, **params):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, up)
    with Scene(stage) as scene:
        scene.set_output(scene.create.mesh(prim_path="/g", mesh_type="grid", **params))
        mesh = UsdGeom.Mesh(scene.get_stage().GetPrimAtPath("/g"))
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
        return (np.asarray(mesh.GetPointsAttr().Get()), list(mesh.GetFaceVertexIndicesAttr().Get()),
                list(mesh.GetFaceVertexCountsAttr().Get()), np.asarray(st.Get()), st.GetInterpolation())


def test_quads_run_row_by_row_centred_on_the_origin() -> None:
    points, ids, counts, st, interp = _grid("Z", dimx1=3, dimy1=2, width1=2.0, height2=1.0)
    assert np.allclose(points, [(-1, -0.5, 0), (0, -0.5, 0), (1, -0.5, 0),
                                (-1, 0.5, 0), (0, 0.5, 0), (1, 0.5, 0)])
    assert ids == [0, 1, 4, 3, 1, 2, 5, 4]
    assert counts == [4, 4]
    # st: each face corner's place in the grid's own plane, before it is centred.
    assert interp == UsdGeom.Tokens.faceVarying
    assert np.allclose(st, [(0, 0), (1, 0), (1, 1), (0, 1), (1, 0), (2, 0), (2, 1), (1, 1)])


def test_triangles_split_each_cell_along_the_same_diagonal() -> None:
    _, ids, counts, st, _ = _grid("Z", dimx1=3, dimy1=2, width1=2.0, height2=1.0, topo="tris")
    assert ids == [0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4]
    assert counts == [3] * 4
    assert len(st) == 12


@pytest.mark.parametrize("up", ["Y", "Z"])
def test_a_grid_lies_flat_and_faces_up_on_either_up_axis(up) -> None:
    points, ids, _, _, _ = _grid(up, dimx1=4, dimy1=5, width1=6.0, height2=8.0)
    axis = 1 if up == "Y" else 2
    assert np.allclose(points[:, axis], 0.0)
    a, b, c = points[ids[0]], points[ids[1]], points[ids[2]]
    assert np.cross(b - a, c - a)[axis] > 0.0
    lateral = [i for i in range(3) if i != axis]
    assert np.allclose(points[:, lateral].min(axis=0), -points[:, lateral].max(axis=0))
