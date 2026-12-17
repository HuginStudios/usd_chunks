"""Select reports a pick that comes out empty, in the readout and the log, with where the mesh is."""

from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from usd_chunks.chunk_script import Scene


@pytest.fixture
def scene():
    s = Scene(Usd.Stage.CreateInMemory(), "pytest")
    yield s
    s.close()


def test_a_sphere_that_catches_no_points_says_the_group_is_empty(scene, caplog):
    """The boulder: a Sphere pick centred inside the rock caught no points, and only the Move Points below said
    so ('lump0' has no points). The Select says it now, with the mesh's extent to aim at."""
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    select = scene.add("select_elements", cube, prim_path="/cube", group="lump0", element="Points", method="Sphere",
                       cx=0.0, cy=0.5, cz=0.0, sphere_radius=0.2, show=False)
    readout = select.get_param("readout").value
    assert readout == ("'lump0' is empty: nothing is within Radius of the centre; the mesh's points span x, y, z "
                       "(-0.5..0.5, 0..1, -0.5..0.5) in its own space")
    assert "the group 'lump0' on /cube is empty" in caplog.text
    subset = UsdGeom.Subset(scene.get_stage().GetPrimAtPath("/cube/lump0"))
    assert subset and list(subset.GetIndicesAttr().Get() or []) == []  # still written, for the chunks below


def test_a_pick_that_finds_something_says_how_much(scene, caplog):
    cube = scene.add("mesh", mesh_type="cube", prim_path="/cube")
    select = scene.add("select_elements", cube, prim_path="/cube", group="lump", element="Points", method="Sphere",
                       cx=0.5, cy=1.0, cz=0.5, sphere_radius=0.2, show=False)
    assert select.get_param("readout").value == "'lump': 1 point"
    assert "is empty" not in caplog.text
