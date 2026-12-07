"""A field chunk given a name USD can't use says so, instead of raising.

Noise Field, Proximity Field and Height Field write a primvar named by their Primvar param.
A name with a space or a slash ("my field", "/fields/a") made USD refuse the attribute, and
the error came out of the cook: a script's set() raised, and in a UI the typed name broke the
chunk with no word of why.
"""
from __future__ import annotations

import pytest
from pxr import UsdGeom

from usd_chunks import Scene

_CHUNKS = {
    "noise_field": {},
    "proximity_field": {"source_prims": "/src"},
    "height_field": {},
}


def _ground(scene):
    grid = scene.create.mesh(prim_path="/g", mesh_type="grid", dimx1=8, dimy1=8, width1=8.0, height2=8.0)
    return scene.create.mesh(grid, prim_path="/src", mesh_type="sphere", radius1=1.0)


@pytest.mark.parametrize("module", sorted(_CHUNKS))
@pytest.mark.parametrize("bad", ["my field", "/fields/a", "1st"])
def test_a_name_usd_cannot_use_is_reported(module, bad):
    with Scene.new() as scene:
        node = getattr(scene.create, module)(_ground(scene), prim_path="/g", primvar="field", **_CHUNKS[module])
        assert UsdGeom.PrimvarsAPI(scene.get_stage().GetPrimAtPath("/g")).HasPrimvar("field")
        scene.set(node, primvar=bad)
        assert "not a primvar name" in node.get_param("readout").value
        scene.set(node, primvar="field2")
        assert UsdGeom.PrimvarsAPI(scene.get_stage().GetPrimAtPath("/g")).HasPrimvar("field2")
