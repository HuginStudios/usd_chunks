"""A float param holds the value its file keeps, so a network cooks the same after a reopen.

A float param is saved as a 32-bit `float`, but held and cooked as a Python (64-bit) float.
A value like 0.47, typed in a script, picked by a preset or dragged on a slider, cooked with
0.47 and came back from the file as 0.4699999988. Noise moved by that much, and a chunk
that steps the ground into cliffs, or a scatter that places by spacing, turned the
difference into land and instances that visibly moved after saving and opening again. A
value read back is now the shortest decimal that is the same 32-bit float: 0.47 again.
"""
from __future__ import annotations

import numpy as np
import pytest
from pxr import UsdGeom

from usd_chunks import Scene


def _field(stage):
    return np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/g")).GetPrimvar("field").Get(), np.float64)


def test_a_float_param_reads_what_its_file_keeps(tmp_path):
    path = tmp_path / "net.usda"
    with Scene.new(path=str(path)) as scene:
        grid = scene.create.mesh(prim_path="/g", mesh_type="grid", dimx1=80, dimy1=80, width1=40.0, height2=40.0)
        noise = scene.create.noise_field(grid, prim_path="/g", primvar="field", size=4.7, softness=0.47,
                                         threshold=0.53)
        held = {name: noise.get_param(name).value for name in ("size", "softness", "threshold")}
        made = _field(scene.get_stage())
        scene.save()

    with Scene.open(str(path)) as scene:
        noise = next(c for c in scene.get_chunks() if c.get_config().module == "noise_field")
        back = {name: noise.get_param(name).value for name in held}
        assert back == held, "the values read back are the values the chunk cooked with"
        assert np.array_equal(_field(scene.get_stage()), made), "the field reopens as it was made"


@pytest.mark.parametrize("value", [0.47, 4.7, 0.125, 0.333, 12.345, -3.3, 1e-7, 2.0])
def test_a_value_read_back_from_its_file_is_the_one_typed(value):
    # What a float attribute gives back: the nearest 32-bit float, 0.4699999988 for 0.47.
    saved = float(np.float32(value))
    with Scene.new() as scene:
        noise = scene.create.noise_field(prim_path="/g", primvar="field")
        noise.get_param("softness").value = saved
        assert noise.get_param("softness").value == value


@pytest.mark.parametrize("value", [0.1, 0.4723456789, 1.0 / 3.0])
def test_a_value_worked_out_at_full_precision_is_kept(value):
    with Scene.new() as scene:
        noise = scene.create.noise_field(prim_path="/g", primvar="field")
        noise.get_param("softness").value = value
        assert noise.get_param("softness").value == value


def test_an_int_is_left_as_it_is():
    with Scene.new() as scene:
        noise = scene.create.noise_field(prim_path="/g", primvar="field", seed=16777217)
        assert noise.get_param("seed").value == 16777217
