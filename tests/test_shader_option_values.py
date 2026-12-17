"""A shader menu on an int, float or vector input authors the value its option stands for.

MaterialX gives such inputs named options (place2d's int operationorder: SRT, TRS; luminance's
color3 lumacoeffs: acescg, rec709...) with an enumvalue each. The menu kept only the names:
picking TRS authored the string "TRS" on an int input, which failed in silence, so the pick
changed nothing. And the default, a value (0), named no option, so every such node logged
"operationorder: '0' is not one of ['SRT', 'TRS']" when created.

These build ShaderProps by hand, so they run without a MaterialX-enabled USD. The cook itself is
checked in test_mtlx_shader.py, where there is one.
"""
from __future__ import annotations

import logging

import pytest

from usd_chunks import shader_defs
from usd_chunks.shader_defs import ShaderProp

ORDER = ShaderProp(name="operationorder", sdf_type="int", default=0, options=("SRT", "TRS"),
                   option_values=("0", "1"))
LUMA = ShaderProp(name="lumacoeffs", sdf_type="color3f", default=(0.2722287, 0.6740818, 0.0536895),
                  options=("acescg", "rec709", "rec2020", "rec2100"),
                  option_values=("0.2722287, 0.6740818, 0.0536895", "0.2126, 0.7152, 0.0722",
                                 "0.2627, 0.6780, 0.0593", "0.2627, 0.6780, 0.0593"))
#: an int enum with no enumvalues: MaterialX takes the option's index
TYPE = ShaderProp(name="type", sdf_type="int", default=2, options=("standard", "radial", "circular", "box"))
FILTER = ShaderProp(name="filtertype", sdf_type="string", default="linear", options=("closest", "linear", "cubic"))


def test_an_option_stands_for_its_value():
    assert shader_defs.option_value(ORDER, "TRS") == 1
    assert shader_defs.option_value(LUMA, "rec709") == pytest.approx((0.2126, 0.7152, 0.0722))
    assert shader_defs.option_value(TYPE, "circular") == 2
    assert shader_defs.option_value(FILTER, "cubic") == "cubic", "a string input takes the name"
    assert shader_defs.option_value(ORDER, "XYZ") is None, "no option: nothing to author"


def test_the_default_value_names_its_option():
    assert shader_defs.option_name(ORDER, 0) == "SRT"
    assert shader_defs.option_name(LUMA, (0.2722287, 0.6740818, 0.0536895)) == "acescg"
    assert shader_defs.option_name(LUMA, (0.2627, 0.6780, 0.0593)) == "rec2020", "the first of two alike"
    assert shader_defs.option_name(TYPE, 2) == "circular"
    assert shader_defs.option_name(ORDER, 7) is None


@pytest.mark.parametrize(("prop", "first"), [(ORDER, "SRT"), (LUMA, "acescg"), (TYPE, "circular"), (FILTER, "linear")])
def test_the_menu_starts_at_the_default_without_a_warning(prop, first, caplog):
    with caplog.at_level(logging.WARNING, logger="usd_chunks"):
        menu = shader_defs.param_for_prop(prop)

    assert menu.value == first
    assert "is not one of" not in caplog.text
