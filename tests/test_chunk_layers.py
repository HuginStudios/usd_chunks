"""usd_chunks.chunk_layers -- Sdf layer surgery, free of any usd_chunks import.

define_ancestors repairs the ancestors muting has orphaned (its caller is the gate in
chunk_stage, which knows what is still defined); drop_broken_property_specs is the rescue
that keeps one unusable spec from making Save Scene refuse the whole layer stack.
"""

from __future__ import annotations

from pxr import Sdf, Usd

from usd_chunks import chunk_layers


def _stage_with_two_layers():
    stage = Usd.Stage.CreateInMemory()
    first, second = Sdf.Layer.CreateAnonymous("first"), Sdf.Layer.CreateAnonymous("second")
    stage.GetRootLayer().subLayerPaths[:] = [second.identifier, first.identifier]
    return stage, first, second


def test_a_later_chunk_defines_the_parents_the_first_one_created() -> None:
    stage, first, second = _stage_with_two_layers()
    with Usd.EditContext(stage, first):
        stage.DefinePrim("/World/lights/sun", "DistantLight")
    with Usd.EditContext(stage, second):
        stage.DefinePrim("/World/lights/lamp", "SphereLight")
    assert second.GetPrimAtPath("/World").specifier == Sdf.SpecifierOver, "USD's own behaviour"

    assert chunk_layers.define_ancestors(second) == 2

    stage.MuteLayer(first.identifier)
    assert stage.GetPrimAtPath("/World/lights/lamp").IsDefined()


def test_a_plain_override_stays_an_override() -> None:
    """An over with nothing defined beneath it overrides someone else's prim; making it a
    def would conjure an empty prim wherever that prim is missing."""
    stage, first, second = _stage_with_two_layers()
    with Usd.EditContext(stage, second):
        stage.OverridePrim("/Kitchen_set/Props/Cup")

    assert chunk_layers.define_ancestors(second) == 0
    assert not stage.GetPrimAtPath("/Kitchen_set").IsDefined()


def test_a_prim_defined_inside_a_variant_defines_the_ancestors_outside_it() -> None:
    stage, first, second = _stage_with_two_layers()
    with Usd.EditContext(stage, first):
        stage.DefinePrim("/World/shots")
    with Usd.EditContext(stage, second):
        shots = stage.OverridePrim("/World/shots")
        vset = shots.GetVariantSets().AddVariantSet("shot")
        vset.AddVariant("sh010")
        vset.SetVariantSelection("sh010")
        with vset.GetVariantEditContext():
            stage.DefinePrim("/World/shots/cam", "Camera")

    chunk_layers.define_ancestors(second)

    stage.MuteLayer(first.identifier)
    assert stage.GetPrimAtPath("/World/shots/cam").IsDefined()


# ---------------------------------------------------------------------------
# settling a layer read back (the cook cache)
# ---------------------------------------------------------------------------

def _specifiers(layer: Sdf.Layer, *paths: str) -> list:
    return [layer.GetPrimAtPath(path).specifier for path in paths]


def test_settled_parents_are_what_a_define_writes_where_the_layer_is_put_back() -> None:
    """Made where another layer defines /World as an Xform, put back with nothing there."""
    stage, first, second = _stage_with_two_layers()
    with Usd.EditContext(stage, first):
        stage.DefinePrim("/World", "Xform")
    with Usd.EditContext(stage, second):
        stage.DefinePrim("/World/rocks/a", "Mesh")
    kept = Sdf.Layer.CreateAnonymous()
    kept.TransferContent(second)
    assert _specifiers(kept, "/World", "/World/rocks") == [Sdf.SpecifierOver, Sdf.SpecifierDef]

    assert chunk_layers.settle_ancestors(kept, lambda path: False) == 1
    assert _specifiers(kept, "/World", "/World/rocks") == [Sdf.SpecifierDef, Sdf.SpecifierDef]

    # Put back beside first again: what DefinePrim wrote there, and /World stays first's Xform.
    def defined_by_first(path):
        spec = first.GetPrimAtPath(path)
        return spec is not None and spec.specifier == Sdf.SpecifierDef

    assert chunk_layers.settle_ancestors(kept, defined_by_first) == 1
    assert _specifiers(kept, "/World", "/World/rocks") == _specifiers(second, "/World", "/World/rocks")


def test_settling_leaves_overrides_classes_and_typed_prims_as_they_are() -> None:
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString("""#usda 1.0
over "Kitchen"
{
    over "Cup" (
        active = false
    )
    {
    }
}

class "_base"
{
    def "part"
    {
    }
}

def Xform "Set"
{
    over "geo"
    {
        def Mesh "m"
        {
        }
    }
}

over "World"
{
    variantSet "shot" = {
        "sh010" {
            over "cams"
            {
                def Camera "cam"
                {
                }
            }
        }
    }
}
""")

    assert chunk_layers.settle_ancestors(layer, lambda path: False) == 2

    assert _specifiers(layer, "/Kitchen", "/Kitchen/Cup", "/_base", "/Set/geo") == [
        Sdf.SpecifierOver, Sdf.SpecifierOver, Sdf.SpecifierClass, Sdf.SpecifierOver]
    assert _specifiers(layer, "/World", "/World{shot=sh010}cams") == [Sdf.SpecifierDef, Sdf.SpecifierDef]


def test_only_the_parents_asked_for_with_a_def_under_them_are_defined() -> None:
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString("""#usda 1.0
over "World"
{
    over "rocks"
    {
        def Sphere "b"
        {
        }
    }

    over "moved"
    {
        over "a"
        {
            double3 xformOp:translate = (1, 0, 0)
        }
    }

    over Xform "typed"
    {
        def Mesh "m"
        {
        }
    }

    over "classes"
    {
        class "_base"
        {
            def "part"
            {
            }
        }
    }
}

over "Other"
{
    def Cube "c"
    {
    }
}
""")
    asked = ["/World", "/World/moved", "/World/typed", "/World/classes", "/World/missing"]

    assert chunk_layers.define_parents(layer, map(Sdf.Path, asked)) == 1

    assert _specifiers(layer, "/World", "/World/rocks", "/World/moved", "/World/typed", "/World/classes",
                       "/Other") == [Sdf.SpecifierDef] + [Sdf.SpecifierOver] * 5


# ---------------------------------------------------------------------------
# the flatten rescue
# ---------------------------------------------------------------------------

def test_a_healthy_layer_has_nothing_to_drop() -> None:
    """The scan runs on every Save Scene, so it must not touch a well-formed layer."""
    stage, first, _ = _stage_with_two_layers()
    with Usd.EditContext(stage, first):
        prim = stage.DefinePrim("/chunks/Light", "Chunk")
        prim.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float, custom=False).Set(10.0)
        prim.CreateAttribute("inputs:chunk", Sdf.ValueTypeNames.Token, custom=False).SetConnections(
            [Sdf.Path("/chunks/Other.outputs:chunk")]
        )

    assert chunk_layers.broken_property_specs(first) == []
    assert chunk_layers.drop_broken_property_specs([first]) == []
    assert first.GetAttributeAtPath("/chunks/Light.inputs:intensity").default == 10.0
