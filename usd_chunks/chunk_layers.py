"""Sdf layer surgery, free of any usd_chunks import.

A leaf module on purpose: chunk_notice runs this after every cook, and chunk_utils reaches
usd_chunks.chunk_registry, so keeping these functions there forced an import inside a
function to dodge the cycle.
"""

from __future__ import annotations

import posixpath

from pxr import Sdf

#: What a cook sublayer's file name adds to the stem of the layer it belongs to:
#: layout.usda -> layout.cook.usda.
COOK_SUFFIX = ".cook"


def define_ancestors(layer: Sdf.Layer, defined_elsewhere=None) -> int:
    """Make every ancestor of a prim this layer defines a `def` in this layer too.

    UsdStage.DefinePrim writes `def` only for ancestors not yet defined anywhere, so the
    first chunk to cook owns `def "World"` and every later one holds a mere `over`. Mute the
    first -- a Switch or a Stage Expression Switch gating it off -- and /World is defined by
    nobody: the camera and every light under it silently leave the scene. A chunk's layer
    has to stand on its own. Only ancestors of a `def` are touched, so an `over` that just
    overrides someone else's prim stays one.

    `defined_elsewhere(path)` is the caller's veto: return True for an ancestor that is
    fine as it is and must keep the specifier USD gave it. The gate that needs this asks
    the composed stage whether the ancestor is still defined at all, so a scope another
    live chunk or a referenced asset defines is never claimed -- only the ones muting has
    just orphaned. Without the callback everything is promoted.

    Args:
        layer (Sdf.Layer): The layer to fix up -- the chunk's own
        defined_elsewhere (callable | None): path -> bool, True to leave it alone

    Returns:
        int: how many specs were changed
    """
    changed = []

    def walk(spec, overs):
        if spec.specifier == Sdf.SpecifierDef:
            changed.extend(overs)
            overs = []
        elif spec.specifier == Sdf.SpecifierOver:
            overs = overs + [spec]
        else:
            overs = []  # a class is its own root; nothing above it is being defined
        for child in spec.nameChildren:
            walk(child, overs)
        for vset in spec.variantSets:
            for variant in vset.variants:
                for child in variant.primSpec.nameChildren:
                    walk(child, overs)

    for root in layer.rootPrims:
        walk(root, [])
    todo = {
        s.path: s for s in changed
        if s.specifier == Sdf.SpecifierOver
        and not (defined_elsewhere is not None and defined_elsewhere(s.path))
    }
    if todo:
        with Sdf.ChangeBlock():
            for spec in todo.values():
                spec.specifier = Sdf.SpecifierDef
    return len(todo)


def settle_ancestors(layer: Sdf.Layer, defined_elsewhere) -> int:
    """Give each untyped prim above one this layer defines the specifier a Define gives it now.

    A cook's DefinePrim writes `def` for a parent nothing defines yet and only an `over` for
    one something does, so the same cook writes `def "World"` or `over "World"` by what else
    was there. A layer put back where other things are defined -- a cook read back from the
    cook cache -- carries the answer from where it was made: an `over` where nothing defines
    /World now leaves every prim under it undefined, and a `def` where something does is not
    what a cook writes there. Each such parent becomes `def` where defined_elsewhere(path)
    says nothing else defines it, and `over` where something does.

    Only untyped prims are settled, and only those with a `def` under them: a typed prim is
    the cook's own and is not walked into, an `over` with no `def` under it is an override,
    and a class is left as it is, with what is under it.

    Args:
        layer (Sdf.Layer): The layer to settle -- read back, before it reaches a stage
        defined_elsewhere (callable): path -> bool, True when something but layer defines
            the prim at path. Asked with variant selections stripped.

    Returns:
        int: how many specs were changed
    """
    parents: list = []

    def defines_under(spec) -> bool:
        """Whether a `def` is under spec; the untyped prims above one go in parents.

        Kept to what an answer needs, as it runs on every read-back: a typed child is asked
        only its specifier, and only until a `def` is found; an untyped one is walked into.
        """
        found = False
        for children in _child_lists(spec):
            for child in children:
                if child.typeName:
                    found = found or child.specifier == Sdf.SpecifierDef
                    continue
                specifier = child.specifier
                if specifier == Sdf.SpecifierClass:
                    continue
                if defines_under(child):
                    parents.append(child)
                    found = True
                else:
                    found = found or specifier == Sdf.SpecifierDef
        return found

    for root in layer.rootPrims:
        if not root.typeName and root.specifier != Sdf.SpecifierClass and defines_under(root):
            parents.append(root)
    # Asked before anything changes: defined_elsewhere may read a stage.
    wanted = {
        spec.path: Sdf.SpecifierOver if defined_elsewhere(spec.path.StripAllVariantSelections())
        else Sdf.SpecifierDef
        for spec in parents
    }
    todo = [spec for spec in parents if spec.specifier != wanted[spec.path]]
    if todo:
        with Sdf.ChangeBlock():
            for spec in todo:
                spec.specifier = wanted[spec.path]
    return len(todo)


def _child_lists(spec):
    """spec's prim children, and those of each of its variants; the proxies opened only when
    there is something in them, which costs a fraction of walking an empty one."""
    if spec.nameChildren:
        yield spec.nameChildren
    if spec.variantSets:
        for vset in spec.variantSets:
            for variant in vset.variants:
                yield variant.primSpec.nameChildren


def define_parents(layer: Sdf.Layer, paths) -> int:
    """Make `def` each untyped `over` at paths that has a `def` under it.

    define_ancestors for the few parents a caller has already picked, without walking the
    layer: a cook's first `def` under a parent is found in a step or two. An `over` with no
    `def` under it overrides someone else's prims and stays one; so does a typed prim, and
    what is under a class.

    Args:
        layer (Sdf.Layer): The layer to change -- a chunk's own
        paths (iterable of Sdf.Path): The parents to make `def`

    Returns:
        int: how many specs were changed
    """
    todo = [spec for path in paths
            if (spec := layer.GetPrimAtPath(path)) is not None and not spec.typeName
            and spec.specifier == Sdf.SpecifierOver and _defines_under(spec)]
    if todo:
        with Sdf.ChangeBlock():
            for spec in todo:
                spec.specifier = Sdf.SpecifierDef
    return len(todo)


def _defines_under(spec) -> bool:
    """Whether a `def` is anywhere under spec, its variants too; it stops at the first."""
    todo = [spec]
    while todo:
        for children in _child_lists(todo.pop()):
            for child in children:
                specifier = child.specifier
                if specifier == Sdf.SpecifierDef:
                    return True
                if specifier != Sdf.SpecifierClass:
                    todo.append(child)
    return False


def broken_property_specs(layer: Sdf.Layer) -> list[Sdf.Path]:
    """Property paths this layer lists but holds no usable spec for.

    A spec whose type never got set is invisible to GetObjectAtPath while Traverse still
    walks it, and UsdUtils.FlattenLayerStack refuses the whole layer stack over one of them
    ("Unknown spec type SdfSpecTypeUnknown at ..."). Since flattening is how a scene is
    saved, one stub anywhere costs the user everything they have done since the last save.

    What creates one is not yet known -- see drop_broken_property_specs.

    Args:
        layer: The layer to scan.

    Returns:
        The stub property paths.
    """
    found: list[Sdf.Path] = []
    layer.Traverse(Sdf.Path("/"), lambda path: found.append(path))
    return [p for p in found if p.IsPropertyPath() and layer.GetObjectAtPath(p) is None]


def drop_broken_property_specs(layers, logger=None) -> list[str]:
    """Remove every unusable property stub from layers, and say what was removed.

    Deliberately loud rather than quiet: this is a rescue, not a repair. What creates these
    stubs is not yet known, so the logged layer and path are there to help find it.
    Dropping the stub is safe because it holds nothing: no value, no type, no connection.

    Args:
        layers: The layers to clean.
        logger: Where to report each removal; None reports nothing.

    Returns:
        "<layer>: <path>" for each stub removed.
    """
    removed = []
    for layer in layers:
        for path in broken_property_specs(layer):
            prim_spec = layer.GetPrimAtPath(path.GetPrimPath())
            if prim_spec is not None and path.name in prim_spec.properties:
                del prim_spec.properties[path.name]
            removed.append(f"{layer.GetDisplayName() or layer.identifier}: {path}")
    if removed and logger is not None:
        logger.warning(
            "Dropped %d unusable property spec(s) before flattening -- please report these, "
            "they are a bug we have not reproduced yet: %s",
            len(removed), "; ".join(removed),
        )
    return removed


def cook_sublayer_name(home: Sdf.Layer) -> str:
    """The file name of home's cook sublayer: layout.usda -> layout.cook.usda.

    Args:
        home: A file-backed layer that defines chunks.

    Returns:
        The bare file name, to be found beside home.
    """
    stem, ext = posixpath.splitext(posixpath.basename((home.realPath or home.identifier).replace("\\", "/")))
    return f"{stem}{COOK_SUFFIX}{ext}"


def find_cook_sublayer(home: Sdf.Layer) -> Sdf.Layer | None:
    """home's cook sublayer, when home lists one: the layer its chunks' cooks land in.

    The link is part of what a layer publishes -- written while its owner can still edit
    it -- so a locked file still has its procedurals cook into the right place: the cook
    fills the cook layer in memory and never needs to write either file. Listed but not on
    disk yet (a publish that never baked) opens nothing and is treated as not listed.

    Args:
        home: A file-backed layer that defines chunks.

    Returns:
        The cook layer, or None when home lists none or it does not open.
    """
    name = cook_sublayer_name(home)
    for path in home.subLayerPaths:
        if posixpath.basename(path.replace("\\", "/")) == name:
            return Sdf.Layer.FindOrOpenRelativeToLayer(home, path)
    return None


def defined_paths(layer: Sdf.Layer) -> frozenset:
    """Every prim path layer holds a `def` at."""
    paths = []

    def visit(spec):
        if spec.specifier == Sdf.SpecifierDef:
            paths.append(spec.path)
        for child in spec.nameChildren:
            visit(child)

    for root in layer.rootPrims:
        visit(root)
    return frozenset(paths)


def add_cook_sublayer(home: Sdf.Layer) -> Sdf.Layer:
    """Give home a cook sublayer: an empty X.cook file beside it, listed as home's strongest
    sublayer -- so home's own opinions beat its cook, and its cook beats everything weaker.

    An edit to home, so for its owner to make (a publish, or authoring chunks into it) --
    never done on open. Saving home is left to the caller.

    Args:
        home: A file-backed layer that defines chunks.

    Returns:
        The cook layer.
    """
    if (cook := find_cook_sublayer(home)) is not None:
        return cook
    name = cook_sublayer_name(home)
    path = posixpath.join(posixpath.dirname(home.realPath.replace("\\", "/")), name)
    cook = Sdf.Layer.FindOrOpen(path) or Sdf.Layer.CreateNew(path)
    cook.customLayerData = {**cook.customLayerData, "usdchunks:derived": True}
    cook.Save()
    home.subLayerPaths.insert(0, f"./{name}")
    return cook
