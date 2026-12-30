r"""The client-facing chunk API: the concrete chunk, group and param classes.

These classes can be used by themselves, but they also describe common UI information,
which makes them easy to implement in any UI framework.

As all chunk classes use chunk_core.AttributesMetaclass, they are all attrs classes
(dataclasses). Creating a new param class only takes declaring the class and inheriting
from [ChunkParamBase][usd_chunks.chunk_core.ChunkParamBase] or a related base class. The
class is wrapped in attrs.define() behind the scenes, so it gets some methods for free,
most notably \_\_init\_\_(), built from all the fields of the class, inherited ones
included. For this reason, any attribute of a chunk class should be declared with
attrs.field().

A class inheriting from [ChunkParamBase][usd_chunks.chunk_core.ChunkParamBase] needs to
implement [get_type][usd_chunks.chunk_core.ChunkParamBase.get_type], and
[evaluate_type][usd_chunks.chunk_core.ChunkParamBase.evaluate_type] too if the type can
change at runtime. That is what maps a param to a widget in whatever UI framework is
used.

!!! example

    ``` py
    class CustomStrParam(ChunkParamBase[str]):
        some_attrib: str = attrs.field(default="hello")

        @classmethod
        def get_type(cls) -> ChunkFlags.ParamType:
            return ChunkFlags.ParamType.LINEEDIT
    ```

In a chunk module, chunk.Chunk() is the top-level container that every param and group
is added to. A chunk with a button is as simple as:

!!! example
    ``` py
    from usd_chunks import chunk


    def main():
        my_chunk = chunk.Chunk("my_chunk")
        button = chunk.Button("my_button")

        my_chunk.add_param(button)
        return my_chunk
    ```

See [example](../example.md) for a more extensive example.
"""
from __future__ import annotations

import itertools
import logging
import re
import threading

from attr import Attribute as Attribute
from attrs import field, validators

from enum import IntFlag, Enum
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, TYPE_CHECKING, cast, TypeGuard, overload
from typing_extensions import override

from pxr import Gf, Usd, Sdf

# Keep the ChunkNoticeAlias import as clients may use usd_chunks.chunk.ChunkNoticeAlias, without having to import chunk_notice
from usd_chunks.chunk_notice import ChunkNoticeAlias  # noqa: F401
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_core import (
    ChunkBase,
    Checkbox,
    ChunkConfig as _cfg,
    GizmoBase as _gizmo,
    check_gizmo_sugar as _check_gizmo_sugar,
    GIZMO_TRANSFORM_TYPE as _GIZMO_TRANSFORM,
    ChunkParamBase,
    ChunkGroupBase,
    ChunkVectorBase,
    ChunkUsdAttributeSupport,
    ChunkCommon,
    ChunkListGroupBase,
    Predicate,
    ValueT,
    is_inst,
    preview_cook as preview_cook,
    key_source as key_source,
)

from usd_chunks.chunk_registry import ChunkDependencyManager, ChunkRegistry, ChunkLayerManager
from usd_chunks.chunk_registry import installed_version, split_requirement
from usd_chunks import asset_paths, chunk_cook, chunk_utils
from usd_chunks.chunk_attributes import AttributeMetadata, CopyMode, SendMode
from usd_chunks import chunk_core as _chunk_core
from usd_chunks import key_bake as _key_bake

if TYPE_CHECKING:
    from attr import Attribute

    from usd_chunks.chunk_scene import SceneSender

logger = logging.getLogger(__name__)


###########
# CONFIGS #
###########


class DefaultConfig(_cfg):
    """This class is used as a default config.

    To use, in the chunk module, add an additional function besides main():

    ``` py
    def config():
        return chunk.DefaultConfig(
            load=True, load_for_plugin="chunk_usdview"
        )
    ```
    """

    pass


class Gizmo(_gizmo):
    """A viewport handle driven by this chunk's params.

    usd_chunks records; the DCC interprets. Declaring one authors ui:gizmo:* attributes on
    the chunk prim -- what the handle is, which prim it hangs off, and which params it
    writes. Drawing, picking and dragging live in the viewport layer.

    ``` py
    def config():
        return chunk.DefaultConfig(
            gizmos=[
                chunk.Gizmo("body", type="transform", anchor="primpath_location",
                            driver={"translate": ("tx", "ty", "tz")}),
            ],
        )
    ```

    Write-back goes through params, never through the prim: a chunk like transform.py
    clears its own layer and re-authors on every cook, so a handle that wrote the prim
    directly would be clobbered by the next execute.
    """


class StandardCategory(str, Enum):
    """The menu categories the bundled chunks use; a "/" nests a category."""
    MODELLING = "Modelling"
    DYNAMICS = "Dynamics"
    TRANSFORM = "Transform"
    UTILS = "Utility"
    RIGS = "Rigs"
    USER = "User"
    EXAMPLES = "Examples"
    USD = "USD"
    PROPERTIES = USD + "/Properties"
    USD_RENDER = USD + "/Render"
    USD_LAYER = USD + "/Layer"
    CORE = "Core"
    MATERIALS = "Materials"
    MTLX = MATERIALS + "/MaterialX"


##############################################
# CONCRETE IMPLEMENTATIONS FOR CHUNK OBJECTS #
##############################################


class Chunk(ChunkBase):
    """Chunk is the top level container, holding params and groups which in turn make up the final, displayed chunk.

    `gizmo="transform"` declares a single whole-chunk manipulator -- in effect "host, run
    your native transform handle and give me the result". It absorbs the `gizmo=` groups
    below it into one handle instead of leaving three:

    ``` py
    chunk_api = chunk.Chunk("Transform", gizmo="transform")
    ```
    """

    # Override defaults
    flags: IntFlag = field(
        default=ChunkFlags.GroupFlags.COLLAPSABLE | ChunkFlags.GroupFlags.LABELED | ChunkFlags.GroupFlags.FRAMED
    )
    gizmo: str | None = field(default=None)

    @override
    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if self.gizmo is not None and self.gizmo != _GIZMO_TRANSFORM:
            raise ValueError(
                f"Chunk {self.name!r}: only gizmo={_GIZMO_TRANSFORM!r} can be declared on a chunk. "
                f"Put {self.gizmo!r} on the param or group it drives."
            )


class Group(ChunkGroupBase):
    """A container holding child params and groups.

    A group can carry a `gizmo=` type, which is usually the lightest way to declare a
    handle: the group already *is* the params the handle drives, so nothing needs listing.

    ``` py
    grp = chunk.Group("translate_grp", "Translate", gizmo="translate")
    ```
    """

    # Override defaults
    flags: IntFlag = field(default=ChunkFlags.GroupFlags.LABELED | ChunkFlags.GroupFlags.FRAMED)
    gizmo: str | None = field(default=None)

    @override
    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if self.gizmo is not None:
            _check_gizmo_sugar(self.name, self.gizmo, scalar=False)


class ListGroup(ChunkListGroupBase):
    """A container of params and groups whose size can change.

    Params added with add_param are duplicated `size` times.
    """

    # Override defaults
    flags: IntFlag = field(
        default=ChunkFlags.GroupFlags.LABELED | ChunkFlags.GroupFlags.FRAMED | ChunkFlags.GroupFlags.LIST
    )


class Vector(ChunkVectorBase):
    """A group holding a fixed number of params, one per component."""

    # Override defaults
    flags: IntFlag = field(default=ChunkFlags.GroupFlags.LABELED | ChunkFlags.GroupFlags.FRAMED)
    gizmo: str | None = field(default=None)

    @override
    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if not self.name:
            # Its values are the attribute inputs:<name>: with none, a value set on it can't be
            # written (USD refuses "inputs:"), and a Checkbox one is dropped on save.
            logger.warning(
                "A Vector (%s) was made with no name, so its values can't be saved or wired: "
                "give it one, chunk.Vector(\"name\", ...).", "/".join(map(str, self.suffixes or ())) or "no suffixes",
            )
        if self.gizmo is not None:
            _check_gizmo_sugar(self.name, self.gizmo, scalar=False)


def _apply_usd_hard_limits(param, attr) -> None:
    """Copy an attribute's hard min/max limits onto a numeric param, if it has them."""
    try:
        limits = attr.GetLimits()  # type: ignore
    except Exception:
        limits = None
    if limits and (hard := limits.get("hard")):
        if hasattr(param, "min_value"):
            param.min_value = hard.get("minimum", None)  # type: ignore
        if hasattr(param, "max_value"):
            param.max_value = hard.get("maximum", None)  # type: ignore


# Made once: an enum's | is slow, and get_type is asked of every param on every cook.
_SLIDER_TYPES = ChunkFlags.ParamType.INT_SLIDER | ChunkFlags.ParamType.FLOAT_SLIDER
_SPINBOX_TYPES = ChunkFlags.ParamType.INT_SPINBOX | ChunkFlags.ParamType.FLOAT_SPINBOX


class Slider(ChunkParamBase[int | float]):
    """A slider param holding a float or int value.

    Attributes:
        min_value: A minimum value which the value should not go below
        max_value: A maximum value which the value should not exceed
        is_int: Set whether this parameter should be an integer
    """

    min_value: float | int | None = field(default=None)
    max_value: float | int | None = field(default=None)
    is_int: bool = field(default=False)
    flags: IntFlag = field(default=ChunkFlags.ParamFlags.LABELED)
    gizmo: str | None = field(default=None)

    @override
    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if self.gizmo is not None:
            _check_gizmo_sugar(self.name, self.gizmo, scalar=True)

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return _SLIDER_TYPES

    @override
    def evaluate_type(self) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.INT_SLIDER if self.is_int else ChunkFlags.ParamType.FLOAT_SLIDER

    @classmethod
    @override
    def from_usd_attr(cls, attr: Usd.Attribute, *args, **kwargs) -> ChunkUsdAttributeSupport:
        param = super().from_usd_attr(attr, *args, **kwargs)
        _apply_usd_hard_limits(param, attr)
        return param


class Spinbox(ChunkParamBase[float | int]):
    """A spinbox param holding a float or int value.

    Attributes:
        min_value: A minimum value which the value should not go below
        max_value: A maximum value which the value should not exceed
        is_int: Set whether this parameter should be an integer
    """

    min_value: float | int | None = field(default=None)
    max_value: float | int | None = field(default=None)
    is_int: bool = field(default=False)
    flags: IntFlag = field(default=ChunkFlags.ParamFlags.LABELED)

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return _SPINBOX_TYPES

    @override
    def evaluate_type(self) -> ChunkFlags.ParamType:
        if self.is_int:
            return ChunkFlags.ParamType.INT_SPINBOX
        return ChunkFlags.ParamType.FLOAT_SPINBOX

    @classmethod
    @override
    def from_usd_attr(cls, attr: Usd.Attribute, *args, **kwargs) -> ChunkUsdAttributeSupport:
        param = super().from_usd_attr(attr, *args, **kwargs)
        _apply_usd_hard_limits(param, attr)
        return param


def _same_menu_item(value: Any, items: Sequence[str]) -> str | None:
    """The item value names when case, spaces and underscores are ignored: "distant_light" and
    "Distant Light" both name "DistantLight". None when no item, or more than one, matches."""
    if not isinstance(value, str):
        return None
    key = re.sub(r"[\W_]", "", value).lower()
    found = [item for item in items if re.sub(r"[\W_]", "", str(item)).lower() == key]
    return found[0] if len(found) == 1 else None


class Menu(ChunkParamBase[str]):
    """A menu param: one choice out of menu_items.

    A value is taken as the item it names whatever its case, spaces and underscores
    ("distant_light" is "DistantLight"). An empty value (no default_value given) is the first
    item; any other value falls back to the first item, with a warning.

    Attributes:
        menu_items: A list of items to display in the menu
    """

    flags: IntFlag = field(default=ChunkFlags.ParamFlags.LABELED)

    menu_items: Sequence[str] = field(factory=list)

    #: True when menu_items is a snapshot of something that changes -- the expression
    #: variables a stage declares, say -- rather than the fixed set of legal values. A value
    #: outside the list is then kept instead of being discarded back to menu_items[0]: on
    #: load a param's value is restored before whatever rebuilds the list has run, and a
    #: saved choice would otherwise be silently replaced by the first entry.
    dynamic_items: bool = field(default=False)

    @classmethod
    @override
    def from_usd_attr(cls, attr: Usd.Attribute, *args, **kwargs):
        param = super().from_usd_attr(attr, *args, **kwargs)

        menu_items = set((param.default_value,))  # type: ignore
        if tokens := attr.GetMetadata("allowedTokens"):
            menu_items.update(tokens)

        param.menu_items = [str(x) for x in menu_items]  # type: ignore
        return param

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.STRING_MENU

    @override
    def convert_attr(self, attr: Attribute, val: Any) -> Any:
        if attr.name in ["default_value", "value"]:
            if self.menu_items and not self.dynamic_items and val is not None and val not in self.menu_items:
                if isinstance(val, str) and chunk_utils.has_expression(val):
                    # A node-graph connection (_author_connection) writes an @Node.param@
                    # expression here, resolved live at read time -- trust it even though
                    # it isn't a literal menu_items entry, rather than discarding it back
                    # to menu_items[0]. Checking get_usd_prop().GetConnections() instead
                    # doesn't work here: for a param at its untouched default, nothing has
                    # ever wired _param_attr_path yet, so get_usd_prop() always returns
                    # None right when the connection is first being authored -- the one
                    # moment this check actually needs to succeed.
                    return val
                if (match := _same_menu_item(val, self.menu_items)) is not None:
                    return match
                if val == "":
                    # Unset: a Menu declared with menu_items and no default_value (Light,
                    # Prim) starts at its first item. Only a value naming no item is worth a word.
                    return self.menu_items[0]
                logger.warning("%s: %r is not one of %s; using %r", self.name, val, list(self.menu_items),
                               self.menu_items[0])
                return self.menu_items[0]

        return super().convert_attr(attr, val)

    def get_selected_index(self):
        """The index of the current value in menu_items, 0 if it is not there."""
        try:
            return self.menu_items.index(self.value)
        except ValueError:
            return 0

    def set_items(self, items) -> None:
        """Replace menu_items with items, keeping the current value listed.

        The current value stays in the list even when items no longer has it: a saved
        choice arrives before the upstream chunk that makes it has cooked, and a view-driven
        recook mutes layers one at a time, so "not there right now" is routinely transient.
        Dropping it would lose the choice for good.

        Only assigned when something changed: menu_items is a plain field, and writing it
        re-triggers the chunk's execute() whether or not anything differs.

        Args:
            items: The new choices.
        """
        current = self.value or ""
        items = list(items)
        if current and current not in items and not chunk_utils.has_expression(current):
            items.append(current)
        if list(self.menu_items or []) != items:
            self.menu_items = items

    def refresh_items(self) -> None:
        """Ask the chunk's module for this menu's items, as the menu is about to open.

        A menu of what is on the stage -- the SkelRoots a Skel Pose can pose -- is wanted
        only when someone looks at it. A chunk opts in with a module-level function::

            def menu_items(node, param_name):
                return _skel_roots(node.get_stage()) if param_name == "primpath_location" else None

        so it need not listen to the stage to keep a list current that nobody opens, and
        need not cook to fill it either: a cook is skipped when nothing it reads changed,
        and a stage walk would be a read of everything. A frontend calls this before it
        shows the list; None from the hook leaves the items as they are.

        A Menu lofted onto a chunkgroup refreshes the inner Menu it stands for, whose items
        it mirrors (chunk_stage._mirror_menu_items).
        """
        inner = getattr(self, "_loft_inner_menu", None)
        if inner is not None:
            if (inner_menu := inner()) is not None:
                inner_menu.refresh_items()
            return
        node = self.get_chunk()
        hook = node._module_hook(MENU_ITEMS_HOOK) if node is not None else None
        if hook is None:
            return
        try:
            items = hook(node, self.name)
        except Exception:
            # A failing hook leaves the list as it was: a stale list beats an empty one.
            logger.exception("menu_items hook failed for %r on chunk %r", self.name, node.name)
            return
        if items is not None:
            self.set_items(items)


#: The module hook Menu.refresh_items calls: `menu_items(node, param_name) -> list | None`.
MENU_ITEMS_HOOK = "menu_items"


class ImageMenu(Menu):
    """A Menu whose items have pictures: a material library, a set of presets.

    Still a Menu -- the value is the picked item's name, it saves, wires and refreshes
    (menu_items hook) exactly like one, and a frontend that knows nothing about pictures
    shows a plain dropdown. Qt draws a searchable grid of tiles; Blender its own
    thumbnail picker (template_icon_view).

    Attributes:
        item_images: item -> path of a local image file. Items with no entry, or whose file
            is not there yet, show without a picture; assign a new dict to update it (the
            frontends redraw on the change), e.g. as thumbnails finish downloading.
        tile_size: The edge of a tile's picture, in pixels.
    """

    item_images: dict[str, str] = field(factory=dict)
    tile_size: int = field(default=96)


class Button(ChunkParamBase):
    """A button param.

    It stores no usable value and is used with callbacks only.
    """

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.BUTTON

    def click(self):
        """Click the button, triggering its connected callbacks."""
        self.get_attribute_sender("value").execute()


#: Numbers each prim field as it fills itself from the selection (LineEdit.selection_seed).
_SEED_ORDER = itertools.count(1)


class LineEdit(ChunkParamBase[str]):
    """An editable single-line string param.

    Set ParamFlags.PRIM_SELECTION when the param holds Usd.Prim paths.

    Attributes:
        prim_types: The schema types a prim field takes, such as ("Camera",) or
            ("DistantLight",). A new chunk fills the field from the selection only with prims
            of one of these types (or with one of these API schemas applied). Empty takes any
            prim.
    """

    flags: IntFlag = field(default=ChunkFlags.ParamFlags.LABELED)

    prim_types: Sequence[str] = field(factory=tuple)

    #: When the value came from the host's selection (`_seed_from_selection`): a number that
    #: grows with each field seeded, so ChunkModule.create can keep the selection in the field
    #: main() built first, and no other. 0 when the value did not come from the selection.
    selection_seed: int = field(
        default=0, init=False,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    @override
    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        if self.has_flag(ChunkFlags.ParamFlags.PRIM_SELECTION):
            self._seed_from_selection()

    @override
    def value_changed(self, attrname: str, old_value: Any, value: Any):
        if attrname == "flags" and ChunkFlags.ParamFlags.PRIM_SELECTION in value:
            self._seed_from_selection()

        return super().value_changed(attrname, old_value, value)

    def _seed_from_selection(self):
        """Fill the value from the host's selection, when it names a prim.

        usdview selects the pseudo-root when nothing is picked, and "/" is no prim to seed
        a param with: a Render Settings camera of "/" names no camera, and reads as a chunk
        that depends on the whole stage, cooking on every edit anywhere. Without a prim
        selected the param keeps its default.
        """
        prims = [
            p for p in self.get_scene().get_selected_prims()
            if str(p.GetPath()) != "/" and self.accepts_prim(p)
        ]
        if prims:
            self.set_prims(prims)
            self.selection_seed = next(_SEED_ORDER)

    def accepts_prim(self, prim: Usd.Prim) -> bool:
        """Whether a prim is one of the types this field takes (see prim_types).

        Args:
            prim: The prim.

        Returns:
            True when prim_types is empty, or the prim is one of those types or has one of
            those API schemas applied.
        """
        if not self.prim_types:
            return True
        for name in self.prim_types:
            schema = Usd.SchemaRegistry.GetTypeFromSchemaTypeName(name)
            if schema.isUnknown:
                continue
            if Usd.SchemaRegistry.IsAppliedAPISchema(schema) and prim.HasAPI(schema):
                return True
            if prim.IsA(schema):
                return True
        return False

    def set_prims(self, prims: Sequence[Usd.Prim]):
        """Set the value to a comma-separated list of these prims' paths.

        Args:
            prims (Sequence[Usd.Prim]): The prims to set
        """
        self.value = ",".join([str(x.GetPath()) for x in prims])

    def resolve_paths(self) -> list[str]:
        """The prim paths in the value, with globs and collection references expanded.

        Supports space/comma separation and Houdini-style glob patterns: ``*`` within one path
        component, ``**`` across any depth, ``?`` a single character. See
        chunk_utils.resolve_prim_paths.

        Returns:
            The resolved prim path strings, empty without a stage or a value.
        """
        if not (stage := self.get_stage()) or not self.value:
            return []
        return chunk_utils.resolve_prim_paths(stage, self.value)

    def get_prims(self) -> Sequence[Usd.Prim]:
        """The valid prims on the stage for the paths in the value.

        Returns:
            Sequence[Usd.Prim]: The prims
        """
        if not (stage := self.get_stage()):
            return []
        return [prm for pp in self.resolve_paths() if (prm := stage.GetPrimAtPath(pp)) and prm.IsValid()]

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.LINEEDIT

    @classmethod
    def from_usd_rel(cls, rel: Usd.Relationship, *args, **kwargs):
        """Create a param that holds a relationship's targets as paths.

        Args:
            rel: The relationship.
            *args: Passed to the param constructor.
            **kwargs: Passed to the param constructor; `name` defaults to the relationship's
                base name.

        Returns:
            The new param.
        """
        rel_name = rel.GetName()

        if (args and isinstance(args[0], str)) or kwargs.get("name"):
            param = cls(*args, **kwargs)
        else:
            kwargs["name"] = rel_name.split(":")[-1]
            param = cls(*args, **kwargs)
        try:
            if sender := param.get_attribute_sender("value"):
                param.set_usd_prop(str(rel.GetPath()), sender)
        except AttributeError:
            pass
        return param


class TextEdit(ChunkParamBase[str]):
    """An editable multi-line string param.

    Attributes:
        rows: How many lines tall the field is drawn. None: the frontend's default.
        wrap: Prose rather than code: lines wrap at the field's edge and the field uses the
            UI's own font. Off (the default) keeps a code field: one line per line, a fixed-
            width font, and a scrollbar for long ones.
    """

    flags: IntFlag = field(default=ChunkFlags.ParamFlags.LABELED)
    rows: int | None = field(default=None, metadata={"validate": False, "convert": False})
    wrap: bool = field(default=False, metadata={"validate": False, "convert": False})

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.TEXTEDIT


class FileBrowser(ChunkParamBase[str | Sdf.AssetPath]):
    r"""A string param with a button that opens a file browser.

    Attributes:
        extensions: A list of supported file extensions
        pattern: A glob pattern for filtering file names. Defaults to "\*"
        reads: The file is read, not written, so the browser opens one rather than saving
            one -- without FILE_EXISTING's check that the value names a file on disk. An
            asset path read off a prim (a Dome Light's texture) is often relative to its
            layer or left to a resolver, and refusing it would refuse a working scene.
    """

    flags: IntFlag = field(default=ChunkFlags.ParamFlags.LABELED)

    extensions: list[str] = field(factory=list)
    pattern: str = field(default="*")
    reads: bool = field(default=False)

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.FILE

    @override
    def validate_attr(self, attr: Attribute, val: Any) -> bool:
        if attr.name in ["value", "default_value"] and val:
            if self.has_flag(ChunkFlags.ParamFlags.FILE_EXISTING):
                self._validate_existing_path(attr, val)
            else:
                self._validate_path(attr, val)

        return super().validate_attr(attr, val)


class Label(ChunkParamBase[str]):
    """A read-only text param.

    Its name or label attribute is the text displayed.
    """

    # Text shown to the user, never an input: a module setting its own status line during
    # execute() must not recook everything downstream (AttributeSender.is_presentation_change).
    presentation_only = True

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.LABEL


class Separator(ChunkParamBase):
    """A param that only separates others in the UI, and holds no value."""

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.SEPARATOR


class ColorPicker(ChunkParamBase[tuple]):
    """A colour param holding an (r, g, b) tuple with values in the 0-1 range.

    A UI shows it as a colour swatch that opens a colour dialog.
    """

    flags: IntFlag = field(default=ChunkFlags.ParamFlags.LABELED)

    @override
    def convert_attr(self, attr: Attribute, val: Any) -> Any:
        # A colour read back from USD arrives as Gf.Vec3f, which the tuple validator
        # rejects -- so a ColorPicker bound to a chunk-prim Color3f attr would fail on the
        # value it had just written. Anything three-long and iterable is a colour here.
        if attr.name in ("default_value", "value") and val is not None:
            if not isinstance(val, (tuple, list, str)):
                try:
                    val = tuple(val)
                except TypeError:
                    pass

        # On through the base, which reads floats back as they were typed (0.47, not the
        # 0.4699999988 a Color3f gives back).
        return super().convert_attr(attr, val)

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.COLOR_PICKER

    @override
    def evaluate_type(self) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.COLOR_PICKER


class Matrix(ChunkParamBase[Gf.Matrix4d]):
    """A parameter holding a Gf.Matrix4d, stored in USD as a native matrix4d attribute.

    Draws nothing. A matrix is data a chunk keeps -- a camera's placement, a baked
    transform -- rather than something anyone wants to edit as sixteen numbers, so this
    exists for values that have to survive a save, not for the UI.

    Defaults to the identity, which also means an untransformed param stays at its
    default and never authors an attribute -- the same "only write what changed" rule
    every other param follows.
    """

    @override
    def convert_attr(self, attr: Attribute, val: Any) -> Any:
        # A matrix arriving from USD or from a sequence of sixteen numbers is still a
        # matrix; only reject what cannot be read as one. Without this, restoring a saved
        # value would have to be typed exactly right by every caller.
        if attr.name in ("default_value", "value") and val is not None and not isinstance(val, Gf.Matrix4d):
            try:
                return Gf.Matrix4d(*[float(c) for row in val for c in row])
            except (TypeError, ValueError):
                try:
                    return Gf.Matrix4d(*[float(c) for c in val])
                except (TypeError, ValueError):
                    pass

        return super().convert_attr(attr, val)

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.MATRIX


class Custom(ChunkParamBase):
    """A param whose widget is supplied by the chunk, through param.custom_widget."""

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.CUSTOM


#################
# API FUNCTIONS #
#################


def set_validators_enabled(enabled: bool):
    """Turn attrs validators on or off globally."""
    validators.set_disabled(not enabled)


def resolve_file(node, path: str) -> str:
    """The file a param's path names, found as USD would find it; "" if there is none.

    For a chunk that opens its file itself (a CAD or URDF import) rather than handing the
    path to USD. A relative path is a search path from the network's folder, so the chunk
    reads the same file whatever the working directory, as a Sublayer or Reference does.

    Args:
        node: The chunk, for its stage's resolver context.
        path: The param's value.
    """
    path = (path or "").strip()
    if not path:
        return ""
    stage = node.get_stage() if hasattr(node, "get_stage") else None
    return asset_paths.resolve(path, stage)


def anchor_file(node, path: str) -> str:
    """path as a chunk should author it, for USD to resolve: a ./ or ../ path anchored to
    the network's folder.

    In a USD file such a path is relative to that file. A param's value is saved in the
    network file, but a chunk authors it into its own anonymous layer, which would anchor
    it to the working directory instead. A search path (no ./ or ../) is left as it is: the
    stage's resolver looks for it in the network's folder already.

    Args:
        node: The chunk, for its stage.
        path: The param's value.
    """
    stage = node.get_stage() if hasattr(node, "get_stage") else None
    return asset_paths.anchor(path, stage)


def set_key(param: ChunkParamBase, frame: float, value: Any) -> bool:
    """Key a param at a frame: a time sample on the param's inputs: attribute.

    ``` py
    chunk.set_key(pose.get_param("gripper_link"), 40, 0.0)
    chunk.set_key(pose.get_param("gripper_link"), 50, 35.0)
    ```

    Between keys the value is interpolated linearly, before the first and after the last it
    holds. In a host with a timeline the param's value is the keys' value at the current
    frame, and each frame change sets it, as moving the slider does: the chunk and the chunks
    below it cook (key_bake). The slider value saved in the file is unchanged, and is what the
    chunk reads with no timeline -- a script's Scene; its row is marked keyed. The chunk cooks
    again, as it does for a new value. Returns False when the param has no chunk prim to key
    on yet.
    """
    owner = param.get_chunk()
    store = _chunk_core.KEY_STORE
    if owner is None or store is None or not store().set_param_key(owner, param, frame, value):
        return False
    _keys_changed(param)
    return True


def get_keys(param: ChunkParamBase) -> list:
    """The param's keys as (frame, value), in frame order; empty when it has none."""
    owner = param.get_chunk()
    store = _chunk_core.KEY_STORE
    return store().param_keys(owner, param) if owner is not None and store is not None else []


def key_value(keys: list, frame: float) -> float:
    """The value keys (as get_keys gives them) hold at frame: linear between keys, held before
    the first and after the last -- what USD's linear interpolation of the samples gives.

    For a chunk baking its keyed range one frame at a time. A switch (bool) or text steps:
    each key holds until the next, as USD holds a value it cannot interpolate.
    """
    if frame <= keys[0][0]:
        return keys[0][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if frame <= f1:
            if isinstance(v0, (bool, str)):
                return v1 if frame >= f1 else v0
            return v0 + (v1 - v0) * (frame - f0) / (f1 - f0) if f1 > f0 else v1
    return keys[-1][1]


def value_at(param: ChunkParamBase, frame: float) -> Any:
    """`param`'s value at `frame`: from the keys of its key_source (linear between them, held
    outside), else its value. For a chunk baking a frame range from params that may be keyed,
    on themselves or on a param they are wired to."""
    keys = get_keys(key_source(param))
    return key_value(keys, frame) if keys else param.value


def cooking_frame(node: ChunkBase) -> float | None:
    """The frame `node` is cooking for: a frame of a solver's range while the solver steps
    (a chunk that reacts_to_solver reads the stage at the frame before it) or while a range is
    sampled for an export; otherwise the host's current frame, None in a script's Scene."""
    return _key_bake.cooking_frame(node)


def stepped(node: ChunkBase) -> bool:
    """Whether a solver below `node` is stepping it frame by frame now, so
    solver_stage(node) holds the simulation up to the frame before cooking_frame(node).
    False while a frame range is only sampled (an export, a solver that does not step): a
    chunk that reacts_to_solver then has nothing simulated to read and plays open loop."""
    return _key_bake.stepped(node)


def stepped_below(node: ChunkBase) -> bool:
    """Whether a solver below `node` steps it frame by frame when it solves: node
    reacts_to_solver, and a solver below it can step. Unlike stepped(node), true in its other
    cooks too: the one with the sliders before the solve, and those after it at the current
    frame, where a reacting chunk has nothing to read but is still in the loop."""
    return _key_bake.stepped_below(node)


def solver_stage(node: ChunkBase) -> Usd.Stage | None:
    """The stage a chunk that reacts_to_solver reads the simulation below it from: while a
    solver steps it, the stage that solver cooks on, where it writes each frame (a body's
    transform, a joint's state:angular:physics:position). Read it at the frame before
    cooking_frame(node).

    Not the stage the chunk cooks on: that holds only what is above the chunk, and the
    solver is below it. Nor the scene's: another branch's solver baking the same prims would
    show there over this one."""
    return _key_bake.solver_stage(node)


def is_keyed(param: ChunkParamBase) -> bool:
    """Whether the param has any keys."""
    return bool(get_keys(param))


def clear_key(param: ChunkParamBase, frame: float) -> bool:
    """Remove the param's key at frame. False when it has none there."""
    owner = param.get_chunk()
    store = _chunk_core.KEY_STORE
    if owner is None or store is None or not store().clear_param_key(owner, param, frame):
        return False
    _keys_changed(param)
    return True


def clear_keys(param: ChunkParamBase) -> None:
    """Remove every key of the param, keeping its value."""
    owner = param.get_chunk()
    store = _chunk_core.KEY_STORE
    if owner is not None and store is not None and get_keys(param):
        store().clear_param_keys(owner, param)
        _keys_changed(param)


def _keys_changed(param: ChunkParamBase) -> None:
    """Say the param changed, as a new value does: its row repaints (keyed or not) and the
    chunk cooks, re-baking what it bakes from the keys. Its value is as it was.

    A Vector's value is a property, not a field with a VALUE_CHANGED sender, so executing
    its sender cooked its own chunk but told nothing wired to it: a Vector wired to a keyed
    one never re-baked. It says VALUE_CHANGED as well.
    """
    # The value at the current frame first, so what hears of the change reads the new keys.
    if (owner := param.get_chunk()) is not None:
        _key_bake.refresh(owner)
    sender = param.get_attribute_sender("value")
    sender.execute()
    if isinstance(param, ChunkVectorBase):
        sender.send_self(ChunkNoticeAlias.VALUE_CHANGED)


@contextmanager
def change_block() -> Iterator[None]:
    """Make every value set inside the block one change: what it affects cooks once, at the end.

    Each value set outside a block cooks everything below it straight away. Setting several
    cooks them several times, each time against a half-new set of values::

        mc = scene.create.mychunk()
        with chunk.change_block():
            mc.get_param("param1").value = 1
            mc.get_param("param2").value = 2
        # mychunk, and everything below it, cooked once, with both values

    Inside the block a value change only marks what it affects; callbacks run, and chunks
    cook, when the block ends. Blocks nest: an inner one joins the outermost. For a script,
    and for a module whose execute() sets many params of its own (a Wedge writing a
    variant's ranges).

    The same for a script building a network. Made outside a block, each chunk wired below
    the last cooks the whole chain above it again: a 336-chunk network took 17-27 minutes to
    build. Inside one, each chunk a script makes (scene.create) cooks once as it is made,
    before it is wired -- a Light builds its params in its cook, for the script to set next,
    and a Layer chunk makes its layer for an Edit Target made after it -- and what changed
    cooks once at the end, upstream first: about two cooks a chunk in all. Readouts read
    inside the block are from that first, unwired cook.

    Chunks created inside the block are placed in the stage's layer stack when it ends,
    once their wiring is known (ChunkLayerManager.defer_placement), rather than each one
    as a graph of its own first and moved when wired. Once it has cooked, the layers are
    ranked as the next chunk made would rank them, and the stage is looked over once for
    chunk prims that arrived by USD (chunk_cook.after_batch).
    """
    with chunk_cook.batched_solve():
        lm = ChunkLayerManager()
        placing = lm.initialized and lm.defer_placement()
        try:
            yield
        finally:
            # Before the solve the block ends with: a cook needs its layer on the stage.
            if placing:
                lm.place_deferred_layers()


usd_type_map = {
    "float": Slider,
    "int": (Spinbox, {"is_int": True}),
    "token": Menu,
    "bool": Checkbox,
    "string": LineEdit,
    # An asset attribute names something the prim reads -- a texture, a layer -- so its
    # browser opens a file rather than saving one.
    "asset": (FileBrowser, {"reads": True}),
    "path": FileBrowser,
    "float2": (Vector, {"param": Slider(), "suffixes": "xy", "length": 2}),
    "float3": (Vector, {"param": Slider(), "suffixes": "xyz", "length": 3}),
    "float4": (Vector, {"param": Slider(), "suffixes": "xyzw", "length": 4}),
    "vector3f": (Vector, {"param": Slider(), "suffixes": "xyz", "length": 3}),
    # A colour channel is 0..1 by definition. Without the range the slider widget falls back
    # to 0..100, so displayColor read off a prim by the Property Editor came up as three
    # sliders on which the whole usable range sat in the first percent.
    "color3f": (Vector, {"param": Slider(min_value=0.0, max_value=1.0), "suffixes": "rgb", "length": 3}),
    "color4f": (Vector, {"param": Slider(min_value=0.0, max_value=1.0), "suffixes": "rgba", "length": 4}),
    "int2": (Vector, {"param": Slider(), "suffixes": "xy", "length": 2}),
    "int3": (Vector, {"param": Slider(), "suffixes": "xyz", "length": 3}),
    "int4": (Vector, {"param": Slider(), "suffixes": "xyzw", "length": 4}),
    "double2": (Vector, {"param": Slider(), "suffixes": "xy", "length": 2}),
    "double3": (Vector, {"param": Slider(), "suffixes": "xyz", "length": 3}),
    "double4": (Vector, {"param": Slider(), "suffixes": "xyw", "length": 4}),
}


def param_from_attr(attr: Usd.Attribute, *args, **kwargs) -> ChunkCommon | None:
    """Create a param for a Usd.Attribute, if its type is supported.

    Uses the from_usd_attr class method of the matching param type, which connects the
    ATTRIBUTE_CHANGED notice so the param controls the USD attribute. The result is a
    ChunkCommon rather than a ChunkParamBase because some params are really groups
    (Vectors, for example).

    Args:
        attr (Usd.Attribute): The attribute to create a param for
        *args: Passed to the param constructor.
        **kwargs: Passed to the param constructor.

    Returns:
        ChunkCommon | None: The param, or None if no param type maps the attr's type.
    """
    type_name = attr.GetTypeName()

    t = usd_type_map.get(str(type_name))
    if not t:
        return None
    if isinstance(t, tuple):
        kwargs.update(t[1])
        return t[0].from_usd_attr(attr, *args, **kwargs)
    else:
        return t.from_usd_attr(attr, *args, **kwargs)


def param_from_rel(attr: Usd.Relationship, *args, **kwargs) -> ChunkCommon | None:
    """Similar to param_from_attr but for a Usd.Relationship. Will create a LineEdit.

    Args:
        attr (Usd.Relationship): The relationship to connect with a param
        *args: Passed to the param constructor.
        **kwargs: Passed to the param constructor.

    Returns:
        ChunkCommon | None: The resulting param if created successfully
    """
    return LineEdit.from_usd_rel(attr, *args, **kwargs)


def show_attribute(prim, target_group, collapse_non_inputs=True, var_selections=None):
    """Populate a group with typed editable params for all attributes and relationships on a prim.

    This is the shared utility for dynamically building attribute editor UIs.
    Used by the Dynamic chunk, Light chunk, and any chunk that needs to expose
    a prim's attributes as interactive widgets.

    Args:
        prim: The Usd.Prim whose attributes to display.
        target_group: A ChunkGroupBase to populate with params. Existing children
            are cleared before populating -- unless this group was last populated from
            the same attributes, in which case they are kept and re-authored.
        collapse_non_inputs: If True, namespace groups other than 'inputs' start
            collapsed. Keeps the UI tidy for prims with many attributes.
        var_selections: The (anchor_prim_path, vs_name, variant) tuples active when `prim`
            was resolved (split_variant_path / author_in_variant_context), if any. Recorded
            on each generated attribute param so a later edit re-enters the same variant
            (author_in_variant_selections) instead of authoring outside it -- see
            ChunkUsdAttributeSupport.data_changed. None, the default, takes whichever
            variant scopes are open around `prim` right now
            (chunk_utils.open_variant_selections), so a call inside
            author_in_variant_contexts' loop records its variant without being told. Pass
            () to record none.
    """
    if not prim or not prim.IsValid():
        # Clean existing params: no prim means nothing to show.
        for grp in target_group.get_my_params():
            grp.request_delete()
        target_group._shown_signature = None
        return

    if var_selections is None:
        var_selections = chunk_utils.open_variant_selections(prim.GetStage(), prim.GetPath())

    # The same attributes as last time, and every param still bound: keep the params.
    #
    # A chunk that shows its own prim (Light) calls this on every cook, and every edit to
    # one of these params is a cook -- rebuilding here deleted and recreated every param and
    # its widget on each tick of a slider, the one being dragged included. A param binds to
    # its attribute by path, so an unchanged signature means each existing param is already
    # bound to the right place. What the cook's cleared layer lost is only what they
    # authored -- the driven connection and value of a param that was edited -- and the
    # framework authors those again after the cook (ChunkBase.reauthor_driven_attrs). An
    # untouched param authors nothing and reads the schema fallback, the same as before.
    try:
        signature = _shown_signature(prim, var_selections, collapse_non_inputs)
    except RuntimeError:
        logger.debug("show_attribute: %s went away while it was being read; leaving this "
                     "chunk's params alone for the next cook", prim.GetPath())
        return
    if (signature == getattr(target_group, "_shown_signature", None)
            and target_group.get_my_params()
            and _shown_params_bound(target_group, str(prim.GetPath()))):
        return

    # Read the prim FIRST, and build every param, before touching target_group at all.
    #
    # Installing a param fires notices; a cook reached that way can recompose the stage; and
    # a resync EXPIRES this prim handle along with every attribute already read off it, so
    # the next read raises. For example, a Stage Expression Switch writes the record of
    # what it muted, that write cascades into cooking a light on the branch it just
    # suppressed, and the light's own prim is gone by the time this loop reaches its
    # second attribute.
    #
    # Raising there is not a local failure -- the exception would escape into
    # gate_to_branches and leave the gate half done, with the branch it was suppressing
    # still composed. Collecting first turns that into a lost cook rather than a
    # half-emptied chunk: nothing has been deleted yet, the params the chunk already has
    # stay exactly as they were, and the next cook rebuilds them.
    prim_path = prim.GetPath()
    specs = []
    try:
        for attr in prim.GetAttributes():
            specs.append((attr.GetNamespace(),
                          param_from_attr(attr, var_selections=var_selections),
                          collapse_non_inputs))
        for rel in prim.GetRelationships():
            specs.append((rel.GetNamespace(), param_from_rel(rel), False))
    except RuntimeError:
        logger.debug("show_attribute: %s went away while it was being read; leaving this "
                     "chunk's params alone for the next cook", prim_path)
        return

    # Clean existing params, now that there is something to replace them with.
    for grp in target_group.get_my_params():
        grp.request_delete()

    groups = {}
    for ns, param, collapse in specs:
        if not param:
            continue

        if not isinstance(param, ChunkGroupBase):
            param.set_flag(ChunkFlags.ParamFlags.LABELED)

        tgt_grp = target_group if not ns else groups.get(ns)
        if not tgt_grp:
            tgt_grp = Group(
                ns,
                flags=ChunkFlags.GroupFlags.COLLAPSABLE | ChunkFlags.GroupFlags.LABELED,
            )
            if collapse and ns and ns != "inputs":
                tgt_grp.set_state(ChunkFlags.State.COLLAPSED)
            target_group.add_param(tgt_grp)
            groups[ns] = tgt_grp

        tgt_grp.add_param(param)

    target_group._shown_signature = signature


def _shown_signature(prim, var_selections, collapse_non_inputs) -> tuple:
    """What show_attribute builds from a prim: every attribute by path and type, every
    relationship, and the variant scopes they were read in. Two calls with the same one
    would build the same params.
    """
    return (
        tuple(var_selections),
        collapse_non_inputs,
        tuple((str(attr.GetPath()), str(attr.GetTypeName())) for attr in prim.GetAttributes()),
        tuple(str(rel.GetPath()) for rel in prim.GetRelationships()),
    )


def _shown_params_bound(target_group, prim_path: str) -> bool:
    """Whether every param show_attribute built still reaches its attribute on prim_path --
    bound to it directly, or driving it from the chunk prim once edited. One that reaches
    neither drives nothing, and only a rebuild binds it again.
    """
    prefix = prim_path + "."
    for _, param in target_group.iter_hierarchy():
        if not isinstance(param, ChunkUsdAttributeSupport) or isinstance(param, ChunkGroupBase):
            continue
        if getattr(param, "_driven_attr_paths", None):
            continue
        if not (param._param_attr_path or "").startswith(prefix):
            return False
    return True


def get_chunk_registry() -> ChunkRegistry | None:
    """Get the ChunkRegistry instance, which finds and registers chunk modules.

    Returns:
        ChunkRegistry | None: The registry if it has been initialized, otherwise None
    """
    res = ChunkRegistry()
    return res if res.initialized else None


def get_scene() -> SceneSender | None:
    """Return the current SceneSender, which finds, adds, saves and loads chunks.

    Returns:
        SceneSender | None: The current scene, or None if there is no scene
    """
    if reg := get_chunk_registry():
        return reg.scene


def require_packages(node, packages: Sequence[str]) -> bool:
    """Make sure the packages a cook needs now are installed; whether they all are.

    For a module's `optional_requirements`: packages only some cooks need, which are not
    installed when the chunk loads. Asked for here as `requirements` are when a chunk
    loads -- the host's question, or USD_CHUNK_AUTO_INSTALL -- naming the node's module. A
    host that installs in the background (Blender) answers False now and cooks the
    chunk again once they are in. A "no" stands until restart.

    Only asked from the main thread: a cook on a worker thread would open the host's
    dialog off it. There it only says whether they are installed.

    Args:
        node: The chunk whose cook needs them.
        packages: Requirement strings, as in config(), e.g. "trimesh>=4".

    Returns:
        True when every package is installed; then import it in the cook.
    """
    packages = list(packages)
    if threading.current_thread() is not threading.main_thread():
        return all(installed_version(split_requirement(p)[0]) is not None for p in packages)
    module = node.get_chunk_module() if node is not None else None
    deps = ChunkDependencyManager()
    if not deps.initialized:
        deps.initialize()
    return not deps.install_packages(packages, module.module_name if module is not None else "")


def get_layer_manager() -> ChunkLayerManager | None:
    """Return the ChunkLayerManager. This can be used to manage the chunk layers. Useful for layer management such as clearing, muting, removing, etc.

    Returns:
        ChunkLayerManager | None: The ChunkLayerManager if found, otherwise None
    """
    res = ChunkLayerManager()
    return res if res.initialized else None


def create_chunks(module_name: str, anonymous=False) -> Sequence[Chunk]:
    """Find a ChunkModule in the registry and run it's main() function, then add the resulting chunk(s) to the scene if not anonymous.

    To build a network from a script, use `scene.create.<module>(...)` instead (see
    docs/scripting.md): it also sets params, wires chunks together and reaches menu
    variants. This stays for making a chunk without adding it (anonymous=True).

    Args:
        module_name (str): The name of the module to load, relative to USD_CHUNK_DIRS
        anonymous (bool, optional): If set to True, the resulting chunks will be added to the scene directly. Defaults to False.

    Returns:
        Sequence[Chunk]: The created chunks
    """
    if not (reg := get_chunk_registry()):
        return []

    if not (mod := reg.get_chunk_module(module_name)):
        return []

    if not mod.loaded:
        chunks = mod.load()
    else:
        chunks = mod.create()

    chunks = cast(list[Chunk], chunks)

    if not anonymous:
        for c in chunks:
            reg.scene.add_chunk(c)

    return chunks


def get_chunk(chunk_name: str):
    """A simple method to find a chunk in the current scene.

    Args:
        chunk_name (str): The name of the chunk to find. Note that this should be the current chunk instance name

    Returns:
        Chunk: The found chunk, or None if not found
    """
    if not (reg := get_chunk_registry()):
        return None
    return reg.scene.get_chunk(chunk_name)


##############
# PREDICATES #
##############


def is_param(v: Any) -> TypeGuard[ChunkParamBase]:
    """Check whether an object is a ChunkParamBase.

    Args:
        v (Any): The value to check

    Returns:
        TypeGuard[ChunkParamBase]: The TypeGuard
    """
    return is_inst(ChunkParamBase)(v)


@overload
def is_param_t(t: ChunkFlags.ParamType) -> Predicate[ChunkParamBase]: ...


@overload
def is_param_t(t: type[ValueT]) -> Predicate[ChunkParamBase[ValueT]]: ...


def is_param_t(t: ChunkFlags.ParamType | type[ValueT]) -> Predicate[ChunkParamBase] | Predicate[ChunkParamBase[ValueT]]:
    """Create a predicate matching params of a value type or a ParamType.

    A value type matches a param holding a value of that type; a ChunkFlags.ParamType
    matches a param whose evaluate_type() includes it.

    Args:
        t (ChunkFlags.ParamType | type): The value type or ParamType to match

    Returns:
        Predicate[ChunkParamBase]: The predicate function
    """
    if isinstance(t, ChunkFlags.ParamType):

        def _fn_e(v) -> TypeGuard[ChunkParamBase]:
            if not is_param(v):
                return False
            return t in v.evaluate_type()

        return _fn_e

    def _fn_t(v) -> TypeGuard[ChunkParamBase]:
        if not is_param(v):
            return False
        return t in ChunkFlags.ParamTypeToTypes(v.evaluate_type())

    return _fn_t


def is_group(v: Any) -> TypeGuard[ChunkGroupBase]:
    """Check whether v is a ChunkGroupBase.

    Args:
        v (Any): The input value to check

    Returns:
        TypeGuard[ChunkGroupBase]: The TypeGuard
    """
    return is_inst(ChunkGroupBase)(v)


def is_chunk(v: Any) -> TypeGuard[ChunkBase]:
    """Check whether v is a ChunkBase.

    Args:
        v (Any): The input value to check

    Returns:
        TypeGuard[ChunkBase]: The TypeGuard
    """
    return is_inst(ChunkBase)(v)
