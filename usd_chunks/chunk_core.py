"""The base classes every chunk object derives from.

These classes are not meant to be instantiated; use the implementations in
[usd_chunks.chunk](chunk.md).

The attrs library gives every chunk class dataclass-like attributes. The attributes and
methods attrs generates are inherited through the MRO, so a subclass only declares its
fields and attrs builds __init__ and the rest. Instead of @attrs.define, every chunk
object uses AttributesMetaclass, which wraps each class in attrs.define with the right
settings and adds custom validation and conversion.

All chunk objects inherit from ChunkCommon, which declares the fields every chunk object
has, such as name. Every field that can change has an AttributeSender, and since
AttributeSender is a ChunkNoticePropagator, attribute changes propagate up the hierarchy
and send notices.
"""
from __future__ import annotations

import contextlib
import copy
import inspect
import logging
import os
import re
import struct
import uuid
import weakref
from abc import abstractmethod
from collections import ChainMap
from collections.abc import Callable, Generator, Iterable, Sequence
from enum import Enum, IntFlag
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Protocol,
    TypedDict,
    TypeGuard,
    TypeVar,
    overload,
)

import attrs
from pxr import Sdf, Tf, Usd
from typing_extensions import Required, Self, override

from usd_chunks import (
    ATTRS_VERSION,
    asset_paths,
    chunk_cook,
    chunk_glob,
    chunk_naming,
    chunk_notice,
    chunk_registry,
    chunk_resources,
    chunk_utils,
    cook_cache,
    key_bake,
    skip_cook,
)
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_notice import Predicate

if TYPE_CHECKING:
    # SceneSender moved to chunk_scene, which imports this module -- so the reference
    # this file keeps in its annotations can only be a type-checking one.
    from usd_chunks.chunk_scene import SceneSender
# The attribute layer -- declared attributes, their metadata and change notification --
# lives in chunk_attributes. It is the mechanism; this file is the model that uses it.
from usd_chunks.chunk_attributes import (  # noqa: F401  (re-exported)
    AttributeMetadata,
    AttributesBase,
    AttributeSender,
    AttributesMetaclass,
    CopyMode,
    SendMode,
    add_validate_and_convert,
    field_type,
    get_attr_index,
)

# The widget contracts live in chunk_widget_api. Imported rather than defined here
# because ChunkParamBase annotates custom_widget with ChunkParamWidgetBase and attrs
# resolves that when the class is built -- the dependency is real, not stylistic.
from usd_chunks.chunk_widget_api import ChunkParamWidgetBase, ChunkWidgetFactoryBase
from usd_chunks.gizmo.types import (  # noqa: F401  (re-exported)
    GIZMO_AXES,
    GIZMO_BOX_ARITY,
    GIZMO_BOX_TYPE,
    GIZMO_BRUSH_TYPE,
    GIZMO_DEFAULT_EDIT_MODE,
    GIZMO_EDIT_MODES,
    GIZMO_MANIPULATOR_TYPES,
    GIZMO_SHAPE_TYPES,
    GIZMO_TRANSFORM_ARITY,
    GIZMO_TRANSFORM_TYPE,
    GIZMO_TYPES,
    GizmoBase,
    check_gizmo_sugar,
)

#: Run with the chunk when a host opens a drag (start_gizmo), before GIZMO_START goes out,
#: and when it closes one (stop_gizmo), before GIZMO_STOP. gizmo.runtime keeps its drag
#: throttle in these: the write it held back cooks before anyone hears the drag ended.
GIZMO_START_HOOKS: list[Callable[[ChunkBase], None]] = []
GIZMO_STOP_HOOKS: list[Callable[[ChunkBase], None]] = []
#: The chunks with a drag open (start_gizmo to stop_gizmo), by id(): a weakref to each.
_DRAGGING: dict[int, weakref.ref] = {}
#: The chunks whose last cook was a preview (preview_cook said so), by id(): a weakref to
#: each. Cooked again, in full, when the last drag ends.
_PREVIEWED: dict[int, weakref.ref] = {}


def _live(refs: dict) -> list:
    """The chunks still alive in a weakref dict, the dead ones dropped from it."""
    out = []
    for key, ref in list(refs.items()):
        chunk = ref()
        if chunk is None or chunk.is_deleting():
            refs.pop(key, None)
        else:
            out.append(chunk)
    return out


def preview_cook(node: ChunkBase) -> bool:
    """Whether this cook may be a cheap preview: a handle is being dragged in node's scene.

    Asked from a slow chunk's execute(node), downstream of what is dragged -- an IK bake
    over a hundred frames behind a target's handle. True while the drag is on: the chunk
    cooks a rougher result that keeps up with the mouse, and the framework cooks it again
    in full when the last drag ends. False otherwise, and the cook is the real one.

    Args:
        node: The chunk cooking, as handed to execute(node).

    Returns:
        True when the chunk may cook a preview.
    """
    scene = node.get_scene()
    dragging = scene is not None and any(c.get_scene() is scene for c in _live(_DRAGGING))
    if dragging:
        _PREVIEWED[id(node)] = weakref.ref(node)
        # A preview is not the result its cache key describes: kept, the release would read
        # it back instead of cooking in full.
        cook_cache.incomplete(node)
    else:
        _PREVIEWED.pop(id(node), None)
    return dragging


def start_param_drag(chunk: ChunkBase) -> None:
    """A host began dragging one of *chunk*'s params (a slider). Until stop_param_drag, the
    chunks below may cook a preview (preview_cook), as below a dragged handle.

    Args:
        chunk: The chunk whose param is dragged.
    """
    _DRAGGING[id(chunk)] = weakref.ref(chunk)


def stop_param_drag(chunk: ChunkBase, last: Callable[[], None] | None = None) -> None:
    """The slider let go. *last* writes where it was let go, if the drag held that back: the
    drag is closed by then, so it cooks in full. Then each chunk whose last cook was a preview,
    and that write did not reach, cooks in full.

    Args:
        chunk: The chunk whose param was dragged.
        last: Writes the value the drag still holds back, or None.
    """
    _DRAGGING.pop(id(chunk), None)
    if last is not None:
        last()
    _cook_previewed()


def key_source(param):
    """The param whose keys animate `param`: itself, or -- when its value is a plain wire to
    another param, `@Motion.reach@` -- that param's key source.

    How one chunk animates another: the keys live on one param, and the params they animate
    are wired to it. A chunk baking frames asks for its keys here, not on the param itself
    (chunk.value_at does), and a handle dragged on a wired param keys the source.

    ``` py
    keys = chunk.get_keys(chunk.key_source(node.get_param("target")))
    ```
    """
    seen = {id(param)}
    while True:
        raw = getattr(param, "raw_value", None)
        if not isinstance(raw, str):
            return param
        tokens = chunk_utils.parse_expression(raw)
        if len(tokens) != 1 or raw.strip() != f"@{tokens[0][0]}.{tokens[0][1]}@":
            return param  # arithmetic or text around the ref: not a wire to keys
        resolve = getattr(param, "_resolve_expression_ref", None)
        ref = resolve(*tokens[0]) if resolve else None
        if ref is None or id(ref) in seen:
            return param
        seen.add(id(ref))
        param = ref


def _cook_previewed() -> None:
    """The drags have all ended: cook in full every chunk whose last cook was a preview.

    In one batch, so a chain of them -- IK and a solver below it -- cooks once, top down.
    """
    if _live(_DRAGGING):
        return
    previewed = _live(_PREVIEWED)
    _PREVIEWED.clear()
    if not previewed:
        return
    with chunk_cook.batched_solve():
        for chunk in previewed:
            chunk.execute()


#: Where params' keys live: the class chunk_stage sets here when it is imported
#: (ChunkStageSync), so chunk.set_key and its kin reach it without importing it -- it imports
#: chunk. None until then.
KEY_STORE: Any = None

_ATTRS_SUPPORT_CONVERTER = ATTRS_VERSION >= (24, 1)  # type: ignore
_ATTRS_SUPPORT_INSPECT = ATTRS_VERSION >= (25, 4)  # type: ignore

logger = logging.getLogger(__name__)

#: Called as hook(chunk) after a param's own write added, moved or removed the wire on its
#: storage attr (an @Node.param@ expression set or replaced). Set by chunk_stage, which
#: keeps the chunk's DAG dependencies in step with its wires: the stage notice that does
#: that for every other edit is ignored while a param writes (_usd_write_active), and a
#: dependency left behind keeps the old source above the chunk, so its cook still sees it.
param_wires_changed_hook: Callable[[Any], None] | None = None

#: Called as hook(chunk, node_name, port): whether the chunk beside `chunk` named node_name has an
#: output port `port` (an outputs:<port> attr, e.g. a shader node's `out`) with no param behind it.
#: Set by chunk_stage. An @Node.out@ expression naming such a port wires a shader output into a
#: shader input; it has no value to follow, so it isn't a dangling ref.
output_port_hook: Callable[[Any, str, str], bool] | None = None


def _names_output_port(param: Any, node_name: str, port: str) -> bool:
    """Whether an expression ref that resolved to no param names another chunk's output port."""
    chunk = param.get_chunk()
    return bool(chunk is not None and output_port_hook is not None and output_port_hook(chunk, node_name, port))

ValueT = TypeVar("ValueT")
ParamT = TypeVar("ParamT", bound="ChunkParamBase")
GroupT = TypeVar("GroupT", bound="ChunkContainerBase")
ChunkT = TypeVar("ChunkT", bound="ChunkCommon")

################################
# BASE CLASSES FOR UI ELEMENTS #
################################


class SyntaxHighlightStyle(TypedDict, total=False):
    """How highlighted text is drawn: a colour, optionally italic or bold."""
    color: Required[str]
    italic: bool
    bold: bool


class SyntaxHighlightMapping:
    """Regex patterns mapped to the style of the text they match, for a code viewer."""
    def __init__(self):
        self._mappings: dict[str, SyntaxHighlightStyle] = {}

    def add_mapping(self, pattern, style: SyntaxHighlightStyle):
        """Style every match of `pattern` with `style`."""
        self._mappings[pattern] = style

    def match_text(self, text: str) -> Generator[tuple[int, int, SyntaxHighlightStyle], None, None]:
        """Every styled span in `text`.

        Args:
            text: The text to highlight.

        Yields:
            (start, end, style) for each match of each pattern.
        """
        for pattern, fmt in self._mappings.items():
            for m in re.finditer(pattern, text):
                start, end = m.span()
                yield start, end, fmt


class PySyntaxHighlightMapping(SyntaxHighlightMapping):
    """Highlighting for Python source: class and def lines, and comments."""
    def __init__(self) -> None:
        super().__init__()

        pattern = r"^\s*class\s+\w+\(.*$"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#4c6ea3"))

        pattern = r"^\s*def\s+\w+\s*\(.*\)\s*:\s*$"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#31a56b"))

        pattern = r"^\s*#.*$"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#3f883f"))


class UsdSyntaxHighlightMapping(SyntaxHighlightMapping):
    """Highlighting for usda text: class, def and over lines."""
    def __init__(self) -> None:
        super().__init__()

        pattern = r"^\s*class\s+\w+\(.*$"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#4c6ea3"))

        pattern = r"^\s*(def|over)"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#4a80ec"))

        pattern = r"^\s*#.*$"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#3f883f"))

        pattern = r"(?<=def )(\w+)"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#51c765"))

        pattern = r"(\"|\')\w+(\"|\')"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#e17a3f"))

        pattern = r"(double|float|int|uniform|asset|token|color)\w?.(\[\])?"
        self.add_mapping(pattern, SyntaxHighlightStyle(color="#4aabec"))




class ChunkContainerWidgetBase(Generic[GroupT]):
    """Chunk is a base class for creating UI representation of chunk containers."""

    #: Build a collapsed group's child widgets only when it is first expanded. Whether a
    #: toolkit can is its own question -- expanding must call ensure_children_built before it
    #: measures anything -- so a subclass opts in. Worth it for big folded groups: a Wedge's
    #: Ranges list is ~6,600 widgets and ~5 s to build, all of it hidden until opened.
    defer_collapsed_children: bool = False

    def __init__(self, group: GroupT, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Hold a weakref to the group. If all other references to the group is killed, then
        # remove it from the UI as well, as the ui should not take ownership of the group
        self._group = weakref.ref(group, self._group_deleted)

        self._callbacks: list[chunk_notice.NoticeConnection] = []

        # Add a parameter to this widget whenever a param was added to the group
        self._callbacks.append(
            chunk_notice.NoticeConnection(
                self._param_added_callback, chunk_notice.ChunkNoticeAlias.PARAM_ADDED, self.group
            )
        )

        # Remove a parameter when the parameter was removed from the group
        self._callbacks.append(
            chunk_notice.NoticeConnection(
                self._param_removed_callback, chunk_notice.ChunkNoticeAlias.PARAM_REMOVED, self.group
            )
        )

        # Calls _delete_self() whenever the chunk sends the CHUNK_DELETED
        self._callbacks.append(
            chunk_notice.NoticeConnection(self._delete_self, chunk_notice.ChunkNoticeAlias.CHUNK_DELETED, self.group)
        )

        # Listen to state changes on the group
        self._callbacks.append(
            chunk_notice.NoticeConnection(
                self._state_changed,
                chunk_notice.ChunkNoticeAlias.STATE_CHANGED,
                self.group.get_attribute_sender("state"),
            )
        )

        self._callbacks.append(
            chunk_notice.NoticeConnection(
                self._name_changed,
                chunk_notice.ChunkNoticeAlias.ATTRIBUTE_CHANGED,
                self.group.get_attribute_sender("name"),
            )
        )

        self._callbacks.append(
            chunk_notice.NoticeConnection(
                self._name_changed,
                chunk_notice.ChunkNoticeAlias.ATTRIBUTE_CHANGED,
                self.group.get_attribute_sender("label"),
            )
        )

        self._callbacks.append(
            chunk_notice.NoticeConnection(
                self._layout_changed,
                chunk_notice.ChunkNoticeAlias.ATTRIBUTE_CHANGED,
                self.group.get_attribute_sender("layout"),
            )
        )

        # Associate ChunkParamGroup objects with group widgets
        self.group_widgets: weakref.WeakValueDictionary[ChunkHash, ChunkContainerWidgetBase] = (
            weakref.WeakValueDictionary()
        )

        # Container for all widgets in this chunk. Dict will map between ChunkParam -> widget
        # for each widget created from the same ChunkParam instance
        self.param_widgets: weakref.WeakValueDictionary[ChunkHash, ChunkParamWidgetBase] = weakref.WeakValueDictionary()

        # Initialize everything
        self.factory = self.get_widget_factory()
        self.build_collapsable()
        self._children_built = not (
            self.defer_collapsed_children
            and self.group.has_flag(ChunkFlags.GroupFlags.COLLAPSABLE)
            and self.group.has_state(ChunkFlags.State.COLLAPSED)
        )
        if self._children_built:
            self._build_param_widgets(self.group)
        self.update_from_layout()
        self.update_from_flags()
        self.update_from_state()

    @property
    def group(self) -> GroupT:
        """The group this widget shows.

        Raises:
            ReferenceError: The group has been garbage collected.
        """
        if group := self._group():
            return group
        raise ReferenceError("reference to group is dead! :'(")

    @abstractmethod
    def get_widget_factory(self) -> ChunkWidgetFactoryBase:
        """The widget factory that builds this group's param widgets.

        Returns the group's own widget_factory; a UI plugin can override this to return its own.

        Raises:
            AttributeError: The group has no widget factory.

        Returns:
            ChunkWidgetFactoryBase: The factory that can create the valued parameters from ChunkParamBase objects
        """
        factory = self.group.widget_factory
        if factory is None:
            raise AttributeError(
                "No widget factory supplied to ChunkContainerWidgetBase. Implement get_widget_factory()"
            )
        return factory

    @abstractmethod
    def delete_self(self):
        """Delete this group widget. Implemented by a subclass.

        Raises:
            NotImplementedError: A subclass does not implement it.
        """
        raise NotImplementedError

    @abstractmethod
    def remove_widget(self, widget: Any):
        """Remove a child param widget from this group widget. Implemented by a subclass.

        Args:
            widget (Any): The widget to remove from the group widget

        Raises:
            NotImplementedError: A subclass does not implement it.
        """
        raise NotImplementedError

    def ensure_children_built(self) -> None:
        """Build the child widgets a collapsed group deferred (see defer_collapsed_children).

        Built from the group's params as they are now, so rows added while it was folded
        (a ListGroup grown by a load) arrive with the rest. Does nothing once built.
        """
        if self._children_built:
            return
        self._children_built = True
        self._build_param_widgets(self.group)

    def is_collapsed(self) -> bool:
        """Whether the group widget should be collapsed, because it or its parent is.

        Returns:
            bool: True if the group should be collapsed
        """
        val = self.group.has_state(ChunkFlags.State.COLLAPSED)
        parent = self.group.get_owner()
        if parent and isinstance(parent, ChunkContainerBase):
            val |= parent.has_state(ChunkFlags.State.COLLAPSED)
        return val

    @abstractmethod
    def build_collapsable(self):
        """Build the group widget.

        Raises:
            NotImplementedError: _description_
        """
        raise NotImplementedError

    @abstractmethod
    def update_from_flags(self):
        """Update the widget from the group's flags. Implemented by a subclass.

        Raises:
            NotImplementedError: A subclass does not implement it.
        """
        raise NotImplementedError

    @abstractmethod
    def set_hidden(self, val: bool):
        """Hide or show the widget. Implemented by a subclass.

        Args:
            val (bool): Whether to hide or show the widget

        Raises:
            NotImplementedError: A subclass does not implement it.
        """
        raise NotImplementedError

    @abstractmethod
    def set_enabled(self, val: bool):
        """Enable or disable the widget. Implemented by a subclass.

        Args:
            val (bool): Whether to enable or disable the widget

        Raises:
            NotImplementedError: A subclass does not implement it.
        """
        raise NotImplementedError

    @abstractmethod
    def set_selected(self, val: bool):
        """Show whether the group is selected. Does nothing by default.

        Args:
            val (bool): Whether the group is selected
        """
        pass

    @abstractmethod
    def update_from_state(self):
        """Apply the group's HIDDEN, DISABLED and SELECTED state to the widget.

        A group is disabled only by its own DISABLED state. ParamFlags.OUTPUT means nothing for a
        group, and it shares a bit with GroupFlags.COLLAPSABLE, so testing it here would disable
        every collapsible group's children.
        """
        self.set_hidden(self.group.has_state(ChunkFlags.State.HIDDEN))
        # NB: OUTPUT is a ParamFlags value and has no meaning for a group. Checking it
        # here against the group's GroupFlags mis-fires because ParamFlags.OUTPUT and
        # GroupFlags.COLLAPSABLE share the same bit (2), so every collapsible group
        # read as "output" and disabled all its children. A group is only disabled by
        # its own DISABLED state.
        self.set_enabled(not self.group.has_state(ChunkFlags.State.DISABLED))
        self.set_selected(self.group.has_state(ChunkFlags.State.SELECTED))

    @abstractmethod
    def update_from_layout(self):
        """Apply the group's layout flags. Does nothing by default."""
        pass

    @abstractmethod
    def set_expanded(self, checked: bool):
        """Expand the widget to show its child widgets, or collapse it to hide them.

        Implemented by a subclass.

        Args:
            checked (bool): Whether the group widget should be expanded or not

        Raises:
            NotImplementedError: A subclass does not implement it.
        """
        raise NotImplementedError

    @abstractmethod
    def update_param_label(self, notice, sender: AttributeSender):
        """Correct a child's label in the layout when its name, label or LABELED flag changes.

        If LABELED was unset, the label is removed and the widget spans the row; if it was set,
        the label is added; otherwise only the label text is updated. A UI plugin implements
        this to get labeled widgets.

        Args:
            notice (Tf.Notice): The notice that was sent
            sender (AttributeSender): The attribute that changed
        """
        pass

    @abstractmethod
    def update_label(self, text: str):
        """Update the label of this container.

        Args:
            text (str): The new label to display
        """
        pass

    @abstractmethod
    def supports_widget(self, widget: Any) -> bool:
        """Whether a widget belongs to this UI plugin's toolkit.

        A Qt plugin, for example, returns ``isinstance(widget, QtWidgets.QWidget)``.

        Args:
            widget (Any): The widget to check

        Raises:
            NotImplementedError: A subclass does not implement it.

        Returns:
            bool: True if the widget is supported by the current ui plugin
        """
        raise NotImplementedError

    @abstractmethod
    def add_widget(self, widget: ChunkContainerWidgetBase | ChunkParamWidgetBase, label: str | None = None):
        """Add a child param's widget to the group's layout. Implemented by a subclass.

        Called after the param has been added to the group.

        Args:
            widget (ChunkContainerWidgetBase | ChunkParamWidgetBase): The widget to add
            label (str, optional): An optional label of the widget. Defaults to None.

        Raises:
            NotImplementedError: A subclass does not implement it.
        """
        raise NotImplementedError

    def _name_changed(self, notice, sender):
        self.update_label(sender.value)

    def _layout_changed(self, notice, sender):
        self.update_from_layout()

    def _disconnect_callbacks(self):
        """Revoke all notice subscriptions held by this widget.

        Must be called when the widget is torn down. The host (Qt) may destroy the
        underlying C++ object while the Python wrapper -- and therefore its notice
        subscriptions -- stays alive, so without this a later notice would invoke a
        method on a deleted object (e.g. ``setHidden`` on a dead ChunkWidget).
        """
        for conn in self._callbacks:
            try:
                conn.disconnect()
            except Exception:
                pass
        self._callbacks.clear()

    def _group_deleted(self, ref):
        self._disconnect_callbacks()
        self.delete_self()

    def _delete_self(self, notice, sender):
        if sender is not self.group:
            return

        self.group_widgets.clear()
        self.param_widgets.clear()

        self._disconnect_callbacks()
        self.delete_self()

    def _param_added_callback(self, notice, sender: GroupT):
        if not self._children_built:
            return  # built with everything else when the group is first expanded
        h = notice.data
        if not h:
            return
        param = None

        if isinstance(self.group, ChunkListGroupBase):
            param = self.group.get_my_params()[-1]
        else:
            param = self.group.get_param(h)

        if not param:
            return

        self._add_param(param)

    def _param_removed_callback(self, notice, sender: GroupT):
        h = notice.data
        if not h:
            return

        if isinstance(h, ChunkParamBase):
            if wid := self.param_widgets.get(h):
                self.remove_widget(wid)

        elif isinstance(h, ChunkContainerBase):
            if wid := self.group_widgets.get(h):
                self.remove_widget(wid)

    def _state_changed(self, notice, sender):
        if notice.data.get_owner() == self.group:
            try:
                self.update_from_state()
            except RuntimeError:
                # Host C++ object was already destroyed but this widget's subscription
                # outlived it (stale widget from a panel rebuild). Self-heal by revoking.
                self._disconnect_callbacks()

    def _add_param_widget(self, param: ChunkParamBase, group: ChunkContainerBase | None = None, list_index=0):
        is_output = param.has_flag(ChunkFlags.ParamFlags.OUTPUT)
        t = param.evaluate_type()
        # MATRIX joins NONE as a type that draws nothing: sixteen numbers have no obvious
        # widget, and every use so far is data a chunk stores rather than something anyone
        # edits by hand. Listed here rather than left to fall through the factory because
        # the fallback there logs a missing-mapping warning, which would be wrong -- the
        # mapping is absent on purpose. Drop it from this tuple the day a matrix widget
        # exists and it will start drawing.
        if t in (ChunkFlags.ParamType.NONE, ChunkFlags.ParamType.MATRIX):
            return

        widget: ChunkParamWidgetBase | None
        # Custom widget is created and managed externally
        if t == ChunkFlags.ParamType.CUSTOM and param.custom_widget and self.supports_widget(param.custom_widget):
            # If the widget already has a parent (displayed in another panel),
            # create a fresh instance so both panels get their own widget.
            existing = param.custom_widget
            if hasattr(existing, 'parent') and callable(existing.parent) and existing.parent() is not None:
                widget = type(existing)(param)
            else:
                widget = existing
        else:
            if not self.factory.has_mapping(t):
                logger.warning("Missing widget mapping for param %s", param.name)
                return

            # Create a widget from the factory based on the param.get_type()
            widget = self.factory.create_widget(param)

        if not widget:
            return

        if is_output:
            widget.set_enabled(False)

        self._callbacks.extend(
            [
                chunk_notice.NoticeConnection(
                    self.update_param_label,
                    chunk_notice.ChunkNoticeAlias.ATTRIBUTE_CHANGED,
                    param.get_attribute_sender("name"),
                ),
                chunk_notice.NoticeConnection(
                    self.update_param_label,
                    chunk_notice.ChunkNoticeAlias.GROUP_CHANGED,
                    param.get_attribute_sender("name"),
                ),
            ]
        )

        if group is not None:
            layout = self._add_group_layout(group)
        else:
            layout = self

        self.param_widgets[param.get_hash()] = widget

        # An output is always named: it is a result to read, and a greyed field with no name
        # reads as a broken control. Most outputs are declared with flags=OUTPUT alone, which
        # replaces the LABELED a Slider has by default. Not a Label, whose label is already its
        # placeholder text, nor a part of an output vector, which the vector names.
        names_output = (is_output and t != ChunkFlags.ParamType.LABEL
                        and not isinstance(self.group, ChunkVectorBase))
        if param.has_flag(ChunkFlags.ParamFlags.LABELED) or names_output:
            layout.add_widget(widget, param.get_label())
        else:
            layout.add_widget(widget)

        return widget

    def _add_group_layout(self, group: ChunkContainerBase) -> ChunkContainerWidgetBase:
        container = self.group_widgets.get(group, None)
        if not container:
            container = self.__class__.__new__(self.__class__)
            container.__init__(group, parent=self)  # type: ignore
            self.add_widget(container)
            self.group_widgets[group.get_hash()] = container

        return container

    def _build_param_widgets(self, group: ChunkContainerBase):
        for param in group.get_my_params():
            self._add_param(param)

    def _add_param(self, param: ChunkCommon):

        if isinstance(param, ChunkContainerBase):
            self._add_group_layout(param)
        if isinstance(param, ChunkParamBase):
            self._add_param_widget(param)


#####################
# FIELD TRANSFORMER #
#####################




class ChunkHash(Protocol):
    """Protocol for a hashable chunk object."""

    @override
    def __hash__(self) -> int: ...
    @override
    def __eq__(self, value: object, /) -> bool: ...


_ROUTE_REF = object()      # look on the param mirrored first
_ROUTE_VALUE = object()    # the proxy's own value, resolved
_MISSING_ATTR = object()
_PROXY_ROUTES: dict = {}   # attribute name -> its route, or the proxy's own name to read
_PROXY_OWN = {"raw_value": "_value", "iter_hierarchy": "_iter_hierarchy", "get_my_params": "_get_my_params",
              "get_params": "_get_params", "get_param": "_get_param",
              "get_attribute_sender": "_get_attribute_sender", "_param_died": "_param_died",
              "request_delete": "request_delete", "_dag_node": "_dag_node", "_callbacks": "_callbacks",
              "_blocked": "_blocked", "_expression_connections": "_expression_connections"}


def _proxy_route(name: str):
    """Where ProxyParam reads name: the proxy's own attribute (its name), or a route."""
    if name == "value":
        return _ROUTE_VALUE
    if name in _PROXY_OWN:
        return _PROXY_OWN[name]
    if name != "__class__" and hasattr(chunk_notice.ChunkNoticePropagator, name):
        return name   # the propagator's machinery is the proxy's own
    if name in ("children", "_children"):
        return "_children"
    if name.endswith("_param_ref"):
        return name
    return _ROUTE_REF


class ProxyParam(chunk_notice.ChunkNoticePropagator):
    """A param that stands in for a concrete one, holding only its own value and children.

    The proxy stores a unique value, and unique children if the param is a group. That is
    what list rows need: one original group dictates the content of every row, and each row
    holds its own values. Any attribute except 'value' can be changed on the original, and
    the proxies follow.

    The proxy has its own hash; the original is its param_ref. ChunkCommon's _hashable
    attribute is not overridden, so ProxyParam._hashable evaluates to the referenced HashVal.

    Args:
        param (ChunkCommon): The chunk object to stand in for
    """

    def __init__(self, param: ChunkCommon, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.__hashable = HashVal()
        self.__param_ref = weakref.ref(param, self._param_died)
        self._expression_connections: list = []

        if isinstance(param, ChunkParamBase):
            self._value = param.value
            self.__value_sender = AttributeSender(self, "value", param.get_attribute_sender("value").alias)
        else:
            self._value = None
            self.__value_sender = None

        # A ProxyParam mirrors its template's non-value attribute changes via this
        # dependency, but must not be pulled into the template's graph_id: set_graph_id
        # merges the *established* side into whichever DagGraphID it's called with, and a
        # freshly-constructed proxy's root would otherwise become the new root for the
        # whole tab it was just added to, orphaning that tab's graph_XXXX layer.
        self.get_dag_node()._part_of_graph = False
        self.add_dependency(param)

        self._children = NameSyncedContainer()

        if isinstance(param, ChunkContainerBase):
            self._children.set_owner(self)
            self._children = NameSyncedContainer.create_proxy(param.children, self._children)

            self.add_callback(self._ref_child_added, param, notice_alias=chunk_notice.ChunkNoticeAlias.PARAM_ADDED)
            self.add_callback(self._ref_child_removed, param, notice_alias=chunk_notice.ChunkNoticeAlias.PARAM_REMOVED)


    def _ref_child_added(self, notice, sender):
        if isinstance(notice.data, ChunkParamBase):
            self._children.add(ProxyParam(notice.data))

    def _on_row_ref_changed(self, notice=None, sender=None):
        """A param this row's expression reads changed: announce the row's new value."""
        self.__value_sender.old_value = self._value
        self.__value_sender.execute()

    def _resolved_value(self) -> Any:
        """The row's value, with an expression resolved the way the template resolves its own."""
        raw = self._value
        if isinstance(raw, str) and chunk_utils.has_expression(raw):
            return self._param_ref._resolve_expression_string(raw)
        return raw

    def _ref_child_removed(self, notice, sender):
        if isinstance(notice.data, ChunkCommon):
            p = None
            for param in self._children.get_my_params():
                if isinstance(param, ProxyParam) and param._param_ref == notice.data:
                    p = param
                    break
                if param == notice.data:
                    p = param
                    break

            if not p:
                raise ReferenceError("Could not find ref child")

            # By _hashable, the key the child is filed under: a ProxyParam forwards
            # _hashable to the param it mirrors but hashes as itself, so deleting by the
            # object looked under the wrong key, found nothing, and the row kept a param
            # its template had dropped.
            del self._children[p._hashable]

    def _param_died(self, ref):
        self.request_delete()

    @property
    def _param_ref(self):
        if param := self.__param_ref():
            return param
        raise ReferenceError("Reference to param is dead")

    @override
    def __eq__(self, value: object) -> bool:
        return self.__hashable == value

    @override
    def __hash__(self) -> int:
        return self.__hashable.__hash__()

    def _get_my_params(self):
        return self._children.get_my_params()

    def _get_params(self):
        return self._children.get_params()

    def _get_param(self, *args, **kwargs):
        return self._children.get_param(*args, **kwargs)

    def _iter_hierarchy(self, level=0):
        yield level, self
        for p in self._get_my_params():
            if isinstance(p, ChunkGroupBase):
                yield from p.iter_hierarchy(level + 1)
            else:
                yield level + 1, p

    def _get_attribute_sender(self, name):
        if name == "value":
            return self.__value_sender
        return self._param_ref.get_attribute_sender(name)

    @override
    def get_notice_alias(self) -> chunk_notice.ChunkNoticeAlias:
        return self._param_ref.get_notice_alias()

    @override
    def request_delete(self):
        self._children.clear()
        self._children.set_owner(None)

        if self.__param_ref():
            # If the parameter is alive, we should send
            owner = self.get_owner()
            if owner and isinstance(owner, NameSyncedContainer):
                # Owner is a NameSyncedContainer, pop it from the container. When successfully removed,
                # the container will send PARAM_REMOVED with it's owning ChunkContainerBase as sender.
                owner.send_removed(self)

        self.set_owner(None)

    @override
    def data_changed(self, notice: chunk_notice.ChunkNotice | None = None) -> chunk_notice.ChunkNotice | None:
        if not notice or not (res := super().data_changed(notice)):
            return None

        if notice.data == self._param_ref:
            for alias, prop in notice.data.get_dag_node().iter_changes():
                self.send_self(alias, prop)
        return res

    @override
    def send_self(
        self, alias: chunk_notice.ChunkNoticeAlias | None = None, data: Any = None
    ) -> chunk_notice.ChunkNotice | None:

        if not (res := super().send_self(alias, data)):
            return None

        if alias is None:
            alias = self.get_notice_alias()

        if alias is chunk_notice.ChunkNoticeAlias.ATTRIBUTE_CHANGED:
            # Run all methods connected to the reference param, with self as
            # sender. This is possibly idiotic
            notice_class = chunk_notice.get_notice(alias)
            if issubclass(notice_class, chunk_notice.ChunkNotice):
                notice = notice_class(self.get_notice_data())
            else:
                notice = notice_class()

            for conn in self._param_ref.get_callbacks():
                conn.handle_callback(notice, self)
        return res

    @override
    def __getattribute__(self, name: str) -> Any:
        # Where name is looked up depends only on name: _proxy_route finds that once, then
        # it is a dict hit (rows read through here on every cook, millions of times a drag).
        route = _PROXY_ROUTES.get(name)
        if route is None:
            route = _PROXY_ROUTES[name] = _proxy_route(name)
        if route is _ROUTE_REF:
            # The param mirrored, for what it has; else the proxy's own.
            try:
                found = getattr(super().__getattribute__("_param_ref"), name, _MISSING_ATTR)
            except ReferenceError:
                found = _MISSING_ATTR
            if found is not _MISSING_ATTR:
                return found
            return super().__getattribute__(name)
        if route is _ROUTE_VALUE:
            # The proxy's own value, not the template's default -- with an expression
            # (a wire from another chunk) resolved, as the template's own value is.
            return super().__getattribute__("_resolved_value")()
        return super().__getattribute__(route)

    @override
    def __setattr__(self, name: str, value: Any) -> None:
        # All attributes except 'owner' and 'value' are proxied, meaning we set the attributes
        # back on to the parameter we're proxying.

        if name != "__class__" and hasattr(chunk_notice.ChunkNoticePropagator, name):
            return super().__setattr__(name, value)

        if name in ["_dag_node", "_callbacks", "_blocked", "_expression_connections"]:
            return super().__setattr__(name, value)

        if name == "children":
            return super().__setattr__("_children", value)

        if name == "value" and self.__value_sender:
            # Instead of setting the value on the param, we intercept and store the value on the
            # proxy itself. This will propagate the notices through the correct channel instead
            # of through the original param ownership channel.
            self.__value_sender.old_value = self._value
            self._value = value
            self._expression_connections = self._param_ref._listen_to_expression_refs(
                value, self._on_row_ref_changed
            )
            # A list-group row (e.g. Sublayer's imports:sublayer_path) is a ProxyParam, so
            # _load_wire_inputs' bulk restore reaches this setattr directly -- not through
            # ChunkBase.value_changed, the only place chunk_notice._loading_stage is normally
            # checked (see its own guard). Without this, restoring a row's saved value would
            # fire a real, immediate ATTRIBUTE_CHANGED here during the bulk load, re-executing
            # the whole downstream chain once per row. load_chunks' own "trigger the DAG solve
            # for root nodes" pass still runs once everything is restored (see the layer
            # pre-registration above the re-sort pass in _add_prim_mods), so this skips only
            # the early, repeated execute() calls, not the real one.
            if not chunk_notice._loading_stage:
                self.__value_sender.execute()
            return

        try:
            if not name.endswith("_param_ref") and hasattr(self._param_ref, name):
                return setattr(self._param_ref, name, value)
        except (ReferenceError, AttributeError):
            pass
        return super().__setattr__(name, value)


class NameSyncedContainer(Generic[ChunkT], chunk_notice.ChunkNoticePropagator):
    """The container holding a chunk object's children, indexed by hash and by name.

    Both maps are ChainMaps that also reach every nested NameSyncedContainer, so a nested
    child is found without iterating the hierarchy. The get_* methods search nested
    containers too; the get_my_* methods only this one.

    params maps a hash to a ChunkCommon. ChunkCommon objects hash by their uuid, so a param
    can be looked up by the object itself or by obj._hashable; where a lookup is typed as
    taking a HashVal (get_param(), get_my_param()), passing the object works the same.

    names maps each param's current (mutable) name to its hash, for fast lookup by name. It
    must be kept up to date whenever a name changes, which is why this class is a
    ChunkNoticePropagator: it sits in the object hierarchy and updates the mapping when a
    name changes.

    Anything added with add() gets this container as its owner, so a chunk object holding
    one should own the container and never manage its params' ownership itself. The
    container sends no notices of its own; it only propagates its children's.
    """

    #: Bumped whenever any container anywhere gains or loses a chunk, so a walk of the whole
    #: hierarchy (SceneSender.get_chunks) can be reused until one moves. Not for params: a
    #: chunk being built adds dozens, and none of them changes which chunks there are.
    generation: int = 0
    #: Bumped whenever any container anywhere gains or loses a param (a chunk, a group, a
    #: list's row and its fields too), so a walk of a chunk's params can be kept until one
    #: does (skip_cook.input_paths, key_bake.keyed_params, a list's row fields).
    params_generation: int = 0

    def __init__(self):
        super().__init__()

        self._last_added: HashVal | None = None
        self._last_removed: HashVal | None = None

        self._params: ChainMap[ChunkHash, ChunkT] = ChainMap()
        self._names: ChainMap[str, ChunkHash] = ChainMap()

        self._reserved_names: dict[str, int] = {}

    def get_valid_child_name(self, orig_name: str, reserved_names: set[str]) -> str:
        """A unique form of orig_name, numbered so it does not clash with reserved_names.

        Args:
            orig_name (str): The name to make valid
            reserved_names (set[str]): The names already taken. The new name is added to it, so
                a group nested inside an already created group gets a unique name too

        Returns:
            str: a unique name
        """
        suffix = ""

        if m := re.match("(.*?)([0-9]+)$", orig_name):
            orig_name = m.group(1)
            suffix = m.group(2)
        # Resumed from this prefix's own last try, not always 1: adding the Nth unnamed
        # "Cube" restarted the scan from "Cube1" every time, an O(n) search repeated n
        # times. _reserved_names is only ever a starting guess -- the loop below still
        # checks reserved_names itself, so a gap (an explicit "Cube7" out of order) is
        # still found and never skipped past.
        idx = int(suffix) if suffix else self._reserved_names.get(orig_name, 1)

        max_iter = 1000

        name = orig_name + suffix

        # Capped on tries, not on the number: a name ending in 1000 or more (Cube1000, or a
        # uuid's hex) started past the cap and failed on its first clash.
        for _ in range(max_iter):
            if name not in reserved_names:
                if not suffix:
                    # idx is already the next suffix to try: the loop moved past the
                    # one just returned (or left it at its start, for the bare name).
                    self._reserved_names[orig_name] = idx
                return name
            name = orig_name + str(idx)
            idx += 1
        raise RuntimeError(f"Failed to resolve name, loop exceeded {max_iter} iterations")

    def __copy__(self):
        """A new container holding copies of this one's direct children, and its callbacks."""
        copied = NameSyncedContainer()

        for param in self._params.maps[0].values():
            copied.add(copy.copy(param))

        copied._copy_callbacks(self)
        return copied

    def empty(self):
        """Whether the container holds nothing."""
        return not bool(self._params)

    def __contains__(self, obj: ChunkCommon | ProxyParam) -> bool:
        """Whether obj is held here or anywhere nested, by identity (its hash).

        The nested hierarchy is not materialised -- see resolve_new_param for why that matters.

        Args:
            obj: The chunk object.

        Returns:
            True if it is held.
        """
        return obj.get_hash() in self._params



    @override
    def get_notice_data(self) -> Self:
        return self

    def clear(self):
        """Clear all children from this container.

        The children are not deleted explicitly, as references to them may be held elsewhere,
        but in practice they are, because other objects should only hold weakrefs to params.
        """
        self._names.clear()
        self._params.clear()
        # ChainMap.clear() empties only the first map: the nested children's stay in the
        # chain, findable by name though nothing here holds them any more.
        del self._names.maps[1:]
        del self._params.maps[1:]
        NameSyncedContainer.generation += 1
        NameSyncedContainer.params_generation += 1

    def add(self, obj: ChunkT | ProxyParam, send=True):
        """Add a chunk object to this container, which becomes its owner.

        The object is stored in params and its name in names, so it can be found with
        get_param() and get_by_name(). The container maintains the name-to-object relationship,
        so never add to params or names directly; use this.

        If the object is a ChunkContainerBase, its children are chained into this container's
        maps, which gives fast access to nested params.

        Args:
            obj (ChunkCommon | ProxyParam): The object to add. Nothing is done to avoid
                duplication across layers.
            send (bool, optional): Send PARAM_ADDED for it. Defaults to True.
        """
        # Append child the object + name to the first layer of the ChainMaps
        self._params.maps[0][obj.get_hash()] = obj  # type: ignore
        self._names.maps[0][obj.name] = obj.get_hash()
        NameSyncedContainer.params_generation += 1
        if isinstance(obj, ChunkBase):
            NameSyncedContainer.generation += 1

        # Mark self as the owner of the added obj as we need to be notified when the object changes
        obj.set_owner(self)

        if send:
            self.send_added(obj)

    def add_nested(self, nested: NameSyncedContainer[ChunkT]):
        """Appends nested params to the ChainMap. This allows for fast lookups across the layers.

        Args:
            nested ("NameSyncedContainer[ChunkT]"): The nested params to add
        """
        self._params.maps.append(nested._params)
        self._names.maps.append(nested._names)

    def remove_nested(self, nested: NameSyncedContainer[ChunkT]):
        """Take a removed child's params out of the lookup chain again; see add_nested.

        Without this a group that was removed stayed findable by name: a chunk that rebuilds
        a group (mtlx_shader, when it cooks its definition's inputs) had get_param("base_color")
        and scene.set() find the old group's param first, an orphan no cook reads, so the
        value set went nowhere.
        """
        for chain, mapping in ((self._params, nested._params), (self._names, nested._names)):
            chain.maps[1:] = [m for m in chain.maps[1:] if m is not mapping]

    @staticmethod
    def create_proxy(source: NameSyncedContainer, target: NameSyncedContainer):
        """Fill `target` with a ProxyParam for each of `source`'s direct children.

        Args:
            source: The container to mirror.
            target: The container to fill.

        Returns:
            `target`.
        """
        for param in source.get_my_params():
            proxy = ProxyParam(param)
            target.add(proxy)
        return target

    @override
    def data_changed(self, notice: chunk_notice.ChunkNotice | None = None) -> chunk_notice.ChunkNotice | None:
        # Override to reflect any changes on the children in this ds. Used to update the names when a name changes
        if notice and (p := notice.data):
            if isinstance(p, AttributeSender) and p.name == "name" and p.old_value in self._names.maps[0]:
                self.name_changed(p.old_value)  # type: ignore

        return super().data_changed(notice)

    @override
    def get_notice_alias(self) -> chunk_notice.ChunkNoticeAlias:
        # We are only interested in hijacking data_changed, and should not send any signals.
        return chunk_notice.ChunkNoticeAlias.NONE

    def name_changed(self, old_name: str):
        """Re-key a renamed child in this level's names map.

        The entry for old_name is replaced by the object's new name, so the child is found by
        its new name and no longer by its old one::

            c = chunk.Slider("A")
            g = chunk.Group("group")
            g.add_param(c)
            assert g.get_param("A") is not None

            c.name = "B"
            assert g.get_param("B") is not None and g.get_param("A") is None

        Args:
            old_name (str): The name the object was mapped under

        Raises:
            ValueError: The old_name was not found
        """
        NameSyncedContainer.params_generation += 1
        # Only look for names on the first layer. Groups are responsible for their respective layers
        mapping = self._names.maps[0]

        if old_name in mapping:
            idx = mapping.pop(old_name)
            if obj := self.get_param(idx):
                mapping[obj.name] = idx
        else:
            raise ValueError(f"Failed to update old name {old_name} in container")

    @overload
    def get_param(self, key: ChunkHash | str) -> ChunkT | None: ...

    @overload
    def get_param(self, key: ChunkHash | str, predicate: Predicate[ValueT] | None) -> ValueT: ...

    def get_param(
        self, key: ChunkHash | str, predicate: Predicate[ValueT] | None = None
    ) -> ChunkT | None | ValueT:
        """Find a param by hash, by object, or by name or dotted path.

        A string that is a path to a param, such as aChunk.aGroup.aParam, finds the param at
        that path; a bare name finds the first param with that name.

        Args:
            key: A ChunkCommon (it hashes to its HashVal), a HashVal, or a name or path.
            predicate: Only return the param if it matches this.

        Returns:
            ChunkCommon | None: The param, or None if not found
        """
        if isinstance(key, str):
            res = self.get_by_name(key)
        else:
            res = self._params.get(key)

        if predicate is None:
            return res

        if not predicate(res):
            raise ValueError(f"get_param predicate {predicate} failed for parameter {key}")
        return res

    @overload
    def get_by_name(self, name: str) -> ChunkT | None: ...

    @overload
    def get_by_name(self, name: str, predicate: Predicate[ValueT] | None) -> ValueT: ...

    def get_by_name(self, name: str, predicate: Predicate[ValueT] | None = None) -> ChunkT | None | ValueT:
        """Find a param by name, or by a dotted path through nested groups.

        For example::

            my_chunk.get_param("groupA.groupB.slider")

        Args:
            name: The name or dotted path.
            predicate: Only return the param if it matches this.

        Returns:
            ChunkCommon | None: The param, or None if not found
        """
        if "." in name:
            hierarchy = name.split(".")
            cm: ChainMap = self._names
            idx = 0
            g = hierarchy[0]

            while idx < len(hierarchy) - 1:
                if g not in cm:
                    return None

                # The group g names, at this level or below it: a bare name finds a param at any
                # depth, so a path can start at a group inside another ('rows.1.value' for a list
                # in a group). Taking only this level's own names never moved on from one below.
                grp = self._params.get(cm[g])
                if not grp or not isinstance(grp, ChunkContainerBase):
                    raise NameError(f"Could not find param {name}. {g} is not a container type parameter")

                # Then look for the next name among the group's own children.
                cm = grp.children._names
                idx += 1
                g = hierarchy[idx]

            if key := cm.get(g):
                res = self._params.get(key)
                if not predicate or predicate(res):
                    return res
                raise ValueError(f"get_by_name predicate {predicate} failed for parameter {key}")

        if key := self._names.get(name):
            res = self.get_param(key)
            if not predicate or predicate(res):
                return res
            raise ValueError(f"get_by_name predicate {predicate} failed for parameter {key}")

    def get_my_names(self) -> tuple[str, ...]:
        """Get the names at this level only.

        Returns:
            tuple[str, ...]: The param names of this level
        """
        return tuple(self._names.maps[0].keys())

    @overload
    def get_params(self) -> tuple[ChunkT, ...]: ...

    @overload
    def get_params(self, predicate: Predicate[ValueT] | None) -> tuple[ValueT, ...]: ...

    def get_params(self, predicate: Predicate[ValueT] | None = None) -> tuple[ChunkT, ...] | tuple[ValueT, ...]:
        """Get every param at this level and all nested levels.

        Args:
            predicate: Only return params matching this.

        Returns:
            tuple[ChunkCommon, ...]: The params
        """
        ps = self._params.values()

        if not predicate:
            return tuple(ps)
        return tuple(filter(predicate, ps))

    @overload
    def get_my_params(self) -> tuple[ChunkT, ...]: ...
    @overload
    def get_my_params(self, predicate: Predicate[ValueT] | None) -> tuple[ValueT, ...]: ...

    def get_my_params(self, predicate: Predicate[ValueT] | None = None) -> tuple[ChunkT, ...] | tuple[ValueT, ...]:
        """Get the params at this level only.

        Args:
            predicate: Only return params matching this.

        Returns:
            tuple[ChunkCommon, ...]: The params
        """
        ps = self._params.maps[0].values()
        if not predicate:
            return tuple(ps)
        return tuple(filter(predicate, ps))

    def send_added(self, obj: ChunkCommon | ProxyParam):
        """Sends a PARAM_ADDED notice with the new obj as notice data and owner as the sender.

        Args:
            obj (ChunkCommon | ProxyParam): the new parameter
        """
        self._last_added = obj._hashable

        if owner := self.get_owner():
            owner.send_self(chunk_notice.ChunkNoticeAlias.PARAM_ADDED, obj)

    def send_removed(self, obj: ChunkCommon | ProxyParam):
        """Sends a PARAM_REMOVED notice with the new obj as notice data and owner as the sender.

        Args:
            obj (ChunkCommon | ProxyParam): the removed parameter
        """
        self._last_removed = obj._hashable
        if owner := self.get_owner():
            owner.send_self(chunk_notice.ChunkNoticeAlias.PARAM_REMOVED, obj)

    def __delitem__(self, key: ChunkHash):
        """Remove a child, sending PARAM_REMOVED and releasing its ownership."""
        if obj := self.get_param(key):
            # send_removed uses obj.send_self(). For this reason, we need to call send_remove before set_owner(None),
            # as send_self() will propagate the notice to the owners
            self.send_removed(obj)

            # obj.name can drift from the name-map key (a rename or a partially-applied clone can
            # desync the map). Remove the entry by matching value (the key) and fall back to name,
            # popping defensively so delete never crashes with a KeyError.
            names0 = self._names.maps[0]
            if names0.get(obj.name) == key:
                del names0[obj.name]
            else:
                for nm in [n for n, k in list(names0.items()) if k == key]:
                    del names0[nm]
            self._params.maps[0].pop(key, None)
            nested = getattr(obj, "children", None)
            if isinstance(nested, NameSyncedContainer):  # a group or a chunk: its params go too
                self.remove_nested(nested)
            NameSyncedContainer.params_generation += 1
            if isinstance(obj, ChunkBase):
                NameSyncedContainer.generation += 1

            if obj.get_owner() == self:
                obj.set_owner(None)

    def pop(self, key: ChunkHash) -> ChunkCommon | None:
        """Remove and return the child at key.

        Args:
            key (ChunkHash): The chunk object to remove

        Returns:
            ChunkCommon | None: The removed object, or None if it is not here
        """
        obj = self.get_param(key)
        if obj:
            del self[obj]
            return obj


######################
# CHUNK BASE CLASSES #
######################


@attrs.frozen
class HashVal:
    """The unique identity of a chunk object, created from a uuid4.

    Every ChunkCommon holds one.
    """

    @staticmethod
    def generate_key() -> int:
        """Generate a new uuid value to hash by. For internal use."""
        return uuid.uuid4().int  # type: ignore

    _uuid: int = attrs.field(
        factory=generate_key,
        init=False,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    @override
    def __hash__(self) -> int:
        return hash(self._uuid)

    @override
    def __eq__(self, value: object) -> bool:
        return hash(self) == hash(value)

    def __copy__(self):
        # Should never be called, but just in case...
        # Copying this class should result in a new key
        """A new HashVal with a fresh key: a copy of an identity is a different identity."""
        cls = self.__class__
        c = cls.__new__(cls)
        c.__init__()
        return c


def group_parent_path(group) -> str:
    """The prim path a group sits under: what decides which groups are its siblings.

    A restored group knows its own prim path. A group being created does not yet, so it
    takes its parent group's path, or the /chunks scope for one with no parent.
    """
    path = getattr(group, "prim_path", None)
    if path:
        return path.rsplit("/", 1)[0] or "/"
    ref = getattr(group, "_parent_context", None)
    parent = ref() if ref else None
    return (getattr(parent, "prim_path", None) or chunk_naming.CHUNKS_ROOT) if parent else chunk_naming.CHUNKS_ROOT


class ChunkCommon(AttributesBase):
    """Base class for all chunk objects, holding the attributes every one of them supports.

    Not instantiated directly; concrete classes inherit from it.

    Attributes:
        name: The name of the chunk object
        label: An optional label to display in the ui
        tooltip: A description of the chunk object
        icon: A path to an image to use as icon, or the name of a built-in icon
            (usd_chunks/resources/icons/node/<name>.svg)
        user_data: A dict of arbitrary data to store on the param
        layout: Flags for setting the layout of the chunk object in the UI
        state: The current state
        flags: Some implementation specific flags. Unused by default
    """

    # Please do not mutate!
    _hashable: HashVal = attrs.field(
        init=False,
        factory=HashVal,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    # Name for the chunk object
    name: str = attrs.field(default="")

    # Explicit label (nice name). Will be derived from name if not set
    label: str | None = attrs.field(default="")
    tooltip: str | None = attrs.field(default="")
    icon: str | None = attrs.field(default="")  # Path to icon

    # Hold custom data which is not used directly by the chunk
    user_data: dict[str, Any] = attrs.field(factory=dict, repr=False)

    # Orientation of the widget, respected if relevant
    layout: ChunkFlags.LayoutFlags = attrs.field(default=ChunkFlags.LayoutFlags.VERTICAL)

    # State flags of the param - hidden, collapsed, disabled
    state: ChunkFlags.State = attrs.field(
        default=ChunkFlags.State.NONE,
        metadata=AttributeMetadata(sender_alias=chunk_notice.ChunkNoticeAlias.STATE_CHANGED),
    )

    # Type specific flags, can be used for setting custom flags.
    flags: IntFlag = attrs.field(
        default=0,
        metadata=AttributeMetadata(sender_alias=chunk_notice.ChunkNoticeAlias.FLAGS_CHANGED),
    )  # type: ignore

    # Hold a weakref to the owning chunk for faster access to it, without having to traverse the
    # hierarchy
    _chunk_parent: weakref.ReferenceType | None = attrs.field(
        default=None, init=False, metadata=AttributeMetadata(send_mode=SendMode.NO_SEND)
    )

    # Set once, on the clone chunk_stage.loft_param_to_context/_restore_lofted_params
    # produces -- a static marker, not a live link to the source chunk (there is no live
    # link; label is a one-time default, see loft_param_to_context). Its only job is
    # letting the params panel offer "Rename..." for a lofted param specifically, rather
    # than for every param generally.
    _lofted: bool = attrs.field(
        default=False, init=False, metadata=AttributeMetadata(send_mode=SendMode.NO_SEND)
    )

    def get_identifier(self) -> str:
        """A dotted path from the top-most owner to this object, e.g. MyChunk.SomeGroup.MyParam.

        Returns:
            str: The string identifier for this chunk object
        """
        names = [self.name]
        owner = self.get_owner()
        while owner:
            if isinstance(owner, ChunkCommon):
                names.append(owner.name)
            owner = owner.get_owner()
        return ".".join(reversed(names))

    def get_chunk(self) -> ChunkBase | None:
        """Get the owning Chunk if it exists.

        Returns:
            ChunkBase | None: The chunk that owns this object
        """
        if self._chunk_parent is None or self._chunk_parent() is None:
            owner = self.get_owner()
            while owner and not isinstance(owner, ChunkBase):
                owner = owner.get_owner()

            if not owner:
                return None
            self._chunk_parent = weakref.ref(owner)

        return self._chunk_parent()

    def get_layer_identifier(self) -> str:
        """Get the layer identifier used by the ChunkLayerManager.

        Returns:
            str: the layer identifier for this param
        """
        if c := self.get_chunk():
            name = c.name
            val = str(hash(c))
        else:
            name = self.name
            val = str(hash(self))

        return f"{name}_{val}"

    @override
    def get_logger(self) -> logging.Logger:
        if not self._logger:
            self._logger = logging.getLogger(f"usd_chunks.{self.__class__.__name__}.{self.name}")
        return self._logger

    @override
    def is_blocked(self) -> bool:
        v = self.has_state(ChunkFlags.State.DISABLED)
        return v or super().is_blocked()

    def get_hash(self) -> HashVal:
        """Get the HashVal of this chunk object.

        Useful for storing the object in a hash map without holding a reference to it.

        Returns:
            HashVal: The hash value of this object
        """
        return self._hashable

    def get_edit_context(self) -> Sdf.Layer | None:
        """The layer to author this object's stage edits in: its chunk's layer.

        Every param uses the layer of the nearest ChunkBase above it, rather than a layer of its
        own::

            with Usd.EditContext(stage, param.get_edit_context()):
                ...  # modify the stage

        Returns:
            Sdf.Layer | None: The layer, or None when the layer manager is not initialized or
            the layer is muted
        """
        if not chunk_registry.ChunkLayerManager().initialized:
            return

        if c := self.get_chunk():
            layer = chunk_registry.ChunkLayerManager().get_or_create_layer(c)
            # A diff cook running: its scratch layer, which stands in for the chunk's own.
            # Asked for all the same: asking is what places the layer under its Edit Target.
            if (scratch := chunk_cook.cooking_into(c)) is not None:
                return scratch
            if layer and layer.IsMuted():
                return None
            return layer

    @override
    def convert_attr(self, attr: attrs.Attribute, val: Any) -> Any:
        if attr.name == "name":
            return self._unique_among_siblings(re.sub(r"\W+", "", str(val))[0:100])

        ftype = field_type(type(self), attr)
        if inspect.isclass(ftype) and issubclass(ftype, Enum):
            if val is not None and not isinstance(val, ftype):
                try:
                    return ftype(val)
                except TypeError:
                    return val

        return super().convert_attr(attr, val)

    def _unique_among_siblings(self, name: str) -> str:
        """name, numbered like add_param numbers a new child if a sibling already holds it.

        A rename went straight through: two siblings then shared a name, the container's
        name map pointed only at the renamed one, and for a chunk the prim move onto the
        sibling's path raised -- the Qt graph's "Rename chunk" with a name already in use.
        """
        try:
            owner = self.get_owner()
            current = self.name
            own_key = self.get_hash()
        except AttributeError:
            return name  # still being constructed: add_param numbers it when it is added
        if not isinstance(owner, NameSyncedContainer) or not name or name == current:
            return name
        taken = owner._names.maps[0]
        if self.has_flag(ChunkFlags.GroupFlags.CONTEXT) and hasattr(self, "_parent_context"):
            # A group sits in the scene's flat container next to every other group, but it
            # is unique by prim path: only the groups under the same parent prim are its
            # siblings (group_parent_path).
            home = group_parent_path(self)
            taken = {
                other.name: other.get_hash() for other in owner.get_my_params()
                if other.has_flag(ChunkFlags.GroupFlags.CONTEXT) and group_parent_path(other) == home
            }
        if name in taken and taken[name] != own_key:
            return owner.get_valid_child_name(name, set(taken))
        return name

    @override
    def validate_attr(self, attr: attrs.Attribute, val: Any) -> bool:
        # Called when a attrs.field is modified. Should raise ValueError if the validation fails
        if attr.name in ["name"]:
            return self._validate_name(attr, val)
        if attr.name == "icon" and val:
            # A built-in icon's name ("sun", "move"), or a path to an image that exists.
            if isinstance(val, str) and chunk_resources.get_node_icon(val) is not None:
                return True
            return self._validate_existing_path(attr, val)
        if attr.name in ["tooltip", "label"]:
            return self._validate_string(attr, val)

        return super().validate_attr(attr, val)

    def _validate_name(self, attribute, value) -> bool:
        self._validate_string(attribute, value)

        if " " in value:
            raise ValueError(f"{value} contains spaces")

        if value:
            expr = r"[_a-zA-Z0-9]+"
            found = re.fullmatch(expr, value)
            if found is None:
                raise ValueError(f"Name: '{value}' contains illegal characters. Legal characters = [a-z, A-Z, 0-9, _]")

        return True

    def _validate_path(self, attr: attrs.Attribute, value) -> bool:
        """Check whether a value is a valid filesystem path for an attribute. Always True for now.

        Can be called from _validate or _convert in a subclass. Use _validate_existing_path to
        also check that the path exists. Not implemented yet, because some string params may
        hold an Sdf.AssetPath or a pathlib.Path.

        Args:
            attr (attrs.Attribute): The attribute being validated
            value (Any): The value to validate

        Returns:
            bool: True if the value is a valid path
        """
        return True

    def _validate_existing_path(self, attr: attrs.Attribute, value) -> bool:
        """Check if the given value is a valid os path and that it exists.

        Args:
            attr (attrs.Attribute): The attribute to validate
            value (str): The value to validate

        Returns:
            bool: True if success
        """
        if not self._validate_path(attr, value):
            return False

        # A `#`-padded value is a per-frame template (chunks/usd/value_clips.py's Clip
        # field is the case this exists for: "./clips/points.###.usd"), not one literal
        # path -- by construction nothing on disk is ever named exactly that, so the
        # existence check does not apply. FILE_EXISTING still does its other job here:
        # the browse dialog opens in Open, not Save, mode (chunk_widget_api.file_dialog_spec
        # reads the same flag), and a real value still gets checked below.
        if "#" in value:
            return True

        # A glob ("./assets/*.usdc") is the same kind of value: a pattern naming many files,
        # each of which `usdchunks batch` hands one run of the network in turn
        # (chunk_batch). Nothing is named exactly that either.
        if chunk_glob.is_pattern(value):
            return True

        # Found as USD finds it: a relative path is a search path from the network's folder
        # (asset_paths), so checked against the working directory alone, a saved network
        # with portable paths was refused whenever it was run from anywhere else.
        if not os.path.exists(value):
            loading = chunk_notice._loading_stage
            registry = chunk_registry.ChunkRegistry()
            stage = loading or (registry.scene.get_stage() if registry.initialized and registry.scene else None)
            if not asset_paths.resolve(value, stage):
                # A file saved in the network that isn't there now (moved, or the network was
                # opened on another machine) leaves that one chunk to fail at its cook: refusing
                # it here aborted the whole open, and nothing of the network could be seen or
                # fixed. The path is kept, so a save doesn't lose it.
                try:
                    where = self.get_identifier()
                except AttributeError:  # checked while still being built (a Group's icon): no owner yet
                    where = attr.name
                if loading is not None:
                    logger.warning("%s: %s does not exist", where, value)
                    return True
                raise ValueError(f"{where}: {value} does not exist")

        return True

    def _validate_string(self, attr: attrs.Attribute, value) -> bool:
        if not isinstance(value, str):
            raise ValueError(f"attribute {attr.name} should be a string. Attempted to set {value}")
        return True

    def get_label(self) -> str:
        """Get the label of this chunk object, or its name if no label is set.

        Returns:
            str: The label
        """
        return self.name if not self.label else self.label

    def set_flag(self, flag: IntFlag):
        """Enable a flag.

        Args:
            flag (IntFlag): The flag to enable
        """
        self.flags |= flag

    def unset_flag(self, flag: IntFlag):
        """Disable a flag.

        Args:
            flag (IntFlag): The flag to disable
        """
        self.flags &= ~flag

    def has_flag(self, flag: IntFlag) -> bool:
        """Check if a flag is enabled.

        Args:
            flag (IntFlag): The flag to check

        Returns:
            bool: If the flag is enabled or not
        """
        # Compared as plain ints: IntFlag.__and__ constructs (and caches, and looks up) a
        # whole new flag member just to be thrown away by bool(). This is called millions of
        # times when walking a large graph -- get_chunks() alone asks twice per chunk -- and
        # the enum machinery was measurably the second-largest cost of building one.
        return bool(int(self.flags) & int(flag))

    def set_state(self, state: ChunkFlags.State):
        """Set a state.

        Args:
            state (ChunkFlags.State): The state to set
        """
        self.state |= state

    def unset_state(self, state: ChunkFlags.State):
        """Unset a state.

        Args:
            state (ChunkFlags.State): The state to unset
        """
        self.state &= ~state

    def has_state(self, state: ChunkFlags.State) -> bool:
        """Check if state is set.

        Args:
            state (ChunkFlags.State): The state to check

        Returns:
            bool: True if the state is set, otherwise False
        """
        return bool(self.state & state)

    def set_selected(self, val: bool):
        """Set or clear the SELECTED state."""
        if val:
            self.set_state(ChunkFlags.State.SELECTED)
        else:
            self.unset_state(ChunkFlags.State.SELECTED)

    @override
    def __hash__(self) -> int:
        return hash(self._hashable)

    @override
    def __eq__(self, value: object) -> bool:
        return self._hashable == value

    def get_stage(self) -> Usd.Stage | None:
        """Easy access to the current UsdStage.

        Inside a cook skip_cook runs on a stage of the chunk's inputs, this is that stage:
        it is all a module may read. See skip_cook.

        Returns:
            Usd.Stage: The stage held by the SceneSender of ChunkRegistry
        """
        return skip_cook.active_stage() or self.get_scene_stage()

    def get_scene_stage(self) -> Usd.Stage | None:
        """The scene's own stage, also inside a cook.

        For the framework's work on the scene rather than a module's reading of it: muting
        a gate's branches, a chunk prim's bookkeeping, a unique name -- all of which a cook
        stage (get_stage inside a masked cook) would get wrong, holding only the cook's
        inputs.

        Returns:
            Usd.Stage: The stage held by the SceneSender of ChunkRegistry
        """
        return self.get_scene().get_stage() or chunk_notice._loading_stage

    def get_scene(self) -> SceneSender:
        """Easy access to the current chunk scene.

        Returns:
            SceneSender: The SceneSender of ChunkRegistry
        """
        return chunk_registry.ChunkRegistry().scene

    def can_delete(self):
        """Whether nothing depends on this object, so it can be deleted."""
        return not bool(list(self.get_dag_node().get_outputs()))

    def is_deleting(self) -> bool:
        """Whether request_delete has been called on this object.

        True from the start of the teardown onwards, and never reset: a deleted object is
        not reusable. Anything that holds on to a chunk past its own call -- a timer, a
        file watcher -- should check this before acting on it.

        Returns:
            bool: True once deletion has started
        """
        return getattr(self, "_deleting", False)

    def request_delete(self):
        """Ask the owners to delete this object; removing their references is their job.

        If the object lies within a ChunkContainerBase, the container's remove_param_or_group is
        called with it. All callbacks are removed from the object and its owner is set to None.
        """
        # Retire the chunk from module execution before anything is dismantled. Teardown
        # detaches params and edits the layer stack, and both cascade as notices that can
        # re-enter the DAG solve and call this chunk's module.execute() again -- against a
        # half-dismantled chunk whose get_param() now returns None, which is an AttributeError
        # in essentially every chunk script (none of them defend against their own params
        # vanishing mid-run, nor should they have to). Never cleared: a chunk is not reusable
        # after request_delete. Read by chunk_notice's execute dispatch.
        self._deleting = True

        # Make sure we're enabled when deleting as being disabled will block necessary notices from being sent
        self.unset_state(ChunkFlags.State.DISABLED)
        # Same for the 'blocked' flag (set by view-driven re-cook on out-of-view chunks): a blocked
        # chunk suppresses its own notices, so CHUNK_DELETED would never fire and the USD prim would
        # be left behind on the stage.
        self.set_blocked(False)

        if not self.can_delete():
            # Debug, not warning: closing a scene deletes every chunk, so a warning here
            # printed one line per wired chunk each time usdview closed or opened a file.
            logger.debug("Deleting %s, which still has wires out; disconnecting them", self.name)
            self.get_dag_node().disconnect()

        owner = self.get_owner()
        if owner and isinstance(owner, ChunkContainerBase):
            # Owner is a group, so delete this param from the group
            owner.remove_param_or_group(self)
        elif owner and isinstance(owner, NameSyncedContainer):
            # Owner is a NameSyncedContainer, pop it from the container. When successfully removed,
            # the container will send PARAM_REMOVED with it's owning ChunkContainerBase as sender.
            owner.pop(self)

        # Disconnected, not only dropped: a connection sits in a reference cycle, so it lives
        # on until the cyclic GC runs -- and a global one kept hearing every stage meanwhile,
        # the next scene's included, on behalf of a chunk deleted with its own.
        for connection in self._callbacks.get(include_private=True):
            connection.disconnect()
        self._callbacks.clear()
        self.set_owner(None)
        self.send_self(chunk_notice.ChunkNoticeAlias.CHUNK_DELETED)


# Every param bound to a USD property, by that property's path. This is how a changed path
# USD reports (Usd.Notice.ObjectsChanged) finds its params: without it the listener walked
# every param of every chunk on every notice and compared paths -- 62,000 param visits on a
# measured 34-chunk scene open. Maintained by the _param_attr_path setter, so it is right
# by construction wherever the binding is made or moved. Weak, so it never keeps a param
# alive; several params may share one path (two Property Editors on the same prim).
_params_by_attr_path: dict[str, weakref.WeakSet] = {}


def params_bound_to(path: str) -> list[ChunkUsdAttributeSupport]:
    """The params currently bound to this USD property path (see _params_by_attr_path)."""
    bound = _params_by_attr_path.get(path)
    return list(bound) if bound else []


class ChunkUsdAttributeSupport(AttributesBase):
    """Mixin that lets a valued param be bound to a USD attribute.

    A param can then be built from a Usd.Attribute, with the NoticeConnections that keep the
    param's value and the attribute in sync.
    """

    # The storage attribute path (/chunks/<name>/inputs:<param>) -- the param's authoritative USD value.
    # Read and written as _param_attr_path; the property below keeps _params_by_attr_path in step.
    _param_attr_path_store: str | None = attrs.field(
        default=None,
        init=False,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    # (anchor_prim_path, vs_name, variant) tuples active when this param was bound to
    # _param_attr_path -- set only for a param bound to a REAL prim's attribute via
    # chunk.show_attribute (the Property Editor, Light, ...), never for the ordinary
    # chunk-storage-attr binding. data_changed's write re-enters these via
    # chunk_utils.author_in_variant_selections instead of get_attr_home_layer, which cannot
    # see inside a variant. Empty for a param bound outside any variant context.
    _var_selections: tuple = attrs.field(
        default=(),
        init=False,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    @property
    def _param_attr_path(self) -> str | None:
        return self._param_attr_path_store

    @_param_attr_path.setter
    def _param_attr_path(self, path: str | None) -> None:
        old = self._param_attr_path_store
        if old == path:
            return
        if old is not None and (bound := _params_by_attr_path.get(old)) is not None:
            bound.discard(self)
            if not bound:
                del _params_by_attr_path[old]
        self._param_attr_path_store = path
        if path is not None:
            _params_by_attr_path.setdefault(path, weakref.WeakSet()).add(self)

    # Real prim attr paths this storage attr drives via USD native connections.
    # Connections are re-authored whenever _param_attr_path is set.
    _driven_attr_paths: list[str] = attrs.field(
        factory=list,
        init=False,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    # {driven attr path: (anchor_prim_path, vs_name, variant) tuples} for a driven attr
    # connect_usd_attr registered from inside a variant context -- a param that started as
    # a direct real-attr binding (show_attribute) before _sync_chunk_inputs promoted it into
    # one the chunk's own storage attr drives (see chunk_stage._drive_from_storage). Keyed
    # per path, not a single param-wide field: _driven_attr_paths is itself a list, and one
    # param could in principle drive several real attrs with different variant scopes.
    # _write_driven_attrs / _author_driven_connections re-enter the recorded selections
    # (chunk_utils.author_in_variant_selections) instead of the chunk's plain edit layer,
    # which cannot see inside a variant. Empty/missing for a path bound outside any variant.
    _driven_var_selections: dict[str, tuple] = attrs.field(
        factory=dict,
        init=False,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    #: What a number is multiplied by on its way to the attributes this param drives
    #: (connect_usd_attr), when the param and the attribute count in different units: a
    #: Camera's lens is millimetres in its params and tenths of a scene unit on the prim.
    driven_scale: float = attrs.field(
        default=1.0,
        init=False,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    def driven_value(self, value: Any) -> Any:
        """The value as the driven attributes take it: a number times driven_scale.

        Args:
            value: The param's resolved value.

        Returns:
            The value scaled, or unchanged when it is not a number or the scale is 1.
        """
        if self.driven_scale == 1.0 or isinstance(value, bool) or not isinstance(value, (int, float)):
            return value
        return value * self.driven_scale

    # Lifecycle connection -- fires update_usd_prop when param value changes.
    _usd_prop_connection: chunk_notice.NoticeConnection | None = attrs.field(
        default=None,
        init=False,
        metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND),
    )

    @override
    def data_changed(self, notice: chunk_notice.ChunkNotice | None = None) -> chunk_notice.ChunkNotice | None:
        my_notice = super().data_changed(notice)

        stage = chunk_registry.ChunkRegistry().scene.get_stage()
        if (
            notice
            and stage
            and self._param_attr_path
            # Not gated on is_blocked(): this writes the param's own storage attribute, a
            # record of the value rather than a reaction to it. A blocked chunk still has to
            # save what was typed into it. What IS a reaction -- pushing the value onto the
            # real prims it drives -- is gated below.
            and isinstance(notice.data, AttributeSender)
            and notice.data.name == "value"
            and hasattr(self, 'raw_value')
            # ChunkVectorBase's "value" bubbles up from a child's scalar AttributeSender --
            # notice.data.value below would be a single float, not the vector's tuple.
            # ChunkVectorBase.data_changed handles its own (correctly-typed) version of this.
            and not isinstance(self, ChunkVectorBase)
        ):
            raw = self.raw_value
            is_expr = isinstance(raw, str) and chunk_utils.has_expression(raw)
            val = notice.data.value
            # A keyed param reads the keys' value at the current frame (key_bake): what it
            # saves is its slider, and what it drives takes the frame's value.
            stored = raw if key_bake.live_value(self) is not key_bake.MISSING else val
            refused = None  # (locked layer, the value USD still composes) for a refused edit
            wires_changed = False
            if val is not None:
                prev_write = chunk_notice._usd_write_active
                chunk_notice._usd_write_active = True
                try:
                    # Entered before the lookup, not only around the write: a prim that
                    # exists only in the recorded variant is not on the stage while another
                    # one is selected, so looking it up first found nothing and the edit was
                    # dropped. A no-op outside a variant; the inner edit_context_for below
                    # re-enters the same scopes, which is skipped rather than nested.
                    # Inside a variant the write still goes into this chunk's own layer.
                    variant_layer = chunk_utils.chunk_write_layer(stage, self) if self._var_selections else None
                    with chunk_utils.edit_context_for(stage, self._var_selections, variant_layer):
                        if usd_attr := stage.GetAttributeAtPath(Sdf.Path(self._param_attr_path)):
                            # self._param_attr_path is usually the chunk-prim's own storage attr --
                            # bookkeeping, independent of the stage's ambient/Edit-Target-driven
                            # edit target (which _write_driven_attrs below correctly targets
                            # separately via get_edit_context()). It already exists (that's what
                            # having a _param_attr_path means), so update it wherever its spec
                            # already lives -- not wherever Edit Target currently resolves to,
                            # which may have moved on since it was first authored.
                            #
                            # No home means the attr is new; it goes where a new bookkeeping
                            # attr of this chunk goes (get_bookkeeping_layer). An attr composed
                            # in from a sequence file has a home: the host's edit target.
                            #
                            # A param bound straight to a real prim's attribute from inside a
                            # variant (show_attribute, from the Property Editor or Light) is the
                            # exception: get_attr_home_layer walks the stage's plain layer stack,
                            # which cannot see a spec keyed under a variant's own internal path,
                            # so it always comes back empty there and the edit would otherwise
                            # fall through to the fallback -- outside the variant entirely.
                            # Re-enter the selections recorded at bind time instead.
                            fallback = chunk_utils.param_storage_layer(stage, usd_attr, self.get_chunk())
                            # A locked file (read-only, or edit permission off) takes no edit:
                            # the change is refused and the param goes back to what USD
                            # composes. Outside a variant only -- a variant edit goes into the
                            # chunk's own layer, which is never locked.
                            if not self._var_selections and chunk_utils.is_layer_locked(fallback):
                                refused = (fallback, usd_attr.Get(0))
                                usd_attr = None
                        if usd_attr:
                            wires_before = usd_attr.GetConnections()
                            with chunk_utils.edit_context_for(stage, self._var_selections, fallback):
                                # Read first: a String attr keeps its expression as its value,
                                # which the write below replaces.
                                had_expr = not is_expr and bool(chunk_utils.read_expression_text(usd_attr))
                                if not is_expr:
                                    # The default, which the write below sets: a keyed attr's
                                    # value at a time is a key's, not the slider's.
                                    current = usd_attr.Get()
                                    # Don't write a string to a typed (numeric) attr -- an unresolved
                                    # forwarded value can arrive as text and raise a type-mismatch.
                                    bad_str = isinstance(stored, str) and not chunk_utils.attr_holds_text(usd_attr)
                                    # And the other way round: a number for a String attr.
                                    # A wire used to make a number param's attr a String
                                    # (to hold its expression), and the first plain number
                                    # typed in once the wire was gone could not be written.
                                    # A file saved like that is healed here, where it hurts.
                                    if (
                                        not isinstance(stored, str)
                                        and usd_attr.GetTypeName() == Sdf.ValueTypeNames.String
                                        and (typed := chunk_utils.SDF_TYPE_MAP.get(type(stored))) is not None
                                    ):
                                        chunk_utils.retype_attr(usd_attr, typed)
                                        current = None
                                    if not bad_str and current != stored:
                                        usd_attr.Set(stored)
                                if is_expr:
                                    chunk_root = str(usd_attr.GetPrim().GetParent().GetPath())
                                    conns = []
                                    for node, attr_name in chunk_utils.parse_expression_attrs(raw):
                                        ref_prim = stage.GetPrimAtPath(Sdf.Path(f"{chunk_root}/{node}"))
                                        # The referenced node may not exist (a stale/renamed expression
                                        # ref, or a lofted chain pointing at a prim not on this stage) --
                                        # GetAttribute on a null prim raises, so guard it and default to
                                        # the inputs: port. USD lets a connection target a not-yet-present
                                        # path, so the connection is still authored.
                                        use_out = (
                                            ref_prim.IsValid()
                                            and ref_prim.GetAttribute(f"outputs:{attr_name}").IsValid()
                                        )
                                        suffix = f"outputs:{attr_name}" if use_out else f"inputs:{attr_name}"
                                        conns.append(Sdf.Path(f"{chunk_root}/{node}.{suffix}"))
                                    usd_attr.SetConnections(conns)
                                    # Every type, not only String: a number attr keeps its text
                                    # in customData, and a rewired one kept the old wire's text.
                                    if chunk_utils.read_expression_text(usd_attr) != raw:
                                        chunk_utils.store_expression_text(usd_attr, raw)
                                else:
                                    # The wire is gone; text left behind would come back as the
                                    # wire on the next load, and the expression's connections
                                    # still draw as a wire in the graph. Only those: a loft
                                    # connects the attr too, with no text.
                                    if had_expr:
                                        usd_attr.ClearConnections()
                                    chunk_utils.clear_expression_text(usd_attr)
                            # Composed, so a load writing back the wire it just read is no change.
                            wires_changed = usd_attr.GetConnections() != wires_before
                    if not self.is_blocked() and refused is None:
                        self._write_driven_attrs(stage, val)
                finally:
                    chunk_notice._usd_write_active = prev_write
            if wires_changed and param_wires_changed_hook is not None and (chunk := self.get_chunk()):
                param_wires_changed_hook(chunk)
            if refused is not None:
                locked, composed = refused
                logger.warning(
                    "%s.%s not changed: %s is locked (read-only, or not editable). Set the "
                    "stage's edit target to a layer you can edit to override it there.",
                    self.get_chunk().name if self.get_chunk() else "?", self.name,
                    locked.GetDisplayName() or locked.identifier,
                )
                if not is_expr and composed is not None and composed != val:
                    self.value = composed

        return my_notice

    def _write_driven_attrs(self, stage: Usd.Stage, val: Any) -> None:
        """Push val (already resolved) to every real prim attr in _driven_attr_paths.

        Uses get_edit_context() so the write lands in the chunk's own layer (anonymous
        for procedural chunks, file layer for interactive ones), keeping the user's
        edit-target layer free of value opinions. Connections between the driven attr
        and the storage attr are topology only -- USD Get() on the driven attr doesn't
        follow them, so the resolved value must be copied explicitly for any GUI
        reading that attr directly to see it.

        A path connect_usd_attr recorded a variant scope for (show_attribute, from inside a
        variant) is the exception: get_edit_context()'s plain layer would author the value
        outside the variant, applying it to every variant equally, so that path re-enters
        the recorded selections (chunk_utils.author_in_variant_selections) instead.
        """
        if val is None or not self._driven_attr_paths:
            return
        val = self.driven_value(val)
        chunk_layer = self.get_edit_context()
        # USD refuses to author into a muted layer (a chunk gated off by a Switch or a
        # filter); chunk_stage.set_chunks_muted re-pushes these values on un-mute.
        if not chunk_layer or stage.IsLayerMuted(chunk_layer.identifier):
            return
        for path in self._driven_attr_paths:
            # Looked up inside the recorded variant, not before entering it: a prim that
            # only exists in that variant is not on the stage while another one is
            # selected, so the lookup came back empty and the edit was silently dropped.
            var_selections = self._driven_var_selections.get(path, ())
            with chunk_utils.edit_context_for(stage, var_selections, chunk_layer):
                driven_attr = stage.GetAttributeAtPath(Sdf.Path(path))
                if not driven_attr:
                    continue
                # An expression that did not resolve (a typo, an unset variable) stays
                # text; a typed attr refuses it, and the raise took the whole edit down.
                if isinstance(val, str) and not chunk_utils.attr_holds_text(driven_attr):
                    continue
                if driven_attr.Get(0) != val:
                    driven_attr.Set(val)

    @abstractmethod
    def update_usd_prop(self, notice: chunk_notice.AttributeChangeNotice, sender: AttributeSender):
        """Write the param's change to the USD relationship it is bound to, if it is one.

        Invoked when the 'value' AttributeSender changes. notice.data is that sender, never
        the property: an attribute is written by ChunkParamBase.data_changed (and a vector's
        by ChunkVectorBase.data_changed), so all that is left here is a relationship, which
        those cannot write -- they look the path up with GetAttributeAtPath.

        Args:
            notice (chunk_notice.AttributeChangeNotice): The value change
            sender (AttributeSender): The sender of the notice
        """
        # Looked up, not read off notice.data: testing notice.data for a Relationship never
        # matched, and a param built from a relationship (show_attribute) showed its targets
        # but never wrote them.
        if isinstance(rel := self.get_usd_prop(), Usd.Relationship) and isinstance(sender.value, str):
            # Currently just assume the string is a comma separated list of paths. This will likely
            # be changed in the future for a more robust approach
            paths = [x.strip() for x in sender.value.split(",") if x.strip()]
            if not all([Sdf.Path.IsValidPathString(x) for x in paths]):
                return
            targets = [Sdf.Path(x) for x in paths]
            if rel.GetTargets() == targets:
                return
            stage = rel.GetStage()
            # Into the chunk's own layer (and the variant it was read from), like any other
            # edit a param makes to a real prim.
            with chunk_utils.edit_context_for(stage, self._var_selections,
                                              chunk_utils.chunk_write_layer(stage, self.get_chunk())):
                rel.SetTargets(targets)

    @abstractmethod
    def usd_prop_changed(self):
        """Update the bound AttributeSender's value from the USD attribute after the attribute changes."""
        if not self._usd_prop_connection:
            return
        if not isinstance(self._usd_prop_connection.sender, AttributeSender):
            return

        attr = self.get_usd_prop()
        if isinstance(attr, Usd.Attribute):
            self._usd_prop_connection.sender.value = attr.Get(0)
        elif isinstance(attr, Usd.Relationship):
            self._usd_prop_connection.sender.value = ",".join([str(x) for x in attr.GetForwardedTargets()])

    def set_usd_prop(self, prop_path: str | Usd.Property, sender: AttributeSender):
        """Bind this param to a specific USD property with an explicit sender (used for relationships).

        Prefer _connect_param_attr for standard attribute binding.

        Args:
            prop_path: The property, or its path.
            sender: The AttributeSender whose changes are written to the property.
        """
        path = str(prop_path.GetPath()) if isinstance(prop_path, Usd.Property) else prop_path
        self._param_attr_path = path

        if self._usd_prop_connection:
            self._usd_prop_connection.disconnect()

        self._usd_prop_connection = chunk_notice.NoticeConnection(
            self.update_usd_prop, chunk_notice.ChunkNoticeAlias.ATTRIBUTE_CHANGED, sender, owner=self
        )
        self.usd_prop_changed()

    def get_usd_prop(self) -> Usd.Property | None:
        """Return the storage attribute this param is bound to.

        Returns:
            Usd.Property | None: The bound storage USD property, or None.
        """
        stage = self.get_scene_stage()
        if stage and self._param_attr_path:
            return stage.GetPropertyAtPath(self._param_attr_path)

    def _connect_param_attr(
        self, attr: Usd.Property, var_selections: tuple | None = None, *, read_back: bool = True
    ) -> None:
        """Bind this param to its storage attribute for UI-to-USD sync.

        After binding, re-authors any pending USD connections to driven real attrs. Called by
        _load_wire_inputs; not part of the public chunk-module API.

        Args:
            attr (Usd.Property): The storage attribute (/chunks/<name>/inputs:<param>).
            var_selections: See _var_selections. None (the default) leaves whatever is
                already recorded untouched -- _sync_chunk_inputs rebinds every param to its
                own chunk-prim storage attr on every load/sync, and passes nothing here, so
                that generic rebind must not clobber what from_usd_attr recorded when this
                param was first built from a real prim's attribute (show_attribute). Only a
                caller that actually knows the answer -- from_usd_attr -- passes a tuple,
                even () for "bound outside any variant".
            read_back: Take the attr's value into the param, which is what a load wants.
                False for a caller that has just written the param's own value into the
                attr: reading it back then only rounds a double through a float attr, and
                the param announces a change it never had.
        """
        if var_selections is not None:
            self._var_selections = tuple(var_selections)
        path = str(attr.GetPath())
        if self._param_attr_path == path:
            return
        self._param_attr_path = path
        if not self._usd_prop_connection:
            try:
                if sender := self.get_attribute_sender("value"):
                    self._usd_prop_connection = chunk_notice.NoticeConnection(
                        self.update_usd_prop,
                        chunk_notice.ChunkNoticeAlias.ATTRIBUTE_CHANGED,
                        sender,
                        owner=self,
                    )
            except AttributeError:
                pass
        self._author_driven_connections()
        if isinstance(attr, Usd.Attribute) and read_back:
            val = attr.Get(0)
            connections = attr.GetConnections()
            if not connections:
                # A ${VAR} stage expression on a non-String attr is stored resolved, with
                # its text in customData -- same split store_expression_text makes for a
                # numeric param wire. Without reading it back here the param reloads
                # holding whatever the variable happened to resolve to when it was saved,
                # and stops tracking the variable at all.
                if text := chunk_utils.read_expression_text(attr):
                    self.value = text
                elif val is not None and not chunk_utils.values_match(self.__dict__.get("value"), val):
                    # Skipped when the attribute only holds this param's own value back at
                    # float32 precision: assigning it would count as an edit and cook the
                    # chunk again, once per float param it was made with.
                    self.value = val
            elif text := chunk_utils.read_expression_text(attr):
                self.value = text
            else:
                # Fallback for attrs authored before the text was kept in customData (and
                # for any hand-written .usda that wires connections without it): rebuild a
                # bare @a.x@@b.y@ expression from the connections. Lossy by nature -- the
                # operators were never in the topology -- so it is only correct for the
                # single-ref case. Only SIBLING refs are used here. A loft
                # connection points UP to this param's own container (the group's interface attr);
                # it's driven by the loft forwarding callback, not the expression system. Rebuilding
                # @Container.attr@ from it makes an unresolvable sibling ref (the "Expression ref
                # not found" spam) and would overwrite the forwarded value with the expression text.
                my_prim = Sdf.Path(path).GetPrimPath()
                sibling_conns = []
                for c in connections:
                    target_prim = Sdf.Path(str(c)).GetPrimPath()
                    if my_prim != target_prim and my_prim.HasPrefix(target_prim):
                        continue  # ancestor target == loft (upward) connection
                    sibling_conns.append(c)
                if expr := self._expression_from_connections(sibling_conns):
                    self.value = expr

    @staticmethod
    def _expression_from_connections(connections) -> str | None:
        tokens = []
        for conn in connections:
            path = Sdf.Path(str(conn))
            node_name = path.GetPrimPath().name
            param_name = path.name.rsplit(":", 1)[-1]
            tokens.append(f"@{node_name}.{param_name}@")
        return "".join(tokens) if tokens else None

    def _resolve_expression_ref(self, node_name: str, param_name: str) -> ChunkCommon | None:
        name, row = chunk_utils.split_row_ref(param_name)
        ref = self._resolve_named_ref(node_name, name)
        return ref if row is None else list_row_of(ref, row)

    def _resolve_named_ref(self, node_name: str, param_name: str) -> ChunkCommon | None:
        chunk = self.get_chunk()
        if not chunk:
            return None
        context = chunk.get_context()
        if context is chunk:
            # A group's own param is a port on its node in the graph around it, so a wire
            # into it names a chunk beside the group, not one inside it.
            outer_ref = getattr(chunk, "_parent_context", None)
            outer = outer_ref() if outer_ref else None
            if outer is not None and (ref := outer.get_param(f"{node_name}.{param_name}")) is not None:
                return ref
        if context:
            return context.get_param(f"{node_name}.{param_name}")
        try:
            scene = chunk_registry.ChunkRegistry().scene
            target = scene.get_chunk(node_name)
            return target.get_param(param_name) if target else None
        except Exception:
            return None

    def connect_usd_attr(self, attr: Usd.Property, var_selections: tuple = ()) -> None:
        """Drive a real prim attribute from this param's storage attribute via a USD connection.

        The storage attr becomes the connection source; the real attr is the target. If the
        real attr does not exist yet it is created in _author_driven_connections once the
        storage attr is known. If the storage attr is not yet known the whole operation is
        deferred until _connect_param_attr is called.

        Args:
            attr (Usd.Property): The real prim attribute to drive (e.g. /cameras/Cam.focalLength).
                May be an invalid/non-existent attribute -- the path is stored and the attribute
                is created on demand.
            var_selections: The (anchor_prim_path, vs_name, variant) tuples active when attr was
                resolved, if any -- see _driven_var_selections. chunk_stage._drive_from_storage
                passes the param's own _var_selections through here when it promotes a direct
                real-attr binding (show_attribute) into one the storage attr drives.
        """
        path = str(attr.GetPath())
        if path not in self._driven_attr_paths:
            self._driven_attr_paths.append(path)
        if var_selections:
            self._driven_var_selections[path] = tuple(var_selections)
        elif path in self._driven_var_selections:
            del self._driven_var_selections[path]
        if self._param_attr_path:
            self._author_driven_connections()

    def release_usd_attr(self, attr: Usd.Property) -> None:
        """Stop driving attr (the undo of connect_usd_attr): this param no longer writes its value
        there. The connection already authored stays in the chunk's layer until its next cook,
        which starts that layer afresh."""
        path = str(attr.GetPath())
        if path in self._driven_attr_paths:
            self._driven_attr_paths.remove(path)
        self._driven_var_selections.pop(path, None)

    def _author_driven_connections(self) -> None:
        """Connect every driven real attribute to this param's storage attribute.

        For every path in _driven_attr_paths the attribute is created on the real prim if absent
        (with the storage attr's type), then real_attr.SetConnections([storage_path]) is authored.

        Always writes into the chunk's own layer (anonymous for procedural, file for
        interactive) so these connections never land in the session layer and can be
        overridden in the same layer by wire_shader_input after connect_usd_attr -- unless
        connect_usd_attr recorded a variant scope for that path (show_attribute, from inside
        a variant), in which case the connection is authored inside that variant instead, so
        it doesn't leak into every variant equally.
        """
        if not self._param_attr_path:
            return
        stage = chunk_registry.ChunkRegistry().scene.get_stage()
        # Inside a diff cook the chunk's layer is a scratch layer, which only the cook stage
        # has in its layer stack: author there, as the module does.
        if chunk_cook.cooking_into(self.get_chunk()) is not None and (cooking := skip_cook.active_stage()):
            stage = cooking
        if not stage:
            return
        storage_attr = stage.GetAttributeAtPath(Sdf.Path(self._param_attr_path))
        if not (storage_attr and storage_attr.IsValid()):
            return
        storage_path = Sdf.Path(self._param_attr_path)
        type_name = storage_attr.GetTypeName()
        # Only a param that drives something needs the layer. Asking regardless made every
        # param bound on a new chunk create the chunk's layer then -- before the chunk is
        # wired, so in a graph layer of its own that the wiring then moves it out of.
        chunk_layer = self.get_edit_context() if self._driven_attr_paths else None
        if chunk_layer and stage.IsLayerMuted(chunk_layer.identifier):
            chunk_layer = None  # can't author into it; the connection is topology only

        for path in self._driven_attr_paths:
            sdf_path = Sdf.Path(path)
            # Inside the recorded variant before the lookup -- see _write_driven_attrs.
            var_selections = self._driven_var_selections.get(path, ())
            with chunk_utils.edit_context_for(stage, var_selections, chunk_layer):
                real_attr = stage.GetAttributeAtPath(sdf_path)
                if not (real_attr and real_attr.IsValid()):
                    prim = stage.GetPrimAtPath(sdf_path.GetPrimPath())
                    if not (prim and prim.IsValid()):
                        continue
                    real_attr = prim.CreateAttribute(sdf_path.name, type_name, custom=False)
                if real_attr and real_attr.IsValid():
                    real_attr.SetConnections([storage_path])

        # SetConnections only authors topology -- Get() on the driven attr doesn't follow
        # it, so push the current resolved value too. Needed because connect_usd_attr is
        # (re-)called on every load/execute, e.g. after a roundtrip restores an expression
        # via _connect_param_attr before this chunk's own driven wiring runs.
        self._write_driven_attrs(stage, getattr(self, 'value', None))

    @classmethod
    def from_usd_attr(cls, attr: Usd.Attribute, *args, **kwargs) -> ChunkUsdAttributeSupport:
        """Create a param from a Usd.Attribute, bound so the param's changes write the attribute.

        Args:
            attr (Usd.Attribute): The attribute to represent as a param
            *args: Passed to the param constructor.
            **kwargs: Passed to the param constructor; `name` defaults to the attribute's base
                name. `var_selections` (see ChunkUsdAttributeSupport._var_selections) is popped
                out before construction -- it is never a constructor argument, only something
                _connect_param_attr records afterward.

        Returns:
            ChunkUsdAttributeSupport: The new param
        """
        var_selections = kwargs.pop("var_selections", ())
        attr_name = attr.GetName()

        if (args and isinstance(args[0], str)) or kwargs.get("name"):
            param = cls(*args, **kwargs)
        else:
            kwargs["name"] = attr_name.split(":")[-1]
            param = cls(*args, **kwargs)

        if hasattr(param, "default_value"):
            if attr.HasFallbackValue():
                default_value = attr.GetMetadata("default")
            else:
                default_value = attr.Get(0)

            param.default_value = default_value  # type: ignore

        param._connect_param_attr(attr, var_selections=var_selections)

        return param


def _plain_scalar(val: Any) -> Any:
    """A numpy scalar (np.float64, np.int32, np.bool_) as the plain Python number it holds.

    Values worked out in a script usually come out of numpy arrays, and a param checks for
    int, float or bool exactly, so `node.get_param("tx").value = points[0, 0]` raised.
    Duck-typed, so the core doesn't import numpy for it.
    """
    if type(val).__module__ == "numpy" and getattr(val, "ndim", None) == 0 and hasattr(val, "item"):
        return val.item()
    return val


_FLOAT32 = struct.Struct("<f")
_FLOAT32_MAX = 3.4028234663852886e38  # the largest float32


def _short_float32(val: float) -> float:
    """A float that came out of a 32-bit attribute, as the shortest decimal that is the same
    32-bit float: 0.4699999988079071 as 0.47. Any other float is left as it is.

    A param holds a float at 64 bits but saves it at 32, so 0.47 typed, picked by a preset or
    dragged (a drag rounds to three decimals) cooked as 0.47 and came back from the file as
    0.4699999988. Noise moved by that much, and cliffs and scatters made from it moved
    visibly after a reopen. Read back this way, the reopened value is the one first cooked.
    """
    try:
        packed = _FLOAT32.pack(val)
    except (OverflowError, struct.error):
        return val
    if _FLOAT32.unpack(packed)[0] != val:
        return val  # not a 32-bit value: typed or worked out at full precision
    for digits in range(1, 10):
        short = float(f"{val:.{digits}g}")
        if abs(short) > _FLOAT32_MAX:
            continue  # rounded past the largest float32 ("3.403e+38"): more digits
        if _FLOAT32.pack(short) == packed:
            return short
    return val


def _short_floats(val: Any) -> Any:
    """val with each float in it, alone or in a vector or colour, as _short_float32 gives it."""
    if type(val) is float:
        return _short_float32(val)
    if type(val) in (tuple, list) and val and any(type(v) is float for v in val):
        return type(val)(_short_float32(v) if type(v) is float else v for v in val)
    return val


class ChunkParamBase(Generic[ValueT], ChunkCommon, ChunkUsdAttributeSupport):
    """Base class for valued params.

    Attributes:
        layout (ChunkFlags.LayoutFlags): The layout of this parameter. Defaults to HORIZONTAL
        default_value (ValueT | None): The default value of this parameter
        value (ValueT | None): The value of this parameter
        custom_widget (ChunkParamWidgetBase | None): An optional custom widget. get_type()
            must resolve to ParamType.CUSTOM for it to be used
    """

    layout: ChunkFlags.LayoutFlags = attrs.field(default=ChunkFlags.LayoutFlags.HORIZONTAL)

    default_value: ValueT | None = attrs.field(default=None)

    # Value is not an argument to __init__. Will set to default_value
    value: ValueT = attrs.field(
        default=None, init=False, metadata=AttributeMetadata(sender_alias=chunk_notice.ChunkNoticeAlias.VALUE_CHANGED)
    )

    # If possible, will use this custom widget in the ui.
    # TODO: Currently, this only works with ChunkParamBase objects with type == CUSTOM
    #       This should also work on groups and chunks... But thats a bit more complicated
    custom_widget: ChunkParamWidgetBase | None = attrs.field(default=None)

    _expression_connections: list = attrs.field(
        default=attrs.Factory(list), init=False, metadata=AttributeMetadata(send_mode=SendMode.NO_SEND)
    )

    # Re-entrancy guards for expression cycles (a.p = "@b.p@" while b.p = "@a.p@").
    # Two flags, not one: the notice path calls execute(), which legitimately reads
    # self.value and so must be allowed through the read guard.
    _resolving_ref: bool = attrs.field(
        default=False,
        init=False,
        metadata=AttributeMetadata(
            copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND, validate=False, convert=False
        ),
    )
    _resolving_expr: bool = attrs.field(
        default=False,
        init=False,
        metadata=AttributeMetadata(
            copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND, validate=False, convert=False
        ),
    )

    @override
    def convert_attr(self, attr: attrs.Attribute, val: Any) -> Any:
        if attr.name in ("value", "default_value"):
            val = _short_floats(_plain_scalar(val))
        if attr.name == "value":
            if val is None:
                return self.default_value
            if chunk_utils.is_expression_text(val):
                # Either kind: a @Node.param@ wire or a ${VAR} stage expression. Both are
                # text a numeric param legitimately holds -- the number appears when the
                # value is READ (__getattribute__ resolves it), so converting here would
                # destroy the text that makes the value track its source at all.
                return val  # Store expression strings as-is without type conversion

        if attr.name == "default_value":
            supported = ChunkFlags.ParamTypeToTypes(self.get_type())

            if not supported:
                return val

            type_default = next(iter(supported))

            if val is None:
                return type_default()

            if type(val) not in supported:
                # When the value does not match the type_default, we can try to convert it. If failed, use the type default
                try:
                    # Try casting the type_default to val
                    return type_default(val)
                except Exception:
                    # Casting failed, so lets just use the type_default
                    return type_default()

        return super().convert_attr(attr, val)

    @override
    def validate_attr(self, attr: attrs.Attribute, val: Any) -> bool:
        if attr.name == "value" and val is not None:
            if chunk_utils.is_expression_text(val):
                return True  # Expression strings bypass type checking; resolved in value_changed
            expected_type = ChunkFlags.ParamTypeToTypes(self.get_type())

            t = type(val)
            if t is AttributeSender:
                if not val.value:
                    return True
                t = type(val.value)

            if t not in expected_type:
                raise ValueError(
                    f"Value of {val} is not supported for attribute {attr.name}, type is {t}. Expects {expected_type}"
                )
            return True

        if attr.name == "custom_widget":
            # Custom widget should be a subclass of ChunkParamWidget
            if val is not None and not isinstance(val, ChunkParamWidgetBase):
                raise ValueError(f"custom_widget {val} is not a subclass of ChunkParamWidget")
            return True
        return super().validate_attr(attr, val)

    @classmethod
    def get_type(cls) -> ChunkFlags.ParamType:
        """The ParamType of this param class, which decides the widget a UI builds for it.

        Required of every valued param. If this returns a combination of ParamTypes, the
        subclass also implements evaluate_type() to pick the one in use at runtime.

        Returns:
            ChunkFlags.ParamType: The type. NONE by default; subclasses override it
        """
        return ChunkFlags.ParamType.NONE

    def evaluate_type(self) -> ChunkFlags.ParamType:
        """The ParamType this param has right now.

        If get_type() allows several types (FLOAT_SLIDER | INT_SLIDER), this decides which one
        is in use.

        Returns:
            ChunkFlags.ParamType: The runtime type. get_type() by default
        """
        return self.get_type()

    @override
    def get_notice_alias(self):
        return chunk_notice.ChunkNoticeAlias.PARAM_CHANGED

    def _cross_chunk_ref(self, other: ChunkCommon) -> tuple[ChunkBase, ChunkBase] | None:
        """Return (my chunk, other's chunk) when the two params live on different chunks.

        None means "same chunk, or not resolvable yet" -- a param still being constructed
        has no owner to walk up to, and warning about an unresolved owner would fire on
        every list-group template and every param built before it is added to anything.
        """
        mine, theirs = self.get_chunk(), other.get_chunk()
        if mine is None or theirs is None or mine is theirs:
            return None
        return mine, theirs

    def _expression_ref_to(self, other: ChunkCommon, other_chunk: ChunkBase) -> str | None:
        """The @Node.param@ text that would reference other, or None if it can't be named.

        The grammar is @word.word@ (chunk_utils._EXPR_RE), so the reference carries a bare
        param name -- which _resolve_expression_ref then looks up with get_param. A nested
        param is fine (get_param finds it by name), but a name shared by two params in the
        same chunk resolves to whichever comes first, so check that the lookup actually
        lands back on this param before promising an expression can address it.
        """
        if other_chunk.get_param(other.name) is not other:
            return None
        return f"@{other_chunk.name}.{other.name}@"

    def add_dependency(self, input: chunk_notice.ChunkNoticePropagator) -> int:
        """Add a DagNode input; refused across a chunk boundary.

        A param-level dependency is in-memory only: ChunkStageSync._on_dependency_added
        authors inputs:chunk for ChunkBase pairs and returns early for anything else, so
        an edge between two params is never written to USD, draws no wire in the node
        graph, and is gone after a reload. Within one chunk that is exactly right -- this
        is the dirty/ordering edge behind set_function, and it can drive attributes
        (menu_items, a label, visibility) that no expression can reach. Across two chunks
        it is a connection nobody can see, and the solve no longer tells a chunk what
        reaches it across one (chunk_notice: chunks speak only through wires), so it would
        not even update. An expression is the wire that persists; connect_value redirects
        to one.

        Args:
            input: The propagator to depend on.

        Returns:
            The dependency index.

        Raises:
            ValueError: input is a param of another chunk.
        """
        if isinstance(input, ChunkParamBase) and (pair := self._cross_chunk_ref(input)):
            mine, theirs = pair
            ref = self._expression_ref_to(input, theirs) or f"@{theirs.name}.<param>@"
            raise ValueError(
                f"Param dependency {mine.name}.{self.name} <- {theirs.name}.{input.name} crosses "
                f"chunks: chunks connect only through wires. Use an expression instead: "
                f"{mine.name}.{self.name} = \"{ref}\" (or connect_value, which authors one)"
            )
        return super().add_dependency(input)

    def connect_value(self, other: ChunkParamBase[ValueT]):
        """Make this param's value follow another param's.

        Across chunks this authors an expression instead of a DagNode edge, since an expression
        is written to USD, draws a wire and survives a reload.

        Args:
            other: The param to follow.

        Raises:
            ValueError: The two params' types are not compatible, or other is in another
                chunk and no @Node.param@ reaches it -- its name resolves to a different
                param of that chunk.
        """
        my_t = self.evaluate_type()
        other_t = other.evaluate_type()
        if my_t not in other_t:
            raise ValueError(f"Can't connect {other_t.name} to parameter {my_t}")

        # Across chunks, do what the caller asked for in the form that survives: an
        # expression authors the USD connection, draws the wire, and is patched on rename,
        # where the DagNode edge below would quietly vanish on the next load. The type
        # check above still ran, which the raw expression path skips.
        if pair := self._cross_chunk_ref(other):
            ref = self._expression_ref_to(other, pair[1])
            if ref is None:
                # Chunks connect only through wires, and an expression is the only wire a
                # param can have to another chunk's.
                raise ValueError(
                    f"Can't connect {pair[0].name}.{self.name} to {pair[1].name}.{other.name}: "
                    f"no @{pair[1].name}.<param>@ reaches it, as its name resolves to another "
                    "param of that chunk. Give it a name of its own."
                )
            logger.debug(
                "connect_value across chunks (%s -> %s): authoring %s",
                pair[1].name, pair[0].name, ref,
            )
            self.value = ref
            return

        idx = -1
        # If other already is connected to self, then we can use that index
        for i, node in self.get_dependencies(is_inst(type(other))):
            if node == other:
                idx = i
                break

        if idx == -1:
            # The nodes are not connected, so we add other as dependency
            idx = self.add_dependency(other)
        self.set_function("value", lambda x, _: x.get_dependency(idx, is_inst(type(other))).value)

    #: Param types whose value USD itself evaluates expression variables in: an asset path.
    #: A variant selection is the other place USD substitutes, and chunks author those as
    #: text from a chunk module rather than from a param (see chunks/usd/set_variant.py).
    _STAGE_EXPRESSION_TYPES = ChunkFlags.ParamType.FILE

    @override
    def value_changed(self, attrname: str, old_value: Any, value: Any):
        if attrname == "default_value" and hasattr(self, "value") and (self.value is None or self.value == old_value):
            self.value = value

        if attrname == "value":
            # A prim path set inside a namespaced host is stored relative to the namespace,
            # whatever it arrived as: a viewport pick hands over the full stage path, and a
            # chunk that writes its actual path back (prim.py) hands over the resolved,
            # already-prefixed one. Stored as-is, the read would prefix it again.
            if isinstance(value, str) and value and self._is_prim_path_param():
                namespace = self.network_namespace()
                if namespace:
                    stripped = chunk_utils.strip_namespace(namespace, value)
                    if stripped != value:
                        self.__dict__["value"] = stripped
                        value = stripped
            if isinstance(value, str) and chunk_utils.has_stage_expression(value):
                # `in`, not `&`: ParamType packs a widget variant beside its value type, so
                # FILE and LINEEDIT share the STRING bit and a mask test is true for both.
                if self._STAGE_EXPRESSION_TYPES not in self.evaluate_type():
                    # Not an error and not rewritten -- the text is kept exactly as typed --
                    # but it will never resolve, and silently reading back as the literal
                    # "${SHOT}" is worse than saying so. USD substitutes expression variables
                    # into asset paths and variant selections only; a Stage Expression Switch
                    # is how a chunk graph acts on one anywhere else.
                    logger.warning(
                        "%s: expression variables only resolve in asset paths, so %r stays "
                        "literal here. Branch on it with a Stage Expression Switch instead.",
                        self.name, value,
                    )
            self._expression_connections = self._listen_to_expression_refs(value, self._on_ref_changed)

        return super().value_changed(attrname, old_value, value)

    def _listen_to_expression_refs(self, value: Any, method) -> list:
        """Connect method to every param an expression value names.

        Args:
            value: The value, expression or not.
            method: Called when a named param's value changes.

        Returns:
            The NoticeConnections. Keep them alive; dropping them stops the listening.
        """
        connections = []
        if not (isinstance(value, str) and chunk_utils.has_expression(value)):
            return connections
        for node_name, param_name in chunk_utils.parse_expression(value):
            ref = self._resolve_expression_ref(node_name, param_name)
            if ref is None:
                # During a load this is the expected first outcome, not a fault:
                # values are restored before their chunk is registered, so a
                # sibling ref cannot resolve yet. load_chunks retries once the
                # batch is registered and reports whatever is still dangling
                # then, so warning here would only ever be a false alarm.
                if chunk_notice._loading_stage is not None:
                    logger.debug("Expression ref @%s.%s@ not resolvable yet (loading)", node_name, param_name)
                elif not _names_output_port(self, node_name, param_name):
                    logger.warning("Expression ref @%s.%s@ not found", node_name, param_name)
                continue
            conn = chunk_notice.NoticeConnection(
                method=method,
                alias=chunk_notice.ChunkNoticeAlias.VALUE_CHANGED,
                sender=ref.get_attribute_sender("value"),
            )
            connections.append(conn)
        return connections

    def _on_ref_changed(self, notice=None, sender=None):
        if self._resolving_ref:
            # An expression cycle. Each ref installs a NoticeConnection back to this
            # method, so a.p = "@b.p@" with b.p = "@a.p@" bounces between the two senders
            # until the interpreter runs out of stack. Stop at the second visit rather
            # than raise: unlike the DagNode side (topo_order raises CircularDependency
            # Error on a solve), this fires from notice dispatch during ordinary editing,
            # where the useful outcome is a settled value plus a diagnosable warning.
            logger.warning(
                "Expression cycle at %s: %r refers back to itself through another param; "
                "leaving it at its previous value",
                self.name, self.__dict__.get("value"),
            )
            return
        self.refresh_expression_value()

    def refresh_expression_value(self) -> None:
        """Re-announce this param's value because what its expression reads has changed.

        The raw text is untouched -- only what it resolves to moved -- so nothing would
        otherwise fire: widgets keep showing the old number and the USD attrs this param
        drives keep the old value. Used by an expression ref changing upstream and by a
        Stage Expression changing a variable.
        """
        if self._resolving_ref:
            return
        self._resolving_ref = True
        try:
            attr_sender = self.get_attribute_sender("value")
            attr_sender.old_value = self.__dict__.get("value")
            attr_sender.execute()
        finally:
            self._resolving_ref = False

    @property
    def raw_value(self) -> Any:
        """The stored value before expression evaluation. Use this for display purposes."""
        return self.__dict__.get("value")

    @override
    def _old_value_for(self, name: str) -> Any:
        # `value` reads back resolved, so clearing a wire whose source happens to equal the
        # value it is reset to compared equal and sent nothing: the widget stayed locked and
        # the expression stayed in USD. An expression is compared as the text it is stored as.
        if name == "value":
            raw = self.__dict__.get("value")
            if isinstance(raw, str) and chunk_utils.has_expression(raw):
                return raw
        return super()._old_value_for(name)

    @override
    def __getattribute__(self, name: str) -> Any:
        if name == "value" and key_bake.AT:
            frame_value = key_bake.live_value(self)
            if frame_value is not key_bake.MISSING:
                return frame_value  # a keyed param: the keys' value at the current frame
        if name == "value" and "value" in self.__dict__:
            raw = self.__dict__["value"]
            if isinstance(raw, str) and chunk_utils.has_expression(raw):
                raw = self._resolve_expression_string(raw)
            # A ${VAR} is deliberately NOT substituted here. USD evaluates expression
            # variables in asset paths and variant selections and nowhere else, so a param
            # carrying one hands the text through untouched and lets composition do it --
            # the one thing usd_chunks must not do is make them work in places OpenUSD says
            # they do not. See ChunkParamBase.value_changed for the warning on misuse.
            #
            # A prim path inside a namespaced host resolves under the namespace: the
            # network's chunks were written against the root, and the host says where in
            # the scene that root is. raw_value stays what the file holds.
            if isinstance(raw, str) and raw and self._is_prim_path_param():
                namespace = self.network_namespace()
                if namespace:
                    raw = chunk_utils.apply_namespace(namespace, raw)
            return raw
        return super().__getattribute__(name)

    def _is_prim_path_param(self) -> bool:
        """Whether this param names prim paths.

        Decided by the convention the gizmo system also reads (chunk_gizmo): a LineEdit called
        primpath_location, or one flagged PRIM_SELECTION. There is no type-level marker for a
        prim path; this is it.
        """
        try:
            if ChunkFlags.ParamType.LINEEDIT not in self.get_type():
                return False
        except Exception:
            return False
        return self.name == "primpath_location" or self.has_flag(ChunkFlags.ParamFlags.PRIM_SELECTION)

    def network_namespace(self) -> str:
        """The scene root every prim path this param names is relative to.

        That is the namespaces of the network hosts enclosing it (chunk_stage.host_networks),
        outermost first, joined. Empty outside any namespaced host, which is the common case
        and costs a walk up the owner chain.

        Returns:
            The namespace, "" outside any namespaced host.
        """
        parts = []
        # From the owning chunk's owner, not from the param's: a host's own params are its
        # interface to the graph outside, and its location field IS the namespace -- it
        # must not resolve inside it, or typing /a/b there with /a set reads back as /b.
        chunk = self.get_chunk()
        owner = chunk.get_owner() if chunk is not None else self.get_owner()
        while owner is not None:
            namespace = getattr(owner, "_network_namespace", "")
            if namespace:
                parts.append(namespace)
            owner = getattr(owner, "get_owner", lambda: None)()
        return "".join(reversed(parts))

    def _resolve_expression_string(self, expr: str) -> Any:
        if self._resolving_expr:
            # Reading a cyclic expression re-enters through the ref's own .value
            # (__getattribute__ resolves it), so break the loop with the default. Only
            # debug: a value read happens on every widget paint, and a cycle would turn
            # the warning in _on_ref_changed into a flood.
            logger.debug("Expression cycle while resolving %s — falling back to default", self.name)
            return self.__dict__.get("default_value")
        self._resolving_expr = True
        try:
            return self._resolve_expression_string_uncached(expr)
        finally:
            self._resolving_expr = False

    def _resolve_expression_string_uncached(self, expr: str) -> Any:
        tokens = chunk_utils.parse_expression(expr)
        if len(tokens) == 1 and expr.strip() == f"@{tokens[0][0]}.{tokens[0][1]}@":
            ref = self._resolve_expression_ref(*tokens[0])
            return self._as_own_number(ref.value) if ref is not None else self.__dict__.get("default_value")
        result = expr
        for node_name, param_name in tokens:
            ref = self._resolve_expression_ref(node_name, param_name)
            val = str(ref.value) if ref is not None and ref.value is not None else ""
            result = result.replace(f"@{node_name}.{param_name}@", val)

        # On a numeric param the substituted string is meant as a sum, not as text:
        # "@a.x@ * @b.y@" becomes "20.0 * 3.0" above and has to come back as 60.0, or the
        # param reads as a str and every consumer downstream (the USD attr write included)
        # gets the wrong type. String params keep interpolation -- that is what builds a
        # path like "@A.primpath_location@/geo" -- and eval_arithmetic returns None for
        # anything that isn't pure arithmetic, so a numeric param holding something
        # unevaluable still falls through to the substituted text rather than raising.
        if self._expression_is_numeric():
            if (number := chunk_utils.eval_arithmetic(result)) is not None:
                return self._as_own_number(number)
        return result

    def _as_own_number(self, value: Any) -> Any:
        """value as this param's number type, so a float param wired to an int reads a float.

        Args:
            value: What the expression resolved to.

        Returns:
            The cast number, or value unchanged if either side is not a number.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not self._expression_is_numeric():
            return value
        types = ChunkFlags.ParamTypeToTypes(self.evaluate_type())
        return int(value) if types[0] is int else float(value)

    def _expression_is_numeric(self) -> bool:
        """True if this param holds a number, so an expression on it should be computed."""
        types = ChunkFlags.ParamTypeToTypes(self.evaluate_type())
        return bool(types) and all(t in (int, float) for t in types)


class Checkbox(ChunkParamBase[bool]):
    """A checkbox param holding a bool.

    Here rather than in chunk.py, which re-exports it, because the framework adds one itself:
    ChunkModule.create gives every chunk of a cache_cook module its cache_result toggle, and
    chunk_registry cannot import chunk.py, which imports it.
    """

    flags: IntFlag = attrs.field(default=ChunkFlags.ParamFlags.LABELED)

    @classmethod
    @override
    def get_type(cls) -> ChunkFlags.ParamType:
        return ChunkFlags.ParamType.CHECKBOX


class ChunkContainerBase(ChunkCommon):
    """Base class for containers: Vectors, Groups and Chunks.

    A container holds params (ChunkParamBase) and other containers.

    Attributes:
        children (NameSyncedContainer): The container owning the child params
        widget_factory (ChunkWidgetFactoryBase | None): A factory a UI implementation can use
            to replace the default widgets of the container and its children
    """

    children: NameSyncedContainer[ChunkCommon] = attrs.field(
        init=False,
        factory=NameSyncedContainer[ChunkCommon],
        metadata=AttributeMetadata(send_mode=SendMode.NO_SEND, copy_mode=CopyMode.COPY),
    )

    widget_factory: ChunkWidgetFactoryBase | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.instance_of(ChunkWidgetFactoryBase)),
        metadata=AttributeMetadata(copy_mode=CopyMode.SHARE),
    )

    @override
    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        self.children.set_owner(self)

    @override
    def get_notice_alias(self) -> chunk_notice.ChunkNoticeAlias:
        return chunk_notice.ChunkNoticeAlias.GROUP_CHANGED

    @override
    def data_changed(self, notice: chunk_notice.ChunkNotice | None = None) -> chunk_notice.ChunkNotice | None:
        if isinstance(notice, chunk_notice.AttributeStateChangeNotice) and notice.data.get_owner() == self:
            # If this container holds nested chunks, and the DISABLED state was switched, we should propagate the state
            # to all nested chunks. This is done because the chunk layers are muted/unmuted based on the ENABLED state,
            # and if parent chunks are DISABLED and nested chunks are not, the nested chunk layer will not be muted
            old_state = ChunkFlags.State(notice.data.old_value)
            new_state = ChunkFlags.State(notice.data.value)
            added = new_state ^ (new_state & old_state)
            removed = old_state ^ (new_state & old_state)

            if ChunkFlags.State.DISABLED in (added | removed):

                def _pred(val) -> TypeGuard[ChunkBase]:
                    return isinstance(val, ChunkBase)

                for cc in self.get_params(_pred):
                    if ChunkFlags.State.DISABLED in added:
                        cc.set_state(ChunkFlags.State.DISABLED)
                    else:
                        cc.unset_state(ChunkFlags.State.DISABLED)

        return super().data_changed(notice)

    def remove_param_or_group(self, param: ChunkCommon):
        """Remove a direct child of this container.

        Args:
            param (ChunkCommon): The child to remove
        """
        own_p = self.children.pop(param)
        if not own_p:
            return

        own_p.set_owner(None)

    def request_delete(self):
        """Delete this container, and with it its children."""
        # Retire from module execution up here, not in the super() call at the end: the child
        # loop below detaches this container's own params, and its PARAM_REMOVED notices can
        # re-enter the DAG solve long before super().request_delete() would set the flag. See
        # ChunkCommon.request_delete for what the flag protects against.
        self._deleting = True

        # Call request_delete on all children. This will send PARAM_REMOVED on the removed
        # children.
        #
        # get_my_params(), not get_params(): the latter walks the whole nested ChainMap, so a
        # context would delete a grandchild param (a sub-chunk's own Menu/Slider) directly,
        # leaving that sub-chunk alive but gutted -- get_param() returning None on a chunk that
        # was never asked to delete, and so never marked _deleting. Anything the teardown then
        # cascades into (reconcile_edit_targets re-running an Edit Target, a refresh callback)
        # crashes on the missing param. Deleting only direct children keeps the order right:
        # each child container tears down its own subtree, marking itself first.
        for param in self.get_my_params():
            param.request_delete()

        self.children.clear()
        self.children.set_owner(None)

        super().request_delete()

    @overload
    def get_param(self, param: ChunkCommon | str | HashVal) -> ChunkCommon | None: ...

    @overload
    def get_param(self, param: ChunkCommon | str | HashVal, predicate: Predicate[ValueT] | None) -> ValueT: ...

    def get_param(
        self, param: ChunkCommon | str | HashVal, predicate: Predicate[ValueT] | None = None
    ) -> ChunkCommon | None | ValueT:
        """Find a param or group inside this container, by object, hash, name or dotted path.

        For example::

            my_chunk.get_param("groupA.groupB.param")

        A bare name returns the first param with that name. A group requires unique names among
        its own children only, so several params in one hierarchy can share a name.

        A predicate narrows and checks the result type::

            p = my_chunk.get_param("a_slider", chunk.is_inst(chunk.Slider))
            p.value = 10

        Args:
            param (ChunkCommon | str | HashVal): The param to find, or its name or path
            predicate (Predicate[ValueT] | None): Only return the param if it matches this

        Returns:
            ChunkCommon | None: The param, or None if not found
        """
        if isinstance(param, (ChunkCommon, HashVal, ProxyParam)):
            return self.children.get_param(param, predicate)
        elif isinstance(param, str):
            return self.children.get_by_name(param, predicate)

    @overload
    def get_params(self) -> tuple[ChunkCommon, ...]: ...

    @overload
    def get_params(self, predicate: Predicate[ValueT] | None) -> tuple[ValueT, ...]: ...

    def get_params(self, predicate: Predicate[ValueT] | None = None) -> tuple[ChunkCommon, ...] | tuple[ValueT, ...]:
        """Get every param in this container, nested ones included.

        Args:
            predicate (Predicate[ValueT] | None): Only return params matching this. Defaults to None.

        Returns:
            tuple[ChunkCommon, ...]: The params
        """
        return self.children.get_params(predicate)

    @overload
    def get_my_params(self) -> tuple[ChunkCommon, ...]: ...

    @overload
    def get_my_params(self, predicate: Predicate[ValueT] | None) -> tuple[ValueT, ...]: ...

    def get_my_params(
        self, predicate: Predicate[ValueT] | None = None
    ) -> tuple[ChunkCommon, ...] | tuple[ValueT, ...]:
        """Get the params added directly to this container.

        Args:
            predicate (Predicate[ValueT] | None): Only return params matching this. Defaults to None.

        Returns:
            tuple[ChunkCommon, ...]: The params
        """
        return self.children.get_my_params(predicate)

    def check_hierarchy(self):
        """A debug function for checking the hierarchy structure of a group.

        Raises:
            TypeError: An owner is not set to a child of this group
            TypeError: The owner of a child is not a ChunkNoticePropagator
            ValueError: The owner of a child does not itself hold the child
            NameError: Duplicate chunk in the hierarchy
            NameError: Duplicate name in the hierarchy
        """
        failed_msg = f"check_hierarchy for {self.name} failed! \n"
        failed_msg += " Reason: {}"

        found_params: set[ChunkCommon] = set()

        # Names are checked among siblings, not across the whole hierarchy: a param is
        # addressed relative to its owner, so two groups may each hold a "General"
        # without either becoming unreachable. Renderer settings are the case that
        # proves it -- every installed renderer gets a group and every one of them ends
        # up with a General for its leftovers.
        #
        # Keyed by id() rather than by the owner itself, so this never depends on how a
        # param defines equality: two distinct groups that happen to compare equal must
        # still be two scopes.
        found_names: dict[int, set[str]] = {}

        for p in self.get_params():
            if isinstance(p, ChunkBase):
                # Chunks (inherit from ChunkAttributes) do not need owners
                continue

            owner = p.get_owner()
            if isinstance(owner, NameSyncedContainer):
                # Get the owner of the container, i.e the group or chunk
                owner = owner.get_owner()

            if not owner:
                raise TypeError(
                    failed_msg.format(f"{p.name} does not have an owner. All params except Chunks should have an owner")
                )

            if not isinstance(owner, chunk_notice.ChunkNoticePropagator):
                raise TypeError(failed_msg.format(f"{p.name}'s owner is not a ChunkNoticePropagator object"))

            if isinstance(owner, ChunkContainerBase) and not isinstance(owner, ChunkListGroupBase):
                if p not in [x._param_ref if isinstance(x, ProxyParam) else x for x in owner.get_my_params()]:
                    raise ValueError(
                        failed_msg.format(f"{p.name} has owner: {owner.name}. Owner does not hold this param")
                    )

            if p in found_params:
                raise NameError(failed_msg.format(f"{p.name} is duplicated in the hierarchy"))
            found_params.add(p)

            direct_owner = p.get_owner()
            if isinstance(direct_owner, NameSyncedContainer):
                direct_owner = direct_owner.get_owner()

            siblings = found_names.setdefault(id(direct_owner), set())
            if p.name in siblings:
                owner_name = getattr(direct_owner, "name", "<no owner>")
                raise NameError(
                    failed_msg.format(f"param name: {p.name} is not unique under {owner_name}")
                )
            siblings.add(p.name)

    def print_hierarchy(self):
        """Print the container and its children as a tree, for debugging."""

        def inset(i):
            return "." * i * 4

        max_inset = 15

        msg = f"\n{'-' * max_inset}* {self.name} hierarchy *{'-' * max_inset}\n\n"
        for indent, p in self.iter_hierarchy():
            cls_name = f"[{p.__class__.__name__}]"
            if len(cls_name) > max_inset:
                cls_name = f"[{p.__class__.__name__[0 : max_inset - 1]}]"

            offset = "." * (max_inset - len(cls_name))

            msg += f"{cls_name}{offset}{inset(indent)}{p.name}"
            if isinstance(p, ChunkParamBase):
                msg += f" -> {p.evaluate_type().name}"

            owner = p.get_owner()
            if isinstance(owner, NameSyncedContainer):
                # Get the owner of the container, i.e the group or chunk
                owner = owner.get_owner()

            if owner and isinstance(owner, ChunkContainerBase):
                msg += f". Owner = ({owner.name})"

            msg += f". Id = ({hex(id(p))})"
            msg += "\n"

        self.get_logger().info(msg)

    def iter_hierarchy(self, level=0) -> Generator[tuple[int, ChunkCommon], None, None]:
        """Walk this container and everything under it, depth first.

        Args:
            level (int, optional): The depth of this container. Defaults to 0.

        Yields:
            tuple[int, ChunkCommon]: (depth, object), starting with this container
        """
        yield level, self
        for p in self.get_my_params():
            if isinstance(p, ChunkGroupBase):
                yield from p.iter_hierarchy(level + 1)
            else:
                yield level + 1, p


class ChunkGroupBase(ChunkContainerBase):
    """Base class for dynamic containers, which can hold any number of children of any type.

    Chunks and Groups are dynamic in that sense. Vectors are not, and do not subclass this.
    """

    def add_params(self, params: Iterable[ChunkT], force_unique: bool = True, clone: bool = False) -> list[ChunkT]:
        """Add several params, calling add_param on each.

        Args:
            params (Iterable[ChunkCommon]): The chunk objects to add
            force_unique (bool, optional): Force unique param names. Defaults to True.
            clone (bool, optional): Add clones instead of the params themselves. Defaults to False.

        Returns:
            list[ChunkCommon]: The added params, which differ from the input if clones were made
        """
        new_params = []
        for param in params:
            if clone:
                p = self.add_param(param.clone(), force_unique)
            else:
                p = self.add_param(param, force_unique)
            new_params.append(p)
        return new_params

    def add_param(self, param: ChunkT, force_unique: bool = True) -> ChunkT:
        """Add a param to this group's children.

        Changes to the param propagate to this group, since they share the same hierarchy; see
        ChunkNoticePropagator. To add the same param several times, add clones::

            group.add_param(param.clone())
            group.add_params([param, param.clone(), param.clone()])

        Args:
            param (ChunkT): A parameter to add. May also be another ChunkContainer, which will nest the group
            force_unique (bool): If a param already exists in the hierarchy, we most often do not want a direct duplicate.
                This enables the check, and if a duplicate exists, raises a ValueError. However, if the hash is unique but
                the name is a duplicate, this will resolve the name conflict by incrementing a numerical suffix. If set to False,
                this check is never performed, instead any duplicate will simply replace the old parameter. Defaults to True

        Returns:
            ChunkT: The param

        Raises:
            ValueError: If the param is a direct duplicate (hash exists already)
        """
        new_param = None
        if force_unique:
            new_param = self.resolve_new_param(param)

        if new_param is None or new_param is param:
            new_param = param

        if isinstance(new_param, ChunkCommon):
            # Add the new param to self.children container. The owner/ownee relationship is handled
            # by the container, so should not modify owner here
            self.children.add(new_param)

            if isinstance(new_param, ChunkContainerBase):
                # Also append the children of the group, as this allows for fast lookups across the layers
                self.children.add_nested(new_param.children)

        else:
            raise ValueError("Chunks only support params inherited from ChunkCommon")
        return new_param

    def resolve_new_param(self, param: ChunkT) -> ChunkT | None:
        """The param, renamed if its name conflicts with another child of this group.

        Args:
            param (ChunkParamBase): A param or container

        Returns:
            ChunkT: The param, possibly with a new name

        Raises:
            ValueError: The same param (same hash) is already here
        """
        # A key lookup down the ChainMap, not `param in self.get_params()`: that materialised
        # every param of every nested container (a tuple of ChainMap.values(), each entry a
        # walk of the chain) to answer a membership question, on every add. On a context it
        # is the whole scene, so appending the 50th chunk to a chain cost 5x the first --
        # the one thing about a node graph that must not get slower as the graph grows.
        if param in self.children:
            raise ValueError(f"A duplicate for param {param.name} was found on container {self.name}")

        new_param = param

        if not isinstance(param, ProxyParam):
            reserved_names = self.get_reserved_names()

            new_name = self.get_valid_child_name(param.name, reserved_names)
            new_param.name = new_name

            reserved_names.add(new_name)

            # A chunk entering a scene or chunkgroup keeps its own param names: they are
            # attrs on its own prim, so they can't clash with another chunk. Renamed, a
            # group called "Output" became "Output1" next to a chunk named Output, and its
            # saved values were not read back on reopen.
            entering_context = isinstance(new_param, ChunkBase) and self.has_flag(ChunkFlags.GroupFlags.CONTEXT)
            if isinstance(new_param, ChunkGroupBase) and not entering_context:
                for p in new_param.get_params():
                    if not isinstance(p, ProxyParam):
                        new_name = self.get_valid_child_name(p.name, reserved_names)
                        reserved_names.add(new_name)
                        p.name = new_name

        return new_param

    def get_reserved_names(self) -> set[str]:
        """The names a new child may not take: every direct child's name, and this group's own.

        Returns:
            set[str]: The reserved names
        """
        return set(self.children.get_my_names()) | set([self.name])

    def get_valid_child_name(self, orig_name: str, reserved_names: set[str]) -> str:
        """A unique form of orig_name; see NameSyncedContainer.get_valid_child_name.

        Delegated to `self.children` (the NameSyncedContainer that owns the authoritative
        name map) rather than implemented here, so the per-prefix "next index to try"
        cache lives in one place and applies to every path that renames a new or existing
        child -- this one and ChunkCommon._unique_among_siblings's rename path alike.
        """
        return self.children.get_valid_child_name(orig_name, reserved_names)


class ChunkListGroupBase(ChunkGroupBase):
    """Base class for list containers, whose rows each hold proxies of the children.

    Besides the container's children, the group holds one group per row, holding proxies of
    those children. A UI shows the rows (proxy_params) and hides the children. A proxy is
    practically identical to the param it references, except for its 'value': renaming the
    referenced param renames every proxy of it. Proxies are read and set like regular
    params, but reached through get_indexed_param() rather than get_param().

    get_params() and get_my_params() return the proxies; get_param() does not, and returns
    from the 'children' container the proxies reference. So get_param() changes every row
    at once, and add_param() adds a param to every row.

    Attributes:
        size (int): The number of rows. It can change at runtime to grow or shrink the list
        proxy_params (list[ChunkGroupBase]): The groups holding each row's proxies. Managed
            internally, never modified from outside
    """

    size: int = attrs.field(default=0)
    proxy_params: list[ChunkGroupBase] = attrs.field(factory=list, init=False)

    @overload
    def get_indexed_param(self, param: ChunkCommon | str | HashVal, index: int) -> ChunkCommon | None: ...
    @overload
    def get_indexed_param(
        self, param: ChunkCommon | str | HashVal, index: int, predicate: Predicate[ValueT] | None = None
    ) -> ValueT: ...

    def get_indexed_param(
        self, param: ChunkCommon | str | HashVal, index: int, predicate: Predicate[ValueT] | None = None
    ) -> ChunkCommon | None | ValueT:
        """The proxy of a param in one row.

        Args:
            param (ChunkCommon | str | HashVal): The param to look for, or its name
            index (int): The row, an index into proxy_params
            predicate (Predicate[ValueT] | None): Only return the proxy if it matches this. Defaults to None

        Returns:
            ChunkCommon | None: The proxy of param in that row

        Raises:
            IndexError: If the index is out of bounds
        """
        if len(self.proxy_params) == 0 and not predicate:
            return

        if index >= len(self.proxy_params):
            raise IndexError("Index out of range")

        res = self.proxy_params[index].get_param(param)
        if not predicate or predicate(res):
            return res

        raise ValueError(f"Predicate {predicate} failed for get_indexed_param with index {index}")


    @override
    def value_changed(self, attrname: str, old_value: Any, value: Any):
        if old_value is None or attrname != "size":
            return super().value_changed(attrname, old_value, value)

        if value > old_value:
            for i in range(old_value, value):
                # No LABELED: the index string ("0", "1", ...) as a row header serves
                # little purpose and just costs vertical space -- the row's own fields
                # already identify it (e.g. a name/label field, per-row). Inherit the
                # list's own layout (e.g. HORIZONTAL) so a list author can lay each row's
                # fields out side by side instead of always stacked.
                folds = ChunkFlags.GroupFlags.FOLD_ROWS in self.flags
                # FOLD_ROWS: a header per row (its label) that folds it, folded to start with.
                row_flags = (ChunkFlags.GroupFlags.LABELED | ChunkFlags.GroupFlags.COLLAPSABLE
                             if folds else ChunkFlags.GroupFlags.NONE)
                group = ChunkGroupBase(str(i), flags=row_flags, layout=self.layout)
                if folds:
                    group.set_state(ChunkFlags.State.COLLAPSED)
                group.set_owner(self)
                self.proxy_params.append(group)

                NameSyncedContainer.create_proxy(self.children, group.children)
                self.send_self(chunk_notice.ChunkNoticeAlias.PARAM_ADDED, group)

        elif value < old_value and len(self.proxy_params) > value:
            # Pop from the tail inward: popping ascending indices while iterating shifts
            # every later element down one, so proxy_params[i] would run off the end (and
            # delete the wrong rows). Removing the highest index first keeps the lower ones
            # stable. Clamp the top to the actual length in case it's already shorter.
            removed = range(value, min(old_value, len(self.proxy_params)))
            for i in reversed(removed):
                self._delete_row(i)
            self._renumber_row_refs(removed)

        if value != old_value:
            NameSyncedContainer.params_generation += 1
            for i, grp in enumerate(self.proxy_params):
                grp.name = str(i)

        return super().value_changed(attrname, old_value, value)

    def _delete_row(self, index: int) -> None:
        """Delete row index, telling every UI showing the list that it went.

        PARAM_REMOVED goes first, as PARAM_ADDED does for a new row: a UI finds the row's
        widget by the row, and deleting the row lets its widget go.

        Args:
            index: The row to delete.
        """
        row = self.proxy_params[index]
        self.send_self(chunk_notice.ChunkNoticeAlias.PARAM_REMOVED, row)
        row.request_delete()
        self.proxy_params.pop(index)

    def _renumber_row_refs(self, removed: Iterable[int]) -> None:
        """Keep every expression naming one of these rows (@Node.item[2]@) on the same row.

        Rows are named by position, so removing one moves the rows after it down: a ref to
        a later row is renumbered to follow it, and a ref to a removed row loses its wire,
        the way unwiring it in the graph would, rather than quietly reading another row.

        Args:
            removed: The indices the removed rows had.
        """
        removed = list(removed)
        chunk = self.get_chunk()
        if not removed or chunk is None:
            return
        try:
            chunks = chunk_registry.ChunkRegistry().scene.get_chunks()
        except Exception:
            return
        names = [p.name for p in self.children.get_my_params()]
        for other in chunks:
            for param in iter_params_and_rows(other):
                raw = getattr(param, "raw_value", None)
                if not (isinstance(raw, str) and chunk_utils.has_expression(raw)):
                    continue
                text, hit = chunk_utils.renumber_row_refs(raw, chunk.name, names, removed)
                if hit:
                    param.value = param.default_value
                    # A row's wire is its text alone; get_usd_prop on one would answer for
                    # its template, whose array attribute it shares with every row.
                    if isinstance(param, ChunkParamBase):
                        # The ref to the missing row already read the default, so the reset
                        # was no change and wrote nothing: announce it, or USD keeps the text.
                        param.refresh_expression_value()
                        if attr := param.get_usd_prop():
                            chunk_utils.clear_connections_everywhere(attr.GetStage(), attr)
                elif text != raw:
                    param.value = text

    @overload
    def get_params(self) -> tuple[ChunkCommon, ...]: ...

    @overload
    def get_params(self, predicate: Predicate[ValueT] | None = None) -> tuple[ValueT, ...]: ...

    @override
    def get_params(self, predicate: Predicate[ValueT] | None = None):
        res = []
        for container in self.proxy_params:
            res.extend(container.get_params(predicate))
        return tuple(res)

    @override
    def get_my_params(self, *args, **kwargs) -> tuple[ChunkGroupBase, ...]:
        return tuple(self.proxy_params)

    def remove_index(self, index: int):
        """Remove one row, reducing the size by 1.

        The row's group gets request_delete(). An index out of range is logged and ignored.

        Args:
            index (int): The row to remove
        """
        try:
            self.proxy_params[index].get_dag_node().disconnect()
            self._delete_row(index)
        except IndexError as e:
            self.get_logger().warning("Failed to remove index from list. Index out of range %s", e)
            return

        self.size -= 1
        self._renumber_row_refs([index])

    @override
    def add_param(self, param: ChunkT, force_unique: bool = True) -> ChunkT:
        param = super().add_param(param, force_unique)

        for proxy_group in self.proxy_params:
            proxy_group.add_param(ProxyParam(param))  # type: ignore
        return param


def iter_params_and_rows(chunk: ChunkBase) -> Generator[ChunkCommon, None, None]:
    """chunk.get_params(), plus every list-group row, which get_params leaves out."""
    for param in chunk.get_params():
        yield param
        if isinstance(param, ChunkListGroupBase):
            yield from param.get_params()


def list_row_of(template: ChunkCommon | None, index: int) -> ProxyParam | None:
    """Row `index` of a list-group template param, or None if there is no such row.

    What an @Node.param[index]@ expression names. A missing row is None rather than an
    error: rows come and go at runtime, and a ref to one that is gone reads the default the
    way a ref to a missing param does.
    """
    owner = template.get_owner() if template is not None else None
    while owner is not None and not isinstance(owner, (ChunkListGroupBase, ChunkBase)):
        owner = owner.get_owner()
    if not isinstance(owner, ChunkListGroupBase) or not 0 <= index < len(owner.proxy_params):
        return None
    # By the template itself, not its name: a renamed template's rows still answer to it.
    return owner.get_indexed_param(template, index)


def list_row_ref(row: ProxyParam) -> str | None:
    """The name an expression reads `row` by -- "item[1]" -- or None if it is not a row."""
    # Ownership chain: ProxyParam -> NameSyncedContainer -> ChunkGroupBase("1") -> ChunkListGroupBase
    container = row.get_owner()
    row_group = container.get_owner() if container is not None else None
    if not (isinstance(row_group, ChunkGroupBase) and row_group.name.isdigit()
            and isinstance(row_group.get_owner(), ChunkListGroupBase)):
        return None
    return f"{row.name}[{row_group.name}]"


class ChunkBase(ChunkGroupBase):
    """Base class for Chunks. Similar to a group but meant to be the top level owner of other params."""

    # The config is set from the chunk_registry.ChunkModule.load_config() function.
    # This is because the config can be loaded independently from the chunk, without
    # having to execute main() of the chunk module.
    _config: ChunkConfig | None = attrs.field(default=None, init=False, metadata=AttributeMetadata(serialize=True))

    # For CONTEXT chunks: the USD prim path this context maps to. Chunks within
    # the context are placed at {prim_path}/chunks/{chunk_name}. Falls back to
    # _CHUNKS_ROOT when None.
    prim_path: str | None = attrs.field(default=None)

    @override
    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        self.add_callback(
            self.disable,
            notice_alias=chunk_notice.ChunkNoticeAlias.MENU_ACTION_NOTICE,
            send_on_create=False,
            private=True,
        )
        self.add_callback(
            self.enable,
            notice_alias=chunk_notice.ChunkNoticeAlias.MENU_ACTION_NOTICE,
            send_on_create=False,
            private=True,
        )
        self.add_callback(
            self.remove,
            notice_alias=chunk_notice.ChunkNoticeAlias.MENU_ACTION_NOTICE,
            send_on_create=False,
            private=True,
        )
        self.add_callback(
            self.trigger_on_create_callbacks,
            notice_alias=chunk_notice.ChunkNoticeAlias.CHUNK_LOADED,
            send_on_create=False,
            private=True,
        )

    def __enter__(self) -> Self:
        """`with chunk:` -- where chunks created inside the block go is the scene's to say
        (see SceneSender.enter_chunk)."""
        self.get_scene().enter_chunk(self)
        return self

    def __exit__(self, *exc) -> None:
        self.get_scene().exit_chunk(self)

    @override
    def convert_attr(self, attr: attrs.Attribute, val: Any) -> Any:
        # Sanitize each path segment so prim_path stays a valid USD path, but leave None
        # alone -- otherwise str(None) makes prim_path the string "None", which is truthy
        # and Sdf.Path("None") collapses to an invalid empty path (breaks chunkgroups /
        # _resolve_chunk_root).
        #
        # Every illegal character matters, not just spaces. Anything -- a comma or a hyphen in a context's display name
        # ("SO-101 Bench", "One Stage, Three Shots") -- produced a prim_path Sdf.Path
        # silently refuses to compose into a real prim: the tab looked created, but no
        # chunk placed "under" it ever actually had anywhere to live. Tf.MakeValidIdentifier
        # is USD's own routine for this and handles every illegal character, not just one;
        # applied per path segment (split on "/") so it sanitizes names, not the slashes
        # that separate them.
        if attr.name == "prim_path" and val is not None:
            text = str(val)
            return "/".join(Tf.MakeValidIdentifier(part) if part else part for part in text.split("/"))
        return super().convert_attr(attr, val)

    def start_gizmo(self, notice=None, sender=None):
        """Send GIZMO_START; a callback for when a host starts a drag."""
        _DRAGGING[id(self)] = weakref.ref(self)
        for hook in GIZMO_START_HOOKS:
            hook(self)
        self.send_self(chunk_notice.ChunkNoticeAlias.GIZMO_START)

    def stop_gizmo(self, notice=None, sender=None):
        """Send GIZMO_STOP; a callback for when a host ends a drag.

        The drag's last write cooks first (GIZMO_STOP_HOOKS), so the chunk holds where the
        handle was let go by the time STOP goes out. Closed before that write, so it cooks
        what is below in full; a chunk that previewed and was not reached by it cooks in full
        after (preview_cook).
        """
        _DRAGGING.pop(id(self), None)
        for hook in GIZMO_STOP_HOOKS:
            hook(self)
        _cook_previewed()
        self.send_self(chunk_notice.ChunkNoticeAlias.GIZMO_STOP)

    def disable(self, notice=None, sender=None):
        """Set the DISABLED state; usable as a callback."""
        self.set_state(ChunkFlags.State.DISABLED)

    def enable(self, notice=None, sender=None):
        """Clear the DISABLED state; usable as a callback."""
        self.unset_state(ChunkFlags.State.DISABLED)

    def remove(self, notice=None, sender=None):
        """Delete this chunk; usable as a callback."""
        self.request_delete()

    @chunk_notice.without_edit_context
    def trigger_on_create_callbacks(self, notice=None, sender=None):
        """Trigger every on-create callback in this chunk's hierarchy.

        Runs once the chunk is loaded and added to the scene, as a callback on CHUNK_LOADED.
        Outside the chunk's edit context: each callback triggered runs in its own owner's.

        Args:
            notice: The notice, when called as a callback.
            sender: The sender, when called as a callback.
        """
        for _, child in self.iter_hierarchy():
            for cb in child.get_on_create_callbacks():
                if cb.alias == chunk_notice.ChunkNoticeAlias.CHUNK_LOADED:
                    continue
                cb.trigger()

    def get_config(self) -> ChunkConfig | None:
        """The config this chunk's module declared, or None."""
        return self._config

    @override
    def get_edit_context(self) -> Sdf.Layer | None:
        if self._config and self._config.interactive:
            return None
        return super().get_edit_context()

    def reauthor_driven_attrs(self) -> None:
        """Author again the connection and value of every param of this chunk that drives a
        real prim attribute (connect_usd_attr).

        Those live in the chunk's layer, but they are the params' state rather than what a
        cook produced: a param is bound once -- by the module, by show_attribute, or on
        being edited away from its default -- and stays bound whether or not the next cook
        binds it again. The framework clears the layer before every cook, so it puts them
        back after one. Only this chunk's own params: a chunk nested inside keeps its own.
        """
        for _, param in self.iter_hierarchy():
            if getattr(param, "_driven_attr_paths", None) and param.get_chunk() is self:
                param._author_driven_connections()

    @override
    def get_chunk_module(self) -> chunk_registry.ChunkModule | None:
        """The registered module this chunk's type names, or None.

        Looked up in the registry by config.module -- the same name a saved file records as
        info:chunkType -- rather than held on the chunk. A chunk can therefore only ever run
        what a registered module defines, which is exactly what reopening the file will run:
        a saved file is the whole description of what the network does.

        The registry's module is the copy chunks are built from. A chunk module can exist
        twice in sys.modules under different keys (its bare name, and a package path when
        its folder is importable), so it is found by the registry's name, never by import.

        A dict lookup (ChunkRegistry.get_chunk_module does no discovery), so it is cheap
        enough for the gizmo hooks, which are asked per draw and per drag tick.

        Returns:
            The ChunkModule, or None for a chunk no module made (a plain Chunk built in the
            interpreter, a tab context) or whose module is not registered.
        """
        if not (cfg := self._config) or not cfg.module:
            return None
        return chunk_registry.ChunkRegistry().get_chunk_module(cfg.module)

    def _module_hook(self, name: str) -> Callable | None:
        """The function this chunk's module defines under name, or None.

        The single place a chunk's behaviour hooks -- execute, commit, the gizmo hooks -- are
        resolved: everything that runs module code for a chunk asks here rather than reading
        the module itself. It reads the module get_chunk_module finds in the registry, so
        whatever the registry holds -- after Reload Chunks too -- is what runs.

        Args:
            name: The hook's name in the module, e.g. "execute".

        Returns:
            The callable, or None when the chunk has no module or its module defines no
            callable of that name.
        """
        module = getattr(self.get_chunk_module(), "module", None)
        hook = getattr(module, name, None)
        return hook if callable(hook) else None

    def can_cook(self) -> bool:
        """Whether this chunk's module defines execute(), i.e. whether cook() has anything to run.

        A chunk without one (a chunkgroup) holds other chunks and authors nothing itself.
        """
        return self._module_hook("execute") is not None

    def _cook(self) -> bool:
        """Run this chunk's module into its own edit layer, now: chunk_cook.cook.

        Owned by the framework, not meant to be overridden: a chunk's behaviour is its
        module's execute(). Handed what the cook needs from above chunk_cook -- where a
        chunk's layer is, and how to stamp the module hash.
        """
        return chunk_cook.cook(
            self, chunk_registry.ChunkLayerManager().get_layer, chunk_utils.stamp_module_hash)

    @override
    def get_chunk(self) -> ChunkBase | None:
        return self

    @override
    def get_notice_alias(self) -> chunk_notice.ChunkNoticeAlias:
        return chunk_notice.ChunkNoticeAlias.CHUNK_CHANGED

    @override
    def add_param(self, param: ChunkT, force_unique: bool = True, notify: bool = True) -> ChunkT:
        into_context = isinstance(param, ChunkBase) and self.has_flag(ChunkFlags.GroupFlags.CONTEXT)
        if into_context:
            # A context is what a scene holds, so this is where a chunk enters one -- every
            # path does: SceneSender.add_chunk, a paste, a load, grouping into a chunkgroup.
            # Before anything is added, so a refused chunk leaves nothing half-wired.
            check_chunk_type(param)
        elif isinstance(param, ChunkBase) and self.get_context() is not None:
            # Nested into a chunk that is already in a scene, so it enters the scene here
            # instead -- after the check its owner passed on the way in. Lacking a module of
            # its own, it answers to its owner's, as check_chunk_type does for a chunk nested
            # before entry. A chunk being built outside any scene (a module's main()) is not
            # checked yet: it is, whole, when it enters one.
            check_chunk_type(param, self.get_chunk_module())
        do_context_setup = notify and into_context
        if do_context_setup:
            # Clear the chunk's edit layer to a fresh slate BEFORE adding -- adding fires
            # PARAM_ADDED, which can trigger the chunk's execute() (e.g. via _wire_inputs);
            # clearing afterwards would wipe what execute just authored.
            lm = chunk_registry.ChunkLayerManager()
            if lm.initialized and lm.defer_new(param):
                pass
            elif lm.initialized:
                if layer := lm.get_or_create_layer(param):
                    layer.Clear()
                    chunk_cook.mark_cook_stale(param)
        res = super().add_param(param, force_unique)
        if do_context_setup:
            chunk_notice.send_notice(chunk_notice.ChunkNoticeAlias.CHUNK_LOADED, param, data=param)
        return res

    def get_context(self) -> ChunkBase | None:
        """The nearest CONTEXT chunk at or above this one, or None."""
        owner = self
        while owner:
            if isinstance(owner, ChunkBase) and owner.has_flag(ChunkFlags.GroupFlags.CONTEXT):
                return owner
            owner = owner.get_owner()
        return None


class UnregisteredChunkTypeError(TypeError):
    """A chunk whose class is defined outside the framework and outside its registered module.

    Raised when such a chunk is added to a scene; see check_chunk_type.
    """


def _is_framework_class(cls: type) -> bool:
    """Whether cls is defined in usd_chunks itself (Chunk, ChunkBase, a context)."""
    return cls.__module__ == "usd_chunks" or cls.__module__.startswith("usd_chunks.")


def check_chunk_type(c: ChunkBase, fallback: chunk_registry.ChunkModule | None = None) -> None:
    """Refuse a chunk whose behaviour a saved file could not bring back.

    A chunk can't do anything its module doesn't define, so a saved file is always the whole
    description of what the network does: behaviour comes only from a registered chunk
    module, and data lives in USD. The one way round that is a chunk *class* -- a subclass
    of Chunk with methods, callbacks wired in __init__ or overrides -- defined somewhere a
    reopen never runs: a script, the interpreter, a test. It would work for this session
    and come back from the file as its registered type (or a plain runtime chunk), silently
    without whatever the class added.

    So a chunk entering a scene must be one of:

    - a framework class (Chunk, ChunkBase, a context -- anything in usd_chunks). It has no
      behaviour of its own: its hooks are looked up in its registered module, and one with
      no module has none (a chunk built in the interpreter, a tab context). Callbacks a
      script adds to it are session-only by design, like a script editor's.
    - a class defined in the registered module its config names. That is the module a
      reopen runs, so the class comes back with it.

    Compared by the registry's module name, not by module object: a chunk module can exist
    twice in sys.modules under different keys (its bare name, and a package path), and both
    resolve to one registered module. ChunkBase nested inside c are checked too, against
    their own module or, lacking one, c's -- the module whose main() built them.

    Args:
        c: The chunk being added.
        fallback: The module c answers to when it has none of its own: that of the chunk it
            is being nested into, when that one is already in a scene.

    Raises:
        UnregisteredChunkTypeError: c, or a chunk nested in it, has such a class.
    """
    registry = chunk_registry.ChunkRegistry()
    outer = c.get_chunk_module() or fallback
    for _, obj in c.iter_hierarchy():
        if not isinstance(obj, ChunkBase) or _is_framework_class(cls := type(obj)):
            continue
        own = obj.get_chunk_module() or outer
        if own is None or registry.get_chunk_module(cls.__module__) is not own:
            where = f"registered module {own.module_name!r}" if own else "no registered module"
            raise UnregisteredChunkTypeError(
                f"Cannot add chunk {obj.name!r}: its class {cls.__qualname__} is defined in "
                f"{cls.__module__!r}, and the chunk has {where}. A chunk type must live in a "
                "registered chunk module (a .py on USD_CHUNK_DIRS with main() and config()): "
                "a saved file records only the module's name, so a class defined anywhere "
                "else would not survive a save and reopen. Move the class into its chunk "
                "module, or build a plain chunk.Chunk and wire session callbacks onto it."
            )


class ChunkVectorBase(ChunkContainerBase, ChunkUsdAttributeSupport):
    """Base class for vector params: a container with a fixed number of params.

    A vector is used like a valued param, with 'value' reading and writing its children::

        vec = chunk.Vector("my_vec", param=chunk.Slider(), length=3, suffixes="xyz")

        vec[0] = 10
        vec.x = 10
        vec.value = (0, 1, 2)

    Attributes:
        param (ChunkParamBase): The param each component is cloned from
        length (int): How many components the vector has
        suffixes (tuple[str, ...] | str | None): A string or tuple of strings with
            len(suffixes) == length, naming the components. They are appended to the param's
            name if it has one
    """

    param: ChunkParamBase = attrs.field(default=None, repr=False, metadata=AttributeMetadata(serialize=False))
    length: int = attrs.field(default=0)
    suffixes: Sequence[str] | str | None = attrs.field(default=None)
    _default_value: Sequence[Any] | None = attrs.field(default=None, alias="default_value")

    # A Vector's own .flags is GroupFlags-typed (needed for widget construction -- see
    # has_flag override below) and can't also carry ChunkFlags.ParamFlags.OUTPUT: GroupFlags
    # and ParamFlags are separate IntFlag classes with overlapping bit values, and has_flag()
    # does a strict same-class check, so combining them via `|` makes OUTPUT silently
    # undetectable (or, the other way round, makes GroupFlags checks crash). is_output is a
    # dedicated field so a Vector can be a computed output without touching .flags at all.
    is_output: bool = attrs.field(default=False)

    # Raw @Node.vecParam@ expression string driving this vector's value, when set.
    # Whole-vector references only -- the referenced param must itself resolve to a
    # same-length sequence. None means the vector's value comes from its own children.
    _expr_value: str | None = attrs.field(
        default=None, init=False, metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND)
    )
    _expression_connections: list = attrs.field(
        default=attrs.Factory(list), init=False, metadata=AttributeMetadata(send_mode=SendMode.NO_SEND)
    )

    # Re-entrancy guards for expression cycles (a.p = "@b.p@" while b.p = "@a.p@").
    # Two flags, not one: the notice path calls execute(), which legitimately reads
    # self.value and so must be allowed through the read guard.
    _resolving_ref: bool = attrs.field(
        default=False,
        init=False,
        metadata=AttributeMetadata(
            copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND, validate=False, convert=False
        ),
    )
    _resolving_expr: bool = attrs.field(
        default=False,
        init=False,
        metadata=AttributeMetadata(
            copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND, validate=False, convert=False
        ),
    )

    # Set by _set_children_blocked while assigning children one at a time, so
    # data_changed can skip writing a (still partial) tuple to the storage attr
    # without suppressing each child's own notify (which widgets rely on to refresh).
    _suppress_storage_write: bool = attrs.field(
        default=False, init=False, metadata=AttributeMetadata(copy_mode=CopyMode.NO_COPY, send_mode=SendMode.NO_SEND)
    )

    @override
    def validate_attr(self, attr: attrs.Attribute, val: Any) -> bool:
        if attr.name == "suffixes" and val is not None:
            if len(val) < self.length:
                raise ValueError(
                    "Vector suffixes length is smaller than vector length. Set either as 'XYZ' or ('X', 'Y', 'Z') for a 3 length vector"
                )
        return super().validate_attr(attr, val)

    @override
    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        self._attr_senders["value"] = AttributeSender(self, "value", chunk_notice.ChunkNoticeAlias.ATTRIBUTE_CHANGED)

        if not self.children.empty() or not self.param:
            # __attrs_post_init__ was called when copied, so no need to reinitialize the children as they
            # have already been initialized
            return

        if self.length and self._default_value and (self.length != len(self._default_value)):
            raise ValueError(f"Length and default_value of vector {self.name} does not match")

        if not self.length and self._default_value:
            self.length = len(self._default_value)
        elif not self.length and self.suffixes:
            self.length = len(self.suffixes)

        if not self.suffixes:
            self.suffixes = "abcdefghijklmnopqrstuvwxyz"[: self.length]

        for i in range(self.length):
            # Clone the self.param length times, and add the clones to the clildren container
            np = self.param.clone()

            if self.suffixes:
                np.name += self.suffixes[i]

            if self.is_output:
                # Children are plain scalar params (Slider etc.) -- no GroupFlags/ParamFlags
                # collision for them, unlike the vector itself, so OUTPUT can go straight
                # on .flags to get the normal widget.set_enabled(False) treatment.
                np.set_flag(ChunkFlags.ParamFlags.OUTPUT)

            self.children.add(np)

        if self._default_value:
            self.default_value = self._default_value

    def __getitem__(self, key: str | int) -> ChunkParamBase:
        """A component by index or name, e.g. vec[0] or vec["x"].

        Args:
            key (str | int): name or index of the component

        Raises:
            KeyError: if key is not accessible

        Returns:
            ChunkParamBase: The component param
        """
        if isinstance(key, str):
            param = self.get_param(key)
        elif isinstance(key, int):
            param = self.get_my_params()[key]
        if not param or not isinstance(param, ChunkParamBase):
            raise KeyError(f"Index {key} does not exist on vector")
        return param

    @override
    def data_changed(self, notice: chunk_notice.ChunkNotice | None = None) -> chunk_notice.ChunkNotice | None:
        my_notice = super().data_changed(notice)

        stage = chunk_registry.ChunkRegistry().scene.get_stage()
        if (
            notice
            and stage
            and isinstance(notice.data, AttributeSender)
            and notice.data.name == "value"
            # Recorded even while blocked; only the driven-attr push below is a reaction.
            # See ChunkParamBase.data_changed.
        ):
            # notice.data is typically a *child's* AttributeSender (bubbled up through
            # the DAG), whose .value is a single scalar -- not usable here. This vector's
            # own self.value (tuple, already expression-aware) is what must be written.
            raw = self.raw_value
            is_expr = isinstance(raw, str) and chunk_utils.has_expression(raw)
            val = self.value
            # Keyed: the slider is saved, and what it drives takes the frame's value (key_bake).
            stored = raw if key_bake.live_value(self) is not key_bake.MISSING else val
            # _set_children_blocked sets this while assigning each child in turn, to
            # avoid writing a partial tuple to the storage attr on the first (still
            # mid-assignment) bubble -- that write would otherwise be the one that lazily
            # authors the attr and never gets corrected afterward. Notices still need to
            # propagate normally during the loop (this doesn't use is_blocked()) so each
            # child's own widget refreshes live as it's set.
            if val is not None and not self._suppress_storage_write:
                prev_write = chunk_notice._usd_write_active
                chunk_notice._usd_write_active = True
                try:
                    # Inside a variant the write still goes into this chunk's own layer.
                    variant_layer = chunk_utils.chunk_write_layer(stage, self) if self._var_selections else None
                    with chunk_utils.edit_context_for(stage, self._var_selections, variant_layer):
                        if self._param_attr_path and (usd_attr := stage.GetAttributeAtPath(Sdf.Path(self._param_attr_path))):
                            # See ChunkParamBase.data_changed for why a param bound from inside a
                            # variant (show_attribute) must re-enter it here rather than rely on
                            # the ambient edit target -- that is the ordinary case for a ChunkVectorBase
                            # too (displayColor, extent, ... are common on a variant-scoped prim).
                            # Inside one, the chunk's own layer, where a chunk's edits always go.
                            #
                            # Outside a variant, the attr's own home layer, as its scalar
                            # counterpart resolves it. This used to keep the ambient edit
                            # target, which is not where _sync_vector_input authors the attr
                            # (the bookkeeping layer, session by default) -- so every edit
                            # after the first landed in a weaker layer than the value it was
                            # meant to replace, and a vector never changed again.
                            home = chunk_utils.get_attr_home_layer(usd_attr)
                            if home is None and usd_attr.GetPrim().GetTypeName() != chunk_naming.CHUNK_PRIM_TYPENAME:
                                # Still bound straight to the prim it shows (show_attribute: a
                                # Light's colour set at create, before it is promoted to drive
                                # the light): the chunk's own layer, where its cook authors
                                # that prim. The bookkeeping layer is the network's root,
                                # stronger than every chunk, so the chunk could never change
                                # the value again.
                                home = self.get_edit_context()
                                if home is None or not stage.HasLocalLayer(home):
                                    home = None
                                    usd_attr = None
                            elif home is None:
                                home = chunk_utils.get_bookkeeping_layer(stage, self.get_chunk())
                            if not usd_attr:
                                pass  # no layer of this stage to write it in: see above
                            elif not is_expr:
                                current = usd_attr.Get()  # the default the write sets, not a key
                                if current != stored:
                                    with chunk_utils.edit_context_for(stage, self._var_selections, home):
                                        usd_attr.Set(chunk_utils.as_attr_value(usd_attr, stored))
                            else:
                                chunk_root = str(usd_attr.GetPrim().GetParent().GetPath())
                                usd_attr.SetConnections([
                                    Sdf.Path(
                                        f"{chunk_root}/{node}.outputs:{attr_name}"
                                        if stage.GetPrimAtPath(Sdf.Path(f"{chunk_root}/{node}")).GetAttribute(f"outputs:{attr_name}").IsValid()
                                        else f"{chunk_root}/{node}.inputs:{attr_name}"
                                    )
                                    for node, attr_name in chunk_utils.parse_expression_attrs(raw)
                                ])
                    if not self.is_blocked():
                        self._write_driven_attrs(stage, val)
                finally:
                    chunk_notice._usd_write_active = prev_write

            # Forward on this vector's own "value" sender so anything depending on the
            # whole vector (e.g. a downstream @Node.vecParam@ expression) reacts too.
            chunk_notice.send_notice(notice.data.get_notice_alias(), self.get_attribute_sender("value"), self.get_usd_prop())

        return my_notice

    def __setitem__(self, key: str | int, val: Any) -> ChunkParamBase | None:
        """Set a component's value by index or name.

        Args:
            key: The component's index or name.
            val: The new value.

        Raises:
            ValueError: The component is a container, not a valued param.
        """
        param = self[key]
        if not isinstance(param, ChunkParamBase):
            raise ValueError("ChunkContainers does not support value assignment")

        param.value = val

    @property
    def raw_value(self) -> Any:
        """The stored expression string, or the tuple of children's raw values."""
        if self._expr_value is not None:
            return self._expr_value
        return tuple(x.raw_value for x in self.get_my_params() if isinstance(x, ChunkParamBase))

    @property
    def value(self):
        """The components' values as a tuple, or the resolved expression if one is set."""
        if key_bake.AT:
            frame_value = key_bake.live_value(self)
            if frame_value is not key_bake.MISSING:
                return frame_value  # keyed: the keys' value at the current frame
        if self._expr_value is not None and chunk_utils.has_expression(self._expr_value):
            return self._resolve_expression_tuple(self._expr_value)
        return tuple(x.value for x in self.get_my_params() if isinstance(x, ChunkParamBase))

    @value.setter
    def value(self, val: Sequence[Any] | str):
        """Set every component from a sequence, or from a whole-vector expression."""
        if isinstance(val, str) and chunk_utils.has_expression(val):
            self._expr_value = val
            self._expression_connections = []
            for node_name, param_name in chunk_utils.parse_expression(val):
                ref = self._resolve_expression_ref(node_name, param_name)
                if ref is None:
                    # As a scalar's: during a load the ref is often not made yet, and the
                    # loader retries (_resolve_pending_expressions) and warns if it still fails.
                    if chunk_notice._loading_stage is not None:
                        logger.debug("Expression ref @%s.%s@ not resolvable yet (loading)", node_name, param_name)
                    elif not _names_output_port(self, node_name, param_name):
                        logger.warning("Expression ref @%s.%s@ not found", node_name, param_name)
                    continue
                conn = chunk_notice.NoticeConnection(
                    method=self._on_ref_changed,
                    alias=chunk_notice.ChunkNoticeAlias.VALUE_CHANGED,
                    sender=ref.get_attribute_sender("value"),
                )
                self._expression_connections.append(conn)
            self._push_resolved_children()
            return

        self._expr_value = None
        self._expression_connections = []
        if not len(val) == self.length:
            raise ValueError(
                f"Trying to set value {val} on vector param {self.name} with wring size. Size should be {self.length}"
            )

        self._set_children_blocked(val)

    def _push_resolved_children(self) -> None:
        """Push the resolved tuple down into the child params.

        Their own widgets then display real numbers rather than the parent's expression string.
        """
        resolved = self.value
        if resolved is None or len(resolved) != self.length:
            return
        self._set_children_blocked(resolved)

    def _set_children_blocked(self, val: Sequence[Any]) -> None:
        """Set every child from val, holding this vector's storage-attr write until all are set.

        data_changed checks _suppress_storage_write. Without it, the first (still
        mid-assignment) child change would be the one that lazily authors the chunk-prim storage
        attr, permanently baking in a stale value with only some components set.

        Deliberately does NOT use set_blocked(), which is transitive to children via their
        owner-chain is_blocked() check -- that would also suppress each child's own notify,
        which their widgets rely on to refresh live as they're set.

        Announces nothing while a load is restoring values, the same rule value_changed
        follows. This call used to solve right there, cooking the chunk before the rest of
        its inputs were back: a camera restored its clipping range, cooked with the default
        target, and wrote its lens onto /cameras/camera1. The load cooks once, after
        everything is restored.

        Outside a load the children and the vector's own notice share one batched solve.
        Each child's change solves on its own otherwise, so one vector set cooked everything
        downstream length + 1 times -- a handle drag cooked what was below it four times per
        mouse move.
        """
        loading = chunk_notice._loading_stage
        with contextlib.nullcontext() if loading else chunk_cook.batched_solve():
            self._suppress_storage_write = True
            try:
                for i in range(self.length):
                    self[i] = val[i]
            finally:
                self._suppress_storage_write = False
            if not loading:
                self.get_attribute_sender("value").execute()

    def _on_ref_changed(self, notice=None, sender=None):
        if self._resolving_ref:
            logger.warning(
                "Expression cycle at %s: %r refers back to itself through another param; "
                "leaving it at its previous value",
                self.name, self._expr_value,
            )
            return
        self._resolving_ref = True
        try:
            self._push_resolved_children()
        finally:
            self._resolving_ref = False

    def _resolve_expression_tuple(self, expr: str) -> tuple:
        if self._resolving_expr:
            logger.debug("Expression cycle while resolving %s — falling back to default", self.name)
            return self.default_value
        self._resolving_expr = True
        try:
            return self._resolve_expression_tuple_uncached(expr)
        finally:
            self._resolving_expr = False

    def _resolve_expression_tuple_uncached(self, expr: str) -> tuple:
        tokens = chunk_utils.parse_expression(expr)
        if len(tokens) == 1 and expr.strip() == f"@{tokens[0][0]}.{tokens[0][1]}@":
            ref = self._resolve_expression_ref(*tokens[0])
            if ref is not None:
                ref_val = ref.value
                if isinstance(ref_val, (tuple, list)) and len(ref_val) == self.length:
                    return tuple(ref_val)
        return self.default_value

    @property
    def default_value(self):
        """The components' default values as a tuple."""
        return tuple(x.default_value for x in self.get_my_params() if isinstance(x, ChunkParamBase))

    @default_value.setter
    def default_value(self, val: Sequence[Any]):
        """Set every component's default from a sequence of the vector's length."""
        if val is None:
            return

        if not len(val) == self.length:
            raise ValueError(
                f"Trying to set value {val} on vector param {self.name} with wring size. Size should be {self.length}"
            )

        for i in range(self.length):
            self[i].default_value = val[i]

    def get_type(self):
        """VECTOR combined with the component param's type."""
        return ChunkFlags.ParamType.VECTOR | self.param.get_type()

    def evaluate_type(self):
        """VECTOR combined with the component param's current type."""
        return ChunkFlags.ParamType.VECTOR | self.param.evaluate_type()

    def has_flag(self, flag: IntFlag) -> bool:
        """Check a flag, reading OUTPUT from is_output rather than from .flags.

        A vector's flags are GroupFlags, and ParamFlags.OUTPUT shares a bit with one of them;
        see the is_output field. Everything else defers to the normal check.

        Args:
            flag: The flag to check.

        Returns:
            True if the flag is set.
        """
        if flag == ChunkFlags.ParamFlags.OUTPUT:
            return self.is_output
        return super().has_flag(flag)




class ChunkConfig(AttributesBase):
    """Base class for Configs. A config sets some load time configurations for a chunk."""

    def get_variants(self) -> list:
        """The menu entries, building them first if they were declared lazily.

        Memoised onto the field, so the callable runs once per process however many menus
        are drawn. Callers should use this rather than reading .variants, which may still
        be the callable.

        Returns:
            The variants, empty if building them failed.
        """
        variants = self.variants
        if callable(variants):
            try:
                variants = list(variants())
            except Exception as e:  # noqa: BLE001 - a menu must still open
                # Variants are an optional extra on one entry, and this runs while a menu is
                # being drawn for EVERY chunk -- one module that cannot build its list must
                # not take the whole chunk menu with it. Sdr.Registry() can raise, for
                # example, when an installed plugin advertises an invalid version.
                logger.warning("Could not build menu variants for %r: %s", self.module, e)
                return []
            object.__setattr__(self, "variants", variants)
        return variants

    category: str = attrs.field(default="Chunks")
    # The icon the chunk's nodes show: a built-in icon's name (usd_chunks/resources/icons/
    # node/<name>.svg) or a path to an image. Set by the chunk itself; nothing else picks one,
    # so a chunk that sets none shows none. A chunk prim's UsdUINodeGraphNodeAPI icon still
    # wins, for one node. See chunk_icons.
    icon: str = attrs.field(default="")
    description: str = attrs.field(default="Chunk description...")
    load_for_plugin: str | None = attrs.field(default=None)
    # The host applications the module runs in, each a name with an optional version
    # specifier: ["houdini>=21.5", "blender>=5.1"]. Empty, or not set: every host. Matched
    # against SceneSender.get_host() by ChunkModule.should_load_for_host; elsewhere the
    # module is skipped as quietly as a load_for_plugin miss.
    hosts: list[str] = attrs.field(factory=list)
    requirements: list[str] = attrs.field(factory=list)
    # Packages only some cooks need: URDF Import's DAE and OBJ reader, for a robot that has
    # DAE or OBJ meshes. Not installed when the module loads, as `requirements` are; a cook
    # that needs them asks with chunk.require_packages, under the same rules (the host's
    # question, USD_CHUNK_AUTO_INSTALL). They count as declared, for `usdchunks deps` and a
    # recipe's manifest, like `requirements`.
    optional_requirements: list[str] = attrs.field(factory=list)
    required_modules: list[str] = attrs.field(factory=list)
    module: str = attrs.field(default="")
    interactive: bool = attrs.field(default=False)
    # The module vouches that a cook's result depends only on its params, the files they
    # name, its code, and whatever its cache_key() hook returns -- so a result cooked before
    # can be read back from disk instead of cooked again. Each chunk of it gets a
    # cache_result checkbox to opt out one node; USD_CHUNKS_COOK_CACHE=0 opts out all of
    # them. See cook_cache.
    cache_cook: bool = attrs.field(default=False)
    # cache_cook that cannot be turned off: no cache_result checkbox, USD_CHUNKS_COOK_CACHE=0
    # does not apply, and a fast cook is stored too. For a chunk whose result is
    # only reproducible where it was made -- Blender Import's, from a .blend that may be
    # gone -- so the cache entry is the result, not a shortcut to it. Implies cache_cook.
    cache_always: bool = attrs.field(default=False)
    # Cook this chunk every time a network opens, instead of reading back the result kept
    # when it was saved (open_cache). For a module whose result depends on something no key
    # can see: the clock, an unseeded random, a web request.
    cook_on_open: bool = attrs.field(default=False)
    # The module reads its params' keys itself (chunk.value_at) and bakes them in one cook: a
    # solver, or an IK seeded from its last frame. Its params read their sliders, and a frame
    # change does not cook it. Otherwise a keyed param reads the keys' value at the current
    # frame, and a frame change cooks its chunk as a new value does (key_bake).
    reads_keys: bool = attrs.field(default=False)
    # The module reads a simulation below it (chunk.solver_stage): where the solver had a body
    # or a joint at the frame before chunk.cooking_frame(node). A solver that steps (its steps_frames hook) then
    # cooks it, and the chunks between it and the solver, once a frame as it simulates, and
    # drives its next step with what they wrote: a controller in the loop (key_bake).
    reacts_to_solver: bool = attrs.field(default=False)
    # Param values a chunk of this module gets when it is made new -- from a menu or a script
    # (MenuEntry.create) -- and not when a saved one is loaded. For a better default that must
    # not change saved networks: a saved chunk stores only the values that differ from main()'s
    # defaults, so changing a default moves every saved one, and this moves none.
    new_values: dict = attrs.field(factory=dict)
    # A cook long enough to wait for (sim_bake.wait): the chunk's sliders set their value when
    # the mouse lets go, not on every move of a drag, which started a whole remesh per move.
    # The number beside the slider still follows the drag.
    cook_on_release: bool = attrs.field(default=False)
    # The module's cook reads only what is wired above it (the mesh it edits) and builds no
    # params of its own. Made by a script with an input inside a change_block, it then skips
    # the cook every new chunk gets before it is wired (SceneSender.place): that cook did
    # the whole job -- a Subdivide subdividing, an Edit Mesh replaying -- on a chain not yet
    # wired, and the block cooks it again once it is. A 177-chunk handheld built 20% faster.
    waits_for_wiring: bool = attrs.field(default=False)
    # Kept out of the chunk menu. For a type that exists so something can be SAVED and read
    # back rather than created by hand -- `runtime`, the type a chunk built in the
    # interpreter is written as. It still has to be a registered module, since that is how
    # a load finds what to rebuild a prim from; it just should not be offered as a thing to
    # add to a graph.
    hidden: bool = attrs.field(default=False)
    terminal: bool = attrs.field(default=False)  # no outputs:chunk authored; chunk terminates the exec chain
    # How many exec input slots the chunk has. 1 is the ordinary case: one inputs:chunk
    # port, which may still carry several wires stacked on it. Above 1 the slots are
    # POSITIONAL and each gets its own port -- Stage Expression Switch's slot 0 is the
    # normal path and slot 1 the matched one, so which wire landed where is the whole
    # meaning. A dynamic-slot chunk (dynamic_exec_inputs) is neither: its slot
    # count grows with what is wired into it, which is that field's business, not this one's.
    exec_inputs: int = attrs.field(default=1)
    # Grows a fresh numbered exec input slot (inputs:chunk, inputs:chunk1, ...) per branch
    # wired in, plus one empty trailing slot to attach the next branch to -- Merge and
    # Switch both need every upstream branch as its own port rather than several wires
    # stacked on one. Distinct from exec_inputs, which is a fixed, positional count set at
    # config time; here the count is not known until the graph is wired.
    dynamic_exec_inputs: bool = attrs.field(default=False)
    # Cooks again when a chunk is wired below it, because what it writes names what is below
    # (Transform's op order). Any other chunk's result doesn't change when it gains one.
    cooks_when_wired_below: bool = attrs.field(default=False)
    outputs: list[tuple[str, str]] = attrs.field(factory=list)  # extra typed output ports: [(name, SdfTypeName), ...]
    # Extra menu entries: [(label, {param: value}), ...], or a callable returning them.
    #
    # A callable because building this list can be expensive and is only ever needed to
    # draw a menu. mtlx_shader enumerates 784 MaterialX definitions from the Sdr registry
    # to collapse them into 217 entries, which measured at 1.88s -- 76% of the whole
    # registry discovery -- paid in every process, including headless sweeps that never
    # draw a menu at all. Pass a callable and that cost moves to the first menu build.
    variants: list[tuple[str, dict]] | Callable[[], list[tuple[str, dict]]] = attrs.field(
        factory=list
    )
    gizmos: list[GizmoBase] = attrs.field(factory=list)  # viewport handles: authored as ui:gizmo:* on the chunk prim

    @override
    def get_notice_alias(self) -> chunk_notice.ChunkNoticeAlias:
        return chunk_notice.ChunkNoticeAlias.CHUNK_CONFIG_CHANGED





def is_inst(cls: type[ValueT]) -> Predicate[ValueT]:
    """Create a predicate that checks, and narrows the type of, an instance of `cls`.

    Args:
        cls (type[ValueT]): The type to check

    Returns:
        Predicate[ValueT]: The predicate function
    """

    def _fn(v: Any) -> TypeGuard[ValueT]:
        return isinstance(v, cls)

    return _fn


def all_chunks(chunks) -> list[ChunkBase]:
    """Every chunk inside the given ones, groups excluded, at any depth."""
    found = []
    for c in chunks:
        sub = [p for p in c.get_my_params() if isinstance(p, ChunkBase)]
        found.extend(all_chunks(sub) if sub else [c])
    return found
