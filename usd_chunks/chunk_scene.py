"""The DCC boundary: the object a host implements to give chunks a scene.

SceneSender is what usdview, and any other host, subclasses -- it owns the chunk
container, the current context, the selection, and the save/load entry points. It was
the tail of chunk_core, and nothing in chunk_core refers to it, so the dependency runs
one way only: this module imports the model, the model never imports this.

That one-way direction is the reason it could move at all. It does NOT make this
module lightweight -- SceneSender is built on ChunkBase and NameSyncedContainer, so
importing it still loads the whole model. What it buys is that the host-facing surface
is now one file you can read end to end, rather than the last 600 lines of a 4900-line
one.

Import it from here. chunk_core used to re-export it lazily for older code; that alias is
gone, because chunk_core cannot import this module without a cycle.
"""
from __future__ import annotations

import contextlib
import difflib
import threading
import logging
import weakref
from abc import abstractmethod
from pathlib import Path
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from pxr import Gf, Sdf, Usd, UsdGeom

from usd_chunks import chunk_catalog, chunk_cook, chunk_naming, chunk_notice, chunk_registry, chunk_scheduler
from usd_chunks import chunk_stage, chunk_trace, chunk_utils, key_bake
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_naming import CHUNKGROUP_MODULE  # noqa: F401  re-exported
from usd_chunks.graph import backdrops, engine, layout
from usd_chunks.chunk_core import (  # noqa: F401  all_chunks re-exported
    ChunkBase,
    ChunkParamBase,
    ChunkHash,
    NameSyncedContainer,
    all_chunks,
    group_parent_path,
    check_chunk_type,
    is_inst,
)

logger = logging.getLogger(__name__)



#: Set by a graph frontend: returns the USD position at the center of the graph it shows, or
#: None. Nodes a script makes in an app start there, so they land where the user is looking.
graph_center_hook: Callable[[], tuple[float, float] | None] | None = None

#: Space between two nodes a script makes, in a row. The same as the default layout's.
_SCRIPT_NODE_STEP = 260.0


# call_later's hand-offs from other threads, each with the thread it waits for (run_pending).
_pending_calls: list[tuple[threading.Thread, Callable[[], Any]]] = []
_pending_lock = threading.Lock()


def run_pending() -> None:
    """Run what other threads handed to call_later for this thread, the scene's own.

    For a scene with no event loop: call_later drains this on every call from the scene's
    thread, and `usdchunks run` before it writes anything. A host with a loop never queues
    here. What waits for a thread that has ended runs on the main one.
    """
    here = threading.current_thread()
    main = here is threading.main_thread()
    while True:
        with _pending_lock:
            at = next((i for i, (thread, _) in enumerate(_pending_calls)
                       if thread is here or (main and not thread.is_alive())), None)
            if at is None:
                return
            _, fn = _pending_calls.pop(at)
        try:
            fn()
        except Exception:  # noqa: BLE001 - one bad hand-off must not stop the rest
            logger.exception("a call handed to the scene's thread failed")


def _no_op() -> None:
    """What call_later returns when there is nothing left to cancel."""


class SceneSender(chunk_notice.ChunkNoticePropagator):
    """Scene access for one DCC: the stage, its selection and time, and notices for changes.

    A DCC host subclasses this; see hosts/usdview/__init__.py for an example. The
    class is not purely abstract, as most functions dealing with chunks are implemented
    here, but a subclass should implement every @abstractmethod.
    """

    #: Whether a load cooks only what the active views reach. A host whose graph recooks
    #: for its active view straight after a load sets this: that recook mutes everything the
    #: view cannot reach, so cooking it during the load is work nobody sees. The rest stays
    #: stale and cooks when its view is activated. Off by default, because a script or the
    #: CLI never runs that recook and relies on the load to cook the whole network.
    load_cooks_active_views_only: bool = False

    #: Whether this scene belongs to an app the user works in, like usdview. A script's own
    #: Scene refuses to start while one is live: it would build on a stage nobody sees and
    #: take the registry away from the app. Scene.current() is the way in instead.
    is_app: bool = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.set_chunks(NameSyncedContainer())

        # The thread that may touch this scene: the one that made it, the main one in every
        # app, a worker in a server that keeps its scene off the main thread (call_later).
        self._home_thread = threading.current_thread()
        self._modified = False
        self._scene_file = Path()
        self._current_context: weakref.ReferenceType[ChunkBase] | None = None
        self._selected_chunks: weakref.WeakSet[ChunkBase] = weakref.WeakSet()
        self._stage_replaced_listeners: list = []
        # Scripting: scene.create, and the `with chunk:` blocks open around it.
        self._creator: Creator | None = None
        self._scopes: list = []
        self._upstream: list[ChunkBase | None] = []
        # Where this script's nodes go in an app's graph: the first node's position (None
        # for the default row), whether it has been looked up yet, and how many have been
        # placed in the row since.
        self._script_origin: tuple[float, float] | None = None
        self._script_origin_found = False
        self._script_count = 0
        # Nodes a script made outside an app, waiting for lay_out_scripted.
        self._to_lay_out: weakref.WeakSet[ChunkBase] = weakref.WeakSet()

    @property
    def current_context(self) -> ChunkBase | None:
        """The chunk new chunks are parented to, or None for the scene root.

        add_chunk reads this. Both graph frontends have to set it -- creating a node while
        dived into a group must land inside the group -- so it is public API rather than
        the private attribute each of them was reaching into.
        """
        return self._current_context() if self._current_context else None

    @contextlib.contextmanager
    def creating_in(self, context: ChunkBase | None):
        """Parent chunks created in this block to `context`.

        Frontends use this instead of saving, assigning and restoring _current_context by hand,
        where forgetting the restore would leave every later chunk silently landing in the group.

        Nesting restores the previous context, not the root, so a dive inside a paste inside a
        group unwinds correctly.

        Args:
            context: The context to create chunks in; None means the scene root.

        Yields:
            None, with `context` current.
        """
        previous = self._current_context
        self._current_context = weakref.ref(context) if context is not None else None
        try:
            yield
        finally:
            self._current_context = previous

    def add_stage_replaced_listener(self, callback) -> None:
        """Register a callback invoked when the DCC opens a new stage.

        chunk_stage.initialize calls this so that reload_for_stage runs on file open.

        Args:
            callback: Called with no arguments after the stage is replaced.
        """
        self._stage_replaced_listeners.append(callback)

    def notify_stage_replaced(self, stage) -> None:
        """DCC implementations call this once a new stage is fully loaded."""
        for cb in self._stage_replaced_listeners:
            cb(stage)


    def remove_chunk(self, chunk: str | ChunkHash):
        """Unload a chunk by deleting its chunk object.

        Args:
            chunk: The chunk's name or hash.
        """
        if not (c := self.get_chunk(chunk)):
            return

        c.request_delete()
        self._modified = True

    # Guards the recursion in get_root_context: creating the root goes through add_chunk,
    # which asks for a root to parent the new context to.
    _creating_root_context = False

    def peek_root_context(self) -> ChunkBase | None:
        """The scene's outermost container if it exists, without creating one.

        get_root_context is find-or-CREATE, so read paths (get_chunks, and anything built
        on it) must not call it -- merely asking what the chunks are would author a context.

        Returns:
            The root context, or None.
        """
        for c in self.chunks.get_my_params():
            if isinstance(c, ChunkBase) and c.has_flag(ChunkFlags.GroupFlags.CONTEXT):
                return c
        return None

    def get_root_context(self) -> ChunkBase | None:
        """The scene's default container, created on demand. Find-or-create.

        A chunkgroup carries a module config, so add_chunk restores _current_context after
        adding it (the group must not swallow whatever is created next). That makes this
        find-or-create rather than create: without the lookup every chunk added at the root
        would mint a group of its own.

        Returns:
            The root context, or None if the chunkgroup module is unavailable.
        """
        if (existing := self.peek_root_context()) is not None:
            return existing

        module = chunk_registry.ChunkRegistry().get_chunk_module(CHUNKGROUP_MODULE)
        if module is not None:
            created = module.create() if module.loaded else module.load()
            if created:
                # The root is itself added through add_chunk, whose CONTEXT branch asks for
                # the root to parent to -- straight back into here. The flag is what stops
                # that recursion: while the root is being made, there is nothing above it.
                self._creating_root_context = True
                try:
                    return self.add_chunk(created[0])
                finally:
                    self._creating_root_context = False

        # No registry or no chunkgroup module on the search path (a bare unit test, or a
        # misconfigured USD_CHUNK_DIRS). Fall back to a plain context so a chunk still has
        # somewhere to go rather than being dropped.
        logger.warning(
            "chunk module %r unavailable; falling back to a plain context", CHUNKGROUP_MODULE
        )
        return self.add_context("Chunks")

    def add_context(self, name: str, prim_path: str | None = None) -> ChunkBase | None:
        """Add a context chunk to the scene.

        The returned ChunkBase is a plain ChunkBase with the CONTEXT flag: an organisational
        chunk that holds other chunks under a shared layer. Concrete chunks can be added to it
        with add_param and similar.

        Args:
            name (str): The name of the context
            prim_path (str, optional): USD prim path this context maps to. Chunks within it are
                placed at ``{prim_path}/chunks/{chunk_name}``. Defaults to the global /chunks root.

        Returns:
            ChunkBase | None: The context chunk that was added to the scene
        """
        path = prim_path if prim_path else "/" + name
        return self.add_chunk(ChunkBase(name, flags=ChunkFlags.GroupFlags.CONTEXT, prim_path=path))

    def set_chunks(self, chunks: NameSyncedContainer[ChunkBase]):
        """Set the container storing all the chunks, replacing every currently loaded chunk.

        Args:
            chunks (NameSyncedContainer[ChunkBase]): The container
        """
        self.chunks = chunks
        self.chunks.get_dag_node()._part_of_graph = False
        self.get_dag_node()._part_of_graph = False
        self.chunks.set_owner(self)

        for c in self.chunks.get_my_params():
            try:
                c.check_hierarchy()
            except Exception as e:
                logger.exception(e)
                c.print_hierarchy()
                continue

            # TODO: The chunk may have been loaded before, so dumb to send CHUNK_LOADED here perhaps? CHUNK_LOADED should
            # just be called when a new chunk instance is created, but after initialization
            chunk_notice.send_notice(chunk_notice.ChunkNoticeAlias.CHUNK_LOADED, c, data=c)

            if c.has_flag(ChunkFlags.GroupFlags.CONTEXT):
                for i in c.get_my_params(is_inst(ChunkBase)):
                    chunk_notice.send_notice(chunk_notice.ChunkNoticeAlias.CHUNK_LOADED, i, data=i)

        self._modified = True

    def _sibling_names(self, parent, chunk) -> set[str]:
        """The names chunk may not take in parent: the other groups nested in it.

        Groups sit in the flat scene container, not in their parent's children, so they are
        found by the parent they record; plain chunks in parent are in get_reserved_names.
        """
        home = group_parent_path(chunk)
        return {
            other.name for other in self.chunks.get_my_params()
            if other is not chunk
            and other.has_flag(ChunkFlags.GroupFlags.CONTEXT)
            and group_parent_path(other) == home
        }

    def add_chunk(self, c: ChunkBase, notify: bool = True) -> ChunkBase | None:
        """Adds a chunk to the root of the scene.

        Args:
            c (ChunkBase): The chunk to add. Ideally this should be a context chunk, and nested chunks should live underneath
            notify (bool): Whether to fire CHUNK_LOADED after adding. Pass False to defer notification (e.g. to apply stored values first).

        Returns:
            ChunkBase | None: The added chunk

        Raises:
            UnregisteredChunkTypeError: c's class is defined outside the framework and outside
                its registered chunk module, so a save and reopen would lose it. See
                chunk_core.check_chunk_type.
        """
        # First, before a rename or a context is touched. A plain chunk is checked again as
        # it enters its context (ChunkBase.add_param), which is the choke point every other
        # way in goes through; a context itself never passes there -- it goes into the flat
        # scene container below -- so it is checked here.
        check_chunk_type(c)
        names = self.chunks.get_my_names()
        # The scene container is flat and keyed by name, but the model it holds is not: two
        # chunkgroups at different prim paths may legitimately share a name, and a live scene
        # already ends up that way (a group nested in another both default to "ChunkGroup").
        # Restoring one from a file must therefore not rename it -- the file is authoritative
        # about what it is called, its prim path already makes it unique, and the name is what
        # expressions reference and what a saved file records. Renaming on load would bring a
        # scene back with a group its own expressions no longer name.
        restoring = (
            chunk_notice._loading_stage is not None
            and c.has_flag(ChunkFlags.GroupFlags.CONTEXT)
            and getattr(c, "prim_path", None)
        )
        # A group is checked against its siblings once its parent is known, below: it is
        # unique by prim path, so only another chunk in the same parent can clash.
        if c.name in names and not restoring and not c.has_flag(ChunkFlags.GroupFlags.CONTEXT):
            c.name = c.get_valid_child_name(c.name, set(names))
        try:
            c.check_hierarchy()
        except Exception as e:
            logger.exception(e)
            return

        if c.has_flag(ChunkFlags.GroupFlags.CONTEXT):
            # A chunkgroup created with nothing dived into still belongs INSIDE the scene's
            # outermost container, exactly like a plain chunk does -- it is a node in that
            # container's graph. Without this it would fall back to the /chunks scope and
            # become a SIBLING of the root (/chunks/Group next to /chunks/ChunkGroup) -- a
            # node in no graph at all, never shown.
            # peek_root_context is None while the root itself is being created, which is what
            # keeps the root from trying to parent itself.
            parent = self._current_context
            # Only a real chunkgroup nests. add_context() makes plain module-less contexts
            # -- the named tabs load_chunks recreates from a file -- and those ARE the
            # container for what they hold; giving them a parent conjured a spurious
            # default group around every tab on reload.
            is_chunkgroup = bool(c.get_config() and c.get_config().module)
            if (
                parent is None
                and is_chunkgroup
                and not self._creating_root_context
                # Never while loading: the file's own structure is authoritative. A saved
                # chunkgroup arriving here would otherwise conjure a second, empty default
                # to nest under, and then lose a name collision with it -- reopening a
                # scene produced ChunkGroup (empty) plus ChunkGroup1 (the real one).
                and chunk_notice._loading_stage is None
            ):
                # Find-or-CREATE: a chunkgroup made when the scene is still empty must not
                # become the container itself -- it is a node dropped into the default
                # group, exactly like one made later. Otherwise whether a group is a node
                # or a container would depend on how empty the scene happened to be.
                root = self.get_root_context()
                if root is not None and root is not c:
                    parent = weakref.ref(root)
            c._parent_context = parent
            # A CONTEXT is not in the flat scene container, so the name check above cannot
            # see the one collision that matters most: a group taking the name of the group
            # it sits inside. A new scene produced /chunks/ChunkGroup/ChunkGroup -- two tabs
            # both reading "ChunkGroup", and a context path that repeated itself.
            #
            # Only for a group being CREATED. A restored one keeps its name whatever it
            # collides with: the file is authoritative about what it is called, its prim
            # path already makes it unique, and the name is what expressions reference.
            parent_ctx = parent() if parent else None
            # `restoring` above is not enough on its own: it also requires prim_path, which
            # a nested group does not have yet at this point in a load, so relying on it
            # renamed exactly the groups a file is most authoritative about. During a load,
            # nothing here renames anything.
            loading = chunk_notice._loading_stage is not None
            if not restoring and not loading:
                # Its siblings -- the chunks and groups in the same parent -- and the names
                # of the groups it sits inside, so a breadcrumb never repeats itself. A group
                # is unique by prim path, as in USD, so /chunks/ChunkGroup/a/b next to
                # /chunks/ChunkGroup/c/b is fine; checking every group in the scene renamed
                # the second one b1 for no reason.
                reserved = self._sibling_names(parent_ctx, c)
                if parent_ctx is not None:
                    reserved |= set(parent_ctx.get_reserved_names())
                ancestor = parent_ctx
                while ancestor is not None:
                    reserved.add(ancestor.name)
                    ref = getattr(ancestor, "_parent_context", None)
                    ancestor = ref() if ref else None
                if c.name in reserved:
                    c.name = c.get_valid_child_name(c.name, reserved)
            self._current_context = weakref.ref(c)
            # User-created group chunks (have a module config) need PARAM_ADDED to fire
            # so ChunkStageSync can create their USD prim. Tab contexts skip this.
            send_added = bool(c.get_config() and c.get_config().module)
            self.chunks.add(c, send_added)
            self.chunks.add_nested(c.children)
            # In the DAG, owned by the group it sits in, as a chunk in it is through that
            # group's children. A group lives in this flat container, so otherwise a cook
            # inside it climbed to the scene and stopped: nothing wired after the group it
            # is nested in cooked again, and on a load the chunk after that group could cook
            # before the nested group had made what it works on. Not the root group, which
            # holds every top-level group, nor a tab: neither is wired to anything after.
            if (
                parent_ctx is not None
                and parent_ctx is not self.peek_root_context()
                and parent_ctx.get_config() is not None
                and parent_ctx.get_config().module
            ):
                c.get_dag_node().set_owner(parent_ctx)

            if send_added:
                # Restore parent context so subsequent chunks don't fall into the group.
                self._current_context = c._parent_context
            if notify:
                chunk_notice.send_notice(chunk_notice.ChunkNoticeAlias.CHUNK_LOADED, c, data=c)

        elif self._current_context and (ctx := self._current_context()):
            ctx.add_param(c, notify=notify)
        # Nowhere to put it yet: fall back to the scene's default chunkgroup, which
        # _resolve_chunk_root places under the /chunks scope.
        elif ctx := self.get_root_context():
            ctx.add_param(c, notify=notify)
        else:
            logger.error("Failed to add chunk %s", c)
            return

        self._modified = True
        return c

    def add_chunks(self, chunks: Sequence[ChunkBase]):
        """Add all chunks in the sequence.

        Args:
            chunks (Sequence[ChunkBase]): The chunks to add to the scene
        """
        for c in chunks:
            self.add_chunk(c)

    def clear(self):
        """Clear the chunk container.

        This may not delete the chunks if references to them are held elsewhere.
        """
        self.chunks.clear()
        self._modified = True

    def holds_chunk(self, chunk: str | ChunkHash) -> bool:
        """Check if the scene holds a chunk with name or hash.

        Args:
            chunk (str | ChunkHash): The name or hash of the chunk to find

        Returns:
            bool: True if the scene holds the chunk, False otherwise
        """
        return self.get_chunk(chunk) is not None

    def get_chunk(self, chunk: str | ChunkHash) -> ChunkBase | None:
        """Return a single chunk held by the scene.

        Unlike get_chunks, this may return context chunks as well.

        Args:
            chunk (str | ChunkHash): The name or hash of the chunk to find

        Returns:
            ChunkBase | None: The found chunk, or None
        """
        res = self.chunks.get_param(chunk)
        return res if isinstance(res, ChunkBase) else None

    def get_context_for_prim_path(self, path: str) -> ChunkBase | None:
        """Return the CONTEXT chunk whose prim_path matches path, or None.

        Searches every container (get_contexts), not only graph nodes: a loaded file's
        outermost chunkgroup is a node in no graph, and is the context shown first.
        """
        for c in self.get_contexts():
            if isinstance(c, ChunkBase) and c.has_flag(ChunkFlags.GroupFlags.CONTEXT):
                if getattr(c, "prim_path", None) == path:
                    return c
        return None

    def get_contexts(self) -> tuple[ChunkBase, ...]:
        """Every container in the scene, including the ones get_chunks() leaves out.

        A container owns lofted interface params, and those are the names a tool presents
        to whoever drives it -- so anything resolving a param by owner rather than by
        execution order has to see all of them.

        get_chunks() answers a different question: what is a node in some graph. The
        outermost container is a node in nothing (it has no parent graph to be one in),
        and a plain module-less context never was one either. Both still hold interface
        params, which is the gap this fills.

        Stated as "every container" rather than "every CONTEXT chunk including plain tabs",
        because a plain tab is the legacy shape: a new scene's default container is a real
        chunkgroup under the /chunks scope.

        Returns:
            Every container chunk.
        """
        # Reused until something is added or removed anywhere, as get_chunks is.
        key = (NameSyncedContainer.generation, id(self.chunks))
        cached = getattr(self, "_contexts_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        seen: set = set()
        res: list = []
        stack: list = list(self.chunks.get_my_params())
        while stack:
            i = stack.pop()
            if not isinstance(i, ChunkBase) or i in seen:
                continue
            seen.add(i)
            if i.has_flag(ChunkFlags.GroupFlags.CONTEXT):
                res.append(i)
            stack.extend(i.get_my_params())
        res = tuple(res)
        object.__setattr__(self, "_contexts_cache", (key, res))
        return res

    def get_chunks(self) -> tuple[ChunkBase, ...]:
        """Every chunk that is a node in some graph, nested chunkgroups included.

        The scene's outermost container is the one context that is not a node in any graph: a
        chunkgroup is a node in its PARENT's graph, and this one has no parent graph to be a
        node in. It is left out by identity, not depth: add_chunk puts EVERY context straight
        into self.chunks, so a user-created chunkgroup sits at the same container depth as the
        root and a depth test would hide all of them.

        Returns:
            The chunks.
        """
        root = self.peek_root_context()
        # Reused until a chunk is added or removed anywhere: the stage sync asks on every USD
        # notice, often several times, and a fresh walk each time made building or opening a
        # network cost the square of its size.
        key = (NameSyncedContainer.generation, id(self.chunks), id(root))
        cached = getattr(self, "_chunks_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        seen: set = set()
        res: list = []
        stack: list = list(self.chunks.get_my_params())
        while stack:
            i = stack.pop()
            if not isinstance(i, ChunkBase) or i in seen:
                continue
            seen.add(i)
            cfg = i.get_config()
            is_group_chunk = i.has_flag(ChunkFlags.GroupFlags.CONTEXT) and cfg and cfg.module
            # A plain tab context is skipped for the same reason at any depth: it predates
            # the chunkgroup type and was never a node either.
            if i.has_flag(ChunkFlags.GroupFlags.CONTEXT) and (not is_group_chunk or i is root):
                # Don't include it, but visit its children.
                stack.extend(i.get_my_params())
            else:
                res.append(i)
                if is_group_chunk:
                    # A nested ChunkGroup is a node in this graph AND a container: include
                    # it and recurse so its sub-chunks stay reachable.
                    stack.extend(i.get_my_params())
        res = tuple(res)
        # Past the attribute hooks: a cache is not scene state, and must not send notices.
        object.__setattr__(self, "_chunks_cache", (key, res))
        return res

    def chunks_in_order(self) -> list[ChunkBase]:
        """Every chunk get_chunks() lists, in the order it was made, a group before its insides.

        get_chunks() is a walk the engine depends on, and it lists the newest chunk first: a
        script laying nodes out in a row from it got the row backwards.

        Returns:
            The chunks.
        """
        members = set(map(id, self.get_chunks()))
        order: list[ChunkBase] = []
        seen: set[int] = set()

        def walk(container) -> None:
            for item in container.get_my_params():
                if not isinstance(item, ChunkBase) or id(item) in seen:
                    continue
                seen.add(id(item))
                if id(item) in members:
                    order.append(item)
                walk(item)

        walk(self.chunks)
        return order

    def surely_holds(self, c: ChunkBase) -> bool:
        """Whether c is one of get_chunks(), told from c's owners instead of a walk.

        True only when it is certain: c is a plain chunk, and every chunk between it and the
        scene is a context, each of which get_chunks() walks into. False means "ask
        get_chunks()", not "no": a chunkgroup, or an owner of a kind this does not follow.
        For the stage sync, whose lookups ask about one chunk per USD notice, and which
        otherwise walked the whole scene after every chunk added.
        """
        if not isinstance(c, ChunkBase) or c.has_flag(ChunkFlags.GroupFlags.CONTEXT):
            return False
        owner = c.get_owner()
        while owner is not None:
            if owner is self.chunks:
                return True
            if isinstance(owner, ChunkBase) and not owner.has_flag(ChunkFlags.GroupFlags.CONTEXT):
                return False
            owner = owner.get_owner()
        return False

    def clear_chunk_selection(self):
        """Clear the chunk selection."""
        for i in self.get_selected_chunks():
            i.set_selected(False)

    def get_selected_chunks(self) -> tuple[ChunkBase, ...]:
        """Get the currently selected chunks.

        Returns:
            tuple[ChunkBase, ...]: The selected chunks
        """
        return tuple(self._selected_chunks)

    def set_selected_chunks(self, selection: Sequence[ChunkBase]):
        """Replace the current chunk selection.

        Args:
            selection (Sequence[ChunkBase]): The new selection to set
        """
        old_selection = self.get_selected_chunks()
        for c in old_selection:
            if c not in selection:
                c.set_selected(False)

        for c in selection:
            if c not in old_selection:
                c.set_selected(True)

    def is_modified(self) -> bool:
        """Return whether the scene has been modified since it was created.

        Returns:
            bool: True if the scene has been modified, False otherwise
        """
        return self._modified

    def data_changed(self, notice: chunk_notice.ChunkNotice | None = None) -> chunk_notice.ChunkNotice | None:
        """Track chunk selection from STATE_CHANGED notices, and mark the scene modified.

        A change to a chunk's SELECTED bit only updates the selection; it does not count as a
        modification.

        Args:
            notice: The notice being handled.

        Returns:
            The notice to propagate.
        """
        if (
            notice
            and chunk_notice.is_notice_type(notice, chunk_notice.ChunkNoticeAlias.STATE_CHANGED)
            and isinstance(notice.data.get_owner(), ChunkBase)
        ):
            # Toggle the selected chunk in self._selected_chunks
            old_state = ChunkFlags.State(notice.data.old_value)
            new_state = ChunkFlags.State(notice.data.value)
            added = new_state ^ (new_state & old_state)
            removed = old_state ^ (new_state & old_state)
            if ChunkFlags.State.SELECTED in (added | removed):
                self._selected_chunks ^= set((notice.data.get_owner(),))
                # Return early to skip changing self._modified
                return super().data_changed(notice)

        self._modified = True
        return super().data_changed(notice)

    def send_self(
        self, alias: chunk_notice.ChunkNoticeAlias | None = None, data: Any = None
    ) -> chunk_notice.ChunkNotice | None:
        """Send a notice from the scene, marking it modified.

        Args:
            alias: The notice alias to send.
            data: The notice data.

        Returns:
            The notice that was sent.
        """
        self._modified = True
        return super().send_self(alias, data)

    @abstractmethod
    def should_install_package(self, package_name: str) -> bool:
        """Whether a chunk's pip requirement may be installed automatically.

        When a module's config requires external pip packages, the ChunkDependencyManager can
        install them into the chunk package directory, but the user must be able to opt out.
        This is called before each install; a host asks the user or applies its own policy.

        Args:
            package_name (str): The name of the package to install

        Returns:
            bool: True if the package may be installed
        """
        return False

    def should_install_packages(self, packages: Sequence[str], chunk_name: str) -> bool:
        """Whether a chunk's missing pip requirements may be installed, asked once for all of them.

        The ChunkDependencyManager calls this when a chunk being loaded needs packages that
        are not installed. A host with someone to ask asks them -- "OK to install requests
        for chunk AMDMaterialXLibrary?" -- and returns their answer; a host without one
        returns False, and the missing packages are named in a warning instead.

        Defaults to asking should_install_package about each one, so hosts that override
        only that keep working.

        Args:
            packages: The requirement strings to install, e.g. "requests>=2,<3".
            chunk_name: The chunk module that needs them.

        Returns:
            bool: True to install all of them.
        """
        return all(self.should_install_package(p) for p in packages)

    def install_later(self, packages: Sequence[str], chunk_name: str) -> bool:
        """Whether the host takes over an install the user agreed to ahead of time.

        With USD_CHUNK_AUTO_INSTALL on, the ChunkDependencyManager installs a loading
        chunk's missing packages without asking. By default it runs pip right there, while
        the chunk loads, and the host waits. A host that can install in the background and
        cook the chunk again afterwards returns True and starts that instead; the chunk then
        loads without the packages for now.

        Args:
            packages: The requirement strings to install, e.g. "scipy>=1.11,<2".
            chunk_name: The chunk module that needs them.

        Returns:
            bool: True if the host installs them later; False to install them now.
        """
        return False

    def run_install(self, packages: Sequence[str], chunk_name: str, run: Callable) -> Any:
        """Run a pip install the user has agreed to, showing whatever progress the host can.

        `run(on_line)` does the install and returns its result, calling `on_line` with each
        line pip prints. It touches nothing but the subprocess, so a host may call it on a
        worker thread and keep its UI alive -- but must return its result, from this call,
        once it is done. The default just runs it.

        Args:
            packages: The requirement strings being installed.
            chunk_name: The chunk that needs them.
            run: The install; returns what this method must return.

        Returns:
            Whatever `run` returned.
        """
        return run(None)

    @abstractmethod
    def get_stage(self) -> Usd.Stage | None:
        """Get the current scene stage. Implemented by a host.

        Returns:
            Usd.Stage | None: The stage if available
        """
        return None

    @abstractmethod
    def get_selected_prims(self) -> Sequence[Usd.Prim]:
        """Get the selected prims in the scene. Implemented by a host.

        Returns:
            Sequence[Usd.Prim]: Selected prims
        """
        return []

    @abstractmethod
    def get_selected_property(self) -> Usd.Property | None:
        """Get the selected property in the scene. Implemented by a host.

        Returns:
            Usd.Property | None: Selected property
        """
        return None

    def call_later(self, fn: Callable[[], Any], delay: float = 0.0) -> Callable[[], None]:
        """Run `fn` on the scene's thread after `delay` seconds; returns a function that cancels it.

        The scene's thread is the one that made it: the main one, but for a server that keeps
        its scene on a worker. The one way module code gets back to it, the only thread that
        may touch USD or the host's UI: a download finishing on a worker thread hands its
        result over with this, and a debounce cancels the last call and makes a new one.
        Safe to call from any thread.

        A host with an event loop overrides this (usdview with a QTimer, Blender with
        bpy.app.timers). Here, with no loop to wait in -- `usdchunks run`, a script -- `fn`
        runs now on the scene's thread, and `delay` is ignored: nothing would ever wake up to
        run it later. From any other thread it is queued for the scene's thread instead
        (run_pending), never run where it was called: a download finishing on a pool thread
        that set a param from there cooked USD off the main thread and crashed.
        """
        home = getattr(self, "_home_thread", None)
        if home is None or not home.is_alive():
            home = threading.main_thread()
        if threading.current_thread() is not home:
            waiting = (home, fn)
            with _pending_lock:
                _pending_calls.append(waiting)

            def cancel() -> None:
                with _pending_lock:
                    if waiting in _pending_calls:
                        _pending_calls.remove(waiting)
            return cancel
        run_pending()
        fn()
        return _no_op

    def user_layers(self, stage: Usd.Stage) -> list[tuple[str, Sdf.Layer]]:
        """The layers a user picks or exports on stage, by name, strongest first.

        What Export USD lists and Edit Target offers. Here every layer in the stack, the
        session layer's included. A host whose stack holds layers of its own overrides it
        (Houdini lists only the layers a Layer chunk named, and files).

        Args:
            stage: The stage.

        Returns:
            (name, layer) pairs.
        """
        return [(layer.GetDisplayName() or layer.identifier, layer)
                for layer in stage.GetLayerStack(includeSessionLayers=True)]

    def export_layer(self, layer: Sdf.Layer) -> Sdf.Layer:
        """The layer to write to a file for layer: here layer itself.

        A host that keeps bookkeeping of its own in its layers returns a copy without it
        (Houdini's HoudiniLayerInfo prim).

        Args:
            layer: The layer about to be written.

        Returns:
            The layer to write.
        """
        return layer

    def get_host(self) -> tuple[str, str]:
        """(name, version) of the application this scene lives in, e.g. ("blender", "5.1.0").

        What a module's `hosts` config is matched against (ChunkModule.should_load_for_host).
        Lower-case name; ("", "") for no particular host, which loads only modules that
        name none.
        """
        return "", ""

    @abstractmethod
    def get_active_camera(self) -> Gf.Camera | None:
        """Return the current viewport camera as a Gf.Camera, or None if unsupported."""
        return None

    @abstractmethod
    def get_viewport_renderer(self) -> str:
        """Hydra plugin id the viewport is drawing with, or "" when there is no viewport.

        Used to decide which renderer's settings are worth sending: a delegate ignores a
        namespace it does not own, so sending it another renderer's is only wasted work.

        Returns:
            The plugin id.
        """
        return ""

    @abstractmethod
    def set_viewport_renderer_settings(self, settings: Mapping[str, Any]) -> None:
        """Send renderer settings straight to the viewport's render delegate.

        Deliberately not scene description. Most delegates -- Cycles and RPR among them
        -- never read a UsdRenderSettings prim, and take settings only through this
        call, so a chunk that authors a prim and stops has no effect on what they draw.
        Authoring stays the portable record; this is what makes the viewport agree with
        it.

        Every value is sent, so the caller is the one that must avoid re-sending what has
        not changed: a delegate generally restarts its render on each setting it is
        handed, whether or not the value is new.

        Args:
            settings (Mapping[str, Any]): Setting key to value, keys spelled the way the
                delegate declares them rather than as USD attribute names -- the two
                differ for a renderer whose keys are not valid USD identifiers.
        """

    @abstractmethod
    def get_current_frame(self) -> float:
        """Get the current frame. Implemented by a host.

        Returns:
            float: The current frame
        """
        raise NotImplementedError

    @abstractmethod
    def get_end_frame(self) -> float:
        """Get the end frame of the playback range. Implemented by a host.

        Returns:
            float: The end frame
        """
        raise NotImplementedError

    @abstractmethod
    def get_start_frame(self) -> float:
        """Get the start frame of the playback range. Implemented by a host.

        Returns:
            float: The start frame
        """
        raise NotImplementedError

    @abstractmethod
    def set_current_frame(self, frame: float):
        """Set the current frame. Implemented by a host.

        Args:
            frame (float): The frame to set
        """
        raise NotImplementedError

    @abstractmethod
    def set_end_frame(self, frame: float):
        """Set the end frame of the playback range. Implemented by a host.

        Args:
            frame (float): The frame to set
        """
        raise NotImplementedError

    @abstractmethod
    def set_start_frame(self, frame: float):
        """Set the start frame of the playback range. Implemented by a host.

        Args:
            frame (float): The frame to set
        """
        raise NotImplementedError

    def set_viewport_camera(self, prim: UsdGeom.Camera) -> None:
        """Set the viewport to look through the given camera prim."""
        pass

    def look_at(self, point: Gf.Vec3d) -> None:
        """Turn the viewport camera in place to face the world-space `point`."""
        pass

    def look_at_selection(self) -> bool:
        """Turn the viewport camera to face the selected prims. False if none is measurable."""
        stage = self.get_stage()
        point = chunk_utils.focus_point_of(stage, self.get_selected_prims()) if stage else None
        if point is None:
            return False
        self.look_at(point)
        return True

    def release_viewport_camera(self) -> None:
        """The prim handed to set_viewport_camera no longer claims the viewport.

        Called when a camera chunk's freecam lock comes off. A host that swapped state to
        show the prim (usdview keeps the user's free-camera lens across it) undoes that here;
        the default is nothing, matching set_viewport_camera.
        """
        pass

    # -- Gizmo capability -----------------------------------------------------------------
    #
    # Reserved shape only: nothing in v1 calls these. Activation is declarative -- a gizmo's
    # `editmode` says onPrimSelection, the host already knows its own viewport selection, and
    # the layer stack does the rest, so no push from us is needed. They exist for the case
    # `editmode = onChunkSelection` describes, where node-graph selection should drive
    # viewport handles and the host has no way to know which chunk is selected.
    #
    # Non-abstract with safe defaults, exactly like get_active_camera / set_viewport_camera
    # above: usdview implements those, Kraken does not, and both work.

    def supports_gizmos(self) -> bool:
        """Whether this host can display chunk gizmos at all."""
        return False

    def show_gizmos(self, chunk: ChunkBase, gizmos: list) -> None:
        """Ask the host to display these gizmos. See chunk_gizmo.resolve_gizmos."""
        pass

    def hide_gizmos(self, chunk: ChunkBase) -> None:
        """Ask the host to stop displaying this chunk's gizmos."""
        pass

    def primSelectionChangedCallback(self, *args, **kwargs):
        """Send PRIM_SELECTION_CHANGED with the host's selected prims."""
        chunk_notice.send_notice(
            chunk_notice.ChunkNoticeAlias.PRIM_SELECTION_CHANGED, sender=self, data=self.get_selected_prims()
        )

    def propSelectionChangedCallback(self, *args, **kwargs):
        """Send PROP_SELECTION_CHANGED with the host's selected property."""
        chunk_notice.send_notice(
            chunk_notice.ChunkNoticeAlias.PROP_SELECTION_CHANGED, sender=self, data=self.get_selected_property()
        )

    def activeCameraChangedCallback(self, *args, **kwargs):
        """Send CAMERA_CHANGED with the host's active camera."""
        chunk_notice.send_notice(
            chunk_notice.ChunkNoticeAlias.CAMERA_CHANGED, sender=self, data=self.get_active_camera()
        )

    def viewportRendererSettingsChangedCallback(self, renderer_id: str, settings: Mapping[str, Any]):
        """Send VIEWPORT_RENDERER_SETTINGS_CHANGED: the host's own UI set these settings on the
        viewport's delegate, so a chunk mirroring them (Render Settings) can follow.

        Args:
            renderer_id (str): Hydra plugin id of the viewport's delegate.
            settings (Mapping[str, Any]): Setting key to the value it was set to.
        """
        chunk_notice.send_notice(
            chunk_notice.ChunkNoticeAlias.VIEWPORT_RENDERER_SETTINGS_CHANGED,
            sender=self,
            data=(renderer_id, dict(settings)),
        )

    def get_notice_alias(self) -> chunk_notice.ChunkNoticeAlias:
        """The scene's own notices carry no alias."""
        return chunk_notice.ChunkNoticeAlias.NONE

    # -- Scripting ------------------------------------------------------------------
    # The same calls in any host: a script run headless (usd_chunks.Scene) and a line typed
    # into usdview's interpreter (usd_chunks.current_scene()) build chunks the same way, and
    # in a host with a graph they land in the network it is showing -- the frontend keeps
    # current_context on it.

    def __enter__(self) -> SceneSender:
        """`with scene:` -- a host's scene is borrowed, so leaving the block keeps it."""
        self._script_origin_found = False
        return self

    def __exit__(self, *exc) -> None:
        self._script_origin_found = False

    def _next_node_position(self) -> tuple[float, float] | None:
        """Where the next scripted node goes in an app's graph, or None for the default.

        The first goes at the center of the graph view, the rest in a row to its right.
        Each `with` block starts a new row.
        """
        if not self.is_app:
            return None
        if not self._script_origin_found:
            # Looked up once per block: with no view yet, the whole block keeps the default
            # row rather than jumping to the view once the first node has made one.
            self._script_origin_found = True
            self._script_origin = graph_center_hook() if graph_center_hook else None
            self._script_count = 0
        if self._script_origin is None:
            return None
        x, y = self._script_origin
        self._script_count += 1
        return (x + (self._script_count - 1) * _SCRIPT_NODE_STEP, y)

    def _add_scripted(self, chunk: ChunkBase) -> None:
        """add_chunk, at the position _next_node_position picks."""
        with chunk_stage.creating_at(self._next_node_position()):
            self.add_chunk(chunk)
        if not self.is_app:
            self._to_lay_out.add(chunk)

    def lay_out_scripted(self) -> None:
        """Lay out the nodes a script made, as L does in the graph; the rest stay put.

        Outside an app every new node lands in one row (85 nodes reached x = 29,000). Run
        before anything reads node positions: a backdrop, and writing the network
        (chunk_stage.export_chunks).
        """
        made, self._to_lay_out = list(self._to_lay_out), weakref.WeakSet()
        stage = self.get_stage()
        owners = {path: chunk for chunk in made if (path := chunk_stage.get_chunk_prim_path(chunk))}
        by_graph: dict[str, set[str]] = {}
        for path in owners:
            by_graph.setdefault(str(Sdf.Path(path).GetParentPath()), set()).add(path)
        chunks = {chunk_stage.get_chunk_prim_path(c): c for c in self.get_chunks()} if by_graph else {}
        for root, paths in by_graph.items():
            prims = {str(p.GetPath()): p for p in engine.resolve_graph_nodes(stage, root)}

            def size_of(path):
                # The size the graph saved; else about what it will draw. A fixed 250 x 90
                # stacked branches on top of each other: nodes show their params, 50-900 px.
                chunk = chunks.get(path)
                fallback = engine.estimated_node_size(chunk) if chunk is not None else backdrops.NODE_SIZE
                return engine.node_size(prims[path], fallback)

            # Added to a graph that has nodes already: start to the right of them, which
            # stay where they are.
            kept = [path for path in prims if path not in paths]
            origin = None
            if kept:
                rights = [engine.graph_position(prims[p])[0] + size_of(p)[0] for p in kept]
                tops = [engine.graph_position(prims[p])[1] for p in kept]
                origin = (max(rights) + layout.X_GAP, min(tops))
            placed = engine.layout_graph(
                prims,
                size_of=size_of,
                current_pos=lambda path: engine.graph_position(prims[path]),
                seeds=[p for p in paths if p in prims],
                is_locked=lambda path: path not in paths,
                origin=origin,
            )
            for path, (x, y) in placed.items():
                engine.write_position(prims[path], x, -y, owners.get(path))

    @property
    def create(self) -> Creator:
        """One function per chunk module and per menu variant: `scene.create.cube(...)`."""
        if self._creator is None:
            self._creator = Creator(self)
        return self._creator

    def add(self, chunk_type: str, *inputs: ChunkBase, **kwargs) -> ChunkBase:
        """`scene.create.<chunk_type>(...)` with the type as a string, for types picked at
        runtime."""
        return getattr(self.create, chunk_type)(*inputs, **kwargs)

    def place(
        self,
        new: ChunkBase,
        inputs: Iterable[ChunkBase] = (),
        name: str | None = None,
        **params,
    ) -> ChunkBase:
        """Add a created chunk to the scene, wire it and set its params.

        Args:
            new: The chunk, fresh from its module or a menu entry.
            inputs: The chunks wired into its input port -- the exec edge, so it runs
                after them. None given, the innermost `with` chunk, if there is one. Into
                a Merge the last one wins: it takes slot 0, the strongest.
            name: The node's name; the module's own when omitted.
            **params: See `set`.
        """
        # Plain values before the add, so the chunk's first cook -- the one add_chunk
        # triggers -- already sees them, rather than cooking the defaults and then once more
        # per param. Values only, no cook, under the same guard MenuEntry.create sets for
        # its presets. A wire waits until after: connecting a param authors on the chunk's
        # prim, which does not exist until the chunk is in the scene.
        values = {k: v for k, v in params.items() if not isinstance(v, ChunkParamBase)}
        wires = {k: v for k, v in params.items() if isinstance(v, ChunkParamBase)}
        # None is no input: `scene.create.cube(None, ...)` starts a chain as leaving the input out does,
        # so a helper can pass its `last` along before there is one.
        inputs = [i for i in inputs if i is not None]
        if not inputs and self._upstream and self._upstream[-1] is not None:
            inputs = [self._upstream[-1]]
        # Its first cook runs before it is wired, and finds above it nothing it reads: that
        # is not worth a "blocked" or "isn't wired above" warning when the wire is coming in
        # a moment. They are held back until it is wired (chunk_cook, skip_cook); a cook
        # that is still blocked then says so. A benchmark agent took the warnings for a real
        # fault in a correctly wired chain and rebuilt it again and again.
        new._wiring_pending = bool(inputs)
        # A param the chunk only builds once it is in the scene (Light's) waits until then.
        early = {k: v for k, v in values.items() if _scripted_param(new, k, grow=True) is not None}
        prev = getattr(new, "_executing", False)
        new._executing = True
        try:
            # Under the guard too: renaming a chunk is a change like any other, and made
            # first it cooked the chunk once on its defaults (a Preview Surface authored
            # /materials/surface before its own Material Path was set).
            if name:
                new.name = name
            self._assign(new, early)
        finally:
            new._executing = prev
        self._add_scripted(new)
        # A menu that gets its choices only once the chunk is in the scene (Edit Target's
        # layer list) drops a value set before that, so set any value that did not stick.
        #
        # Compared within float precision: joining the scene round-trips values through
        # USD's 32-bit floats, so 0.16 comes back 0.1599999964. Compared exactly, every float
        # param "did not stick", was set again, and cooked the chunk once more each -- five
        # extra cooks of a 45k-instance Scatter Points, a minute of a 70-second create.
        late = {
            k: v for k, v in values.items()
            if k not in early or (
                not _is_rows(param := _scripted_param(new, k)) and not chunk_utils.values_match(param.value, v)
            )
        }
        if chunk_cook.is_batching() and not chunk_cook.is_deferring():
            # Inside a change_block: nothing else cooks, but each new chunk does once, now,
            # before it is wired (as the cook add_chunk starts outside a block): one that
            # builds params in its cook (Light's schema inputs) has them for the script to set,
            # and a Layer chunk's layer is there for an Edit Target made after it to pick.
            # The solves its making queued run before it, or they mark it again at the
            # block's end; the ones its cook queued (a Transform setting its sliders' ranges)
            # run after, before it is wired, or they reach the chunk above it through the wire.
            chunk_cook.solve_batched()
            if not (inputs and _waits_for_wiring(new)):
                new._cook()
            chunk_cook.solve_batched()
        self._assign(new, late)
        if chunk_stage.is_merge_chunk(new):
            # The last one in wins, as a node chained after the rest would and as a branch
            # joined at a Merge's empty slot in the graph does: merge(a, b) wires b into
            # slot 0, the strongest. A Switch keeps argument order; its slots are indices.
            inputs.reverse()
        for i in inputs:
            new.add_dependency(i)
        new._wiring_pending = False
        self._assign(new, wires)
        # And after the solves its wiring queued: left to the block's end, they marked the
        # chunk above it again, and that cooked twice.
        chunk_cook.solve_batched()
        # Its first cook ran before it was wired, and saw nothing above it -- a Prim chunk
        # kept a name the chunk above it had taken. Made with its inputs, it cooks again with
        # them. A block cooks it at its end; elsewhere, now.
        if inputs and not chunk_cook.is_deferring():
            chunk_cook.dispatch(new, new.get_dag_node(), [], None)
        if not chunk_cook.is_batching():
            chunk_cook.flush()
        self._last_placed = weakref.ref(new)
        self._recook_active_view(new)
        _warn_hidden(new, params)
        return new

    def set(self, target: ChunkBase, /, **params) -> None:
        """Set a chunk's params by name.

        A plain value is assigned. A param (`other.get_param("prim_path")`) connects this
        one to it, so it follows that value from then on and the wire is saved with the
        network.

        A list param takes a Python list, one item per row, and then has exactly those
        rows: `prototypes=[{"proto_path": "/rock", "weight": 2.0}, {"proto_path": "/bush"}]`.
        A row's params left out of its dict go back to their defaults. Where a row holds one
        param, an item can be its value: `imports=["a.usda", "b.usda"]`.

        One param of one row, leaving the others as they are, is named `list.row.param` --
        `**{"prototypes.1.weight": 3.0}`. A list with fewer rows grows to hold the row named.
        Either way rows are set before the chunk's first cook rather than after it.

        In a lazy Scene, a param the chunk has not built yet -- one it builds in its cook, as
        Light does its schema inputs -- takes the value when that cook builds it, the way a
        loaded network's stored value does; a name its cook does not build raises there.

        A param the chunk's other settings hide (a tube's `radius` on a Mesh set to sphere)
        is still set, with a warning, since the chunk will not use it.

        Several params cook once, together, not once each: `set(birches, max_count=90,
        scale_max=1.6)` cooked a scatter twice, the first time with only half of the edit.

        The chunk is positional only, so a param named `target` (Emit's, Attach's) is set
        like any other.
        """
        # A batch only when it saves something; one param solves as it always did. A list's rows
        # are many: set one value at a time, each cooked the half-written list (90 Edit Mesh steps
        # took minutes).
        many = len(params) > 1 or any(isinstance(v, (list, tuple)) for v in params.values())
        batch = chunk_cook.batched_solve() if many else contextlib.nullcontext()
        with batch:
            self._assign(target, params)
        _warn_hidden(target, params)

    def _assign(self, target: ChunkBase, params: Mapping[str, Any]) -> None:
        """Set params by name, as `set` does, without the hidden-param warning."""
        for name, value in params.items():
            param = _scripted_param(target, name, grow=True)
            if param is None and chunk_cook.is_cook_stale(target):
                if chunk_cook.is_deferring():
                    _await_param(target, name, value)
                    continue
                # Not cooked yet: a chunk made outside the active view's chain is blocked, so
                # a param its cook builds (a Light's intensity) was not there to set, though
                # it is for the same chunk made on the view's chain. Cooked once here, as
                # scene.cook(target) does, it builds them.
                self.cook(target)
                param = _scripted_param(target, name, grow=True)
            if param is None:
                raise KeyError(_no_param(target, repr(name)))
            if _is_rows(param) and not isinstance(value, ChunkParamBase):
                _set_rows(target, name, param, value)
            elif isinstance(value, ChunkParamBase):
                param.connect_value(value)
            else:
                param.value = value

    def _rank_after_block(self) -> None:
        """What the next chunk made would do, once a change_block has ended and cooked.

        Rank the layers through the active View, or by wiring when there is none. An Edit
        Target that cooked in the block's flush re-homed the chunks below it at a provisional
        place, and a group behind it lost to its input.
        """
        last = self._last_placed() if getattr(self, "_last_placed", None) else None
        if last is not None:
            self._recook_active_view(last)

    def cook(self, chunk: ChunkBase | None = None) -> ChunkBase | None:
        """Cook `chunk` now, and what is pending above it, so its result can be read.

        In a lazy Scene (Scene(lazy=True)) making a chunk and setting a value only mark what
        they reach; this is how a script reads a result mid-block -- an OUTPUT param, or the
        prims a chunk wrote, which the framework cannot see a script read. The rest stays
        marked for the block's end. Elsewhere a change has already cooked what it reaches.

        `chunk` itself always cooks, as chunk.execute() would, even when nothing marked it:
        a script may have changed what its cook reads without the framework seeing it (a
        Scatter Brush's painted field, set as a Python attribute). What is below it is marked
        in a lazy Scene and cooks with it elsewhere, as after any change.

        Args:
            chunk: The chunk to read. None cooks everything pending.

        Returns:
            chunk, so a read can follow: `scene.cook(pines).get_param("count").value`.
        """
        if chunk is None:
            chunk_cook.pull_all()
        else:
            chunk.execute()
            chunk_cook.pull(chunk)
        return chunk

    def execute(self) -> None:
        """Run every chunk, upstream first: chunk.execute() for the whole scene.

        Making a chunk and setting a value already run what they affect, so this is rarely
        needed. Every chunk cooks once, in the same flush as any other cook
        (chunk_cook.cook_all); one outside the active view stays stale until a view shows it.
        """
        chunk_cook.cook_all(self.get_chunks())

    # save, export and commit live here rather than on the script's Scene, so they work on
    # usdview's scene too (Scene.current()).

    def save(self, path: str | None = None, *, relative_paths: bool | None = None) -> None:
        """Write the network itself -- Chunk prims and wires -- so it reopens as a graph.

        Only the network is written, with the root layer's sublayers: prims the stage's
        root layer holds that no chunk made (a camera already in a shot the scene was
        opened on) are not. Writing over that root layer would delete them, so that
        refuses; writing elsewhere warns, naming them.

        The files chunks read are saved as USD search paths from path's folder where they
        sit under it (relative_paths; None: as Stage Settings' Relative File Paths say, on
        if the network has none), and a relative path is re-anchored when saving elsewhere.

        Args:
            path: The file to write; the one given to Scene.new(path=...) when omitted.
            relative_paths: Override the network's own setting for this save.

        Raises:
            ValueError: If path is the root layer's own file and it holds such prims, or
                if no path is given and the scene has none.
        """
        if path is None:
            path = getattr(self, "_network_path", None)
            if path is None:
                raise ValueError("save() needs a path: this scene was not made with Scene.new(path=...).")
        root = self.get_stage().GetRootLayer()
        chunks_root = Sdf.Path(chunk_naming.CHUNKS_ROOT)
        left_out = [str(spec.path) for spec in root.rootPrims if spec.path != chunks_root]
        if left_out:
            names = ", ".join(left_out)
            if root.realPath and Path(path).resolve() == Path(root.realPath).resolve():
                raise ValueError(
                    f"Saving the network over {path} would delete what it holds besides the "
                    f"network ({names}). Save the network to its own file."
                )
            logger.warning(
                "The network saved to %s leaves out what %s holds besides it (%s).",
                path, root.identifier, names,
            )
        # A value waiting for its param is stored once the chunk's cook builds it; that
        # cook needs nothing above it, which in a lazy Scene is still uncooked.
        for chunk in list(_awaited):
            chunk_cook.cook_alone(chunk)
        for chunk, waiting in _awaited.items():
            logger.warning("%s could not cook to build %s, so the network saved to %s leaves them out.",
                           chunk.name, ", ".join(waiting), path)
        chunk_stage.export_chunks(self, path, relative_paths=relative_paths)

    def export(self, path: str) -> None:
        """Write the result as plain USD, with the Chunk prims stripped out. A chunk with keyed
        params, or below one, is written at every frame of the stage's frame range (key_bake)."""
        # Everything cooked first: a chunk still waiting to cook, cooked inside the sampling,
        # would cook at the current frame and drop the frames sampled into its layer.
        chunk_cook.pull_all()
        with key_bake.frame_range(self):
            chunk_stage.flatten_without_chunks(self.get_stage()).Export(path)

    def commit(self) -> None:
        """Run every chunk's commit hook -- the ones that write files, like Export USD. A chunk
        with keyed params, or below one, is written at every frame of the stage's frame range
        (key_bake)."""
        chunk_cook.pull_all()  # first, as in export
        with key_bake.frame_range(self):
            stage = self.get_stage()
            chunk_scheduler.commit_all(
                self.get_chunks(),
                order=lambda cs: chunk_stage.commit_order_from_stage(cs, stage),
            )

    def set_view(self, target: ChunkBase, view: int | None = None) -> ChunkBase | None:
        """Show `target` in a View, make that View active, and cook what it reaches.

        The same as Set View in the graph's right-click menu: the View's old input is
        replaced, and nothing else is rewired. Views are numbered 2 and 3, as in the graph
        (1 is the Output, see set_output).

        Args:
            target: The chunk to view, usually the last one in a chain.
            view: The View to use, 2 or 3; made if the graph does not have it yet. None
                takes a View already showing target, else the first one the graph does
                not have yet, else the active one.

        Returns:
            The View chunk, or None if no View could be made.

        Raises:
            ValueError: If view is not one of the View numbers.
        """
        stage = self.get_stage()
        target_path = chunk_stage.get_chunk_prim_path(target)
        context_path, context, active, _ = self._active_view_of(target)
        if view is not None:
            slot = next((s for s in engine.VIEW_SLOTS if engine.view_number(s) == view), None)
            if slot is None:
                numbers = ", ".join(str(engine.view_number(s)) for s in engine.VIEW_SLOTS)
                raise ValueError(f"view must be one of {numbers}, not {view!r}")
        else:
            slot = (engine.existing_view_slot_for(stage, target_path)
                    or engine.free_view_slot(stage, context_path)
                    or active or engine.VIEW_SLOTS[0])
        holder = chunk_stage.find_view_chunk_for_slot(slot, stage, self, context)
        if holder is None:
            if engine.create_view_for(stage, self, target_path, slot) is None:
                return None
            holder = chunk_stage.find_view_chunk_for_slot(slot, stage, self, context)
            if holder is None:
                return None
        else:
            chunk_stage.connect_exec(stage, self, target_path, chunk_stage.get_chunk_prim_path(holder))
        engine.write_active_slot(stage, context_path, slot)
        chunk_stage.recook_for_view(stage, self, context, holder)
        return holder

    def set_output(self, target: ChunkBase) -> ChunkBase | None:
        """End `target`'s graph at it: wire the graph's Output from it, and cook to the Output.

        The same as Set Output in the graph's right-click menu. A graph with no Output gets
        one. No View stays active, so the graph cooks to its Output: what `usdchunks run`
        cooks and what a ChunkGroup delivers.

        Args:
            target: The chunk that ends the graph, usually the last one in a chain.

        Returns:
            The Output chunk, or None if target is a View or an Output.
        """
        stage = self.get_stage()
        context_path, context, _, _ = self._active_view_of(target)
        output_path = engine.set_output_for(stage, self, context, chunk_stage.get_chunk_prim_path(target))
        if output_path is None:
            return None
        engine.write_active_slot(stage, context_path, 0)
        chunk_stage.recook_for_view(stage, self, context, None)
        output = next((c for c in self.get_chunks() if chunk_stage.get_chunk_prim_path(c) == output_path), None)
        if output is not None and target in self._to_lay_out:
            # Placed beside the target where it stands now, before lay_out_scripted moves
            # the target. Left there, the Output stayed at the far left and the layout
            # lined the chain up to the right of it.
            self._to_lay_out.add(output)
        return output

    def connect(self, upstream: ChunkBase, downstream: ChunkBase, slot: int | None = None) -> None:
        """Wire upstream into downstream's input port, for chunks that already exist.

        The same as dropping a wire on the port in the graph. Into a Merge the new branch
        takes slot 0, the strongest, so the last one wired wins, as with
        `scene.create.merge(a, b)`. `chunk.add_dependency` puts it in the weakest slot instead.

        Args:
            upstream: The chunk that runs first.
            downstream: The chunk that gets the wire.
            slot: Merge only. The slot the branch takes: 0 is the strongest,
                `len(scene.get_inputs(merge))` the weakest. The branches from that slot on
                move down one.

        Raises:
            ValueError: slot is given for a chunk that is not a Merge or is out of range, or
                the Merge can't take the branch (it already feeds the Merge, or a loop).
        """
        if not chunk_stage.is_merge_chunk(downstream):
            if slot is not None:
                raise ValueError(f"{downstream.name} is not a Merge: only a Merge takes a slot")
            downstream.add_dependency(upstream)
            self._recook_after_wiring(downstream)
            return
        count = len(self.get_inputs(downstream))
        at = 0 if slot is None else slot
        if not 0 <= at <= count:
            raise ValueError(f"slot must be from 0 (strongest) to {count} (weakest), not {slot}")
        stage = self.get_stage()
        merge = str(chunk_stage.get_chunk_prim_path(downstream))
        branch = str(chunk_stage.get_chunk_prim_path(upstream))
        change, error = engine.join_merge(stage, self, merge, [branch], at)
        if change is None:
            raise ValueError(f"cannot wire {upstream.name} into {downstream.name}: {error}")
        # As the graph does after a join: each chunk writes where its new upstream says.
        chunk_stage.reconcile_edit_targets(stage, self)
        self._recook_after_wiring(downstream)

    def _recook_after_wiring(self, target: ChunkBase) -> None:
        """Cook `target`'s graph to its View or Output after a wire, as the graph does.

        That pass also ranks the layers by the new wiring, so a Merge's slot 0 wins. A graph
        with neither keeps what a script makes cooking (a recook there would switch it all off).
        """
        _, context, _, view = self._active_view_of(target)
        if view is None and not engine.context_has_output(self, context):
            self._recook_active_view(target)
            return
        chunk_stage.recook_for_view(self.get_stage(), self, context, view)

    def get_inputs(self, chunk: ChunkBase) -> list[ChunkBase]:
        """The chunks wired into a chunk's input port, in slot order.

        For a Merge that is strongest first: where two branches author the same value, the
        one earlier in the list wins.

        Args:
            chunk: The chunk to read.

        Returns:
            The upstream chunks, slot 0 first.
        """
        stage = self.get_stage()
        prim = stage.GetPrimAtPath(chunk_stage.get_chunk_prim_path(chunk))
        sources = [str(path.GetPrimPath()) for path in chunk_stage.exec_input_connections(prim)]
        chunks = {str(chunk_stage.get_chunk_prim_path(c)): c for c in self.get_chunks()}
        return [chunks[path] for path in sources if path in chunks]

    def trace_prim(self, path) -> chunk_trace.PrimTrace:
        """Which chunks made and changed the prim at path, as the node graph shows it.

        Args:
            path: A prim path in the scene.

        Returns:
            A PrimTrace: `made_by` (the chunk that made it), `changed_by` (chunks that changed
            it, in the order their changes apply), `via` (for a prim inside an asset a chunk
            brought in: the asset's prim and that chunk), and `chunks` (all of them).

        Raises:
            ValueError: No prim at path.
        """
        prim = self.get_stage().GetPrimAtPath(Sdf.Path(str(path)))
        if not prim:
            raise ValueError(f"No prim at {path}.")
        return chunk_trace.trace_prim(prim, chunk_trace.chunks_by_layer(self))

    def get_chunk_stack(self, path) -> list[ChunkBase]:
        """The chunks that made and changed the prim at path, strongest first: what
        Usd.Prim.GetPrimStack() is for specs, for chunks.

        A prim inside an asset a chunk brought in ends with that chunk. Select them in the
        graph with set_selected_chunks(scene.get_chunk_stack(path)).

        Args:
            path: A prim path in the scene.

        Returns:
            The chunks, strongest first; empty when no chunk touched the prim.

        Raises:
            ValueError: No prim at path.
        """
        return list(self.trace_prim(path).stack)

    def get_chunk_prims(self, chunk: ChunkBase, limit: int | None = None) -> list[Sdf.Path]:
        """The prims a chunk made (the outermost one, such as /World/house) or changed.

        Args:
            chunk: The chunk.
            limit: The most to return; all by default.

        Returns:
            The prim paths.
        """
        return chunk_trace.chunk_prims(chunk, self.get_stage(), limit if limit is not None else 1 << 62)[0]

    # -- backdrops and sticky notes (usd_chunks/graph/backdrops.py) -------------------

    def _graph_root(self, chunks: Sequence[ChunkBase] = (), context: ChunkBase | None = None):
        """The graph a backdrop goes in, and the layer to write it to.

        The chunks' own graph and the layer the first one lives in, else `context`'s graph,
        else the one new chunks go in.

        Returns:
            (root prim path, layer).
        """
        stage = self.get_stage()
        if chunks:
            path = chunk_stage.get_chunk_prim_path(chunks[0])
            return str(Sdf.Path(path).GetParentPath()), chunk_utils.get_bookkeeping_layer(stage, chunks[0])
        context = context or self.current_context or self.peek_root_context()
        root = getattr(context, "prim_path", None) if context is not None else None
        layer = chunk_utils.get_bookkeeping_layer(stage, context) if context is not None else None
        return (root or chunk_naming.CHUNKS_ROOT), layer

    def _node_rect(self, chunk: ChunkBase) -> tuple[float, float, float, float]:
        """Where a chunk's node is in the graph, as USD records it (x, y down, w, h)."""
        self.lay_out_scripted()
        prim = self.get_stage().GetPrimAtPath(chunk_stage.get_chunk_prim_path(chunk))
        x, y = engine.graph_position(prim)
        w, h = engine.node_size(prim, backdrops.NODE_SIZE) if prim else backdrops.NODE_SIZE
        return x, y, w, h

    def _backdrop_prim(self, backdrop: Usd.Prim | str) -> Usd.Prim:
        prim = backdrop if isinstance(backdrop, Usd.Prim) else self.get_stage().GetPrimAtPath(str(backdrop))
        if not backdrops.is_backdrop(prim):
            raise ValueError(f"{backdrop!r} is not a backdrop or note")
        return prim

    def add_backdrop(
        self,
        chunks: Sequence[ChunkBase] = (),
        title: str = "",
        color: str | tuple[float, float, float] | None = None,
        rect: tuple[float, float, float, float] | None = None,
        context: ChunkBase | None = None,
    ) -> Usd.Prim | None:
        """Put a backdrop around chunks: what B does in the graph.

        Args:
            chunks: The chunks to frame. Their graph is where it goes.
            title: The text in its title bar.
            color: A colour name ("Blue", see backdrops.PALETTE) or (r, g, b). None: blue.
            rect: (x, y, width, height) in graph coordinates (y down), instead of fitting
                it around `chunks`.
            context: The chunkgroup to put it in when there are no chunks. None: the graph
                new chunks go in.

        Returns:
            The Backdrop prim, or None when the graph has no root yet.

        Raises:
            ValueError: Neither chunks nor rect, or an unknown colour.
        """
        if rect is None:
            if not chunks:
                raise ValueError("add_backdrop needs chunks to frame, or a rect")
            rect = backdrops.fit_around(self._node_rect(c) for c in chunks)
        root, layer = self._graph_root(chunks, context)
        return backdrops.create(
            self.get_stage(), root, rect, text=title,
            color=backdrops.to_color(color) if color else None, layer=layer,
        )

    def add_note(
        self,
        text: str,
        at: ChunkBase | tuple[float, float] | None = None,
        color: str | tuple[float, float, float] | None = None,
        size: tuple[float, float] | None = None,
        context: ChunkBase | None = None,
    ) -> Usd.Prim | None:
        """Add a sticky note: what N does in the graph.

        Args:
            text: What it says.
            at: A chunk to put it just above, or an (x, y) in graph coordinates (y down).
                None: the top-left of the graph.
            color: A colour name or (r, g, b). None: yellow.
            size: (width, height). None: the default note size.
            context: The chunkgroup to put it in when `at` is not a chunk. None: the graph
                new chunks go in.

        Returns:
            The Backdrop prim, or None when the graph has no root yet.
        """
        w, h = size or backdrops.NOTE_SIZE
        chunks = [at] if isinstance(at, ChunkBase) else []
        if chunks:
            x, y, _, _ = self._node_rect(at)
            y -= h + backdrops.FIT_PADDING
        else:
            x, y = at if at is not None else (0.0, 0.0)
        root, layer = self._graph_root(chunks, context)
        return backdrops.create(
            self.get_stage(), root, (x, y, w, h), note=True, text=text,
            color=backdrops.to_color(color) if color else None, layer=layer,
        )

    def get_backdrops(self, context: ChunkBase | None = None, notes: bool = True) -> list[Usd.Prim]:
        """The backdrops (and notes) in a graph.

        Args:
            context: The chunkgroup whose graph to read. None: the graph new chunks go in.
            notes: Include sticky notes.

        Returns:
            Their Backdrop prims. backdrops.read(prim) gives title, colour, rect and kind.
        """
        root, _ = self._graph_root((), context)
        return [p for p in backdrops.list_backdrops(self.get_stage(), root) if notes or not backdrops.is_note(p)]

    def set_backdrop(
        self,
        backdrop: Usd.Prim | str,
        title: str | None = None,
        color: str | tuple[float, float, float] | None = None,
        rect: tuple[float, float, float, float] | None = None,
        around: Sequence[ChunkBase] | None = None,
    ) -> None:
        """Change a backdrop or note. What is not given stays as it is.

        Args:
            backdrop: Its prim, or prim path.
            title: New title (a note's text).
            color: New colour: a name or (r, g, b).
            rect: New (x, y, width, height).
            around: Fit it around these chunks instead of giving a rect.
        """
        prim = self._backdrop_prim(backdrop)
        if title is not None:
            backdrops.set_text(prim, title)
        if color is not None:
            backdrops.set_color(prim, backdrops.to_color(color))
        if around:
            rect = backdrops.fit_around(self._node_rect(c) for c in around)
        if rect is not None:
            backdrops.set_rect(prim, rect)

    def chunks_in_backdrop(self, backdrop: Usd.Prim | str) -> list[ChunkBase]:
        """The chunks a backdrop holds: the ones whose node title bar is in it, by the
        positions USD records. These move with it when it is dragged in the graph."""
        prim = self._backdrop_prim(backdrop)
        box = backdrops.read(prim).rect
        parent = str(prim.GetParent().GetPath())
        found = []
        for chunk in self.get_chunks():
            path = chunk_stage.get_chunk_prim_path(chunk)
            if str(Sdf.Path(path).GetParentPath()) != parent:
                continue
            x, y, w, _ = self._node_rect(chunk)
            if backdrops.node_inside(box, (x, y, w, backdrops.NODE_HEADER)):
                found.append(chunk)
        return found

    def remove_backdrop(self, backdrop: Usd.Prim | str) -> bool:
        """Delete a backdrop or note. The chunks in it stay.

        Returns:
            True if it is gone (False: it comes from a file this scene doesn't write).
        """
        return backdrops.delete(self._backdrop_prim(backdrop))

    def _active_view_of(self, target: ChunkBase):
        """The graph `target` is in, and the View active there.

        Returns:
            (context prim path, context chunk, active slot, View chunk or None).
        """
        stage = self.get_stage()
        context_path = str(Sdf.Path(chunk_stage.get_chunk_prim_path(target)).GetParentPath())
        # The graph a chunk is in is a context, so only contexts are looked through: a map of
        # every chunk, built once per chunk placed, made building a network quadratic.
        context = next(
            (c for c in self.get_contexts() if chunk_stage.get_chunk_prim_path(c) == context_path),
            None,
        )
        slot = engine.read_active_slot(stage, context_path)
        view = chunk_stage.find_view_chunk_for_slot(slot, stage, self, context) if slot else None
        return context_path, context, slot, view

    def _recook_active_view(self, target: ChunkBase) -> None:
        """Cook through the View active in `target`'s graph, as the graph does after a wire.

        A chunk just made outside the View's chain is switched off by this, the same as a
        node made in the graph, so the viewport matches the graph. It is not blocked before
        that: a blocked chunk's fields miss the values the script sets.
        """
        if chunk_cook.after_batch(("rank after block", id(self)), self._rank_after_block):
            # Inside a change_block, once at its end, after its cooks. Sorted per chunk made,
            # ranking every chunk each time, it was over a third of a 300-chunk build.
            return
        _, context, _, view = self._active_view_of(target)
        if view is not None:
            chunk_stage.recook_for_view(self.get_stage(), self, context, view)
        elif (layers := chunk_registry.ChunkLayerManager()).initialized:
            # No View to put the layers in chain order, so each new chunk's layer would keep
            # the place it got when made -- before it was wired -- and an upstream chunk's
            # opinions would win over it. Once per solve: sorting ranks every chunk.
            def sort():
                chunks = self.get_chunks()
                chunk_stage.sort_chunk_layers(layers, chunks)
                # Depth mixes a Merge's branches by length; ranked again, each stays together.
                stage = self.get_stage()
                if any(chunk_stage.is_merge_prim(stage.GetPrimAtPath(chunk_stage.get_chunk_prim_path(c)))
                       for c in chunks):
                    chunk_stage.order_layers_like_the_views(stage, self, layers)
            if not chunk_cook.defer_to_batch_end(("sort_chunk_layers", id(self)), sort):
                sort()

    def enter_chunk(self, target: ChunkBase) -> None:
        """`with target:` -- a chunkgroup takes what is created inside as its children;
        any other chunk runs before it."""
        cfg = target.get_config()
        if cfg and cfg.module == CHUNKGROUP_MODULE:
            scope = self.creating_in(target)
            scope.__enter__()
            # A chunk inside the group runs after nothing outside it: exec wires stay
            # within one context, as the graph draws them.
            self._scopes.append((scope, None))
        else:
            self._scopes.append((None, target))
        self._upstream.append(self._scopes[-1][1])

    def exit_chunk(self, target: ChunkBase) -> None:
        """Leave the `with target:` block."""
        scope, _ = self._scopes.pop()
        self._upstream.pop()
        if scope is not None:
            scope.__exit__(None, None, None)

    # Optional DCC capability with a no-op default so hosts that don't support
    # it still work; usdview overrides it (ctrl+click on a prim path field).
    def select_prims(self, paths) -> bool:
        """Make `paths` the host's prim selection, replacing what was selected.

        The other direction from get_selected_prims().

        Args:
            paths: Prim paths to select.

        Returns:
            False when the host has no selection it can drive, so a caller can leave the click
            to do its normal job.
        """
        return False

    # Optional DCC capability with a no-op default so hosts that don't support
    # it still work; usdview overrides it (used by the RBD solver after baking).
    def refresh_timeline(self, start: float, end: float) -> None:
        """Update the host timeline range."""


def _no_param(target: ChunkBase, names: str) -> str:
    """The message for a param name target doesn't have, listing the names it does.

    A chunk can make params as it cooks (Pose Articulation's one slider per joint), and
    `usdchunks show` can't list those, so the error is where a script finds them.
    """
    have = [p.name for p in target.get_params()
            if isinstance(p, ChunkParamBase) or _is_rows(p)]
    return f"{target.name} has no param {names}; its params are: {', '.join(have)}"


def _scripted_param(target: ChunkBase, name: str, grow: bool = False):
    """The param a script names: a plain name, or `list.row.param` for one row of a list --
    the form a frontend already keys rows by. None when there is no such param or row.

    With grow, a list with fewer rows than that grows to hold it, as a script setting
    `imports.1.sublayer_path` on a new Sublayer means: a list starts with none, and having
    to set `size` first was a step nothing told a script about.
    """
    param = target.get_param(name)
    if param is not None:
        return param
    parts = name.split(".")
    if len(parts) == 3 and parts[1].isdigit():
        rows = target.get_param(parts[0])
        if rows is not None and hasattr(rows, "get_indexed_param"):
            row = int(parts[1])
            # Only for a param the rows hold: a misspelt name still raises, not grows.
            if grow and rows.size <= row and rows.get_param(parts[2]) is not None:
                rows.size = row + 1
            try:
                return rows.get_indexed_param(parts[2], row)
            except (IndexError, KeyError, ValueError):
                return None
    return None


def _is_rows(param) -> bool:
    """True for a list param: one whose rows are reached by index."""
    return hasattr(param, "get_indexed_param") and hasattr(param, "proxy_params")


def _row_params(row) -> list:
    """A row's params: the proxies of the list's own params, in the row's group."""
    return list(row.get_my_params())


def _set_rows(target: ChunkBase, name: str, rows, items) -> None:
    """Give the list param `rows` one row per item of items, and no others.

    An item is a dict of the row's params by name; those left out go back to their
    defaults, so the rows are what the list says whatever they held before. Where a row
    holds a single param, an item can be that param's value.
    """
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Iterable):
        raise TypeError(f"{target.name}'s {name!r} takes a list, one item per row, not {items!r}")
    items = list(items)
    rows.size = len(items)
    for i, item in enumerate(items):
        params = _row_params(rows.proxy_params[i])
        if not isinstance(item, Mapping):
            if len(params) != 1:
                names = ", ".join(p.name for p in params)
                raise TypeError(
                    f"{target.name}'s {name!r} rows hold {names}: give each row as a dict of them"
                )
            item = {params[0].name: item}
        unknown = sorted(set(item) - {p.name for p in params})
        if unknown:
            raise KeyError(f"{target.name} has no param {f'{name}.{i}.{unknown[0]}'!r}")
        for p in params:
            parts = _vector_parts(p)
            if p.name in item:
                value = item[p.name]
                if isinstance(value, ChunkParamBase):
                    p.connect_value(value)
                elif parts and isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
                    # A vector in a row is a group of its components: each takes its part of the value.
                    value = list(value)
                    if len(value) != len(parts):
                        raise ValueError(f"{target.name}'s {name}.{i}.{p.name} takes {len(parts)} values, "
                                         f"not {len(value)}")
                    for part, v in zip(parts, value):
                        part.value = v
                else:
                    p.value = value
            elif parts:
                for part in parts:
                    if getattr(part, "default_value", None) is not None:
                        part.value = part.default_value
            elif getattr(p, "default_value", None) is not None:
                p.value = p.default_value


def _vector_parts(param) -> list:
    """A row's vector param's components (its X, Y, Z), else []: a vector in a list row is a group whose
    own value is None, so a tuple given for it has to go to them."""
    getter = getattr(param, "get_my_params", None)
    return list(getter()) if getter is not None and getattr(param, "value", None) is None else []


def _waits_for_wiring(new: ChunkBase) -> bool:
    """Whether the chunk's module asks to skip its cook before wiring (ChunkConfig.waits_for_wiring)."""
    try:
        config = new.get_config()
    except Exception:
        return False
    return bool(getattr(config, "waits_for_wiring", False))
def _unknown_chunk(name: str, variants: Mapping[str, Any]) -> str:
    """Why scene.create has no `name`: no chunks found at all, or none by that name.

    "Is USD_CHUNK_DIRS set?" was the whole answer even with every chunk found, so a script
    asking for a MaterialX shader in a USD built without MaterialX (pip's usd-core) was sent
    to check a setting that was fine.
    """
    modules = [m.module_name.split(".")[-1] for m in chunk_registry.ChunkRegistry().get_chunk_modules()]
    if not modules:
        return f"No chunk module or variant called {name!r}: no chunks were found -- is USD_CHUNK_DIRS set?"
    text = f"No chunk module or variant called {name!r}."
    if near := difflib.get_close_matches(name, [*modules, *variants], n=3, cutoff=0.75):
        text += f" Close: {', '.join(near)}."
    # Nothing like it: a menu entry made from a shader registry exists only where the
    # registry has it. MaterialX Shader offers one per MaterialX node definition, and pip's
    # usd-core has none.
    elif "mtlx_shader" in modules and not any(
            v is not None and v.module.module_name.split(".")[-1] == "mtlx_shader" for v in variants.values()):
        text += (" If it is a MaterialX shader (standard_surface, ...): this USD has no MaterialX"
                 " node definitions, so there are none to make; use a USD built with MaterialX,"
                 " as usdview's is.")
    return text


def _warn_hidden(target: ChunkBase, names: Iterable[str]) -> None:
    """Warn about the params in `names` that target hides, as its other settings leave
    them unused: a Mesh set to sphere hides the tube's `radius`."""
    hidden = [name for name in names if (param := _scripted_param(target, name)) is not None and _is_hidden(param)]
    if hidden:
        logger.warning(
            "%s does not use %s: its other settings hide it, so the value has no effect.",
            target.name, ", ".join(repr(n) for n in hidden),
        )


def _is_hidden(param: ChunkParamBase) -> bool:
    """True when param, or a group holding it, is hidden."""
    obj = param
    while obj is not None and not isinstance(obj, ChunkBase):
        if hasattr(obj, "has_state") and obj.has_state(ChunkFlags.State.HIDDEN):
            return True
        obj = obj.get_owner()
    return False


# Values a lazy Scene was given for params their chunk builds in its cook, by chunk, until
# that cook builds them (_await_param).
_awaited: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

# The listener that hands them over, made with the first one; kept here, as a notice
# connection holds its function weakly.
_awaited_listener = None


def _await_param(chunk: ChunkBase, name: str, value) -> None:
    """Keep `name = value` for chunk's next cook, which builds the param (Scene.set)."""
    global _awaited_listener
    if _awaited_listener is None:
        _awaited_listener = chunk_notice.NoticeConnection(
            _on_param_added, chunk_notice.ChunkNoticeAlias.PARAM_ADDED, globally=True
        )
        chunk_cook.after_cook(_check_awaited)
    _awaited.setdefault(chunk, {})[name] = value


def _on_param_added(notice, sender) -> None:
    """A param a cook built: set the values waiting for it, as its cook goes on."""
    param = notice.data
    if isinstance(param, ChunkBase) or not hasattr(param, "get_chunk"):
        return
    chunk = param.get_chunk()
    waiting = _awaited.get(chunk) if chunk is not None else None
    if not waiting:
        return
    for name in list(waiting):
        target = _scripted_param(chunk, name)
        if target is None:
            continue
        value = waiting.pop(name)
        if isinstance(value, ChunkParamBase):
            target.connect_value(value)
        else:
            target.value = value


def _check_awaited(chunk: ChunkBase) -> None:
    """After a cook: a value still waiting names a param the chunk does not have."""
    waiting = _awaited.pop(chunk, None)
    if waiting:
        names = ", ".join(repr(n) for n in waiting)
        raise KeyError(_no_param(chunk, names))


def current_scene() -> SceneSender | None:
    """The live scene -- usdview's inside usdview, a script's Scene in a script."""
    registry = chunk_registry.ChunkRegistry()
    return registry.scene if registry.initialized else None


class Creator:
    """`scene.create`: one function per chunk module and per menu variant.

    A module is found by its file name (`transform`, `edit_target`); a variant by its menu
    label in snake_case ("Dome Light" -> `dome_light`). A module name wins over a variant
    label, and a label two variants share is left out rather than guessed at.

    Each function takes its input chunks positionally -- what is wired into its input
    port -- then `name=` for the node's name and params by keyword; see SceneSender.place
    and SceneSender.set.
    """

    def __init__(self, scene: SceneSender):
        self._scene = scene
        self._variants: dict[str, chunk_registry.MenuEntry | None] | None = None

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        entry = self._entry(name)

        def create(*inputs: ChunkBase, name: str | None = None, **params):
            # A module's main() may return helpers alongside its chunk; the first is the one
            # the params are for, the rest go into the scene beside it.
            made = entry.create()
            if not made:
                # The module didn't load (a package this Python lacks): say so, as the Tab menu
                # does, not "not enough values to unpack".
                why = getattr(getattr(entry, "module", None), "load_error", None) or "see the log"
                raise RuntimeError(f"{getattr(entry, 'label', name)} could not load: {why}")
            primary, *extra = made
            placed = self._scene.place(primary, inputs, name, **params)
            for c in extra:
                self._scene._add_scripted(c)
            if extra:
                self._scene._recook_active_view(placed)
            return placed

        create.__name__ = name
        create.__doc__ = entry.tooltip or None
        return create

    def __dir__(self):
        registry = chunk_registry.ChunkRegistry()
        modules = {m.module_name.split(".")[-1] for m in registry.get_chunk_modules()}
        return sorted(modules | {k for k, v in self._variant_entries().items() if v is not None})

    def _entry(self, name: str) -> chunk_registry.MenuEntry:
        if module := chunk_registry.ChunkRegistry().get_chunk_module(name):
            return chunk_registry.MenuEntry(
                module=module, namespace=(name,),
                tooltip=chunk_registry.clean_description(module.config.description),
            )
        variants = self._variant_entries()
        if name not in variants:
            raise AttributeError(_unknown_chunk(name, variants))
        if variants[name] is None:
            raise AttributeError(
                f"{name!r} names more than one variant; create its module and set the "
                f"params that pick it instead"
            )
        return variants[name]

    def _variant_entries(self) -> dict[str, chunk_registry.MenuEntry | None]:
        # Built on first use only: a catalog-driven module can declare hundreds of variants,
        # and a script that only makes modules should not pay for listing them.
        if self._variants is None:
            self._variants = {}
            for entry in chunk_registry.ChunkRegistry().get_menu_entries(sort_result=False):
                if entry.presets is None:
                    continue
                key = chunk_catalog.script_name(entry.label)
                self._variants[key] = None if key in self._variants else entry
        return self._variants
