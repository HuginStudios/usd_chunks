"""Cooked results kept on disk, for chunk modules that declare `cache_cook=True`.

A cook starts from an empty layer and authors its whole result, every time -- which is what
makes a chunk's layer honest, and what makes an expensive chunk expensive on every open. A
STEP tessellation, a URDF's meshes, a decimation of a four-million-triangle mesh: the same
inputs give the same layer, so the second time there is nothing to compute, only to read.

A module opts in, because only the module can vouch for what its result depends on:

``` py
def config():
    return chunk.DefaultConfig(cache_cook=True)

def cache_key(node):            # optional: inputs the framework cannot see
    return [mesh_signature(p) for p in input_meshes(node)]
```

The key is everything the module vouched for: its own source (ChunkModule.source_hash), the
framework's and its sibling modules' files, the installed version of each package in its
config's requirements (a new mujoco moves the physics), every param value except the ones the cook writes
(labels and OUTPUT params), the size and mtime of any file a param names, the stage's up axis
and metersPerUnit, and what the
module's `cache_key(node)` returns -- the hook is for inputs that are not params, like the
geometry a Poly Reduce reads from upstream, or the meshes a URDF names. A hook returning None
means "cannot say this time", and the chunk cooks.

An entry is the cooked layer (`.usdc`) and the params the cook set, with what it hid or
showed. Only a cook that changed nothing but those is stored: one that writes its own inputs,
or adds params, depends on more than its key can see. Nor is a fast one -- reading an entry
back costs time too, and a cook quicker than that is better left a cook.

Each chunk of such a module gets a `cache_result` checkbox (ChunkModule.create), on by
default, to opt one node out. The environment decides for all of them:

- `USD_CHUNKS_COOK_CACHE` -- unset or `1`: on. `0`: off everywhere. `refresh`: cook every
  time and rewrite the entries.
- `USD_CHUNKS_COOK_CACHE_DIR` -- where entries live. Defaults to
  `%LOCALAPPDATA%/usd_chunks/cook_cache`, beside the render-settings cache.
- `USD_CHUNKS_COOK_CACHE_MAX_GB` -- the size cap, default 2.

Every write prunes: entries unread for 30 days go, then the least recently read until the
folder is under the cap. Reading an entry counts as using it.

A cook's entry is written once the chunk has stopped cooking for STORE_DELAY_S, not by
the cook itself: a slider drag cooks on every tick, and each tick's result is one nobody
comes back to. Each cook replaces the chunk's waiting write, so the drag's last result is
the one written. A headless run has no event loop to wait in, and writes at once.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import pickle
import sys
import time
import weakref
from pathlib import Path
from collections.abc import Callable
from typing import Any

from pxr import Sdf, Usd, UsdGeom

from usd_chunks import chunk_layers
from usd_chunks.chunk_cache import user_cache_dir
from usd_chunks.chunk_flags import ChunkFlags

logger = logging.getLogger(__name__)

#: The switch, and where entries live. See the module docstring.
ENV = "USD_CHUNKS_COOK_CACHE"
ENV_DIR = "USD_CHUNKS_COOK_CACHE_DIR"
ENV_MAX_GB = "USD_CHUNKS_COOK_CACHE_MAX_GB"

_DEFAULT_MAX_GB = 2.0

#: The param ChunkModule.create adds to every chunk of a cache_cook module.
TOGGLE = "cache_result"

#: Bumped when an entry's layout or the key's contents change, so old entries miss.
_FORMAT = 3

#: A cook quicker than this is not stored: reading an entry back is not free either.
_MIN_COOK_S = 0.05

_MAX_AGE_S = 30 * 24 * 3600

#: Params a cook writes rather than reads -- a readout, a count for others to read.
_OUTPUT_TYPES = (ChunkFlags.ParamType.LABEL,)

#: What a cook may do to a param's or group's presentation, and a read-back must repeat.
_STATES = (ChunkFlags.State.HIDDEN, ChunkFlags.State.DISABLED)

#: Set on a chunk by incomplete() for the cook running now.
_INCOMPLETE = "_cook_cache_incomplete"


def mode() -> str:
    """"off", "refresh" or "on", from USD_CHUNKS_COOK_CACHE."""
    value = os.environ.get(ENV, "").strip().lower()
    if value in ("0", "off", "false", "no"):
        return "off"
    if value == "refresh":
        return "refresh"
    return "on"


def incomplete(chunk) -> None:
    """Keep the cook running now out of the cache: its result is still being made.

    For a module that hands its slow part to another process and cooks again when that
    is done. The layer this cook leaves is not the result its key describes.

    Args:
        chunk: The chunk cooking.
    """
    setattr(chunk, _INCOMPLETE, True)


#: How long a chunk's cooks must stop before its last result is written: a slider drag
#: cooks on every tick, and only where it lets go is worth keeping.
STORE_DELAY_S = 0.5

#: Each chunk's write still waiting out STORE_DELAY_S, by id(chunk): the cancel call_later gave.
_pending: dict[int, Callable[[], None]] = {}


def reads_path(key: str) -> Path:
    """Where an entry's skip_cook.memo is kept: beside it, pruned with it (same stem)."""
    return cache_dir() / f"{key}.reads"


def write_reads(key: str, reads: dict) -> None:
    """Keep what the cook stored under key read (skip_cook.memo), through a temporary."""
    path = reads_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{key}.{os.getpid()}.reads.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(reads, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def read_reads(key: str) -> dict | None:
    """What the cook stored under key read, or None when it was not kept."""
    try:
        with open(reads_path(key), "rb") as f:
            return pickle.load(f)
    except (OSError, pickle.PickleError, EOFError):
        return None


def adopt_reads(chunk, entry: CookEntry, layer: Sdf.Layer, stage: Usd.Stage) -> None:
    """A chunk's cook was read back from entry: take back what that cook read, so its next
    cook is skipped while nothing it reads changes, instead of running the module to find
    out (skip_cook.learns_reads). Without it every read-back was followed by a full cook."""
    reads = read_reads(entry.key)
    if reads is None:
        return
    from usd_chunks import skip_cook

    try:
        skip_cook.adopt(chunk, reads, layer, stage)
    except Exception:  # noqa: BLE001 - only means its next cook runs the module
        logger.debug("cook cache: could not take back what %s read", chunk.name, exc_info=True)


def _store_later(chunk, key: str, layer: Sdf.Layer, written: list, reads: dict | None = None) -> None:
    """Write this cook's entry once chunk has stopped cooking for STORE_DELAY_S.

    A drag on a slider cooks on every tick, and each tick's result is one nobody comes
    back to: written, it is a disk write per tick and an entry that only pushes the useful
    ones out of the cap. So each cook replaces the chunk's waiting write, and the one that
    lands is the last. Through the scene's call_later: a host with an event loop waits; a
    headless run, which has none, writes now.
    """
    _cancel_pending(chunk)
    ref = weakref.ref(chunk)
    ran = []

    def store() -> None:
        ran.append(True)
        _pending.pop(id(chunk), None)
        node = ref()
        if node is None or node.is_deleting() or not layer:
            return
        # Only if the layer still holds the result the key describes: a param changed since
        # has its own cook coming, which writes its own entry.
        entry = lookup(node)
        if entry is None or entry.key != key:
            return
        try:
            # Before the entry, which is whole once its layer is written.
            if reads is not None:
                write_reads(key, reads)
            _store(key, layer, written)
        except Exception:  # noqa: BLE001 - a cache that cannot be written is only slower
            logger.warning("cook cache: could not store %s", node.name, exc_info=True)

    scene = chunk.get_scene()
    if scene is None:
        store()
        return
    cancel = scene.call_later(store, STORE_DELAY_S)
    if not ran:  # headless, call_later has run it already
        _pending[id(chunk)] = cancel


def _cancel_pending(chunk) -> None:
    """Drop chunk's waiting write, if any: a newer cook describes its layer now."""
    cancel = _pending.pop(id(chunk), None)
    if cancel is not None:
        cancel()


def _always(config) -> bool:
    """Whether config declares cache_always: cached even with the cache switched off."""
    return bool(getattr(config, "cache_always", False))


def cache_dir() -> Path:
    """Where entries live: USD_CHUNKS_COOK_CACHE_DIR, else %LOCALAPPDATA%/usd_chunks/cook_cache."""
    if custom := os.environ.get(ENV_DIR):
        return Path(custom)
    return Path(user_cache_dir("cook_cache"))


def lookup(chunk) -> CookEntry | None:
    """The cache entry for this chunk's next cook, or None when its cook is not cached.

    None when the cache is off, the module did not declare cache_cook, the node's
    cache_result is unticked, or its cache_key() hook could not say. A module declaring
    cache_always is cached whatever the switch and has no checkbox to untick.
    """
    config = chunk.get_config()
    always = _always(config)
    if mode() == "off" and not always:
        return None
    if not (config and (config.cache_cook or always)):
        return None
    toggle = chunk.get_param(TOGGLE)
    if toggle is not None and not toggle.value and not always:
        return None
    module = chunk.get_chunk_module()
    if module is None or not module.source_hash:
        return None
    try:
        key = _key(chunk, module)
    except Exception:  # noqa: BLE001 - a key that cannot be made is a cook, not a failure
        logger.exception("cook cache: could not key %s; cooking it", chunk.name)
        return None
    return None if key is None else CookEntry(key)


class CookEntry:
    """One cook's slot in the cache: read it back, or record the cook that fills it."""

    def __init__(self, key: str, store: bool = True):
        self.key = key
        #: False for an entry only read back (open_cache): its cook stores nothing.
        self._store = store
        self._before: list | None = None
        self._started = 0.0
        self._restored = False
        #: path -> whether something but the chunk defines the prim there, as its cook sees
        #: it (skip_cook.defined_in_sight), set by the cook before restore(). Given it, the
        #: parents of the entry's prims are settled by it as they are read back
        #: (chunk_layers.settle_ancestors): whether the entry holds `def "World"` or
        #: `over "World"` is what else was defined where it was cooked, which its key does
        #: not hold. Not an argument of restore(), which modules and tests call and wrap.
        self.defined_elsewhere: Callable[[Sdf.Path], bool] | None = None

    @property
    def restored(self) -> bool:
        """Whether restore() read this entry back."""
        return self._restored

    @property
    def _layer_path(self) -> Path:
        return cache_dir() / f"{self.key}.usdc"

    @property
    def _params_path(self) -> Path:
        return cache_dir() / f"{self.key}.params"

    def restore(self, chunk, layer: Sdf.Layer) -> bool:
        """Fill layer from the entry and set the params its cook set. False on a miss.

        With defined_elsewhere set, the parents of the entry's prims are settled by it first.
        """
        if mode() == "refresh":
            return False
        layer_path, params_path = self._layer_path, self._params_path
        if not layer_path.is_file() or not params_path.is_file():
            return False
        try:
            with open(params_path, "rb") as f:
                written = pickle.load(f)
            items = _items(chunk)
            # Checked before touching anything: an entry for a differently shaped chunk
            # (a param added since) would set the wrong params.
            for index, name, _has_value, _value, _bits in written:
                if index >= len(items) or items[index].name != name:
                    return False
            # Not layer.Import: that reads the file as the target's own format, and a
            # chunk's layer is anonymous usda while the entry is crate.
            source = Sdf.Layer.OpenAsAnonymous(str(layer_path))
            if source is None:
                raise OSError(f"could not open {layer_path}")
            if self.defined_elsewhere is not None:
                chunk_layers.settle_ancestors(source, self.defined_elsewhere)
            layer.TransferContent(source)
        except Exception:  # noqa: BLE001 - an unreadable entry is a miss, and goes
            logger.warning("cook cache: dropping unreadable entry %s", self.key, exc_info=True)
            _remove(layer_path, params_path)
            return False
        for index, _name, has_value, value, bits in written:
            item = items[index]
            if has_value and item.value != value:
                item.value = value
            for flag in _STATES:
                if bool(bits & flag) != item.has_state(flag):
                    (item.set_state if bits & flag else item.unset_state)(flag)
        for path in (layer_path, params_path):
            try:
                os.utime(path)  # read, so not pruned
            except OSError:
                pass
        self._restored = True
        logger.debug("cook cache: %s read back from %s", chunk.name, self.key[:12])
        return True

    def before_cook(self, chunk) -> None:
        """Note the params as they are, so after_cook can tell what the cook changed."""
        self._before = _snapshot(chunk)
        self._started = time.perf_counter()
        setattr(chunk, _INCOMPLETE, False)

    def after_cook(self, chunk, layer: Sdf.Layer) -> None:
        """Store what the cook just made, if it is something the key accounts for."""
        # A drag's earlier cook no longer describes the layer, whether or not this one is kept.
        _cancel_pending(chunk)
        if (not self._store or self._restored or self._before is None
                or getattr(chunk, _INCOMPLETE, False)):
            return
        elapsed = time.perf_counter() - self._started
        if elapsed < _MIN_COOK_S and not _always(chunk.get_config()):
            return
        after = _snapshot(chunk)
        if [name for _, name, *_ in after] != [name for _, name, *_ in self._before]:
            logger.debug("cook cache: %s added or removed params while cooking; not stored", chunk.name)
            return
        written = []
        items = _items(chunk)
        for (index, name, before_value, before_bits), (_, _, value, bits) in zip(self._before, after):
            item = items[index]
            if hasattr(item, "value") and _is_output(item):
                # Every output, changed or not: a recook that writes the readout already
                # shown (a refresh, inputs met before this session) is what gets stored, and
                # the session that reads it back may be showing anything.
                written.append((index, name, True, item.value, bits))
                continue
            if before_value == value and before_bits == bits:
                continue
            has_value = hasattr(item, "value")
            if before_value != value and not _is_output(item):
                logger.debug(
                    "cook cache: %s set its own input %r while cooking; not stored", chunk.name, name
                )
                return
            written.append((index, name, has_value, item.value if has_value else None, bits))
        from usd_chunks import skip_cook

        _store_later(chunk, self.key, layer, written, skip_cook.memo(chunk))

    def store(self, chunk, layer: Sdf.Layer) -> None:
        """Store a result made outside a cook, such as a bake run from a button.

        Stored under this entry's key, so take the entry (lookup) when the work starts: a
        param changed while it ran must not relabel the result. The chunk's outputs (its
        readout) are stored as they are now, and come back with the layer.
        """
        try:
            _store(self.key, layer, output_values(chunk))
        except Exception:  # noqa: BLE001 - a cache that cannot be written is only slower
            logger.warning("cook cache: could not store %s", chunk.name, exc_info=True)


def output_values(chunk) -> list:
    """The chunk's outputs (its readouts) as they are now, as an entry stores what a cook set."""
    mask = int(_STATES[0] | _STATES[1])
    return [
        (i, p.name, True, p.value, int(p.state) & mask)
        for i, p in enumerate(_items(chunk))
        if hasattr(p, "value") and _is_output(p)
    ]


def has_entry(key: str) -> bool:
    """Whether the cache holds a whole entry under key."""
    folder = cache_dir()
    return (folder / f"{key}.usdc").is_file() and (folder / f"{key}.params").is_file()


def store_entry(key: str, layer: Sdf.Layer, written: list, prune: bool = True) -> None:
    """Store layer and the param values written under key.

    Args:
        key: The entry's key.
        layer: The cooked layer.
        written: (index, name, has_value, value, state bits) per param the cook set.
        prune: Prune the folder after; False to store many and prune() once.
    """
    _store(key, layer, written, prune)


def prune() -> None:
    """Drop entries unread for 30 days, then the least recently read until under the cap."""
    folder = cache_dir()
    if folder.is_dir():
        _prune(folder)


def _store(key: str, layer: Sdf.Layer, written: list, prune: bool = True) -> None:
    folder = cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    layer_path = folder / f"{key}.usdc"
    params_path = folder / f"{key}.params"
    # The params first and the layer last, each through a temporary: restore wants both, so
    # an entry with a layer is a whole one.
    tmp_params = folder / f"{key}.{os.getpid()}.params.tmp"
    with open(tmp_params, "wb") as f:
        pickle.dump(written, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_params, params_path)
    tmp_layer = folder / f"{key}.{os.getpid()}.tmp.usdc"
    if not layer.Export(str(tmp_layer)):
        raise OSError(f"could not export {layer.identifier}")
    os.replace(tmp_layer, layer_path)
    # After, so the cap counts what was just written -- and a single entry larger than the
    # cap is dropped again rather than left to push the folder over it.
    if prune:
        _prune(folder)


def max_bytes() -> int:
    """The cache's size cap: USD_CHUNKS_COOK_CACHE_MAX_GB, default 2 GB."""
    try:
        return int(float(os.environ.get(ENV_MAX_GB, "") or _DEFAULT_MAX_GB) * 1024**3)
    except ValueError:
        return int(_DEFAULT_MAX_GB * 1024**3)


def _prune(folder: Path) -> None:
    """Drop entries unread for 30 days, then the least recently read until under the cap.

    Reading an entry touches it, so "least recently read" is oldest mtime. Both files of an
    entry go together, keyed by the name before the first dot.

    Runs after every store, so it reads the folder in one listing: os.scandir hands back
    each file's size and mtime with its name on Windows, where a stat per file cost ~0.7 s
    on a full cache (17,000 files), most of a heavy edit.
    """
    entries: dict[str, list] = {}
    try:
        with os.scandir(folder) as listing:
            for item in listing:
                try:
                    st = item.stat()
                except OSError:
                    continue
                entry = entries.setdefault(item.name.split(".", 1)[0], [0.0, 0, []])
                entry[0] = max(entry[0], st.st_mtime)
                entry[1] += st.st_size
                entry[2].append(item.path)  # a str: a Path per file costs more than the listing
    except OSError:
        return
    cutoff = time.time() - _MAX_AGE_S
    total = sum(size for _, size, _ in entries.values())
    cap = max_bytes()
    for mtime, size, paths in sorted(entries.values(), key=lambda e: e[0]):
        if mtime >= cutoff and total <= cap:
            break
        _remove(*paths)
        total -= size


def _remove(*paths: str | os.PathLike) -> None:
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


def _value_params(chunk) -> list:
    """Every param under the chunk that holds a value, depth first, in a stable order.

    Groups hold no value and are walked into; a vector holds one -- the whole tuple -- and is
    taken as it is.
    """
    return [p for _, p in chunk.iter_hierarchy() if p is not chunk and hasattr(p, "value")]


def _items(chunk) -> list:
    """Everything under the chunk, groups included, depth first, in a stable order.

    Groups too, because a cook may show or hide a whole one -- Mesh shows only the group of
    the shape it builds.
    """
    return [p for _, p in chunk.iter_hierarchy() if p is not chunk]


def _is_output(param) -> bool:
    return param.has_flag(ChunkFlags.ParamFlags.OUTPUT) or param.get_type() in _OUTPUT_TYPES


def _snapshot(chunk) -> list:
    """(index, name, value repr or None, the _STATES bits) for everything under the chunk."""
    mask = int(_STATES[0] | _STATES[1])
    return [
        (i, p.name, _stable_repr(p.value) if hasattr(p, "value") else None, int(p.state) & mask)
        for i, p in enumerate(_items(chunk))
    ]


def _stable_repr(value: Any) -> str:
    return repr(value)


def input_key(chunk, module) -> str | None:
    """A digest of what this chunk's cook reads but the chunks above it: see _key.

    For open_cache, which keys a network saved in one session and opened in another, so
    each param counts as the file will hold it: its value as its attribute stores it (a
    float param is a 32-bit float there, 0.01 coming back as 0.0099999998), the expression
    of a wired one, and a param naming a file as the file it names (its path, size and
    mtime), since saving can rewrite it relative to the network's folder.

    Args:
        chunk: The chunk.
        module: Its ChunkModule, or None for a chunk with none (a chunkgroup).

    Returns:
        The digest, or None if the module's cache_key hook could not say.
    """
    return _key(chunk, module, files_as_named=False)


def _key(chunk, module, files_as_named: bool = True) -> str | None:
    h = hashlib.sha256()

    def add(*parts):
        for part in parts:
            h.update(repr(part).encode())
            h.update(b"\0")

    if module is None:  # a chunkgroup: no code of its own, only its params
        add(_FORMAT, sys.version_info[:2], Usd.GetVersion(), None)
    else:
        add(_FORMAT, sys.version_info[:2], Usd.GetVersion(), module.source_hash)
        add(_code_fingerprint(str(Path(module.module_file).parent)))
        add(_packages(module))
    config = chunk.get_config()
    add(str(config.module) if config is not None else "")

    stage = chunk.get_stage()
    root = stage.GetRootLayer() if stage else None
    # Stage-wide settings any cook may scale or orient by (CAD Import divides by
    # metersPerUnit, House builds Y- or Z-up), and no param carries.
    if stage:
        add(UsdGeom.GetStageUpAxis(stage), UsdGeom.GetStageMetersPerUnit(stage))
    for param in _value_params(chunk):
        if param.name == TOGGLE or _is_output(param):
            continue
        value = param.value if files_as_named else stored_value(param)
        stat = _file_stat(value, root) if isinstance(value, str) and value else None
        if stat is not None and not files_as_named:
            # The files a USD file brings in, and theirs, as well: they compose into it.
            stat = file_tree_stat(stat[0])
        if stat is not None and not files_as_named:
            add(param.name, stat)
            continue
        add(param.name, _stable_repr(value))
        if isinstance(value, str) and value:
            add(stat)

    hook = chunk._module_hook("cache_key")
    if hook is not None:
        extra = hook(chunk)
        if extra is None:
            return None
        add(extra)
    return h.hexdigest()


def file_tree_stat(path: str) -> tuple:
    """(path, size, mtime) of a file and, for a USD layer, of every file it composes in.

    Sublayers, references and payloads, followed through each file they name, each file once
    (a layer that names itself, or two that name each other, end the walk). A file that is
    not there counts as None, so it appearing is a change too.

    Args:
        path: The file, absolute.

    Returns:
        The stats, sorted by path.
    """
    found: dict[str, tuple | None] = {}
    pending = [os.path.normcase(os.path.abspath(path))]
    while pending:
        current = pending.pop()
        if current in found:
            continue
        try:
            st = os.stat(current)
            found[current] = (st.st_size, st.st_mtime_ns)
        except (OSError, ValueError):
            found[current] = None
            continue
        if not current.lower().endswith((".usd", ".usda", ".usdc", ".usdz")):
            continue
        layer = Sdf.Layer.FindOrOpen(current)
        if layer is None:
            continue
        for dep in layer.GetCompositionAssetDependencies():
            if dep and not Sdf.Layer.IsAnonymousLayerIdentifier(dep):
                pending.append(os.path.normcase(os.path.abspath(layer.ComputeAbsolutePath(dep))))
    return tuple(sorted(found.items()))


def stored_value(param) -> Any:
    """A param's value as the saved file will hold it: see input_key."""
    raw = getattr(param, "raw_value", None)
    if isinstance(raw, str):  # a string as written, or a wired param's expression
        return raw
    prop = param.get_usd_prop() if hasattr(param, "get_usd_prop") else None
    if prop is not None and isinstance(prop, Usd.Attribute) and prop.HasAuthoredValue():
        return prop.Get()
    return param.value


def _file_stat(value: str, root: Sdf.Layer | None):
    """(path, size, mtime) of the file value names, or None if it names none."""
    if len(value) > 1024 or "\n" in value:
        return None
    path = value
    if not os.path.isabs(path):
        if root is None or root.anonymous:
            return None
        path = root.ComputeAbsolutePath(value)
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    if not os.path.isfile(path):
        return None
    return (os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns)


#: _packages' answers, by module name and requirements.
_PACKAGES: dict[tuple, tuple] = {}


def _packages(module) -> tuple:
    """The module's required packages and their installed versions, sorted.

    Once per module and requirements list per process, like _code_fingerprint: a package
    upgraded mid-session is not the one already imported, so it needs a restart anyway.
    Keyed on the requirements too, so a config() that adds a package mid-session is counted,
    and on the name rather than the module, so no module object is held for good.
    """
    key = (module.module_name, tuple(module.declared_requirements()))
    if key in _PACKAGES:
        return _PACKAGES[key]
    installed = module.installed_packages()
    packages = tuple(sorted(installed.items()))
    # Kept only once every optional package is in. One a cook installs mid-session
    # (chunk.require_packages) changes the result -- a DAE robot gets its meshes -- and
    # remembering the key from before it would read back the result made without it.
    if module.optional_requirements_installed(installed):
        _PACKAGES[key] = packages
    return packages


#: Framework folders that can't change what a cook writes: the node graph and widgets of each
#: UI toolkit, and the host applications. They decide when a chunk cooks, never what its layer
#: holds, and they change more often than the rest: left in, every UI change cooked everything
#: again on the next open.
_NOT_COOK_CODE = frozenset({"frontends", "hosts"})


@functools.cache
def _code_fingerprint(module_dir: str) -> str:
    """What the framework's code and the module's siblings hold.

    A module's result also depends on the helpers it imports, which its own hash does not
    see. Once per directory per process: code edited mid-session needs a restart anyway.
    Leaves out _NOT_COOK_CODE.

    By content, under paths relative to their folder, not by path and mtime: another
    worktree or a fresh checkout of the same code has other paths and mtimes, and would
    otherwise cook everything again on its first open. ~10 ms for the framework, once.
    """
    h = hashlib.sha256()
    h.update(_framework_fingerprint(str(Path(__file__).parent)).encode())
    _hash_files(h, Path(module_dir), sorted(Path(module_dir).glob("*.py")))
    return h.hexdigest()


@functools.cache
def _framework_fingerprint(framework: str) -> str:
    """_code_fingerprint's framework half: shared by every module folder, so read once."""
    root = Path(framework)
    cook_code = (p for p in root.rglob("*.py") if p.relative_to(root).parts[0] not in _NOT_COOK_CODE)
    h = hashlib.sha256()
    _hash_files(h, root, sorted(cook_code))
    return h.hexdigest()


def _hash_files(h, root: Path, files: list[Path]) -> None:
    for path in files:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        h.update(f"{path.relative_to(root).as_posix()}|{len(data)}\n".encode())
        h.update(data)
