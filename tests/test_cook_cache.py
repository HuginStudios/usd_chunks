"""The cook cache: a cache_cook module's cooks are read back from disk when nothing changed.

Also the load's root loop, which runs a root only if no earlier root's solve cooked it.
"""

from __future__ import annotations

import os
import sys
import time
import types

import pytest
from chunk_stubs import register_stub_module
from pxr import Sdf

from usd_chunks import Scene, chunk, chunk_registry, cook_cache, cook_timings


@pytest.fixture(autouse=True)
def _cache_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv(cook_cache.ENV_DIR, str(tmp_path / "cook_cache"))
    monkeypatch.delenv(cook_cache.ENV, raising=False)
    # Every stub cook is quick; the floor is for real modules.
    monkeypatch.setattr(cook_cache, "_MIN_COOK_S", 0.0)


def _cached_module(cooks: list, *, cache_key=None, extra=None):
    """A cache_cook stub: authors /Out with `size` as an attribute and reports in `readout`."""

    def main():
        c = chunk.Chunk("Cached")
        c.add_param(chunk.Slider("size", default_value=1.0))
        c.add_param(chunk.LineEdit("source", default_value=""))
        c.add_param(chunk.Label("readout", "not cooked", default_value="not cooked"))
        return c

    def execute(node):
        cooks.append(node.get_param("size").value)
        prim = node.get_stage().DefinePrim("/Out", "Xform")
        prim.CreateAttribute("size", Sdf.ValueTypeNames.Double).Set(node.get_param("size").value)
        node.get_param("readout").value = f"size {node.get_param('size').value}"
        if extra:
            extra(node)

    hooks = {"main": main, "execute": execute}
    if cache_key is not None:
        hooks["cache_key"] = cache_key
    module = register_stub_module(**hooks)
    module.config.cache_cook = True
    return module


def _add(scene, module):
    (c,) = module.load()
    scene.add_chunk(c)
    return c


def _entries():
    folder = cook_cache.cache_dir()
    return sorted(p.name for p in folder.glob("*.usdc")) if folder.is_dir() else []


def _out_size(scene):
    return scene.get_stage().GetPrimAtPath("/Out").GetAttribute("size").Get()


def test_a_cache_cook_module_gets_the_cache_result_toggle():
    with Scene():
        (c,) = _cached_module([]).load()
        (p,) = register_stub_module().load()

        assert c.get_param(cook_cache.TOGGLE).value is True
        assert p.get_param(cook_cache.TOGGLE) is None


def test_the_same_inputs_are_read_back_instead_of_cooked():
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        assert len(cooks) == 1
        assert len(_entries()) == 1
        c.get_param("readout").value = "stale"

        assert c._cook() is True

        assert len(cooks) == 1
        assert _out_size(scene) == 1.0
        # What the cook wrote comes back with the layer.
        assert c.get_param("readout").value == "size 1.0"


def test_a_result_stored_outside_a_cook_is_read_back_by_the_next_one():
    """A bake from a button: stored under the entry taken when it started, and a later
    change to the params does not relabel it."""
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks, cache_key=lambda node: "baked"))
        c.get_param("size").value = 5.0
        entry = cook_cache.lookup(c)
        c.get_param("size").value = 6.0  # changed while the "bake" ran

        baked = Sdf.Layer.CreateAnonymous(".usda")
        prim = Sdf.CreatePrimInLayer(baked, "/Out")
        prim.specifier = Sdf.SpecifierDef
        Sdf.AttributeSpec(prim, "size", Sdf.ValueTypeNames.Double).default = 50.0
        c.get_param("readout").value = "baked"
        entry.store(c, baked)
        count = len(cooks)

        c.get_param("size").value = 5.0

        assert len(cooks) == count, "read back, not cooked"
        assert _out_size(scene) == 50.0
        assert c.get_param("readout").value == "baked"


def test_a_new_version_of_a_required_package_cooks_again(monkeypatch):
    """A new mujoco moves the physics with every param and every line of the chunk the same."""
    versions = {"numpy": "2.0.0"}
    monkeypatch.setattr(chunk_registry, "installed_version", versions.get)
    cooks: list = []
    with Scene() as scene:
        module = _cached_module(cooks)
        module.config.requirements = ["numpy>=2"]
        c = _add(scene, module)
        assert c._cook() is True
        assert len(cooks) == 1, "the same version reads back"

        versions["numpy"] = "2.1.0"
        cook_cache._PACKAGES.clear()  # a restart, as after a real upgrade
        c._cook()

        assert len(cooks) == 2


def test_a_package_with_no_install_record_counts_by_its_imported_version(monkeypatch):
    """The usdview bundles unpack mujoco into a plain folder: no metadata, only the module."""
    monkeypatch.setattr(chunk_registry, "installed_version", lambda name: None)
    fake = types.ModuleType("fake_physics")
    fake.__version__ = "3.8.1"
    monkeypatch.setitem(sys.modules, "fake_physics", fake)
    cooks: list = []
    with Scene() as scene:
        module = _cached_module(cooks)
        module.config.requirements = ["fake-physics>=3"]
        assert module.installed_packages() == {"fake-physics": "3.8.1"}
        c = _add(scene, module)
        assert len(cooks) == 1

        fake.__version__ = "3.10.0"
        cook_cache._PACKAGES.clear()  # a restart, as after a real upgrade
        c._cook()

        assert len(cooks) == 2


def test_a_package_added_to_the_requirements_mid_session_counts(monkeypatch):
    """Dan's review on #333: the same module object with new requirements is a new key."""
    monkeypatch.setattr(chunk_registry, "installed_version", {"numpy": "2.0.0", "scipy": "1.0"}.get)
    cooks: list = []
    with Scene() as scene:
        module = _cached_module(cooks)
        module.config.requirements = ["numpy>=2"]
        c = _add(scene, module)
        assert c._cook() is True
        assert len(cooks) == 1

        module.config.requirements = ["numpy>=2", "scipy"]
        c._cook()

        assert len(cooks) == 2


def test_a_changed_param_cooks_again():
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))

        c.get_param("size").value = 2.0

        assert cooks[-1] == 2.0
        assert _out_size(scene) == 2.0


def test_going_back_to_earlier_inputs_reads_them_back():
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        c.get_param("size").value = 2.0
        count = len(cooks)

        c.get_param("size").value = 1.0

        assert len(cooks) == count
        assert _out_size(scene) == 1.0


def test_a_result_read_back_is_not_cooked_again_by_the_next_cook():
    # Read back, a chunk's reads were unknown, so its next cook ran the module to learn them
    # (skip_cook.learns_reads): every read-back cost a full cook straight after. The entry
    # keeps what its cook read, and the read-back takes it back.
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        c.get_param("size").value = 2.0
        c.get_param("size").value = 1.0              # read back
        count = len(cooks)
        assert any(p.suffix == ".reads" for p in cook_cache.cache_dir().iterdir())

        scene.cook(c)

        assert len(cooks) == count
        assert _out_size(scene) == 1.0


def test_unticking_cache_result_always_cooks():
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        c.get_param(cook_cache.TOGGLE).value = False
        count = len(cooks)

        c._cook()
        c._cook()

        assert len(cooks) == count + 2


def test_the_environment_switches_it_off(monkeypatch):
    monkeypatch.setenv(cook_cache.ENV, "0")
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        c._cook()

        assert len(cooks) == 2
        assert _entries() == []


def _always_module(cooks: list):
    module = _cached_module(cooks)
    module.config.cache_cook = False
    module.config.cache_always = True  # implies cache_cook
    return module


def test_cache_always_has_no_toggle_and_still_reads_back():
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _always_module(cooks))
        assert c.get_param(cook_cache.TOGGLE) is None

        c._cook()

        assert len(cooks) == 1
        assert len(_entries()) == 1


def test_cache_always_ignores_the_environment_switch(monkeypatch):
    monkeypatch.setenv(cook_cache.ENV, "0")
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _always_module(cooks))
        c._cook()

        assert len(cooks) == 1
        assert len(_entries()) == 1


def test_cache_always_stores_a_fast_cook(monkeypatch):
    """The floor that keeps quick cooks out is for a shortcut; here the entry is the result."""
    monkeypatch.setattr(cook_cache, "_MIN_COOK_S", 3600.0)
    cooks: list = []
    with Scene() as scene:
        _add(scene, _always_module(cooks))
        assert len(_entries()) == 1


def test_refresh_cooks_and_rewrites(monkeypatch):
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        monkeypatch.setenv(cook_cache.ENV, "refresh")

        c._cook()

        assert len(cooks) == 2
        assert len(_entries()) == 1


def test_a_recook_that_writes_the_same_readout_still_stores_it(monkeypatch):
    """An entry holds the outputs, not only those the cook changed. A refresh (or any cook
    of inputs met before in this session) writes the readout it already shows, and the entry
    stored nothing: the next session's read-back left its readout at what it showed before."""
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        monkeypatch.setenv(cook_cache.ENV, "refresh")
        c._cook()  # rewrites the entry; the readout already says "size 1.0"
        monkeypatch.delenv(cook_cache.ENV)

        c.get_param("readout").value = "stale"
        c._cook()

        assert len(cooks) == 2
        assert c.get_param("readout").value == "size 1.0"


def test_a_hook_input_that_changes_cooks_again():
    cooks: list = []
    token = ["a"]
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks, cache_key=lambda node: token[0]))
        c._cook()
        assert len(cooks) == 1

        token[0] = "b"
        c._cook()

        assert len(cooks) == 2


def test_a_hook_that_cannot_say_cooks_and_stores_nothing():
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks, cache_key=lambda node: None))
        c._cook()

        assert len(cooks) == 2
        assert _entries() == []


def test_a_named_file_that_changes_cooks_again(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("one", encoding="utf-8")
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        c.get_param("source").value = str(source)
        count = len(cooks)
        c._cook()
        assert len(cooks) == count

        source.write_text("two!", encoding="utf-8")
        c._cook()

        assert len(cooks) == count + 1


def test_a_cook_that_sets_its_own_input_is_not_stored():
    def bump(node):
        node.get_param("source").value = "set by the cook"

    with Scene() as scene:
        _add(scene, _cached_module([], extra=bump))

        assert _entries() == []


def test_a_cook_marked_incomplete_is_not_stored_and_the_next_one_is():
    """A cook that hands its slow part to another process leaves its layer unfinished. That
    layer is not the result its key describes, so it must not come back on the next open."""
    finished = []

    def maybe_incomplete(node):
        if not finished:
            cook_cache.incomplete(node)

    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks, extra=maybe_incomplete))
        assert _entries() == []

        finished.append(True)
        c._cook()

        assert len(_entries()) == 1


def test_hidden_state_a_cook_sets_comes_back_with_it():
    def hide(node):
        node.get_param("source").set_state(chunk.ChunkFlags.State.HIDDEN)

    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks, extra=hide))
        c.get_param("source").unset_state(chunk.ChunkFlags.State.HIDDEN)

        c._cook()

        assert len(cooks) == 1
        assert c.get_param("source").has_state(chunk.ChunkFlags.State.HIDDEN)


def test_an_unreadable_entry_is_a_miss_and_is_dropped():
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        (entry,) = cook_cache.cache_dir().glob("*.params")
        entry.write_bytes(b"not a pickle")

        c._cook()

        assert len(cooks) == 2


def test_the_size_cap_drops_the_least_recently_read(monkeypatch):
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        (first,) = _entries()
        old = time.time() - 3600
        for path in cook_cache.cache_dir().glob(first.split(".")[0] + ".*"):
            os.utime(path, (old, old))
        # Room for one entry: the next store evicts the older.
        size = sum(p.stat().st_size for p in cook_cache.cache_dir().iterdir())
        monkeypatch.setenv(cook_cache.ENV_MAX_GB, str(size * 1.5 / 1024**3))

        c.get_param("size").value = 2.0

        assert first not in _entries()
        assert len(_entries()) == 1


def test_a_reopen_reads_back_what_the_first_open_cooked(tmp_path):
    cooks: list = []
    module = _cached_module(cooks)
    path = tmp_path / "net.usda"
    with Scene() as scene:
        _add(scene, module)
        scene.save(str(path))
    count = len(cooks)

    with Scene.open(str(path)) as scene:
        assert len(cooks) == count
        assert _out_size(scene) == 1.0


def test_a_load_cooks_a_chunk_fed_by_several_roots_once(tmp_path):
    cooks: dict = {}

    def counting(name):
        def main():
            return chunk.Chunk(name)

        def execute(node):
            cooks[node.name] = cooks.get(node.name, 0) + 1

        return register_stub_module(main=main, execute=execute)

    root_module, below_module = counting("Root"), counting("Below")
    path = tmp_path / "net.usda"
    with Scene() as scene:
        roots = [_add(scene, root_module) for _ in range(3)]
        below = _add(scene, below_module)
        for root in roots:
            below.add_dependency(root)
        scene.save(str(path))
    cooks.clear()

    with Scene.open(str(path)):
        pass

    assert cooks.get("Below") == 1


class _Loop:
    """call_later as a host with an event loop does it: queued, cancellable, run on demand."""

    def __init__(self):
        self.calls: list = []

    def call_later(self, fn, delay: float = 0.0):
        call = [fn, False]
        self.calls.append(call)
        return lambda: call.__setitem__(1, True)

    def run(self):
        calls, self.calls = self.calls, []
        for fn, cancelled in calls:
            if not cancelled:
                fn()


def test_a_drag_writes_only_where_it_lets_go(monkeypatch):
    """A slider drag cooks on every tick; only the last tick's result goes to disk, once the
    cooks stop -- not one entry per tick."""
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        assert len(_entries()) == 1
        loop = _Loop()
        monkeypatch.setattr(c.get_scene(), "call_later", loop.call_later)

        for size in (2.0, 3.0, 4.0):  # the drag's ticks
            c.get_param("size").value = size

        assert cooks[-3:] == [2.0, 3.0, 4.0], "every tick still cooks"
        assert len(_entries()) == 1, "nothing written mid-drag"

        loop.run()  # the drag let go, and the delay ran out

        assert len(_entries()) == 2
        count = len(cooks)
        c.get_param("size").value = 3.0
        assert len(cooks) == count + 1, "a tick passed over is not on disk"
        c.get_param("size").value = 4.0
        assert len(cooks) == count + 1, "where it let go is read back"


def test_a_waiting_write_is_dropped_once_the_params_move_on(monkeypatch):
    cooks: list = []
    with Scene() as scene:
        c = _add(scene, _cached_module(cooks))
        loop = _Loop()
        monkeypatch.setattr(c.get_scene(), "call_later", loop.call_later)
        c.get_param("size").value = 2.0
        # The key moved on before the delay ran out, with no cook yet for the new one (a
        # cook still to come, an upstream changed): the layer holds size 2's result, and
        # the waiting write must not file it under the new key.
        monkeypatch.setattr(cook_cache, "lookup", lambda chunk: cook_cache.CookEntry("other"))

        loop.run()

        assert len(_entries()) == 1


def _fake_entry(folder, name: str, age_s: float, size: int = 1000) -> None:
    then = time.time() - age_s
    for suffix in (".params", ".usdc"):
        path = folder / f"{name}{suffix}"
        path.write_bytes(b"x" * size)
        os.utime(path, (then, then))


def test_the_cap_drops_by_last_read_not_by_name(monkeypatch):
    folder = cook_cache.cache_dir()
    folder.mkdir(parents=True)
    # Names in the opposite order to their ages: the folder lists them by name.
    _fake_entry(folder, "a", age_s=60)
    _fake_entry(folder, "b", age_s=3600)
    _fake_entry(folder, "c", age_s=7200)
    monkeypatch.setenv(cook_cache.ENV_MAX_GB, str(4500 / 1024**3))  # room for two entries

    cook_cache.prune()

    assert sorted(p.name for p in folder.iterdir()) == ["a.params", "a.usdc", "b.params", "b.usdc"]


def test_pruning_reads_the_folder_in_one_listing(monkeypatch):
    # It runs after every store: a stat per file was ~0.7 s on a full cache.
    folder = cook_cache.cache_dir()
    folder.mkdir(parents=True)
    for i in range(20):
        _fake_entry(folder, f"e{i:02}", age_s=60 + i)
    stats = []
    real_stat = type(folder).stat

    def counting_stat(self, *args, **kwargs):
        stats.append(self)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(type(folder), "stat", counting_stat)
    monkeypatch.setenv(cook_cache.ENV_MAX_GB, str(30_000 / 1024**3))  # room for 15

    cook_cache.prune()

    assert [p for p in stats if p.parent == folder] == []
    assert len(list(folder.iterdir())) == 30
    assert not (folder / "e19.usdc").exists()  # the oldest went


def _fake_framework(root):
    """A usd_chunks-shaped folder: a core module, the UI toolkits, the hosts, a core subpackage."""
    files = {
        "chunk_core.py": "x = 1\n",
        "frontends/qt/nodegraph.py": "x = 1\n",
        "hosts/usdview/__init__.py": "x = 1\n",
        "gizmo/schema.py": "x = 1\n",
    }
    for rel, text in files.items():
        path = root / "usd_chunks" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    module_dir = root / "chunks"
    module_dir.mkdir()
    (module_dir / "box.py").write_text("x = 1\n")
    return root / "usd_chunks", module_dir


def _fingerprint(monkeypatch, framework, module_dir) -> str:
    """The fingerprint a new process would take: its once-per-process caches start empty."""
    monkeypatch.setattr(cook_cache, "__file__", str(framework / "cook_cache.py"))
    cook_cache._framework_fingerprint.cache_clear()
    return cook_cache._code_fingerprint.__wrapped__(str(module_dir))


def _edit(path) -> None:
    path.write_text(path.read_text() + "y = 2\n")
    later = time.time() + 10
    os.utime(path, (later, later))


@pytest.mark.parametrize("rel", ["frontends/qt/nodegraph.py", "hosts/usdview/__init__.py"])
def test_a_ui_edit_keeps_cached_results(tmp_path, monkeypatch, rel):
    # The node graph, the widgets and the host apps can't change what a cook writes: a change
    # there mustn't make the next open cook everything again.
    framework, module_dir = _fake_framework(tmp_path)
    before = _fingerprint(monkeypatch, framework, module_dir)

    _edit(framework / rel)

    assert _fingerprint(monkeypatch, framework, module_dir) == before


@pytest.mark.parametrize("rel", ["chunk_core.py", "gizmo/schema.py", "../chunks/box.py"])
def test_a_framework_or_module_edit_cooks_again(tmp_path, monkeypatch, rel):
    framework, module_dir = _fake_framework(tmp_path)
    before = _fingerprint(monkeypatch, framework, module_dir)

    _edit(framework / rel)

    assert _fingerprint(monkeypatch, framework, module_dir) != before


def test_a_chunk_read_back_on_another_branch_stops_cooking_with_each_edit(tmp_path):
    # Read back, a chunk's reads are unknown, so it counted as reading what an edit on an
    # earlier branch of the Merge changed: cooked -- read back again, reads still unknown --
    # at every edit there, for good. It cooks for real once now, and is skipped after.
    path = str(tmp_path / "fan.usda")
    with Scene.new() as scene:
        moved = []
        for i in range(2):
            cube = scene.create.cube(name=f"Box{i}", prim_path=f"/World/box{i}")
            moved.append(scene.create.transform(cube, name=f"T{i}", primpath_location=f"/World/box{i}"))
        scene.set_output(scene.create.merge(*moved, name="Merge"))
        scene.save(path)
    scene = Scene.open(path)  # the cubes read back from the cook cache (the open cache is off)
    try:
        t0 = scene.get_chunk("T0")
        cook_timings.enabled = True
        cooked = []
        for ty in (1.0, 2.0, 3.0):
            cook_timings.clear()
            scene.set(t0, ty=ty)
            cooked.append([c[0] for c in cook_timings._cooks])
    finally:
        cook_timings.enabled = False
        cook_timings.clear()
        scene.close()

    assert cooked[1:] == [["T0"], ["T0"]], cooked


def test_another_checkout_of_the_same_code_keeps_cached_results(tmp_path, monkeypatch):
    # A second worktree, or a fresh clone: other paths, other mtimes, the same code.
    first = _fake_framework(tmp_path / "a")
    second = _fake_framework(tmp_path / "b")
    later = time.time() + 100
    for path in (tmp_path / "b").rglob("*.py"):
        os.utime(path, (later, later))

    assert _fingerprint(monkeypatch, *first) == _fingerprint(monkeypatch, *second)


def test_a_file_saved_unchanged_keeps_cached_results(tmp_path, monkeypatch):
    framework, module_dir = _fake_framework(tmp_path)
    before = _fingerprint(monkeypatch, framework, module_dir)
    later = time.time() + 10
    os.utime(framework / "chunk_core.py", (later, later))  # a checkout that rewrote it as it was

    assert _fingerprint(monkeypatch, framework, module_dir) == before
