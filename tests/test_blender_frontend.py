"""The Blender frontend does what the contract says.

A fourth toolkit, and the first that draws *nothing*: Blender owns the node editor, so this
frontend supplies the sixteen verbs and lets `bpy.types.NodeTree` render them. If the
engine were quietly shaped around a canvas -- positions in view space, a frontend-owned
selection, a private clipboard -- this is where that would show.

Skipped wholesale outside Blender. `bpy` is not a normal dependency: it ships Blender
itself, and it is the *only* way to exercise this file at all. Inside Blender it is already
there.

One thing these tests deliberately assert, because it is the design and not an accident:
usd_chunks runs against **Blender's own USD**. Blender compiles its build under a private
namespace (`pxrBlender_v26_03__pxrReserved__`), so a pip `usd-core` installed beside it is a
different C++ type and cannot exchange objects with it -- which is why `usd-core` is an
optional extra rather than a dependency.
"""
from __future__ import annotations

import importlib.util
import sys
import threading
from types import SimpleNamespace

import pytest

# Whether bpy is *already loaded*, not whether it can be imported. Those differ on any
# machine with the pip `bpy` wheel installed beside a standalone USD, and the difference is
# expensive: importing that wheel loads Blender's own USD libraries, which claim the DLLs
# `pxr` needs, so every later `from pxr import ...` in the process dies with "DLL load
# failed while importing _tf". pytest collects this file early (it sorts under "b"), so the
# one import here took the rest of the suite down with it -- measured on Blender 5.2.1:
# 1736 tests collected became 311 collected and 128 collection errors, none of them real.
#
# Inside Blender -- the only place these tests can actually run -- bpy is native and already
# in sys.modules before any script runs, so this admits exactly the case it means to and
# never performs the import that does the damage.
if "bpy" not in sys.modules:  # pragma: no cover - the usual case outside Blender
    pytest.skip("bpy only exists inside Blender", allow_module_level=True)

import bpy  # noqa: E402

from mathutils import Matrix, Vector  # noqa: E402
from pxr import Gf, Kind, Sdf, Tf, Usd, UsdGeom  # noqa: E402

from graph_fixtures import chunk_prims, make_network  # noqa: E402
from usd_chunks import chunk, chunk_registry  # noqa: E402
from usd_chunks.chunk_core import ChunkConfig  # noqa: E402
from usd_chunks.chunk_flags import ChunkFlags  # noqa: E402
from usd_chunks.chunk_scene import SceneSender  # noqa: E402
from usd_chunks.frontends.blender import factory as chunk_blender  # noqa: E402
from usd_chunks.graph import engine as chunk_graph  # noqa: E402
from usd_chunks import chunk_stage  # noqa: E402
from usd_chunks.frontends.blender import addon  # noqa: E402
from usd_chunks.frontends.blender import nodegraph as bg  # noqa: E402


class _Scene(SceneSender):
    def __init__(self, stage):
        super().__init__()
        self._stage = stage

    def get_stage(self):
        return self._stage

    def get_selected_prims(self):
        return []

    def get_host(self):
        # These run inside Blender, so Blender-only modules (hosts=["blender>=5.1"]) load.
        return "blender", ".".join(str(part) for part in bpy.app.version)


def _make(module):
    """One chunk from a registry module, the way the frontends make them."""
    chunks = module.create() if module.loaded else module.load()
    chunk = chunks[0]
    chunk._config = ChunkConfig(module=module.module_name)
    return chunk


@pytest.fixture
def view():
    """A two-chunk network -- Reference feeding Transform -- mirrored into a node tree."""
    stage = Usd.Stage.CreateInMemory()
    scene = _Scene(stage)
    registry = chunk_registry.ChunkRegistry()
    registry.initialize(scene, "pytest-blender")
    chunk_registry.ChunkLayerManager().initialize(stage)
    chunk_stage.ChunkStageSync().initialize(stage, scene)
    bg.register()

    # Through the registry, which is what puts chunks/ on sys.path. A bare
    # `import reference` here only worked when some earlier test file had already
    # initialised a registry, so this file errored out when run on its own.
    ref = _make(registry.get_chunk_module("reference"))
    ref.name = "Ref"
    scene.add_chunk(ref)
    move = _make(registry.get_chunk_module("transform"))
    move.name = "Move"
    scene.add_chunk(move)
    move.add_dependency(ref)
    move.get_param("tz").value = 3.0

    # add_chunk routes a context-less chunk into the scene's default chunkgroup, so the
    # graph to read is that group -- not CHUNKS_ROOT, where only the group itself lives.
    context = chunk_stage.get_chunk_prim_path(scene.peek_root_context())
    tree = bpy.data.node_groups.new("test", bg.TREE_ID)
    v = bg.BlenderGraphView(stage, scene, tree=tree, context=context)
    v.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in scene.get_chunks()}
    v.reload()
    chunk_graph.node_clipboard.clear()
    chunk_graph.edge_clipboard.clear()
    return v


def _node(view, label):
    return next(n for n in view.tree.nodes if n.label == label)


def _chunk_nodes(view):
    """The nodes that are chunks the fixture made -- not the Output that reload() wires to
    the end of the chain so the context cooks (see BlenderGraphView.ensure_view), nor a
    view a test made."""
    skip = {bg.node_class_id("view"), bg.node_class_id("output")}
    return [n for n in view.tree.nodes if n.bl_idname not in skip]


def _viewed(view, label="Move"):
    """Press V on `label`: a View wired to it, made the active one. Returns its path.

    A new network gets an Output rather than a view, so a test about views makes one.
    """
    view.set_selection({_node(view, label).name})
    view.create_view_node()
    return next(n.name for n in view.tree.nodes
                if n.bl_idname == bg.node_class_id("view")
                and [str(c.GetPrimPath()) for c in view.prims[n.name].GetAttribute(
                    "inputs:chunk").GetConnections()] == [_node(view, label).name])


def _flush(view):
    """What the one-tick timer does in Blender proper; headless there is no event loop."""
    view.flush()


# ---------------------------------------------------------------------------
# the tree is a view of USD
# ---------------------------------------------------------------------------

def test_the_tree_is_rebuilt_from_usd(view):
    labels = sorted(n.label for n in _chunk_nodes(view))
    assert labels == ["Move", "Ref"]


def test_opening_gives_the_context_an_output(view):
    """A context with neither an Output nor a view cooks nothing, so reload wires an Output
    to the chain's tail and cooks to it (slot 0) -- as every other frontend does on open."""
    outputs = [n for n in view.tree.nodes if n.bl_idname == bg.node_class_id("output")]
    assert len(outputs) == 1
    src = view.prims[outputs[0].name].GetAttribute("inputs:chunk").GetConnections()
    assert [str(c.GetPrimPath()) for c in src] == [_node(view, "Move").name]
    assert view.active_slot() == 0


def test_each_node_gets_its_chunk_type(view):
    assert _node(view, "Move").bl_idname == bg.node_class_id("transform")


def test_the_exec_wire_becomes_a_link(view):
    links = [(link.from_node.label, link.to_node.label, link.to_socket.name)
             for link in view.tree.links]
    assert ("Ref", "Move", "chunk") in links


def test_ports_are_named_for_their_usd_attributes(view):
    move = _node(view, "Move")
    assert "chunk" in move.inputs, "the exec input must exist"
    assert "tz" in move.inputs, "a connectable param must have a port"


# ---------------------------------------------------------------------------
# params bind both ways
# ---------------------------------------------------------------------------

def test_a_param_value_reaches_the_node(view):
    assert _node(view, "Move").tz == pytest.approx(3.0)


def test_editing_the_node_writes_the_param(view):
    """The `update=` callback is the whole point of generating RNA properties rather than
    using ID properties for everything -- without it a node body would be read-only."""
    _node(view, "Move").tz = 9.0
    assert view.chunks[_node(view, "Move").chunk_path].get_param("tz").value == pytest.approx(9.0)


def test_a_float_slider_is_not_an_int_property(view):
    """A Slider declares INT *and* FLOAT (161 = INT|FLOAT|1) because one class serves both,
    and `is_int` is what decides. Testing the flags in the wrong order made every float
    slider an IntProperty, which Blender then refused a float for -- and the symptom was a
    param silently failing to mirror, not an error."""
    _node(view, "Move").tz = 2.5
    assert _node(view, "Move").tz == pytest.approx(2.5)


def test_params_nested_in_a_vector_are_reached(view):
    """Transform keeps tx/ty/tz inside a Vector. Skipping containers rather than recursing
    produced a node with a port for tz and no control for it."""
    names = [p.name for p in chunk_blender.iter_drawable(view.chunks[_node(view, "Move").chunk_path])]
    assert {"tx", "ty", "tz"} <= set(names)


def test_a_vector_is_number_fields_not_a_colour(view):
    """A Vector of Sliders has the type VECTOR|INT|FLOAT|1, which holds every bit of
    COLOR_PICKER (VECTOR|1), so a subset test made it a colour: Duplicate Prim's Translate
    and Transform's Aim Point drew as swatches, clamped to 0-1, and a two- or four-long
    vector (UV Texture's st, Fallback) had no field at all."""
    node = _node(view, "Move")
    prop = type(node).bl_rna.properties["aim_point"]
    assert (prop.type, prop.subtype, prop.array_length) == ("FLOAT", "XYZ", 3)
    node.aim_point = (2.0, -3.0, 150.0)
    aim = view.chunks[node.chunk_path].get_param("aim_point")
    assert aim.value == pytest.approx((2.0, -3.0, 150.0))
    aim.value = (4.0, 5.0, -6.0)
    chunk_blender.sync_to_node(node, view.chunks[node.chunk_path])
    assert tuple(node.aim_point) == pytest.approx((4.0, 5.0, -6.0))

    four = chunk_blender.property_for(chunk.Vector(
        "fallback", "Fallback", param=chunk.Slider(min_value=0.0, max_value=1.0), length=4,
        suffixes="rgba", default_value=(0.0, 0.0, 0.0, 1.0)))
    assert four.function is bpy.props.FloatVectorProperty
    assert (four.keywords["size"], four.keywords["subtype"]) == (4, "NONE")
    assert (four.keywords["min"], four.keywords["max"]) == (0.0, 1.0)
    whole = chunk_blender.property_for(chunk.Vector(
        "cells", "Cells", param=chunk.Slider(is_int=True), length=2, default_value=(1, 1)))
    assert whole.function is bpy.props.IntVectorProperty and whole.keywords["size"] == 2
    colour = chunk_blender.property_for(chunk.ColorPicker("tint", "Tint"))
    assert colour.keywords["subtype"] == "COLOR", "a real colour stays a swatch"


# ---------------------------------------------------------------------------
# the contract verbs
# ---------------------------------------------------------------------------

def test_selection_mirrors_onto_the_chunks(view):
    """The shared operations read the SELECTED bit, not a frontend attribute, so a
    selection kept privately would be invisible to them."""
    move, ref = _node(view, "Move"), _node(view, "Ref")
    view.set_selection({move.name})
    assert [c.name for c in view.selected_chunks()] == ["Move"]
    assert view.chunks[move.chunk_path].has_state(ChunkFlags.State.SELECTED)
    # The negative half, which is where a misspelled unset_state hid: the bit was set and
    # never cleared, so the shared operations saw a selection that only ever grew.
    view.set_selection({ref.name})
    assert not view.chunks[move.chunk_path].has_state(ChunkFlags.State.SELECTED)


def test_selection_mirrors_onto_the_blender_nodes(view):
    view.set_selection({_node(view, "Move").name})
    assert _node(view, "Move").select
    assert not _node(view, "Ref").select


def test_disable_greys_rather_than_hides(view):
    """A disabled chunk stays on the graph. Blender's own mute flag says so, rather than a
    second convention a Blender user would have to learn."""
    view.set_selection({_node(view, "Move").name})
    view.toggle_disable_selected()
    assert _node(view, "Move").mute
    # Toggling back matters as much as toggling: only the disable direction was exercised,
    # so the un-disable branch raised AttributeError for as long as it existed.
    view.toggle_disable_selected()
    assert not _node(view, "Move").mute


def test_copy_uses_the_shared_clipboard(view):
    """Copied here, pasteable in Qt or Flet: the engine's own lists, not a private format."""
    view.set_selection({_node(view, "Move").name})
    view.copy_selection()
    assert [n.module_name for n in chunk_graph.node_clipboard] == ["transform"]


def test_delete_removes_the_chunk(view):
    view.set_selection({_node(view, "Move").name})
    view.delete_selected()
    assert [n.label for n in _chunk_nodes(view)] == ["Ref"]


def test_dive_refuses_a_plain_chunk(view):
    """Keyed on is_chunkgroup, never the CONTEXT flag -- a chunk-in-chunk carries CONTEXT
    too and is an implementation detail, not a subnet."""
    assert not view.can_dive(_node(view, "Move").chunk_path)


def test_no_active_view_reads_as_zero(view):
    view.set_active_slot(0)
    assert view.active_slot() == 0


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

def test_a_node_class_is_generated_per_chunk_type(view):
    """A class per chunk type, built when a node of it is first made: the view's own
    Reference and Transform have one, and an unused type gets one when asked."""
    assert {"reference", "transform"} <= set(bg._generated)
    cls = bg.ensure_chunk_type("prim")
    assert cls is not None and cls.bl_idname == bg.node_class_id("prim")
    assert bg.ensure_chunk_type("prim") is cls


def test_opening_a_network_builds_only_the_types_it_uses(view, monkeypatch):
    """Opening the house network loaded all 115 modules to build every class (~5.6 s of
    6.8); now a rebuild asks only for the types on the graph."""
    asked = []
    real = bg.ensure_chunk_type
    monkeypatch.setattr(bg, "ensure_chunk_type", lambda name: asked.append(name) or real(name))
    view.reload()
    assert set(asked) == {chunk_graph.node_kind(p) for p in view.prims.values()}


def test_the_add_menu_needs_no_node_class(view):
    """Shift+A lists the library from the registry's configs, before any class exists."""
    assert bg.build_add_menu() > 50


def test_a_type_that_cannot_build_is_not_retried_on_every_rebuild(view, monkeypatch):
    calls = []
    module = chunk_registry.ChunkRegistry().get_chunk_module("custom_widget")
    monkeypatch.setattr(bg, "_build_chunk_type", lambda m: calls.append(m) or None)
    bg._failed.discard("custom_widget")
    assert bg.ensure_chunk_type("custom_widget") is None
    assert bg.ensure_chunk_type("custom_widget") is None
    assert len(calls) == 1 and calls[0] is module
    bg._failed.discard("custom_widget")


def test_drawing_asks_the_stage_once_until_it_changes(view):
    """Drawing asked the stage whether each param was held or overridden ~180 times a frame
    on a dozen nodes. The answer is kept until the network's stage changes."""
    param = _node(view, "Move").get_chunk().get_param("tz")
    asked = []
    chunk_blender.clear_draw_cache()
    for _frame in range(3):
        chunk_blender._cached("held", param, lambda p: asked.append(p) or None)
    assert len(asked) == 1
    view.stage.DefinePrim("/Poke")  # any change to the stage
    chunk_blender._cached("held", param, lambda p: asked.append(p) or None)
    assert len(asked) == 2


def test_quitting_does_not_run_chunks_never_used(tmp_path):
    """A discovered chunk module sits in sys.modules as a lazy module. Blender's quit reads
    `__dict__` off every module there, which ran each chunk the session never used --
    display_modes, wanting usdview, printed a traceback on every quit."""
    source = tmp_path / "never_used_chunk.py"
    source.write_text("raise RuntimeError('a chunk nobody used ran on quit')\n")
    spec = importlib.util.spec_from_file_location("never_used_chunk", source)
    spec.loader = importlib.util.LazyLoader(spec.loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # A mapping of its own: the session's real lazy chunk modules must stay for later tests.
    modules = {"never_used_chunk": module, "sys": sys}
    assert addon.forget_unloaded_modules(modules=modules) == 1
    assert modules == {"sys": sys}


def test_the_quit_hook_is_registered(addon_on):
    assert addon.forget_unloaded_modules in bpy.app.handlers.exit_pre


def test_qt_only_chunks_are_skipped_not_fatal():
    """A chunk that imports PySide6 at module level cannot load in Blender (the
    custom_widget example still does). The registry skips a module whose import fails,
    so the add-on degrades rather than refusing to start."""
    assert bg.ensure_chunk_type("custom_widget") is None


def test_uv_checker_loads_without_qt():
    """uv_checker imported Qt for one error popup; Qt is optional there now."""
    assert bg.ensure_chunk_type("uv_checker") is not None


def test_a_chunk_that_only_waited_with_qt_now_loads():
    """rbd_solver imported Qt for one debounce timer; it waits through call_later now."""
    assert bg.ensure_chunk_type("rbd_solver") is not None


def test_call_later_from_a_worker_runs_on_the_main_thread():
    ran = []
    worker = threading.Thread(target=lambda: addon.BlenderScene().call_later(
        lambda: ran.append(threading.get_ident())))
    worker.start()
    worker.join()
    cancel = addon.BlenderScene().call_later(lambda: ran.append("cancelled"))
    cancel()
    addon._run_due_calls()
    assert ran == [threading.get_ident()]


def test_the_material_library_loads_without_qt():
    """AMDMaterialXLibrary's thumbnail grid is Qt, but the chunk is not: without the import
    guard its nodes were missing from a loaded network, and every wire through them too."""
    assert bg.ensure_chunk_type("AMDMaterialXLibrary") is not None


# ---------------------------------------------------------------------------
# the Add menu
# ---------------------------------------------------------------------------

def test_the_add_menu_lists_the_chunk_library():
    """Shift+A has to offer something, or the editor is read-only in practice."""
    assert bg.build_add_menu() > 10


def test_the_menu_is_a_tree_of_registered_blender_menus():
    """Blender resolves a submenu by id when the parent draws, so every id a parent names
    must already be a registered class -- a missing one is a silent empty row."""
    bg.build_add_menu()
    root = bg._menu_classes.get(())
    assert root is not None
    assert root._node["subs"], "the library has categories, so the menu must have submenus"
    for name in root._node["subs"]:
        child = bg._menu_classes.get((name,))
        assert child is not None, f"no menu class for the {name} category"
        assert child.is_registered
        assert child.bl_idname == bg._menu_id((name,))


def test_every_menu_index_resolves_to_an_entry():
    """The operator carries an index, not a module name, because a MenuEntry is a module
    plus its variant presets -- two entries can share a module."""
    bg.build_add_menu()
    seen = []

    def walk(node):
        for _label, index in node["items"]:
            seen.append(bg._menu_entries[index])
        for sub in node["subs"].values():
            walk(sub)

    walk(bg._menu_classes[()]._node)
    assert seen and all(hasattr(e, "create") for e in seen)


def test_adding_from_the_menu_puts_a_node_in_the_tree(view):
    """The whole path an Add click takes, minus the click: entry -> create_chunk ->
    chunk_graph.create_from_entry -> a node in the tree."""
    entry = next(e for e in bg.chunk_graph.menu_entries()
                 if e.module.module_name == "transform")
    before = len(view.tree.nodes)
    view.create_chunk(entry, 5.0, 6.0)
    assert len(view.tree.nodes) == before + 1


def test_adding_from_the_menu_places_the_chunk_at_the_mouse(view, monkeypatch):
    """Shift+A put the chunk at the editor's Add cursor, which only Blender's own Add
    operators move, so it landed wherever that last was: off in a corner, to be found and
    dragged over. Like Blender's Add, it now lands under the mouse and follows it."""
    bg.build_add_menu()
    index = next(i for i, e in enumerate(bg._menu_entries) if e.module.module_name == "transform")
    made, moved = [], []
    monkeypatch.setattr(view, "create_chunk", lambda _entry, x, y: made.append((x, y)))
    monkeypatch.setattr(bg, "active_view", lambda: view)
    monkeypatch.setattr(bg, "_follow_mouse", lambda: moved.append(True), raising=False)
    view.status = ""

    class Space:
        cursor_location = (900.0, 900.0)  # where Blender's own Add last left it

        def cursor_location_from_region(self, x, y):
            self.cursor_location = (x * 2.0, y * 3.0)  # stands in for the View2D

    context = SimpleNamespace(space_data=Space(), region=SimpleNamespace(type="WINDOW"),
                              area=SimpleNamespace(width=1000, height=800))
    event = SimpleNamespace(mouse_region_x=300, mouse_region_y=200)
    op = SimpleNamespace(entry_index=index, report=lambda *_a: None)
    op.execute = lambda ctx: bg.USDCHUNKS_OT_add_node.execute(op, ctx)
    assert bg.USDCHUNKS_OT_add_node.invoke(op, context, event) == {"FINISHED"}
    assert made == [(600.0 / bg._SCALE, 600.0 / bg._SCALE)]
    assert moved == [True], "then follows the mouse until a click"


def test_the_editor_is_named_like_blenders_own():
    """It sits in the editor-type dropdown next to Geometry Node Editor, so it reads like
    one of them rather than like a module name."""
    assert bg.UsdChunksNodeTree.bl_label == "USDChunks Editor"


# ---------------------------------------------------------------------------
# the engine does the work
# ---------------------------------------------------------------------------

def test_grouping_goes_through_the_shared_operation(view):
    """The version that lived here drove itself through dive_into/paste_at/dive_out and
    re-wired the boundary with add_dependency -- a second implementation of what Flet and
    ImGui already shared, and the one that drifted."""
    view.set_selection({_node(view, "Move").name})
    view.group_selection()
    kinds = {n.bl_idname for n in view.tree.nodes}
    assert bg.node_class_id("chunkgroup") in kinds


def test_a_group_shown_that_leaves_the_stage_takes_the_editor_back_up(view):
    """Ctrl+G, Tab into the group, Ctrl+Z: the undo removed the group and the editor stayed
    inside it, empty, with the chunks back one level up and out of sight."""
    outer = view.context
    view.set_selection({_node(view, "Move").name})
    view.group_selection()
    group = next(n.name for n in view.tree.nodes if n.bl_idname == bg.node_class_id("chunkgroup"))
    view.dive_into(group)
    assert view.context == group
    view.stage.RemovePrim(group)  # what the undo does to the group's prim

    view.reload()

    assert view.context == outer
    assert "Ref" in [n.label for n in _chunk_nodes(view)]


def test_a_pasted_param_wire_is_not_forced_to_exec(view):
    """rewire_pasted reads the real ports off the stage. The hand-built PortRefs that stood
    here typed every wire PORT_EXEC, so can_connect rejected each copied param wire and the
    paste silently lost them."""
    view.set_selection({_node(view, "Ref").name, _node(view, "Move").name})
    view.copy_selection()
    view.paste_at(0.0, -300.0)
    labels = [n.label for n in _chunk_nodes(view)]
    assert len(labels) == 4, labels


# ---------------------------------------------------------------------------
# the tree stays honest between reloads
# ---------------------------------------------------------------------------

def _exec_input(view, label):
    prim = view.prims[_node(view, label).name]
    return prim.GetAttribute("inputs:chunk")


def _wire(view, src, dst):
    return next(link for link in view.tree.links
                if link.from_node.label == src and link.to_node.label == dst)


def test_a_cut_wire_disconnects_in_usd(view):
    """NodeTree.update reconciled links in one direction only: a link present was
    connected, a link gone was nothing -- so a wire cut in the editor kept its USD
    connection and came back on the next reload."""
    view.tree.links.remove(_wire(view, "Ref", "Move"))
    view.tree.update()
    assert _exec_input(view, "Move").GetConnections() == []
    view.reload()
    assert not any(link.from_node.label == "Ref" and link.to_node.label == "Move"
                   for link in view.tree.links), "the wire came back"


def test_a_cut_wire_does_not_heal_the_chain(view):
    """A wire the user cut is one wire. Healing would rewire the view past Move to Ref,
    which is what detaching a NODE means, not cutting a wire."""
    view_path = _viewed(view)
    before = list(view.prims[view_path].GetAttribute("inputs:chunk").GetConnections())
    view.tree.links.remove(_wire(view, "Ref", "Move"))
    view.tree.update()
    after = list(view.prims[view_path].GetAttribute("inputs:chunk").GetConnections())
    assert after == before


@pytest.fixture
def loose(view):
    """The view plus X, a Prim chunk with no wires: a node to drop on Ref -> Move."""
    x = _make(chunk_registry.ChunkRegistry().get_chunk_module("prim"))
    x.name = "X"
    view.scene.add_chunk(x)
    x.get_param("primpath_location").value = "/X"
    x.execute()
    view.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in view.scene.get_chunks()}
    view.reload()
    for link in [lk for lk in view.tree.links if "X" in (lk.from_node.label, lk.to_node.label)]:
        view.tree.links.remove(link)
        view.tree.update()
    view.reload()
    assert not any("X" in (lk.from_node.label, lk.to_node.label) for lk in view.tree.links)
    return view


def _drop_on_wire(view, monkeypatch, label="X", src="Ref", dst="Move"):
    """What Blender's own drop of a node on a wire does: A -> B becomes A -> X -> B, made
    in C and reported to update() once (so the links change here with update() held off)."""
    node, wire = _node(view, label), _wire(view, src, dst)
    a_out, b_in = wire.from_socket, wire.to_socket
    monkeypatch.setattr(bg, "_rebuilding", True)
    view.tree.links.remove(wire)
    view.tree.links.new(a_out, node.inputs["chunk"])
    view.tree.links.new(node.outputs["chunk"], b_in)
    monkeypatch.setattr(bg, "_rebuilding", False)
    view.tree.update()


def _sources(prim, attr="inputs:chunk"):
    return [str(c.GetPrimPath()).rsplit("/", 1)[-1] for c in prim.GetAttribute(attr).GetConnections()]


def test_a_node_dropped_on_a_wire_joins_it_through_a_merge(loose, monkeypatch):
    """Blender's drop chained the node into the wire (Ref -> X -> Move). It merges, as the
    Qt graph does: Ref and X -> Merge -> Move, X in the slot that wins."""
    view = loose
    _drop_on_wire(view, monkeypatch)
    move = view.prims[_node(view, "Move").name]
    feeding = _sources(move)
    assert len(feeding) == 1 and feeding[0] != "Ref" and feeding[0] != "X"
    merge = view.stage.GetPrimAtPath(_exec_input(view, "Move").GetConnections()[0].GetPrimPath())
    assert chunk_stage.is_merge_prim(merge)
    slots = [(a.GetName(), _sources(merge, a.GetName())) for a in merge.GetAttributes()
             if a.GetName().startswith("inputs:chunk") and a.GetConnections()]
    assert sorted(s for _n, src in slots for s in src) == ["Ref", "X"]
    assert [src for name, src in sorted(slots)][0] == ["X"], "X takes the strongest slot"


def test_a_node_dropped_on_a_wire_goes_in_it_when_the_preference_says_insert(loose, monkeypatch):
    """Merge suits a node that adds a branch; a node that works on what comes down the
    wire (Isaac Train after a course, a Transform) belongs IN it: Ref -> X -> Move, what
    Blender's own drop does. The add-on preference Node Dropped on a Wire picks Insert."""
    view = loose
    monkeypatch.setattr(bg, "drop_on_wire", "INSERT", raising=False)
    _drop_on_wire(view, monkeypatch)
    assert _sources(view.prims[_node(view, "Move").name]) == ["X"]
    assert _sources(view.prims[_node(view, "X").name]) == ["Ref"]
    assert not any(chunk_stage.is_merge_prim(p) for p in view.stage.Traverse()), "no Merge made"


def test_a_merged_drop_survives_another_update_before_the_reload(loose, monkeypatch):
    """Blender may call update() again before the deferred reload; with the model stale it
    saw Ref -> Move missing from the tree and cut Move's input, Merge and all."""
    view = loose
    _drop_on_wire(view, monkeypatch)
    feeding = _sources(view.prims[_node(view, "Move").name])
    view.tree.update()
    view.tree.update()
    assert _sources(view.prims[_node(view, "Move").name]) == feeding
    view.reload()
    merge_nodes = [n for n in view.tree.nodes if n.name.rsplit("/", 1)[-1] == feeding[0]]
    assert merge_nodes, "the Merge is on the graph after the reload"
    assert _wire(view, merge_nodes[0].label, "Move")


def test_an_ordinary_new_link_is_still_just_a_link(loose):
    """Only the drop's exact shape merges: wiring X into Move's input by hand connects."""
    view = loose
    view.tree.links.remove(_wire(view, "Ref", "Move"))
    view.tree.update()
    view.tree.links.new(_node(view, "X").outputs["chunk"], _node(view, "Move").inputs["chunk"])
    view.tree.update()
    assert _sources(view.prims[_node(view, "Move").name]) == ["X"]


def test_update_with_nothing_changed_schedules_no_reload(view, monkeypatch):
    """Blender calls NodeTree.update for every node PROPERTY change, i.e. on each tick of
    a slider drag. Connecting every link on every call re-authored each wire, reported a
    change, and scheduled a reload that recreated every node (selected) mid-drag."""
    scheduled = []
    monkeypatch.setattr(bpy.app.timers, "register",
                        lambda fn, **kw: scheduled.append(fn))
    view.tree.update()
    assert scheduled == []
    # The other direction still works: a cut wire is a change. (links.remove fires
    # update() on its own as well; until the reload runs, every call sees the gap.)
    view.tree.links.remove(_wire(view, "Ref", "Move"))
    view.tree.update()
    assert scheduled


def test_a_reload_keeps_the_editors_selection(view):
    """nodes.new() hands back a selected node, so a rebuild used to leave the whole
    graph selected. The tree's selection is read first and put back."""
    for node in view.tree.nodes:
        node.select = node.label == "Move"
    view.reload()
    assert [n.label for n in view.tree.nodes if n.select] == ["Move"]
    assert [c.name for c in view.selected_chunks()] == ["Move"]


def test_diving_does_not_carry_the_outer_selection_in(view):
    """The tree still holds the outer nodes when a dive reloads; adopting their selection
    would leave outer chunks flagged SELECTED where the inner graph's X could reach them."""
    view.set_selection({_node(view, "Move").name})
    view.group_selection()
    group = next(n for n in view.tree.nodes if n.bl_idname == bg.node_class_id("chunkgroup"))
    group.select = True
    view.dive_into(group.name)
    assert view.selected_chunks() == []
    assert not any(n.select for n in view.tree.nodes)


def test_a_native_duplicate_never_aliases_the_original(view):
    """Blender's duplicate copies every RNA property, chunk_path included, so the copy
    edited and wired the ORIGINAL prim. copy() blanks it; the chunk verbs (Shift+D is
    bound to duplicate_selection) are how a real duplicate is made."""
    original = _node(view, "Move")
    dup = view.tree.nodes.new(original.bl_idname)
    dup.copy(original)
    assert dup.chunk_path == ""
    assert dup.get_chunk() is None


def test_a_param_change_reaches_the_node_without_a_reload(view):
    """sync_to_node ran only inside a rebuild, so an output a cook filled in -- or any
    value changed from the chunk side -- sat stale on the node until something else
    happened to reload the whole graph."""
    move = view.chunks[_node(view, "Move").name]
    move.get_param("tz").value = 5.0
    assert _node(view, "Move").tz == pytest.approx(3.0), "not yet: flush is one tick later"
    _flush(view)
    assert _node(view, "Move").tz == pytest.approx(5.0)


def test_a_stale_chunk_gets_the_amber_header(view):
    move = view.chunks[_node(view, "Move").name]
    assert tuple(_node(view, "Move").color) == pytest.approx(bg._NODE_HEADER_COLOR)
    move.set_state(ChunkFlags.State.STALE)
    _flush(view)
    assert tuple(_node(view, "Move").color) == pytest.approx(bg._STALE_HEADER_COLOR)
    move.unset_state(ChunkFlags.State.STALE)
    _flush(view)
    assert tuple(_node(view, "Move").color) == pytest.approx(bg._NODE_HEADER_COLOR)


def test_a_failed_chunk_gets_a_red_header_over_the_amber_one(view):
    move = view.chunks[_node(view, "Move").name]
    move.set_state(ChunkFlags.State.STALE | ChunkFlags.State.FAILED)
    _flush(view)
    assert tuple(_node(view, "Move").color) == pytest.approx(bg._FAILED_HEADER_COLOR)
    move.unset_state(ChunkFlags.State.FAILED)
    _flush(view)
    assert tuple(_node(view, "Move").color) == pytest.approx(bg._STALE_HEADER_COLOR)


def test_collapse_is_the_state_bit_shown_as_blenders_hide(view):
    """One direction for the lot, groups and views skipped; node.hide follows the bit so a
    collapse survives a reload and one made in Qt shows here."""
    # A view is created collapsed (it has no body), so Blender draws it hidden from the
    # start; what matters is that a sweep leaves it exactly as it was.
    view_path = _viewed(view)
    view_hidden = view.tree.nodes[view_path].hide
    view.set_selection(set())
    view.collapse_selected_or_all()
    for label in ("Ref", "Move"):
        assert view.chunks[_node(view, label).name].has_state(ChunkFlags.State.COLLAPSED)
        assert _node(view, label).hide
    assert view.tree.nodes[view_path].hide == view_hidden
    view.reload()
    assert _node(view, "Move").hide
    view.collapse_selected_or_all()
    assert not _node(view, "Move").hide


def _shown(sockets):
    return [s for s in sockets if not s.hide and s.port_type != chunk_graph.PORT_EXEC]


def test_a_collapsed_node_shows_its_wired_sockets_and_a_plus_each_side(view):
    """As in every frontend (chunk_graph.collapsed_ports): Blender would otherwise draw
    every unlinked socket down the collapsed node's ends."""
    move = _node(view, "Move")
    assert move.inputs[bg._PLUS].hide and move.outputs[bg._PLUS].hide, "open: no +"

    view.set_selection({move.name})
    view.collapse_selected_or_all()
    move = _node(view, "Move")

    assert [s.name for s in _shown(move.inputs)] == [bg._PLUS]
    assert [s.name for s in _shown(move.outputs)] == [bg._PLUS]
    view.collapse_selected_or_all()
    assert len(_shown(_node(view, "Move").inputs)) > 1, "open again: every param's socket"


def test_blenders_own_collapse_arrow_opens_and_folds_the_params(view):
    """The arrow in a node's header sets node.hide and nothing else. The chunk stayed
    COLLAPSED, its param sockets stayed folded, and the node opened with no sliders in it."""
    view.set_selection({_node(view, "Move").name})
    view.collapse_selected_or_all()
    move = _node(view, "Move")
    chunk = view.chunks[move.name]

    move.hide = False  # what a click on the arrow does
    assert bg.follow_hide_toggles(view)
    move = _node(view, "Move")
    assert not chunk.has_state(ChunkFlags.State.COLLAPSED)
    assert len(_shown(move.inputs)) > 1, "open: every param's socket"
    _flush(view)  # the tick between two clicks
    assert not _node(view, "Move").hide

    move = _node(view, "Move")
    move.hide = True
    assert bg.follow_hide_toggles(view)
    move = _node(view, "Move")
    assert chunk.has_state(ChunkFlags.State.COLLAPSED)
    assert [s.name for s in _shown(move.inputs)] == [bg._PLUS]
    view.reload()
    assert _node(view, "Move").hide, "folded with the arrow survives a reload"


def test_f2_renames_the_chunk_and_the_name_survives_a_rebuild(view):
    """F2 sets node.label and nothing else. The chunk kept its name, so the next reload
    drew the old name again and a save kept it."""
    _flush(view)
    _node(view, "Move").label = "Lift"

    assert bg.follow_renames(view)

    assert "Lift" in [c.name for c in view.scene.get_chunks()]
    view.reload()
    assert sorted(n.label for n in _chunk_nodes(view)) == ["Lift", "Ref"]
    lift = view.prims[_node(view, "Lift").name]
    ref = view.prims[_node(view, "Ref").name]
    assert lift.GetAttribute("inputs:chunk").GetConnections() == [ref.GetPath().AppendProperty("outputs:chunk")], \
        "still wired below Ref"


def test_an_emptied_label_is_put_back_not_taken_as_a_name(view):
    _flush(view)
    _node(view, "Move").label = ""

    assert not bg.follow_renames(view)

    assert "Move" in [c.name for c in view.scene.get_chunks()]
    assert sorted(n.label for n in _chunk_nodes(view)) == ["Move", "Ref"]


def test_a_collapse_from_the_model_is_not_taken_back_before_the_tree_catches_up(view):
    """A collapse made on the chunk (a script, undo) reaches node.hide on the next flush.
    Until then the two disagree, and that is the tree lagging, not the arrow: the poll must
    not undo it."""
    move = _node(view, "Move")
    chunk = view.chunks[move.name]
    chunk.set_state(ChunkFlags.State.COLLAPSED)
    assert not _node(view, "Move").hide, "precondition: the tree has not caught up yet"
    assert not bg.follow_hide_toggles(view)
    assert chunk.has_state(ChunkFlags.State.COLLAPSED)
    _flush(view)
    assert _node(view, "Move").hide


def test_the_add_ons_poll_follows_the_collapse_arrow(view, monkeypatch):
    """The arrow has no callback of its own, so the add-on's 0.1 s poll is what notices it."""
    seen = []
    monkeypatch.setattr(bg, "follow_hide_toggles", lambda v=None: seen.append(v))
    addon._poll_new_trees()
    assert seen


def test_a_link_to_a_plus_is_taken_out_and_picked_as_a_param(view):
    """The link is not a wire until a param is picked: update() removes it, and join()
    asks (headless, the pick waits in pending_pick; Blender proper shows a search)."""
    ref, move = _node(view, "Ref"), _node(view, "Move")
    view.set_selection({move.name})
    view.collapse_selected_or_all()
    ref, move = _node(view, "Ref"), _node(view, "Move")
    ref_path = ref.name  # read now: the reload after connecting makes new node objects
    out = next(s for s in ref.outputs if s.port_type == chunk_graph.PORT_STRING)

    view.tree.links.new(out, move.inputs[bg._PLUS])
    view.tree.update()
    assert not any(link.to_socket.name == bg._PLUS for link in view.tree.links)

    view.join(bg._plus_or_port(view, ref, out, is_input=False), chunk_graph.PlusRef(move.name, True))
    choices, _other = view.pending_pick
    assert choices and all(r.is_input and r.port_type == chunk_graph.PORT_STRING for r in choices)
    view.choose(choices[0])
    attr = view.stage.GetAttributeAtPath(Sdf.Path(choices[0].attr_path))
    assert [str(c.GetPrimPath()) for c in attr.GetConnections()] == [ref_path]


def test_an_exec_wire_dropped_on_a_plus_chains_the_node(view):
    """A collapsed node's chunk port and its "+" are two 9 px sockets 1 px apart at Home
    zoom. A node-to-node wire that landed on the "+" said "nothing there takes that wire";
    now it chains the node, the one thing an exec wire can mean there."""
    view.set_selection({_node(view, "Move").name})
    view.collapse_selected_or_all()
    ref, move = _node(view, "Ref"), _node(view, "Move")
    ref_path, move_path = ref.name, move.name
    exec_in = bg._port_ref_named(view, move_path, "chunk", is_input=True)   # the exec port's socket
    chunk_graph.disconnect(view.stage, exec_in, view.prims, view.chunks, heal=False)
    attr = view.stage.GetAttributeAtPath(Sdf.Path(exec_in.attr_path))
    assert not attr.GetConnections()

    view.join(bg._port_ref_named(view, ref_path, "chunk", is_input=False),
              chunk_graph.PlusRef(move_path, True))

    assert view.pending_pick is None
    assert "nothing" not in (view.status or "")
    assert [str(c.GetPrimPath()) for c in attr.GetConnections()] == [ref_path]


def test_a_chunk_deleted_behind_the_frontends_back_leaves_the_tree(view):
    """The CLI, another frontend, undo: none of them go through delete_selected. The
    CHUNK_DELETED notice schedules the rebuild instead."""
    move = view.chunks[_node(view, "Move").name]
    chunk_graph.delete_chunks([move])
    assert view._reload_pending
    _flush(view)
    assert [n.label for n in _chunk_nodes(view)] == ["Ref"]


def test_a_replaced_view_ignores_notices(view):
    """The notice connections are global. A view that another network replaced must not
    keep rebuilding a tree nobody is looking at -- id() reuse means its chunk table can
    match chunks that are not its own."""
    other = bg.BlenderGraphView(view.stage, view.scene, tree=None, context=view.context)
    assert bg.active_view() is other
    move = view.chunks[_node(view, "Move").name]
    move.get_param("tz").value = 9.0
    assert not view._dirty


# ---------------------------------------------------------------------------
# views, groups, locks: what Qt shows, shown here
# ---------------------------------------------------------------------------

def test_the_active_view_is_orange_and_an_inactive_one_dim(view):
    view_path = _viewed(view)
    assert tuple(view.tree.nodes[view_path].color) == pytest.approx(bg._VIEW_ACTIVE_COLOR)
    view.set_active_slot(0)
    assert tuple(view.tree.nodes[view_path].color) == pytest.approx(bg._VIEW_INACTIVE_COLOR)


def test_create_view_node_wires_the_selection_and_activates_it(view):
    # The path, not the node: create_view_node rebuilds the tree, and a bpy node held
    # across a rebuild is a wrapper over memory Blender reuses for a different node.
    first = _viewed(view)
    ref_path = _node(view, "Ref").name
    view.set_selection({ref_path})
    view.create_view_node()
    views = [n for n in view.tree.nodes if n.bl_idname == bg.node_class_id("view")]
    assert len(views) == 2
    made = next(n for n in views if n.name != first)
    src = view.prims[made.name].GetAttribute("inputs:chunk").GetConnections()
    assert [str(c.GetPrimPath()) for c in src] == [ref_path]
    assert view.active_slot() == 2
    assert tuple(made.color) == pytest.approx(bg._VIEW_ACTIVE_COLOR)
    assert tuple(_node(view, "View2").color) == pytest.approx(bg._VIEW_INACTIVE_COLOR)


def test_a_chunkgroup_gets_the_group_header(view):
    view.set_selection({_node(view, "Move").name})
    view.group_selection()
    group = next(n for n in view.tree.nodes if n.bl_idname == bg.node_class_id("chunkgroup"))
    assert tuple(group.color) == pytest.approx(bg._GROUP_HEADER_COLOR)


def test_locked_is_a_def_from_a_layer_that_is_not_the_edit_target(tmp_path):
    """Qt's rule, verbatim. A prim DEFINED by a sublayer is locked while the edit target
    is the root, and not once the target is that layer.

    A def, not a bare over: node collection is Usd.PrimIsDefined, so an over-only prim is
    never a node to lock in the first place, and requiring the def is what lets a chunk
    that merely has composed-in children -- a Reference hosting a network -- stay this
    graph's own node (chunk_utils.composed_in_from).
    """
    stage = Usd.Stage.CreateInMemory()
    layer = Sdf.Layer.CreateNew(str(tmp_path / "referenced.usda"))
    spec = Sdf.CreatePrimInLayer(layer, "/chunks/Ref")
    spec.specifier = Sdf.SpecifierDef
    layer.Save()
    stage.GetRootLayer().subLayerPaths.append(layer.identifier)
    prim = stage.GetPrimAtPath("/chunks/Ref")
    assert bg._is_locked(stage, prim)
    stage.SetEditTarget(Usd.EditTarget(layer))
    assert not bg._is_locked(stage, prim)


def test_a_chunk_defined_here_is_not_locked_by_what_composes_beneath_it(tmp_path):
    """The host case: its own def is local, the network's group composes in under it."""
    stage = Usd.Stage.CreateInMemory()
    layer = Sdf.Layer.CreateNew(str(tmp_path / "network.usda"))
    group = Sdf.CreatePrimInLayer(layer, "/chunks/Group")
    group.specifier = Sdf.SpecifierDef
    child = Sdf.CreatePrimInLayer(layer, "/chunks/Group/Inner")
    child.specifier = Sdf.SpecifierDef
    layer.Save()
    host = stage.DefinePrim("/chunks/Host")
    host.GetReferences().AddReference(layer.identifier, "/chunks/Group")
    assert not bg._is_locked(stage, host)
    assert bg._is_locked(stage, stage.GetPrimAtPath("/chunks/Host/Inner"))


def test_a_locked_node_is_amber_and_keeps_its_position(view):
    """Blender cannot refuse a drag, so a locked node's dragged position is dropped on
    write-back and auto-layout is told not to move it."""
    ref = _node(view, "Ref")
    view.locked = {ref.name}
    view.apply_node_state(ref, view.prims[ref.name], view.chunks[ref.name])
    assert tuple(ref.color) == pytest.approx(bg._LOCKED_HEADER_COLOR)
    before = chunk_graph.node_position(view.prims[ref.name])
    ref.location = (999.0, 999.0)
    view.pull_positions_from_tree()
    assert chunk_graph.node_position(view.prims[ref.name]) == before
    view.set_selection(set())
    view.auto_layout()
    assert chunk_graph.node_position(view.prims[ref.name]) == before


# ---------------------------------------------------------------------------
# positions: USD units, scaled for Blender's bigger nodes
# ---------------------------------------------------------------------------

def test_positions_are_scaled_in_and_unscaled_on_the_way_out(view):
    """A position in USD is a Qt scene pixel. Blender's nodes are bigger, so the tree
    shows them _SCALE apart -- and writes them back divided, so Qt sees Qt spacing."""
    ref = _node(view, "Ref")
    usd_x, usd_y = chunk_graph.node_position(view.prims[ref.name])
    assert tuple(ref.location) == pytest.approx((usd_x * bg._SCALE, usd_y * bg._SCALE))
    ref.location = (500.0, -250.0)
    view.pull_positions_from_tree()
    assert chunk_graph.node_position(view.prims[ref.name]) == pytest.approx(
        (500.0 / bg._SCALE, -250.0 / bg._SCALE))


def test_layout_uses_the_drawn_size_when_there_is_one(view):
    """node.dimensions is zero until the editor draws the node (always, headless), so the
    engine default stands in; once drawn, the real size is what the layout spaces by."""
    ref = _node(view, "Ref")
    assert view._node_size(ref.name) == chunk_graph.node_size(view.prims[ref.name])


# ---------------------------------------------------------------------------
# hidden groups hide, list rows edit
# ---------------------------------------------------------------------------

def _add(view, module_name):
    """Add one more chunk of `module_name` to the fixture scene; return its node."""
    chunk = _make(chunk_registry.ChunkRegistry().get_chunk_module(module_name))
    view.scene.add_chunk(chunk)
    view.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in view.scene.get_chunks()}
    view.reload()
    return view.tree.nodes[chunk_stage.get_chunk_prim_path(chunk)]


class _Layout:
    """Stands in for a bpy UILayout (there is none headless) and records what is drawn."""

    def __init__(self):
        self.calls = []
        self.active = True
        self.alert = False

    def row(self, **_kw):
        return self

    column = row

    def label(self, text="", **_kw):
        self.calls.append(("label", text))

    def prop(self, _data, key, **kw):
        self.calls.append(("prop", key, kw.get("text")))

    def operator(self, idname, **_kw):
        self.calls.append(("operator", idname))
        return type("Op", (), {})()

    def separator(self, **_kw):
        self.calls.append(("separator",))

    def panel(self, idname, default_closed=False):
        """(header, body), body None while folded, as UILayout.panel returns."""
        self.calls.append(("panel", idname))
        return self, None if default_closed else self


def test_the_sidebar_lists_params_in_the_chunks_order_with_its_groups(view):
    """Blender's sidebar (Node > Properties) draws the node body, then each input socket.
    The body has the buttons and the sockets the fields, so every button came first and
    the fields after, away from the ones they use, and a chunk's groups had no header.
    draw_buttons_ext, which the sidebar draws instead, lists them as the chunk does."""
    node = _node(view, "Move")
    view.chunks[node.chunk_path].get_param("pivot_grp").unset_state(ChunkFlags.State.COLLAPSED)
    region = type("Region", (), {"type": "UI"})()
    sidebar = type("Context", (), {"region": region})()

    layout = _Layout()
    node.draw_buttons_ext(sidebar, layout)
    calls = layout.calls
    fields = [c[1] for c in calls if c[0] == "prop"]
    assert fields[:4] == ["primpath_location", "tx", "ty", "tz"], fields
    assert "rx" not in fields, "a folded group's fields stay folded"
    assert ("panel", "USDCHUNKS_translate_grp") in calls
    assert calls[calls.index(("panel", "USDCHUNKS_translate_grp")) + 1] == ("label", "Translate")
    button = calls.index(("operator", "usd_chunks.param_button"))
    assert calls.index(("panel", "USDCHUNKS_pivot_grp")) < button
    assert button > max(i for i, c in enumerate(calls) if c[0] == "prop" and c[1] == "tz")

    socket = _Layout()
    node.inputs["tx"].draw(sidebar, socket, node, "X")
    assert socket.calls == [], "drawn once, by the body, not again on its socket"

    # A wired param has no field: the wire holds its value, as on the node.
    ref = _node(view, "Ref")
    out = next(s for s in ref.outputs if s.port_type == chunk_graph.PORT_STRING)
    view.tree.links.new(out, node.inputs["primpath_location"])
    view.tree.update()
    node = _node(view, "Move")
    assert node.inputs["primpath_location"].is_linked
    layout = _Layout()
    node.draw_buttons_ext(sidebar, layout)
    fields = [c[1] for c in layout.calls if c[0] == "prop"]
    assert "primpath_location" not in fields and "tx" in fields, fields


def test_a_label_param_is_drawn_as_its_text_not_a_field(view):
    """A Label is a read-only line (the House's "8.5 x 4.7 m · Hip roof" readout, a status).
    Qt shows its text. Blender drew an editable text field captioned with the param's own
    label, so the readout read "not built ... | 8.5 x 4.7 m" and could be typed into."""
    node = _add(view, "house")
    readout = node.get_chunk().get_param("readout")
    readout.value = "8.5 x 4.7 m · Hip roof\n19 windows"
    layout = _Layout()
    assert chunk_blender.draw_param(node, layout, readout)
    # One Blender label per line: a label draws a single line.
    assert layout.calls == [("label", "8.5 x 4.7 m · Hip roof"), ("label", "19 windows")]

    readout.value = ""
    layout = _Layout()
    assert not chunk_blender.draw_param(node, layout, readout), "nothing to read: no row"
    assert layout.calls == []


def test_a_hidden_groups_params_are_hidden_with_it(view):
    """mesh keeps cube, tube and grid groups and shows the one its menu names. The
    params inside carry no HIDDEN bit of their own, so reading only theirs drew every
    group's fields at once and the Mesh Type menu visibly did nothing."""
    node = _add(view, "mesh")
    chunk = node.get_chunk()
    shown = [p.name for p in chunk_blender.iter_drawable(chunk)]
    assert shown == ["prim_path", "mesh_type", "cache_result"], shown  # the cook cache's toggle
    assert node.inputs["dimx1"].hide and node.inputs["dimx"].hide
    node.mesh_type = "grid"
    _flush(view)
    assert chunk.get_param("mesh_type").value == "grid"
    assert not node.inputs["dimx1"].hide, "the grid group's socket stays folded"
    assert node.inputs["dimx"].hide, "the cube group's socket unfolded"
    assert "dimx1" in [p.name for p in chunk_blender.iter_drawable(chunk)]


def test_the_write_guard_is_released_after_a_mirror(view):
    """sync_to_node takes the guard per param and must give it back: a leaked entry
    silently blocks every later edit of that param from the node."""
    _add(view, "mesh")
    assert not chunk_blender._writing


def test_list_rows_are_per_row_properties(view):
    """A ListGroup's rows share the template's param NAMES, so one RNA property per name
    reached the template and no row -- a Scatter's prototype could never be set. Rows
    are ID properties keyed list.row.param, resolved through get_indexed_param."""
    node = _add(view, "scatter_points")
    chunk = node.get_chunk()
    assert not hasattr(node, "proto_path"), "the template must not be an RNA property"
    assert "prototypes.0.proto_path" in node.keys()
    node["prototypes.0.proto_path"] = "/House"
    chunk_blender.sync_lofted(node, chunk)  # what the next draw does
    protos = chunk.get_param("prototypes")
    assert protos.get_indexed_param("proto_path", 0).value == "/House"
    assert chunk_blender.resolve_key(chunk, "prototypes.0.proto_path") is \
        protos.get_indexed_param("proto_path", 0)
    assert chunk_blender.prop_key(protos.get_indexed_param("proto_scale", 0)) == \
        "prototypes.0.proto_scale"


def test_growing_a_list_seeds_the_new_rows_properties(view):
    node = _add(view, "scatter_points")
    path = node.name
    node.get_chunk().get_param("prototypes").size = 2
    _flush(view)  # PARAM_ADDED asked for a rebuild
    node = view.tree.nodes[path]
    assert "prototypes.1.proto_path" in node.keys()


def test_a_list_rows_socket_labels_rather_than_edits(view):
    """The row's field lives in its row box with the row's other fields, not up on the
    socket where only row 0 could ever be shown."""
    node = _add(view, "scatter_points")
    socket = node.inputs["proto_path"]
    param = bg.socket_param(socket, node)
    assert param is not None
    assert not bg.socket_draws_value(socket, param)


# ---------------------------------------------------------------------------
# the add-on: keys route to the chunk verbs, undo re-derives the tree
# ---------------------------------------------------------------------------

def test_opening_a_file_through_the_addon_loads_each_chunk_once(tmp_path):
    """ChunkStageSync.initialize loads the file itself; the second load_chunks that
    followed it made a copy of every chunk (Reference -> Reference8, View1 -> View11),
    laid out in a row off to the right -- reported as "the file's positions are wrong"."""
    path, context = make_network(tmp_path / "addon.usda")
    tree = bpy.data.node_groups.new("addon", bg.TREE_ID)
    addon._open_stage(Usd.Stage.Open(path), context_path=context, tree=tree)
    view = addon.get_view()
    assert len(chunk_prims(view.stage)) == 4, chunk_prims(view.stage)
    assert len(view.tree.nodes) == 3  # two transforms and the view

def test_every_bound_key_is_a_registered_chunk_operator():
    """X, Shift+D, Ctrl+C/X/V and M have stock node operators that edit only the bpy
    tree. The add-on binds the same keys to the chunk verbs, so the model moves too."""
    registered = set(addon._CLASSES) | set(bg._CLASSES)
    bound = {op for op, _key, _mods, _props in addon._KEYS}
    assert all(op in registered for op in bound)
    idnames = {op.bl_idname for op in bound}
    for verb in ("delete", "duplicate", "copy", "cut", "paste", "toggle_disable",
                 "collapse", "group", "create_view", "auto_layout", "set_view_slot"):
        assert "usd_chunks." + verb in idnames, verb


def test_undo_re_derives_the_tree_from_usd(view):
    """What Blender's undo does to the tree -- here, a node it takes away -- is not what
    the model says, and the model wins."""
    view.tree.nodes.remove(_node(view, "Move"))
    assert "Move" not in [n.label for n in view.tree.nodes]
    addon._on_undo(None)
    assert "Move" in [n.label for n in view.tree.nodes]


# ---------------------------------------------------------------------------
# hosted networks: a Reference pointed at a saved network is a subnet here too
# ---------------------------------------------------------------------------

@pytest.fixture
def hosted(view, tmp_path):
    """The fixture's own graph published to a file and hosted by a fresh Reference: the
    sequence/shot shape, built with the frontend's own verbs."""
    network = str(tmp_path / "seq.usda")
    chunk_stage.export_chunks(view.scene, network)
    registry = chunk_registry.ChunkRegistry()
    host = _make(registry.get_chunk_module("reference"))
    host.name = "Room"
    view.scene.add_chunk(host)
    host.get_param("file_path").value = network
    host.execute()
    view.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in view.scene.get_chunks()}
    view.reload()
    return view, host, network


def test_a_host_is_diveable(hosted):
    view, host, _ = hosted
    path = chunk_stage.get_chunk_prim_path(host)
    assert chunk_stage.is_subnet(host)
    assert view.can_dive(path)


def test_a_host_is_not_locked_but_its_contents_are(hosted):
    """The lock rule read the prim stack across the arc, so the host -- which has the
    network's group under its own prim -- looked foreign and could not be dragged."""
    view, host, _ = hosted
    host_path = chunk_stage.get_chunk_prim_path(host)
    assert host_path not in view.locked
    view.dive_into(host_path)
    assert view.prims, "the network's chunks are the graph now"
    assert all(p in view.locked for p in view.prims
               if not chunk_stage.is_view_chunk(view.chunks[p])), view.locked


def test_a_host_wears_the_group_colour(hosted):
    view, host, _ = hosted
    node = next(n for n in view.tree.nodes
                if n.name == chunk_stage.get_chunk_prim_path(host))
    assert tuple(round(c, 3) for c in node.color) == tuple(round(c, 3) for c in bg._GROUP_HEADER_COLOR)


def test_an_inner_edit_is_an_override_the_frontend_can_see_and_revert(hosted):
    view, host, network = hosted
    host_path = chunk_stage.get_chunk_prim_path(host)
    view.dive_into(host_path)
    inner = next(c for p, c in view.chunks.items()
                 if p.startswith(host_path + "/") and c.name == "Move")
    param = inner.get_param("tz")
    assert param.value == 3.0
    assert chunk_stage.param_override_source(param) is None

    param.value = 8.0
    assert chunk_stage.param_override_source(param) == Sdf.Layer.Find(network)

    chunk_stage.revert_param_override(param)
    assert param.value == 3.0
    assert chunk_stage.param_override_source(param) is None
    assert not Sdf.Layer.Find(network).dirty


def test_localise_turns_a_host_into_a_chunkgroup(hosted):
    view, host, network = hosted
    host_path = chunk_stage.get_chunk_prim_path(host)
    group = chunk_stage.localise_network(host)
    assert group is not None and chunk_stage.is_chunkgroup(group)
    assert not chunk_stage.is_network_host(group)
    assert not view.stage.GetPrimAtPath(host_path).HasAuthoredReferences()


def test_publish_makes_a_group_host_its_own_file(view, tmp_path):
    out = str(tmp_path / "published.usda")
    group = view.scene.peek_root_context()
    chunk_stage.publish_network(group, out)
    assert view.stage.GetPrimAtPath(chunk_stage.get_chunk_prim_path(group)).HasAuthoredReferences()
    saved = Sdf.Layer.FindOrOpen(out)
    assert saved.GetAttributeAtPath(f"/chunks/{group.name}.info:chunkType").default == "chunkgroup"


def test_the_verbs_are_wired_to_operators_that_get_registered():
    """The sidebar's Publish/Localise and the revert arrow beside an overridden field are
    operator classes in the add-on's registration tuples, under the bl_idnames the panel
    and chunk_blender.draw_param name -- an operator missing from _CLASSES draws a button
    that reports "unknown operator" when clicked."""
    assert addon.USDCHUNKS_OT_publish_network in addon._CLASSES
    assert addon.USDCHUNKS_OT_localise_network in addon._CLASSES
    assert bg.USDCHUNKS_OT_revert_override in bg._CLASSES
    assert bg.USDCHUNKS_OT_revert_override.bl_idname == "usd_chunks.revert_override"
    assert addon.USDCHUNKS_OT_publish_network.bl_idname == "usd_chunks.publish_network"
    assert addon.USDCHUNKS_OT_localise_network.bl_idname == "usd_chunks.localise_network"


# ---------------------------------------------------------------------------
# viewport handles: the host half of docs/gizmo-host-contract.md
# ---------------------------------------------------------------------------

from usd_chunks.gizmo import runtime as chunk_gizmo  # noqa: E402
from usd_chunks.frontends.blender.addon import gizmos as gz  # noqa: E402
from usd_chunks.frontends.blender.addon import viewport as vp  # noqa: E402


@pytest.fixture
def driven(view):
    """A Cube placed by a Prim chunk and moved by a Transform chunk -- the shape a
    transform handle is declared on."""
    registry = chunk_registry.ChunkRegistry()
    maker = _make(registry.get_chunk_module("prim"))
    maker.name = "Maker"
    view.scene.add_chunk(maker)
    maker.get_param("prim_type").value = "Cube"
    # Its own path: the view fixture's Move transform targets the default /prim, and two
    # transform chunks on one prim put Move's handle first.
    maker.get_param("primpath_location").value = "/Driven"
    maker.execute()
    target = maker.get_param("primpath_location").value
    xf = _make(registry.get_chunk_module("transform"))
    xf.name = "Place"
    view.scene.add_chunk(xf)
    xf.add_dependency(maker)
    xf.get_param("primpath_location").value = target
    xf.execute()
    view.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in view.scene.get_chunks()}
    return view, xf, view.stage.GetPrimAtPath(target)


def _desc(prim):
    return next(d for d in chunk_gizmo.resolve_gizmos(prim) if d.type == "transform")


def test_a_driven_prim_offers_a_transform_handle(driven):
    view, xf, prim = driven
    descs = gz._visible_descs(prim, view)
    assert [d.type for d in descs] == ["transform"]
    assert str(descs[0].chunk_prim) == chunk_stage.get_chunk_prim_path(xf)


def test_handles_are_filtered_to_one_chunk(driven):
    """Two transform chunks on one prim must not both be driven by one gesture."""
    view, xf, prim = driven
    second = _make(chunk_registry.ChunkRegistry().get_chunk_module("transform"))
    second.name = "Place2"
    view.scene.add_chunk(second)
    second.add_dependency(xf)
    second.get_param("primpath_location").value = str(prim.GetPath())
    second.execute()
    assert len(chunk_gizmo.resolve_gizmos(prim)) > 1
    assert len({d.chunk_prim for d in gz._visible_descs(prim, view)}) == 1


def _components(translate=(0.0, 0.0, 0.0), rotate=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
    return {"translate": list(translate), "rotate": list(rotate), "scale": list(scale)}


def test_a_gesture_writes_the_params_and_moves_the_prim(driven):
    view, xf, prim = driven
    desc = gz.placement_desc(prim, view)
    gz.write_components(desc, xf, _components(translate=(0.0, 4.0, 0.0)))
    assert xf.get_param("ty").value == 4.0
    moved = UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation()
    assert (moved[0], moved[1], moved[2]) == (0.0, 4.0, 0.0)


def test_a_rotate_gesture_leaves_translate_alone(driven):
    """All three components go back together, so the two a gesture is not touching are the
    ones the chunk already had rather than zero."""
    view, xf, prim = driven
    desc = gz.placement_desc(prim, view)
    gz.write_components(desc, xf, _components(translate=(3.0, 0.0, 0.0)))
    start = {k: gz._current(xf, k) for k in ("translate", "rotate", "scale")}
    start["rotate"] = gz.rotated(start["rotate"], "Z", 1.5707963)
    gz.write_components(desc, xf, start)
    assert xf.get_param("tx").value == pytest.approx(3.0)
    assert xf.get_param("rz").value == pytest.approx(90.0)
    assert xf.get_param("sx").value == pytest.approx(1.0)


def test_the_pivot_sits_where_the_prim_is(driven):
    view, xf, prim = driven
    desc = gz.placement_desc(prim, view)
    gz.write_components(desc, xf, _components(translate=(7.0, 0.0, 0.0)))
    assert tuple(gz.anchor_world(view.stage, desc)) == pytest.approx((7.0, 0.0, 0.0))


def test_an_axis_constraint_keeps_only_that_axis():
    """G then X: the drag still moves the mouse in two dimensions, and only one of them
    may reach the prim."""
    delta = Vector((3.0, 5.0, -2.0))
    assert tuple(gz.constrain(delta, "X", Matrix())) == pytest.approx((3.0, 0.0, 0.0))
    assert tuple(gz.constrain(delta, "Z", Matrix())) == pytest.approx((0.0, 0.0, -2.0))
    assert tuple(gz.constrain(delta, None, Matrix())) == pytest.approx(tuple(delta))


def test_a_constraint_follows_the_handles_own_axes():
    """A local-space handle constrains along the anchor's axes, not the world's -- so X on
    a prim turned 90 degrees about Z takes the world-Y part of the drag."""
    basis = Matrix.Rotation(1.5707963, 4, "Z")
    kept = gz.constrain(Vector((0.0, 4.0, 0.0)), "X", basis)
    assert tuple(kept) == pytest.approx((0.0, 4.0, 0.0), abs=1e-6)
    dropped = gz.constrain(Vector((4.0, 0.0, 0.0)), "X", basis)
    assert tuple(dropped) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_the_swept_angle_is_measured_about_the_pivot():
    centre = Vector((100.0, 100.0))
    quarter = gz.screen_angle(centre, Vector((110.0, 100.0)), Vector((100.0, 110.0)))
    assert quarter == pytest.approx(1.5707963, abs=1e-5)
    assert gz.screen_angle(centre, centre, Vector((110.0, 100.0))) == 0.0


def test_scale_is_the_ratio_of_distances_from_the_pivot():
    centre = Vector((0.0, 0.0))
    assert gz.screen_scale(centre, Vector((10.0, 0.0)), Vector((20.0, 0.0))) == pytest.approx(2.0)
    assert gz.screen_scale(centre, centre, Vector((5.0, 0.0))) == 1.0


def test_a_constrained_turn_only_moves_its_own_channel():
    out = gz.rotated([10.0, 20.0, 30.0], "Y", 1.5707963)
    assert out[0] == pytest.approx(10.0)
    assert out[1] == pytest.approx(110.0)
    assert out[2] == pytest.approx(30.0)


def test_an_unconstrained_turn_goes_through_decompose():
    """About the view axis, so it cannot be a channel add -- and the Euler convention stays
    in chunk_gizmo rather than being re-derived here."""
    out = gz.rotated([0.0, 0.0, 0.0], None, 1.5707963, view_axis=(0.0, 0.0, 1.0))
    assert out[2] == pytest.approx(90.0, abs=1e-4)
    assert out[0] == pytest.approx(0.0, abs=1e-4)


def test_scale_constrained_and_free():
    assert gz.scaled([1.0, 2.0, 3.0], None, 2.0) == pytest.approx([2.0, 4.0, 6.0])
    assert gz.scaled([1.0, 2.0, 3.0], "Y", 0.5) == pytest.approx([1.0, 1.0, 3.0])


def test_an_undriven_prim_gets_a_chunk_rather_than_a_direct_write(view):
    """Contract section 8: writing the prim would be erased by the next cook, so a gesture
    on an unowned prim makes the chunk that owns it."""
    loose = view.stage.DefinePrim("/Loose", "Cube")
    assert gz._visible_descs(loose, view) == []
    desc = chunk_gizmo.ensure_transform_chunk(loose)
    assert desc is not None
    chunk_gizmo.apply_bindings(desc.chunk_prim, desc.name,
                               Gf.Matrix4d().SetTranslate(Gf.Vec3d(1, 2, 3)))
    moved = UsdGeom.Xformable(
        view.stage.GetPrimAtPath("/Loose")).GetLocalTransformation().ExtractTranslation()
    assert (moved[0], moved[1], moved[2]) == (1.0, 2.0, 3.0)


def test_a_chunk_made_for_an_undriven_prim_is_found_at_once(view):
    """G on a prim nothing drives makes a Transform chunk, then moves it. The view's table
    only learns about the new chunk on its next reload, so looking there alone found
    nothing and the gesture cancelled."""
    loose = view.stage.DefinePrim("/Loose", "Cube")
    desc = chunk_gizmo.ensure_transform_chunk(loose)
    assert str(desc.chunk_prim) not in view.chunks
    found = gz._chunk_for(view, desc)
    assert found is not None
    assert chunk_stage.get_chunk_prim_path(found) == str(desc.chunk_prim)


def test_the_operator_registers_and_takes_the_transform_keys():
    assert gz.USDCHUNKS_OT_transform in gz._CLASSES
    assert {key for _op, key, _props in gz._KEYS} == {"G", "R", "S"}
    assert {props["mode"] for _op, _key, props in gz._KEYS} == {"translate", "rotate", "scale"}
    # is_registered, not a bpy.types lookup: Blender addresses an operator by bl_idname
    # and never publishes it on bpy.types under its class name, so a guard that asks
    # bpy.types registers twice and never unregisters.
    gz.register()
    try:
        assert gz.USDCHUNKS_OT_transform.is_registered
        assert hasattr(bpy.ops.usd_chunks, "transform")
        gz.register()  # idempotent: re-enabling the add-on must not raise
    finally:
        gz.unregister()
    assert not gz.USDCHUNKS_OT_transform.is_registered


def test_the_transform_keys_live_in_the_object_mode_keymap():
    """Blender checks "Object Mode" before "3D View", and its own G/R/S there took every
    press: bound in "3D View", G in the viewport never reached this operator."""
    assert gz._KEYMAP == ("Object Mode", "EMPTY")


class _BoxDesc:
    """A stand-in `box` record: what box_lines and pick_box read off a GizmoDesc."""

    type = "box"
    name = "box"
    chunk_prim = Sdf.Path("/chunks/Box")
    anchor = (Sdf.Path("/World/Box"),)
    driver = ("px", "nx", "py", "ny", "pz", "nz")


@pytest.fixture
def one_box(monkeypatch):
    """A 2 x 2 x 2 box about the origin, picked, with no stage behind it."""
    desc = _BoxDesc()
    monkeypatch.setattr(gz, "box_descs", lambda stage, view: [desc])
    monkeypatch.setattr(gz, "box_values", lambda view, d: [1.0] * 6)
    monkeypatch.setattr(gz, "box_world", lambda stage, d: Gf.Matrix4d(1.0))
    gz._box_state.update(hover=None, drag=None)
    yield desc
    gz._box_state.update(hover=None, drag=None)


def test_a_box_handle_draws_its_twelve_edges(one_box):
    """A picked Blockout Box showed nothing: Blender drew the pivot dot only, and a `box`
    handle -- whose faces are the handles -- was never drawn at all."""
    lines = gz.box_lines(None, None)
    assert len(lines) == 1
    _colour, verts = lines[0]
    assert len(verts) == 24
    assert {tuple(abs(c) for c in v) for v in verts} == {(1.0, 1.0, 1.0)}


def test_the_face_corners_lie_on_their_own_face(one_box):
    corners = gz.box_corners([1.0] * 6, Gf.Matrix4d(1.0))
    for face, (axis, sign) in enumerate(chunk_gizmo.BOX_FACES):
        assert {corners[i][axis] for i in gz.FACE_CORNERS[face]} == {float(sign)}


def test_the_face_under_the_mouse_is_picked_and_lit(one_box):
    hit = gz.pick_box(None, None, (10.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
    assert hit is not None and hit[1] == 0  # +X
    assert gz.pick_box(None, None, (0.0, 10.0, 0.0), (0.0, -1.0, 0.0))[1] == 2  # +Y
    assert gz.pick_box(None, None, (10.0, 10.0, 0.0), (1.0, 0.0, 0.0)) is None
    gz._box_state["hover"] = (gz.box_key(one_box), 0)
    lit = gz.box_lines(None, None)[1:]
    assert len(lit) == 1 and len(lit[0][1]) == 8
    assert {v[0] for v in lit[0][1]} == {1.0}


def test_a_box_drag_is_drawn_from_the_drag_not_the_params(one_box):
    """The params cook at most every DRAG_INTERVAL; the box in the hand runs ahead of them."""
    gz._box_state["drag"] = {"key": gz.box_key(one_box), "face": 0,
                             "values": [3.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
    edges = gz.box_lines(None, None)[0][1]
    assert max(v[0] for v in edges) == 3.0


def test_the_box_operators_register_with_their_mouse_keys():
    assert {gz.USDCHUNKS_OT_box_hover, gz.USDCHUNKS_OT_box_drag} <= set(gz._CLASSES)
    assert {(op.bl_idname, key) for op, key, _value in gz._BOX_KEYS} == {
        ("usd_chunks.box_hover", "MOUSEMOVE"), ("usd_chunks.box_drag", "LEFTMOUSE")}
def test_a_param_named_like_a_node_builtin_is_not_a_node_field():
    """Exterior Walls' `color` param took over Node.color, the header colour: painting the
    header grey wrote grey into the chunk, and the walls cooked grey in Blender only."""
    c = chunk.Chunk("Walls")
    c.add_param(chunk.ColorPicker("color", "Stucco", default_value=(0.86, 0.54, 0.24)))
    props, _buttons, _skipped = chunk_blender.annotations_for(c)
    assert "color" in chunk_blender.node_builtins()
    assert "color" not in props


def test_the_pivot_dot_follows_the_driven_anchor(driven):
    view, xf, prim = driven
    desc = gz.placement_desc(prim, view)
    gz.write_components(desc, xf, _components(translate=(2.0, 0.0, 5.0)))
    bg.set_picked_prim_paths([str(prim.GetPath())])
    try:
        assert tuple(gz.pivot_point(view.stage, view)) == pytest.approx((2.0, 0.0, 5.0))
    finally:
        bg.set_picked_prim_paths([])


def test_an_undriven_pick_still_gets_a_dot(view):
    """The only sign the click landed, and a gesture there makes the chunk."""
    view.stage.DefinePrim("/Loose", "Cube")
    bg.set_picked_prim_paths(["/Loose"])
    try:
        assert gz.pivot_point(view.stage, view) is not None
    finally:
        bg.set_picked_prim_paths([])


@pytest.fixture
def cup(view):
    """Kitchen_set's shape: the prim has its own transform beneath the chunk's op, and the
    geometry sits well away from the prim's origin."""
    cup = UsdGeom.Xform.Define(view.stage, "/Cup")
    cup.AddTranslateOp().Set(Gf.Vec3d(10, 0, 0))
    body = UsdGeom.Cube.Define(view.stage, "/Cup/Body")
    body.AddTranslateOp().Set(Gf.Vec3d(0, 4, 0))
    desc = chunk_gizmo.ensure_transform_chunk(cup.GetPrim())
    return view, desc, cup.GetPrim()


def _world(prim):
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)


def test_the_pivot_sits_on_the_geometry_not_the_origin(cup):
    view, desc, prim = cup
    assert tuple(gz.anchor_world(view.stage, desc)) == pytest.approx((10.0, 4.0, 0.0))


def test_a_grab_keeps_what_is_beneath_the_chunk(cup):
    """The chunk divides its upstream out of what it is given, so a grab that handed it
    only its own TRS threw the cup by the inverse of the asset's transform."""
    view, desc, prim = cup
    local, parent = gz._anchor_matrices(view.stage, desc)
    moved = gz.gesture_local(local, parent, Gf.Matrix4d().SetTranslate(Gf.Vec3d(1, 0, 0)))
    chunk_gizmo.apply_bindings(desc.chunk_prim, desc.name, moved)
    t = _world(prim).ExtractTranslation()
    assert (t[0], t[1], t[2]) == pytest.approx((11.0, 0.0, 0.0))


def test_a_turn_holds_the_middle_of_the_geometry_still(cup):
    view, desc, prim = cup
    centre = gz.anchor_world(view.stage, desc)
    local, parent = gz._anchor_matrices(view.stage, desc)
    spun = gz.about(centre, gz.turn((0.0, 0.0, 1.0), 1.5707963))
    chunk_gizmo.apply_bindings(desc.chunk_prim, desc.name, gz.gesture_local(local, parent, spun))
    assert tuple(gz.anchor_world(view.stage, desc)) == pytest.approx((10.0, 4.0, 0.0), abs=1e-5)


def test_a_scale_holds_the_middle_of_the_geometry_still(cup):
    view, desc, prim = cup
    centre = gz.anchor_world(view.stage, desc)
    local, parent = gz._anchor_matrices(view.stage, desc)
    grown = gz.about(centre, gz.stretch(2.0, (1.0, 0.0, 0.0)))
    chunk_gizmo.apply_bindings(desc.chunk_prim, desc.name, gz.gesture_local(local, parent, grown))
    assert tuple(gz.anchor_world(view.stage, desc)) == pytest.approx((10.0, 4.0, 0.0), abs=1e-5)
    assert _world(prim).Transform(Gf.Vec3d(1, 0, 0))[0] == pytest.approx(12.0)


def test_a_click_picks_the_component_it_lands_in(view):
    """Clicking one wheel moves the car: the pick walks up to the component."""
    stage = view.stage
    UsdGeom.Xform.Define(stage, "/Set")
    car = UsdGeom.Xform.Define(stage, "/Set/Car").GetPrim()
    Usd.ModelAPI(car).SetKind(Kind.Tokens.component)
    UsdGeom.Xform.Define(stage, "/Set/Car/Wheels")
    UsdGeom.Cube.Define(stage, "/Set/Car/Wheels/FrontLeft")
    UsdGeom.Cube.Define(stage, "/Loose")
    assert vp.component_of(stage, "/Set/Car/Wheels/FrontLeft") == "/Set/Car"
    assert vp.component_of(stage, "/Set/Car") == "/Set/Car"
    assert vp.component_of(stage, "/Loose") == "/Loose", "no component: what was clicked"


def test_without_kinds_a_click_picks_the_referenced_asset(view, tmp_path):
    """A DCC export has no kinds; the prim the reference landed on is the asset."""
    asset = Usd.Stage.CreateNew(str(tmp_path / "car.usda"))
    root = UsdGeom.Xform.Define(asset, "/root").GetPrim()
    UsdGeom.Xform.Define(asset, "/root/Body")
    UsdGeom.Cube.Define(asset, "/root/Body/Wheel_FL")
    asset.SetDefaultPrim(root)
    asset.GetRootLayer().Save()
    car = view.stage.DefinePrim("/Car", "Xform")
    car.GetReferences().AddReference(str(tmp_path / "car.usda"))
    assert vp.component_of(view.stage, "/Car/Body/Wheel_FL") == "/Car"


def test_bounds_picking_finds_the_prim_under_the_ray(view):
    """The GL-free fallback: Hydra's own pick raises on some builds (pending GL errors from
    whoever drew last), and this is what keeps clicking working there."""
    stage = view.stage
    _near = UsdGeom.Xform.Define(stage, "/Near")
    UsdGeom.Cube.Define(stage, "/Near/Box")
    far = UsdGeom.Xform.Define(stage, "/Far")
    UsdGeom.Cube.Define(stage, "/Far/Box")
    far.AddTranslateOp().Set(Gf.Vec3d(0, 0, -20))

    hit = vp.pick_by_bounds(stage, (0.0, 0.0, 10.0), (0.0, 0.0, -1.0))
    assert hit == "/Near/Box", "the nearer of two boxes on the ray"
    assert vp.pick_by_bounds(stage, (50.0, 50.0, 10.0), (0.0, 0.0, -1.0)) is None


def test_lights_are_found_where_they_stand(view):
    """A light has no surface for either pick to hit, so the viewport marks and picks it by
    where it stands. Hidden lights are not marked."""
    from pxr import UsdLux
    stage = view.stage
    key = UsdLux.SphereLight.Define(stage, "/Lights/key")
    key.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    UsdLux.DistantLight.Define(stage, "/Lights/sun")
    UsdLux.RectLight.Define(stage, "/Lights/off").MakeInvisible()

    found = dict(vp.light_positions(stage))

    assert set(found) == {"/Lights/key", "/Lights/sun"}
    assert tuple(found["/Lights/key"]) == (1, 2, 3)


def test_a_light_added_later_is_found(view):
    """The light list is kept between redraws; a light added after is still found."""
    from pxr import UsdLux
    stage = view.stage
    assert vp.light_positions(stage) == []
    UsdLux.SphereLight.Define(stage, "/late")
    assert [path for path, _ in vp.light_positions(stage)] == ["/late"]


def test_a_click_picks_the_nearest_light_marker_in_reach():
    markers = [("/a", (100.0, 100.0)), ("/b", (106.0, 100.0))]
    assert vp.nearest_marker(markers, 105.0, 100.0) == "/b"
    assert vp.nearest_marker(markers, 100.0, 140.0) is None


def test_bounds_picking_skips_invisible_prims(view):
    stage = view.stage
    cube = UsdGeom.Cube.Define(stage, "/Hidden")
    cube.MakeInvisible()
    assert vp.pick_by_bounds(stage, (0.0, 0.0, 10.0), (0.0, 0.0, -1.0)) is None


def test_bounds_picking_returns_the_leaf_not_the_scene_root(view):
    """An ancestor's box contains every child's, so a pick that considered ancestors would
    answer with the root for every click."""
    stage = view.stage
    UsdGeom.Xform.Define(stage, "/Group")
    UsdGeom.Cube.Define(stage, "/Group/Box")
    assert vp.pick_by_bounds(stage, (0.0, 0.0, 10.0), (0.0, 0.0, -1.0)) == "/Group/Box"


def test_a_click_on_a_mesh_finds_the_chunk_driving_its_parent(driven):
    """chunks_for_prim reads a prim's own spec stack, and a click lands on the gprim while
    a Transform chunk authors its xformOp on the Xform above. The host walks up."""
    view, xf, prim = driven
    mesh = view.stage.DefinePrim(prim.GetPath().AppendChild("RenderMesh"), "Mesh")
    assert chunk_gizmo.resolve_gizmos(mesh) == []
    bg.set_picked_prim_paths([str(mesh.GetPath())])
    try:
        found = gz._picked_prim(view.stage)
        assert found is not None and found.GetPath() == prim.GetPath()
    finally:
        bg.set_picked_prim_paths([])


def test_an_undriven_click_still_reports_the_prim_it_hit(view):
    """So ensure_transform_chunk has something to make a chunk for on the first drag."""
    _loose = view.stage.DefinePrim("/Loose", "Cube")
    bg.set_picked_prim_paths(["/Loose"])
    try:
        found = gz._picked_prim(view.stage)
        assert found is not None and str(found.GetPath()) == "/Loose"
    finally:
        bg.set_picked_prim_paths([])




# ---------------------------------------------------------------------------
# the viewport camera, both ways
# ---------------------------------------------------------------------------

def _camera_prim(stage, path="/cam", focal=35.0, aperture=36.0):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(aperture)
    cam.CreateVerticalApertureAttr(aperture * 2 / 3)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.5, 500.0))
    UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    return cam.GetPrim()


@pytest.fixture
def cam_state():
    """Each test starts with no prim claimed, and leaves none behind."""
    yield
    addon.camera.release_viewport_camera()


def test_set_viewport_camera_mirrors_the_prim_onto_the_scene_camera(cam_state):
    """The Camera chunk's "Set as Viewport Camera" had nothing to land on in Blender."""
    stage = Usd.Stage.CreateInMemory()  # held: a prim expires with its stage
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)  # Blender's own space: no turn
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)  # an in-memory stage is centimetres
    # In tenths of a scene unit, as USD keeps a lens: 50 x 36 mm in metres.
    prim = _camera_prim(stage, focal=0.5, aperture=0.36)
    addon.BlenderScene(prim.GetStage()).set_viewport_camera(prim)
    obj = bpy.context.scene.camera
    assert obj is not None and obj.name == addon.camera.MIRROR_NAME
    assert obj.data.lens == pytest.approx(50.0)
    assert obj.data.sensor_width == pytest.approx(36.0)
    assert obj.data.clip_start == pytest.approx(0.5)
    assert tuple(obj.matrix_world.translation) == pytest.approx((1, 2, 3))


def test_a_y_up_camera_stands_up_in_blender(cam_state):
    """A Y-up stage is turned +90 about X into Z-up Blender, so its camera is too."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    addon.camera.set_viewport_camera(_camera_prim(stage))
    assert tuple(bpy.context.scene.camera.matrix_world.translation) == pytest.approx((1, -3, 2))


def test_a_y_up_stage_is_turned_to_stand_up_in_blender():
    """The house of a Y-up network lay on its side: the Hydra view drew stage space as
    Blender's, with no up-axis conversion."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    assert tuple(vp.to_blender(stage, (0, 1, 0))) == pytest.approx((0, 0, 1), abs=1e-6)
    assert tuple(vp.to_blender(stage, (0, 0, 1))) == pytest.approx((0, -1, 0), abs=1e-6)
    assert tuple(vp.to_stage(stage, (0, 0, 1))) == pytest.approx((0, 1, 0), abs=1e-6)
    assert tuple(vp.direction_to_stage(stage, (0, 0, -2))) == pytest.approx((0, -1, 0), abs=1e-6)


def test_a_z_up_stage_in_metres_is_left_as_it_is():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    assert vp.stage_to_blender(stage) == Matrix.Identity(4)


def test_a_centimetre_stage_is_scaled_to_blenders_units():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    assert tuple(vp.to_blender(stage, (100, 0, 0))) == pytest.approx((1, 0, 0))


def test_frame_stage_fits_the_view_to_the_stage_or_the_picked_prims():
    """Home and numpad period frame Blender's own objects. The stage the Hydra view draws
    is not one, so a 19 cm robot on a 10 m course could not be framed at all. Frame Stage
    fits the view to the picked prims, or to the whole stage when none are picked."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    robot = UsdGeom.Cube.Define(stage, "/World/robot")
    robot.CreateSizeAttr(20.0)  # 20 cm, standing on the ground 5 m along X
    robot.AddTranslateOp().Set(Gf.Vec3d(500.0, 10.0, 0.0))
    far = UsdGeom.Cube.Define(stage, "/World/far")
    far.CreateSizeAttr(2.0)
    far.AddTranslateOp().Set(Gf.Vec3d(-500.0, 1.0, 0.0))

    lo, hi = vp.stage_bounds(stage)  # Blender's world: Z up, metres
    assert tuple(lo) == pytest.approx((-5.01, -0.1, 0.0), abs=1e-6) and tuple(hi) == pytest.approx((5.1, 0.1, 0.2), abs=1e-6)

    bg.set_picked_prim_paths(["/World/robot", "/World/gone"])
    try:
        assert vp.frame_targets(stage) == ["/World/robot"], "a pick that is gone is skipped"
    finally:
        bg.set_picked_prim_paths([])
    assert vp.frame_targets(stage) == []
    lo, hi = vp.stage_bounds(stage, ["/World/robot"])
    assert tuple(lo) == pytest.approx((4.9, -0.1, 0.0), abs=1e-6) and tuple(hi) == pytest.approx((5.1, 0.1, 0.2), abs=1e-6)

    rv3d = SimpleNamespace(view_location=None, view_distance=50.0)
    vp.frame_bounds(rv3d, lens=50.0, aspect=16 / 9, lo=lo, hi=hi)
    assert tuple(rv3d.view_location) == pytest.approx((5.0, 0.0, 0.1), abs=1e-6)
    radius = (hi - lo).length / 2.0
    assert radius < rv3d.view_distance < 4.0 * radius, "close enough to see it, all of it in view"

    assert vp.stage_bounds(Usd.Stage.CreateInMemory()) is None, "nothing to frame"


def test_release_hands_back_the_camera_the_mirror_replaced(cam_state):
    scene = bpy.context.scene
    own = bpy.data.objects.new("own_cam", bpy.data.cameras.new("own_cam"))
    scene.collection.objects.link(own)
    scene.camera = own
    stage = Usd.Stage.CreateInMemory()  # held: a prim expires with its stage
    prim = _camera_prim(stage)
    sender = addon.BlenderScene(prim.GetStage())
    sender.set_viewport_camera(prim)
    sender.set_viewport_camera(prim)  # a locked camera re-claims on every move
    sender.release_viewport_camera()
    assert scene.camera == own


def test_the_mirror_follows_the_prim_at_the_timeline_frame(cam_state):
    """An animated camera plays in Blender: the mirror is sampled at the current frame."""
    stage = Usd.Stage.CreateInMemory()  # held: a prim expires with its stage
    prim = _camera_prim(stage)
    focal = UsdGeom.Camera(prim).GetFocalLengthAttr()
    focal.Set(20.0, 1)
    focal.Set(80.0, 11)
    scene = bpy.context.scene
    scene.frame_set(1)
    addon.camera.set_viewport_camera(prim)
    scene.frame_set(11)
    addon.camera._tick()
    assert scene.camera.data.lens == pytest.approx(80.0)


def test_the_view_reads_back_as_the_lens_it_was_built_from():
    """Apertures come out of the projection, so camera view's own lens reads true too."""
    lens, aperture = 50.0, 36.0
    near, far = 0.1, 100.0
    p00 = 2 * lens / aperture
    window = Matrix(((p00, 0, 0, 0), (0, p00 * 1.5, 0, 0),
                (0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)),
                (0, 0, -1, 0)))
    view = Matrix.Translation((0, 0, -5))
    gf = addon.camera.gf_camera_from_view(view, window, lens, near, far)
    assert gf.horizontalAperture == pytest.approx(aperture)
    assert gf.verticalAperture == pytest.approx(aperture / 1.5)
    assert gf.transform.ExtractTranslation() == Gf.Vec3d(0, 0, 5)


def test_the_hydra_view_draws_at_the_timeline_frame():
    scene = bpy.context.scene
    scene.frame_set(7, subframe=0.5)
    try:
        assert vp.current_time() == Usd.TimeCode(7.5)
    finally:
        scene.frame_set(1)


# ---------------------------------------------------------------------------
# saving: the network goes wherever the .blend goes
# ---------------------------------------------------------------------------

@pytest.fixture
def addon_on():
    """The add-on registered, as an enabled add-on is: the tree properties saving reads exist.

    The view fixture registers the node types only, so these tests passed or failed by
    whether an earlier test had left the add-on registered.
    """
    addon.register()
    yield
    addon.unregister()


def test_a_scripted_open_or_new_is_an_undo_step(tmp_path, addon_on, monkeypatch):
    """Open and New Chunk Network called from a script (an agent, the MCP, a startup script)
    push an undo step themselves: Blender pushes none for a scripted bpy.ops call. Without
    one the first Ctrl+Z after an edit -- or changing a value in Adjust Last Operation,
    which undoes and redoes -- went back to before the open: the tree lost its network
    path and the add-on rebuilt it empty, every chunk gone."""
    pushed = []
    monkeypatch.setattr(addon, "_push_undo_step", pushed.append, raising=False)
    path = tmp_path / "net.usda"
    Usd.Stage.CreateNew(str(path)).Save()
    assert bpy.ops.usd_chunks.open_network(filepath=str(path)) == {"FINISHED"}
    assert pushed == ["Open Chunk Network"]
    assert bpy.ops.usd_chunks.new_network() == {"FINISHED"}
    assert pushed == ["Open Chunk Network", "New Chunk Network"]


def test_a_scripts_first_chunks_open_their_group(addon_on):
    """A script (an agent, the MCP) adding chunks to a new network: the editor stayed at the
    top level, where the network's group showed as one "<no chunk>" node and none of the
    work. It follows them into the group they landed in, as Shift+A does."""
    tree = bpy.data.node_groups.new("scripted", bg.TREE_ID)
    addon._open_stage(addon.new_network_stage(), tree=tree)
    view = addon.get_view()
    assert view.context == bg.chunk_graph.CHUNKS_ROOT
    made = view.scene.add("prim", primpath_location="/World/a")
    view.flush()
    assert view.context == chunk_stage.get_chunk_prim_path(made).rsplit("/", 1)[0]
    assert made in [n.get_chunk() for n in view.tree.nodes]


def test_a_top_level_stepped_out_to_stays_when_a_script_adds(addon_on):
    """Only an empty top level follows: a user who stepped out of the group to see it as a
    node is not pulled back in by the next chunk a script adds."""
    tree = bpy.data.node_groups.new("stepped", bg.TREE_ID)
    addon._open_stage(addon.new_network_stage(), tree=tree)
    view = addon.get_view()
    view.scene.add("prim", primpath_location="/World/a")
    view.flush()
    view.context = bg.chunk_graph.CHUNKS_ROOT
    view.reload()
    view.scene.add("prim", primpath_location="/World/b")
    view.flush()
    assert view.context == bg.chunk_graph.CHUNKS_ROOT


def test_a_new_network_saves_to_a_file_it_never_had(tmp_path, addon_on):
    """Save on a network started with New called Save() on an anonymous layer."""
    tree = bpy.data.node_groups.new("fresh", bg.TREE_ID)
    addon._open_stage(Usd.Stage.CreateInMemory(), tree=tree)
    out = tmp_path / "fresh.usda"
    addon.write_network(addon.get_view(), str(out))
    assert out.exists()


def test_a_new_network_saves_in_blenders_space(tmp_path, addon_on):
    """Blender is Z-up in metres times its Unit Scale; a saved network has to say so, or
    every other host reads it as USD's fallback Y-up centimetres and turns it wrong."""
    units = bpy.context.scene.unit_settings
    before = units.scale_length
    units.scale_length = 0.5
    try:
        tree = bpy.data.node_groups.new("spaced", bg.TREE_ID)
        addon._open_stage(addon.new_network_stage(), tree=tree)
        out = tmp_path / "spaced.usda"
        addon.write_network(addon.get_view(), str(out))
    finally:
        units.scale_length = before
    saved = Usd.Stage.Open(str(out))
    assert UsdGeom.GetStageUpAxis(saved) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(saved) == pytest.approx(0.5)


def test_a_chunk_with_no_module_still_shows_and_says_why(tmp_path, addon_on):
    """A chunk type no module registers (its folder not on USD_CHUNK_DIRS) once vanished
    from the graph: registering the generated node classes as subclasses of the fallback
    broke the fallback, nodes.new raised, and the node was dropped at debug level."""
    path, context = make_network(tmp_path / "missing.usda")
    layer = Sdf.Layer.FindOrOpen(path)
    stray = Sdf.CreatePrimInLayer(layer, f"{context}/Stray")
    stray.specifier = Sdf.SpecifierDef
    stray.typeName = chunk_graph.CHUNK_TYPENAME
    Sdf.AttributeSpec(stray, "info:chunkType", Sdf.ValueTypeNames.Token).default = "no_such_chunk"
    layer.Save()
    tree = bpy.data.node_groups.new("missing", bg.TREE_ID)
    addon._open_stage(Usd.Stage.Open(path), context_path=context, tree=tree)
    view = addon.get_view()
    node = view.tree.nodes.get(f"{context}/Stray")
    assert node is not None
    assert node.missing_module == "no_such_chunk"
    assert tuple(node.color) == pytest.approx(bg._FAILED_HEADER_COLOR)
    assert view.missing_types == {"no_such_chunk": [f"{context}/Stray"]}
    assert "no_such_chunk" in addon.missing_types_message(view)
    # The chunks that do have modules are unaffected.
    assert all(not getattr(n, "missing_module", "") for n in view.tree.nodes if n != node)


def test_usd_import_opens_the_network_in_the_node_editor(tmp_path, addon_on):
    """File > Import > USD made objects from the prims and ignored /chunks: no graph."""
    path, _context = make_network(tmp_path / "imported.usda")
    bpy.ops.wm.usd_import(filepath=path)
    assert addon._pending_imports == [Sdf.Layer.FindOrOpen(path).realPath]
    addon._open_pending_imports()  # the timer; timers do not run under a test
    tree = bpy.data.node_groups.get("imported")
    assert tree is not None and tree.bl_idname == bg.TREE_ID
    assert addon.get_view().tree == tree
    assert len(tree.nodes) > 0


def test_usd_import_of_a_plain_file_opens_no_network(tmp_path, addon_on):
    stage = Usd.Stage.CreateNew(str(tmp_path / "plain.usda"))
    UsdGeom.Cube.Define(stage, "/Cube")
    stage.Save()
    bpy.ops.wm.usd_import(filepath=str(tmp_path / "plain.usda"))
    assert addon._pending_imports == []


def test_an_opened_network_keeps_the_space_it_was_authored_in(tmp_path, addon_on):
    """A file that says its own space -- usdview's Y-up centimetres here -- keeps it."""
    path, context = make_network(tmp_path / "authored.usda")
    layer = Sdf.Layer.FindOrOpen(path)
    layer.pseudoRoot.SetInfo("upAxis", "Y")
    layer.pseudoRoot.SetInfo("metersPerUnit", 0.01)
    layer.Save()
    tree = bpy.data.node_groups.new("authored", bg.TREE_ID)
    addon._open_stage(Usd.Stage.Open(path), context_path=context, tree=tree)
    out = tmp_path / "authored_out.usda"
    addon.write_network(addon.get_view(), str(out))
    saved = Usd.Stage.Open(str(out))
    assert UsdGeom.GetStageUpAxis(saved) == UsdGeom.Tokens.y
    assert UsdGeom.GetStageMetersPerUnit(saved) == pytest.approx(0.01)


def test_a_saved_network_keeps_every_chunk_wherever_it_is_authored(tmp_path, addon_on):
    """Save wrote the root layer only. Behind an Edit Target, chunk prims live in the layer
    it names, and a chunk added in Blender in the session layer: both were dropped."""
    path, context = make_network(tmp_path / "targeted.usda", modules=("layer", "edit_target", "transform"),
                                 positions=((0.0, 0.0), (300.0, 0.0), (600.0, 0.0)))
    tree = bpy.data.node_groups.new("targeted", bg.TREE_ID)
    addon._open_stage(Usd.Stage.Open(path), context_path=context, tree=tree)
    view = addon.get_view()
    entry = next(e for e in chunk_registry.ChunkRegistry().get_menu_entries()
                 if e.module.module_name == "transform" and e.presets is None)
    view.create_chunk(entry, 900.0, 0.0)
    out = tmp_path / "saved.usda"

    addon.write_network(view, str(out))

    assert chunk_prims(Usd.Stage.Open(str(out))) == chunk_prims(view.stage)


def test_saving_the_blend_keeps_a_network_with_no_file(tmp_path, addon_on):
    """An untitled network rides along in the .blend and reopens from there."""
    path, context = make_network(tmp_path / "embed.usda")
    tree = bpy.data.node_groups.new("embed", bg.TREE_ID)
    addon._open_stage(Usd.Stage.Open(path), context_path=context, tree=tree)
    tree.chunk_network_path = ""
    addon._on_save_pre()
    assert tree.chunk_network_embedded
    stage = addon._stage_for_tree(tree)
    assert len(chunk_prims(stage)) == len(chunk_prims(addon.get_view().stage))


def test_saving_the_blend_flags_an_edited_network_but_leaves_its_file(tmp_path, addon_on):
    """The .usda is the user's: Ctrl+S in Blender warns about edits, never writes them."""
    path, context = make_network(tmp_path / "ride.usda")
    before = open(path, encoding="utf-8").read()
    tree = bpy.data.node_groups.new("ride", bg.TREE_ID)
    tree.chunk_network_path = str(path)
    addon._open_stage(Usd.Stage.Open(path), context_path=context, tree=tree)
    view = addon.get_view()
    node = next(n for n in view.tree.nodes if n.name in view.prims)
    node.location = (1234.0, -567.0)
    addon._on_save_pre()
    assert open(path, encoding="utf-8").read() == before
    assert addon.network_unsaved(view)
    assert not tree.chunk_network_embedded


# ---------------------------------------------------------------------------
# several networks: the one on screen is the live one
# ---------------------------------------------------------------------------

def _transform_entry():
    return next(e for e in chunk_registry.ChunkRegistry().get_menu_entries()
                if e.module.module_name == "transform" and e.presets is None)


def test_a_renamed_network_keeps_its_own_tree(addon_on):
    """The view found its tree by name, else took the first chunk tree: rename one of two
    networks and the live one drew into, and cooked for, the other."""
    first = bpy.data.node_groups.new("first", bg.TREE_ID)
    second = bpy.data.node_groups.new("second", bg.TREE_ID)
    addon._open_stage(addon.new_network_stage(), tree=first)
    addon._open_stage(addon.new_network_stage(), tree=second)
    second.name = "renamed"
    assert addon.get_view().tree == second


def test_showing_another_network_makes_it_live(tmp_path, addon_on, monkeypatch):
    """Picking an older network in the editor left the newest one live behind it."""
    path, context = make_network(tmp_path / "older.usda")
    older = bpy.data.node_groups.new("older", bg.TREE_ID)
    older.chunk_network_path = str(path)
    addon._open_stage(Usd.Stage.Open(str(path)), context_path=context, tree=older)
    newer = bpy.data.node_groups.new("newer", bg.TREE_ID)
    addon._open_stage(addon.new_network_stage(), tree=newer)
    monkeypatch.setattr(addon, "_shown_chunk_trees", lambda: [older])

    addon._follow_shown_tree()

    view = addon.get_view()
    assert view.tree == older
    assert view.context == context
    assert set(chunk_prims(view.stage)) >= set(chunk_prims(Usd.Stage.Open(str(path))))


def _two_editors(tmp_path, monkeypatch):
    """Two node editors, each showing a network from the same file (same chunk paths);
    the second opened is live."""
    path, context = make_network(tmp_path / "twice.usda")
    trees = []
    for name in ("left", "right"):
        tree = bpy.data.node_groups.new(name, bg.TREE_ID)
        tree.chunk_network_path = str(path)
        addon._open_stage(Usd.Stage.Open(str(path)), context_path=context, tree=tree)
        trees.append(tree)
    monkeypatch.setattr(addon, "_shown_chunk_trees", lambda: list(trees))
    return trees


def test_a_node_in_the_other_editor_has_no_chunk_from_the_live_network(tmp_path, addon_on, monkeypatch):
    """By path alone, a node in the editor that is not live found the live network's chunk
    of the same name: it drew that chunk's params and wrote edits into it."""
    left, right = _two_editors(tmp_path, monkeypatch)
    assert addon.get_view().tree == right
    assert all(n.get_chunk() is not None for n in right.nodes if n.chunk_path)
    assert all(n.get_chunk() is None for n in left.nodes), "not live: nothing to edit"


def test_selecting_in_the_other_editor_makes_its_network_live(tmp_path, addon_on, monkeypatch):
    """With two editors showing two networks, X on a node in the one not live said
    "nothing to delete": the session stayed on the other network."""
    left, right = _two_editors(tmp_path, monkeypatch)
    addon._follow_shown_tree()  # the poll sees both selections
    for node in left.nodes:
        node.select = False
    picked = next(n for n in left.nodes if n.chunk_path)
    picked.select = True
    name = picked.name  # the switch rebuilds the nodes: the handle goes stale

    addon._follow_shown_tree()

    view = addon.get_view()
    assert view.tree == left
    assert view.tree.nodes[name].get_chunk() is not None
    assert view.tree.nodes[name].select, "the click that switched is kept"


def test_an_operator_acts_on_the_network_in_its_own_editor(tmp_path, addon_on, monkeypatch):
    """Delete, Shift+A and the rest read the live network, whichever editor they ran in."""
    left, right = _two_editors(tmp_path, monkeypatch)
    view = addon.get_view(SimpleNamespace(space_data=SimpleNamespace(node_tree=left)))
    assert view.tree == left
    assert addon.get_view(SimpleNamespace(space_data=SimpleNamespace(node_tree=left))) is view, \
        "already live: no switch"


def test_a_network_with_no_file_keeps_its_edits_while_another_is_live(tmp_path, addon_on):
    """New on a second network dropped the first one's edits when it had no file to go back to."""
    path, context = make_network(tmp_path / "untitled.usda")
    untitled = bpy.data.node_groups.new("untitled", bg.TREE_ID)
    addon._open_stage(Usd.Stage.Open(str(path)), context_path=context, tree=untitled)
    addon.get_view().create_chunk(_transform_entry(), 900.0, 0.0)
    edited = chunk_prims(addon.get_view().stage)

    other = bpy.data.node_groups.new("other", bg.TREE_ID)
    addon._open_stage(addon.new_network_stage(), tree=other)
    addon._open_stage(addon._stage_for_tree(untitled), context_path=context, tree=untitled)

    assert chunk_prims(addon.get_view().stage) == edited


def test_a_network_with_a_file_keeps_unsaved_edits_but_leaves_the_file(tmp_path, addon_on):
    """Switching away reopened the file and lost the edits; writing them would not be ours to do."""
    path, context = make_network(tmp_path / "filed.usda")
    before = open(path, encoding="utf-8").read()
    filed = bpy.data.node_groups.new("filed", bg.TREE_ID)
    filed.chunk_network_path = str(path)
    addon._open_stage(Usd.Stage.Open(str(path)), context_path=context, tree=filed)
    addon.get_view().create_chunk(_transform_entry(), 900.0, 0.0)
    edited = chunk_prims(addon.get_view().stage)

    other = bpy.data.node_groups.new("other", bg.TREE_ID)
    addon._open_stage(addon.new_network_stage(), tree=other)
    addon._open_stage(addon._stage_for_tree(filed), context_path=context, tree=filed)

    assert chunk_prims(addon.get_view().stage) == edited
    assert addon.network_unsaved(addon.get_view())
    assert open(path, encoding="utf-8").read() == before


# ---------------------------------------------------------------------------
# Blender Import: Blender objects into the chunk's layer
# ---------------------------------------------------------------------------

@pytest.fixture
def imported(view):
    module = chunk_registry.ChunkRegistry().get_chunk_module("blender_import")
    assert module is not None, "blender_import should load in Blender"
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.object
    material = bpy.data.materials.new("ImportRed")
    obj.data.materials.append(material)
    node = _make(module)
    node.get_param("primpath_location").value = "/imported"
    yield node, obj, material, module.module
    bpy.data.objects.remove(obj)
    bpy.data.materials.remove(material)


def test_blender_objects_are_copied_into_the_chunk_layer(imported):
    node, obj, _material, mod = imported
    mod.execute(node)
    text = node.get_edit_context().ExportToString()
    assert "def Mesh" in text
    # A binding that pointed inside the export root is remapped with it.
    assert "</imported/_materials/ImportRed>" in text


def _imported_mesh(node, name):
    """(face count, subdivision scheme) of the mesh the import wrote for object `name`."""
    stage = Usd.Stage.Open(node.get_edit_context())
    mesh = next(UsdGeom.Mesh(p) for p in stage.Traverse()
                if p.IsA(UsdGeom.Mesh) and p.GetParent().GetName() == Tf.MakeValidIdentifier(name))
    return len(mesh.GetFaceVertexCountsAttr().Get()), mesh.GetSubdivisionSchemeAttr().Get()


def test_a_new_import_applies_the_subdivision_modifier(view, imported):
    """Blender's USD export writes a Subdivision Surface modifier as the cage plus a
    catmullClark scheme by default, and the Hydra view draws the cage: a smooth Suzanne
    in Blender came out faceted in the stage. A new import applies the modifier; a saved
    one keeps the cage it was made with."""
    node, obj, _material, mod = imported
    subsurf = obj.modifiers.new("Subdivision", "SUBSURF")
    subsurf.levels = subsurf.render_levels = 2

    assert node.get_param("subdivision").value == "As USD subdivision", "a saved import's value"
    mod.execute(node)
    assert _imported_mesh(node, obj.name) == (500, UsdGeom.Tokens.catmullClark)

    node.get_edit_context().Clear()
    node.get_param("subdivision").value = "Apply"
    mod.execute(node)
    faces, scheme = _imported_mesh(node, obj.name)
    assert faces > 500 * 15 and scheme == UsdGeom.Tokens.none, (faces, scheme)

    entry = next(e for e in chunk_graph.menu_entries() if e.module.module_name == "blender_import")
    view.create_chunk(entry, 0.0, 0.0)
    made = [c for c in view.scene.get_chunks()
            if c is not node and c.get_config().module == "blender_import"]
    assert [c.get_param("subdivision").value for c in made] == ["Apply"], "a new one applies it"


def test_a_new_import_takes_nothing_until_a_collection_is_picked(view, imported):
    """A new Blender Import imported the whole scene the moment it was added, and hid the
    camera and the light with it. A new one starts on None: nothing imported, nothing
    hidden. A saved import keeps the whole scene it was made with."""
    node, obj, _material, mod = imported
    entry = next(e for e in chunk_graph.menu_entries() if e.module.module_name == "blender_import")
    view.create_chunk(entry, 0.0, 0.0)
    made = next(c for c in view.scene.get_chunks()
                if c is not node and c.get_config().module == "blender_import")

    assert made.get_param("collection").value != mod.WHOLE_SCENE, "the whole scene, at once"
    assert made.get_param("collection").value == mod.NOTHING
    assert mod._objects(made) == [] and mod.host_sources(made) == []
    made.get_param("primpath_location").value = "/new_import"
    mod.execute(made)
    assert "def " not in made.get_edit_context().ExportToString()
    assert mod.menu_items(made, "collection")[:2] == [mod.NOTHING, mod.WHOLE_SCENE]

    assert node.get_param("collection").value == mod.WHOLE_SCENE, "a saved import's value"
    assert obj.name in [o.name for o in mod._objects(node)]


def test_only_what_the_import_reads_changes_its_fingerprint(imported):
    node, obj, material, mod = imported
    before = mod._fingerprint(node)
    bpy.context.scene.cursor.location.x += 3
    bpy.context.view_layer.update()
    assert mod._fingerprint(node) == before
    obj.location.x += 1
    bpy.context.view_layer.update()
    moved = mod._fingerprint(node)
    assert moved != before
    material.diffuse_color = (1, 0, 0, 1)
    assert mod._fingerprint(node) != moved


def test_the_camera_mirror_is_never_imported(imported, cam_state):
    node, _obj, _material, mod = imported
    addon.camera.set_viewport_camera(_camera_prim(Usd.Stage.CreateInMemory()))
    assert addon.camera.MIRROR_NAME not in [o.name for o in mod._objects(node)]


def test_imported_objects_are_hidden_once_and_only_by_the_addon(imported, monkeypatch):
    """The Hydra view draws the import where Blender draws the original: hide the original
    while a chunk imports it, unhide it after -- but never unhide what the user hid."""
    node, obj, _material, _mod = imported
    mine = bpy.data.objects.new("users_own", None)
    bpy.context.scene.collection.objects.link(mine)
    mine.hide_set(True)
    monkeypatch.setattr(node, "is_blocked", lambda: False)
    scene = _Scene(None)
    monkeypatch.setattr(addon, "_scene", scene)
    monkeypatch.setattr(scene, "get_chunks", lambda: [node])
    try:
        addon._sync_host_sources()
        assert obj.hide_get() and mine.hide_get()

        node.get_param("hide_source").value = False
        addon._sync_host_sources()
        assert not obj.hide_get() and mine.hide_get()

        node.get_param("hide_source").value = True
        addon._sync_host_sources()
        monkeypatch.setattr(scene, "get_chunks", lambda: [])  # the chunk is deleted
        addon._sync_host_sources()
        assert not obj.hide_get() and mine.hide_get()
    finally:
        bpy.data.objects.remove(mine)


def test_an_image_menu_gives_blender_icon_items():
    """template_icon_view needs every enum item in the five-element form, icon included."""
    menu = chunk.ImageMenu("look", "Look", menu_items=["Gold", "Oak"], dynamic_items=True)
    items = chunk_blender._enum_items(menu)
    assert [len(i) for i in items] == [5, 5]
    assert [i[0] for i in items] == ["Gold", "Oak"]


def test_a_buttons_tooltip_says_what_it_does(view):
    """Hovering a chunk's button shows its own tooltip, or which button of which chunk it
    is -- not the operator's docstring, which told the user how Blender dispatches clicks."""
    from types import SimpleNamespace

    node = next(n for n in view.tree.nodes if n.name in view.prims and n.get_chunk() is not None)
    chunk_ = node.get_chunk()
    chunk_.add_param(chunk.Button("bake", "Bake", tooltip="Simulate and bake every frame."))
    chunk_.add_param(chunk.Button("Reset"))
    context = SimpleNamespace(space_data=SimpleNamespace(edit_tree=view.tree))

    def tooltip(param_name):
        props = SimpleNamespace(node_path=node.name, param_name=param_name)
        return bg.USDCHUNKS_OT_param_button.description(context, props)

    assert tooltip("bake") == "Simulate and bake every frame."
    assert tooltip("Reset") == f"Reset ({chunk_.get_label()})"
    assert "operator" not in tooltip("missing").lower()


def test_a_long_menu_is_searchable(view):
    """Blender's dropdown cannot be typed into; the search popup sets the pick instead."""
    node = next(n for n in view.tree.nodes if n.name in view.prims and n.get_chunk() is not None)
    chunk_ = node.get_chunk()
    menu = chunk.ImageMenu("look", "Look", menu_items=[f"m{i}" for i in range(40)],
                           dynamic_items=True)
    chunk_.add_param(menu)
    result = bpy.ops.usd_chunks.search_menu(tree_name=view.tree.name, node_path=node.name,
                                            param_name="look", item="m17")
    assert result == {"FINISHED"} and menu.value == "m17"


# ---------------------------------------------------------------------------
# the brush: painting through a chunk's brush handle
# ---------------------------------------------------------------------------

from usd_chunks.frontends.blender.addon import brush as br  # noqa: E402


def _floor(stage, path="/World/Floor", size=10.0, divisions=10):
    """A flat grid at z=0, from (0, 0) to (size, size)."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    step = size / divisions
    row = divisions + 1
    mesh.GetPointsAttr().Set([Gf.Vec3f(ix * step, iy * step, 0.0)
                              for iy in range(row) for ix in range(row)])
    mesh.GetFaceVertexCountsAttr().Set([4] * divisions * divisions)
    mesh.GetFaceVertexIndicesAttr().Set(
        [i for iy in range(divisions) for ix in range(divisions)
         for i in (iy * row + ix, iy * row + ix + 1, (iy + 1) * row + ix + 1, (iy + 1) * row + ix)])
    return mesh


@pytest.fixture
def painted(view):
    """A Scatter Brush chunk painting a floor."""
    _floor(view.stage)
    # Not _make: that swaps in a bare config, and the brush handle lives in the module's.
    module = chunk_registry.ChunkRegistry().get_chunk_module("scatter_brush")
    painter = (module.create() if module.loaded else module.load())[0]
    painter.name = "Paint"
    view.scene.add_chunk(painter)
    painter.get_param("surface_prim").value = "/World/Floor"
    painter.get_param("radius").value = 2.0
    painter.get_param("strength").value = 1.0
    painter.execute()
    view.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in view.scene.get_chunks()}
    view.reload()
    view.set_selection(set())
    bg.set_picked_prim_paths([])
    yield view, painter
    bg.set_picked_prim_paths([])


def _click_node(view, chunk_obj):
    """Select a node the way a click in the editor does: on the tree only, not through
    the view, whose selected_nodes lags until an add-on operator runs."""
    path = chunk_stage.get_chunk_prim_path(chunk_obj)
    for node in view.tree.nodes:
        node.select = node.name == path


def test_a_brush_selected_in_the_graph_is_the_one_to_paint_with(painted):
    view, painter = painted
    assert br.brush_desc(view.stage, view) is None
    _click_node(view, painter)
    desc = br.brush_desc(view.stage, view)
    assert desc is not None and desc.type == "brush"
    assert str(desc.chunk_prim) == chunk_stage.get_chunk_prim_path(painter)
    assert [str(p) for p in desc.anchor] == ["/World/Floor"]


def test_picking_the_painted_mesh_finds_its_brush(painted):
    view, painter = painted
    bg.set_picked_prim_paths(["/World/Floor"])
    desc = br.brush_desc(view.stage, view)
    assert desc is not None
    assert str(desc.chunk_prim) == chunk_stage.get_chunk_prim_path(painter)


def test_a_ray_hits_the_surface_with_a_normal_facing_it(view):
    _floor(view.stage)
    surface = br.Surface(view.stage, ["/World/Floor"])
    point, normal = surface.hit((3.0, 4.0, 10.0), (0.0, 0.0, -1.0))
    assert tuple(point) == pytest.approx((3.0, 4.0, 0.0), abs=1e-5)
    assert tuple(normal) == pytest.approx((0.0, 0.0, 1.0), abs=1e-5)
    # From below, the normal still faces the ray.
    _point, normal = surface.hit((3.0, 4.0, -10.0), (0.0, 0.0, 1.0))
    assert tuple(normal) == pytest.approx((0.0, 0.0, -1.0), abs=1e-5)
    assert surface.hit((30.0, 4.0, 10.0), (0.0, 0.0, -1.0)) == (None, None)


def test_the_hit_test_is_in_world_space(view):
    """A mesh under a moved parent is hit where it is drawn, not at its local points."""
    UsdGeom.Xform.Define(view.stage, "/World").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 5.0))
    _floor(view.stage)
    surface = br.Surface(view.stage, ["/World"])
    point, _normal = surface.hit((3.0, 4.0, 10.0), (0.0, 0.0, -1.0))
    assert tuple(point) == pytest.approx((3.0, 4.0, 5.0), abs=1e-5)


def test_a_surface_with_no_mesh_has_nothing_to_hit(view):
    view.stage.DefinePrim("/Empty", "Xform")
    surface = br.Surface(view.stage, ["/Empty", "/Missing"])
    assert surface.tree is None
    assert surface.hit((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)) == (None, None)


def test_a_hit_sent_as_a_stroke_paints_the_floor(painted):
    """The whole path but the mouse: ray, hit, sample, field."""
    view, painter = painted
    _click_node(view, painter)
    desc = br.brush_desc(view.stage, view)
    point, normal = br.Surface(view.stage, desc.anchor).hit((5.0, 5.0, 10.0), (0.0, 0.0, -1.0))
    painter.start_gizmo()
    assert chunk_gizmo.apply_stroke(painter, desc.name,
                                    [(Gf.Vec3d(*point), 1.0, Gf.Vec3d(*normal))])
    painter.stop_gizmo()
    primvar = UsdGeom.PrimvarsAPI(view.stage.GetPrimAtPath("/World/Floor")).GetPrimvar(
        painter.get_param("density_name").value)
    weights = list(primvar.ComputeFlattened())
    assert max(weights) > 0.0
    assert weights[0] == 0.0  # the corner at (0, 0) is outside a radius-2 brush at (5, 5)


def test_the_ring_is_sized_from_the_chunks_radius(painted):
    view, painter = painted
    _click_node(view, painter)
    desc = br.brush_desc(view.stage, view)
    assert br.brush_radius(painter, desc, default=0.5) == pytest.approx(2.0)
    painter.get_param("radius").value = 0.0
    assert br.brush_radius(painter, desc, default=0.5) == pytest.approx(0.5)


def test_the_ring_lies_in_the_surface_at_its_radius():
    centre, normal = Vector((1.0, 2.0, 3.0)), Vector((0.0, 1.0, 0.0))
    points = br.ring_points(centre, normal, 2.0)
    assert points[0] == pytest.approx(points[-1])
    lifted = centre + normal * 2.0 * br._LIFT
    for p in points:
        offset = Vector(p) - lifted
        assert offset.length == pytest.approx(2.0)
        assert offset.dot(normal) == pytest.approx(0.0, abs=1e-6)


def test_resizing_doubles_per_step_and_halves_back():
    step = br._RESIZE_PIXELS_PER_DOUBLING
    assert br.resized(1.0, step) == pytest.approx(2.0)
    assert br.resized(1.0, -step) == pytest.approx(0.5)
    assert br.resized(1.0, 0.0) == pytest.approx(1.0)


def test_the_brush_operator_registers_on_b():
    br.register()
    try:
        assert br.USDCHUNKS_OT_brush.is_registered
        assert hasattr(bpy.ops.usd_chunks, "brush")
        br.register()  # idempotent: re-enabling the add-on must not raise
    finally:
        br.unregister()
    assert not br.USDCHUNKS_OT_brush.is_registered


# ---------------------------------------------------------------------------
# undo: the network's chunk prims ride along with Blender's undo steps
# ---------------------------------------------------------------------------

from usd_chunks.frontends.blender.addon import undo as bundo  # noqa: E402


@pytest.fixture
def tracked(view):
    bundo.track(view.tree, view.stage)
    yield view
    bundo.untrack()


def _blender_undoes_to(view, step):
    """What Ctrl+Z does: Blender puts an older step id back on the tree, then calls
    undo_post."""
    view.tree[bundo.STEP_KEY] = step
    addon._on_undo(None)


def test_a_change_records_only_the_chunk_prims_it_touched(tracked):
    """A step holds the prims that changed, not the layer -- the cost of an edit is the
    edit, however much else the root layer holds."""
    view = tracked
    move_path = _node(view, "Move").name
    history = bundo.current_history()
    view.chunks[move_path].get_param("tz").value = 7.0
    assert view.tree[bundo.STEP_KEY] == history.key()
    touched = {path for _layer, path, _old, _new in history.changes[history.current]}
    assert touched == {Sdf.Path(move_path)}


def test_undo_puts_a_param_edit_back(tracked):
    view = tracked
    move_path = _node(view, "Move").name
    before = view.tree[bundo.STEP_KEY]
    view.chunks[move_path].get_param("tz").value = 9.0
    _blender_undoes_to(view, before)
    assert view.chunks[move_path].get_param("tz").value == pytest.approx(3.0)


def test_redo_puts_the_edit_back_again(tracked):
    view = tracked
    move_path = _node(view, "Move").name
    before = view.tree[bundo.STEP_KEY]
    view.chunks[move_path].get_param("tz").value = 9.0
    after = view.tree[bundo.STEP_KEY]
    _blender_undoes_to(view, before)
    _blender_undoes_to(view, after)
    assert view.chunks[move_path].get_param("tz").value == pytest.approx(9.0)


def test_an_edit_after_an_undo_leaves_the_old_redo_reachable(tracked):
    """Steps form a tree: Blender may hand back a step on a branch the network left (its
    own redo, or a cook that recorded after the undo), and the walk goes through where the
    two branches meet."""
    view = tracked
    move = view.chunks[_node(view, "Move").name]
    start = view.tree[bundo.STEP_KEY]
    move.get_param("tz").value = 5.0
    five = view.tree[bundo.STEP_KEY]
    _blender_undoes_to(view, start)
    move.get_param("tz").value = 8.0
    _blender_undoes_to(view, five)
    assert move.get_param("tz").value == pytest.approx(5.0)


def test_an_undo_step_from_before_recording_is_the_network_as_opened(tracked):
    """Opening a .blend pushes its first undo step before the network is tracked, so that
    step holds no id, or one an earlier session saved. Undoing to it undoes every edit."""
    view = tracked
    move = view.chunks[_node(view, "Move").name]
    move.get_param("tz").value = 9.0
    _blender_undoes_to(view, "deadbeef:1")
    assert move.get_param("tz").value == pytest.approx(3.0)
    move.get_param("tz").value = 9.0
    del view.tree[bundo.STEP_KEY]
    addon._on_undo(None)
    assert move.get_param("tz").value == pytest.approx(3.0)


def test_undo_brings_a_deleted_chunk_back(tracked):
    view = tracked
    move_path = _node(view, "Move").name
    before = view.tree[bundo.STEP_KEY]
    view.set_selection({move_path})
    view.delete_selected()
    assert move_path not in [n.name for n in view.tree.nodes]
    _blender_undoes_to(view, before)
    assert move_path in [n.name for n in view.tree.nodes]
    assert move_path in {chunk_stage.get_chunk_prim_path(c) for c in view.scene.get_chunks()}


def test_an_undo_step_with_the_same_network_changes_nothing(tracked):
    """Most of Blender's undo steps are not ours (a camera move, a selection)."""
    view = tracked
    assert not bundo.restore(view.tree, view.stage)


def test_the_operators_that_change_the_network_make_undo_steps():
    """They used to push none: Blender's undo knew nothing about the stage, so a step only
    ever half-undid. Now each step carries where the network was (undo.py)."""
    undoable = [addon.USDCHUNKS_OT_open_network, addon.USDCHUNKS_OT_new_network,
                bg.USDCHUNKS_OT_add_node, addon.USDCHUNKS_OT_delete, addon.USDCHUNKS_OT_paste,
                addon.USDCHUNKS_OT_group, addon.USDCHUNKS_OT_set_view_slot,
                gz.USDCHUNKS_OT_transform, br.USDCHUNKS_OT_brush]
    assert all("UNDO" in op.bl_options for op in undoable)
    assert "UNDO" not in addon.USDCHUNKS_OT_copy.bl_options


# ---------------------------------------------------------------------------
# number keys: 1 the Output, 2 and 3 the views -- as in the Qt graph
# ---------------------------------------------------------------------------

def test_one_picks_the_output_and_two_three_the_views():
    keys = {key: props["slot"] for op, key, _mods, props in addon._KEYS
            if op is addon.USDCHUNKS_OT_set_view_slot}
    assert keys == {"ONE": 0, "TWO": 1, "THREE": 2}


def test_slot_buttons_are_named_like_the_qt_graph():
    assert [addon.slot_label(s) for s in (0, 1, 2)] == ["Output [1]", "View [2]", "View [3]"]


def test_the_status_names_the_slot_as_the_key_does(view):
    """Pressing 2 and reading "view 1 active" looked like the wrong view was picked."""
    view.set_selection({_node(view, "Ref").name})
    view.create_view_node()
    assert view.status == "View 2"
    view.set_active_slot(0)
    assert view.status == "Output active"
    view.set_active_slot(1)
    assert view.status == "View 2 active"


def test_the_output_slot_is_refused_in_a_graph_without_one(view):
    """Qt never switches to what the graph lacks: an Output-less slot 0 cooks nothing."""
    outputs = [c for c in view.scene.get_chunks() if chunk_stage.is_output_chunk(c)]
    chunk_graph.delete_chunks(outputs)
    view.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in view.scene.get_chunks()}
    before = view.active_slot()
    view.set_active_slot(0)
    assert view.status == "no Output in this graph"
    assert view.active_slot() == before


# ---------------------------------------------------------------------------
# diving cooks the graph on screen, as Qt does
# ---------------------------------------------------------------------------

def test_diving_in_and_out_cooks_the_graph_on_screen(view, monkeypatch):
    """A dive used to change only the tree. Inside, the viewport kept showing the outer
    graph's cook; that left the group's own meshes and the muting of what is downstream
    of it to whatever cooked next."""
    view.set_selection({_node(view, "Move").name})
    view.group_selection()
    group = next(p for p in view.prims if view.can_dive(p))
    top = view.context
    focused = []
    monkeypatch.setattr(chunk_stage, "recook_focus",
                        lambda stage, scene, context, view_chunk: focused.append(context))

    view.dive_into(group)
    view.dive_out()

    paths = [chunk_stage.get_chunk_prim_path(c) if c is not None else None for c in focused]
    assert paths == [group, top]


def test_tab_inside_a_group_with_no_group_selected_goes_back_out(view, monkeypatch):
    """Tab in a Blender node group leaves it when no group node is selected. Here it said
    "select a chunkgroup to dive into" and stayed: only Ctrl+Tab got back out."""
    view.set_selection({_node(view, "Move").name})
    view.group_selection()
    group = next(p for p in view.prims if view.can_dive(p))
    top = view.context
    monkeypatch.setattr(addon, "get_view", lambda context=None: view)
    op = SimpleNamespace(report=lambda *_a: None)

    assert addon.USDCHUNKS_OT_dive_into.execute(op, None) == {"FINISHED"}, "the one group at the top"
    assert view.context == group
    view.set_selection(set())
    assert addon.USDCHUNKS_OT_dive_into.execute(op, None) == {"FINISHED"}
    assert view.context == top


# ---------------------------------------------------------------------------
# a lofted param named like one of Blender's own node fields
# ---------------------------------------------------------------------------

def test_a_lofted_width_is_the_params_not_the_nodes(view):
    """Every Blender node has `width` and `height` (its size on screen). A group lofting a
    Mesh's width showed the node's size there, 100, and editing it resized the node."""
    mesh = _make(chunk_registry.ChunkRegistry().get_chunk_module("mesh"))
    mesh.name = "Slab"
    view.scene.add_chunk(mesh)
    mesh.get_param("mesh_type").value = "cube"
    mesh.get_param("width").value = 8.0
    view.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in view.scene.get_chunks()}
    view.reload()
    view.set_selection({_node(view, "Slab").name})
    view.group_selection()
    group = next(p for p in view.prims if view.can_dive(p))
    lofted = {q.name for q in chunk_blender.iter_drawable(view.chunks[group])}
    assert "width" in lofted
    node = view.tree.nodes[group]
    assert node["width"] == pytest.approx(8.0)
    assert node.width != pytest.approx(8.0)


# ---------------------------------------------------------------------------
# every chunk gets a node class
# ---------------------------------------------------------------------------

def test_a_chunk_with_private_params_still_gets_a_node(view):
    """Blender refuses an RNA property whose name starts with "_", and one refused property
    failed the whole class: Layer (with its _new_layer_id bookkeeping) had no node at all,
    so it never showed in the Add menu or in a graph."""
    assert bg.ensure_chunk_type("layer") is not None
    layer = _make(chunk_registry.ChunkRegistry().get_chunk_module("layer"))
    layer.name = "Lookdev"
    view.scene.add_chunk(layer)
    view.chunks = {chunk_stage.get_chunk_prim_path(c): c for c in view.scene.get_chunks()}
    view.reload()
    assert "Lookdev" in [n.label for n in view.tree.nodes]


def test_every_chunk_that_builds_gets_a_node_class(view):
    """A class that failed to register only logged at debug level, so a chunk could
    vanish from Blender with nothing to say why."""
    missing = []
    for module in chunk_registry.ChunkRegistry().get_chunk_modules():
        name = getattr(module, "module_name", None)
        if not name or bg.ensure_chunk_type(name) is not None:
            continue
        try:
            built = module.create() if module.loaded else module.load()
        except Exception:
            continue  # needs a package Blender does not have (PySide6, ...)
        if built:
            missing.append(name)
    assert missing == []


def _dome_file_param(view):
    """A Light chunk cooked as a DomeLight, and its texture file param: one its cook makes."""
    node = _add(view, "light")
    light = node.get_chunk()
    light.get_param("light_type").value = "DomeLight"
    light.execute()
    params = [p for p in chunk_blender.iter_drawable(light, include_hidden=True)
              if ChunkFlags.ParamType.FILE in p.get_type()]
    assert params, "a DomeLight has a texture file"
    return node, light, params[0]


def test_a_file_param_a_cook_makes_gets_a_browse_button(view):
    """A DomeLight's texture file drew as bare text: a param made in a cook is an ID
    property on the node, and only a colour got a subtype there."""
    node, light, param = _dome_file_param(view)
    chunk_blender.sync_to_node(node, light)
    key = chunk_blender.prop_key(param)
    assert node.id_properties_ui(key).as_dict()["subtype"] == "FILE_PATH"


def test_a_blend_relative_path_reaches_the_param_absolute(view):
    """Blender's browser writes '//sky.exr' with Relative Paths on; USD cannot resolve it."""
    _node_, _light, param = _dome_file_param(view)
    chunk_blender._write_param(param, "//sky.exr")
    assert param.value == bpy.path.abspath("//sky.exr")
    assert not param.value.startswith("//")
