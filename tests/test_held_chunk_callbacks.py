"""A chunk held until it is wired in still runs the callbacks that show and hide its params.

A Mesh made from the menu in a graph with an Output starts held: blocked, and muted once the
graph recooks. Blocked, it dropped its params' notices, and muted, its callbacks were skipped,
so a new Mesh switched from Cube to Grid kept showing the Cube's params, in usdview and in the
browser editor.
"""

from __future__ import annotations

from usd_chunks import chunk, chunk_stage
from usd_chunks.chunk_flags import ChunkFlags
from usd_chunks.chunk_script import Scene
from usd_chunks.frontends.qt.widgets import ChunkComboBoxWidget
from usd_chunks.graph import engine as chunk_graph


def _held_mesh():
    """A Scene whose Output shows a Cube, plus a Mesh made from the Tab menu, not wired in."""
    scene = Scene.new()
    first = scene.create.cube(prim_path="/geo/first")
    scene.create.output(first)
    entry = next(e for e in chunk_graph.menu_entries()
                 if e.label == "Cube" and (e.module.module_name or "") == "mesh")
    made, error = chunk_graph.create_from_entry(chunk.get_scene(), entry, (0.0, 300.0))
    assert made, error
    return scene, made[0]


def _shown(mesh) -> list[str]:
    """The labels of the Mesh's shape groups that are not hidden."""
    return [g.get_label() for g in mesh.get_my_params(chunk.is_group)
            if not g.has_state(ChunkFlags.State.HIDDEN)]


def test_a_held_mesh_switched_in_its_menu_widget_shows_the_picked_shape(qapp):
    _scene, mesh = _held_mesh()
    assert mesh.is_blocked()
    assert _shown(mesh) == ["Cube"]

    # What picking Grid in usdview's param panel does
    ChunkComboBoxWidget(mesh.get_param("mesh_type")).value_changed("grid")

    assert _shown(mesh) == ["Grid"]
    assert mesh.is_blocked(), "the edit must not wire the Mesh in or cook it"


def test_a_muted_mesh_still_shows_the_picked_shape():
    scene, mesh = _held_mesh()
    stage = scene.get_stage()
    path = str(chunk_stage.get_chunk_prim_path(mesh))
    chunks = {str(chunk_stage.get_chunk_prim_path(c)): c for c in chunk.get_scene().get_chunks()}
    # After any wire, create or delete, the graph recooks to its Output and mutes what that
    # does not reach
    chunk_graph.recook_active(stage, chunk.get_scene(), path.rsplit("/", 1)[0], chunks)
    assert stage.IsLayerMuted(mesh.get_edit_context().identifier)

    chunk_graph.set_param_visibly(mesh, mesh.get_param("mesh_type"), "torus")

    assert _shown(mesh) == ["Torus"]
