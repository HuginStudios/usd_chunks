"""A batch of changes cooks each chunk below it once, expressions included.

A Wedge sets every range inside one batch, and the first solve of that batch cooks
everything below with every new value in place -- expressions resolve on read. The params
reading those ranges through expressions re-announce their values only once the ranges
have changed, i.e. during that first solve, so their solves queued up behind it and cooked
every chunk below a second time with the same values: two cooks per chunk per change.
"""

from __future__ import annotations

import collections

from pxr import Gf, Usd, UsdGeom

from usd_chunks import Scene, chunk, chunk_cook, chunk_registry
from usd_chunks.gizmo import runtime as chunk_gizmo


def _count_cooks(module_name, counts):
    # The registry's copy: the one it calls execute on. Scanning sys.modules instead
    # touched every lazily imported module there, and loading kitti_writer that way fails
    # without OpenEXR.
    module = chunk_registry.ChunkRegistry().get_chunk_module(module_name).module
    original = module.execute

    def counted(node, *args, **kwargs):
        counts[node.name] += 1
        return original(node, *args, **kwargs)

    module.execute = counted
    return lambda: setattr(module, "execute", original)


def test_a_wedge_change_cooks_what_it_drives_once():
    with Scene() as scene:
        wedge = scene.create.wedge(seed=3, count=8, ranges="x 1 9\ny 1 9\nz 1 9")
        place = scene.create.transform(wedge, tx="@Wedge.x@", ty="@Wedge.y@", tz="@Wedge.z@")
        wedge.get_param("current_index").value = 1  # past the first change's binding

        counts = collections.Counter()
        restore = _count_cooks("transform", counts)
        try:
            wedge.get_param("current_index").value = 2
        finally:
            restore()

        assert counts[place.name] == 1, f"cooked {counts[place.name]} times for one change"
        assert place.get_param("tx").value == wedge.get_param("x").value


def test_setting_a_whole_vector_cooks_once():
    """Each component's change solved on its own: one vector set cooked everything below
    length + 1 times. A handle drag cooked what was below it four times per mouse move."""
    with Scene() as scene:
        cube = scene.create.cube(prim_path="/box")
        dup = scene.create.duplicate_prim(cube, source_prim="/box")
        place = scene.create.transform(dup)

        counts = collections.Counter()
        restores = [_count_cooks("duplicate_prim", counts), _count_cooks("transform", counts)]
        try:
            dup.get_param("copy_translate").value = (1.0, 2.0, 3.0)
        finally:
            for restore in restores:
                restore()

        assert counts[dup.name] == 1, f"cooked {counts[dup.name]} times for one vector set"
        assert counts[place.name] == 1, f"cooked {counts[place.name]} times below it"
        assert tuple(dup.get_param("copy_translate").value) == (1.0, 2.0, 3.0)


def test_deferred_work_runs_once_after_the_batch():
    """Asked for under one key any number of times, it runs once, after the solves."""
    runs = []
    assert chunk_cook.defer_to_batch_end("k", lambda: runs.append("now")) is False
    with chunk_cook.batched_solve():
        for _ in range(5):
            assert chunk_cook.defer_to_batch_end("k", lambda: runs.append("batch"))
        assert runs == []
    assert runs == ["batch"]


def test_values_set_in_a_change_block_cook_once():
    """chunk.change_block(): a script setting two values cooks once, with both in place."""
    with Scene() as scene:
        place = scene.create.transform()
        counts = collections.Counter()
        restore = _count_cooks("transform", counts)
        try:
            place.get_param("tx").value = 1.0
            place.get_param("ty").value = 2.0
            apart = counts[place.name]
            counts.clear()
            with chunk.change_block():
                place.get_param("tx").value = 3.0
                place.get_param("ty").value = 4.0
                assert counts[place.name] == 0, "cooked inside the block"
        finally:
            restore()

        assert apart == 2
        assert counts[place.name] == 1, f"cooked {counts[place.name]} times for one block"
        assert (place.get_param("tx").value, place.get_param("ty").value) == (3.0, 4.0)


def test_a_handle_move_cooks_once():
    """A handle write sets several params -- a translate handle's x, y and z, or a solve
    hook's whole set (the Transform handle sets nine) -- and each set solved everything below
    on its own: one handle move cooked the chunk once per param it wrote."""
    with Scene() as scene:
        cube = scene.create.cube(prim_path="/box")
        place = scene.create.transform(cube, primpath_location="/box")

        counts = collections.Counter()
        restore = _count_cooks("transform", counts)
        try:
            moved = Gf.Matrix4d().SetTranslate(Gf.Vec3d(4.0, 5.0, 6.0))
            chunk_gizmo.apply_bindings(place, "transform", moved)
        finally:
            restore()

        assert counts[place.name] == 1, f"cooked {counts[place.name]} times for one handle move"
        assert tuple(place.get_param(n).value for n in ("tx", "ty", "tz")) == (4.0, 5.0, 6.0)


def test_a_pivot_drag_cooks_once():
    """Dragging the pivot handle sets the three pivot params, and translate as well to hold
    the object still, and each set solved everything below on its own: one pivot move on a
    turned Transform cooked it five times."""
    with Scene() as scene:
        cube = scene.create.cube(prim_path="/box")
        place = scene.create.transform(cube, primpath_location="/box", rz=30.0)
        box = UsdGeom.Xformable(scene.get_stage().GetPrimAtPath("/box"))
        before = box.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        counts = collections.Counter()
        restore = _count_cooks("transform", counts)
        try:
            assert chunk_gizmo.apply_offset(place, "transform", (1.0, 2.0, 3.0))
        finally:
            restore()

        assert counts[place.name] == 1, f"cooked {counts[place.name]} times for one pivot move"
        assert any(place.get_param(n).value for n in ("px", "py", "pz")), "the pivot moved"
        after = box.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        assert Gf.IsClose(after, before, 1e-6), "and the box stayed where it was"
