"""Mirror chunk: models one half and mirrors it, welded down the middle.

The mesh is cut at the mirror plane and the half on the far side goes; what is left is copied
across the plane and joined to itself along it. So a whole cube works as well as a half: model
one side (Extrude, Bevel, a Nudge) and the other side follows.

Direction says which side is kept and where it goes: '+X to -X' keeps the half on the +X side
of the plane and mirrors it to the -X side. Origin moves the plane along that axis, in the
mesh's own space. Points within Weld of the plane are moved onto it and shared by both halves,
so no seam opens; faces lying flat on the plane are taken out (both halves would have them).

Writes the copied faces as a group ('mirrored'). UVs, primvars and groups follow: a face's
copy is in the same groups, with the same UVs (so a texture mirrors too).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]
Map = mesh_edit.Map

DIRECTIONS = ["+X to -X", "-X to +X", "+Y to -Y", "-Y to +Y", "+Z to -Z", "-Z to +Z"]


def _side(points, axis, origin, sign):
    """Each point's distance from the plane, positive on the side that is kept."""
    return (np.asarray(points, dtype=np.float64)[:, axis] - origin) * sign


def _cut(topo, points, side, weld):
    """An Edit with the mesh cut at the plane: faces across it split, the far part of each left out.

    A face with corners on both sides is cut where its edges cross the plane, and only its
    corners on the kept side (or on the plane) stay. Faces all on the far side, and faces lying
    flat on the plane, are taken out by `_keep` after this.
    """
    cuts = mesh_edit.EdgeCuts(topo, points)
    ends = topo.edges
    s0, s1 = side[ends[:, 0]], side[ends[:, 1]]
    across = ((s0 < -weld) & (s1 > weld)) | ((s0 > weld) & (s1 < -weld))
    for e in np.flatnonzero(across).tolist():
        cuts.add(e, s0[e] / (s0[e] - s1[e]))
    corner_side = side[topo.indices]
    near = np.bincount(topo.corner_face, weights=corner_side > weld, minlength=topo.n_faces) > 0
    far = np.bincount(topo.corner_face, weights=corner_side < -weld, minlength=topo.n_faces) > 0
    shaped = {}
    for f in np.flatnonzero(near & far).tolist():
        loop = cuts.loop(f)
        kept = [entry for entry in loop if entry[0] >= topo.n_points or side[entry[0]] >= -weld]
        if len(kept) >= 3:
            shaped[f] = [kept]
    if not cuts.src and not shaped:
        return None
    return cuts.edit(shaped)


def _keep(topo, points, keep):
    """An Edit with only the faces in `keep`, and the points they use."""
    faces = np.flatnonzero(keep)
    corners = keep[topo.corner_face]
    used = np.zeros(topo.n_points, dtype=bool)
    used[topo.indices[corners]] = True
    old = np.flatnonzero(used)
    new_id = np.full(topo.n_points, -1, dtype=np.int64)
    new_id[old] = np.arange(len(old))
    return mesh_edit.Edit(
        counts=topo.counts[faces],
        indices=new_id[topo.indices[corners]],
        points=np.asarray(points)[old],
        point_map=Map.take(old),
        corner_map=Map.take(np.flatnonzero(corners)),
        face_src=faces,
    )


def _mirror(topo, points, axis, origin, on_plane):
    """An Edit with every face and a copy of it across the plane, the copy wound the other way.

    Points in `on_plane` are moved onto the plane and shared by a face and its copy; every other
    point gets a mirrored twin.
    """
    n = topo.n_points
    off = np.flatnonzero(~on_plane)
    twin = np.arange(n)
    twin[off] = n + np.arange(len(off))

    def place(pts):
        pts = np.array(pts, dtype=np.float64)
        pts[on_plane, axis] = origin
        copies = pts[off]
        copies[:, axis] = 2.0 * origin - copies[:, axis]
        return np.concatenate([pts, copies])

    # A copy runs round its face the other way: the same first corner, then the rest backwards.
    local = np.arange(topo.n_corners) - topo.start[topo.corner_face]
    size = topo.counts[topo.corner_face]
    backwards = topo.start[topo.corner_face] + (size - local) % size
    return mesh_edit.Edit(
        counts=np.concatenate([topo.counts, topo.counts]),
        indices=np.concatenate([topo.indices, twin[topo.indices[backwards]]]),
        points=place(points),
        point_map=Map.take(np.concatenate([np.arange(n), off])),
        corner_map=Map.take(np.concatenate([np.arange(topo.n_corners), backwards])),
        face_src=np.concatenate([np.arange(topo.n_faces), np.arange(topo.n_faces)]),
        groups={"mirrored": mesh_edit.Group(mesh_edit.FACE, topo.n_faces + np.arange(topo.n_faces))},
        place=place,
        born=np.zeros(2 * topo.n_faces, dtype=bool),
    )


def mirror(topo, points, direction, origin=0.0, weld=1e-3):
    """The Edit that cuts the mesh at the plane, keeps one side and mirrors it; or a problem string."""
    axis = "XYZ".index(direction[1])
    sign = 1.0 if direction[0] == "+" else -1.0
    weld = max(float(weld), 1e-9)
    edit = None
    side = _side(points, axis, origin, sign)
    cut = _cut(topo, points, side, weld)
    if cut is not None:
        edit = cut
        topo, points = cut.topo, cut.points
        side = _side(points, axis, origin, sign)
    corner_side = side[topo.indices]
    far = np.bincount(topo.corner_face, weights=corner_side < -weld, minlength=topo.n_faces) > 0
    flat = np.bincount(topo.corner_face, weights=np.abs(corner_side) > weld, minlength=topo.n_faces) == 0
    keep = ~far & ~flat
    if not keep.any():
        return "nothing on the kept side of the plane"
    if not keep.all():
        step = _keep(topo, points, keep)
        edit = step if edit is None else mesh_edit.chain(edit, step)
        topo, points = step.topo, step.points
        side = _side(points, axis, origin, sign)
    step = _mirror(topo, points, axis, origin, np.abs(side) <= weld)
    return step if edit is None else mesh_edit.chain(edit, step)  # with the last step's groups


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        return
    stage = node.get_stage()
    name = mesh_edit.valid_group_name(node.get_param("mirror_group").value) or "mirrored"
    direction = node.get_param("direction").value
    if direction not in DIRECTIONS:
        direction = DIRECTIONS[0]
    notes = []
    for mesh in meshes:
        edit = mirror(mesh.topo, mesh.points, direction, float(node.get_param("origin").value),
                      float(node.get_param("weld").value))
        if isinstance(edit, str):
            notes.append(edit)
            continue
        edit.groups = {name: edit.groups["mirrored"]}
        mesh_edit.author_edit(stage, mesh, edit)  # puts any colour under a pick highlight back, carried
        notes.append(f"{mesh.topo.n_faces} -> {len(edit.counts)} faces, {direction}")
    readout.value = "; ".join(notes)


_LABELED = chunk.ChunkFlags.ParamFlags.LABELED


def main():
    chunk_api = chunk.Chunk("Mirror")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.Menu("direction", "Direction", menu_items=DIRECTIONS, default_value=DIRECTIONS[0],
                   tooltip="Which half is kept, and where its copy goes: '+X to -X' keeps the\n"
                           "+X side and mirrors it onto the -X side."),
        chunk.Slider("origin", "Origin", default_value=0.0, min_value=-10.0, max_value=10.0, flags=_LABELED,
                     tooltip="Where the mirror plane sits along the axis, in the mesh's own space."),
        chunk.Slider("weld", "Weld", default_value=0.001, min_value=0.0, max_value=0.1, flags=_LABELED,
                     tooltip="Points this close to the plane go onto it and join both halves."),
        chunk.LineEdit("mirror_group", "Mirror Group", default_value="mirrored", flags=_LABELED,
                       tooltip="The group the copied faces are written to."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="scale",
        requirements=["numpy>=2,<3"],
        description="""
        Mirrors a mesh: model one half, and the other half follows, welded down the middle.

        The mesh is cut at the plane, the far half goes, and the near half is copied across
        and joined to itself, so a whole mesh works as well as a half.
          - Direction: which side is kept and where it goes ('+X to -X').
          - Origin: where the plane sits along that axis, in the mesh's own space.
          - Weld: points this close to the plane go onto it and are shared by both halves.
        Faces lying flat on the plane are taken out. The copies are written to Mirror Group
        ('mirrored'), and take the groups, UVs and primvars of the faces they copy.
        """,
    )
