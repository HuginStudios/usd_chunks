"""Select chunk: picks faces, points or edges of a mesh and writes them as a named group.

The group is a `UsdGeom.Subset` under the mesh. The modelling chunks after this one (Extrude,
Delete, Move Points, ...) take it by name, so the pick stays one editable step in the network.

Ways to pick, by Method:

- **Pick**: click faces, points or edges in the viewport with the brush (B), or type them:
  `faces 0-11 14`. Each click, drag or typed edit changes one param, so it is one undo step.
  Picked numbers are only right for the mesh they were picked on. The chunk notes the
  face and point counts when you pick, and warns when they change above it.
- **Box**: inside a box; drag its faces in the viewport.
- **Sphere**: within a radius of a centre.
- **Facing**: faces (or points) whose normal is within an angle of a direction.
- **Field**: where a primvar (a field such as Edge Field's or Noise Field's) is in a range.

Box, Sphere and Facing are measured on the rest position (primvars:rest) when the mesh has
one, so an animated mesh keeps the same pick on every frame.

A group that comes out empty is still written, and the readout and the log say so, with where
the mesh is, since the chunks below it then leave the mesh as it was.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
from pxr import UsdGeom

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

logger = logging.getLogger(__name__)

_ELEMENTS = {"Faces": mesh_edit.FACE, "Points": mesh_edit.POINT, "Edges": mesh_edit.EDGE}
_METHODS = ["Pick", "Box", "Sphere", "Facing", "Field"]
_BOX_FACES = ("px", "nx", "py", "ny", "pz", "nz")

# A pick in progress: {chunk: [(element, ids)]}, written to the param once, on release.
_STROKES: dict = {}


def _value(node, name):
    param = node.get_param(name)
    return None if param is None else param.value


def _element(node):
    return _ELEMENTS.get(_value(node, "element"), mesh_edit.FACE)


def _positions(mesh, element):
    """One position per element, in the mesh's own space, at rest."""
    rest = mesh.rest
    if element == mesh_edit.POINT:
        return rest
    if element == mesh_edit.FACE:
        return mesh.topo.face_centres(rest)
    edges = mesh.topo.edges
    return (rest[edges[:, 0]] + rest[edges[:, 1]]) * 0.5


def _by_box(node, mesh, element):
    lo = np.array([-_value(node, "nx"), -_value(node, "ny"), -_value(node, "nz")], dtype=float)
    hi = np.array([_value(node, "px"), _value(node, "py"), _value(node, "pz")], dtype=float)
    pos = _positions(mesh, element)
    return np.all((pos >= lo) & (pos <= hi), axis=1)


def _by_sphere(node, mesh, element):
    centre = np.array([_value(node, n) for n in ("cx", "cy", "cz")], dtype=float)
    radius = float(_value(node, "sphere_radius") or 0.0)
    return np.linalg.norm(_positions(mesh, element) - centre, axis=1) <= radius


def _by_facing(node, mesh, element):
    direction = mesh_edit.unit(np.array([_value(node, n) for n in ("dx", "dy", "dz")], dtype=float))
    if not np.any(direction):
        return np.zeros(mesh_edit.element_count(mesh.topo, element), dtype=bool)
    limit = np.cos(np.radians(float(_value(node, "angle") or 0.0)))
    topo = mesh.topo
    if element == mesh_edit.POINT:
        return topo.point_normals(mesh.rest) @ direction >= limit - 1e-9
    faces = topo.face_normals(mesh.rest) @ direction >= limit - 1e-9
    return mesh_edit.convert(topo, faces, mesh_edit.FACE, element)


def _by_field(node, mesh, element):
    name = (_value(node, "field") or "").strip()
    primvar = UsdGeom.PrimvarsAPI(mesh.prim).GetPrimvar(name) if name else None
    if not primvar or not primvar.HasValue():
        raise mesh_edit.SelectionError(f"the mesh has no primvar '{name}'")
    values = np.asarray(primvar.ComputeFlattened(), dtype=np.float64)
    if values.ndim > 1:
        values = values.mean(axis=1)
    inside = (values >= float(_value(node, "field_min"))) & (values <= float(_value(node, "field_max")))
    topo = mesh.topo
    by_count = {topo.n_points: mesh_edit.POINT, topo.n_faces: mesh_edit.FACE}
    source = {UsdGeom.Tokens.uniform: mesh_edit.FACE}.get(primvar.GetInterpolation(), by_count.get(len(values)))
    if source is None or len(values) != mesh_edit.element_count(topo, source):
        raise mesh_edit.SelectionError(f"'{name}' isn't one value per point or per face")
    return mesh_edit.convert(topo, inside, source, element)


def _counts_text(mesh):
    return f"{mesh.topo.n_faces} {mesh.topo.n_points}"


def select(node, mesh):
    """The bool mask this chunk picks on `mesh`, over its element type."""
    element = _element(node)
    method = _value(node, "method")
    if method == "Box":
        return _by_box(node, mesh, element)
    if method == "Sphere":
        return _by_sphere(node, mesh, element)
    if method == "Facing":
        return _by_facing(node, mesh, element)
    if method == "Field":
        return _by_field(node, mesh, element)
    return mesh_edit.resolve(_value(node, "picked"), mesh, element, empty_is_all=False)


def _empty_hint(node, mesh, element):
    """Why a pick came out empty, and where to look: for Box and Sphere, where the mesh is."""
    method = _value(node, "method")
    pos = _positions(mesh, element)
    where = ""
    if len(pos):
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        where = ("; the mesh's " + element + "s span x, y, z ("
                 + ", ".join(f"{a:.3g}..{b:.3g}" for a, b in zip(lo, hi)) + ") in its own space")
    if method == "Box":
        return "nothing is inside the box" + where
    if method == "Sphere":
        return "nothing is within Radius of the centre" + where
    if method == "Facing":
        return "no normal is within Angle of the direction: widen Angle or check the direction"
    if method == "Field":
        return "no value is between Min and Max"
    return "nothing is picked: click in the viewport or type numbers into Picked"


def _report(node, text):
    if readout := node.get_param("readout"):
        readout.value = text


def execute(node: chunk.Chunk) -> None:
    """Write the group, and a highlight of it when Show is on."""
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    if not meshes:
        _report(node, "pick a mesh")
        return
    name = mesh_edit.valid_group_name(_value(node, "group")) or "selected"
    element = _element(node)
    stage = node.get_stage()
    notes = []
    for mesh in meshes:
        try:
            mask = select(node, mesh)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        topo = mesh.topo
        group = mesh_edit.Group(element, mesh_edit.mask_to_indices(topo, mask, element))
        mesh_edit.write_groups(stage, mesh.path, {name: group}, topo)
        if _value(node, "show"):
            mesh_edit.author_highlight(stage, mesh, mask, element)
        else:
            mesh_edit.clear_highlight(stage, mesh)
        if not mask.any():
            # An empty group isn't an error, but the chunks below it then do nothing: say so here.
            hint = _empty_hint(node, mesh, element)
            notes.append(f"'{name}' is empty: {hint}")
            logger.warning("%s: the group '%s' on %s is empty: %s", node.name, name, mesh.path, hint)
        else:
            notes.append(f"'{name}': {mesh_edit.describe(mask, element)}")
        picked_on = _value(node, "picked_on") or ""
        if _value(node, "method") == "Pick" and picked_on and picked_on != _counts_text(mesh):
            notes.append("the mesh above changed since the pick; numbers may point at other faces")
            logger.warning("%s: %s changed since its faces were picked (%s faces and points, now %s)",
                           node.name, mesh.path, picked_on, _counts_text(mesh))
    _report(node, "; ".join(notes))


# -- picking in the viewport -----------------------------------------------------


def _nearest(mesh, element, local):
    """The element nearest each local-space point."""
    if element == mesh_edit.FACE:
        tris, face_of_tri = mesh_edit.fan_triangles(mesh.topo)
        tri, _bary, _dist = mesh_edit.closest_on_triangles(mesh.points, tris, local)
        return face_of_tri[tri]
    if element == mesh_edit.POINT:
        d = np.linalg.norm(mesh.points[None, :, :] - local[:, None, :], axis=2)
        return np.argmin(d, axis=1)
    edges = mesh.topo.edges
    a = mesh.points[edges[:, 0]]
    ab = mesh.points[edges[:, 1]] - a
    out = []
    for q in local:
        t = np.clip(np.einsum("ij,ij->i", q - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30), 0, 1)
        out.append(int(np.argmin(np.linalg.norm(a + ab * t[:, None] - q, axis=1))))
    return np.asarray(out, dtype=np.int64)


def _within(mesh, element, local, radius):
    """Every element whose position is within `radius` of a local point."""
    pos = _positions(mesh, element) if element != mesh_edit.POINT else mesh.points
    if element == mesh_edit.FACE:
        pos = mesh.topo.face_centres(mesh.points)
    found = set()
    for q in local:
        found.update(np.flatnonzero(np.linalg.norm(pos - q, axis=1) <= radius).tolist())
    return found


def picked_ids(node, mesh, world_points):
    """The elements a click or brush dab at `world_points` lands on."""
    element = _element(node)
    local = mesh_edit.world_to_local(mesh.prim, world_points)
    ids = set(_nearest(mesh, element, local).tolist())
    radius = float(_value(node, "radius") or 0.0)
    if radius > 0:
        ids |= _within(mesh, element, local, radius)
    return sorted(ids)


def _unpack(sample):
    point = sample[0] if isinstance(sample, (tuple, list)) else sample
    return [float(point[0]), float(point[1]), float(point[2])]


def gizmo_stroke(node, gizmo, samples):
    """Collect the elements under the brush; the param is written once, on release."""
    if gizmo != "pick":
        return False
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    if not meshes:
        return False
    points = [_unpack(s) for s in samples]
    ids = picked_ids(node, meshes[0], points)
    _STROKES.setdefault(id(node), []).extend(ids)
    return bool(ids)


def add_picked(node, ids, mesh=None):
    """Add (or with Pick Mode Remove, take away) element ids from the Picked text."""
    if not ids:
        return
    element = _element(node)
    remove = _value(node, "pick_mode") == "Remove"
    if element == mesh_edit.EDGE:
        edges = mesh.topo.edges[np.asarray(sorted(set(ids)))]
        words = [f"{'^' if remove else ''}{a}/{b}" for a, b in edges]
        new = f"edges {' '.join(words)}"
    else:
        text = mesh_edit.compact_text(element, ids)
        if remove:
            head, _, rest = text.partition(" ")
            text = head + " " + " ".join("^" + w for w in rest.split())
        new = text
    old = (_value(node, "picked") or "").strip()
    combined = f"{old} {new}".strip()
    if mesh is not None and element != mesh_edit.EDGE and _only_numbers(combined):
        mask = mesh_edit.resolve(combined, mesh, element, empty_is_all=False)
        combined = mesh_edit.compact_text(element, np.flatnonzero(mask))
    with chunk.change_block():
        node.get_param("picked").value = combined
        if mesh is not None:
            node.get_param("picked_on").value = _counts_text(mesh)


def _only_numbers(text):
    words = text.replace(",", " ").split()
    return all(w.lower() in ("face", "faces", "point", "points") or w.lstrip("^").replace("-", "").isdigit() for w in words)


def _stroke_started(owner, notice, sender):
    _STROKES[id(owner)] = []


def _stroke_finished(owner, notice, sender):
    ids = _STROKES.pop(id(owner), [])
    if not ids:
        return
    _upstream, meshes = mesh_edit.upstream_meshes(owner)
    add_picked(owner, ids, meshes[0] if meshes else None)


def _clear_picked(owner, notice, sender):
    with chunk.change_block():
        owner.get_param("picked").value = ""
        owner.get_param("picked_on").value = ""


def gizmo_hidden(node, gizmo):
    """Show only the handles of the current Method."""
    method = _value(node, "method")
    return {"pick": method != "Pick", "box": method != "Box", "radius": method != "Sphere"}.get(gizmo, False)


def gizmo_offset(node, gizmo):
    if gizmo == "radius":
        return tuple(float(_value(node, n)) for n in ("cx", "cy", "cz"))
    return None


_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED
_GF = chunk.ChunkFlags.GroupFlags.LABELED | chunk.ChunkFlags.GroupFlags.COLLAPSABLE


def _slider(name, label, default, lo, hi, tooltip="", is_int=False):
    return chunk.Slider(name, label, default_value=default, min_value=lo, max_value=hi, is_int=is_int,
                        flags=_LABELED, tooltip=tooltip)


def main():
    chunk_api = chunk.Chunk("Select")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="The mesh to pick on."),
        chunk.LineEdit("group", "Group", default_value="selected", flags=_LABELED,
                       tooltip="The name of the group this writes. Chunks below take it by this name."),
        chunk.Menu("element", "Element", menu_items=list(_ELEMENTS), default_value="Faces",
                   tooltip="Pick faces, points or edges."),
        chunk.Menu("method", "Method", menu_items=_METHODS, default_value="Pick",
                   tooltip="Pick: click in the viewport or type numbers. Box, Sphere, Facing and\n"
                           "Field pick by position, direction or a field's value."),
        chunk.Checkbox("show", "Show", default_value=True,
                       tooltip="Colour the group orange on the mesh, so you can see it. The next\n"
                               "chunk that changes the mesh puts the colour back."),
        chunk.Label("readout", "", default_value=""),
    ])

    pick = chunk.Group("pick_grp", "Pick", flags=_GF)
    pick.add_params([
        chunk.LineEdit("picked", "Picked", flags=_LABELED,
                       tooltip="What is picked, as text: 'faces 0-11 14', 'points 3 4', 'edges 3/7',\n"
                               "or group names. '^' takes a word away: '* ^top'.\n"
                               "Clicks in the viewport add to it."),
        chunk.Menu("pick_mode", "Click", menu_items=["Add", "Remove"], default_value="Add",
                   tooltip="Whether a click adds to the pick or takes away from it."),
        _slider("radius", "Brush Size", 0.0, 0.0, 10.0,
                "0: a click picks the one element under the cursor. Bigger: dragging picks\n"
                "everything within this distance."),
        chunk.Button("clear", "Clear"),
        chunk.LineEdit("picked_on", "Picked On", tooltip="Face and point counts when the pick was made."),
    ])
    pick.get_param("picked_on").set_state(chunk.ChunkFlags.State.HIDDEN)

    box = chunk.Group("box_grp", "Box", flags=_GF)
    box.add_params([_slider(n, label, 0.5, -100.0, 100.0,
                            "Distance from the mesh's origin to this face, outward. Negative puts the face\n"
                            "past the origin, for a box away from it: +X 9 and -X -7 pick from x 7 to 9.")
                    for n, label in zip(_BOX_FACES, ("+X", "-X", "+Y", "-Y", "+Z", "-Z"))])

    sphere = chunk.Group("sphere_grp", "Sphere", flags=_GF)
    sphere.add_params([_slider(n, f"Centre {n[1].upper()}", 0.0, -100.0, 100.0) for n in ("cx", "cy", "cz")])
    sphere.add_param(_slider("sphere_radius", "Radius", 0.5, 0.0, 100.0))

    facing = chunk.Group("facing_grp", "Facing", flags=_GF)
    facing.add_params([
        _slider("dx", "Direction X", 0.0, -1.0, 1.0),
        _slider("dy", "Direction Y", 1.0, -1.0, 1.0),
        _slider("dz", "Direction Z", 0.0, -1.0, 1.0),
        _slider("angle", "Angle", 30.0, 0.0, 180.0, "Picks faces whose normal is within this many degrees."),
    ])

    field = chunk.Group("field_grp", "Field", flags=_GF)
    field.add_params([
        chunk.LineEdit("field", "Primvar", flags=_LABELED, tooltip="A primvar on the mesh, one value per point or face."),
        _slider("field_min", "Min", 0.5, -10.0, 10.0),
        _slider("field_max", "Max", 10.0, -10.0, 10.0),
    ])
    for grp in (box, sphere, facing, field):
        grp.set_state(chunk.ChunkFlags.State.COLLAPSED)
    chunk_api.add_params([pick, box, sphere, facing, field])

    chunk_api.add_callback(_clear_picked, sender=pick.get_param("clear"))
    chunk_api.add_callback(_stroke_started, notice_alias=chunk.ChunkNoticeAlias.GIZMO_START)
    chunk_api.add_callback(_stroke_finished, notice_alias=chunk.ChunkNoticeAlias.GIZMO_STOP)
    return chunk_api


def config():
    return chunk.DefaultConfig(
        waits_for_wiring=True,
        category=chunk.StandardCategory.MODELLING,
        icon="box_select",
        requirements=["numpy>=2,<3"],
        gizmos=[
            chunk.Gizmo("pick", type="brush", label="Pick", anchor="prim_path",
                        driver=("pick_grp.radius",)),
            chunk.Gizmo("box", type="box", label="Select Box", anchor="prim_path",
                        driver=[f"box_grp.{n}" for n in ("px", "nx", "py", "ny", "pz", "nz")]),
            chunk.Gizmo("radius", type="sphere", label="Select Sphere", anchor="prim_path",
                        driver="sphere_grp.sphere_radius"),
        ],
        description="""
        Picks faces, points or edges of a mesh by click, numbers, box, sphere, facing or field.

        Writes the pick as a named group (a GeomSubset under the mesh) that the modelling
        chunks below take by name: Extrude 'top', Delete 'selected', and so on.

        Methods:
          - Pick: click faces, points or edges in the viewport with the brush, or type
            them ('faces 0-11 14', 'edges 3/7'). Each click is one undo step. Warns when
            the mesh above changes, because picked numbers may then mean other faces.
          - Box: inside a box; drag its faces in the viewport. Each face is a distance
            from the mesh's origin; negative ones place a box away from it.
          - Sphere: within a radius of a centre.
          - Facing: normals within Angle of a direction (up by default).
          - Field: where a primvar's value is between Min and Max.

        Show colours the group orange on the mesh until a chunk below changes the mesh.
        An empty pick is reported (with the mesh's bounds for Box and Sphere).
        """,
    )
