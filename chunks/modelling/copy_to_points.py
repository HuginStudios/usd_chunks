"""Copy to Points chunk: puts a copy of a prim on each face or point of a group, facing out.

One shield modelled, twenty along the top strake; a bolt on every point of a rail; a lamp on
each face of a ceiling. The copies are a PointInstancer: each instance sits on a face's
middle (or a point), with the copy's Facing Axis turned along the surface normal there, and
its up (+Y, or +Z when Facing Axis is a Y axis) turned towards the world's up as far as the
normal allows. They follow the mesh as it changes, live, and follow the source too: a change
to the shield shows on every copy.

- **Onto**: the mesh the copies go on, and **Group**: which faces or points (On).
- **Source**: the prim to copy. Each copy keeps the source's size and turn (from its own
  transform), not its place. Hide Source hides the original, so only the copies show.
- **Facing Axis**: the source's axis that ends up along the normal (+Z: modelled facing +Z).
- **Spin**: turns each copy about the normal. **Offset**: pushes it out along the normal.
- **Scale**, and **Every**: one copy in so many, in face or point order.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from usd_chunks import chunk

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]

ON = {"Faces": mesh_edit.FACE, "Points": mesh_edit.POINT}
AXES = {"+X": (0, 1.0), "-X": (0, -1.0), "+Y": (1, 1.0), "-Y": (1, -1.0), "+Z": (2, 1.0), "-Z": (2, -1.0)}


def places(topo, points, mask, on):
    """(positions, normals) in the mesh's space: face middles and normals, or points and theirs."""
    if on == mesh_edit.FACE:
        faces = np.flatnonzero(mask)
        return topo.face_centres(points)[faces], topo.face_normals(points)[faces]
    ids = np.flatnonzero(mask)
    return points[ids], topo.point_normals(points)[ids]


def frames(normals, facing="+Z", spin=0.0, world_up=(0.0, 1.0, 0.0)):
    """Rotation matrices (n, 3, 3), row vectors: each takes the Facing Axis onto its normal.

    The source's up (+Y, or +Z when facing along Y) goes towards `world_up` as far as the
    normal allows, then each turns `spin` degrees about the normal.
    """
    n = mesh_edit.unit(np.asarray(normals, dtype=np.float64))
    up = np.broadcast_to(np.asarray(world_up, dtype=np.float64), n.shape).copy()
    # Where the normal is the world's up, any sideways direction will do: take +X.
    parallel = np.abs(np.einsum("ij,ij->i", n, mesh_edit.unit(up))) > 0.999
    up[parallel] = (1.0, 0.0, 0.0)
    side = mesh_edit.unit(np.cross(up, n))
    up = np.cross(n, side)
    angle = np.radians(float(spin))
    side, up = side * np.cos(angle) + up * np.sin(angle), up * np.cos(angle) - side * np.sin(angle)
    axis, sign = AXES[facing]
    rows = np.zeros((len(n), 3, 3))
    # The source's own axes, in order X, Y, Z, become these world directions.
    if axis == 2:
        rows[:, 0], rows[:, 1], rows[:, 2] = side * sign, up, n * sign
    elif axis == 0:
        rows[:, 0], rows[:, 1], rows[:, 2] = n * sign, up, -side * sign
    else:
        rows[:, 0], rows[:, 1], rows[:, 2] = -side * sign, n * sign, up
    return rows


def _quaternions(rows):
    out = []
    for m in rows:
        rot = Gf.Matrix3d(*m.reshape(-1).tolist()).ExtractRotation()
        q = rot.GetQuat()
        out.append(Gf.Quath(q.GetReal(), Gf.Vec3h(*q.GetImaginary())))
    return Vt.QuathArray(out)


def _to_parent(stage, mesh_prim, dest):
    """The matrix from the mesh's own space into the space of the instancer's parent."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    world = cache.GetLocalToWorldTransform(mesh_prim)
    parent = stage.GetPrimAtPath(dest.GetParentPath())
    if parent and parent.IsValid() and not parent.IsPseudoRoot():
        world = world * cache.GetLocalToWorldTransform(parent).GetInverse()
    return np.asarray(world, dtype=np.float64)


def _define_parents(stage, path):
    for parent in path.GetParentPath().GetPrefixes():
        if not stage.GetPrimAtPath(parent).IsValid():
            stage.DefinePrim(parent, "Xform")


def author(stage, dest, source, positions, rows, scale, hide_source, source_turn=None):
    """The PointInstancer at `dest`, one prototype: an internal reference to `source`.

    `source_turn` is the source's own transform without its translation: each copy keeps the
    source's size and turn, and the instancer gives it its place.
    """
    _define_parents(stage, dest)
    inst = UsdGeom.PointInstancer.Define(stage, dest)
    stage.DefinePrim(dest.AppendChild("Prototypes"), "Scope")
    proto = stage.DefinePrim(dest.AppendChild("Prototypes").AppendChild("proto_0"))
    proto.GetReferences().AddInternalReference(source)
    # The instancer places each copy; the source's own place would move them all by it.
    UsdGeom.Xformable(proto).GetXformOpOrderAttr().Set([])
    if source_turn is not None:
        UsdGeom.Xformable(proto).AddTransformOp(opSuffix="copySource").Set(source_turn)
    UsdGeom.Imageable(proto).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
    inst.GetPrototypesRel().SetTargets([proto.GetPath()])
    inst.GetProtoIndicesAttr().Set(Vt.IntArray([0] * len(positions)))
    inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(positions, dtype=np.float32)))
    inst.GetOrientationsAttr().Set(_quaternions(rows))
    inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(np.full((len(positions), 3), scale, dtype=np.float32)))
    if hide_source:
        UsdGeom.Imageable(stage.OverridePrim(source)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    return inst


def execute(node: chunk.Chunk) -> None:
    upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh to copy onto"
        return
    mesh = meshes[0]
    text = (node.get_param("source").value or "").strip()
    source_prim = upstream.GetPrimAtPath(text) if Sdf.Path.IsValidPathString(text) and text.startswith("/") else None
    if not source_prim or not source_prim.IsValid():
        readout.value = mesh_edit.warn(node, mesh, f"no source prim at '{text}'" if text else "pick a source prim")
        return
    source = source_prim.GetPath()
    dest_text = (node.get_param("dest_path").value or "").strip()
    dest = Sdf.Path(dest_text) if dest_text else source.GetParentPath().AppendChild(f"{source.name}_copies")
    if not dest.IsAbsolutePath() or dest.HasPrefix(source) or dest.HasPrefix(mesh.path):
        readout.value = mesh_edit.warn(node, mesh, f"'{dest}' can't hold the copies: give a path beside them")
        return
    on = ON.get(node.get_param("on").value, mesh_edit.FACE)
    try:
        mask = mesh_edit.resolve(node.get_param("group").value, mesh, on, empty_is_all=True)
    except mesh_edit.SelectionError as exc:
        readout.value = mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}")
        return
    every = max(int(node.get_param("every").value), 1)
    if every > 1:
        ids = np.flatnonzero(mask)
        mask = np.zeros_like(mask)
        mask[ids[::every]] = True
    positions, normals = places(mesh.topo, mesh.points, mask, on)
    if not len(positions):
        readout.value = mesh_edit.warn(node, mesh, f"'{node.get_param('group').value}' has no {on}s")
        return
    to_parent = _to_parent(upstream, mesh.prim, dest)
    positions = positions @ to_parent[:3, :3] + to_parent[3, :3]
    normals = mesh_edit.unit(normals @ to_parent[:3, :3])
    positions = positions + normals * float(node.get_param("offset").value)
    rows = frames(normals, node.get_param("facing").value, float(node.get_param("spin").value))
    turn = UsdGeom.Xformable(source_prim).GetLocalTransformation() if source_prim.IsA(UsdGeom.Xformable) else None
    if turn is not None:
        turn = Gf.Matrix4d(turn).SetTranslateOnly(Gf.Vec3d(0.0))
        turn = None if Gf.IsClose(turn, Gf.Matrix4d(1.0), 1e-9) else turn
    author(node.get_stage(), dest, source, positions, rows, float(node.get_param("scale").value),
           bool(node.get_param("hide_source").value), turn)
    readout.value = f"{len(positions)} copies of {source.name} at {dest}"


_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED


def main():
    chunk_api = chunk.Chunk("Copy to Points")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "Onto", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="The mesh the copies go on."),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="Where on it: a group or selection text. Empty: every face (or point)."),
        chunk.Menu("on", "On", menu_items=list(ON), default_value="Faces",
                   tooltip="Faces: one copy on each face's middle. Points: one on each point."),
        chunk.LineEdit("source", "Source", flags=_LABELED | _PF.PRIM_PATHS,
                       tooltip="The prim to copy, e.g. a shield modelled once."),
        chunk.LineEdit("dest_path", "Destination", flags=_LABELED,
                       tooltip="Where the copies go (a PointInstancer). Empty: beside the source,\n"
                               "named after it (/Ship/shield gives /Ship/shield_copies)."),
        chunk.Menu("facing", "Facing Axis", menu_items=list(AXES), default_value="+Z",
                   tooltip="The source's axis that ends up along the surface normal."),
        chunk.Slider("spin", "Spin", default_value=0.0, min_value=-180.0, max_value=180.0, flags=_LABELED,
                     tooltip="Turns each copy about the normal, in degrees."),
        chunk.Slider("offset", "Offset", default_value=0.0, min_value=-1.0, max_value=1.0, flags=_LABELED,
                     tooltip="Pushes each copy out along the normal (negative: in)."),
        chunk.Slider("scale", "Scale", default_value=1.0, min_value=0.0, max_value=10.0, flags=_LABELED),
        chunk.Slider("every", "Every", default_value=1, min_value=1, max_value=20, is_int=True, flags=_LABELED,
                     tooltip="One copy in so many faces (or points), in order."),
        chunk.Checkbox("hide_source", "Hide Source", default_value=True,
                       tooltip="Hide the original, so only the copies show."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="scatter",
        requirements=["numpy>=2,<3"],
        description="""
        Copies a prim onto every face or point of a group, turned to face out along the normal.

        Twenty shields along a top strake, a bolt on each point of a rail. Onto and Group
        say where (faces: one per face middle; points: one per point); Source is the prim
        to copy. Facing Axis is the source's axis that goes along the normal, Spin turns
        about it, Offset pushes out, Every keeps one in so many. Writes a PointInstancer
        (Destination) whose copies follow the mesh and the source live.
        """,
    )
