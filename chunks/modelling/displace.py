"""Displace chunk: push a mesh's points by noise or a wave, along their normals or an axis.

What turns a smooth primitive into a natural thing: a boulder's lumps (a sphere, Noise along
the normal), a tree stump's bark, a rough cast surface, a hand-thrown pot's wobble, a sofa's
fabric creases, a curtain's or a sail's folds (a Wave across it), a rug's ripple, water's
swell. The mesh needs points to move: give a primitive divisions, or Subdivide it first.

Noise is smooth gradient noise, Frequency features per metre, Octaves layered finer and
weaker by Roughness (bigger lumps with smaller ones on them); the same Seed gives the same
shape. Wave is a sine, Wavelength long, advancing along Wave Axis (pleats along X: Wave Axis X,
Direction Z). Group limits it to some points; Falloff fades it out towards the group's edge
over that distance, so a lump doesn't step.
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

# Under usd_chunks, whose handler prints: a warning here reaches the script that ran the chunk.
logger = logging.getLogger(f"usd_chunks.{__name__}")
_LABELED = chunk.ChunkFlags.ParamFlags.LABELED
MODES = ["Noise", "Wave"]
DIRECTIONS = {"Normal": None, "X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
AXES = {"X": 0, "Y": 1, "Z": 2}


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def gradient_noise(p: np.ndarray, seed: int) -> np.ndarray:
    """Perlin-style gradient noise at points (n, 3), roughly in -1..1, smooth, the same for the same seed."""
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(256)
    perm = np.concatenate([perm, perm])
    grads = rng.normal(size=(256, 3))
    grads /= np.linalg.norm(grads, axis=1, keepdims=True)
    cell = np.floor(p).astype(np.int64)
    f = p - cell
    u = _fade(f)
    out = np.zeros(len(p))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ix, iy, iz = (cell[:, 0] + dx) & 255, (cell[:, 1] + dy) & 255, (cell[:, 2] + dz) & 255
                h = perm[perm[perm[ix] + iy] + iz]
                d = f - np.array([dx, dy, dz])
                dot = np.sum(grads[h] * d, axis=1)
                wx = u[:, 0] if dx else 1 - u[:, 0]
                wy = u[:, 1] if dy else 1 - u[:, 1]
                wz = u[:, 2] if dz else 1 - u[:, 2]
                out += wx * wy * wz * dot
    return out * 1.6


def fractal(p, frequency, octaves, roughness, seed):
    total, amp, norm = np.zeros(len(p)), 1.0, 0.0
    for o in range(max(1, int(octaves))):
        total += amp * gradient_noise(p * frequency * (2.0 ** o), seed + 101 * o)
        norm += amp
        amp *= roughness
    return total / norm


def falloff_weights(points, mask, distance):
    """1 inside the group, fading to 0 at `distance` from its nearest point (all 1 with no falloff)."""
    w = mask.astype(np.float64)
    if distance <= 0 or mask.all() or not mask.any():
        return w
    inside = points[mask]
    for i in np.flatnonzero(~mask):
        d = float(np.min(np.linalg.norm(inside - points[i], axis=1)))
        if d < distance:
            t = 1.0 - d / distance
            w[i] = t * t * (3 - 2 * t)
    return w


def offsets(node, points, normals):
    mode = node.get_param("mode").value
    amp = float(node.get_param("amplitude").value)
    if mode == "Noise":
        value = fractal(points, float(node.get_param("frequency").value), int(node.get_param("octaves").value),
                        float(node.get_param("roughness").value), int(node.get_param("seed").value))
    else:
        axis = AXES[node.get_param("wave_axis").value]
        length = max(float(node.get_param("wavelength").value), 1e-9)
        value = np.sin(2 * np.pi * points[:, axis] / length + np.radians(float(node.get_param("phase").value)))
    direction = DIRECTIONS[node.get_param("direction").value]
    dirs = normals if direction is None else np.tile(direction, (len(points), 1))
    return dirs * (amp * value)[:, None]


def execute(node: chunk.Chunk) -> None:
    _upstream, meshes = mesh_edit.upstream_meshes(node)
    readout = node.get_param("readout")
    if not meshes:
        readout.value = "pick a mesh"
        logger.warning("Displace %s: %s", node.name, readout.value)
        return
    stage = node.get_stage()
    notes = []
    for mesh in meshes:
        group = (node.get_param("group").value or "").strip()
        try:
            mask = mesh_edit.resolve(group, mesh, mesh_edit.POINT, mesh.groups, empty_is_all=True)
        except mesh_edit.SelectionError as exc:
            notes.append(mesh_edit.warn(node, mesh, f"{mesh.prim.GetName()}: {exc}"))
            continue
        if not mask.any():
            notes.append(mesh_edit.warn(node, mesh, f"'{group}' has no points"))
            continue
        w = falloff_weights(mesh.points, mask, float(node.get_param("falloff").value))
        by_time = {mesh_edit.reference_time(UsdGeom.Mesh(mesh.prim).GetPointsAttr()): mesh.points}
        for time in mesh.times:
            by_time[time] = mesh.points_at(time)
        # The pattern is measured on the rest shape, so an animated mesh keeps its lumps.
        moved = {}
        for t, p in by_time.items():
            moved[t] = p + offsets(node, mesh.rest, mesh.topo.point_normals(p)) * w[:, None]
        mesh_edit.author_points(stage, mesh, moved)
        notes.append(f"displaced {int(np.count_nonzero(w))} points of {mesh.prim.GetName()}")
    readout.value = "; ".join(notes)


def main():
    c = chunk.Chunk("Displace")
    c.add_params([
        chunk.LineEdit("prim_path", "Mesh", flags=_LABELED | chunk.ChunkFlags.ParamFlags.PRIM_SELECTION),
        chunk.LineEdit("group", "Group", flags=_LABELED,
                       tooltip="The points to move: a group or selection text. Empty: all of them."),
        chunk.Menu("mode", "Mode", menu_items=MODES, default_value="Noise",
                   tooltip="Noise: natural lumps. Wave: a regular ripple (folds, pleats, swell)."),
        chunk.Menu("direction", "Direction", menu_items=list(DIRECTIONS), default_value="Normal",
                   tooltip="Along each point's normal (in and out of the surface) or one world axis."),
        chunk.Slider("amplitude", "Amplitude", default_value=0.01, min_value=-1.0, max_value=1.0, flags=_LABELED,
                     tooltip="How far, at most (noise peaks reach about this)."),
        chunk.Slider("frequency", "Frequency", default_value=10.0, min_value=0.0, max_value=1000.0, flags=_LABELED,
                     tooltip="Noise: features per metre (10: lumps about 10 cm apart)."),
        chunk.Slider("octaves", "Octaves", default_value=3, min_value=1, max_value=8, is_int=True, flags=_LABELED,
                     tooltip="Noise: layers, each twice as fine."),
        chunk.Slider("roughness", "Roughness", default_value=0.5, min_value=0.0, max_value=1.0, flags=_LABELED,
                     tooltip="Noise: how strong each finer layer is, as a share of the one before."),
        chunk.Slider("seed", "Seed", default_value=0, min_value=0, max_value=10000, is_int=True, flags=_LABELED),
        chunk.Menu("wave_axis", "Wave Axis", menu_items=list(AXES), default_value="X",
                   tooltip="Wave: the axis the ripple advances along."),
        chunk.Slider("wavelength", "Wavelength", default_value=0.1, min_value=0.0, max_value=100.0, flags=_LABELED,
                     tooltip="Wave: crest to crest."),
        chunk.Slider("phase", "Phase", default_value=0.0, min_value=-360.0, max_value=360.0, flags=_LABELED,
                     tooltip="Wave: shifts the crests along, in degrees."),
        chunk.Slider("falloff", "Falloff", default_value=0.0, min_value=0.0, max_value=10.0, flags=_LABELED,
                     tooltip="Fades the push out over this distance outside the Group."),
        chunk.Label("readout", "", default_value=""),
    ])
    c.add_callback(_mode_changed, sender=c.get_param("mode"))
    _show(c)
    return c


def _mode_changed(owner, notice, sender):
    _show(owner)


def _show(owner):
    hidden = chunk.ChunkFlags.State.HIDDEN
    noise = owner.get_param("mode").value == "Noise"
    for name, show in (("frequency", noise), ("octaves", noise), ("roughness", noise), ("seed", noise),
                       ("wave_axis", not noise), ("wavelength", not noise), ("phase", not noise)):
        param = owner.get_param(name)
        param.unset_state(hidden) if show else param.set_state(hidden)


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        requirements=["numpy>=2,<3"],
        description="""
        Pushes mesh points by noise or a wave: boulder lumps, bark, fabric creases, folds.

        Points move along their normals or an axis: a boulder's lumps, bark, fabric creases,
        a curtain's folds, a rug's ripple.

        Noise: Frequency (features per metre), Octaves and Roughness, Seed. Wave: Wavelength
        along Wave Axis. Group and Falloff limit it. The mesh needs points: give the primitive
        divisions or Subdivide it first.
        """,
    )
