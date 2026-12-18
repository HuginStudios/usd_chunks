"""Cable chunk: runs an electrical cable between two parts, hanging as a real one does and following them as
they move.

A camera's USB lead down a robot's arm, a servo's three wires to the next joint, a sensor's cable clipped along
a frame. Each end sits on a prim (a socket on a part) and leaves it straight, along the socket's axis, through a
plug; Clips hold it on the way. The cable has a fixed Length: pull the ends apart and it straightens, bring them
together and it bows and droops. Its shape is worked out every frame from the last (a stiff, heavy cable settling
where its ends and clips hold it), so on an animated arm it swings with the links instead of being redrawn from
nothing. Same inputs, same cable, bit for bit.

- **From** / **To**: the parts the cable runs between. **Offset**: where on the part (x y z in its own space),
  **Direction**: the way the cable leaves it (x y z in its own space, out of the socket). **Plug**: None,
  USB-C, Servo (a 3-pin header plug) or Round (a moulded boot).
- **Clips**: points it is held at on the way, in order, each `prim x y z` (in that prim's space), separated by
  `;` (a zip tie on a link, a clip on a frame). The cable's bending carries it on through a clip, so it
  doesn't fold there.
- **Avoid**: parts it keeps out of (their meshes, and their children's), e.g. the robot it runs along: it
  lies on them instead of through them.
- **Length**: the cable's length. 0: Slack longer than its route at its longest (each leg between clips at
  its longest over every frame). **Slack**: how much longer, 0.15 = 15% (a servo lead loops: 0.5).
- **Stiffness**: 0 is a soft wire that droops between holds, 1 a stiff lead that arcs.
- **Kind**: Round (one jacketed cable, Diameter across), Flat (Wires side by side, a servo lead) or Twisted
  (Wires twisted round each other). **Wire Diameter**, **Colours** (one name per wire, e.g. `brown red orange`,
  or one for the jacket).
- **Every Frame**: work it out over the stage's frame range (time samples), parts moved by keyed chunks too
  (baked_frames); when nothing it follows moves over the range, one still cable with no time samples (the
  first frame's). Off: one still cable, from the parts as they stand when it cooks.

Writes an Xform at Destination (empty: beside the From prim, named after this chunk) with a mesh per wire (or
the jacket) and one per plug, and their MaterialX looks under it.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import re
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.linalg import solve_banded
from scipy.spatial import cKDTree

from usd_chunks import chunk, chunk_stage

for _name in ("mesh_edit", "profile_solid", "shapes", "sweep", "rounded_box"):
    if _name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_name, Path(__file__).with_name(f"{_name}.py"))
        sys.modules[_name] = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(sys.modules[_name])
sweep = sys.modules["sweep"]
rounded_box = sys.modules["rounded_box"]

logger = logging.getLogger(f"usd_chunks.{__name__}")

_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

KINDS = ["Round", "Flat", "Twisted"]
PLUGS = ["None", "USB-C", "Servo", "Round"]
#: plug body (width, height, length, corner radius), metres, its socket face at 0 and the cable leaving at length
PLUG_SHAPES = {"USB-C": (0.0115, 0.0065, 0.020, 0.0025), "Servo": (0.0076, 0.0026, 0.014, 0.0004),
               "Round": (0.008, 0.008, 0.018, 0.0039)}
PLUG_COLOUR = {"USB-C": "black", "Servo": "black", "Round": "black"}
COLOURS = {"black": (0.02, 0.02, 0.02), "red": (0.55, 0.03, 0.02), "white": (0.8, 0.8, 0.78),
           "brown": (0.25, 0.12, 0.05), "orange": (0.8, 0.3, 0.02), "yellow": (0.8, 0.65, 0.05),
           "blue": (0.03, 0.12, 0.5), "green": (0.04, 0.35, 0.08), "grey": (0.3, 0.3, 0.3)}
#: settling: iterations on the first frame and on each frame after (it starts from the frame before)
FIRST_ITERATIONS, ITERATIONS = 1500, 120
SIDES = 10


class CableError(ValueError):
    """Something in the cable's inputs that can't be used: a missing prim, a bad number."""


def _vec(text, what, default=None):
    found = [float(v) for v in _NUMBER.findall(text or "")]
    if not found and default is not None:
        return np.asarray(default, dtype=np.float64)
    if len(found) != 3:
        raise CableError(f"{what} needs three numbers, x y z")
    return np.asarray(found, dtype=np.float64)


def parse_clips(text):
    """[(prim path, local x y z)] from `prim x y z; prim x y z`."""
    out = []
    for item in (text or "").split(";"):
        item = item.strip()
        if not item:
            continue
        path, _, rest = item.partition(" ")
        if not Sdf.Path.IsValidPathString(path):
            raise CableError(f"clip '{item}' needs a prim path first")
        out.append((path, _vec(rest, f"clip at {path}", default=(0.0, 0.0, 0.0))))
    return out


def colour_names(text, count):
    names = [n.lower() for n in (text or "").split()] or ["black"]
    for n in names:
        if n not in COLOURS:
            raise CableError(f"'{n}' isn't a colour I know: {', '.join(COLOURS)}")
    return [names[i % len(names)] for i in range(count)]


def _world(stage, path, time, cache=None):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        raise CableError(f"there is no prim at {path}")
    cache = cache or UsdGeom.XformCache(time)
    return np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)


def _point(m, local):
    return local @ m[:3, :3] + m[3, :3]


def _direction(m, local):
    d = local @ m[:3, :3]
    n = np.linalg.norm(d)
    if n < 1e-12:
        raise CableError("a Direction can't be 0 0 0")
    return d / n


def keep_length(x, free, seg, steps=3):
    """Pull every segment back to its length at once: Newton steps on the chain's length constraints,
    a tridiagonal solve each (fixed points don't move)."""
    w = free.astype(np.float64)
    band = np.zeros((3, len(x) - 1))               # LAPACK band form: above, on and below the diagonal
    for _ in range(steps):
        d = np.diff(x, axis=0)
        length = np.linalg.norm(d, axis=1)
        n = d / np.maximum(length, 1e-12)[:, None]
        diag = w[:-1] + w[1:]
        rigid = diag < 0.5                            # both ends held: nothing to solve
        diag = np.where(rigid, 1.0, diag) + 1e-9
        couple = -w[1:-1] * np.einsum("ij,ij->i", n[:-1], n[1:])
        band[0, 1:], band[1], band[2, :-1] = couple, diag, couple
        rhs = np.where(rigid, 0.0, -(length - seg))
        lam = solve_banded((1, 1), band, rhs, check_finite=False)
        push = n * lam[:, None]
        move = np.zeros_like(x)
        move[:-1] -= push * w[:-1, None]
        move[1:] += push * w[1:, None]
        # damped: no point moves more than half a segment a step, so a cable pulled tighter than it can
        # reach stays a stretched cable instead of a tangle
        biggest = float(np.max(np.linalg.norm(move, axis=1)))
        x += move * min(1.0, 0.5 * seg / max(biggest, 1e-12))
    return x


def bending_matrix(count, held, weight):
    """(I + weight D'D) in LAPACK band form (two diagonals each side), D the second difference: one implicit
    bending step. Rows of held points are the identity, so they stay put."""
    ab = np.zeros((5, count))
    ab[2] = 1.0
    for j in range(1, count - 1):                 # each bend at j adds weight * (1, -2, 1)'(1, -2, 1)
        for r, cr in ((j - 1, 1.0), (j, -2.0), (j + 1, 1.0)):
            for c, cc in ((j - 1, 1.0), (j, -2.0), (j + 1, 1.0)):
                ab[2 + r - c, c] += weight * cr * cc
    for i in held:
        for c in range(max(0, i - 2), min(count, i + 3)):
            ab[2 + i - c, c] = 1.0 if c == i else 0.0
    return ab


class Obstacles:
    """The surfaces of the parts a cable keeps out of: each mesh's points (thinned to one per `cell`) with their
    normals, in its own space; at a time, all of them in the world in one KD-tree. A cable point closer than
    its radius to the nearest surface point, on the inside of its normal, is moved out along it."""

    def __init__(self, stage, roots, cell=0.002):
        self.parts = []
        for root in roots:
            top = stage.GetPrimAtPath(root)
            if not top or not top.IsValid():
                raise CableError(f"there is no prim at {root} to keep out of")
            for prim in Usd.PrimRange(top):
                if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible" \
                        or UsdGeom.Imageable(prim).ComputePurpose() not in ("default", "render"):
                    continue
                pts, normals = _surface(UsdGeom.Mesh(prim))
                if len(pts):
                    keep = _thin(pts, cell)
                    self.parts.append((prim.GetPath(), pts[keep], normals[keep]))

    def at(self, stage, time):
        """(points, normals, tree) of every part in the world at `time`."""
        if not self.parts:
            return None
        cache = UsdGeom.XformCache(time)
        pts, normals = [], []
        for path, p, n in self.parts:
            m = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)), dtype=np.float64)
            pts.append(p @ m[:3, :3] + m[3, :3])
            w = n @ m[:3, :3]
            normals.append(w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12))
        pts, normals = np.vstack(pts), np.vstack(normals)
        return pts, normals, cKDTree(pts)


def _surface(mesh):
    """A mesh's points and area-weighted vertex normals (faces fanned into triangles)."""
    pts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    if not len(pts) or not len(counts):
        return np.zeros((0, 3)), np.zeros((0, 3))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris = [np.stack([idx[starts[c >= k]], idx[starts[c >= k] + k - 2], idx[starts[c >= k] + k - 1]], axis=1)
            for c in [counts] for k in range(3, int(counts.max()) + 1)]
    tris = np.vstack(tris)
    face = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        face = -face
    normals = np.zeros_like(pts)
    for k in range(3):
        np.add.at(normals, tris[:, k], face)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return pts, normals


def _thin(pts, cell):
    """The first point in each `cell`-sized cube, in point order."""
    keys = np.floor(pts / cell).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(first)


def push_out(x, free, world, radius, most):
    """Move the free points that are within `radius` of a surface, or just inside it, out along its normal, at
    most `most` a step (a point deep inside a thick part, or past a thin one, comes out over several steps
    instead of jumping and tearing the cable)."""
    if world is None:
        return x
    pts, normals, tree = world
    _, i = tree.query(x)
    depth = np.einsum("ij,ij->i", x - pts[i], normals[i])
    hit = free & (depth < radius) & (depth > -8.0 * radius)
    x[hit] += normals[i][hit] * np.minimum(radius - depth[hit], most)[:, None]
    return x


def settle(x, fixed, seg, gravity, stiffness, iterations, world=None, radius=0.0):
    """The cable's points after `iterations` steps of settling: each step lets it fall a little, bends it
    toward straight (an implicit step, a beam's stiffness: it carries the cable's direction on through the
    points held, so it curves over a clip instead of kinking beside it), and pulls every segment back to its
    length. Fixed points (an index -> position map) stay. Every step runs in the same order: the result depends
    on the inputs only, bit for bit."""
    x = x.copy()
    idx = np.fromiter(fixed.keys(), dtype=np.int64)
    pos = np.asarray([fixed[i] for i in idx], dtype=np.float64)
    free = np.ones(len(x), dtype=bool)
    free[idx] = False
    ab = bending_matrix(len(x), idx, 4.0 + 60.0 * stiffness ** 2)
    fall = gravity * seg * 0.05
    x[idx] = pos
    for _ in range(iterations):
        x[free] += fall
        x = solve_banded((2, 2), ab, x, check_finite=False)
        x[idx] = pos
        keep_length(x, free, seg)
        push_out(x, free, world, radius, 0.5 * seg)
    for _ in range(4):                              # finish out of the parts, at its length
        push_out(x, free, world, radius, 0.5 * seg)
        keep_length(x, free, seg, steps=4)
    return x


def route_points(stage, ends, clips, time):
    """(start, start direction, end, end direction, clip positions) in world space at `time`; the ends are where
    the cable leaves each plug's back."""
    (fp, fo, fd, fplug), (tp, to, td, tplug) = ends
    cache = UsdGeom.XformCache(time)                # one for every prim at this time
    fm, tm = _world(stage, fp, time, cache), _world(stage, tp, time, cache)
    a_dir, b_dir = _direction(fm, fd), _direction(tm, td)
    a = _point(fm, fo) + a_dir * PLUG_SHAPES.get(fplug, (0, 0, 0, 0))[2]
    b = _point(tm, to) + b_dir * PLUG_SHAPES.get(tplug, (0, 0, 0, 0))[2]
    held = [_point(_world(stage, p, time, cache), off) for p, off in clips]
    return a, a_dir, b, b_dir, held


def legs_of(a, b, held, a_dir=None, b_dir=None, stub=0.0):
    """The lengths of the legs between the ends and the clips, in order; with directions, the first and last
    leave their ends straight for `stub` first (a cable that has to turn back needs the length for it)."""
    if a_dir is None or stub <= 0:
        route = [a] + held + [b]
        return np.array([float(np.linalg.norm(route[i + 1] - route[i])) for i in range(len(route) - 1)])
    route = [a + a_dir * stub] + held + [b + b_dir * stub]
    legs = np.array([float(np.linalg.norm(route[i + 1] - route[i])) for i in range(len(route) - 1)])
    legs[0] += stub
    legs[-1] += stub
    return legs


def plan(a, b, held, length, count, longest=None, a_dir=None, b_dir=None, slack=0.15):
    """(length, segment, fixed-point indices of the clips, a first guess). `longest`: each leg's longest over
    every frame (default: the route at the first frame). Each leg gets cable in proportion to its longest, so
    no leg runs short as the parts move; Length 0 is `slack` over their sum."""
    route = [a] + held + [b]
    legs = legs_of(a, b, held, a_dir, b_dir, stub=0.02)
    longest = legs if longest is None else np.maximum(longest, legs)
    total = float(longest.sum())
    if total < 1e-9:
        raise CableError("the cable would start where it ends")
    length = length if length > 1e-9 else (1.0 + slack) * total
    if length < total * 0.999:
        raise CableError(f"Length {length:.3f} is shorter than the route ({total:.3f}): it can't reach")
    seg = length / (count - 1)
    share = np.concatenate([[0.0], np.cumsum(longest)]) / total * (count - 1)
    clip_at = [int(round(v)) for v in share[1:-1]]
    # the first guess: each leg's points spread along it, straight
    guess = np.empty((count, 3))
    marks = [0] + clip_at + [count - 1]
    for k in range(len(legs)):
        i0, i1 = marks[k], marks[k + 1]
        f = np.linspace(0.0, 1.0, max(i1 - i0, 1) + 1)[:, None]
        guess[i0:i1 + 1] = route[k] + (route[k + 1] - route[k]) * f[: i1 - i0 + 1]
    return length, seg, clip_at, guess


def fixed_points(a, a_dir, b, b_dir, held, clip_at, seg, count):
    """Index -> position of the points held: each end and the point after it (the cable leaves its socket
    straight), and each clip. The cable's bending carries it on through a clip, so it doesn't fold there."""
    fixed = {0: a, 1: a + a_dir * seg, count - 1: b, count - 2: b + b_dir * seg}
    for i, p in zip(clip_at, held):
        fixed.setdefault(int(np.clip(i, 2, count - 3)), p)
    return fixed


def wire_paths(centre, kind, wires, wire_d):
    """One centreline per wire: the cable's own (Round, or one wire), side by side across it (Flat) or
    round each other (Twisted, a turn per 25 wire diameters)."""
    if kind == "Round" or wires == 1:
        return [centre]
    _, us, vs, _, lengths, _ = sweep.frames(centre, False)
    out = []
    for w in range(wires):
        if kind == "Flat":
            off = (w - (wires - 1) / 2) * wire_d
            out.append(centre + us * off)
        else:
            r = wire_d / (2 * math.sin(math.pi / wires)) if wires > 1 else 0.0
            angle = 2 * math.pi * (w / wires + lengths / (25 * wire_d))
            out.append(centre + us * (r * np.cos(angle))[:, None] + vs * (r * np.sin(angle))[:, None])
    return out


def plug_frame(m, local, direction_local, up):
    """A plug's matrix: its socket face at the end point, its length along the direction it leaves."""
    p = _point(m, local)
    z = _direction(m, direction_local)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Gf.Matrix4d(*x, 0, *y, 0, *z, 0, *p, 1)


def _look(stage, dest, name):
    path = dest.AppendChild("Looks").AppendChild(name)
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path.AppendChild("surface"))
    shader.CreateIdAttr("ND_standard_surface_surfaceshader")
    shader.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLOURS[name]))
    shader.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.5)
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mtlx").ConnectToSource(out)
    return material


def _mesh(stage, path, counts, indices, material):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _frames(stages, every):
    """The frames to work it out at: the frame range of the first stage that has one."""
    stage = next((s for s in stages if s.HasAuthoredTimeCodeRange()), None)
    if not every or stage is None:
        return [Usd.TimeCode.Default()]
    start, end = int(math.floor(stage.GetStartTimeCode())), int(math.ceil(stage.GetEndTimeCode()))
    return [Usd.TimeCode(f) for f in range(start, end + 1)]


def _moves(stage, paths, times):
    """Whether any of the prims at `paths` is somewhere else in the world at one of `times` than at the first."""
    prims = [stage.GetPrimAtPath(p) for p in paths]
    prims = [p for p in prims if p and p.IsValid() and not p.IsPseudoRoot()]
    first = None
    for t in times:
        cache = UsdGeom.XformCache(t)
        now = [cache.GetLocalToWorldTransform(p) for p in prims]
        if first is None:
            first = now
        elif now != first:
            return True
    return False


def baked_frames(node):
    """The frames Every Frame works it out over: while it cooks, the keyed chunks above it (a keyed Transform,
    a Pose Articulation's keyed joints) hold them as time samples (usd_chunks key_bake)."""
    if not node.get_param("every_frame").value:
        return None
    stage = node.get_scene().get_stage()
    if stage is None or not stage.HasAuthoredTimeCodeRange():
        return None
    return int(math.floor(stage.GetStartTimeCode())), int(math.ceil(stage.GetEndTimeCode()))


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    upstream = chunk_stage.get_upstream_stage(stage, node.get_scene(), node)
    value = lambda name: node.get_param(name).value  # noqa: E731
    try:
        from_path, to_path = (value("prim_path") or "").strip(), (value("to_path") or "").strip()
        if not from_path or not to_path:
            readout.value = "pick the parts it runs From and To"
            return
        ends = ((from_path, _vec(value("from_offset"), "From Offset", (0, 0, 0)),
                 _vec(value("from_direction"), "From Direction"), value("from_plug")),
                (to_path, _vec(value("to_offset"), "To Offset", (0, 0, 0)),
                 _vec(value("to_direction"), "To Direction"), value("to_plug")))
        clips = parse_clips(value("clips"))
        kind, wires = value("kind"), int(value("wires"))
        wires = 1 if kind == "Round" else max(1, wires)
        wire_d, cable_d = float(value("wire_diameter")), float(value("diameter"))
        names = colour_names(value("colours"), wires)
        count = int(value("points"))
        stiffness = float(value("stiffness"))
        times = _frames((stage, upstream), bool(value("every_frame")))
        up = np.array([0.0, 1.0, 0.0]) if UsdGeom.GetStageUpAxis(upstream).upper() == "Y" else np.array([0.0, 0.0, 1.0])
        gravity = -up

        dest_text = (value("dest_path") or "").strip()
        dest = Sdf.Path(dest_text) if dest_text else Sdf.Path(from_path).GetParentPath().AppendChild(node.name)
        if not dest.IsAbsolutePath() or not dest.IsPrimPath():
            raise CableError(f"'{dest_text}' isn't a prim path")

        avoid = [p.strip() for p in (value("avoid") or "").replace(";", ",").split(",") if p.strip()]
        obstacles = Obstacles(upstream, avoid) if avoid else None
        radius = 0.5 * (cable_d if kind == "Round" else wire_d * wires) + 0.0004
        # Nothing it reads moves over the frames (the parts, the clips', the ones it avoids, the one it goes
        # under): one still cable, the first frame's, with no time samples.
        read = [from_path, to_path, dest.GetParentPath()] + [p for p, _ in clips] \
            + ([path for path, _, _ in obstacles.parts] if obstacles else [])
        still = len(times) > 1 and not _moves(upstream, read, times)
        if still:
            times = times[:1]
        routes = [route_points(upstream, ends, clips, t) for t in times]
        longest = np.max([legs_of(r[0], r[2], r[4], r[1], r[3], stub=0.02) for r in routes], axis=0)
        a, a_dir, b, b_dir, held = routes[0]
        length, seg, clip_at, x = plan(a, b, held, float(value("length")), count, longest, a_dir, b_dir,
                                       float(value("slack")))
        centres = []
        for i, (a, a_dir, b, b_dir, held) in enumerate(routes):
            fixed = fixed_points(a, a_dir, b, b_dir, held, clip_at, seg, count)
            world = obstacles.at(upstream, times[i]) if obstacles else None
            x = settle(x, fixed, seg, gravity, stiffness, FIRST_ITERATIONS if i == 0 else ITERATIONS, world,
                       radius)
            centres.append(x)
    except CableError as exc:
        readout.value = str(exc)
        logger.warning("%s made no cable: %s", node.name, exc)
        return

    for parent in dest.GetParentPath().GetPrefixes():
        if not stage.GetPrimAtPath(parent).IsValid():
            stage.DefinePrim(parent, "Xform")
    UsdGeom.Xform.Define(stage, dest)
    parent = upstream.GetPrimAtPath(dest.GetParentPath())

    def to_local(points, t):
        if not parent or not parent.IsValid() or parent.IsPseudoRoot():
            return points
        inv = np.linalg.inv(np.asarray(UsdGeom.XformCache(t).GetLocalToWorldTransform(parent), dtype=np.float64))
        return points @ inv[:3, :3] + inv[3, :3]

    radius = (cable_d if kind == "Round" else wire_d) / 2
    section = sweep.circle(radius, SIDES)
    meshes = []
    for w in range(wires):
        name = "jacket" if kind == "Round" else f"wire_{w}"
        meshes.append((name, names[w]))
    looks = {n: _look(stage, dest, n) for n in sorted(set(names) | {PLUG_COLOUR.get(p, "black") for p in PLUGS})}
    written, lo, hi = {}, np.full(3, np.inf), np.full(3, -np.inf)
    for t, centre in zip(times, centres):
        paths = wire_paths(centre, kind, wires, wire_d)
        for (name, colour), path in zip(meshes, paths):
            pts, counts, indices, _, _ = sweep.build(section, True, path, False)
            if name not in written:
                written[name] = _mesh(stage, dest.AppendChild(name), counts, indices, looks[colour])
            pts = to_local(pts, t)
            when = Usd.TimeCode.Default() if still else t
            written[name].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)), when)
            lo, hi = np.minimum(lo, pts.min(axis=0)), np.maximum(hi, pts.max(axis=0))
    for mesh in written.values():                 # one extent that holds it on every frame
        mesh.CreateExtentAttr([tuple(lo), tuple(hi)])
    # the plugs: a body per end, its socket face on the part, moving with it
    for side, (path, off, direction, plug) in zip(("start", "end"), ends):
        if plug not in PLUG_SHAPES:
            continue
        w, h, d, r = PLUG_SHAPES[plug]
        pts, counts, indices, _ = rounded_box.build(w, h, d, r, segments=3, flat=1)
        pts = np.asarray(pts) + np.array([0.0, 0.0, d / 2])
        mesh = _mesh(stage, dest.AppendChild(f"plug_{side}"), counts, indices, looks[PLUG_COLOUR[plug]])
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        op = mesh.AddTransformOp()
        for t in times:
            m = plug_frame(_world(upstream, path, t), off, direction, up)
            if parent and parent.IsValid() and not parent.IsPseudoRoot():
                m = m * UsdGeom.XformCache(t).GetLocalToWorldTransform(parent).GetInverse()
            op.Set(m, Usd.TimeCode.Default() if still else t)
    stretch = max(float(np.max(np.linalg.norm(np.diff(c, axis=0), axis=1))) / seg - 1.0 for c in centres)
    frames = "" if times[0] == Usd.TimeCode.Default() else f" over {len(times)} frames"
    if still:
        frames = ", still: nothing it follows moves"
    text = f"{wires} wire{'s' if wires > 1 else ''}, {length:.3f} long, at {dest}{frames}"
    if stretch > 0.02:
        text += f"; pulled {100 * stretch:.0f}% past its length: give it more Length"
    readout.value = text
    out = node.get_param("out_cable")
    if out is not None and out.value != str(dest):
        out.value = str(dest)


def main():
    c = chunk.Chunk("Cable")
    c.add_params([
        chunk.LineEdit("prim_path", "From", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="The part the cable starts at, e.g. a camera."),
        chunk.LineEdit("from_offset", "From Offset", default_value="0 0 0", flags=_LABELED,
                       tooltip="Where on it the socket is: x y z in the part's own space."),
        chunk.LineEdit("from_direction", "From Direction", default_value="0 0 1", flags=_LABELED,
                       tooltip="The way the cable leaves the socket: x y z in the part's own space."),
        chunk.Menu("from_plug", "From Plug", menu_items=PLUGS, default_value="None", flags=_LABELED,
                   tooltip="The plug at this end: USB-C, Servo (3-pin header), Round (a moulded boot)."),
        chunk.LineEdit("to_path", "To", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="The part the cable runs to."),
        chunk.LineEdit("to_offset", "To Offset", default_value="0 0 0", flags=_LABELED,
                       tooltip="Where on it the socket is: x y z in the part's own space."),
        chunk.LineEdit("to_direction", "To Direction", default_value="0 0 1", flags=_LABELED,
                       tooltip="The way the cable leaves that socket: x y z in the part's own space."),
        chunk.Menu("to_plug", "To Plug", menu_items=PLUGS, default_value="None", flags=_LABELED,
                   tooltip="The plug at this end."),
        chunk.LineEdit("clips", "Clips", flags=_LABELED,
                       tooltip="Where it is held on the way, in order: prim x y z; prim x y z\n"
                               "(x y z in that prim's own space)."),
        chunk.LineEdit("avoid", "Avoid", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="Parts it keeps out of, comma-separated (their meshes and their children's),\n"
                               "e.g. the robot it runs along."),
        chunk.Slider("length", "Length", default_value=0.0, min_value=0.0, max_value=20.0, flags=_LABELED,
                     tooltip="The cable's length. 0: Slack longer than its route at its longest."),
        chunk.Slider("slack", "Slack", default_value=0.15, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="With Length 0: how much longer than its route, 0.15 = 15%.\n"
                             "A lead tied along an arm: 0.1. A servo lead looping between motors: 0.5."),
        chunk.Slider("stiffness", "Stiffness", default_value=0.5, min_value=0.0, max_value=1.0, flags=_LABELED,
                     tooltip="0: a soft wire that droops between holds. 1: a stiff lead that arcs."),
        chunk.Menu("kind", "Kind", menu_items=KINDS, default_value="Round", flags=_LABELED,
                   tooltip="Round: one jacketed cable. Flat: wires side by side (a servo lead).\n"
                           "Twisted: wires twisted round each other."),
        chunk.Slider("wires", "Wires", default_value=3, min_value=1, max_value=8, is_int=True, flags=_LABELED,
                     tooltip="How many wires, for Flat and Twisted."),
        chunk.Slider("diameter", "Diameter", default_value=0.0035, min_value=0.0005, max_value=0.05,
                     flags=_LABELED, tooltip="Across a Round cable's jacket."),
        chunk.Slider("wire_diameter", "Wire Diameter", default_value=0.0013, min_value=0.0002, max_value=0.02,
                     flags=_LABELED, tooltip="Across each wire of a Flat or Twisted cable."),
        chunk.LineEdit("colours", "Colours", default_value="black", flags=_LABELED,
                       tooltip="One colour per wire (they repeat), or one for the jacket:\n"
                               + ", ".join(COLOURS)),
        chunk.Slider("points", "Points", default_value=48, min_value=8, max_value=400, is_int=True,
                     flags=_LABELED, tooltip="Points along the cable."),
        chunk.Checkbox("every_frame", "Every Frame", default_value=True, flags=_LABELED,
                       tooltip="Work it out over the stage's frame range, following the parts as they move\n"
                               "(one still cable, no time samples, when nothing it follows moves).\n"
                               "Off: one still cable, from the parts as they stand when it cooks."),
        chunk.LineEdit("dest_path", "Destination", flags=_LABELED,
                       tooltip="Where the cable goes. Empty: beside the From part, named after this chunk."),
        chunk.LineEdit("out_cable", "Cable", flags=_PF.OUTPUT | _LABELED, tooltip="The cable's Xform."),
        chunk.Label("readout", "", default_value=""),
    ])
    return c


def config():
    return chunk.DefaultConfig(
        # It works out a frame range in one cook, each frame from the last: the keyed chunks above it hold that
        # range while it cooks (baked_frames), and a frame change doesn't cook it again.
        reads_keys=True,
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Runs an electrical cable between two parts, hanging and following them as they move.

        It hangs as a real one does: a camera's USB lead down a robot arm, a servo's three wires to
        the next joint. From and To pick the parts, each with an Offset (the socket, in the part's
        space), a Direction (the way the cable leaves it) and a Plug (USB-C, Servo, Round). Clips hold
        it on the way ("prim x y z; ..."), and it lies on the parts named in Avoid instead of passing
        through them. Length is fixed (0: Slack over the longest route); Stiffness from a soft,
        drooping wire to a stiff, arcing lead. Kind: Round (one jacket), Flat or Twisted wires, with
        Colours. Every Frame works it out over the stage's frames, each from the last, so it swings with
        the parts, keyed ones too (when none of them moves: one still cable, no time samples); the
        same inputs always give the same cable.
        """,
    )
