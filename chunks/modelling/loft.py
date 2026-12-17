"""Loft chunk: a solid through cross-sections placed along a spine (a straight line or a curve).

For parts whose section changes along their length: a hammer head (round face, square eye, flat
claw), a knife blade, a guitar neck (a D shape thinning towards the nut), a boat's hull, a
toilet's bowl (oval rim to round trap), a bottle's shoulder, a banana, a sneaker's toe. sand3d's
answer is `loft(*sections)`; this is that.

Sections is a list, one per line or separated by ';': `distance: shape`, the distance along the
spine and the section there in the outline language (rect(..., r=), circle, ellipse, slot,
spline("..."), offset, move, ...; see Profile Solid). For example a hammer handle:

    0: ellipse(0.016, 0.012); 0.15: ellipse(0.014, 0.01); 0.3: rect(0.03, 0.024, r=0.006)

Every section is resampled to the same number of points, starting from its +u side and going
anticlockwise, so unlike shapes join without twisting. Match says which points join up:
- Length (the default): spread evenly by length round each section. Simple, but a part of the
  outline that grows (a cabin rising out of a bonnet) pulls the points round, and corners slide.
- Points: sections with the same number of points join point to point: section points stay
  where they are, and the spans between them are filled in by length. A section written as
  its own points (`points("...")` or plain u v pairs) starts at its first point, as written;
  one made with shapes starts at its first point anticlockwise from +u. To grow a cabin out
  of a bonnet, write every section with the same points and squash the cabin's down onto
  the bonnet where it isn't there yet.
- Corners: the sections' corners (where the outline turns sharper than Corner Angle) join
  corner to corner, from the first one anticlockwise from +u, and the sides between them are
  filled in by length: a chined hull keeps its chines, a rect(r=0) stays square to a smaller
  rect. Every section needs the same number of corners.

Between sections the surface follows a smooth spline through them (Smooth) or straight lines.
The spine is the Y axis (Straight) or a path of x y z points; a section's u then lies across
the path, level, and v up (as in Sweep).
Writes face groups sides, start and end.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, Vt

from usd_chunks import chunk

for _name in ("mesh_edit", "profile_solid", "shapes", "sweep"):
    if _name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_name, Path(__file__).with_name(f"{_name}.py"))
        sys.modules[_name] = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(sys.modules[_name])
mesh_edit = sys.modules["mesh_edit"]
profile_solid = sys.modules["profile_solid"]
shapes = sys.modules["shapes"]
sweep = sys.modules["sweep"]

# Under usd_chunks, whose handler prints: a warning here reaches the script that ran the chunk.
logger = logging.getLogger(f"usd_chunks.{__name__}")

_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED
SPINES = ["Straight", "Points"]
MATCHES = ["Length", "Points", "Corners"]
#: Straight spine: its direction, and where a section's u and v point (v up where it can be).
AXES = {"Y": ((0, 1, 0), (1, 0, 0), (0, 0, -1)), "X": ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
        "Z": ((0, 0, 1), (1, 0, 0), (0, 1, 0))}
_TIP = re.compile(r"^\s*(0|tip|point)\s*$")
#: A section given as its own points: plain u v pairs, or one points("...") on its own.
_OWN_POINTS = re.compile(r'^\s*(?:([-+0-9.eE,\s]*[0-9][-+0-9.eE,\s]*)|points\(\s*"([^"]*)"\s*\))\s*$')


class LoftError(ValueError):
    """The sections or the spine can't make a solid."""


def parse_sections(text: str, keep_start: bool = False) -> list[tuple[float, np.ndarray]]:
    """[(distance, outer loop)] sorted by distance, from 'd: shape; d: shape' text. Loops run anticlockwise.
    With `keep_start` a section's own points (plain u v pairs or a lone points("...")) are kept as written,
    from the first (turned round if drawn clockwise); a section made in the shape language, whose start is
    the shape's own, starts at its first point anticlockwise from the +u ray."""
    out = []
    for part in re.split(r"[;\n]", text or ""):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise LoftError(f"'{part[:40]}': write each section as 'distance: shape'")
        d, shape = part.split(":", 1)
        try:
            distance = float(d)
        except ValueError as exc:
            raise LoftError(f"'{d.strip()}' is not a distance") from exc
        if _TIP.match(shape):
            out.append((distance, None))   # a point: the loft closes to a tip here
            continue
        own = _OWN_POINTS.match(shape) if keep_start else None
        if own:
            outer = shapes.pairs(own.group(1) or own.group(2))
            if len(outer) < 3 or abs(shapes.signed_area(outer)) < 1e-14:
                raise LoftError(f"section at {distance}: give a section three points or more round an area")
            if shapes.signed_area(outer) < 0:
                outer = np.roll(outer[::-1], 1, axis=0)
            out.append((distance, outer))
            continue
        try:
            loops = shapes.parse(shape)
        except shapes.ShapeError as exc:
            if "empty" in str(exc):           # ellipse(0, 0) and the like: a tip, not an error
                out.append((distance, None))
                continue
            raise LoftError(f"section at {distance}: {exc}") from exc
        outer = max(loops, key=shapes.signed_area)
        if abs(shapes.signed_area(outer)) < 1e-14:
            out.append((distance, None))
            continue
        if shapes.signed_area(outer) <= 0:
            outer = outer[::-1]
        if keep_start:
            outer = outer[_first_from_u(outer, np.arange(len(outer)))]
        out.append((distance, outer))
    if len(out) < 2:
        raise LoftError("a loft needs two sections or more")
    out.sort(key=lambda s: s[0])
    if any(b[0] - a[0] <= 0 for a, b in zip(out, out[1:])):
        raise LoftError("two sections are at the same distance")
    if any(loop is None for _, loop in out[1:-1]):
        raise LoftError("a tip (0, point or a zero-size shape) can only be the first or the last section")
    if all(loop is None for _, loop in out):
        raise LoftError("every section is a tip: give the loft a shape somewhere")
    return out


def resample(loop: np.ndarray, n: int) -> np.ndarray:
    """n points evenly spaced along the loop by length, anticlockwise, starting exactly where the ray from
    its centre along +u crosses it (so a circle and a square start at the same place and don't twist)."""
    centre = loop.mean(axis=0)
    m = len(loop)
    start, best = None, None
    for i in range(m):
        a, b = loop[i] - centre, loop[(i + 1) % m] - centre
        if (a[1] <= 0 < b[1]) or (b[1] <= 0 < a[1]):
            t = -a[1] / (b[1] - a[1])
            x = a[0] + t * (b[0] - a[0])
            if x > 0 and (best is None or x > best):
                start, best = (i, t), x
    if start is not None:
        i, t = start
        p = loop[i] + t * (loop[(i + 1) % m] - loop[i])
        loop = np.vstack([[p], loop[i + 1:], loop[:i + 1]])
    closed = np.vstack([loop, loop[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)


def corners(loop: np.ndarray, angle: float) -> np.ndarray:
    """Indices of the loop's corners: points where the outline turns by more than `angle` degrees."""
    prev = loop - np.roll(loop, 1, axis=0)
    nxt = np.roll(loop, -1, axis=0) - loop
    turn = np.degrees(np.abs(np.arctan2(prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0],
                                        (prev * nxt).sum(axis=1))))
    return np.flatnonzero(turn > angle)


def _first_from_u(loop: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """The keys rolled to start with the first one anticlockwise from the centre's +u ray."""
    rel = loop[keys] - loop.mean(axis=0)
    a = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2 * np.pi)
    return np.roll(keys, -int(np.argmin(a)))


def matched_keys(sections, match: str, corner_angle: float = 30.0) -> list[np.ndarray | None]:
    """Per section, the indices of its points that join up with the other sections' (None for a tip):
    every point (Points) or its corners (Corners), the same count on each."""
    keys, counts = [], []
    for d, loop in sections:
        if loop is None:
            keys.append(None)
            continue
        if match == "Points":
            k = np.arange(len(loop))
        else:
            k = corners(loop, corner_angle)
            if not len(k):
                raise LoftError(f"Match Corners: the section at {d:g} has no corner sharper than {corner_angle:g} "
                                "degrees (lower Corner Angle, or Match Length)")
            k = _first_from_u(loop, k)
        keys.append(k)
        counts.append((d, len(k)))
    if len({c for _, c in counts}) > 1:
        what = "points" if match == "Points" else "corners"
        listed = ", ".join(f"{c} at {d:g}" for d, c in counts)
        raise LoftError(f"Match {match}: every section needs the same number of {what} ({listed}); give them the "
                        "same, or Match Length")
    return keys


def span_counts(sections, keys, n_points: int) -> np.ndarray:
    """How many points each span between matched points gets: about n_points in all, by the spans' share of
    the outline (averaged over the sections), at least one each."""
    shares = []
    for (_, loop), k in zip(sections, keys):
        if loop is None:
            continue
        lengths = np.array([_span(loop, a, b)[1] for a, b in zip(k, np.roll(k, -1))])
        shares.append(lengths / max(lengths.sum(), 1e-300))
    share = np.mean(shares, axis=0)
    out = np.maximum(1, np.round(share * n_points).astype(np.int64))
    return out


def _span(loop: np.ndarray, a: int, b: int):
    """(points from a to b along the loop, inclusive, and its length). a == b: once all the way round."""
    m = len(loop)
    count = (b - a) % m or m
    idx = (a + np.arange(count + 1)) % m
    pts = loop[idx]
    return pts, float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def resample_matched(loop: np.ndarray, keys: np.ndarray, per_span: np.ndarray) -> np.ndarray:
    """The loop through its matched points, each span filled with its share of points evenly by length."""
    out = []
    for a, b, c in zip(keys, np.roll(keys, -1), per_span):
        pts, _ = _span(loop, int(a), int(b))
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        t = np.linspace(0.0, s[-1], int(c), endpoint=False)
        out.append(np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1))
    return np.vstack(out)


def interpolate(sections, n_points: int, samples: int, smooth: bool, match: str = "Length",
                corner_angle: float = 30.0):
    """(distances, rings (r, n, 2)) between the sections: `samples` steps per gap, splined or straight."""
    ds = np.array([d for d, _ in sections])
    if match == "Length":
        rings = np.stack([np.zeros((n_points, 2)) if loop is None else resample(loop, n_points)
                          for _, loop in sections])
    else:
        keys = matched_keys(sections, match, corner_angle)
        per_span = span_counts(sections, keys, n_points)
        n_points = int(per_span.sum())
        rings = np.stack([np.zeros((n_points, 2)) if loop is None else resample_matched(loop, k, per_span)
                          for (_, loop), k in zip(sections, keys)])
    out_d, out_r = [], []
    m = len(sections)
    tangents = _monotone_tangents(ds, rings) if smooth and m > 2 else None
    for i in range(m - 1):
        for k in range(samples):
            f = k / samples
            out_d.append(ds[i] + (ds[i + 1] - ds[i]) * f)
            if smooth and m > 2:
                p1, p2 = rings[i], rings[i + 1]
                # A shape-preserving cubic (Fritsch-Carlson): it never overshoots the sections, so two equal
                # sections give a straight run between them, not a bulge.
                h = ds[i + 1] - ds[i]
                m1, m2 = tangents[i] * h, tangents[i + 1] * h
                h00, h10 = 2 * f ** 3 - 3 * f ** 2 + 1, f ** 3 - 2 * f ** 2 + f
                h01, h11 = -2 * f ** 3 + 3 * f ** 2, f ** 3 - f ** 2
                out_r.append(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2)
            else:
                out_r.append(rings[i] * (1 - f) + rings[i + 1] * f)
    out_d.append(ds[-1])
    out_r.append(rings[-1])
    return np.asarray(out_d), np.stack(out_r)


def _monotone_tangents(ds, rings):
    """Per section and per coordinate, the slope a monotone cubic through the sections takes there."""
    h = np.diff(ds)[:, None, None]
    delta = np.diff(rings, axis=0) / h                  # (m - 1, n, 2) secant slopes
    m = np.zeros_like(rings)
    m[0], m[-1] = delta[0], delta[-1]
    same = delta[:-1] * delta[1:] > 0                   # a slope only where the curve keeps going one way
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        harmonic = (w1 + w2) / (w1 / delta[:-1] + w2 / delta[1:])
    m[1:-1] = np.where(same, harmonic, 0.0)
    # The ends: no steeper than three times their secant, and flat where it turns.
    for k, d in ((0, delta[0]), (-1, delta[-1])):
        m[k] = np.where(m[k] * d <= 0, 0.0, np.clip(m[k], -3 * np.abs(d), 3 * np.abs(d)))
    return np.nan_to_num(m)


def spine_at(spine: np.ndarray, distances: np.ndarray):
    """Points on the spine polyline at those distances from its start (past the end: carried on)."""
    seg = np.linalg.norm(np.diff(spine, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for d in distances:
        if d <= 0:
            direction = (spine[1] - spine[0]) / seg[0]
            out.append(spine[0] + direction * d)
        elif d >= s[-1]:
            direction = (spine[-1] - spine[-2]) / seg[-1]
            out.append(spine[-1] + direction * (d - s[-1]))
        else:
            i = int(np.searchsorted(s, d) - 1)
            f = (d - s[i]) / seg[i]
            out.append(spine[i] * (1 - f) + spine[i + 1] * f)
    return np.asarray(out)


def build(sections, n_points: int, samples: int, smooth: bool, spine: np.ndarray | None, caps: bool = True,
          axis: str = "Y", match: str = "Length", corner_angle: float = 30.0):
    """(points, counts, indices, groups) of the loft. A tip section closes the loft to a point there. Match
    says which section points join up (see the module's docstring)."""
    distances, rings = interpolate(sections, n_points, samples, smooth, match, corner_angle)
    tip_start, tip_end = sections[0][1] is None, sections[-1][1] is None
    if spine is None:
        direction, u_dir, v_dir = (np.asarray(a, dtype=np.float64) for a in AXES[axis])
        path = distances[:, None] * direction
        us = np.tile(u_dir, (len(path), 1))
        vs = np.tile(v_dir, (len(path), 1))
    else:
        path = spine_at(spine, distances)
        _, us, vs, _, _, _ = sweep.frames(path, False)
    r, n = rings.shape[0], rings.shape[1]
    pts = path[:, None, :] + rings[:, :, 0:1] * us[:, None, :] + rings[:, :, 1:2] * vs[:, None, :]
    pts = pts.reshape(-1, 3)
    counts, indices, groups = [], [], {"sides": [], "start": [], "end": []}
    for i in range(r - 1):
        for j in range(n):
            j2 = (j + 1) % n
            groups["sides"].append(len(counts))
            counts.append(4)
            indices += [i * n + j, i * n + j2, (i + 1) * n + j2, (i + 1) * n + j]
    if caps:
        for group, ring, flip in (("start", 0, True), ("end", r - 1, False)):
            if (ring == 0 and tip_start) or (ring == r - 1 and tip_end):
                continue   # a tip needs no cap: its ring is one point
            for a, b, c in profile_solid.ear_clip(rings[ring]):
                tri = [ring * n + a, ring * n + b, ring * n + c]
                groups[group].append(len(counts))
                counts.append(3)
                indices += tri[::-1] if flip else tri
    # Faces outward: a middle span's faces should point away from the spine (the first may be a tip).
    score = 0.0
    i = max(0, (r - 1) // 2)
    for j in range(n):
        quad = pts[[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j]]
        normal = np.cross(quad[2] - quad[0], quad[3] - quad[1])
        score += float(np.dot(normal, quad.mean(axis=0) - (path[i] + path[i + 1]) / 2))
    if score < 0:
        flipped, at = [], 0
        for c in counts:
            flipped += indices[at:at + c][::-1]
            at += c
        indices = flipped
    return pts, counts, indices, groups


def weld_tips(pts, counts, indices):
    """A tip's ring is n copies of one point: merge them, and quads that touch it become triangles."""
    keys = {}
    remap = np.empty(len(pts), dtype=np.int64)
    kept = []
    for i, p in enumerate(np.round(pts, 12)):
        k = tuple(p)
        if k not in keys:
            keys[k] = len(kept)
            kept.append(pts[i])
        remap[i] = keys[k]
    if len(kept) == len(pts):
        return pts, counts, indices
    new_counts, new_indices, at = [], [], 0
    for c in counts:
        face = [int(remap[v]) for v in indices[at:at + c]]
        at += c
        face = [v for k, v in enumerate(face) if v != face[k - 1]]
        if len(face) >= 3:
            new_counts.append(len(face))
            new_indices += face
    return np.asarray(kept), new_counts, new_indices


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    path_text = (node.get_param("prim_path").value or "").strip()
    if not path_text or not Sdf.Path.IsValidPathString(path_text) or not Sdf.Path(path_text).IsAbsolutePath():
        readout.value = f"give the loft a valid prim path, e.g. /Hammer/head (not {path_text!r})"
        logger.warning("Loft %s: %s", node.name, readout.value)
        return
    try:
        match = node.get_param("match").value
        sections = parse_sections(node.get_param("sections").value, keep_start=match == "Points")
        spine = None
        if node.get_param("spine").value == "Points":
            spine = sweep.parse_points(node.get_param("points").value)
            if bool(node.get_param("smooth_spine").value):
                spine = sweep.catmull_rom(spine, False, 12)
        pts, counts, indices, groups = build(sections, int(node.get_param("resolution").value),
                                             int(node.get_param("samples").value),
                                             bool(node.get_param("smooth").value), spine,
                                             bool(node.get_param("caps").value), node.get_param("axis").value,
                                             match, float(node.get_param("corner_angle").value))
        pts, counts, indices = weld_tips(pts, counts, indices)
    except (LoftError, sweep.SweepError) as exc:
        readout.value = str(exc)
        logger.warning("Loft %s: %s (nothing made at %s)", node.name, exc, path_text)
        return
    path = Sdf.Path(path_text)
    for parent in reversed(path.GetPrefixes()[:-1]):
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Xform.Define(stage, parent)
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = shapes.place(node, pts)
    vt_points = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, dtype=np.float32))
    mesh.GetPointsAttr().Set(vt_points)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(i) for i in indices]))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(vt_points))
    mesh_edit.write_groups(stage, path, {g: mesh_edit.Group(mesh_edit.FACE, np.asarray(ids))
                                         for g, ids in groups.items() if ids}, None)
    readout.value = f"{len(sections)} sections, {len(counts)} faces at {path}"


def main():
    c = chunk.Chunk("Loft")
    c.add_params([
        chunk.LineEdit("prim_path", "Prim Path", default_value="/loft", flags=_LABELED,
                       tooltip="The mesh to make, e.g. /Hammer/handle."),
        chunk.LineEdit("sections", "Sections", flags=_LABELED,
                       default_value="0: circle(0.03); 0.1: rect(0.05, 0.04, r=0.01); 0.2: ellipse(0.02, 0.01)",
                       tooltip="'distance: shape' per section, separated by ';' (or new lines): the distance\n"
                               "along the spine and the section's outline there (rect, circle, ellipse, slot,\n"
                               "spline(\"...\"), offset, move, ... as in Profile Solid). Only outer loops are used."),
        chunk.Menu("axis", "Axis", menu_items=list(AXES), default_value="Y",
                   tooltip="Spine Straight: the axis it runs along. Y: section u on X, v on -Z. X: u on Z, v\n"
                           "up (Y), for a hull lying along X. Z: u on X, v up."),
        chunk.Menu("spine", "Spine", menu_items=SPINES, default_value="Straight",
                   tooltip="Straight: along +Y, the section's u on X and v on -Z. Points: along a path."),
        chunk.LineEdit("points", "Points", default_value="0 0 0, 0 0.1 0, 0.05 0.2 0", flags=_LABELED,
                       tooltip="The spine's points, x y z triples (Spine Points)."),
        chunk.Checkbox("smooth_spine", "Smooth Spine", default_value=True,
                       tooltip="A spline through the spine's points rather than straight spans."),
        chunk.Slider("resolution", "Resolution", default_value=48, min_value=3, max_value=512, is_int=True,
                     flags=_LABELED, tooltip="Points round every section (Match Points or Corners: about this many)."),
        chunk.Menu("match", "Match", menu_items=MATCHES, default_value="Length",
                   tooltip="Which points of the sections join up. Length: spread evenly by length round each.\n"
                           "Points: sections with the same number of points join point to point (corners and\n"
                           "features stay put as a section grows). Corners: corner to corner (a chined hull)."),
        chunk.Slider("corner_angle", "Corner Angle", default_value=30.0, min_value=1.0, max_value=179.0,
                     flags=_LABELED, tooltip="Match Corners: a point is a corner where the outline turns more\n"
                                             "than this many degrees."),
        chunk.Slider("samples", "Samples", default_value=8, min_value=1, max_value=128, is_int=True, flags=_LABELED,
                     tooltip="Rings between two sections."),
        chunk.Checkbox("smooth", "Smooth", default_value=True,
                       tooltip="A spline through the sections (a flowing shape) rather than straight between them."),
        chunk.Checkbox("caps", "Caps", default_value=True, tooltip="Close the first and the last section."),
        *shapes.placement_params(chunk),
        chunk.Label("readout", "not run yet", default_value="not run yet"),
    ])
    return c


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="cube",
        requirements=["numpy>=2,<3", "manifold3d>=3,<4"],
        description="""
        Lofts a solid through cross-sections: a knife blade, a guitar neck, a boat hull.

        The sections stand along a spine: a hammer head, a knife blade, a guitar neck, a boat
        hull, a bottle's shoulder, a banana.

        Sections is 'distance: shape' per section, separated by ';', shapes in the outline
        language (rect(w, h, r=), circle, ellipse, slot, spline("..."), ...). The spine is +Y,
        or a path of points. Smooth runs a spline through the sections. Match Points or Corners
        keeps the sections' points or corners in step, so a cabin can rise out of a bonnet and a
        hull keep its chines. Face groups sides, start, end.
        """,
    )
