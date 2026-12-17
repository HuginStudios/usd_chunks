"""Rope chunk: hangs ropes between points, as curves that sag like a real rope.

Shrouds from a masthead down to the sheer, a stay to the stem, a line between two posts.
Each rope is a BasisCurves strand that hangs as a chain does (a catenary), its middle Sag
below the straight line between its ends. The ends sit on other prims and follow them live:
change the mast and its shrouds move with it. Sweep the curves into tubes with Curves to
Mesh (wire its Curves to this chunk's Ropes) to give them a texture.

- **From** / **To**: the prims the ropes run between, each with a **Group** (a group or
  selection text on a mesh, empty for all of it) and **At**: Centre (one end, the middle of
  the group), Each Point, or Each Face (each face's middle). A prim that isn't a mesh gives
  its points (Points, curves) or its origin.
- Which end meets which: when both sides have as many ends, they pair up so the ropes are
  as short as they can be together (port to port). When one side has more, each of its
  ends ties to the nearest on the other side: one masthead (Centre) and eight points on the
  sheer give eight shrouds.
- **Sag**, **Points** along each rope, **Width**, and **Destination** (empty: beside the
  From prim, named after this chunk).

A hanging chain of links: model one link long along +Y (Sweep a round wire along a closed
stadium), then Array Copy it with Pattern Path, Curve = this chunk's Destination, Forward +Y,
Spacing Along = the link's inside length (the pitch) and Step Rotate 0 90 0: each link sits
on the rope a pitch from the last, turned a quarter turn about its own line.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt
from scipy.optimize import linear_sum_assignment

from usd_chunks import chunk, chunk_stage, chunk_utils

if "mesh_edit" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("mesh_edit", Path(__file__).with_name("mesh_edit.py"))
    sys.modules["mesh_edit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mesh_edit"])
mesh_edit = sys.modules["mesh_edit"]
logger = logging.getLogger(__name__)

CENTRE, EACH_POINT, EACH_FACE = "Centre", "Each Point", "Each Face"
AT = [CENTRE, EACH_POINT, EACH_FACE]

#: More ropes than this is a slip (Each Point on both sides of a dense mesh): the pairing
#: compares every end with every other, and the curves would run to millions of points.
MAX_ROPES = 2000

# The deepest a rope may hang, as a catenary constant: a = span / 40 already hangs a rope
# millions of spans deep, and a smaller one overflows cosh.
_A_MIN = 1.0 / 40.0
_A_MAX = 1.0e6


class EndError(ValueError):
    """An end that can't be read: a group a prim doesn't have, an empty group."""


class NoPrim(EndError):
    """No prim picked, or none there (yet: a network being built cooks before its prims exist)."""


def ends(prim, group, at, time=Usd.TimeCode.Default()):
    """World positions (n, 3) for one side's ends on `prim`."""
    if not prim or not prim.IsValid():
        raise NoPrim("there is no prim there")
    mesh = mesh_edit.read_mesh(prim)
    world = np.asarray(UsdGeom.XformCache(time).GetLocalToWorldTransform(prim), dtype=np.float64)
    if mesh is not None:
        try:
            if at == EACH_FACE:
                mask = mesh_edit.resolve(group, mesh, mesh_edit.FACE, empty_is_all=True)
                local = mesh.topo.face_centres(mesh.points)[mask]
            else:
                mask = mesh_edit.resolve(group, mesh, mesh_edit.POINT, empty_is_all=True)
                local = mesh.points[mask]
        except mesh_edit.SelectionError as exc:
            raise EndError(str(exc)) from exc
        if not len(local):
            raise EndError(f"'{group}' is empty")
    else:
        if (group or "").strip():
            raise EndError("a group needs a mesh")
        value = UsdGeom.PointBased(prim).GetPointsAttr().Get(time) if prim.IsA(UsdGeom.PointBased) else None
        local = np.asarray(value, dtype=np.float64).reshape(-1, 3) if value else np.zeros((1, 3))
    if at == CENTRE:
        local = local.mean(axis=0, keepdims=True)
    return local @ world[:3, :3] + world[3, :3]


def pair(a, b):
    """(index into a, index into b) for each rope.

    As many ends on both sides: paired so the ropes are as short as they can be together.
    Otherwise every end on the side with more ties to the nearest end on the other side.
    """
    distance = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    if len(a) == len(b):
        return linear_sum_assignment(distance)
    if len(a) > len(b):
        return np.arange(len(a)), np.argmin(distance, axis=1)
    return np.argmin(distance, axis=0), np.arange(len(b))


def _sag_of(a, span, rise):
    """The deepest gap below the straight line, for catenaries of constant `a` (all arrays)."""
    k = span / a
    x0 = a * (k / 2.0 - np.arcsinh(rise / (2.0 * a * np.sinh(k / 2.0))))
    # Where the rope runs parallel to its straight line, it is furthest below it.
    x = x0 + a * np.arcsinh(rise / span)
    y = a * (np.cosh((x - x0) / a) - np.cosh(x0 / a))
    return rise * x / span - y, x0


def _constant_for(span, rise, sag, steps=80):
    """The catenary constant a for each rope, by bisection on log(a): sag falls as a grows."""
    lo = np.log(span * _A_MIN)
    hi = np.log(span * _A_MAX)
    for _ in range(steps):
        mid = (lo + hi) / 2.0
        got, _x0 = _sag_of(np.exp(mid), span, rise)
        deeper = got > sag
        lo = np.where(deeper, mid, lo)
        hi = np.where(deeper, hi, mid)
    return np.exp((lo + hi) / 2.0)


def hang(starts, ends_, sag, count, up=(0.0, 1.0, 0.0)):
    """Points (n, count, 3) along ropes from `starts` to `ends_`, hanging `sag` below their straight lines.

    Each rope is a catenary in the upright plane through its ends: the curve a chain hangs
    in. Sag is the largest gap, measured straight down, between it and the straight line.
    Its points are evenly spaced along its length. A rope with its ends one above the
    other, or with no sag, runs straight.

    Returns:
        (points, hung): the points, and a bool per rope for whether it sags.
    """
    starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
    ends_ = np.asarray(ends_, dtype=np.float64).reshape(-1, 3)
    up = mesh_edit.unit(np.asarray(up, dtype=np.float64).reshape(1, 3))[0]
    count = max(int(count), 2)
    t = np.linspace(0.0, 1.0, count)
    d = ends_ - starts
    out = starts[:, None, :] + t[None, :, None] * d[:, None, :]
    rise = d @ up
    across = d - rise[:, None] * up
    span = np.linalg.norm(across, axis=1)
    length = np.linalg.norm(d, axis=1)
    hung = (float(sag) > 1e-9) & (span > 1e-6 * np.maximum(length, 1e-12))
    if not hung.any():
        return out, hung
    span_h, rise_h = span[hung], rise[hung]
    sag_h = np.minimum(float(sag), _sag_of(span_h * _A_MIN, span_h, rise_h)[0])
    with np.errstate(over="ignore", invalid="ignore"):
        a = _constant_for(span_h, rise_h, sag_h)
        _got, x0 = _sag_of(a, span_h, rise_h)
        # Length from the start: s(x) = a sinh((x - x0) / a) + a sinh(x0 / a).
        base = a * np.sinh(x0 / a)
        total = a * np.sinh((span_h - x0) / a) + base
        s = t[None, :] * total[:, None]
        x = x0[:, None] + a[:, None] * np.arcsinh((s - base[:, None]) / a[:, None])
        y = a[:, None] * (np.cosh((x - x0[:, None]) / a[:, None]) - np.cosh(x0 / a)[:, None])
    side = across[hung] / span_h[:, None]
    out[hung] = starts[hung, None, :] + x[:, :, None] * side[:, None, :] + y[:, :, None] * up
    return out, hung


def _define_parents(stage, path):
    for parent in path.GetParentPath().GetPrefixes():
        if not stage.GetPrimAtPath(parent).IsValid():
            stage.DefinePrim(parent, "Xform")


def author(stage, dest, strands, width):
    """The ropes as one linear BasisCurves at `dest`, points in its own space."""
    _define_parents(stage, dest)
    curves = UsdGeom.BasisCurves.Define(stage, dest)
    n, count, _ = strands.shape
    points = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(strands.reshape(-1, 3), dtype=np.float32))
    widths = Vt.FloatArray([float(width)])
    curves.GetTypeAttr().Set(UsdGeom.Tokens.linear)
    curves.GetWrapAttr().Set(UsdGeom.Tokens.nonperiodic)
    curves.GetCurveVertexCountsAttr().Set(Vt.IntArray([count] * n))
    curves.GetPointsAttr().Set(points)
    curves.GetWidthsAttr().Set(widths)
    curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curves.GetExtentAttr().Set(UsdGeom.Curves.ComputeExtent(points, widths))
    return curves


def _side(upstream, node, path_param, group_param, at_param):
    """World positions of one side's ends, over every prim its path param names."""
    param = node.get_param(path_param)
    paths = chunk_utils.target_paths(param) if param.value else []
    if not paths:
        raise NoPrim("pick a prim")
    group, at = node.get_param(group_param).value, node.get_param(at_param).value
    found = []
    for path in paths:
        try:
            found.append(ends(upstream.GetPrimAtPath(path), group, at))
        except EndError as exc:
            raise type(exc)(f"{Sdf.Path(path).name}: {exc}") from exc
    return np.concatenate(found), Sdf.Path(paths[0])


def _publish(node, name, value):
    param = node.get_param(name)
    if param is not None and param.value != value:
        param.value = value


def execute(node: chunk.Chunk) -> None:
    readout = node.get_param("readout")
    stage = node.get_stage()
    upstream = chunk_stage.get_upstream_stage(stage, node.get_scene(), node)
    sides = []
    for label, names in (("From", ("prim_path", "from_group", "from_at")), ("To", ("to_path", "to_group", "to_at"))):
        try:
            sides.append(_side(upstream, node, *names))
        except EndError as exc:
            readout.value = f"{label}: {exc}"
            if not isinstance(exc, NoPrim):  # a group that's wrong or empty is easy to miss in a long chain
                logger.warning("%s made no ropes: %s: %s", node.name, label, exc)
            return
    (a, first), (b, _) = sides
    dest_text = (node.get_param("dest_path").value or "").strip()
    dest = Sdf.Path(dest_text) if dest_text else first.GetParentPath().AppendChild(node.name)
    if not dest.IsAbsolutePath() or not dest.IsPrimPath():
        readout.value = f"'{dest_text}' isn't a prim path"
        return
    count = len(a) if len(a) == len(b) else max(len(a), len(b))
    if count > MAX_ROPES:
        readout.value = f"{count} ropes is too many (at most {MAX_ROPES}): pick fewer ends"
        logger.warning("%s made no ropes: %s", node.name, readout.value)
        return
    ia, ib = pair(a, b)
    starts, stops = a[ia], b[ib]
    keep = np.linalg.norm(stops - starts, axis=1) > 1e-9
    if not keep.any():
        readout.value = "every rope would start where it ends"
        return
    starts, stops = starts[keep], stops[keep]
    up = (0.0, 1.0, 0.0) if UsdGeom.GetStageUpAxis(upstream).upper() == "Y" else (0.0, 0.0, 1.0)
    sag = float(node.get_param("sag").value)
    strands, hung = hang(starts, stops, sag, int(node.get_param("points").value), up)
    parent = upstream.GetPrimAtPath(dest.GetParentPath())
    if parent and parent.IsValid() and not parent.IsPseudoRoot():
        inverse = np.linalg.inv(np.asarray(
            UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(parent), dtype=np.float64))
        strands = strands @ inverse[:3, :3] + inverse[3, :3]
    author(stage, dest, strands, float(node.get_param("width").value))
    _publish(node, "out_curves", str(dest))
    n = len(strands)
    text = f"{n} rope{'' if n == 1 else 's'} at {dest}"
    if sag > 1e-9 and not hung.all():
        text += f"; {int((~hung).sum())} run straight up and down, so they can't sag"
    if (~keep).any():
        text += f"; {int((~keep).sum())} left out: they'd start where they end"
    readout.value = text


_PF = chunk.ChunkFlags.ParamFlags
_LABELED = _PF.LABELED


def main():
    chunk_api = chunk.Chunk("Rope")
    chunk_api.add_params([
        chunk.LineEdit("prim_path", "From", flags=_LABELED | _PF.PRIM_SELECTION,
                       tooltip="The prim the ropes start from, e.g. the mast."),
        chunk.LineEdit("from_group", "From Group", flags=_LABELED,
                       tooltip="Where on it: a group or selection text. Empty: all of it."),
        chunk.Menu("from_at", "From At", menu_items=AT, default_value=CENTRE,
                   tooltip="Centre: one end, at the group's middle.\nEach Point: an end on every point.\n"
                           "Each Face: an end on every face's middle."),
        chunk.LineEdit("to_path", "To", flags=_LABELED | _PF.PRIM_PATHS,
                       tooltip="The prim the ropes run to, e.g. the hull."),
        chunk.LineEdit("to_group", "To Group", flags=_LABELED,
                       tooltip="Where on it: a group or selection text. Empty: all of it."),
        chunk.Menu("to_at", "To At", menu_items=AT, default_value=EACH_POINT,
                   tooltip="Centre: one end, at the group's middle.\nEach Point: an end on every point.\n"
                           "Each Face: an end on every face's middle."),
        chunk.Slider("sag", "Sag", default_value=0.1, min_value=0.0, max_value=2.0, flags=_LABELED,
                     tooltip="How far each rope hangs below the straight line between its ends,\n"
                             "measured straight down where the gap is largest."),
        chunk.Slider("points", "Points", default_value=24, min_value=2, max_value=200, is_int=True,
                     flags=_LABELED, tooltip="Points along each rope, evenly spaced along it."),
        chunk.Slider("width", "Width", default_value=0.02, min_value=0.0, max_value=0.5, flags=_LABELED,
                     tooltip="How thick the ropes are. Curves to Mesh sweeps tubes this wide."),
        chunk.LineEdit("dest_path", "Destination", flags=_LABELED,
                       tooltip="Where the ropes go (one BasisCurves). Empty: beside the From prim,\n"
                               "named after this chunk (/Ship/mast and a chunk called Shrouds give\n"
                               "/Ship/Shrouds)."),
        chunk.LineEdit("out_curves", "Ropes", flags=_PF.OUTPUT | _LABELED,
                       tooltip="The ropes' BasisCurves. Wire it into Curves to Mesh's Curves for tubes."),
        chunk.Label("readout", "", default_value=""),
    ])
    return chunk_api


def config():
    return chunk.DefaultConfig(
        category=chunk.StandardCategory.MODELLING,
        icon="curve",
        requirements=["numpy>=2,<3", "scipy>=1.11,<2"],
        description="""
        Hangs ropes between points on other prims, as curves that sag like a real rope.

        Shrouds from a masthead to the sheer, a stay to the stem, a line between posts.
        From and To pick the prims, each with a Group and At: Centre (one end), Each Point
        or Each Face. Equal counts pair up shortest; otherwise each end on the side with
        more ties to the nearest on the other. Sag is how far a rope hangs below its
        straight line (a catenary), Points how many along it, Width how thick. Writes one
        BasisCurves (Destination) that follows its ends live; wire Ropes into Curves to
        Mesh for tubes with UVs.
        """,
    )
