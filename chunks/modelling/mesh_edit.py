"""Shared mesh code for the modelling chunks: read a mesh, edit it as numpy arrays, write it back.

Not a chunk (it has no main()). Each modelling chunk loads it by path, the way
chunks/lighting/shared_atmosphere.py loads its neighbour, because only the top chunks
folder is on sys.path.

The pieces:

- `Topology`: faces, corners, edges and half-edge twins of a polygon mesh, all numpy.
- `Map`: how the elements of an edited mesh come from the old one, as weighted sums. A
  copied point is one source at weight 1, a point cut into an edge is two sources. Every
  primvar, group and hole is carried through the same maps, so a chunk only says how it
  changed the topology.
- `read_mesh` / `author_edit` / `author_points`: the USD side. A cook always writes the
  whole mesh into the chunk's own layer, over the prim it read.
- Groups and selections: a group is a `UsdGeom.Subset` (faces, points or edges). A
  selection is text: group names, or numbers after `faces`, `points` or `edges`, for
  example `top` or `faces 0-11 14` or `edges 3/7 7/8`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from pxr import Sdf, Tf, Usd, UsdGeom, Vt

from usd_chunks import chunk_stage, chunk_utils
from usd_chunks.mesh_math import fan_triangulate

logger = logging.getLogger(__name__)

FACE, POINT, EDGE = "face", "point", "edge"
ELEMENTS = (FACE, POINT, EDGE)

# Attributes indexed by point that an edit doesn't carry yet; blocked when topology changes.
# Creases (creaseIndices, creaseLengths, creaseSharpnesses) are carried: see carry_creases.
_STALE_TOPOLOGY_ATTRS = (
    "cornerIndices",
    "cornerSharpnesses",
)
_CREASE_ATTRS = ("creaseIndices", "creaseLengths", "creaseSharpnesses")


def sum_by(index, values, n):
    """Sum rows of `values` into `n` bins by `index` (a fast np.add.at)."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return np.bincount(index, weights=values, minlength=n)
    return np.stack([np.bincount(index, weights=values[:, k], minlength=n) for k in range(values.shape[1])], axis=1)


def unit(vectors):
    """Each row scaled to length 1; zero rows stay zero."""
    vectors = np.asarray(vectors, dtype=np.float64)
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 1e-12)


# ---------------------------------------------------------------------------
# topology
# ---------------------------------------------------------------------------


class Topology:
    """A polygon mesh's connectivity: faces, corners (face-vertices), edges and twins.

    A corner `c` is also the half-edge from `indices[c]` to `indices[next_corner[c]]`.
    """

    def __init__(self, counts, indices, n_points):
        self.counts = np.asarray(counts, dtype=np.int64).reshape(-1)
        self.indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        self.n_points = int(n_points)
        self.n_faces = len(self.counts)
        self.n_corners = len(self.indices)
        self.start = np.zeros(self.n_faces, dtype=np.int64)
        if self.n_faces:
            self.start[1:] = np.cumsum(self.counts)[:-1]
        self.corner_face = np.repeat(np.arange(self.n_faces), self.counts)
        local = np.arange(self.n_corners) - self.start[self.corner_face]
        size = self.counts[self.corner_face]
        self.next_corner = self.start[self.corner_face] + (local + 1) % np.maximum(size, 1)
        self.prev_corner = self.start[self.corner_face] + (local - 1) % np.maximum(size, 1)

    def face_points(self, face):
        s = self.start[face]
        return self.indices[s : s + self.counts[face]]

    def face_corners(self, face):
        s = self.start[face]
        return np.arange(s, s + self.counts[face])

    @cached_property
    def _edge_table(self):
        a = self.indices
        b = self.indices[self.next_corner]
        pairs = np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1)
        if not len(pairs):
            return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
        edges, inverse = np.unique(pairs, axis=0, return_inverse=True)
        return edges, inverse.reshape(-1)

    @property
    def edges(self):
        """Unique edges, (E, 2), each as (low point, high point), sorted."""
        return self._edge_table[0]

    @property
    def corner_edge(self):
        """The edge each corner's half-edge lies on."""
        return self._edge_table[1]

    def edge_keys(self, pairs):
        """Edge ids for (n, 2) point pairs in either order; -1 where no such edge."""
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if not len(pairs) or not len(self.edges):
            return np.full(len(pairs), -1, dtype=np.int64)
        n = self.n_points + 1
        keys = self.edges[:, 0] * n + self.edges[:, 1]
        want = np.minimum(pairs[:, 0], pairs[:, 1]) * n + np.maximum(pairs[:, 0], pairs[:, 1])
        pos = np.clip(np.searchsorted(keys, want), 0, len(keys) - 1)
        return np.where(keys[pos] == want, pos, -1)

    @cached_property
    def twin(self):
        """For each half-edge, the half-edge going the other way on the face across; -1 on a border."""
        n = self.n_points + 1
        a = self.indices
        b = self.indices[self.next_corner]
        forward = a * n + b
        order = np.argsort(forward, kind="stable")
        sorted_keys = forward[order]
        back = b * n + a
        pos = np.clip(np.searchsorted(sorted_keys, back), 0, max(len(sorted_keys) - 1, 0))
        found = sorted_keys[pos] == back if len(sorted_keys) else np.zeros(0, dtype=bool)
        return np.where(found, order[pos], -1)

    @cached_property
    def edge_face_count(self):
        """How many faces use each edge: 1 on a border, 2 inside a manifold."""
        return np.bincount(self.corner_edge, minlength=len(self.edges))

    def corners_of_points(self):
        """(point_of_corner_sorted, corner order): group corners by the point they sit on."""
        order = np.argsort(self.indices, kind="stable")
        return self.indices[order], order

    # -- geometry ------------------------------------------------------------

    def face_normals(self, points, normalise=True):
        """Newell normals, one per face (area-weighted when normalise is False)."""
        points = np.asarray(points, dtype=np.float64)
        p = points[self.indices]
        q = points[self.indices[self.next_corner]]
        cross = np.cross(p, q)
        normals = sum_by(self.corner_face, cross, self.n_faces) * 0.5
        return unit(normals) if normalise else normals

    def face_centres(self, points):
        points = np.asarray(points, dtype=np.float64)
        sums = sum_by(self.corner_face, points[self.indices], self.n_faces)
        return sums / np.maximum(self.counts, 1)[:, None]

    def point_normals(self, points):
        """Area-weighted average of the faces round each point."""
        area_normals = self.face_normals(points, normalise=False)
        sums = sum_by(self.indices, area_normals[self.corner_face], self.n_points)
        return unit(sums)

    def point_neighbours(self):
        """(rows, cols): each point's neighbours along edges, both directions."""
        e = self.edges
        return np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])


# ---------------------------------------------------------------------------
# maps: how new elements come from old ones
# ---------------------------------------------------------------------------


class Map:
    """New elements as weighted sums of old ones: `new[row] = sum(weight * old[col])`."""

    def __init__(self, n, rows, cols, weights):
        self.n = int(n)
        self.rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        self.cols = np.asarray(cols, dtype=np.int64).reshape(-1)
        self.weights = np.asarray(weights, dtype=np.float64).reshape(-1)

    @classmethod
    def take(cls, cols):
        """Each new element copies one old element."""
        cols = np.asarray(cols, dtype=np.int64).reshape(-1)
        return cls(len(cols), np.arange(len(cols)), cols, np.ones(len(cols)))

    @classmethod
    def lerp(cls, a, b, t):
        """Each new element is `a * (1 - t) + b * t`."""
        a = np.asarray(a, dtype=np.int64).reshape(-1)
        b = np.asarray(b, dtype=np.int64).reshape(-1)
        t = np.broadcast_to(np.asarray(t, dtype=np.float64), a.shape)
        rows = np.arange(len(a))
        return cls(len(a), np.concatenate([rows, rows]), np.concatenate([a, b]), np.concatenate([1.0 - t, t]))

    @classmethod
    def blend(cls, sources, weights):
        """Each new element from its own list of sources and weights (lists of lists)."""
        rows = [np.full(len(s), i) for i, s in enumerate(sources)]
        rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        cols = np.concatenate([np.asarray(s, dtype=np.int64) for s in sources]) if sources else rows
        w = np.concatenate([np.asarray(x, dtype=np.float64) for x in weights]) if weights else rows
        return cls(len(sources), rows, cols, w)

    @classmethod
    def stack(cls, maps):
        """One map listing each map's new elements after the last."""
        offset = 0
        rows, cols, weights = [], [], []
        for m in maps:
            rows.append(m.rows + offset)
            cols.append(m.cols)
            weights.append(m.weights)
            offset += m.n
        if not maps:
            return cls(0, [], [], [])
        return cls(offset, np.concatenate(rows), np.concatenate(cols), np.concatenate(weights))

    def then(self, second):
        """One map doing this one and then `second` (whose sources are this map's new elements)."""
        order = np.argsort(self.rows, kind="stable")
        rows, cols, weights = self.rows[order], self.cols[order], self.weights[order]
        starts = np.searchsorted(rows, np.arange(self.n))
        ends = np.searchsorted(rows, np.arange(self.n), side="right")
        each = (ends - starts)[second.cols]
        offsets = np.zeros(len(each), dtype=np.int64)
        offsets[1:] = np.cumsum(each)[:-1]
        at = np.repeat(starts[second.cols] - offsets, each) + np.arange(int(each.sum()))
        return Map(second.n, np.repeat(second.rows, each), cols[at], np.repeat(second.weights, each) * weights[at])

    def select(self, keep):
        """Only the new elements at `keep` (indices), renumbered in that order."""
        keep = np.asarray(keep, dtype=np.int64)
        new_id = np.full(self.n, -1, dtype=np.int64)
        new_id[keep] = np.arange(len(keep))
        mask = new_id[self.rows] >= 0
        return Map(len(keep), new_id[self.rows[mask]], self.cols[mask], self.weights[mask])

    def dominant(self):
        """The source with the largest weight for each new element (-1 where none)."""
        out = np.full(self.n, -1, dtype=np.int64)
        if not len(self.rows):
            return out
        order = np.lexsort((-self.weights, self.rows))
        rows = self.rows[order]
        first = np.ones(len(rows), dtype=bool)
        first[1:] = rows[1:] != rows[:-1]
        out[rows[first]] = self.cols[order][first]
        return out

    def apply(self, values):
        """Carry `values` (one per old element) onto the new elements."""
        values = np.asarray(values)
        if values.dtype.kind in "fc":
            v = values.astype(np.float64)
            flat = v.reshape(len(v), -1)
            out = np.zeros((self.n, flat.shape[1]))
            if len(self.rows):
                for k in range(flat.shape[1]):
                    out[:, k] = np.bincount(self.rows, weights=flat[self.cols, k] * self.weights, minlength=self.n)
            return out.reshape((self.n,) + v.shape[1:]).astype(values.dtype)
        picks = self.dominant()
        return values[np.maximum(picks, 0)]

    def members(self, old_mask):
        """New elements all of whose sources are in `old_mask` (bool per old element)."""
        if not len(self.rows):
            return np.zeros(self.n, dtype=bool)
        old_mask = np.asarray(old_mask, dtype=bool)
        outside = np.bincount(self.rows, weights=(~old_mask[self.cols]).astype(float), minlength=self.n)
        has = np.bincount(self.rows, minlength=self.n) > 0
        return has & (outside == 0)


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


@dataclass
class MeshIn:
    """A mesh as read from the stage above the chunk."""

    prim: Usd.Prim
    topo: Topology
    points: np.ndarray  # at the reference time
    times: list = field(default_factory=list)  # the points' time samples, empty when not animated
    # The stage the prim was read from, kept alive with it: a scratch upstream stage would
    # otherwise be freed while the prim handle is still in use.
    stage: object = None

    @property
    def path(self):
        return self.prim.GetPath()

    def points_at(self, time):
        value = UsdGeom.Mesh(self.prim).GetPointsAttr().Get(time)
        return np.asarray(value, dtype=np.float64).reshape(-1, 3) if value is not None else self.points

    @cached_property
    def rest(self):
        """Where the points rest: primvars:rest when it matches the points, else the points.

        Picks by position (box, sphere, a knife line, a sculpt stroke) are made here, so an
        animated mesh is cut and sculpted the same on every frame.
        """
        primvar = UsdGeom.PrimvarsAPI(self.prim).GetPrimvar("rest")
        if primvar and primvar.HasValue():
            value = primvar.ComputeFlattened()
            if value is not None and len(value) == len(self.points):
                return np.asarray(value, dtype=np.float64).reshape(-1, 3)
        return self.points

    @cached_property
    def groups(self):
        return read_groups(self.prim)

    @cached_property
    def creases(self):
        """Each edge's crease sharpness (0: none), or None when the mesh has no creases."""
        return read_creases(self.prim, self.topo)

    def holes(self):
        value = UsdGeom.Mesh(self.prim).GetHoleIndicesAttr().Get()
        return np.asarray(value if value is not None else [], dtype=np.int64)


def reference_time(attr):
    """The time a mesh is read at: its default value, else its first time sample."""
    if attr.HasAuthoredValue() and attr.Get(Usd.TimeCode.Default()) is not None:
        return Usd.TimeCode.Default()
    samples = attr.GetTimeSamples()
    return Usd.TimeCode(samples[0]) if samples else Usd.TimeCode.Default()


def read_mesh(prim):
    """The mesh at `prim`, or None when it isn't a mesh with faces."""
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
        return None
    mesh = UsdGeom.Mesh(prim)
    points_attr = mesh.GetPointsAttr()
    time = reference_time(points_attr)
    points = points_attr.Get(time)
    counts = mesh.GetFaceVertexCountsAttr().Get(time)
    indices = mesh.GetFaceVertexIndicesAttr().Get(time)
    if points is None or counts is None or indices is None or not len(counts):
        return None
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    topo = Topology(counts, indices, len(points))
    if topo.n_corners != int(np.sum(topo.counts)) or (topo.n_corners and topo.indices.max() >= len(points)):
        logger.warning("%s: faceVertexIndices don't match its points; skipped", prim.GetPath())
        return None
    times = list(points_attr.GetTimeSamples())
    return MeshIn(prim, topo, points, times if len(times) > 1 else [])


def upstream_meshes(node, param_name="prim_path"):
    """(upstream stage, [MeshIn]) for every mesh the chunk's prim-path param names.

    Read from the stage of the chunks above this one only, never through the chunk's own
    or a later chunk's edits: the chunk writes the whole mesh over the prim it reads.
    """
    param = node.get_param(param_name)
    paths = chunk_utils.target_paths(param) if param is not None and param.value else []
    if not paths:
        return None, []
    upstream = chunk_stage.get_upstream_stage(node.get_stage(), node.get_scene(), node)
    meshes = []
    for path in paths:
        prim = upstream.GetPrimAtPath(path)
        if prim and prim.IsValid() and prim.IsInstanceProxy():
            logger.warning("%s is inside an instance; it can't be edited", path)
            continue
        if (mesh := read_mesh(prim)) is not None:
            mesh.stage = upstream
            meshes.append(mesh)
    return upstream, meshes


# ---------------------------------------------------------------------------
# groups and selections
# ---------------------------------------------------------------------------


@dataclass
class Group:
    element: str
    indices: np.ndarray  # faces/points: ids; edges: (n, 2) point pairs
    family: str = ""


#: Edge groups are int[] attributes named this plus the group's name, as point pairs. Not
#: GeomSubsets like face and point groups: usdview's renderer (USD 26.05) warns "Unsupported
#: GeomSubset type: edge" for every edge subset on every redraw.
EDGE_GROUP_PREFIX = "modelling:edges:"


def read_groups(prim):
    """{name: Group} for every group on the mesh: its GeomSubsets and its edge groups."""
    groups = {}
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
        element = subset.GetElementTypeAttr().Get() or FACE
        indices = np.asarray(subset.GetIndicesAttr().Get() or [], dtype=np.int64)
        if element == EDGE:
            indices = indices[: len(indices) // 2 * 2].reshape(-1, 2)
        groups[subset.GetPrim().GetName()] = Group(str(element), indices, subset.GetFamilyNameAttr().Get() or "")
    for attr in prim.GetAuthoredAttributes():
        name = attr.GetName()
        if name.startswith(EDGE_GROUP_PREFIX):
            flat = np.asarray(attr.Get() or [], dtype=np.int64)
            groups[name[len(EDGE_GROUP_PREFIX):]] = Group(EDGE, flat[: len(flat) // 2 * 2].reshape(-1, 2))
    return groups


def valid_group_name(name):
    name = (name or "").strip()
    return Tf.MakeValidIdentifier(name) if name else ""


def element_count(topo, element):
    # One at a time: counting edges builds the edge table (a sort over every corner), seconds
    # on a mesh of a million points, and counting points or faces must not pay for it.
    if element == POINT:
        return topo.n_points
    if element == FACE:
        return topo.n_faces
    return len(topo.edges)


def convert(topo, mask, src, dst):
    """A bool mask over `src` elements turned into one over `dst` elements.

    Points to faces and edges keep only those whose points are all picked, as most modelling
    tools do. Faces to edges or points take every edge and point the faces use.
    """
    mask = np.asarray(mask, dtype=bool)
    if src == dst:
        return mask
    if src == FACE:
        corners = mask[topo.corner_face]
        if dst == POINT:
            out = np.zeros(topo.n_points, dtype=bool)
            out[topo.indices[corners]] = True
            return out
        out = np.zeros(len(topo.edges), dtype=bool)
        out[topo.corner_edge[corners]] = True
        return out
    if src == EDGE:
        points = np.zeros(topo.n_points, dtype=bool)
        points[topo.edges[mask].reshape(-1)] = True
        if dst == POINT:
            return points
        # Faces whose every edge is picked.
        missing = np.bincount(topo.corner_face, weights=(~mask[topo.corner_edge]).astype(float), minlength=topo.n_faces)
        return missing == 0
    # src == POINT
    if dst == EDGE:
        return mask[topo.edges[:, 0]] & mask[topo.edges[:, 1]]
    missing = np.bincount(topo.corner_face, weights=(~mask[topo.indices]).astype(float), minlength=topo.n_faces)
    return missing == 0


_KIND_WORDS = {
    "face": FACE, "faces": FACE, "f": FACE,
    "point": POINT, "points": POINT, "p": POINT, "vertex": POINT, "vertices": POINT,
    "edge": EDGE, "edges": EDGE, "e": EDGE,
}
_RANGE = re.compile(r"^(\d+)(?:-(\d+))?$")
_EDGE = re.compile(r"^(\d+)/(\d+)$")


class SelectionError(ValueError):
    pass


def resolve(text, mesh, element, groups=None, empty_is_all=True):
    """A bool mask over `element` for selection text on `mesh`.

    Text is a list of words: group names, `*` (everything), and numbers after `faces`,
    `points` or `edges`: `faces 0-11 14`, `points 3 4`, `edges 3/7 7/8`. A leading `^`
    takes a word away instead of adding it: `* ^top`. Bare numbers are faces.

    Args:
        text: The selection text.
        mesh: The MeshIn (or anything with a .topo).
        element: What the mask is over: FACE, POINT or EDGE.
        groups: {name: Group}; defaults to the mesh's own groups.
        empty_is_all: Whether empty text means every element (else none).

    Raises:
        SelectionError: A group name the mesh doesn't have, or an index past the end.
    """
    topo = mesh.topo
    groups = mesh.groups if groups is None else groups
    n = element_count(topo, element)
    words = (text or "").replace(",", " ").split()
    if not words:
        return np.full(n, bool(empty_is_all))
    out = np.zeros(n, dtype=bool)
    kind = FACE
    for i, word in enumerate(words):
        lower = word.lower()
        if lower in _KIND_WORDS and not _names_group(word, groups, words[i + 1 : i + 2]):
            kind = _KIND_WORDS[lower]
            continue
        remove = word.startswith("^")
        word = word[1:] if remove else word
        part = _word_mask(topo, groups, kind, word)
        part = convert(topo, part[1], part[0], element)
        out = out & ~part if remove else out | part
    return out


def _names_group(word, groups, following):
    """Whether a word that is also a selection word ('face', 'points', ...) means the group of that name.

    It does when the mesh has such a group and no numbers follow: a Select whose group is
    called 'face' gives 'face', and the chunk below must get those faces, not nothing.
    'faces 3' still means face 3.
    """
    if word not in groups:
        return False
    nxt = following[0].lstrip("^") if following else ""
    return not (_RANGE.match(nxt) or _EDGE.match(nxt))


def _word_mask(topo, groups, kind, word):
    """(element, bool mask) for one word of a selection."""
    if word == "all" and word in groups:
        return groups[word].element, group_mask(topo, groups[word])
    if word in ("*", "all"):
        return FACE, np.ones(topo.n_faces, dtype=bool)
    if kind == EDGE and (m := _EDGE.match(word)):
        ids = topo.edge_keys([[int(m.group(1)), int(m.group(2))]])
        if ids[0] < 0:
            raise SelectionError(f"there is no edge {word}")
        mask = np.zeros(len(topo.edges), dtype=bool)
        mask[ids] = True
        return EDGE, mask
    if m := _RANGE.match(word):
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) else lo
        lo, hi = min(lo, hi), max(lo, hi)
        n = element_count(topo, POINT if kind == POINT else FACE)
        if hi >= n:
            raise SelectionError(f"{'point' if kind == POINT else 'face'} {hi} is past the last one ({n - 1})")
        mask = np.zeros(n, dtype=bool)
        mask[lo : hi + 1] = True
        return (POINT if kind == POINT else FACE), mask
    group = groups.get(word)
    if group is None:
        raise SelectionError(f"there is no group called '{word}'")
    return group.element, group_mask(topo, group)


def group_mask(topo, group):
    n = element_count(topo, group.element)
    mask = np.zeros(n, dtype=bool)
    if group.element == EDGE:
        ids = topo.edge_keys(group.indices)
        mask[ids[ids >= 0]] = True
    else:
        idx = group.indices
        mask[idx[(idx >= 0) & (idx < n)]] = True
    return mask


def mask_to_indices(topo, mask, element):
    """Subset indices for a mask: ids, or flat point pairs for edges."""
    ids = np.flatnonzero(mask)
    if element == EDGE:
        return topo.edges[ids].reshape(-1)
    return ids


def warn(node, mesh, text):
    """`text` for the readout, also logged as a warning; for a chunk that left `mesh` as it was.

    A readout is easy to miss in a long chain: a group that matched nothing leaves the mesh
    unchanged with no other sign. The log reaches usdview's console and a script's output.
    """
    logger.warning("%s left %s as it was: %s", getattr(node, "name", node), mesh.path, text)
    return text


def describe(mask, element):
    """`'12 faces'`, for a readout."""
    n = int(np.count_nonzero(mask))
    return f"{n} {element}{'' if n == 1 else 's'}"


def compact_text(element, ids):
    """Indices as selection text with ranges: `faces 0-3 7`."""
    ids = sorted({int(i) for i in ids})
    parts = []
    i = 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        parts.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return f"{element}s " + " ".join(parts) if parts else ""


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------


@dataclass
class Edit:
    """A new mesh made from an old one.

    `point_map`, `corner_map` and `face_src` say where each new point, face-corner and face
    came from, and carry every primvar, group and hole across. `place(points)` gives the new
    points for any set of old points (one time sample of an animated mesh); by default it is
    the point map.
    """

    counts: np.ndarray
    indices: np.ndarray
    points: np.ndarray
    point_map: Map
    corner_map: Map
    face_src: np.ndarray
    groups: dict = field(default_factory=dict)  # name -> Group, made by the chunk
    place: object = None
    keeps_normals: bool = False
    holes: np.ndarray | None = None  # set to replace the carried holes
    # New faces the edit made (walls, cut pieces' new sides): they take their source face's
    # look (uniform primvars, material groups) but don't join a plain group the user picked.
    born: np.ndarray | None = None
    # Each new edge's crease sharpness, when the edit sets them (Edit Mesh's Crease, Subdivide);
    # None carries the old mesh's creases along the edges they lie on.
    creases: np.ndarray | None = None

    @property
    def topo(self):
        return Topology(self.counts, self.indices, len(self.points))


def _vt(values, like):
    """A Vt array of the same type as `like` from numpy `values`."""
    kind = type(like)
    arr = np.ascontiguousarray(values)
    try:
        return kind.FromNumpy(arr.astype(np.asarray(like).dtype, copy=False))
    except Exception:  # noqa: BLE001 - some Vt types have no FromNumpy
        return kind(arr.tolist())


def _extent(points):
    if not len(points):
        return Vt.Vec3fArray(2)
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    return Vt.Vec3fArray.FromNumpy(np.asarray([lo, hi], dtype=np.float32))


def _points_vt(points):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))


def author_points(stage, mesh, points_by_time, keeps_normals=False):
    """Write new point positions (same topology) over `mesh`, at each time it is animated.

    Args:
        stage: The chunk's stage, authored inside its edit context.
        mesh: The MeshIn that was read.
        points_by_time: {Usd.TimeCode: (n, 3)} including the reference time.
        keeps_normals: Leave authored normals alone (they no longer fit moved points).
    """
    prim = stage.OverridePrim(mesh.path)
    target = UsdGeom.Mesh(prim)
    for time, points in points_by_time.items():
        target.GetPointsAttr().Set(_points_vt(points), time)
        target.GetExtentAttr().Set(_extent(points), time)
    if points_by_time and Usd.TimeCode.Default() not in points_by_time:
        # Animated: the default extent from below no longer fits, so give it the first frame's.
        first = points_by_time[min(points_by_time, key=lambda t: t.GetValue() if hasattr(t, "GetValue") else t)]
        target.GetExtentAttr().Set(_extent(first))
    if not keeps_normals:
        _block_normals(mesh.prim, prim)
    _restore_colour(mesh.prim, prim)


def _block_normals(src_prim, prim):
    if src_prim.GetAttribute("normals").HasAuthoredValue():
        prim.CreateAttribute("normals", Sdf.ValueTypeNames.Normal3fArray).Block()
    primvar = UsdGeom.PrimvarsAPI(src_prim).GetPrimvar("normals")
    if primvar and primvar.HasAuthoredValue():
        prim.CreateAttribute("primvars:normals", Sdf.ValueTypeNames.Normal3fArray).Block()


def author_edit(stage, mesh, edit, path=None):
    """Write `edit` over `mesh` in the chunk's layer: topology, points, primvars, groups, holes.

    Everything that hangs off the old elements comes across through the edit's maps:
    vertex primvars by the point map, faceVarying ones by the corner map, uniform ones and
    face groups and holes by the face each new face came from. An animated mesh gets new
    points at each of its time samples. `path` writes it to another prim instead (Separate).
    """
    path = Sdf.Path(str(path)) if path else mesh.path
    prim = stage.OverridePrim(path)
    target = UsdGeom.Mesh(prim)
    topo_new = Topology(edit.counts, edit.indices, len(edit.points))
    src = mesh.prim

    target.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(edit.counts, dtype=np.int32)))
    target.GetFaceVertexIndicesAttr().Set(
        Vt.IntArray.FromNumpy(np.ascontiguousarray(edit.indices, dtype=np.int32))
    )
    target.GetPointsAttr().Set(_points_vt(edit.points), reference_time(UsdGeom.Mesh(src).GetPointsAttr()))
    target.GetExtentAttr().Set(_extent(edit.points))
    place = edit.place or edit.point_map.apply
    first = None
    for time in mesh.times:
        points = place(mesh.points_at(time))
        target.GetPointsAttr().Set(_points_vt(points), time)
        target.GetExtentAttr().Set(_extent(points), time)
        first = points if first is None else first
    if first is not None:
        target.GetExtentAttr().Set(_extent(first))  # the default extent fits the first frame
    if mesh.times and UsdGeom.Mesh(src).GetPointsAttr().Get(Usd.TimeCode.Default()) is not None:
        target.GetPointsAttr().Set(_points_vt(edit.points))

    _carry_primvars(src, prim, edit, mesh.topo, mesh.points)
    _restore_colour(src, prim, {
        UsdGeom.Tokens.vertex: edit.point_map, UsdGeom.Tokens.varying: edit.point_map,
        UsdGeom.Tokens.faceVarying: edit.corner_map,
        UsdGeom.Tokens.uniform: Map.take(np.maximum(edit.face_src, 0)),
    })
    if edit.keeps_normals:
        _carry_normals(src, prim, edit)
    else:
        _block_normals(src, prim)

    holes = edit.holes
    if holes is None:
        old = mesh.holes()
        if len(old):
            old_mask = np.zeros(mesh.topo.n_faces, dtype=bool)
            old_mask[old[(old >= 0) & (old < mesh.topo.n_faces)]] = True
            fs = edit.face_src
            holes = np.flatnonzero((fs >= 0) & old_mask[np.maximum(fs, 0)])
    if holes is not None:
        target.GetHoleIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(holes, dtype=np.int32)))

    for name in _STALE_TOPOLOGY_ATTRS:
        attr = src.GetAttribute(name)
        if attr and attr.HasAuthoredValue():
            prim.CreateAttribute(name, attr.GetTypeName()).Block()
    old_creases = getattr(mesh, "creases", None)
    creases = edit.creases
    if creases is None and old_creases is not None:
        creases = carry_creases(mesh.topo, old_creases, edit.point_map, topo_new)
    if creases is not None or old_creases is not None:
        author_creases(prim, topo_new, creases)

    carried = carry_groups(mesh, edit, topo_new)
    carried.update(edit.groups)
    write_groups(stage, path, carried, topo_new)


def _primvar_value(primvar):
    value = primvar.ComputeFlattened()
    if value is None:
        samples = primvar.GetAttr().GetTimeSamples()
        if samples:
            value = primvar.ComputeFlattened(Usd.TimeCode(samples[0]))
    return value


def _carry_primvars(src, prim, edit, topo_old, old_points):
    api = UsdGeom.PrimvarsAPI(src)
    out_api = UsdGeom.PrimvarsAPI(prim)
    sizes = {
        UsdGeom.Tokens.vertex: (topo_old.n_points, edit.point_map),
        UsdGeom.Tokens.varying: (topo_old.n_points, edit.point_map),
        UsdGeom.Tokens.faceVarying: (topo_old.n_corners, edit.corner_map),
        UsdGeom.Tokens.uniform: (topo_old.n_faces, Map.take(np.maximum(edit.face_src, 0))),
    }
    for primvar in api.GetPrimvarsWithAuthoredValues():
        name = primvar.GetPrimvarName()
        if name == "normals" or (name == "displayColor" and _is_highlight(primvar.GetAttr())):
            continue
        interpolation = primvar.GetInterpolation()
        if interpolation not in sizes or primvar.GetAttr().GetTypeName().isArray is False:
            continue
        value = _primvar_value(primvar)
        n_old, m = sizes[interpolation]
        if value is None:
            continue
        base = np.asarray(value)
        element = max(primvar.GetElementSize(), 1)
        fix_element = False
        if element > 1 and len(base) == n_old * element:
            # Several values per element: carried as one row each.
            rows = base.reshape((n_old, -1))
            new = m.apply(rows).reshape((-1,) + base.shape[1:])
        elif len(base) == n_old:
            # One value each, whatever elementSize says. (Mesh's rest says the point count.)
            new = m.apply(base)
            fix_element = element != 1
        else:
            # Not one per element: it can't follow the edit, and left as it was it would no
            # longer fit the mesh. Blocked rather than left wrong.
            out_api.CreatePrimvar(name, primvar.GetTypeName(), interpolation).GetAttr().Block()
            continue
        if name == "rest" and m is edit.point_map and new.shape == edit.points.shape:
            # A new point rests where its sources rest, moved as far as the edit moved it, so
            # rest keeps the new shape (a sculpt or a pick at rest can tell the points apart).
            new = new + (edit.points - edit.point_map.apply(old_points))
        out = out_api.CreatePrimvar(name, primvar.GetTypeName(), interpolation)
        out.GetAttr().Set(_vt(new, value))
        if fix_element:
            out.SetElementSize(1)
        if primvar.IsIndexed() or out.GetIndicesAttr().HasAuthoredValue():
            out.CreateIndicesAttr().Block()


def _carry_normals(src, prim, edit):
    attr = src.GetAttribute("normals")
    if not attr or not attr.HasAuthoredValue():
        return
    value = attr.Get()
    interpolation = UsdGeom.Mesh(src).GetNormalsInterpolation()
    m = {
        UsdGeom.Tokens.vertex: edit.point_map,
        UsdGeom.Tokens.varying: edit.point_map,
        UsdGeom.Tokens.faceVarying: edit.corner_map,
        UsdGeom.Tokens.uniform: Map.take(np.maximum(edit.face_src, 0)),
    }.get(interpolation)
    if m is None or value is None:
        return
    new = unit(m.apply(np.asarray(value, dtype=np.float64)))
    prim.CreateAttribute("normals", Sdf.ValueTypeNames.Normal3fArray).Set(_vt(new.astype(np.float32), value))


def carry_groups(mesh, edit, topo_new):
    """The mesh's existing groups, renumbered onto the edited mesh."""
    out = {}
    face_src = np.asarray(edit.face_src)
    edges_from = None   # worked out once for every edge group: a Subdivide carries several
    for name, group in mesh.groups.items():
        if name in edit.groups:
            continue
        old_mask = group_mask(mesh.topo, group)
        if group.element == FACE:
            new_mask = (face_src >= 0) & old_mask[np.maximum(face_src, 0)]
            if edit.born is not None and not group.family:
                new_mask &= ~edit.born
        elif group.element == POINT:
            new_mask = edit.point_map.members(old_mask)
        else:
            if edges_from is None:
                edges_from = _edge_sources(mesh.topo, edit.point_map, topo_new)
            new_mask = _carry_edges(mesh.topo, old_mask, edit.point_map, topo_new, edges_from)
        out[name] = Group(group.element, mask_to_indices(topo_new, new_mask, group.element), group.family)
    return out


def _edge_sources(topo_old, point_map, topo_new):
    """For each new edge, the old edge its two ends were made from, or -1: both ends made
    from that edge's two points (a copy or a cut into it). The same for every edge group of
    an edit, so carry_groups works it out once."""
    if not len(topo_new.edges):
        return np.zeros(0, dtype=np.int64)
    # Each new point's sources (up to two kept, which covers copies and cuts into an edge).
    srcs = np.full((point_map.n, 2), -1, dtype=np.int64)
    order = np.lexsort((-point_map.weights, point_map.rows))
    rows, cols = point_map.rows[order], point_map.cols[order]
    keep = point_map.weights[order] > 1e-9
    rows, cols = rows[keep], cols[keep]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = rows[1:] != rows[:-1]
    srcs[rows[first], 0] = cols[first]
    second = ~first
    srcs[rows[second], 1] = np.where(srcs[rows[second], 1] < 0, cols[second], srcs[rows[second], 1])
    a = srcs[topo_new.edges[:, 0]]
    b = srcs[topo_new.edges[:, 1]]
    both = np.concatenate([a, b], axis=1)
    lo = np.where(both >= 0, both, np.iinfo(np.int64).max).min(axis=1)
    hi = both.max(axis=1)
    # How many different old points the ends come from, per row, in numpy: a Python set
    # per edge was a quarter of a second a call on a 4,000-edge body.
    ranked = np.sort(both, axis=1)
    valid = ranked >= 0
    distinct = valid[:, 0].astype(np.int64) + (valid[:, 1:] & (ranked[:, 1:] != ranked[:, :-1])).sum(axis=1)
    candidate = (distinct == 2) & (lo >= 0)
    keys = np.full(len(topo_new.edges), -1, dtype=np.int64)
    if candidate.any():
        keys[candidate] = topo_old.edge_keys(np.stack([lo[candidate], hi[candidate]], axis=1))
    return keys


def _carry_edges(topo_old, old_mask, point_map, topo_new, sources=None):
    """New edges that lie along a picked old edge: both ends made from that edge's points."""
    if not len(topo_new.edges):
        return np.zeros(0, dtype=bool)
    if not old_mask.any():
        return np.zeros(len(topo_new.edges), dtype=bool)
    keys = _edge_sources(topo_old, point_map, topo_new) if sources is None else sources
    return (keys >= 0) & old_mask[np.maximum(keys, 0)]


def read_creases(prim, topo):
    """Each edge's crease sharpness from the mesh's crease attributes, or None when it has none.

    A crease is a run of points (creaseLengths of them, from creaseIndices) with one sharpness,
    or one per edge along it (creaseSharpnesses then has an entry per edge). Pairs that are no
    edge of the mesh are left out; where creases overlap, the sharper one wins.
    """
    mesh = UsdGeom.Mesh(prim)
    indices = mesh.GetCreaseIndicesAttr().Get()
    lengths = mesh.GetCreaseLengthsAttr().Get()
    sharpness = mesh.GetCreaseSharpnessesAttr().Get()
    if not indices or not lengths or not sharpness:
        return None
    indices = np.asarray(indices, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    sharpness = np.asarray(sharpness, dtype=np.float64)
    per_edge = len(sharpness) == int(np.maximum(lengths - 1, 0).sum()) and len(sharpness) != len(lengths)
    pairs, values, at, k = [], [], 0, 0
    for i, n in enumerate(lengths):
        run = indices[at:at + n]
        at += n
        for j in range(len(run) - 1):
            pairs.append((run[j], run[j + 1]))
            values.append(sharpness[k] if per_edge else sharpness[min(i, len(sharpness) - 1)])
            k += 1
    out = np.zeros(len(topo.edges), dtype=np.float64)
    if pairs:
        keys = topo.edge_keys(np.asarray(pairs))
        ok = keys >= 0
        np.maximum.at(out, keys[ok], np.asarray(values)[ok])
    return out


def carry_creases(topo_old, creases, point_map, topo_new):
    """The creases renumbered onto an edited mesh: a new edge lying along a creased old edge
    (both ends made from its points: a cut's halves, an extrude's copy) takes its sharpness."""
    out = np.zeros(len(topo_new.edges), dtype=np.float64)
    if creases is None:
        return out
    if (topo_old.n_points == topo_new.n_points and np.array_equal(topo_old.counts, topo_new.counts)
            and np.array_equal(topo_old.indices, topo_new.indices)):
        return np.asarray(creases, dtype=np.float64).copy()   # same mesh, points moved: same edges
    if not (np.asarray(creases) > 0).any():
        return out
    keys = _edge_sources(topo_old, point_map, topo_new)   # once, not once per sharpness
    found = keys >= 0
    out[found] = np.asarray(creases, dtype=np.float64)[keys[found]]
    return out


def author_creases(prim, topo, creases):
    """Write per-edge sharpness as the mesh's creases: one two-point crease per creased edge.
    No creased edge left: the attributes are written empty, so none come through from below."""
    creased = np.flatnonzero(creases > 0) if creases is not None else np.zeros(0, dtype=np.int64)
    pairs = topo.edges[creased].reshape(-1) if len(creased) else np.zeros(0, dtype=np.int64)
    mesh = UsdGeom.Mesh(prim)
    mesh.CreateCreaseIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(pairs, dtype=np.int32)))
    mesh.CreateCreaseLengthsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(creased), 2, dtype=np.int32)))
    mesh.CreateCreaseSharpnessesAttr().Set(
        Vt.FloatArray.FromNumpy(np.ascontiguousarray(creases[creased] if len(creased) else [], dtype=np.float32)))


def write_groups(stage, mesh_path, groups, topo):
    """Write {name: Group}: faces and points as GeomSubsets under the mesh, edges as attributes."""
    for name, group in groups.items():
        indices = np.asarray(group.indices, dtype=np.int64).reshape(-1)
        if group.element == EDGE:
            attr = stage.OverridePrim(mesh_path).CreateAttribute(EDGE_GROUP_PREFIX + name, Sdf.ValueTypeNames.IntArray,
                                                                 custom=True)
            attr.Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(indices, dtype=np.int32)))
            continue
        subset = UsdGeom.Subset.Define(stage, mesh_path.AppendChild(name))
        subset.GetElementTypeAttr().Set(group.element)
        subset.GetIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(indices, dtype=np.int32)))
        if group.family:
            subset.GetFamilyNameAttr().Set(group.family)


def identity_edit(mesh, points=None):
    """An Edit that keeps the topology (for a chunk that only moves points or adds groups)."""
    topo = mesh.topo
    return Edit(
        counts=topo.counts,
        indices=topo.indices,
        points=mesh.points if points is None else points,
        point_map=Map.take(np.arange(topo.n_points)),
        corner_map=Map.take(np.arange(topo.n_corners)),
        face_src=np.arange(topo.n_faces),
        keeps_normals=points is None,
    )


def keep_faces(mesh, keep):
    """An Edit with only the faces in `keep` (bool mask), and the points they use."""
    topo = mesh.topo
    keep = np.asarray(keep, dtype=bool)
    faces = np.flatnonzero(keep)
    corners = keep[topo.corner_face]
    used = np.zeros(topo.n_points, dtype=bool)
    used[topo.indices[corners]] = True
    old_points = np.flatnonzero(used)
    new_id = np.full(topo.n_points, -1, dtype=np.int64)
    new_id[old_points] = np.arange(len(old_points))
    return Edit(
        counts=topo.counts[faces],
        indices=new_id[topo.indices[corners]],
        points=mesh.points[old_points],
        point_map=Map.take(old_points),
        corner_map=Map.take(np.flatnonzero(corners)),
        face_src=faces,
        keeps_normals=True,
    )


def rip_edges(mesh, edges):
    """An Edit with the mesh torn open along the edges in `edges` (bool per edge): Blender's Rip.

    Round each point, the faces stay joined only across edges that are not picked; each fan
    of faces so parted gets its own copy of the point. A closed loop of picked edges cuts the
    mesh into two pieces whose open borders lie on each other, a run of edges opens a slit.
    Points no face uses are kept as they are.
    """
    topo = mesh.topo
    edges = np.asarray(edges, dtype=bool)
    corners = np.arange(topo.n_corners)
    label = corners.copy()
    across = topo.twin
    same_point = np.where(across >= 0, topo.next_corner[np.maximum(across, 0)], -1)
    joined = (across >= 0) & ~edges[topo.corner_edge]
    a, b = corners[joined], same_point[joined]
    while True:
        low = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    # A new point per fan, in the order of the points they copy; then the unused points.
    fans, fan_of = np.unique(label, return_inverse=True)
    fan_point = topo.indices[fans]
    order = np.argsort(fan_point, kind="stable")
    rank = np.empty(len(fans), dtype=np.int64)
    rank[order] = np.arange(len(fans))
    used = np.zeros(topo.n_points, dtype=bool)
    used[topo.indices] = True
    src = np.concatenate([fan_point[order], np.flatnonzero(~used)])
    points = np.asarray(mesh.points)
    return Edit(
        counts=topo.counts,
        indices=rank[fan_of],
        points=points[src],
        point_map=Map.take(src),
        corner_map=Map.take(corners),
        face_src=np.arange(topo.n_faces),
        keeps_normals=True,
    )


def rip_fill(mesh, edges, width):
    """An Edit with the mesh opened along the picked edges and the gap filled: Blender's Rip Fill.

    Each side of a picked edge slides `width` / 2 back along the edges running away from it (at
    most 45% of them), and the gap is filled with two rows of quads that meet on a new line
    where the edge was. So a line gets edges of its own right there, with no loop cut through
    the rest of the mesh. Where a run of edges ends inside the mesh one quad closes both
    sides, so an all-quad mesh stays one. The points of the new line are the group 'rip_line',
    the filled faces 'rip_fill'. None when nothing opens (a single edge inside the mesh).
    """
    topo = mesh.topo
    edges = np.asarray(edges, dtype=bool) & (topo.edge_face_count == 2)
    torn = rip_edges(mesh, edges)
    old_points, old_of = np.asarray(mesh.points, dtype=np.float64), torn.point_map.cols
    split = np.bincount(old_of, minlength=topo.n_points) > 1
    if not split.any():
        return None
    own = np.asarray(torn.indices)
    corners_at = {}
    for c in np.flatnonzero(split[topo.indices]):
        corners_at.setdefault(int(own[c]), []).append(int(c))
    point_src, point_w = [[int(k)] for k in old_of], [[1.0] for _ in old_of]
    corner_src, corner_w = [[c] for c in range(topo.n_corners)], [[1.0] for _ in range(topo.n_corners)]
    corners_of_face = {}
    for new, corners in corners_at.items():
        at = int(old_of[new])
        # The way back from the line: along the edges that leave it on this side, or, where the
        # side is one face's corner, towards that face's middle.
        away = {}
        for c in corners:
            nxt, prv = int(topo.next_corner[c]), int(topo.prev_corner[c])
            away[c] = [k for k, e in ((nxt, topo.corner_edge[c]), (prv, topo.corner_edge[prv])) if not edges[e]]
        for c in corners:
            if not any(away.values()):
                f = int(topo.corner_face[c])
                corners_of_face.setdefault(f, [int(k) for k in np.flatnonzero(topo.corner_face == f)])
                away[c] = corners_of_face[f]
        to = sorted({int(topo.indices[k]) for ks in away.values() for k in ks})
        reach = float(np.linalg.norm(old_points[to].mean(axis=0) - old_points[at]))
        t = min(0.5 * max(float(width), 0.0) / reach, 0.45) if reach > 1e-12 else 0.0
        point_src[new], point_w[new] = [at, *to], [1.0 - t, *([t / len(to)] * len(to))]
        for c in corners:
            if away[c]:
                corner_src[c], corner_w[c] = [c, *away[c]], [1.0 - t, *([t / len(away[c])] * len(away[c]))]
    middle = np.full(topo.n_points, -1, dtype=np.int64)
    line = np.flatnonzero(split)
    middle[line] = len(old_of) + np.arange(len(line))
    point_src += [[int(k)] for k in line]
    point_w += [[1.0] for _ in line]
    faces, face_src = [], []

    def add(face, like):
        """A filled face: (point, the corner its primvars come from, moved with it or as it was)."""
        faces.append([p for p, _c, _moved in face])
        face_src.append(int(topo.corner_face[like]))
        for _p, c, moved in face:
            corner_src.append(list(corner_src[c]) if moved else [c])
            corner_w.append(list(corner_w[c]) if moved else [1.0])

    for c in np.flatnonzero(edges[topo.corner_edge]):
        c, twin = int(c), int(topo.twin[c])
        if twin < c:
            continue
        c2, twin2 = int(topo.next_corner[c]), int(topo.next_corner[twin])
        a, b = int(topo.indices[c]), int(topo.indices[c2])
        near_a, near_b, far_b, far_a = ((int(own[k]), k, True) for k in (c, c2, twin, twin2))
        if split[a] and split[b]:
            add([near_b, near_a, (middle[a], c, False), (middle[b], c2, False)], c)
            add([far_a, far_b, (middle[b], twin, False), (middle[a], twin2, False)], twin)
        elif split[b]:
            add([near_b, near_a, far_b, (middle[b], c2, False)], c)
        elif split[a]:
            add([far_a, far_b, near_a, (middle[a], c, False)], c)
    points = Map.blend(point_src, point_w)
    n_old = topo.n_faces
    return Edit(
        counts=np.concatenate([topo.counts, np.full(len(faces), 4, dtype=np.int64)]),
        indices=np.concatenate([own, np.asarray(faces, dtype=np.int64).reshape(-1)]),
        points=points.apply(old_points),
        point_map=points,
        corner_map=Map.blend(corner_src, corner_w),
        face_src=np.concatenate([np.arange(n_old), np.asarray(face_src, dtype=np.int64)]),
        born=np.concatenate([np.zeros(n_old, dtype=bool), np.ones(len(faces), dtype=bool)]),
        groups={"rip_line": Group(POINT, middle[line]),
                "rip_fill": Group(FACE, n_old + np.arange(len(faces)))},
    )


def join_near(points, mask, distance):
    """A number per point, the same for picked points within `distance` of each other, chained."""
    points = np.asarray(points, dtype=np.float64)
    label = np.arange(len(points))
    ids = np.flatnonzero(mask)
    if len(ids) < 2 or distance <= 0:
        return label
    # Only points in neighbouring cells of a grid that size can be that near.
    cells = {}
    for i, cell in zip(ids, map(tuple, np.floor(points[ids] / distance).astype(np.int64))):
        cells.setdefault(cell, []).append(int(i))

    def root(i):
        while label[i] != i:
            label[i] = label[label[i]]
            i = label[i]
        return i

    steps = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    for cell, here in cells.items():
        near = [j for d in steps for j in cells.get((cell[0] + d[0], cell[1] + d[1], cell[2] + d[2]), ())]
        for i in here:
            for j in near:
                if j > i and np.linalg.norm(points[i] - points[j]) <= distance:
                    a, b = root(i), root(j)
                    label[max(a, b)] = min(a, b)
    return np.array([root(int(i)) for i in range(len(points))])


def join_edges(topo, edges):
    """A number per point, the same for points joined by the edges in `edges` (bool per edge)."""
    label = np.arange(topo.n_points)
    pairs = topo.edges[np.asarray(edges, dtype=bool)]
    while len(pairs):
        low = np.minimum(label[pairs[:, 0]], label[pairs[:, 1]])
        new = label.copy()
        np.minimum.at(new, pairs[:, 0], low)
        np.minimum.at(new, pairs[:, 1], low)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    return label


def _loops_left(corners, points):
    """A face's corners once some of its points are one: runs of the same point count once, and a
    face pinched at a point falls into the loops either side of it. Each loop: [corners of a run]."""
    runs = []
    for c, p in zip(corners, points):
        if runs and runs[-1][0] == p:
            runs[-1][1].append(c)
        else:
            runs.append((p, [c]))
    if len(runs) > 1 and runs[0][0] == runs[-1][0]:
        runs[0] = (runs[0][0], runs.pop()[1] + runs[0][1])
    seen = {}
    for k, (p, _cs) in enumerate(runs):
        if p in seen:
            i = seen[p]
            return (_loops_left(*_flat(runs[i:k])) + _loops_left(*_flat(runs[:i] + runs[k:])))
        seen[p] = k
    return [runs] if len(runs) >= 3 else []


def _flat(runs):
    return [c for _p, cs in runs for c in cs], [p for p, cs in runs for _c in cs]


def merge_points(mesh, label):
    """An Edit with the points that share a number in `label` made one, in their middle: Blender's M.

    A face that loses a corner keeps the rest, one left with fewer than three goes, and two
    faces left back to back on the same points go together. UVs at a merged corner are the
    average of the corners it takes in; edge groups and creases move with their edges. The
    merged points are the group 'merged'. None when no two points share a number.

    Raises:
        SelectionError: Every face would go.
    """
    topo = mesh.topo
    label = np.asarray(label, dtype=np.int64)
    _roots, new_of, size = np.unique(label, return_inverse=True, return_counts=True)
    if len(size) == topo.n_points:
        return None
    starts = np.concatenate([[0], np.cumsum(topo.counts)])
    faces, corner_src, face_src = [], [], []
    joined = new_of[topo.indices]
    hit = np.bincount(topo.corner_face, weights=(size[joined] > 1).astype(float), minlength=topo.n_faces) > 0
    for f in range(topo.n_faces):
        corners = range(int(starts[f]), int(starts[f + 1]))
        if hit[f]:
            loops = _loops_left(list(corners), [int(joined[c]) for c in corners])
        else:
            loops = [[(int(joined[c]), [c]) for c in corners]]
        for loop in loops:
            faces.append([p for p, _cs in loop])
            corner_src.append([cs for _p, cs in loop])
            face_src.append(f)
    # Two faces on the same points, facing opposite ways: a flap with nothing in it.
    by_points = {}
    for i, face in enumerate(faces):
        by_points.setdefault(frozenset(face), []).append(i)
    gone = set()
    for same in by_points.values():
        while len(same) > 1:
            a = same.pop()
            turned = {(q, p) for p, q in zip(faces[a], faces[a][1:] + faces[a][:1])}
            back = next((b for b in same if set(zip(faces[b], faces[b][1:] + faces[b][:1])) == turned), None)
            if back is not None:
                same.remove(back)
                gone |= {a, back}
    kept = [i for i in range(len(faces)) if i not in gone]
    if not kept:
        raise SelectionError("the merge would leave no face")
    sources = [cs for i in kept for cs in corner_src[i]]
    order = np.argsort(new_of, kind="stable")
    members = np.split(order, np.cumsum(size)[:-1])
    point_map = Map.blend([m.tolist() for m in members], [[1.0 / len(m)] * len(m) for m in members])
    edit = drop_unused_points(Edit(
        counts=np.array([len(faces[i]) for i in kept], dtype=np.int64),
        indices=np.array([p for i in kept for p in faces[i]], dtype=np.int64),
        points=point_map.apply(np.asarray(mesh.points, dtype=np.float64)),
        point_map=point_map,
        corner_map=Map.blend(sources, [[1.0 / len(cs)] * len(cs) for cs in sources]),
        face_src=np.array([face_src[i] for i in kept], dtype=np.int64),
        groups={"merged": Group(POINT, np.flatnonzero(size > 1))},
    ))
    # Which new point each old one is, after the unused went: by the sources each one has.
    where = np.full(topo.n_points, -1, dtype=np.int64)
    where[edit.point_map.cols] = edit.point_map.rows
    after = edit.topo
    ends = where[topo.edges]
    lies = (ends >= 0).all(axis=1) & (ends[:, 0] != ends[:, 1])
    keys = np.full(len(topo.edges), -1, dtype=np.int64)
    if lies.any():
        keys[lies] = after.edge_keys(ends[lies])
    for name, group in mesh.groups.items():
        if group.element == EDGE:
            on = group_mask(topo, group) & (keys >= 0)
            edit.groups[name] = Group(EDGE, after.edges[np.unique(keys[on])], group.family)
    creases = getattr(mesh, "creases", None)
    if creases is not None:
        edit.creases = np.zeros(len(after.edges))
        on = keys >= 0
        np.maximum.at(edit.creases, keys[on], np.asarray(creases)[on])
    return edit


def _open_runs(topo, picked):
    """The picked open edges as runs of points, each [points], closed or not, going the way a face
    filling them goes: against the faces already there. Also the corner each point is taken from."""
    corners = np.flatnonzero((topo.twin < 0) & picked[topo.corner_edge] & (topo.edge_face_count[topo.corner_edge] == 1))
    ahead, like = {}, {}
    for c in corners:
        a, b = int(topo.indices[c]), int(topo.indices[topo.next_corner[c]])
        ahead.setdefault(b, []).append(a)
        like.setdefault(a, int(c))
        like.setdefault(b, int(topo.next_corner[c]))
    arrives = {b for ends in ahead.values() for b in ends}
    runs = []
    for start in [p for p in ahead if p not in arrives] + list(ahead):
        if not ahead.get(start):
            continue
        run = [start]
        while ahead.get(run[-1]):
            run.append(ahead[run[-1]].pop())
            if run[-1] == start:
                break
        closed = len(run) > 1 and run[-1] == start
        runs.append((run[:-1] if closed else run, closed))
    return runs, like


def _ladder(ring, points, taken):
    """A ring of points as quads across it (one triangle when their number is odd), over its
    shortest rungs, none along an edge the mesh has already; None when there is no such way."""
    n = len(ring)
    if n < 5:
        return [list(ring)]
    best, best_cost = None, np.inf
    for start in range(n):
        r = ring[start:] + ring[:start]
        rungs = [(r[k], r[n - 1 - k]) for k in range(1, (n - 1) // 2)]
        if any(a == b or (a, b) in taken or (b, a) in taken for a, b in rungs):
            continue
        cost = sum(float(np.linalg.norm(points[a] - points[b])) for a, b in rungs)
        if cost < best_cost - 1e-12:
            best, best_cost = r, cost
    if best is None:
        return None
    faces, lo, hi = [], 0, n - 1
    while hi - lo >= 3:
        faces.append([best[lo], best[lo + 1], best[hi - 1], best[hi]])
        lo, hi = lo + 1, hi - 1
    if hi - lo == 2:
        faces.append([best[lo], best[lo + 1], best[hi]])
    return faces


def _piece_of_point(topo):
    """A number per point, the same for points joined through faces."""
    label = np.arange(topo.n_points)
    a, b = topo.indices, topo.indices[topo.next_corner]
    while True:
        new = label.copy()
        low = np.minimum(label[a], label[b])
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if np.array_equal(new, label):
            return label
        label = new


def _between(one, other, points):
    """Quads joining two rings of as many points, matched where they lie nearest."""
    n = len(one)
    a, b = points[one], points[other]
    costs = [float(np.linalg.norm(a - b[(k - np.arange(n)) % n], axis=1).sum()) for k in range(n)]
    k = int(np.argmin(costs))
    return [[one[i], one[(i + 1) % n], other[(k - i - 1) % n], other[(k - i) % n]] for i in range(n)]


def fill_open(mesh, edges):
    """An Edit with faces over the picked open edges (bool per edge): Blender's F.

    A closed hole is closed. Two rings on separate pieces, a button and the hole it sits in, are
    joined by a ring of quads instead, and become one piece. Runs of open edges are joined end to end, so two edges make a
    quad and two edges in a corner a triangle. More than four points are filled with quads
    across, not one many-sided face. The new faces are the group 'filled'.

    Raises:
        SelectionError: Nothing picked is open, or a face there would share a side wrongly.
    """
    topo = mesh.topo
    runs, like = _open_runs(topo, np.asarray(edges, dtype=bool))
    if not runs:
        raise SelectionError("nothing open to fill: pick edges or points on an open border")
    points = np.asarray(mesh.points, dtype=np.float64)
    rings = [run for run, closed in runs if closed]
    loose = [run for run, closed in runs if not closed]
    if loose:
        ring = loose.pop(0)
        while loose:   # on to the run that starts nearest
            k = min(range(len(loose)), key=lambda i: float(np.linalg.norm(points[loose[i][0]] - points[ring[-1]])))
            ring = ring + loose.pop(k)
        rings.append(ring)
    ends = topo.indices[topo.next_corner]
    taken = {(int(a), int(b)) for a, b in zip(topo.indices, ends)}
    faces = []
    joins = None
    if len(rings) == 2 and not any(not closed for _run, closed in runs):
        piece = _piece_of_point(topo)
        if piece[rings[0][0]] != piece[rings[1][0]]:
            if len(rings[0]) != len(rings[1]):
                raise SelectionError(f"the two borders have {len(rings[0])} and {len(rings[1])} points: "
                                     "loop cut the one with fewer until they match")
            joins = _between(rings[0], rings[1], points)
    for ring in rings:
        if len(ring) < 3:
            raise SelectionError("one edge is not enough to fill: pick two, or three points or more")
        if len(set(ring)) != len(ring):
            raise SelectionError("the pick touches itself: fill it in parts")
        if joins is not None:
            faces = joins
            break
        made = _ladder(ring, points, taken)
        if made is None:
            raise SelectionError("no way across without doubling an edge: fill it in parts")
        for face in made:
            for side in zip(face, face[1:] + face[:1]):
                if side in taken:
                    raise SelectionError("a face there would lie on one that is there already")
                taken.add(side)
        faces += made
    source = np.array([like[p] for f in faces for p in f], dtype=np.int64)
    counts = np.array([len(f) for f in faces], dtype=np.int64)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n_old = topo.n_faces
    return Edit(
        counts=np.concatenate([topo.counts, counts]),
        indices=np.concatenate([topo.indices, np.array([p for f in faces for p in f], dtype=np.int64)]),
        points=points,
        point_map=Map.take(np.arange(topo.n_points)),
        corner_map=Map.take(np.concatenate([np.arange(topo.n_corners), source])),
        face_src=np.concatenate([np.arange(n_old), topo.corner_face[source[first]]]),
        born=np.concatenate([np.zeros(n_old, dtype=bool), np.ones(len(faces), dtype=bool)]),
        groups={"filled": Group(FACE, n_old + np.arange(len(faces)))},
    )


def drop_unused_points(edit):
    """The edit without points no face uses, renumbered in order."""
    used = np.zeros(len(edit.points), dtype=bool)
    used[edit.indices] = True
    if used.all():
        return edit
    keep = np.flatnonzero(used)
    new_id = np.full(len(edit.points), -1, dtype=np.int64)
    new_id[keep] = np.arange(len(keep))
    place = edit.place or edit.point_map.apply
    groups = {
        name: Group(g.element, new_id[g.indices] if g.element == POINT else
                    (new_id[np.asarray(g.indices).reshape(-1, 2)] if g.element == EDGE else g.indices), g.family)
        for name, g in edit.groups.items()
    }
    return Edit(
        counts=edit.counts,
        indices=new_id[edit.indices],
        points=edit.points[keep],
        point_map=edit.point_map.select(keep),
        corner_map=edit.corner_map,
        face_src=edit.face_src,
        groups=groups,
        place=lambda pts: place(pts)[keep],
        keeps_normals=edit.keeps_normals,
        holes=edit.holes,
        born=edit.born,
    )


def extrude_faces(topo, points, mask, distance=0.0, inset=0.0, divisions=1, individual=False,
                  top_name="extruded", side_name="extrude_sides", scale=1.0, follow_rows=False, report=None,
                  direction=None, move=None):
    """Extrude the faces in `mask` along their normals, with an inset, as one region or each alone.

    The picked faces move out by `distance` (negative goes in) and their border shrinks inward
    by `inset`; side walls join them to where they were, `divisions` rows high. In a region,
    faces that share an edge stay joined; with `individual` each face goes its own way.
    `scale` then sizes each moved region about its own middle, and the rows up the walls
    follow in a straight line, so the walls taper evenly.

    With `follow_rows`, a region's walls get a row at every height (along the region's normal)
    where the rest of its mesh has a row of points round it (see _rows_round): a lining
    extruded down inside planking gets a row at each of the planking's rows, so a bend later
    bends both alike. `divisions` then splits each gap between those rows. A mesh with no rows between the
    two ends gives the even walls.

    Args:
        direction: A vector to move the top along instead of the faces' normals (an extrude
            along X, Y or Z, as Blender's E then X): every top point moves `distance` along it.
        move: A function given the top points (after distance, inset and scale) that returns
            where they go: a free transform of the extruded part, as Blender's E then G, R, S.
            With one, the walls are made even when the function leaves the top where it was.
        report: An optional dict, filled with "rows" (the rows each region's walls got, when
            following rows) and "uneven" (regions whose mesh had too many different heights to
            be rows, spaced evenly instead).

    Returns:
        An Edit, with groups `top_name` (the moved faces) and `side_name` (the walls). When
        nothing moves (no distance, no inset, scale 1) the mesh is left as it was, with the
        picked faces as `top_name` and no walls: walls of no height are faces of no area, and
        their edges of no length shrank a Bevel after them to nothing.
    """
    mask = np.asarray(mask, dtype=bool)
    divisions = max(int(divisions), 1)
    faces = np.flatnonzero(mask)
    if not distance and not inset and scale == 1.0 and move is None:
        return Edit(
            counts=topo.counts, indices=topo.indices, points=np.asarray(points, dtype=np.float64),
            point_map=Map.take(np.arange(topo.n_points)), corner_map=Map.take(np.arange(topo.n_corners)),
            face_src=np.arange(topo.n_faces), keeps_normals=True,
            groups={top_name: Group(FACE, faces), side_name: Group(FACE, np.zeros(0, dtype=np.int64))},
        )
    corners = np.flatnonzero(mask[topo.corner_face])
    n_old = topo.n_points

    # One top point per point and fan of picked faces round it: shared by faces that share an
    # edge, one per face when individual. Where a region touches itself at a point, each side
    # gets its own: with one between them, both sides' walls ended on one edge, four faces on it.
    fan = topo.corner_face[corners] if individual else _fans(topo, mask, corners)
    keys = topo.indices[corners] * (topo.n_corners + 1) + fan
    unique_keys, top_of = np.unique(keys, return_inverse=True)
    top_src = unique_keys // (topo.n_corners + 1)
    n_top = len(unique_keys)
    top_of_corner = np.full(topo.n_corners, -1, dtype=np.int64)
    top_of_corner[corners] = top_of

    # Border half-edges: those whose face across is not picked (or, alone, every one).
    twin = topo.twin[corners]
    if individual:
        border = corners
    else:
        across = np.where(twin >= 0, topo.corner_face[np.maximum(twin, 0)], -1)
        border = corners[(twin < 0) | ~mask[np.maximum(across, 0)] | (across < 0)]
    nxt = topo.next_corner[border]
    a_top, b_top = top_of_corner[border], top_of_corner[nxt]
    a_old, b_old = topo.indices[border], topo.indices[nxt]

    # Where the rows up the walls sit, as fractions of the way up: evenly, or (following rows)
    # one list per region, so the walls of each region can have their own number of rows.
    region_of_top = _regions(n_top, top_of, topo.corner_face[corners]) if scale != 1.0 or follow_rows else None
    fractions = None
    if follow_rows and len(border):
        fractions = _row_fractions(topo, points, mask, corners, top_of, region_of_top, distance, divisions, report)
    if fractions is None:
        levels = [np.arange(1, divisions) / divisions]
        level_of_top = np.zeros(n_top, dtype=np.int64)
    else:
        levels = fractions
        level_of_top = region_of_top
    rows_of_top = np.array([len(f) + 1 for f in levels])[level_of_top]
    most = int(rows_of_top.max()) if n_top else 1

    # Rows of points between the old border and the top, one per border top point.
    border_tops = np.unique(np.concatenate([a_top, b_top])) if len(border) else np.zeros(0, dtype=np.int64)
    mid_of = np.full((n_top, most + 1), -1, dtype=np.int64)
    mid_of[border_tops, rows_of_top[border_tops]] = n_old + border_tops
    mid_of[border_tops, 0] = top_src[border_tops]
    next_id = n_old + n_top
    mids = []
    for j in range(1, most):
        ids = border_tops[rows_of_top[border_tops] > j]
        mid_of[ids, j] = next_id + np.arange(len(ids))
        mids.append((ids, np.array([levels[k][j - 1] for k in level_of_top[ids]], dtype=np.float64)))
        next_id += len(ids)

    # Faces: everything not picked, the picked ones moved to the top, and the walls.
    keep = np.flatnonzero(~mask)
    counts = [topo.counts[keep], topo.counts[faces]]
    indices = [topo.indices[np.flatnonzero(~mask[topo.corner_face])], n_old + top_of_corner[corners]]
    corner_src = [np.flatnonzero(~mask[topo.corner_face]), corners]
    face_src = [keep, faces]
    n_walls = 0
    for j in range(most):
        up = rows_of_top[a_top] > j  # this border edge's wall has a row here
        e, f = border[up], nxt[up]
        a0, b0 = mid_of[a_top[up], j], mid_of[b_top[up], j]
        a1, b1 = mid_of[a_top[up], j + 1], mid_of[b_top[up], j + 1]
        quads = np.stack([a0, b0, b1, a1], axis=1)
        counts.append(np.full(len(e), 4))
        indices.append(quads.reshape(-1))
        corner_src.append(np.stack([e, f, f, e], axis=1).reshape(-1))
        face_src.append(topo.corner_face[e])
        n_walls += len(e)
    n_kept, n_picked = len(keep), len(faces)

    point_src = np.concatenate([np.arange(n_old), top_src] + [top_src[ids] for ids, _t in mids])

    def place(pts):
        pts = np.asarray(pts, dtype=np.float64)
        face_n = topo.face_normals(pts)
        corner_n = face_n[topo.corner_face[corners]]
        # Push each top point so every face round it moves `distance` along its own normal.
        avg = sum_by(top_of, corner_n, n_top) / np.maximum(np.bincount(top_of, minlength=n_top), 1)[:, None]
        if direction is not None:
            top = pts[top_src] + np.asarray(direction, dtype=np.float64)[None, :] * distance
        else:
            sq = np.maximum(np.einsum("ij,ij->i", avg, avg), 0.1)
            top = pts[top_src] + avg / sq[:, None] * distance
        if inset and len(border):
            edge = pts[b_old] - pts[a_old]
            inward = unit(np.cross(face_n[topo.corner_face[border]], edge))
            ids = np.concatenate([a_top, b_top])
            push = sum_by(ids, np.concatenate([inward, inward]), n_top)
            hits = np.bincount(ids, minlength=n_top)[:, None]
            m = push / np.maximum(hits, 1)
            sq = np.maximum(np.einsum("ij,ij->i", m, m), 0.1)
            top = top + np.where(hits > 0, m / sq[:, None] * inset, 0.0)
        if scale != 1.0:
            n_regions = int(region_of_top.max()) + 1
            middle = sum_by(region_of_top, top, n_regions) / np.bincount(region_of_top, minlength=n_regions)[:, None]
            top = middle[region_of_top] + (top - middle[region_of_top]) * scale
        if move is not None:
            top = np.asarray(move(top), dtype=np.float64)
        out = [pts, top]
        for ids, t in mids:
            out.append(pts[top_src[ids]] * (1.0 - t[:, None]) + top[ids] * t[:, None])
        return np.concatenate(out)

    counts = np.concatenate(counts)
    wall_ids = n_kept + n_picked + np.arange(n_walls)
    born = np.zeros(len(counts), dtype=bool)
    born[wall_ids] = True
    edit = Edit(
        counts=counts,
        indices=np.concatenate(indices),
        points=place(points),
        point_map=Map.take(point_src),
        corner_map=Map.take(np.concatenate(corner_src)),
        face_src=np.concatenate(face_src),
        groups={top_name: Group(FACE, n_kept + np.arange(n_picked)), side_name: Group(FACE, wall_ids)},
        place=place,
        born=born,
    )
    return drop_unused_points(edit)


def extrude_edges(topo, points, mask, distance=0.0, direction=None, scale=1.0, move=None,
                  top_name="extruded", side_name="extrude_sides"):
    """Extrude the edges in `mask`: each gets a copy, moved, and a quad joining the two.

    As Blender's E on edges: on a border edge the new quad carries the surface on (a strip
    grown off a plane's side); edges that share a point share its copy, so a chain of edges
    makes one strip. The copies move `distance` along `direction`, or along the point normals
    when there is none, then `scale` sizes them about their middle, then `move` (a function
    of the copied points) places them freely.

    Each quad faces the way the face it grows from does: it runs against that face's half-edge,
    as a neighbour across the edge would. Its UVs and look come from that face.

    Returns:
        An Edit, with groups `top_name` (the copied edges, an edge group) and `side_name`
        (the new quads).
    """
    mask = np.asarray(mask, dtype=bool)
    edge_ids = np.flatnonzero(mask)
    n_old = topo.n_points
    # One half-edge on each picked edge, for which way round its quad goes (the first found).
    corner_of_edge = np.full(len(topo.edges), -1, dtype=np.int64)
    corner_of_edge[topo.corner_edge[::-1]] = np.arange(topo.n_corners)[::-1]
    corners = corner_of_edge[edge_ids]
    nxt = topo.next_corner[corners]
    a_old, b_old = topo.indices[corners], topo.indices[nxt]
    src = np.unique(np.concatenate([a_old, b_old]))
    copy_of = np.full(n_old, -1, dtype=np.int64)
    copy_of[src] = n_old + np.arange(len(src))
    # b -> a -> a' -> b': against the face's a -> b, as the face across would run.
    quads = np.stack([b_old, a_old, copy_of[a_old], copy_of[b_old]], axis=1)
    corner_src = np.stack([nxt, corners, corners, nxt], axis=1).reshape(-1)

    def place(pts):
        pts = np.asarray(pts, dtype=np.float64)
        if direction is not None:
            along = np.broadcast_to(np.asarray(direction, dtype=np.float64), (len(src), 3))
        else:
            along = topo.point_normals(pts)[src]
        top = pts[src] + along * distance
        if scale != 1.0 and len(top):
            middle = top.mean(axis=0)
            top = middle + (top - middle) * scale
        if move is not None:
            top = np.asarray(move(top), dtype=np.float64)
        return np.concatenate([pts, top])

    n_new = len(edge_ids)
    counts = np.concatenate([topo.counts, np.full(n_new, 4)])
    born = np.zeros(len(counts), dtype=bool)
    born[topo.n_faces:] = True
    new_edges = np.stack([copy_of[a_old], copy_of[b_old]], axis=1)
    return Edit(
        counts=counts,
        indices=np.concatenate([topo.indices, quads.reshape(-1)]),
        points=place(points),
        point_map=Map.take(np.concatenate([np.arange(n_old), src])),
        corner_map=Map.take(np.concatenate([np.arange(topo.n_corners), corner_src])),
        face_src=np.concatenate([np.arange(topo.n_faces), topo.corner_face[corners]]),
        groups={top_name: Group(EDGE, new_edges), side_name: Group(FACE, topo.n_faces + np.arange(n_new))},
        place=place,
        born=born,
    )


#: Following rows stops at this many rows between a region's two ends (a dense, finely curved
#: mesh can still have rings everywhere): its walls go evenly instead.
MAX_ROWS = 256
#: Rows closer than this to either end, as a fraction of the extrude's distance, are left out
#: (they would make a sliver).
ROW_TOLERANCE = 1e-3
#: Points within this of one height, as a fraction of the distance (or float noise at the size
#: of the coordinates, if more), are one row. A row from a Loop Cut on a flat box is flat to the
#: last digit; merging any wider lumps a dense curved mesh's points into rows that aren't there.
ROW_FLAT = 1e-5
#: A row is a loop of points at one height round the region: fewer than this many (points in
#: one place counted once) is a curved mesh's points, one height each or a mirrored pair.
MIN_ROW_POINTS = 3
#: ... and seen from the region's middle, no gap between a row's points wider than this (radians):
#: a loop round the region, or rows on two opposite sides, not a ring round some other face.
ROW_GAP = np.radians(190.0)
#: Regions times points past which following rows would take too long (Each Face on a big mesh).
_ROW_WORK = 5e7


def _row_fractions(topo, points, mask, corners, top_of, region_of_top, distance, divisions, report=None):
    """Per region, the fractions of the way up where its walls get a row (0 and 1 left out).

    A row at each height, measured along the region's normal from its faces, where the rest of
    its piece of mesh has a row round it between the two ends (_rows_round); each gap then
    split into `divisions`. None when there is nothing to measure (no distance) or too much.
    """
    report = {} if report is None else report
    points = np.asarray(points, dtype=np.float64)
    n_regions = int(region_of_top.max()) + 1
    if abs(distance) < 1e-12 or n_regions * len(points) > _ROW_WORK:
        report["skipped"] = abs(distance) >= 1e-12
        return None
    region_of_corner = region_of_top[top_of]
    picked = topo.corner_face[corners]
    area = topo.face_normals(points, normalise=False)
    face_region = np.full(topo.n_faces, -1, dtype=np.int64)
    face_region[picked] = region_of_corner
    faces = np.flatnonzero(mask)
    normals = sum_by(face_region[faces], area[faces], n_regions)
    lengths = np.linalg.norm(normals, axis=1)
    piece = _regions(topo.n_points, topo.indices, topo.corner_face)
    # Points in one place (a UV seam, a pole made of one point per column) count once.
    spots, spot_of = np.unique(np.round(points, 7), axis=0, return_inverse=True)
    spot_of = spot_of.reshape(-1)
    size = float(np.abs(spots).max()) if len(spots) else 1.0
    own = np.zeros(topo.n_points, dtype=bool)
    even = np.arange(1, divisions) / divisions
    out, rows, uneven = [], [], 0
    order = np.argsort(region_of_corner, kind="stable")
    starts = np.searchsorted(region_of_corner[order], np.arange(n_regions + 1))
    for r in range(n_regions):
        src = np.unique(topo.indices[corners[order[starts[r]:starts[r + 1]]]])
        if lengths[r] < 1e-12 or not len(src):
            out.append(even)
            rows.append(len(even) + 1)
            continue
        n = normals[r] / lengths[r]
        own[src] = True
        others = np.flatnonzero((piece == piece[src[0]]) & ~own)
        own[src] = False
        s = _rows_round(spots[np.unique(spot_of[others])], points[src].mean(axis=0), n, distance, size)
        if len(s) > MAX_ROWS:
            uneven += 1
            out.append(even)
            rows.append(len(even) + 1)
            continue
        bounds = np.concatenate([[0.0], s, [1.0]])
        steps = np.arange(divisions) / divisions
        levels = (bounds[:-1, None] + np.diff(bounds)[:, None] * steps[None, :]).reshape(-1)[1:]
        out.append(levels)
        rows.append(len(levels) + 1)
    report["rows"] = rows
    report["uneven"] = uneven
    return out


def _rows_round(spots, centre, normal, distance, size):
    """The heights (fractions of `distance` along `normal` from `centre`) of the rows round an axis.

    A row is MIN_ROW_POINTS or more of `spots` (points, each place once) at one height that go
    round the axis through `centre`: seen from it, no gap between them wider than ROW_GAP. A
    loop of the mesh round a hollow is a row; a ring round some other face, off to one side, or
    a curved mesh's points one or two to a height, are not. `size` is the largest coordinate,
    for the float noise a flat row may have.
    """
    rel = spots - centre
    h = (rel @ normal) / distance
    inside = (h > ROW_TOLERANCE) & (h < 1.0 - ROW_TOLERANCE)
    h, rel = h[inside], rel[inside]
    if not len(h):
        return h
    flat = max(ROW_FLAT, 1e-6 * size / abs(distance))
    order = np.argsort(h)
    h, rel = h[order], rel[order]
    run = np.concatenate([[0], np.cumsum(np.diff(h) > flat)])
    n_runs = int(run[-1]) + 1
    size = np.bincount(run, minlength=n_runs)
    side = unit(np.cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)))
    angle = np.arctan2(rel @ np.cross(normal, side), rel @ side)
    by = np.lexsort((angle, run))
    angle, run_sorted = angle[by], run[by]
    first = np.searchsorted(run_sorted, np.arange(n_runs))
    last = np.append(first[1:], len(angle)) - 1
    step = np.diff(angle)
    same = np.diff(run_sorted) == 0
    widest = np.zeros(n_runs)
    np.maximum.at(widest, run_sorted[:-1][same], step[same])
    widest = np.maximum(widest, angle[first] + 2.0 * np.pi - angle[last])  # round past the start
    rows = (size >= MIN_ROW_POINTS) & (widest <= ROW_GAP)
    height = np.bincount(run, weights=h, minlength=n_runs) / np.maximum(size, 1)
    return height[rows]


def _fans(topo, mask, corners):
    """For each picked corner, a fan number: the lowest corner of the picked faces round its point
    that it reaches across edges whose faces are both picked. One fan per point, except where
    the picked faces touch each other at the point only."""
    label = np.arange(topo.n_corners)
    picked = mask[topo.corner_face]
    across = topo.twin[corners]  # the half-edge back along this corner's outgoing edge
    same_point = np.where(across >= 0, topo.next_corner[np.maximum(across, 0)], -1)
    joined = (across >= 0) & picked[np.maximum(same_point, 0)]
    a, b = corners[joined], same_point[joined]
    while True:
        low = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if np.array_equal(new, label):
            return label[corners]
        label = new


def _regions(n_items, item_of_corner, face_of_corner):
    """A region number (0, 1, ...) for each item, joining items that share a face, and faces that share an item."""
    label = np.arange(n_items)
    _faces, face_of = np.unique(face_of_corner, return_inverse=True)
    while True:
        face_min = np.full(len(_faces), n_items)
        np.minimum.at(face_min, face_of, label[item_of_corner])
        new = label.copy()
        np.minimum.at(new, item_of_corner, face_min[face_of])
        new = new[new]  # follow the chain, so a long strip settles in a few rounds
        if np.array_equal(new, label):
            break
        label = new
    return np.unique(label, return_inverse=True)[1]


class EdgeCuts:
    """New points cut into edges, and polygons rebuilt around them.

    `add(edge, t)` puts a point on an edge at `t` from its low point (edges[e, 0]) to its high
    one. `loop(face)` walks a face with its new points in order, as entries
    `(point, corner_a, corner_b, t)`: the point, and its face-corner values as a blend of two
    old corners. `edit(...)` turns new polygons made of those entries into an Edit; every face
    not given a new shape keeps its own, with any new points on its edges, so a cut never
    leaves a crack against a face it didn't split.
    """

    def __init__(self, topo, points):
        self.topo = topo
        self.points = np.asarray(points, dtype=np.float64)
        self.by_edge = {}  # edge id -> [(t, point id)]
        self.src = []  # (a, b, t) per new point
        self._key = {}

    def add(self, edge, t):
        """The id of a new point on `edge` at `t` from its low point (shared if already cut there)."""
        t = float(t)
        key = (int(edge), round(t, 9))
        if key in self._key:
            return self._key[key]
        pid = self.topo.n_points + len(self.src)
        a, b = self.topo.edges[edge]
        self.src.append((int(a), int(b), t))
        self.by_edge.setdefault(int(edge), []).append((t, pid))
        self._key[key] = pid
        return pid

    def loop(self, face):
        topo = self.topo
        out = []
        for c in topo.face_corners(face):
            a = int(topo.indices[c])
            nxt = int(topo.next_corner[c])
            out.append((a, int(c), int(c), 0.0))
            cuts = self.by_edge.get(int(topo.corner_edge[c]))
            if not cuts:
                continue
            forward = a == topo.edges[topo.corner_edge[c], 0]
            along = sorted(((t if forward else 1.0 - t), pid) for t, pid in cuts)
            out.extend((pid, int(c), nxt, t) for t, pid in along)
        return out

    def new_point_positions(self, pts):
        if not self.src:
            return np.zeros((0, 3))
        a, b, t = (np.array(x) for x in zip(*self.src))
        return pts[a] * (1.0 - t)[:, None] + pts[b] * t[:, None]

    def edit(self, shaped, groups=None, born_faces=()):
        """An Edit with the faces in `shaped` ({face: [loop entry lists]}) replaced by those polygons.

        Faces keep their order; a split face's pieces follow each other where it was. Only the
        faces a cut touches are walked in Python; the rest are copied as arrays.
        """
        topo = self.topo
        cut = np.zeros(len(topo.edges), dtype=bool)
        cut[list(self.by_edge)] = True
        touched_mask = np.zeros(topo.n_faces, dtype=bool)
        touched_mask[topo.corner_face[cut[topo.corner_edge]]] = True
        touched_mask[list(shaped)] = True
        still = np.flatnonzero(~touched_mask)
        still_corners = np.flatnonzero(~touched_mask[topo.corner_face])

        # Untouched faces as blocks of arrays, touched ones as Python lists; then put them in order.
        keys = [still * 2]  # (face, piece) packed so a stable sort keeps pieces together
        counts = [topo.counts[still]]
        indices = [topo.indices[still_corners]]
        ca, cb, ct = [still_corners], [still_corners], [np.zeros(len(still_corners))]
        face_src = [still]
        born = [np.zeros(len(still), dtype=bool)]
        for f in np.flatnonzero(touched_mask).tolist():
            polys = shaped.get(f) or [self.loop(f)]
            for k, poly in enumerate(polys):
                keys.append(np.array([f * 2 + min(k, 1)]))
                counts.append(np.array([len(poly)]))
                indices.append(np.array([e[0] for e in poly]))
                ca.append(np.array([e[1] for e in poly]))
                cb.append(np.array([e[2] for e in poly]))
                ct.append(np.array([e[3] for e in poly], dtype=np.float64))
                face_src.append(np.array([f]))
                born.append(np.array([k > 0 and f in born_faces]))
        keys = np.concatenate(keys)
        counts = np.concatenate(counts).astype(np.int64)
        order = np.argsort(keys, kind="stable")
        starts = np.zeros(len(counts), dtype=np.int64)
        starts[1:] = np.cumsum(counts)[:-1]
        out_counts = counts[order]
        out_starts = np.zeros(len(order), dtype=np.int64)
        out_starts[1:] = np.cumsum(out_counts)[:-1]
        gather = np.repeat(starts[order] - out_starts, out_counts) + np.arange(int(out_counts.sum()))
        indices = np.concatenate(indices).astype(np.int64)[gather]
        ca, cb, ct = (np.concatenate(x)[gather] for x in (ca, cb, ct))

        n_new = len(self.src)
        if n_new:
            a, b, t = (np.array(x) for x in zip(*self.src))
            point_map = Map.stack([Map.take(np.arange(topo.n_points)), Map.lerp(a, b, t)])
        else:
            point_map = Map.take(np.arange(topo.n_points))

        def place(pts):
            pts = np.asarray(pts, dtype=np.float64)
            return np.concatenate([pts, self.new_point_positions(pts)])

        return Edit(
            counts=counts[order],
            indices=indices,
            points=place(self.points),
            point_map=point_map,
            corner_map=Map.lerp(ca.astype(np.int64), cb.astype(np.int64), ct.astype(np.float64)),
            face_src=np.concatenate(face_src)[order].astype(np.int64),
            groups=groups or {},
            place=place,
            keeps_normals=True,
            born=np.concatenate(born)[order],
        )


def chain(first, second):
    """One Edit doing `first` and then `second` (made on `first`'s result)."""
    place1 = first.place or first.point_map.apply
    place2 = second.place or second.point_map.apply
    born1 = first.born if first.born is not None else np.zeros(len(first.counts), dtype=bool)
    born2 = second.born if second.born is not None else np.zeros(len(second.counts), dtype=bool)
    return Edit(
        counts=second.counts,
        indices=second.indices,
        points=second.points,
        point_map=first.point_map.then(second.point_map),
        corner_map=first.corner_map.then(second.corner_map),
        face_src=first.face_src[second.face_src],
        groups=second.groups,  # numbered on the final mesh; first's would need carrying
        place=lambda pts: place2(place1(pts)),
        keeps_normals=first.keeps_normals and second.keeps_normals,
        born=born2 | born1[second.face_src],
        creases=second.creases,  # on the final mesh, as the groups
    )


def split_loop(loop, i, j):
    """A polygon loop cut in two between entries i and j (i < j), both pieces keeping its winding."""
    return [loop[i : j + 1], loop[j:] + loop[: i + 1]]


# ---------------------------------------------------------------------------
# picking: world points from the viewport onto the mesh
# ---------------------------------------------------------------------------


def world_to_local(prim, points):
    """World-space points into the prim's own space (at the default time)."""
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=np.float64)
    inverse = np.linalg.inv(matrix)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts @ inverse[:3, :3] + inverse[3, :3]


def fan_triangles(topo):
    """(triangles (m, 3) point ids, face of each triangle) by fanning each polygon."""
    tris, _corners, face_of_tri = fan_triangulate(topo.counts, topo.indices)
    return np.asarray(tris, dtype=np.int64), np.asarray(face_of_tri, dtype=np.int64)


def closest_on_triangles(points, tris, query):
    """For each query point: (triangle id, barycentric (3,), distance) of the closest triangle point."""
    a = points[tris[:, 0]]
    b = points[tris[:, 1]]
    c = points[tris[:, 2]]
    out_tri = np.zeros(len(query), dtype=np.int64)
    out_bary = np.zeros((len(query), 3))
    out_dist = np.zeros(len(query))
    for i, q in enumerate(np.asarray(query, dtype=np.float64).reshape(-1, 3)):
        bary = _closest_bary(a, b, c, q)
        p = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
        d = np.linalg.norm(p - q, axis=1)
        k = int(np.argmin(d))
        out_tri[i], out_bary[i], out_dist[i] = k, bary[k], d[k]
    return out_tri, out_bary, out_dist


def _closest_bary(a, b, c, p):
    """Barycentric coordinates of the closest point on each triangle to p (Ericson's method)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(np.abs(denom) > 1e-30, vb / denom, 0.0)
        w = np.where(np.abs(denom) > 1e-30, vc / denom, 0.0)
        out = np.stack([1 - v - w, v, w], axis=1)
        # Edge and vertex regions.
        t_ab = np.clip(d1 / np.where(d1 - d3 != 0, d1 - d3, 1), 0, 1)
        t_ac = np.clip(d2 / np.where(d2 - d6 != 0, d2 - d6, 1), 0, 1)
        t_bc = np.clip((d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1), 0, 1)
    regions = [
        ((d1 <= 0) & (d2 <= 0), [1, 0, 0], None),
        ((d3 >= 0) & (d4 <= d3), [0, 1, 0], None),
        ((d6 >= 0) & (d5 <= d6), [0, 0, 1], None),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), None, ("ab", t_ab)),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), None, ("ac", t_ac)),
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), None, ("bc", t_bc)),
    ]
    done = np.zeros(len(a), dtype=bool)
    for mask, corner, edge in regions:
        m = mask & ~done
        if corner is not None:
            out[m] = corner
        else:
            which, t = edge
            if which == "ab":
                out[m] = np.stack([1 - t[m], t[m], np.zeros(m.sum())], axis=1)
            elif which == "ac":
                out[m] = np.stack([1 - t[m], np.zeros(m.sum()), t[m]], axis=1)
            else:
                out[m] = np.stack([np.zeros(m.sum()), 1 - t[m], t[m]], axis=1)
        done |= m
    return out


def surface_to_rest(mesh, world_points, drawn=None):
    """Where world-space hits on the mesh land on it at rest, in its own space.

    Found on the mesh as drawn (default: its points), then carried to the same spot on the
    same triangle at rest, so a pick made on any frame means the same place.
    """
    local = world_to_local(mesh.prim, world_points)
    tris, _face_of_tri = fan_triangles(mesh.topo)
    if not len(tris):
        return local
    tri, bary, _dist = closest_on_triangles(mesh.points if drawn is None else drawn, tris, local)
    return np.einsum("ij,ijk->ik", bary, mesh.rest[tris[tri]])


def picked_faces(mesh, world_points, points=None):
    """The face under each world-space point (the closest face to it), at `points` (default: the mesh's)."""
    local = world_to_local(mesh.prim, world_points)
    tris, face_of_tri = fan_triangles(mesh.topo)
    if not len(tris):
        return np.zeros(0, dtype=np.int64)
    tri, _bary, _dist = closest_on_triangles(mesh.points if points is None else points, tris, local)
    return face_of_tri[tri]


# ---------------------------------------------------------------------------
# highlight: show a group on the mesh while it is picked
# ---------------------------------------------------------------------------

HIGHLIGHT_COLOUR = (1.0, 0.42, 0.0)
#: customData on a displayColor that only shows a pick. The next chunk that rewrites the mesh
#: puts the colour from before it back, so the orange lasts until the group is used.
HIGHLIGHT_KEY = "modellingHighlight"
_GREY = (0.5, 0.5, 0.5)


def _is_highlight(attr):
    return bool(attr and attr.HasAuthoredValue() and attr.GetCustomDataByKey(HIGHLIGHT_KEY))


def colour_before_highlight(prim):
    """(values, interpolation) of the mesh's displayColor under any pick highlight, or None."""
    attr = UsdGeom.Gprim(prim).GetDisplayColorAttr()
    if not _is_highlight(attr):
        return None
    for spec in attr.GetPropertyStack(Usd.TimeCode.Default()):
        if spec.customData.get(HIGHLIGHT_KEY):
            continue
        if isinstance(spec.default, Sdf.ValueBlock):
            break  # blocked below: there was no colour
        if spec.default is not None:
            interpolation = spec.GetInfo("interpolation") if spec.HasInfo("interpolation") else UsdGeom.Tokens.constant
            return np.asarray(spec.default, dtype=np.float64).reshape(-1, 3), interpolation
    return np.zeros((0, 3)), UsdGeom.Tokens.constant


def _restore_colour(src_prim, prim, mesh_maps=None):
    """Undo a pick highlight on the mesh: the colour from before it, carried through an edit's maps."""
    before = colour_before_highlight(src_prim)
    if before is None:
        return
    attr = UsdGeom.Gprim(prim).GetDisplayColorAttr()
    values, interpolation = before
    if not len(values):
        attr.Block()
        return
    if mesh_maps is not None and interpolation in mesh_maps:
        values = mesh_maps[interpolation].apply(values)
    attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(values, dtype=np.float32)))
    attr.SetMetadata("interpolation", interpolation)
    attr.SetCustomDataByKey(HIGHLIGHT_KEY, False)


def clear_highlight(stage, mesh):
    """Put back the colour under a pick highlight, for a chunk that leaves the topology alone."""
    _restore_colour(mesh.prim, stage.OverridePrim(mesh.path))


def _base_colours(mesh, element):
    """The mesh's own colour, one per face (or per point), under any highlight."""
    topo = mesh.topo
    before = colour_before_highlight(mesh.prim)
    if before is None:
        primvar = UsdGeom.Gprim(mesh.prim).GetDisplayColorPrimvar()
        value = primvar.ComputeFlattened() if primvar and primvar.HasValue() else None
        before = (np.asarray(value if value is not None else [], dtype=np.float64).reshape(-1, 3),
                  primvar.GetInterpolation() if primvar else UsdGeom.Tokens.constant)
    values, interpolation = before
    n = topo.n_faces if element == FACE else topo.n_points
    if not len(values):
        return np.tile(_GREY, (n, 1))
    by = {UsdGeom.Tokens.uniform: topo.n_faces, UsdGeom.Tokens.vertex: topo.n_points,
          UsdGeom.Tokens.varying: topo.n_points, UsdGeom.Tokens.faceVarying: topo.n_corners}
    if interpolation == UsdGeom.Tokens.constant or len(values) != by.get(interpolation, -1):
        return np.tile(values[0], (n, 1))
    if interpolation == UsdGeom.Tokens.uniform:
        per_corner = values[topo.corner_face]
    elif interpolation == UsdGeom.Tokens.faceVarying:
        per_corner = values
    else:
        per_corner = values[topo.indices]
    index = topo.corner_face if element == FACE else topo.indices
    counts = np.maximum(np.bincount(index, minlength=n), 1)[:, None]
    return sum_by(index, per_corner, n) / counts


def author_highlight(stage, mesh, mask, element, colour=HIGHLIGHT_COLOUR):
    """Colour the picked faces (or points, or edges' points) on the mesh itself.

    Written as displayColor, marked as a highlight: the next modelling chunk that rewrites the
    mesh puts the colour from before it back. So the pick shows right after it is made, moves
    with the mesh, and is gone once a chunk below has used it.
    """
    mask = np.asarray(mask, dtype=bool)
    on_faces = element == FACE
    if element == EDGE:
        mask = convert(mesh.topo, mask, EDGE, POINT)
    colours = _base_colours(mesh, FACE if on_faces else POINT)
    colours[mask] = colour
    attr = UsdGeom.Gprim(stage.OverridePrim(mesh.path)).CreateDisplayColorAttr()
    attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colours, dtype=np.float32)))
    attr.SetMetadata("interpolation", UsdGeom.Tokens.uniform if on_faces else UsdGeom.Tokens.vertex)
    attr.SetCustomDataByKey(HIGHLIGHT_KEY, True)
