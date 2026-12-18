"""2D outlines for Profile Solid, Sweep and Revolve: plain corner lists, or shapes in a small language.

Not a chunk (no main): the shape library those chunks read their Outline text with. Text that
is only numbers is a corner list as before ('0 0, 1 0, 1 1'). Anything else is an expression
of shapes, joined with + (union), - (cut) and & (overlap):

    rect(0.4, 0.3, r=0.02)                    a rounded rectangle, centred
    circle(0.05)  ellipse(0.06, 0.04)         n= sets the sides (default 48)
    slot(0.1, 0.03)                           a stadium: length overall, width
    ngon(6, 0.02)                             a regular polygon, radius to its corners
    star(5, 0.05, 0.02)                       points, outer and inner radius
    gear(24, 0.002)                           teeth and module (pitch diameter = teeth x module)
    flutes(0.2, 20, 0.012)                    a circle with that many round flutes cut in
    sector(0.1, 0.2, 0, 60)                   an annular sector: inner, outer radius, from, to degrees
    arch(0.9, 2.1)                            a doorway: width, height to the crown, round top
    airfoil(0.3, 0.12)                        a symmetric NACA wing section: chord, thickness ratio
    points("0 0, 1 0, 0.5 1")                 a corner list
    spline("0 0, 1 0, 1 1, 0 1", n=8)         a smooth closed curve through the points
    offset(shape, 0.005)                      grown (or shrunk, negative) all round, corners rounded
    move(shape, dx, dy)  rotate(shape, deg)  scale(shape, s)  scale(shape, sx, sy)  mirror(shape)

So a ring is `circle(0.05) - circle(0.04)`, a cutting board with a handle hole is
`rect(0.4, 0.28, r=0.02) - move(slot(0.08, 0.025), 0, 0.1)`, a gasket is
`offset(rect(0.6, 0.8, r=0.03), 0.01) - rect(0.6, 0.8, r=0.03)`.
"""

from __future__ import annotations

import ast
import math
import re

import numpy as np

try:
    import manifold3d as m3d
except ImportError:  # the chunks that join shapes declare it; a corner list needs none
    m3d = None

_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_ONLY_NUMBERS = re.compile(r"^[\s0-9eE+\-.,;]*$")


class ShapeError(ValueError):
    """The outline text doesn't make a shape."""


def _manifold():
    """manifold3d, which shapes, their joins and offsets are made with."""
    if m3d is None:
        raise ShapeError("shapes need manifold3d, which is not installed: pip install manifold3d")
    return m3d


def is_plain(text: str) -> bool:
    """Whether the text is only a corner list (numbers and separators)."""
    return bool(_ONLY_NUMBERS.match(text or ""))


def pairs(text: str) -> np.ndarray:
    values = [float(v) for v in _NUMBER.findall(text or "")]
    if len(values) % 2:
        raise ShapeError(f"{len(values)} numbers: the points need them in pairs (u v)")
    return np.asarray(values, dtype=np.float64).reshape(-1, 2)


# ---------------------------------------------------------------- shapes as point loops

def _arc(cx, cy, r, a0, a1, n):
    t = np.radians(np.linspace(a0, a1, n + 1))
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def rect_points(w, h, r=0.0, n=8):
    if r <= 0:
        return np.array([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)])
    r = min(r, w / 2, h / 2)
    hw, hh = w / 2 - r, h / 2 - r
    return np.vstack([_arc(hw, -hh, r, -90, 0, n), _arc(hw, hh, r, 0, 90, n),
                      _arc(-hw, hh, r, 90, 180, n), _arc(-hw, -hh, r, 180, 270, n)])


def ellipse_points(rx, ry, n=48):
    t = np.linspace(0, 2 * math.pi, int(n), endpoint=False)
    return np.stack([rx * np.cos(t), ry * np.sin(t)], axis=1)


def slot_points(length, width, n=16):
    r = width / 2
    c = max(length / 2 - r, 0.0)
    return np.vstack([_arc(c, 0, r, -90, 90, n), _arc(-c, 0, r, 90, 270, n)])


def star_points(count, r_out, r_in):
    t = np.pi / 2 + np.arange(2 * int(count)) * np.pi / count
    r = np.where(np.arange(2 * int(count)) % 2 == 0, r_out, r_in)
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)


def gear_points(teeth, module, pressure=20.0, n=6):
    """An involute spur gear's outline: addendum = module, dedendum = 1.25 module."""
    z = int(teeth)
    if z < 6:
        raise ShapeError("a gear needs 6 teeth or more")
    rp = module * z / 2
    ra, rf = rp + module, max(rp - 1.25 * module, 1e-6)
    rb = rp * math.cos(math.radians(pressure))

    def inv(a):
        return math.tan(a) - a

    def half(r):
        """Half the tooth's angular thickness at radius r (pi / 2z at the pitch circle)."""
        a_r = math.acos(min(1.0, rb / r))
        return math.pi / (2 * z) + inv(math.acos(rb / rp)) - inv(a_r)

    pts = []
    r_low = max(rb, rf)
    for k in range(z):
        centre = 2 * math.pi * k / z
        pts.append((rf, centre - math.pi / z))                    # the middle of the gap before the tooth
        if rb > rf:
            pts.append((rf, centre - half(rb)))                   # a radial foot below the base circle
        rs = [r_low + (ra - r_low) * i / n for i in range(n + 1)]
        pts += [(r, centre - half(r)) for r in rs]
        pts += [(r, centre + half(r)) for r in reversed(rs)]
        if rb > rf:
            pts.append((rf, centre + half(rb)))
    return np.asarray([(r * math.cos(a), r * math.sin(a)) for r, a in pts])


def sector_points(r0, r1, a0, a1, n=32):
    outer = _arc(0, 0, r1, a0, a1, n)
    if r0 <= 0:
        return np.vstack([[(0.0, 0.0)], outer])
    return np.vstack([outer, _arc(0, 0, r0, a1, a0, n)])


def arch_points(w, h, n=24):
    r = w / 2
    spring = max(h - r, 0.0)
    return np.vstack([[(-r, 0.0), (r, 0.0)], _arc(0, spring, r, 0, 180, n)])


def airfoil_points(chord, t, n=32):
    x = (1 - np.cos(np.linspace(0, math.pi, n + 1))) / 2
    y = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    top = np.stack([x, y], axis=1)[::-1]
    bottom = np.stack([x, -y], axis=1)[1:-1]
    return np.vstack([top, bottom]) * chord


def spline_points(pts, n=8, closed=True):
    """A centripetal Catmull-Rom curve through the points, n samples per span."""
    p = np.asarray(pts, dtype=np.float64)
    m = len(p)
    if m < 3:
        return p
    ext = np.vstack([p[-1], p, p[0], p[1]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(m if closed else m - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-12) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-12) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-12) ** 0.5
        for s in range(int(n)):
            t = t1 + (t2 - t1) * s / n
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    if not closed:
        out.append(p[-1])
    return np.asarray(out)


# ---------------------------------------------------------------- the language

class Shape:
    """A 2D region: manifold3d's CrossSection, so + - & and offset are exact."""

    def __init__(self, cs):
        self.cs = cs

    @staticmethod
    def of(points):
        mf = _manifold()
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) < 3:
            raise ShapeError("a shape needs three points or more")
        return Shape(mf.CrossSection([pts.tolist()], mf.FillRule.NonZero))

    def __add__(self, o):
        return Shape(self.cs + _shape(o).cs)

    def __sub__(self, o):
        return Shape(self.cs - _shape(o).cs)

    def __and__(self, o):
        return Shape(self.cs ^ _shape(o).cs)


def _shape(v):
    if isinstance(v, Shape):
        return v
    raise ShapeError("+, - and & join shapes, e.g. circle(0.05) - circle(0.04)")


def _offset(s, d, round=True):  # noqa: A002 - the language's keyword
    mf = _manifold()
    jt = mf.JoinType.Round if round else mf.JoinType.Miter
    return Shape(_shape(s).cs.offset(float(d), jt, 2.0, 48))


def _scale(s, sx, sy=None):
    return Shape(_shape(s).cs.scale((float(sx), float(sx if sy is None else sy))))


def _flutes(r, count, depth, n):
    """A circle with `count` round flutes `depth` deep cut round its rim (a Doric column, a knurl)."""
    shape = Shape.of(ellipse_points(r, r, max(n, 4 * count)))
    for k in range(count):
        a = 2 * math.pi * (k + 0.5) / count
        shape = shape - Shape.of(ellipse_points(depth, depth, 16) + (r * math.cos(a), r * math.sin(a)))
    return shape


_FUNCS = {
    "rect": lambda w, h, r=0.0, n=8: Shape.of(rect_points(w, h, r, int(n))),
    "circle": lambda r, n=48: Shape.of(ellipse_points(r, r, n)),
    "ellipse": lambda rx, ry, n=48: Shape.of(ellipse_points(rx, ry, n)),
    "slot": lambda length, width, n=16: Shape.of(slot_points(length, width, int(n))),
    "ngon": lambda sides, r: Shape.of(ellipse_points(r, r, int(sides))),
    "star": lambda count, r_out, r_in: Shape.of(star_points(count, r_out, r_in)),
    "gear": lambda teeth, module, pressure=20.0, n=6: Shape.of(gear_points(teeth, module, pressure, int(n))),
    "flutes": lambda r, count, depth, n=48: _flutes(r, int(count), depth, int(n)),
    "sector": lambda r0, r1, a0, a1, n=32: Shape.of(sector_points(r0, r1, a0, a1, int(n))),
    "arch": lambda w, h, n=24: Shape.of(arch_points(w, h, int(n))),
    "airfoil": lambda chord, t, n=32: Shape.of(airfoil_points(chord, t, int(n))),
    "points": lambda text: Shape.of(pairs(text)),
    "spline": lambda text, n=8: Shape.of(spline_points(pairs(text), int(n))),
    "offset": _offset,
    "move": lambda s, dx, dy: Shape(_shape(s).cs.translate((float(dx), float(dy)))),
    "rotate": lambda s, deg: Shape(_shape(s).cs.rotate(float(deg))),
    "scale": _scale,
    "mirror": lambda s: Shape(_shape(s).cs.mirror((1.0, 0.0))),
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(a, Shape) or isinstance(b, Shape):
            ops = {ast.Add: Shape.__add__, ast.Sub: Shape.__sub__, ast.BitAnd: Shape.__and__}
            if type(node.op) not in ops:
                raise ShapeError("shapes join with +, - and & only")
            return ops[type(node.op)](_shape(a), b)
        ops = {ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y, ast.Mult: lambda x, y: x * y,
               ast.Div: lambda x, y: x / y}
        if type(node.op) not in ops:
            raise ShapeError("numbers take + - * / only")
        return ops[type(node.op)](a, b)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _FUNCS.get(node.func.id)
        if fn is None:
            raise ShapeError(f"no shape called {node.func.id!r}; there are {', '.join(sorted(_FUNCS))}")
        args = [_eval(a) for a in node.args]
        kwargs = {k.arg: _eval(k.value) for k in node.keywords}
        try:
            return fn(*args, **kwargs)
        except TypeError as exc:
            raise ShapeError(f"{node.func.id}: {exc}") from exc
    raise ShapeError(f"can't read {ast.dump(node)[:60]} in an outline")


def parse(text: str) -> list[np.ndarray]:
    """The outline's loops: (n, 2) arrays, outer loops anticlockwise, holes clockwise."""
    text = (text or "").strip()
    if is_plain(text):
        return [pairs(text)]
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ShapeError(f"can't read the outline: {exc.msg} at column {exc.offset}") from exc
    shape = _eval(tree)
    if not isinstance(shape, Shape):
        raise ShapeError("the outline must be a shape, e.g. rect(0.4, 0.3, r=0.02)")
    loops = [np.asarray(p, dtype=np.float64) for p in shape.cs.to_polygons() if len(p) >= 3]
    if not loops:
        raise ShapeError("the shape came out empty (a cut took all of it?)")
    return loops


def triangulate(loops: list[np.ndarray]) -> list[tuple[int, int, int]]:
    """Triangles over loops with holes, indices into the loops' points in order, anticlockwise."""
    tris = _manifold().triangulate([np.asarray(lp, dtype=np.float64).tolist() for lp in loops])
    return [tuple(int(v) for v in t) for t in np.asarray(tris)]


def signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


# ---------------------------------------------------------------- placement, for the shape-making chunks

def placement_params(chunk_module):
    """Translate and Rotate params for a chunk that makes a mesh: where it is put as it is made, so a part
    needs no Transform chunk of its own."""
    return [
        chunk_module.Vector("translate", "Translate", param=chunk_module.Slider(), length=3, suffixes="XYZ",
                            default_value=(0.0, 0.0, 0.0),
                            tooltip="Moves the made mesh by this much (its points, not a transform op)."),
        chunk_module.Vector("rotate", "Rotate", param=chunk_module.Slider(), length=3, suffixes="XYZ",
                            default_value=(0.0, 0.0, 0.0),
                            tooltip="Turns the made mesh, in degrees: about X, then Y, then Z (world axes),\n"
                                    "before the Translate."),
    ]


def rotation(degrees) -> np.ndarray:
    """3x3 rotation (column vectors): about X, then Y, then Z, by these degrees."""
    ax, ay, az = (math.radians(float(d)) for d in degrees)
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def place(node, points: np.ndarray, normals: np.ndarray | None = None):
    """The points (and normals) moved by the node's Rotate then Translate params; unchanged when both are 0."""
    t = np.asarray([float(v) for v in node.get_param("translate").value]) if node.get_param("translate") else None
    r = [float(v) for v in node.get_param("rotate").value] if node.get_param("rotate") else [0.0, 0.0, 0.0]
    m = rotation(r)
    pts = np.asarray(points, dtype=np.float64) @ m.T
    if t is not None:
        pts = pts + t
    nrm = None if normals is None else np.asarray(normals, dtype=np.float64) @ m.T
    return (pts, nrm) if normals is not None else pts
