"""Arbitrary closed shapes for fiber designs, emitted as ``Polygon`` primitives.

The geometry DSL has exactly three shapes — ``Circle``, ``Ring``, ``Polygon``
— and no CSG wrappers. The way to build a non-circular structure (ellipse,
stadium, superellipse, any parametric closed curve) is therefore: sample the
curve into vertices and emit plain ``Polygon`` elements with all transforms
baked into the coordinates. That is what this module does.

Typical use — an elliptical tube wall of width ``w``::

    from geometry_helpers import ellipse_wall
    for outer_glass, inner_air in [ellipse_wall(cx, cy, a, b, w, phi=ang)]:
        fiber.add_element(outer_glass)   # glass outline first,
        fiber.add_element(inner_air)     # air on top (later elements win)

Facts to keep in mind:

* **Cost.** Every polygon vertex becomes a real geometry edge that the
  mesher has to resolve, whereas a ``Circle`` or ``Ring`` is a single analytic
  feature no matter how large. So a polygonal wall genuinely costs more than a
  circular one of the same size — that is a reason to prefer circles where the
  physics allows, not a reason to under-sample a curve you do need.
* **Vertex count:** ``n=96`` keeps the chord error of a compact ellipse below
  ~0.01 um. Do not skimp below
  it to save mesh, and do not raise it hoping for accuracy: past this the chord
  error is already far smaller than anything that matters, and you are only
  buying edges. See ``python dataset/fem_geometry.py --explain``.
* **Winding:** all helpers emit counter-clockwise vertices.
* **Baked coordinates only.** There are no ``Rotate``/``Union`` wrappers to
  reach for; bake the transform into the vertices, as these helpers do.
"""

from __future__ import annotations

import math
from typing import Callable, List, Sequence, Tuple

from hcf_geometry import Polygon

Point = Tuple[float, float]


def _rot(px: float, py: float, phi: float) -> Point:
    c, s = math.cos(phi), math.sin(phi)
    return px * c - py * s, px * s + py * c


# --------------------------------------------------------------------------- #
# Curve samplers (return CCW vertex lists)
# --------------------------------------------------------------------------- #

def ellipse_pts(cx: float, cy: float, a: float, b: float,
                phi: float = 0.0, n: int = 96) -> List[Point]:
    """Ellipse with semi-axes ``a`` (x) and ``b`` (y), rotated by ``phi``."""
    pts = []
    for k in range(n):
        t = 2.0 * math.pi * k / n
        x, y = _rot(a * math.cos(t), b * math.sin(t), phi)
        pts.append((cx + x, cy + y))
    return pts


def superellipse_pts(cx: float, cy: float, a: float, b: float, p: float = 4.0,
                     phi: float = 0.0, n: int = 96) -> List[Point]:
    """Superellipse |x/a|^p + |y/b|^p = 1 (p=2 ellipse, p→inf rectangle)."""
    pts = []
    for k in range(n):
        t = 2.0 * math.pi * k / n
        ct, st = math.cos(t), math.sin(t)
        x = a * math.copysign(abs(ct) ** (2.0 / p), ct)
        y = b * math.copysign(abs(st) ** (2.0 / p), st)
        pts.append(tuple(map(sum, zip((cx, cy), _rot(x, y, phi)))))
    return pts


def stadium_pts(cx: float, cy: float, half_len: float, r: float,
                phi: float = 0.0, n: int = 96) -> List[Point]:
    """Stadium: rectangle of half-length ``half_len`` capped by radius-``r`` arcs."""
    n_arc = max(8, n // 2)
    pts: List[Point] = []
    for k in range(n_arc):  # right cap: -90 -> +90 deg
        t = -0.5 * math.pi + math.pi * k / (n_arc - 1)
        pts.append((half_len + r * math.cos(t), r * math.sin(t)))
    for k in range(n_arc):  # left cap: +90 -> +270 deg
        t = 0.5 * math.pi + math.pi * k / (n_arc - 1)
        pts.append((-half_len + r * math.cos(t), r * math.sin(t)))
    return [tuple(map(sum, zip((cx, cy), _rot(x, y, phi)))) for x, y in pts]


def parametric_pts(fx: Callable[[float], float], fy: Callable[[float], float],
                   n: int = 128) -> List[Point]:
    """Sample any closed parametric curve (t in [0, 2*pi)) into vertices."""
    return [(fx(2.0 * math.pi * k / n), fy(2.0 * math.pi * k / n)) for k in range(n)]


# --------------------------------------------------------------------------- #
# Constant-thickness walls
# --------------------------------------------------------------------------- #

def offset_closed_pts(pts: Sequence[Point], w: float) -> List[Point]:
    """Offset a closed CCW polyline outward by ``w`` along local normals.

    Vertex normal = angle bisector of the adjacent edges (miter), which is
    accurate for finely sampled smooth curves. Positive ``w`` grows the shape.
    """
    m = len(pts)
    out: List[Point] = []
    for i in range(m):
        x0, y0 = pts[(i - 1) % m]
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % m]
        # outward normals of the two adjacent edges (CCW -> outward = (ty, -tx))
        nx1, ny1 = (y1 - y0), -(x1 - x0)
        nx2, ny2 = (y2 - y1), -(x2 - x1)
        l1 = math.hypot(nx1, ny1) or 1.0
        l2 = math.hypot(nx2, ny2) or 1.0
        bx, by = nx1 / l1 + nx2 / l2, ny1 / l1 + ny2 / l2
        lb = math.hypot(bx, by)
        if lb < 1e-12:  # 180-degree fold; fall back to one edge normal
            bx, by, lb = nx1 / l1, ny1 / l1, 1.0
        # Miter: |bisector|/2 = cos(theta/2); offsetting w normal to the EDGES
        # means moving w/cos(theta/2) along the bisector (limited for spikes).
        cos_half = min(1.0, 0.5 * lb)
        d = w / max(cos_half, 0.1)
        out.append((x1 + bx / lb * d, y1 + by / lb * d))
    return out


def wall_from_curve(pts: Sequence[Point], w: float) -> Tuple[Polygon, Polygon]:
    """(glass outer, air inner) Polygons for a constant-thickness wall.

    ``pts`` is the INNER (air-side) closed CCW curve; the glass outline is the
    outward normal offset by ``w``. Add the glass polygon first, then the air
    polygon (later elements win where they overlap).
    """
    outer = offset_closed_pts(pts, w)
    return (Polygon(vertices=list(outer), material="glass"),
            Polygon(vertices=list(pts), material="air"))


def ellipse_wall(cx: float, cy: float, a: float, b: float, w: float,
                 phi: float = 0.0, n: int = 96) -> Tuple[Polygon, Polygon]:
    """Elliptical wall of constant thickness ``w`` (analytic normal offset).

    ``a``/``b`` are the semi-axes of the INNER (air) boundary.
    Returns (glass outer Polygon, air inner Polygon).
    """
    inner: List[Point] = []
    outer: List[Point] = []
    for k in range(n):
        t = 2.0 * math.pi * k / n
        x, y = a * math.cos(t), b * math.sin(t)
        nx, ny = b * math.cos(t), a * math.sin(t)  # outward normal (unnormalised)
        s = w / (math.hypot(nx, ny) or 1.0)
        xi, yi = _rot(x, y, phi)
        xo, yo = _rot(x + nx * s, y + ny * s, phi)
        inner.append((cx + xi, cy + yi))
        outer.append((cx + xo, cy + yo))
    return (Polygon(vertices=outer, material="glass"),
            Polygon(vertices=inner, material="air"))
