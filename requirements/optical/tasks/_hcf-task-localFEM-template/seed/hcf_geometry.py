"""The fiber geometry DSL. FIXED FILE — self-contained, no external solver package.

This module is the whole geometry vocabulary of the task. The design agent writes

    from hcf_geometry import HollowCoreFiber, Circle, Ring, Polygon, TopologyGenerator

and ``dataset/`` is already on ``sys.path`` when the dataset scripts run, so no
environment variable and no installed package is involved. That is deliberate:
this template has no NEXUS-HCF dependency of any kind.

=============================================================================
THE THREE LEAVES

Exactly three element types exist, and ``fem_geometry.py`` maps each one
onto a NATIVE OpenCASCADE face for the gmsh mesher — circles and rings stay
analytically exact all the way into the mesher, they are never discretised
into polylines::

    Circle(cx, cy, r, material=...)                  -> OCC disk
    Ring(cx, cy, r_inner, r_outer, material=...)     -> two OCC disks, fragmented
    Polygon(vertices=[(x, y), ...], material=...)    -> OCC plane surface

There are no CSG wrapper types (no Rotate / Union / Subtract / Array_Polar).
Bake transforms into coordinates instead. Generate Polygon vertices locally or
use ``geometry_helpers.py`` for bundled samplers and wall-offset math.

=============================================================================
BUILD ORDER IS PAINT ORDER

Unmarked space is GLASS. Elements are painted in the order they are added and
**later elements win where they overlap**, exactly like drawing on a canvas::

    fiber = HollowCoreFiber(outer_radius=40.0)
    fiber.add_element(Circle(0, 0, clad_inner, material="air"))   # air core FIRST
    fiber.add_element(Ring(cx, cy, r_in, r_out, material="glass"))  # walls on top

Without an explicit air element there is no guided mode and the solve fails.

=============================================================================
ELEMENT CONTRACT — read this before adding a fourth primitive

Four independent consumers each read a DIFFERENT method off every element, and
a missing one fails SILENTLY rather than raising:

    to_dict()            _lib/ledger.design_key() — the duplicate-design
                         fingerprint. Degrade it and distinct designs collide
                         on one key, so the search is told "already evaluated"
                         and never solves them.
    to_shapely()         the anti-resonant membrane check, hcf_plot.py, and the
                         occlusion pre-check in fem_geometry.py. Omit it and
                         the element is INVISIBLE to validation — an illegal
                         design passes.
    contains_point(x, y) the polygon-vs-polygon contact test in
                         _lib/geometry_checks.py. Omit it and two fused tubes
                         (one wholly inside the other) read as "not touching",
                         so a legal design is rejected.
    material             everything.

``tests/test_contracts.py`` walks every ``GeometryElement`` subclass and asserts
all four are present, so a new primitive cannot ship half-wired.
"""

from __future__ import annotations

import abc
import math
from typing import Iterable, List, Sequence, Tuple

# Circles and rings are exact in the FEM mesh; this resolution is only used by the
# Python-side checks and the cross-section plot (0.02 um of chord error on a
# 15 um curve).
_SHAPELY_QUAD_SEGS = 128

AIR = "air"
GLASS = "glass"
_GLASSY = ("glass", "silica")


def _finite(value, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _buffer(point, radius: float):
    """Shapely's ``resolution`` was renamed ``quad_segs`` in 2.0."""
    try:
        return point.buffer(radius, quad_segs=_SHAPELY_QUAD_SEGS)
    except TypeError:  # pragma: no cover - Shapely < 2
        return point.buffer(radius, resolution=_SHAPELY_QUAD_SEGS)


class GeometryElement(abc.ABC):
    """One painted region. See the ELEMENT CONTRACT in the module docstring."""

    material: str

    @abc.abstractmethod
    def to_dict(self) -> dict:
        """Canonical geometry-only dict for the design fingerprint."""

    @abc.abstractmethod
    def to_shapely(self):
        """This element's filled region as a Shapely geometry."""

    @abc.abstractmethod
    def contains_point(self, x: float, y: float) -> bool:
        """Whether (x, y) lies inside this element (boundary counts as inside)."""

    @abc.abstractmethod
    def max_radius(self) -> float:
        """Farthest distance from the origin this element reaches."""


class Circle(GeometryElement):
    """A filled disc of radius *r* centred at (*cx*, *cy*)."""

    def __init__(self, cx: float, cy: float, r: float, material: str = AIR):
        self.cx = _finite(cx, "Circle.cx")
        self.cy = _finite(cy, "Circle.cy")
        self.r = _finite(r, "Circle.r")
        self.material = str(material)

    def __repr__(self) -> str:
        return (f"Circle(cx={self.cx:g}, cy={self.cy:g}, r={self.r:g}, "
                f"material={self.material!r})")

    def to_dict(self) -> dict:
        return {"cx": self.cx, "cy": self.cy, "r": self.r, "material": self.material}

    def to_shapely(self):
        from shapely.geometry import Point

        return _buffer(Point(self.cx, self.cy), self.r)

    def contains_point(self, x: float, y: float) -> bool:
        return math.hypot(x - self.cx, y - self.cy) <= self.r

    def max_radius(self) -> float:
        return math.hypot(self.cx, self.cy) + self.r


class Ring(GeometryElement):
    """An annulus: the region between *r_inner* and *r_outer*.

    This is a TUBE WALL — it paints only the glass shell, leaving whatever was
    already inside ``r_inner`` untouched. That is why a tube lumen does not need
    its own air element.
    """

    def __init__(self, cx: float, cy: float, r_inner: float, r_outer: float,
                 material: str = GLASS):
        self.cx = _finite(cx, "Ring.cx")
        self.cy = _finite(cy, "Ring.cy")
        self.r_inner = _finite(r_inner, "Ring.r_inner")
        self.r_outer = _finite(r_outer, "Ring.r_outer")
        self.material = str(material)

    def __repr__(self) -> str:
        return (f"Ring(cx={self.cx:g}, cy={self.cy:g}, r_inner={self.r_inner:g}, "
                f"r_outer={self.r_outer:g}, material={self.material!r})")

    def to_dict(self) -> dict:
        return {"cx": self.cx, "cy": self.cy, "r_inner": self.r_inner,
                "r_outer": self.r_outer, "material": self.material}

    def to_shapely(self):
        from shapely.geometry import Point

        centre = Point(self.cx, self.cy)
        return _buffer(centre, self.r_outer).difference(_buffer(centre, self.r_inner))

    def contains_point(self, x: float, y: float) -> bool:
        d = math.hypot(x - self.cx, y - self.cy)
        return self.r_inner <= d <= self.r_outer

    def max_radius(self) -> float:
        return math.hypot(self.cx, self.cy) + self.r_outer


class Polygon(GeometryElement):
    """A closed polygon given by its vertices, transforms already baked in.

    The vertex list is handed to the mesher VERBATIM, so vertex count is a direct
    cost lever: every vertex is a real geometry edge that the mesher must
    resolve. ``geometry_helpers.py`` samples curves at n=96 by default.
    """

    def __init__(self, vertices: Sequence[Tuple[float, float]], material: str = GLASS):
        pts = [(_finite(x, "Polygon vertex x"), _finite(y, "Polygon vertex y"))
               for x, y in vertices]
        if len(pts) >= 2 and math.isclose(pts[0][0], pts[-1][0], abs_tol=1e-12) \
                and math.isclose(pts[0][1], pts[-1][1], abs_tol=1e-12):
            pts = pts[:-1]  # the mesher closes a solid Polygon itself
        self.vertices: List[Tuple[float, float]] = pts
        self.material = str(material)

    def __repr__(self) -> str:
        return f"Polygon({len(self.vertices)} vertices, material={self.material!r})"

    def to_dict(self) -> dict:
        return {"vertices": [[x, y] for x, y in self.vertices], "material": self.material}

    def to_shapely(self):
        from shapely.geometry import Polygon as ShapelyPolygon

        poly = ShapelyPolygon(self.vertices)
        return poly if poly.is_valid else poly.buffer(0)

    def contains_point(self, x: float, y: float) -> bool:
        # Ray casting, with an explicit boundary test so a tangent contact counts.
        pts = self.vertices
        n = len(pts)
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % n]
            if _point_segment_distance(x, y, ax, ay, bx, by) <= 1e-12:
                return True
        inside = False
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % n]
            if (ay > y) != (by > y):
                t = (y - ay) / (by - ay)
                if x < ax + t * (bx - ax):
                    inside = not inside
        return inside

    def max_radius(self) -> float:
        return max((math.hypot(x, y) for x, y in self.vertices), default=0.0)


def _point_segment_distance(px, py, ax, ay, bx, by) -> float:
    vx, vy = bx - ax, by - ay
    length2 = vx * vx + vy * vy
    if length2 <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / length2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


class HollowCoreFiber:
    """A fiber cross-section: an ordered paint list inside a disc of radius R.

    The disc from the outermost element out to ``outer_radius`` is
    ``cladding_material`` (glass) automatically — do NOT add a separate jacket
    element for it.
    """

    def __init__(self, outer_radius: float, cladding_material: str = GLASS):
        self.outer_radius = _finite(outer_radius, "outer_radius")
        self.cladding_material = str(cladding_material)
        self.elements: List[GeometryElement] = []
        # Read by _lib/ledger.canonical_fiber(); this DSL does not use them, but
        # the fingerprint format keeps the slots so ledgers stay comparable.
        self.core_radius = None
        self.core_index_delta = None

    def add_element(self, element: GeometryElement) -> "HollowCoreFiber":
        if not isinstance(element, GeometryElement):
            raise TypeError(
                f"add_element() takes Circle / Ring / Polygon, got "
                f"{type(element).__name__}. Custom element types are not "
                f"supported: generate vertices locally or use "
                f"dataset/geometry_helpers.py, then emit a Polygon instead."
            )
        self.elements.append(element)
        return self

    def _get_element_material(self, element: GeometryElement) -> str:
        return getattr(element, "material", self.cladding_material)

    def __repr__(self) -> str:
        return (f"HollowCoreFiber(outer_radius={self.outer_radius:g}, "
                f"elements={len(self.elements)})")


class TopologyGenerator(abc.ABC):
    """Base class for a design. ``topology_algorithm.py`` subclasses this.

    All three methods are abstract on purpose: omit one and the class cannot be
    instantiated at all, which fails loudly at load time instead of producing a
    half-built fiber.
    """

    @abc.abstractmethod
    def generate(self) -> HollowCoreFiber:
        """Build and return the fiber cross-section."""

    @abc.abstractmethod
    def to_params(self) -> dict:
        """The design parameters, for the record. ``{}`` is acceptable."""

    @classmethod
    @abc.abstractmethod
    def from_params(cls, params: dict) -> "TopologyGenerator":
        """Rebuild an instance from :meth:`to_params` output."""


# --------------------------------------------------------------------------- #
# Cheap, unambiguous well-formedness checks
# --------------------------------------------------------------------------- #

def basic_geometry_errors(fiber) -> list:
    """Degenerate-shape checks: cheap, exact, and never advisory.

    Deliberately NOT included: any bounding-circle overlap heuristic. Overlap is
    not an error in this DSL — it is the paint mechanism — and a heuristic that
    does not understand build order produces warnings that every design has to
    be told to ignore. The real structural rules live in
    ``_lib/geometry_checks.py``.
    """
    errors: list = []

    radius = float(getattr(fiber, "outer_radius", 0.0) or 0.0)
    if not math.isfinite(radius) or radius <= 0.0:
        errors.append(f"outer_radius must be finite and positive, got {radius!r}")

    for idx, el in enumerate(getattr(fiber, "elements", ())):
        tag = f"element #{idx} ({type(el).__name__})"
        if not isinstance(el, GeometryElement):
            errors.append(
                f"{tag} is not a Circle / Ring / Polygon. The FEM mesher "
                f"rejects unknown element types rather than dropping them; "
                f"generate vertices locally or with dataset/geometry_helpers.py "
                f"and emit a Polygon instead."
            )
            continue
        if el.material not in (AIR,) + _GLASSY:
            errors.append(
                f"{tag} has material={el.material!r}; only 'air' and 'glass' "
                f"exist in this task."
            )
        if isinstance(el, Circle):
            if el.r <= 0.0:
                errors.append(f"{tag} has non-positive radius r={el.r:g}")
        elif isinstance(el, Ring):
            if el.r_inner < 0.0:
                errors.append(f"{tag} has negative r_inner={el.r_inner:g}")
            if el.r_outer <= el.r_inner:
                errors.append(
                    f"{tag} has r_outer={el.r_outer:g} <= r_inner={el.r_inner:g}; "
                    f"a wall needs positive thickness."
                )
        elif isinstance(el, Polygon):
            if len(el.vertices) < 3:
                errors.append(
                    f"{tag} has {len(el.vertices)} vertices; a closed region needs "
                    f"at least 3."
                )
            elif _self_intersects(el.vertices):
                errors.append(
                    f"{tag} is self-intersecting. The mesher cannot form a surface from "
                    f"it; check the vertex order (helpers emit counter-clockwise) "
                    f"and the wall offset."
                )
    return errors


def _self_intersects(pts: Sequence[Tuple[float, float]]) -> bool:
    """Whether a closed polyline crosses itself. O(n^2); n is ~100 here."""
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or j == (i + 1) % n:
                continue
            if _segments_cross(a1, a2, pts[j], pts[(j + 1) % n]):
                return True
    return False


def _segments_cross(p1, p2, q1, q2) -> bool:
    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)

    o1, o2 = orient(p1, p2, q1), orient(p1, p2, q2)
    o3, o4 = orient(q1, q2, p1), orient(q1, q2, p2)
    return o1 != o2 and o3 != o4


def leaves(elements: Iterable) -> tuple:
    """``(known_leaves, unknown_type_names)`` — the converter's whitelist.

    There is no CSG to flatten in this DSL, so this is a partition rather than a
    recursive walk. An unknown type is a HARD ERROR everywhere it is used: the
    one thing this template refuses to do is silently drop an element the
    designer believed was simulated.
    """
    known, unknown = [], []
    for el in elements:
        (known if isinstance(el, GeometryElement) else unknown).append(el)
    return known, sorted({type(el).__name__ for el in unknown})
