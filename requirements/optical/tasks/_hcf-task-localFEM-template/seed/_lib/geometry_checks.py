"""The universal geometry rules. FIXED FILE — shared by every fork, never edited.

Everything in here is true of EVERY hollow-core fiber in this task family:
tube attachment, the effective anti-resonant membrane, and the outer jacket
bounds. Variant-specific constraints go in ``geometry_rules.py`` instead.

Moved out of ``hcf_validate.py`` so that ``dataset/`` shows the design agent a
short list of files it is meant to run, not 900 lines of machinery. The function
bodies are unchanged from the template this was forked from; only the element
imports differ, because this template carries its own geometry DSL.

There is no CSG in this DSL, so ``flatten_elements()`` is a partition rather
than a recursive walk — and an element type it does not recognise is a HARD
ERROR. Silently dropping a shape the designer believed was simulated is the one
failure mode this whole file exists to prevent.

To add a universal rule: write ``*_errors(fiber) -> list[str]``, add one line to
``UNIVERSAL_CHECKS`` and one paragraph to ``UNIVERSAL_RULES_DOC``. Nothing else
changes — ``hcf_validate.validate()`` iterates the table.
"""

from __future__ import annotations

import math
import os

from hcf_geometry import Circle, Polygon, Ring

ATTACH_TOL_UM = float(os.environ.get("HCF_ATTACH_TOL_UM", "1e-3"))
# Also the contact tolerance of the final-material floating-glass check. Must
# stay above the polygonisation sagitta of a Shapely circle (quad_segs=128:
# r * (1 - cos(pi/256)) <= 0.005 um for r <= 62.5 um), or truly tangent circles
# would read as floating.
ATTACH_TOL_POLY_UM = float(os.environ.get("HCF_ATTACH_TOL_POLY_UM", "0.01"))
# A surviving glass membrane thinner than this does not count as a wall. Fixed,
# and deliberately decoupled from ATTACH_TOL_POLY_UM so tightening the contact
# tolerance does not loosen the membrane rule.
MIN_MEMBRANE_UM = 0.05
# The solid glass jacket between the outermost air feature and the fiber
# boundary must be thick enough to be structural, and thin enough not to waste
# simulation domain on inert glass.
MIN_OUTER_WALL_UM = float(os.environ.get("HCF_MIN_OUTER_WALL_UM", "5.0"))
MAX_OUTER_WALL_UM = float(os.environ.get("HCF_MAX_OUTER_WALL_UM", "10.0"))
OUTER_TOL_UM = float(os.environ.get("HCF_OUTER_TOL_UM", "1e-3"))
# Ignore only zero-area/tangency debris from polygon boolean operations. This
# is an implementation tolerance, not a user-tunable physics threshold.
MIN_ANTIRESONANT_LUMEN_AREA_UM2 = 0.1
# How much of an air component's boundary may be inherited from the cladding
# inner wall before it stops looking like a tube lumen and starts looking like a
# slice of the core cut off by a glass bar. See tube_presence_errors().
MAX_BROAD_ARC_FRACTION = 0.4


# --------------------------------------------------------------------------- #
# Element partition (mirrors the FEM mesher's whitelist)
# --------------------------------------------------------------------------- #

def flatten_elements(elements):
    """Split *elements* into ``(leaves, unknown_type_names, [])``.

    This DSL has no CSG wrappers to expand, so the walk of the old template
    collapses to a partition. The third slot is retained (always empty) because
    ``hcf_validate.validate()`` unpacks three values, and keeping the shape
    means the two templates' validators stay diffable.

    A type in *unknown* is reported as an ERROR by the caller, and
    ``fem_geometry.geometry_spec()`` refuses to convert it — the design agent
    is never allowed to believe an unconvertible shape was simulated.
    """
    leaves, unknown = [], []
    for el in elements:
        (leaves if isinstance(el, (Circle, Ring, Polygon)) else unknown).append(el)
    return leaves, sorted({type(el).__name__ for el in unknown}), []

# --------------------------------------------------------------------------- #
# Contact geometry
# --------------------------------------------------------------------------- #

def _annuli_touch(a, b, tol: float) -> bool:
    """Whether two closed annuli intersect or are tangent (within *tol*).

    Each of *a*, *b* is ``(cx, cy, r_in, r_out)``. Covers external tangency
    (d = r_out_a + r_out_b), a nested tube touching its parent's inner surface
    (d + r_out_b = r_in_a), and genuine overlap.
    """
    ax, ay, a_in, a_out = a
    bx, by, b_in, b_out = b
    d = math.hypot(ax - bx, ay - by)
    return (
        d <= a_out + b_out + tol      # not too far apart
        and d + b_out >= a_in - tol   # b not lost inside a's hole
        and d + a_out >= b_in - tol   # a not lost inside b's hole
    )


def _pt_seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _segs_intersect(p1, p2, q1, q2):
    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)

    o1, o2 = orient(p1, p2, q1), orient(p1, p2, q2)
    o3, o4 = orient(q1, q2, p1), orient(q1, q2, p2)
    return o1 != o2 and o3 != o4


def _seg_seg_dist(p1, p2, q1, q2):
    if _segs_intersect(p1, p2, q1, q2):
        return 0.0
    return min(
        _pt_seg_dist(*q1, *p1, *p2),
        _pt_seg_dist(*q2, *p1, *p2),
        _pt_seg_dist(*p1, *q1, *q2),
        _pt_seg_dist(*p2, *q1, *q2),
    )


def _poly_center_dists(pts, cx, cy):
    """(min distance from (cx,cy) to the polygon boundary, max vertex distance)."""
    m = len(pts)
    dmin = float("inf")
    dmax = 0.0
    for i in range(m):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % m]
        dmin = min(dmin, _pt_seg_dist(cx, cy, ax, ay, bx, by))
        dmax = max(dmax, math.hypot(ax - cx, ay - cy))
    return dmin, dmax


def _poly_annulus_touch(pts, ann, tol):
    """Polygon boundary vs closed annulus ``(cx, cy, r_in, r_out)``."""
    cx, cy, r_in, r_out = ann
    dmin, dmax = _poly_center_dists(pts, cx, cy)
    return dmin <= r_out + tol and dmax >= r_in - tol


def _poly_poly_touch(pts_a, el_a, pts_b, el_b, tol):
    # bounding-circle prefilter
    cax = sum(p[0] for p in pts_a) / len(pts_a)
    cay = sum(p[1] for p in pts_a) / len(pts_a)
    cbx = sum(p[0] for p in pts_b) / len(pts_b)
    cby = sum(p[1] for p in pts_b) / len(pts_b)
    ra = max(math.hypot(px - cax, py - cay) for px, py in pts_a)
    rb = max(math.hypot(px - cbx, py - cby) for px, py in pts_b)
    if math.hypot(cax - cbx, cay - cby) > ra + rb + tol:
        return False
    try:  # full containment (fused) — boundary distance alone would miss it
        if el_a.contains_point(*pts_b[0]) or el_b.contains_point(*pts_a[0]):
            return True
    except Exception:
        pass
    na, nb = len(pts_a), len(pts_b)
    for i in range(na):
        p1, p2 = pts_a[i], pts_a[(i + 1) % na]
        for j in range(nb):
            if _seg_seg_dist(p1, p2, pts_b[j], pts_b[(j + 1) % nb]) <= tol:
                return True
    return False


# --------------------------------------------------------------------------- #
# ATTACHMENT rule
# --------------------------------------------------------------------------- #

def attachment_errors(fiber) -> list:
    """Every glass tube (Ring / glass Circle / glass Polygon) must anchor to the wall.

    A tube may touch the wall directly (tangent or fused into it) or touch
    another tube, but each contact CHAIN must reach the wall — two tubes
    holding hands in mid-air are still unfabricable. Returns human-readable
    error strings (empty = rule satisfied).

    The cladding inner wall is the boundary of the largest ``material="air"``
    Circle (the air-core-first build convention).
    """

    leaves, _, _ = flatten_elements(fiber.elements)

    tubes = []      # ("ann", label, (cx, cy, r_in, r_out), None) or ("poly", label, pts, el)
    air_disks = []  # (cx, cy, r)
    for idx, el in enumerate(leaves):
        mat = getattr(el, "material", "")
        if isinstance(el, Ring) and mat in ("glass", "silica"):
            tubes.append(("ann", f"#{idx} Ring(cx={el.cx:g}, cy={el.cy:g}, r_outer={el.r_outer:g})",
                          (float(el.cx), float(el.cy), float(el.r_inner), float(el.r_outer)), None))
        elif isinstance(el, Circle):
            if mat == "air":
                air_disks.append((float(el.cx), float(el.cy), float(el.r)))
            elif mat in ("glass", "silica"):
                tubes.append(("ann", f"#{idx} Circle(cx={el.cx:g}, cy={el.cy:g}, r={el.r:g})",
                              (float(el.cx), float(el.cy), 0.0, float(el.r)), None))
        elif isinstance(el, Polygon) and mat in ("glass", "silica"):
            pts = [(float(px), float(py)) for px, py in el.vertices]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            tubes.append(("poly", f"#{idx} Polygon({len(pts)} vts, centroid=({cx:.1f}, {cy:.1f}))",
                          pts, el))

    if not tubes:
        return []
    if not air_disks:
        return [
            "no material='air' Circle found — cannot locate the cladding "
            "inner wall to check tube attachment (add the air core first)"
        ]

    wx, wy, wr = max(air_disks, key=lambda t: t[2])
    wall_ann = (wx, wy, wr, 1e30)

    def tol_for(*kinds):
        return ATTACH_TOL_POLY_UM if "poly" in kinds else ATTACH_TOL_UM

    def touches_wall(t):
        kind, _, geo, _ = t
        if kind == "ann":
            return _annuli_touch(wall_ann, geo, ATTACH_TOL_UM)
        _, dmax = _poly_center_dists(geo, wx, wy)
        return dmax >= wr - ATTACH_TOL_POLY_UM

    def tubes_touch(a, b):
        ka, _, ga, ea = a
        kb, _, gb, eb = b
        tol = tol_for(ka, kb)
        if ka == "ann" and kb == "ann":
            return _annuli_touch(ga, gb, tol)
        if ka == "poly" and kb == "poly":
            return _poly_poly_touch(ga, ea, gb, eb, tol)
        if ka == "poly":
            return _poly_annulus_touch(ga, gb, tol)
        return _poly_annulus_touch(gb, ga, tol)

    n = len(tubes)
    anchored = [False] * n
    touches_any = [False] * n
    queue = []
    for i, t in enumerate(tubes):
        if touches_wall(t):
            anchored[i] = True
            touches_any[i] = True
            queue.append(i)

    contact = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if tubes_touch(tubes[i], tubes[j]):
                contact[i][j] = contact[j][i] = True
                touches_any[i] = touches_any[j] = True

    while queue:  # BFS from the wall through tube-tube contacts
        i = queue.pop()
        for j in range(n):
            if contact[i][j] and not anchored[j]:
                anchored[j] = True
                queue.append(j)

    errors = []
    for i, (kind, label, _, _) in enumerate(tubes):
        if anchored[i]:
            continue
        if not touches_any[i]:
            errors.append(
                f"element {label} is FLOATING: it touches neither another tube "
                f"nor the cladding inner wall (r={wr:g} um). Attach it (tangent "
                f"or fused) — a free tube cannot be drawn."
            )
        else:
            errors.append(
                f"element {label} touches other tube(s) but its cluster never "
                f"reaches the cladding wall (r={wr:g} um). Anchor the chain to "
                f"the wall."
            )
    return errors


# --------------------------------------------------------------------------- #
# Final material map (painter replay), shared by the rules below
# --------------------------------------------------------------------------- #

class _PaintError(Exception):
    """An element could not be rasterised into the final material map."""


def _polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    parts = []
    for sub in getattr(geometry, "geoms", ()):
        parts.extend(_polygon_parts(sub))
    return parts


def _replay_paint(fiber, capture_idx=None):
    """Replay paint order; return ``(air_region, fiber_domain, captured_paint)``.

    The simulator starts from solid glass across the fiber disc and applies
    ``fiber.elements`` in order, later elements overwriting earlier ones.
    ``captured_paint`` is the clipped footprint of element ``capture_idx``
    (``None`` if not requested). Raises ``_PaintError`` naming the element that
    could not be converted.
    """
    from shapely.geometry import GeometryCollection, Point

    # Tube interiors may be fused a fraction of a micron into the jacket, so
    # clipping at the broad-air Circle would incorrectly truncate a valid lumen.
    try:
        fiber_domain = Point(0.0, 0.0).buffer(float(fiber.outer_radius), quad_segs=128)
    except TypeError:  # Shapely < 2
        fiber_domain = Point(0.0, 0.0).buffer(float(fiber.outer_radius), resolution=128)
    air_region = GeometryCollection()
    captured = None

    for idx, element in enumerate(fiber.elements):
        try:
            paint = element.to_shapely()
            if not paint.is_valid:
                paint = paint.buffer(0)
            paint = paint.intersection(fiber_domain)
            material = (
                fiber._get_element_material(element)
                if hasattr(fiber, "_get_element_material")
                else getattr(element, "material", "glass")
            )
            if idx == capture_idx:
                captured = paint
            if material == "air":
                air_region = air_region.union(paint)
            else:
                air_region = air_region.difference(paint)
        except Exception as exc:
            raise _PaintError(
                f"cannot reconstruct final material map for element #{idx} "
                f"({type(element).__name__}): {exc}"
            ) from exc

    if not air_region.is_valid:
        air_region = air_region.buffer(0)
    return air_region, fiber_domain, captured


# --------------------------------------------------------------------------- #
# FLOATING-GLASS rule (final material map)
# --------------------------------------------------------------------------- #

def floating_glass_errors(fiber) -> list:
    """Every piece of glass in the FINAL material map must connect to the jacket.

    ``attachment_errors`` reasons about primitives one at a time, which misses
    anything decided by paint order:

    * a nested tube floating inside the lumen of a tube drawn as a glass Circle
      (or Polygon) plus an air Circle — the glass primitive is a solid disc, so
      everything inside it "touches";
    * a tube whose only contact was erased by a later air element.

    This rule looks at what the FEM will actually mesh: the glass left after
    replaying paint order. Glass pieces are grouped by contact (distance within
    ``ATTACH_TOL_POLY_UM``); a group that never reaches the outer boundary of
    the fiber is floating.
    """
    try:
        air_region, fiber_domain, _ = _replay_paint(fiber)
    except _PaintError as exc:
        return [str(exc)]
    except ImportError as exc:  # pragma: no cover - Shapely is a hard dependency
        return [f"cannot run final-material floating-glass check: {exc}"]

    glass = fiber_domain.difference(air_region)
    if not glass.is_valid:
        glass = glass.buffer(0)
    parts = [
        part for part in _polygon_parts(glass)
        if float(part.area) >= MIN_ANTIRESONANT_LUMEN_AREA_UM2
    ]
    if not parts:
        return []

    tol = ATTACH_TOL_POLY_UM
    outer = fiber_domain.exterior
    anchored = [float(part.distance(outer)) <= tol for part in parts]
    queue = [i for i, ok in enumerate(anchored) if ok]
    while queue:  # BFS from the jacket through glass-glass contacts
        i = queue.pop()
        for j, part in enumerate(parts):
            if not anchored[j] and float(parts[i].distance(part)) <= tol:
                anchored[j] = True
                queue.append(j)

    errors = []
    for part, ok in zip(parts, anchored):
        if ok:
            continue
        c = part.centroid
        minx, miny, maxx, maxy = part.bounds
        errors.append(
            f"glass piece centred at ({c.x:.2f}, {c.y:.2f}) um (bounding box "
            f"x=[{minx:.2f}, {maxx:.2f}], y=[{miny:.2f}, {maxy:.2f}], area "
            f"{float(part.area):.3g} um^2) is FLOATING in the final material map: "
            f"no chain of glass contact (tolerance {tol:g} um) connects it to the "
            f"outer jacket. Typical causes: a nested tube sitting inside another "
            f"tube's air lumen instead of touching its wall, or a later air element "
            f"that erased this tube's contact. Plot it (python dataset/hcf_plot.py) "
            f"and attach it."
        )
    return errors


# --------------------------------------------------------------------------- #
# FLOATING-AIR rule (final material map)
# --------------------------------------------------------------------------- #

def floating_air_errors(fiber) -> list:
    """Every ``material="air"`` element must bound glass — the dual of the rule above.

    An air element whose whole footprint sits inside air changes nothing: it opens
    no glass-air interface, so the mode never sees it and the FEM meshes the same
    cross-section it would have meshed without it. It is not a hole — a hole is
    defined by the glass around it, and this one has none.

    What it DOES change is the design key, which hashes the element list rather
    than the painted material map. Scattering inert air circles through the core
    is therefore a way to re-run an already-evaluated geometry past the duplicate
    gate, burning a stage to reproduce a number the ledger already has. That is
    the reason this rule is an ERROR rather than a warning.

    Contact is measured against the FINAL glass, so the legitimate idiom of
    painting a glass disc and then hollowing it with an explicit air lumen passes:
    that lumen's boundary IS the tube wall. Tangency counts as contact, at the
    same ``ATTACH_TOL_POLY_UM`` the floating-glass rule uses, because a
    polygonised circle tangent to another can miss it by a fraction of the
    sagitta.
    """
    try:
        air_region, fiber_domain, _ = _replay_paint(fiber)
    except _PaintError as exc:
        return [str(exc)]
    except ImportError as exc:  # pragma: no cover - Shapely is a hard dependency
        return [f"cannot run final-material floating-air check: {exc}"]

    glass = fiber_domain.difference(air_region)
    if not glass.is_valid:
        glass = glass.buffer(0)
    if glass.is_empty:
        # Nothing is glass, so everything "floats". The design's real problem is
        # that it has no structure at all, and attachment_errors /
        # tube_presence_errors say so; a second complaint here would bury it.
        return []

    tol = ATTACH_TOL_POLY_UM
    errors = []
    for idx, element in enumerate(fiber.elements):
        material = (
            fiber._get_element_material(element)
            if hasattr(fiber, "_get_element_material")
            else getattr(element, "material", "glass")
        )
        if material != "air":
            continue
        try:
            paint = element.to_shapely()
            if not paint.is_valid:
                paint = paint.buffer(0)
            paint = paint.intersection(fiber_domain)
        except Exception as exc:
            return [
                f"cannot reconstruct the footprint of air element #{idx} "
                f"({type(element).__name__}): {exc}"
            ]
        if paint.is_empty:
            # Entirely outside the fiber; outer_cladding_errors owns that.
            continue
        gap = float(paint.distance(glass))
        if gap <= tol:
            continue
        c = paint.centroid
        errors.append(
            f"air {type(element).__name__} #{idx} centred at ({c.x:.2f}, {c.y:.2f}) um "
            f"is FLOATING in air: the nearest glass in the final material map is "
            f"{gap:.3f} um away (tolerance {tol:g} um), so this element opens no "
            f"glass-air interface and changes nothing about the cross-section that "
            f"is solved. Either move it against the glass it is meant to open, or "
            f"delete it. Adding inert air holes is not a way past the duplicate-"
            f"design gate: change parameter VALUES or the topology instead. Plot it "
            f"with python dataset/hcf_plot.py."
        )
    return errors


# --------------------------------------------------------------------------- #
# Tube-presence rule
# --------------------------------------------------------------------------- #

def tube_presence_errors(fiber) -> list:
    """Require a real glass membrane in the final painted material map.

    The simulator starts with solid glass and applies ``fiber.elements`` in
    order, with later elements overwriting earlier ones. Counting glass
    primitives therefore gives the wrong answer: a Ring in the default glass
    jacket is a no-op, and a solid glass Circle is a rod/spoke rather than a
    tube. Instead this check reproduces the painter semantics across the full
    fiber domain and examines the topology of the *final* air region. The
    largest air Circle remains the declared cladding void used to distinguish
    tube lumens from unrelated air holes in the jacket.

    A qualifying tube has:

    * a meaningful secondary air component (its lumen) lying substantially in
      the declared hollow region and not merely cut off by a glass bar; and
    * a central air component containing the cladding-void center (the main
      hollow core) separated from that lumen by a positive glass membrane.

    The positive gap between those components is the surviving glass
    membrane. Consequently solid spokes, outside/tangent glass-on-glass
    shapes, opened walls, and lumens filled by later overlays cannot satisfy
    the rule.

    A tube FUSED into the cladding wall qualifies, including one embedded
    deeper than its own wall thickness — its far wall then merges into the
    jacket and its lumen is clipped by the cladding inner wall, but the
    membrane that seals the lumen off from the core survives, which is what
    the rule is about.
    """

    leaves, _, _ = flatten_elements(fiber.elements)
    air_circles = [
        el
        for el in leaves
        if isinstance(el, Circle) and getattr(el, "material", "") == "air"
    ]
    if not air_circles:
        # attachment_errors reports the missing air-core-first construction.
        return []

    wall_circle = max(air_circles, key=lambda el: float(el.r))
    wx, wy, wr = (
        float(wall_circle.cx),
        float(wall_circle.cy),
        float(wall_circle.r),
    )
    wall_source_idx = None
    for top_idx, top_element in enumerate(fiber.elements):
        top_leaves, _, _ = flatten_elements([top_element])
        if any(
            isinstance(leaf, Circle)
            and getattr(leaf, "material", "") == "air"
            and math.isclose(float(leaf.cx), wx, abs_tol=1e-12)
            and math.isclose(float(leaf.cy), wy, abs_tol=1e-12)
            and math.isclose(float(leaf.r), wr, abs_tol=1e-12)
            for leaf in top_leaves
        ):
            wall_source_idx = top_idx
            break
    if wall_source_idx is None:
        return [
            "cannot identify the top-level painter element that supplies the "
            "largest material='air' Circle"
        ]

    try:
        from shapely.geometry import GeometryCollection, Point
        from shapely.ops import unary_union

        polygon_parts = _polygon_parts
        try:
            air_region, _, broad_paint = _replay_paint(fiber, wall_source_idx)
        except _PaintError as exc:
            return [str(exc)]

        components = [
            part
            for part in polygon_parts(air_region)
            if float(part.area) >= MIN_ANTIRESONANT_LUMEN_AREA_UM2
        ]

        boundary_tol = max(MIN_MEMBRANE_UM, OUTER_TOL_UM)
        wall_center = Point(wx, wy)
        main_air = [part for part in components if part.covers(wall_center)]
        broad_geometry = (
            broad_paint if broad_paint is not None else GeometryCollection()
        )
        broad_parts = [
            part
            for part in polygon_parts(broad_geometry)
            if part.covers(wall_center)
        ]
        if not broad_parts:
            return [
                "cannot identify the actual painted largest-air-Circle boundary "
                "for final-material anti-resonant wall analysis"
            ]
        broad_disk = max(broad_parts, key=lambda part: float(part.area))
        broad_boundary = broad_disk.boundary

        def shared_broad_arc_length(component) -> float:
            """Length of exterior segments inherited from the broad-air wall.

            GEOS may perturb a boundary by a few ulps during sequential
            differences, so exact line intersection can collapse a genuine
            shared arc to a Point. Endpoints+midpoint proximity recognises the
            inherited straight polygon segments while a true tangent/crossing
            still contributes zero length.
            """
            geom_eps = max(1e-7, 1e-9 * wr)
            coords = list(component.exterior.coords)
            shared = 0.0
            for start, end in zip(coords, coords[1:]):
                midpoint = (
                    0.5 * (start[0] + end[0]),
                    0.5 * (start[1] + end[1]),
                )
                probes = (start, midpoint, end)
                if all(
                    Point(px, py).distance(broad_boundary) <= geom_eps
                    for px, py in probes
                ):
                    shared += math.hypot(end[0] - start[0], end[1] - start[1])
            return shared

        # Distinguish a tube lumen from a slice of the core cut off by a glass
        # bar. Both are air components separated from the main hollow region by
        # glass, so the discriminator is WHAT BOUNDS THEM: a tube lumen is
        # enclosed by its own wall and at most clipped by the cladding inner
        # wall, while a bar lobe is mostly the cladding inner wall itself.
        #
        # The threshold is not fitted. A lobe cut from a disk by a straight bar
        # is a circular segment, and a circular arc is always longer than its
        # chord, so its inherited-boundary fraction always exceeds 0.5 — for a
        # bar anywhere across the core, measured 0.51-0.61. A tube lumen sits far
        # below: 0.00 when it stays inside the wall, rising only to ~0.32 for a
        # tube fused 5 um into the cladding. MAX_BROAD_ARC_FRACTION splits them.
        #
        # This deliberately ACCEPTS a tube embedded deeper than its own wall
        # thickness, whose far wall merges into the jacket and whose lumen is
        # therefore clipped by the cladding inner wall. That is a real
        # anti-resonant structure — a pocket in the cladding wall, still sealed
        # off from the core by a surviving membrane — and rejecting it was a
        # false positive. The membrane check below remains the real gate.
        #
        # Require at least 10% of the component area to lie in the declared
        # hollow region so unrelated jacket voids cannot qualify.
        lumens = []
        for part in components:
            if part.covers(wall_center):
                continue
            overlap_area = float(part.intersection(broad_disk).area)
            overlap_fraction = overlap_area / max(float(part.area), 1e-30)
            shared_fraction = shared_broad_arc_length(part) / max(
                float(part.exterior.length), 1e-30
            )
            if (
                overlap_area >= MIN_ANTIRESONANT_LUMEN_AREA_UM2
                and overlap_fraction >= 0.1
                and shared_fraction <= MAX_BROAD_ARC_FRACTION
            ):
                lumens.append(part)
        if main_air and lumens:
            main_region = unary_union(main_air)
            for lumen in lumens:
                membrane = float(lumen.distance(main_region))
                if membrane > boundary_tol:
                    return []
    except ImportError as exc:  # pragma: no cover - Shapely is a hard dependency
        return [f"cannot run final-material anti-resonant wall check: {exc}"]

    detail = ""
    if "components" in locals():
        detail = (
            f" Final air map has {len(components)} meaningful component(s), "
            f"including {len(lumens)} enclosed lumen candidate(s)."
        )
    return [
        f"no effective anti-resonant glass membrane survives in the final material "
        f"map associated with the declared cladding void (r={wr:g} um). A valid "
        f"tube must "
        f"enclose an air lumen and separate it from the central hollow core "
        f"with a positive surviving glass wall.{detail} "
        f"Glass-on-glass Rings, solid glass spokes/Circles, merely tangent or "
        f"outside elements, "
        f"and walls erased by later overlays do not count."
    ]


# --------------------------------------------------------------------------- #
# Outer-cladding rules
# --------------------------------------------------------------------------- #

def _leaf_max_radius(el) -> float:
    """Farthest distance from the origin reached by a Circle/Ring/Polygon leaf."""

    if isinstance(el, Circle):
        return math.hypot(el.cx, el.cy) + float(el.r)
    if isinstance(el, Ring):
        return math.hypot(el.cx, el.cy) + float(el.r_outer)
    if isinstance(el, Polygon):
        return max((math.hypot(px, py) for px, py in el.vertices), default=0.0)
    return 0.0


def outer_cladding_errors(fiber) -> list:
    """Fabrication + cost rules on the outer cladding (all hard ERRORs).

    1. No glass may lie beyond the fiber's ``outer_radius`` R.
    2. The solid glass jacket — the annulus between the outermost ``air``
       feature and R — must be **at least** ``MIN_OUTER_WALL_UM`` thick. Glass
       IS the default background out to R, so it suffices to forbid air
       intrusion into ``[R - MIN_OUTER_WALL_UM, R]``; glass there is fine. A
       real drawn fiber needs an intact structural jacket.
    3. That same jacket must be **at most** ``MAX_OUTER_WALL_UM`` thick. Glass
       beyond the structural minimum is inert — it guides nothing — but it is
       still meshed and solved, and the cost grows with the domain area. A
       design that leaves a wide glass margin is paying for empty domain, so the
       fix is to shrink ``outer_radius`` onto the structure rather than to let
       the structure float inside an oversized disc.

    Rules 2 and 3 bound the SAME quantity, the jacket thickness
    ``R - max(radial reach of any air leaf)``. Rule 2 is reported per offending
    element (so you know which feature breached), rule 3 on the aggregate.

    All distances use the leaf's max radial reach. Returns human-readable
    error strings (empty = rules satisfied).
    """
    R = float(getattr(fiber, "outer_radius", 0.0) or 0.0)
    if R <= 0.0:
        return []  # no defined outer boundary — cannot locate the cladding

    if MAX_OUTER_WALL_UM < MIN_OUTER_WALL_UM:
        return [
            f"task misconfigured: HCF_MAX_OUTER_WALL_UM={MAX_OUTER_WALL_UM:g} um is "
            f"below HCF_MIN_OUTER_WALL_UM={MIN_OUTER_WALL_UM:g} um, so no jacket "
            f"thickness can satisfy both bounds."
        ]

    leaves, _, _ = flatten_elements(fiber.elements)
    wall = MIN_OUTER_WALL_UM
    inner = R - wall
    errors = []

    for idx, el in enumerate(leaves):
        mat = getattr(el, "material", "")
        rmax = _leaf_max_radius(el)
        if mat in ("glass", "silica") and rmax > R + OUTER_TOL_UM:
            errors.append(
                f"glass {type(el).__name__} #{idx} reaches r={rmax:.3f} um, OUTSIDE "
                f"the outer cladding radius R={R:g} um. No glass may lie beyond the "
                f"cladding — move or shrink it inside R (or, if this task allows a "
                f"larger domain, raise outer_radius; see --rules)."
            )

    if inner > 0.0:
        for idx, el in enumerate(leaves):
            mat = getattr(el, "material", "")
            rmax = _leaf_max_radius(el)
            if mat == "air" and rmax > inner + OUTER_TOL_UM:
                errors.append(
                    f"air {type(el).__name__} #{idx} reaches r={rmax:.3f} um, breaching "
                    f"the protected outer cladding shell [{inner:g}, {R:g}] um. The "
                    f"outermost {wall:g} um must stay solid glass (the unetchable "
                    f"structural jacket) — keep air features inside r={inner:g} um."
                )
    else:
        errors.append(
            f"outer_radius R={R:g} um is smaller than the minimum outer wall "
            f"{wall:g} um — there is no room for a structural glass jacket."
        )

    # Jacket must not be thicker than the maximum. Skipped when the design has no
    # air at all — attachment_errors already reports that as the real problem,
    # and a second complaint here would only obscure it.
    air_reach = [
        _leaf_max_radius(el)
        for el in leaves
        if getattr(el, "material", "") == "air"
    ]
    if air_reach:
        jacket = R - max(air_reach)
        if jacket > MAX_OUTER_WALL_UM + OUTER_TOL_UM:
            errors.append(
                f"the solid glass jacket is {jacket:.3f} um thick (outermost air "
                f"feature reaches r={max(air_reach):.3f} um, R={R:g} um), EXCEEDING the "
                f"{MAX_OUTER_WALL_UM:g} um maximum (HCF_MAX_OUTER_WALL_UM). Glass beyond "
                f"the structural minimum guides nothing but is still meshed and solved, "
                f"so this design pays for inert domain. Shrink outer_radius to within "
                f"[{MIN_OUTER_WALL_UM:g}, {MAX_OUTER_WALL_UM:g}] um of your outermost air "
                f"feature, or enlarge the structure to fill the domain you asked for."
            )
    return errors


# --------------------------------------------------------------------------- #
# Rules documentation (`--rules`)
# --------------------------------------------------------------------------- #

UNIVERSAL_RULES_DOC = f"""\
These constraints are checked by `python dataset/hcf_validate.py` before any
evaluation. An ERROR means the design is never simulated — it costs you a stage
without producing a score, so validate before every evaluation.

UNIVERSAL RULES (true of every fiber in this task family)

1. Supported primitives [ERROR]
   Emit only Circle / Ring / Polygon. There are no CSG wrappers in this task:
   bake transforms into coordinates instead. Any other element type is rejected
   here AND by the FEM mesher, so nothing is ever silently dropped. Use
   dataset/geometry_helpers.py or generate your own vertices for a Polygon.

2. Well-formed shapes [ERROR]
   Finite coordinates, positive radii, r_inner < r_outer, at least 3 polygon
   vertices, no self-intersection. OVERLAP IS NOT AN ERROR: overlapping is how
   you paint, and later elements win.

3. Tube attachment [ERROR]
   Every glass tube must touch another tube or the cladding inner wall, and every
   contact chain must ultimately anchor at the wall. Two tubes holding hands in
   mid-air still fail — a free-standing tube cannot be drawn in a real preform.
   Nested tubes tangent to their parent's inner surface count as attached.
   Tolerance {ATTACH_TOL_UM:g} um for circles/rings and {ATTACH_TOL_POLY_UM:g} um for polygons
   (HCF_ATTACH_TOL_UM / HCF_ATTACH_TOL_POLY_UM).
   This is ALSO checked on the FINAL painted material map: every piece of glass
   left after paint order is applied must connect to the outer jacket through
   glass contact (within {ATTACH_TOL_POLY_UM:g} um). A nested tube placed inside another tube's air
   lumen without touching its wall, or a tube whose contact a later air element
   erased, is FLOATING and rejected — however the primitives were drawn.
   The same holds for AIR, the other way round: every material="air" element must
   touch glass in the final map (within {ATTACH_TOL_POLY_UM:g} um). An air circle floating inside
   air opens no glass-air interface, so it changes nothing that is solved — it is
   not a hole, because a hole is defined by the glass around it. Painting a glass
   disc and then hollowing it with an explicit air lumen is fine: that lumen's
   boundary IS the tube wall. Scattering inert air holes to make an
   already-evaluated geometry look new is rejected here, not at the ledger.

4. Effective anti-resonant wall [ERROR]
   The FINAL painted material map must contain at least one enclosed air lumen
   separated from the main hollow core by a surviving glass membrane. This is
   semantic, not a count of objects: a Ring drawn on the default-glass jacket, a
   solid glass spoke, a merely tangent element, and a wall erased by a later
   overlay all fail. Fusing a tube into the cladding wall is fine at any depth —
   even deep enough that its far wall merges into the jacket — as long as a
   membrane still seals its lumen off from the core.

5. Outer cladding [ERROR]
   (a) No glass beyond outer_radius R — nothing pokes out of the fiber.
   (b) The jacket must be at least {MIN_OUTER_WALL_UM:g} um thick: every material="air" feature must
   fit inside r = R - {MIN_OUTER_WALL_UM:g} um, leaving the shell [R-{MIN_OUTER_WALL_UM:g}, R] solid. That is the
   unetchable structural jacket (HCF_MIN_OUTER_WALL_UM).
   (c) The jacket must be at most {MAX_OUTER_WALL_UM:g} um thick: your outermost air feature must
   reach at least r = R - {MAX_OUTER_WALL_UM:g} um (HCF_MAX_OUTER_WALL_UM).

   Together these bound ONE quantity: the jacket thickness, R minus the radius
   your outermost air feature reaches, must land in [{MIN_OUTER_WALL_UM:g}, {MAX_OUTER_WALL_UM:g}] um. Below the
   minimum the fiber has no structural jacket and could not be drawn. Above the
   maximum you are simulating inert glass — it guides nothing, yet it is still
   meshed and solved, so you pay runtime for empty domain. Size outer_radius to
   your structure rather than parking a small structure inside a large disc.

6. Duplicate design [ERROR]
   Every evaluated geometry is fingerprinted by a hash of its GEOMETRY.
   Re-evaluating an unchanged geometry is rejected.
   Editing comments or docstrings does not make a design new; neither does
   changing a solver setting. Change parameter VALUES or the topology.

These rules are about STRUCTURE. What your geometry costs to simulate, and what
makes a FEM model fragile, is a separate briefing:
`python dataset/fem_geometry.py --explain`.
"""


# --------------------------------------------------------------------------- #
# The rule table
# --------------------------------------------------------------------------- #

#: ``(report_key, check)`` for every universal rule. ``hcf_validate.validate()``
#: iterates this, so adding a rule is one line here plus one paragraph in
#: UNIVERSAL_RULES_DOC — no caller changes, no test changes.
UNIVERSAL_CHECKS = (
    ("tube_attachment", attachment_errors),
    ("floating_glass", floating_glass_errors),
    ("floating_air", floating_air_errors),
    ("missing_tube", tube_presence_errors),
    ("outer_cladding", outer_cladding_errors),
)
