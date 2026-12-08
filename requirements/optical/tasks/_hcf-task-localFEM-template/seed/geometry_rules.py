"""Variant-specific geometry constraints: the whole-fiber radius band.

CONTRACT (do not change these names; hcf_validate.py and the contract tests
depend on them)

    RULES_VERSION: str                    identifies this constraint set.
    rules_doc() -> str                    what `hcf_validate.py --rules` prints.
    geometry_errors(fiber) -> list[str]   hard rejections; [] means "passes".
    geometry_warnings(fiber) -> list[str] advisory; never blocks an evaluation.

Universal rules (attachment, membrane, jacket) live in _lib/geometry_checks.py.
Copied from tasks/fullComsol-dual-0911/seed/geometry_rules.py.
"""

from __future__ import annotations

import math
import os


RULES_VERSION = "outer-radius-band-40-62.5-v1"


def _bounds() -> tuple[float, float]:
    return (
        float(os.environ.get("HCF_WALL_OUTER_RAD_MIN", "40.0")),
        float(os.environ.get("HCF_WALL_OUTER_RAD_MAX", "62.5")),
    )


def rules_doc() -> str:
    low, high = _bounds()
    return f"""Whole-fiber radius constraint (hard ERROR)

``fiber.outer_radius`` must lie in the inclusive interval [{low:g}, {high:g}]
um. Override the bounds with HCF_WALL_OUTER_RAD_MIN and
HCF_WALL_OUTER_RAD_MAX. This bounds the FEM domain and prevents a design
from reducing loss merely by growing without limit; all air/glass features
must also obey the universal outer-jacket rules."""


def geometry_errors(fiber) -> list[str]:
    low, high = _bounds()
    if not all(math.isfinite(x) for x in (low, high)) or low <= 0 or high < low:
        return [
            "task misconfigured: HCF_WALL_OUTER_RAD_MIN/MAX must be finite, "
            f"positive, and ordered (got [{low!r}, {high!r}])."
        ]
    radius = float(getattr(fiber, "outer_radius", 0.0) or 0.0)
    if not math.isfinite(radius):
        return [f"outer_radius must be finite, got {radius!r}."]
    if radius < low - 1e-9:
        return [
            f"outer_radius={radius:g} um is below the {low:g} um minimum; "
            "raise outer_radius or HCF_WALL_OUTER_RAD_MIN."
        ]
    if radius > high + 1e-9:
        return [
            f"outer_radius={radius:g} um exceeds the {high:g} um maximum; "
            "shrink the design or raise HCF_WALL_OUTER_RAD_MAX deliberately."
        ]
    return []


def geometry_warnings(fiber) -> list[str]:
    return []
