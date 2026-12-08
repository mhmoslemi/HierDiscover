"""
Boolean and transformation operations for geometry elements.

This module provides operations like Union, Subtract, Intersect,
and transformations like Rotate and Array_Polar.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np

from hcf_fem.geometry.primitives import GeometryElement


@dataclass
class Union(GeometryElement):
    """
    Union of multiple geometry elements.

    The resulting geometry contains all points that are in any of the elements.
    """

    elements: List[GeometryElement]

    def contains_point(self, x: float, y: float) -> bool:
        """Point is inside if it's inside any element."""
        return any(elem.contains_point(x, y) for elem in self.elements)

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box enclosing all elements."""
        if not self.elements:
            return (0, 0, 0, 0)

        bounds = [elem.get_bounds() for elem in self.elements]
        return (
            min(b[0] for b in bounds),
            min(b[1] for b in bounds),
            max(b[2] for b in bounds),
            max(b[3] for b in bounds),
        )

    def to_shapely(self):
        """Convert to shapely geometry."""
        from shapely.ops import unary_union

        return unary_union([elem.to_shapely() for elem in self.elements])

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "type": "Union",
            "elements": [elem.to_dict() for elem in self.elements],
        }


@dataclass
class Subtract(GeometryElement):
    """
    Subtraction of tool geometry from base geometry.

    The resulting geometry contains points that are in base but not in tool.
    """

    base: GeometryElement
    tool: GeometryElement

    def contains_point(self, x: float, y: float) -> bool:
        """Point is inside if it's in base but not in tool."""
        return self.base.contains_point(x, y) and not self.tool.contains_point(x, y)

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box of base element."""
        return self.base.get_bounds()

    def to_shapely(self):
        """Convert to shapely geometry."""
        return self.base.to_shapely().difference(self.tool.to_shapely())

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "type": "Subtract",
            "base": self.base.to_dict(),
            "tool": self.tool.to_dict(),
        }


@dataclass
class Intersect(GeometryElement):
    """
    Intersection of multiple geometry elements.

    The resulting geometry contains points that are in all elements.
    """

    elements: List[GeometryElement]

    def contains_point(self, x: float, y: float) -> bool:
        """Point is inside if it's inside all elements."""
        return all(elem.contains_point(x, y) for elem in self.elements)

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box (conservative estimate)."""
        if not self.elements:
            return (0, 0, 0, 0)

        bounds = [elem.get_bounds() for elem in self.elements]
        return (
            max(b[0] for b in bounds),
            max(b[1] for b in bounds),
            min(b[2] for b in bounds),
            min(b[3] for b in bounds),
        )

    def to_shapely(self):
        """Convert to shapely geometry."""
        if not self.elements:
            return None

        result = self.elements[0].to_shapely()
        for elem in self.elements[1:]:
            result = result.intersection(elem.to_shapely())
        return result

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "type": "Intersect",
            "elements": [elem.to_dict() for elem in self.elements],
        }


@dataclass
class Rotate(GeometryElement):
    """
    Rotation of a geometry element around a center point.

    Attributes:
        element: The geometry element to rotate
        angle: Rotation angle in radians
        center: Center of rotation (default: origin)
    """

    element: GeometryElement
    angle: float  # radians
    center: Tuple[float, float] = (0.0, 0.0)

    def _rotate_point(self, x: float, y: float) -> Tuple[float, float]:
        """Rotate a point around the center (inverse transform for containment)."""
        cx, cy = self.center
        cos_a, sin_a = np.cos(-self.angle), np.sin(-self.angle)
        dx, dy = x - cx, y - cy
        return (
            cx + dx * cos_a - dy * sin_a,
            cy + dx * sin_a + dy * cos_a,
        )

    def contains_point(self, x: float, y: float) -> bool:
        """Check containment by inverse rotating the point."""
        rx, ry = self._rotate_point(x, y)
        return self.element.contains_point(rx, ry)

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box (conservative estimate)."""
        from shapely import affinity

        rotated = affinity.rotate(
            self.element.to_shapely(),
            np.degrees(self.angle),
            origin=self.center,
        )
        return rotated.bounds

    def to_shapely(self):
        """Convert to shapely geometry."""
        from shapely import affinity

        return affinity.rotate(
            self.element.to_shapely(),
            np.degrees(self.angle),
            origin=self.center,
        )

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "type": "Rotate",
            "element": self.element.to_dict(),
            "angle": self.angle,
            "center": self.center,
        }


@dataclass
class Array_Polar(GeometryElement):
    """
    Create a polar array of a geometry element.

    Creates multiple copies of an element arranged in a circle.

    Attributes:
        element: The geometry element to replicate
        count: Number of copies
        center: Center of the polar array
        start_angle: Starting angle in radians (default: 0)
    """

    element: GeometryElement
    count: int
    center: Tuple[float, float] = (0.0, 0.0)
    start_angle: float = 0.0

    def __post_init__(self):
        if self.count < 1:
            raise ValueError(f"Count must be at least 1, got {self.count}")

    @property
    def angle_step(self) -> float:
        """Angular spacing between copies."""
        return 2 * np.pi / self.count

    def _get_rotated_elements(self) -> List[Rotate]:
        """Get list of rotated elements."""
        elements = []
        for i in range(self.count):
            angle = self.start_angle + i * self.angle_step
            elements.append(Rotate(self.element, angle, self.center))
        return elements

    def generate(self) -> List[Rotate]:
        """Return the expanded list of rotated child elements.

        Public API used by visualization modules to iterate over
        the individual elements that make up this polar array.
        """
        return self._get_rotated_elements()

    def contains_point(self, x: float, y: float) -> bool:
        """Point is inside if it's inside any rotated copy."""
        return any(elem.contains_point(x, y) for elem in self._get_rotated_elements())

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box enclosing all copies."""
        bounds = [elem.get_bounds() for elem in self._get_rotated_elements()]
        return (
            min(b[0] for b in bounds),
            min(b[1] for b in bounds),
            max(b[2] for b in bounds),
            max(b[3] for b in bounds),
        )

    def to_shapely(self):
        """Convert to shapely geometry."""
        from shapely.ops import unary_union

        return unary_union([elem.to_shapely() for elem in self._get_rotated_elements()])

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "type": "Array_Polar",
            "element": self.element.to_dict(),
            "count": self.count,
            "center": self.center,
            "start_angle": self.start_angle,
        }
