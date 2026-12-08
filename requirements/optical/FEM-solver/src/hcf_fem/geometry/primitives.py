"""
Geometric primitives for hollow-core fiber cross-section definition.

This module defines the basic building blocks for fiber geometry:
circles, rings, and polygons.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Tuple, List
import numpy as np

# Material types.
# "doped_core" is a raised-index solid core (e.g. Ge-doped silica) for modelling
# solid-core fibers such as standard single-mode fiber (SMF). Its index is
# n_glass(λ) + HollowCoreFiber.core_index_delta.
MaterialType = Literal["air", "glass", "silica", "doped_core"]


class GeometryElement(ABC):
    """Abstract base class for all geometry elements."""

    @abstractmethod
    def contains_point(self, x: float, y: float) -> bool:
        """Check if a point is inside this geometry element."""
        pass

    @abstractmethod
    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box as (x_min, y_min, x_max, y_max)."""
        pass

    @abstractmethod
    def to_shapely(self):
        """Convert to shapely geometry for boolean operations."""
        pass

    @abstractmethod
    def to_dict(self) -> dict:
        """Serialize to dictionary for JSON export."""
        pass


@dataclass
class Circle(GeometryElement):
    """
    A circular geometry element.

    Attributes:
        cx: X coordinate of center
        cy: Y coordinate of center
        r: Radius
        material: Material type ("air", "glass", or "silica")
    """

    cx: float
    cy: float
    r: float
    material: MaterialType = "air"

    def __post_init__(self):
        if self.r <= 0:
            raise ValueError(f"Radius must be positive, got {self.r}")

    def contains_point(self, x: float, y: float) -> bool:
        """Check if point (x, y) is inside the circle."""
        return (x - self.cx) ** 2 + (y - self.cy) ** 2 <= self.r ** 2

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        return (
            self.cx - self.r,
            self.cy - self.r,
            self.cx + self.r,
            self.cy + self.r,
        )

    def to_shapely(self):
        """Convert to shapely Point buffered to circle."""
        from shapely.geometry import Point

        return Point(self.cx, self.cy).buffer(self.r)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "type": "Circle",
            "cx": self.cx,
            "cy": self.cy,
            "r": self.r,
            "material": self.material,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Circle":
        """Deserialize from dictionary."""
        return cls(
            cx=data["cx"],
            cy=data["cy"],
            r=data["r"],
            material=data.get("material", "air"),
        )


@dataclass
class Ring(GeometryElement):
    """
    A ring (annular) geometry element.

    Attributes:
        cx: X coordinate of center
        cy: Y coordinate of center
        r_inner: Inner radius
        r_outer: Outer radius
        material: Material type for the ring area
    """

    cx: float
    cy: float
    r_inner: float
    r_outer: float
    material: MaterialType = "glass"

    def __post_init__(self):
        if self.r_inner <= 0:
            raise ValueError(f"Inner radius must be positive, got {self.r_inner}")
        if self.r_outer <= self.r_inner:
            raise ValueError(
                f"Outer radius ({self.r_outer}) must be greater than inner radius ({self.r_inner})"
            )

    @property
    def thickness(self) -> float:
        """Wall thickness of the ring."""
        return self.r_outer - self.r_inner

    def contains_point(self, x: float, y: float) -> bool:
        """Check if point (x, y) is inside the ring."""
        dist_sq = (x - self.cx) ** 2 + (y - self.cy) ** 2
        return self.r_inner ** 2 <= dist_sq <= self.r_outer ** 2

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        return (
            self.cx - self.r_outer,
            self.cy - self.r_outer,
            self.cx + self.r_outer,
            self.cy + self.r_outer,
        )

    def to_shapely(self):
        """Convert to shapely geometry (outer circle minus inner circle)."""
        from shapely.geometry import Point

        outer = Point(self.cx, self.cy).buffer(self.r_outer)
        inner = Point(self.cx, self.cy).buffer(self.r_inner)
        return outer.difference(inner)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "type": "Ring",
            "cx": self.cx,
            "cy": self.cy,
            "r_inner": self.r_inner,
            "r_outer": self.r_outer,
            "material": self.material,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Ring":
        """Deserialize from dictionary."""
        return cls(
            cx=data["cx"],
            cy=data["cy"],
            r_inner=data["r_inner"],
            r_outer=data["r_outer"],
            material=data.get("material", "glass"),
        )


@dataclass
class Polygon(GeometryElement):
    """
    A polygonal geometry element.

    Attributes:
        vertices: List of (x, y) tuples defining the polygon vertices
        material: Material type
    """

    vertices: List[Tuple[float, float]]
    material: MaterialType = "glass"

    def __post_init__(self):
        if len(self.vertices) < 3:
            raise ValueError(
                f"Polygon must have at least 3 vertices, got {len(self.vertices)}"
            )

    def contains_point(self, x: float, y: float) -> bool:
        """Check if point (x, y) is inside the polygon using ray casting."""
        n = len(self.vertices)
        inside = False
        j = n - 1

        for i in range(n):
            xi, yi = self.vertices[i]
            xj, yj = self.vertices[j]

            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i

        return inside

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        return (min(xs), min(ys), max(xs), max(ys))

    def to_shapely(self):
        """Convert to shapely Polygon."""
        from shapely.geometry import Polygon as ShapelyPolygon

        return ShapelyPolygon(self.vertices)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "type": "Polygon",
            "vertices": self.vertices,
            "material": self.material,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Polygon":
        """Deserialize from dictionary."""
        return cls(
            vertices=[tuple(v) for v in data["vertices"]],
            material=data.get("material", "glass"),
        )
