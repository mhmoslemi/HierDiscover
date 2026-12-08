"""
Hollow-core fiber representation and utilities.

This module provides the main HollowCoreFiber class that combines
geometry elements into a complete fiber cross-section definition.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np

from hcf_fem.geometry.primitives import GeometryElement, MaterialType


def _vectorized_contains(element: GeometryElement, points: np.ndarray) -> np.ndarray:
    """Return a 1-D boolean mask for an N×2 *points* array.

    Uses numpy broadcasting for Circle/Ring and matplotlib's C-optimized
    ``Path.contains_points`` for Polygon, giving ~100× speedup over the
    per-pixel Python loop.
    """
    from hcf_fem.geometry.primitives import Circle, Ring, Polygon
    from hcf_fem.geometry.operations import (
        Array_Polar, Rotate, Union, Subtract, Intersect,
    )

    if isinstance(element, Circle):
        dx = points[:, 0] - element.cx
        dy = points[:, 1] - element.cy
        return dx ** 2 + dy ** 2 <= element.r ** 2

    if isinstance(element, Ring):
        dx = points[:, 0] - element.cx
        dy = points[:, 1] - element.cy
        dist_sq = dx ** 2 + dy ** 2
        return (dist_sq >= element.r_inner ** 2) & (dist_sq <= element.r_outer ** 2)

    if isinstance(element, Polygon):
        from matplotlib.path import Path as MplPath
        path = MplPath(element.vertices, closed=True)
        return path.contains_points(points)

    if isinstance(element, Rotate):
        cx, cy = element.center
        cos_a = np.cos(-element.angle)
        sin_a = np.sin(-element.angle)
        dx = points[:, 0] - cx
        dy = points[:, 1] - cy
        rotated_pts = np.column_stack([
            cx + dx * cos_a - dy * sin_a,
            cy + dx * sin_a + dy * cos_a,
        ])
        return _vectorized_contains(element.element, rotated_pts)

    if isinstance(element, Array_Polar):
        mask = np.zeros(len(points), dtype=bool)
        for rot_elem in element._get_rotated_elements():
            mask |= _vectorized_contains(rot_elem, points)
        return mask

    if isinstance(element, Union):
        mask = np.zeros(len(points), dtype=bool)
        for sub in element.elements:
            mask |= _vectorized_contains(sub, points)
        return mask

    if isinstance(element, Subtract):
        return _vectorized_contains(element.base, points) & ~_vectorized_contains(
            element.tool, points
        )

    if isinstance(element, Intersect):
        mask = np.ones(len(points), dtype=bool)
        for sub in element.elements:
            mask &= _vectorized_contains(sub, points)
        return mask

    # Fallback: per-point Python loop (should not happen for known types)
    return np.array(
        [element.contains_point(p[0], p[1]) for p in points], dtype=bool
    )


@dataclass
class HollowCoreFiber:
    """
    Complete hollow-core fiber cross-section definition.

    Attributes:
        outer_radius: Outer radius of the fiber (typically 62.5 um for standard fiber)
        elements: List of geometry elements defining the internal structure
        core_radius: Radius of the hollow core (if not explicitly defined)
        cladding_material: Material of the cladding region
        metadata: Additional metadata (name, description, etc.)
    """

    outer_radius: float
    elements: List[GeometryElement] = field(default_factory=list)
    core_radius: Optional[float] = None
    cladding_material: MaterialType = "glass"
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Index step (Δn) added to the glass index for "doped_core" regions, used to
    # model solid raised-index cores (e.g. SMF). 0.0 => no doped core (HCF).
    core_index_delta: float = 0.0

    def __post_init__(self):
        if self.outer_radius <= 0:
            raise ValueError(f"Outer radius must be positive, got {self.outer_radius}")

        if self.core_radius is not None and self.core_radius <= 0:
            raise ValueError(f"Core radius must be positive, got {self.core_radius}")

        if self.core_radius is not None and self.core_radius >= self.outer_radius:
            raise ValueError(
                f"Core radius ({self.core_radius}) must be less than "
                f"outer radius ({self.outer_radius})"
            )

    @property
    def name(self) -> str:
        """Get fiber name from metadata."""
        return self.metadata.get("name", "unnamed")

    @name.setter
    def name(self, value: str):
        """Set fiber name in metadata."""
        self.metadata["name"] = value

    def add_element(self, element: GeometryElement) -> "HollowCoreFiber":
        """Add a geometry element to the fiber."""
        self.elements.append(element)
        return self

    def get_material_at(self, x: float, y: float) -> MaterialType:
        """
        Determine the material at a given point.

        Checks elements in reverse order (last added has priority),
        then falls back to cladding material. Handles composite elements
        like Array_Polar by recursively finding the base element's material.
        """
        # Check if outside fiber
        if x**2 + y**2 > self.outer_radius**2:
            return "air"

        # Check elements in reverse order
        for element in reversed(self.elements):
            if element.contains_point(x, y):
                return self._get_element_material(element)

        # Default to cladding
        return self.cladding_material

    def _get_element_material(self, element: GeometryElement) -> MaterialType:
        """
        Get the material of an element, handling composite elements.

        For composite elements (Array_Polar, Rotate, Union, etc.),
        recursively find the base element's material.
        """
        # Direct material attribute
        if hasattr(element, "material"):
            return element.material

        # Array_Polar or Rotate: get material from base element
        if hasattr(element, "element"):
            return self._get_element_material(element.element)

        # Union or Intersect: get material from first element
        if hasattr(element, "elements") and element.elements:
            return self._get_element_material(element.elements[0])

        # Subtract: get material from base
        if hasattr(element, "base"):
            return self._get_element_material(element.base)

        # Default fallback
        return self.cladding_material

    def to_image(
        self,
        resolution: int = 256,
        margin: float = 1.1,
    ) -> np.ndarray:
        """
        Render the fiber cross-section to a binary image.

        Uses vectorized numpy operations for Circle/Ring and
        matplotlib's C-optimized ``Path.contains_points`` for Polygon
        elements, making it orders of magnitude faster than per-pixel
        Python loops for polygon-heavy topologies.

        Args:
            resolution: Image resolution (pixels per side)
            margin: Margin factor beyond outer radius

        Returns:
            2D numpy array with material indices (0=air, 1=glass)
        """
        size = self.outer_radius * margin
        x = np.linspace(-size, size, resolution)
        y = np.linspace(-size, size, resolution)
        X, Y = np.meshgrid(x, y)
        points = np.column_stack([X.ravel(), Y.ravel()])

        # Start: outside fiber = air, inside fiber = cladding material
        r_sq = X.ravel() ** 2 + Y.ravel() ** 2
        cladding_value = 0.0 if self.cladding_material == "air" else 1.0
        image_flat = np.where(
            r_sq <= self.outer_radius ** 2, cladding_value, 0.0
        ).astype(np.float32)

        # Apply elements in order (later elements overwrite earlier)
        for element in self.elements:
            mask = _vectorized_contains(element, points)
            material = self._get_element_material(element)
            value = 0.0 if material == "air" else 1.0
            image_flat[mask] = value

        return image_flat.reshape(resolution, resolution)

    def to_dict(self) -> dict:
        """Serialize to dictionary for JSON export."""
        return {
            "outer_radius": self.outer_radius,
            "core_radius": self.core_radius,
            "cladding_material": self.cladding_material,
            "core_index_delta": self.core_index_delta,
            "elements": [elem.to_dict() for elem in self.elements],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HollowCoreFiber":
        """Deserialize from dictionary."""
        from hcf_fem.geometry.primitives import Circle, Ring, Polygon

        # Element type mapping
        type_map = {
            "Circle": Circle,
            "Ring": Ring,
            "Polygon": Polygon,
        }

        elements = []
        for elem_data in data.get("elements", []):
            elem_type = elem_data.get("type")
            if elem_type in type_map:
                elements.append(type_map[elem_type].from_dict(elem_data))

        return cls(
            outer_radius=data["outer_radius"],
            elements=elements,
            core_radius=data.get("core_radius"),
            cladding_material=data.get("cladding_material", "glass"),
            metadata=data.get("metadata", {}),
            core_index_delta=data.get("core_index_delta", 0.0),
        )

    def __repr__(self) -> str:
        return (
            f"HollowCoreFiber(name={self.name!r}, "
            f"outer_radius={self.outer_radius}, "
            f"n_elements={len(self.elements)})"
        )
