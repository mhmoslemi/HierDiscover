"""
Parameterized topology generators for common hollow-core fiber structures.

This module provides factory functions for creating standard HCF topologies
like simple tubular, nested tubular (NANF), kagome, etc.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import numpy as np

from hcf_fem.geometry.primitives import Circle, Ring
from hcf_fem.geometry.operations import Array_Polar
from hcf_fem.geometry.fiber import HollowCoreFiber


class TopologyGenerator(ABC):
    """Abstract base class for topology generators."""

    @abstractmethod
    def generate(self) -> HollowCoreFiber:
        """Generate a HollowCoreFiber instance."""
        pass

    @abstractmethod
    def to_params(self) -> Dict[str, Any]:
        """Export parameters as dictionary."""
        pass

    @classmethod
    @abstractmethod
    def from_params(cls, params: Dict[str, Any]) -> "TopologyGenerator":
        """Create generator from parameter dictionary."""
        pass


@dataclass
class SimpleTubular(TopologyGenerator):
    """
    Simple tubular anti-resonant fiber generator.

    A ring of thin-walled tubes surrounding a hollow core.

    CORRECT STRUCTURE (from outside to inside):
    1. Solid glass cladding (outer region)
    2. Jacket tube (thin glass ring) at inner edge of cladding
    3. Air core region (where tubes float) - THIS IS AIR, NOT GLASS!
    4. Glass tubes with air inside arranged around the core

    Attributes:
        core_radius: Radius of the hollow core (um)
        n_tubes: Number of cladding tubes
        tube_radius: Outer radius of each tube (um)
        wall_thickness: Wall thickness of tubes (um)
        tube_gap: Gap between adjacent tubes (um), auto-calculated if None
        jacket_inner_radius: Inner radius of jacket tube (um), auto-calculated if None
        jacket_thickness: Thickness of jacket tube wall (um)
        outer_radius: Fiber outer radius (um)
    """

    core_radius: float = 15.0
    n_tubes: int = 6
    tube_radius: float = 5.0
    wall_thickness: float = 0.5
    tube_gap: Optional[float] = None
    jacket_inner_radius: Optional[float] = None
    jacket_thickness: float = 1.0
    outer_radius: float = 62.5

    def __post_init__(self):
        # Validate parameters
        if self.core_radius <= 0:
            raise ValueError(f"Core radius must be positive, got {self.core_radius}")
        if self.n_tubes < 3:
            raise ValueError(f"Need at least 3 tubes, got {self.n_tubes}")
        if self.tube_radius <= self.wall_thickness:
            raise ValueError(
                f"Tube radius ({self.tube_radius}) must be greater than "
                f"wall thickness ({self.wall_thickness})"
            )
        # Auto-calculate jacket inner radius if not specified
        if self.jacket_inner_radius is None:
            self.jacket_inner_radius = self.core_radius + 2 * self.tube_radius + 1.0

    @property
    def tube_center_radius(self) -> float:
        """Radial distance from fiber center to tube centers."""
        return self.core_radius + self.tube_radius

    @property
    def inner_tube_radius(self) -> float:
        """Inner radius of tubes (air region)."""
        return self.tube_radius - self.wall_thickness

    def generate(self) -> HollowCoreFiber:
        """Generate the simple tubular fiber structure with correct air/glass placement."""
        # IMPORTANT: cladding_material="air" so the core region defaults to AIR
        fiber = HollowCoreFiber(
            outer_radius=self.outer_radius,
            core_radius=self.core_radius,
            cladding_material="air",  # KEY: Core region is AIR, not glass!
            metadata={
                "name": f"SimpleTubular_{self.n_tubes}tube",
                "topology": "simple_tubular",
                "params": self.to_params(),
            },
        )

        # 1. Add outer glass cladding (solid glass ring)
        jacket_outer_radius = self.jacket_inner_radius + self.jacket_thickness
        cladding = Ring(
            cx=0, cy=0,
            r_inner=jacket_outer_radius,
            r_outer=self.outer_radius,
            material="glass",
        )
        fiber.add_element(cladding)

        # 2. Add jacket tube (thin glass ring)
        jacket = Ring(
            cx=0, cy=0,
            r_inner=self.jacket_inner_radius,
            r_outer=jacket_outer_radius,
            material="glass",
        )
        fiber.add_element(jacket)

        # 3. Core region is AIR by default (cladding_material="air")
        # Tubes float in this air region

        # 4. Create tubes (glass wall with air inside)
        tube_wall = Ring(
            cx=self.tube_center_radius,
            cy=0,
            r_inner=self.inner_tube_radius,
            r_outer=self.tube_radius,
            material="glass",
        )
        tube_air = Circle(
            cx=self.tube_center_radius,
            cy=0,
            r=self.inner_tube_radius,
            material="air",
        )

        # Create polar array of tubes
        tube_walls_array = Array_Polar(tube_wall, count=self.n_tubes, center=(0, 0))
        tube_airs_array = Array_Polar(tube_air, count=self.n_tubes, center=(0, 0))

        fiber.add_element(tube_walls_array)
        fiber.add_element(tube_airs_array)

        return fiber

    def to_params(self) -> Dict[str, Any]:
        """Export parameters as dictionary."""
        return {
            "topology": "simple_tubular",
            "core_radius": self.core_radius,
            "n_tubes": self.n_tubes,
            "tube_radius": self.tube_radius,
            "wall_thickness": self.wall_thickness,
            "tube_gap": self.tube_gap,
            "jacket_inner_radius": self.jacket_inner_radius,
            "jacket_thickness": self.jacket_thickness,
            "outer_radius": self.outer_radius,
        }

    def to_free_form(self) -> "FreeFormTopology":
        """Convert this SimpleTubular to a FreeFormTopology for open-space mutation.

        Expands the azimuthally symmetric tube arrangement into explicit
        individual TubeDefinition objects so each tube can be independently
        mutated by the evolution engine.
        """
        tubes = []
        ring_radius = self.tube_center_radius
        for i in range(self.n_tubes):
            angle = 2 * np.pi * i / self.n_tubes
            cx = ring_radius * np.cos(angle)
            cy = ring_radius * np.sin(angle)
            tubes.append(TubeDefinition(
                cx=cx,
                cy=cy,
                outer_radius=self.tube_radius,
                wall_thickness=self.wall_thickness,
            ))
        return FreeFormTopology(
            core_radius=self.core_radius,
            tubes=tubes,
            azimuthal_symmetry=None,
            outer_radius=self.outer_radius,
        )

    @classmethod
    def from_params(cls, params: Dict[str, Any]) -> "SimpleTubular":
        """Create generator from parameter dictionary."""
        return cls(
            core_radius=params.get("core_radius", 15.0),
            n_tubes=params.get("n_tubes", 6),
            tube_radius=params.get("tube_radius", 5.0),
            wall_thickness=params.get("wall_thickness", 0.5),
            tube_gap=params.get("tube_gap"),
            jacket_inner_radius=params.get("jacket_inner_radius"),
            jacket_thickness=params.get("jacket_thickness", 1.0),
            outer_radius=params.get("outer_radius", 62.5),
        )


@dataclass
class NestedTubular(TopologyGenerator):
    """
    Nested Antiresonant Nodeless Fiber (NANF) generator.

    Each cladding tube contains a smaller nested tube for enhanced guidance.

    CORRECT STRUCTURE (from outside to inside):
    1. Solid glass cladding (outer region)
    2. Jacket tube (thin glass ring) at inner edge of cladding
    3. Air core region (where tubes float) - THIS IS AIR, NOT GLASS!
    4. Tube sets arranged around the core, each containing:
       - Outer tube (glass ring with air inside)
       - Nested inner tube (glass ring with air inside)

    Attributes:
        core_radius: Radius of the hollow core (um)
        n_tubes: Number of outer cladding tubes
        outer_tube_radius: Outer radius of main tubes (um)
        outer_wall_thickness: Wall thickness of main tubes (um)
        inner_tube_radius: Outer radius of nested tubes (um)
        inner_wall_thickness: Wall thickness of nested tubes (um)
        nesting_depth: How far the nested tube extends into outer tube
        jacket_inner_radius: Inner radius of jacket tube (um), auto-calculated if None
        jacket_thickness: Thickness of jacket tube wall (um)
        outer_radius: Fiber outer radius (um)
    """

    core_radius: float = 15.0
    n_tubes: int = 6
    outer_tube_radius: float = 7.0
    outer_wall_thickness: float = 0.5
    inner_tube_radius: float = 3.0
    inner_wall_thickness: float = 0.4
    nesting_depth: float = 0.5  # fraction of outer tube inner radius
    jacket_inner_radius: Optional[float] = None
    jacket_thickness: float = 1.0
    outer_radius: float = 62.5
    # Glass-fusion overlap at the two contact points (um). 0 (default) keeps the legacy
    # exact-tangency construction. Positive values push the outer tube INTO the jacket
    # and the nested tube INTO the outer tube's far wall by this amount, converting the
    # zero-measure tangent contacts into small fused glass necks (neck width ~ 2*sqrt(2*R*delta))
    # like a real drawn fiber. Rationale: exact tangency is a mesh/boolean pathology for the
    # body-fitted FEM solver -- it artificially SEALS the pocket->jacket radiation channel and
    # fragments the core mode (confirmed root cause; see
    # docs/design/leaky_mode_solver_methods.md sec 7.4.3). NOTE: the confinement loss depends
    # on the fusion size (the neck conducts light from the antiresonant wall into the jacket),
    # so treat this as a fabrication parameter, not a numerical knob.
    # DEFAULT = 0.15 um (2026-07-05): fused by default so the design loop's multi-tube
    # evaluations no longer hit the tangency pathology (measured working range 0.1-0.3;
    # delta <~ 0.03 falls back into the pathology). Set 0.0 explicitly to reproduce the
    # legacy exact-tangency geometry.
    fuse_overlap_um: float = 0.15

    def __post_init__(self):
        if self.core_radius <= 0:
            raise ValueError(f"Core radius must be positive, got {self.core_radius}")
        if self.n_tubes < 3:
            raise ValueError(f"Need at least 3 tubes, got {self.n_tubes}")
        if self.fuse_overlap_um < 0:
            raise ValueError(
                f"fuse_overlap_um must be >= 0, got {self.fuse_overlap_um}"
            )
        max_fuse = min(
            self.outer_wall_thickness, self.inner_wall_thickness, self.jacket_thickness
        )
        if self.fuse_overlap_um >= max_fuse:
            raise ValueError(
                f"fuse_overlap_um ({self.fuse_overlap_um}) must be smaller than the "
                f"thinnest involved wall ({max_fuse}) so tube bores stay clear of the "
                f"overlapped glass"
            )
        # Auto-calculate jacket inner radius if not specified
        if self.jacket_inner_radius is None:
            self.jacket_inner_radius = self.core_radius + 2 * self.outer_tube_radius + 1.0

    @property
    def outer_tube_center_radius(self) -> float:
        """Radial distance from fiber center to outer tube centers."""
        return self.core_radius + self.outer_tube_radius

    @property
    def outer_tube_inner_radius(self) -> float:
        """Inner radius of outer tubes."""
        return self.outer_tube_radius - self.outer_wall_thickness

    @property
    def inner_tube_inner_radius(self) -> float:
        """Inner radius of nested tubes."""
        return self.inner_tube_radius - self.inner_wall_thickness

    def generate(self) -> HollowCoreFiber:
        """Generate the nested tubular (NANF) fiber structure with correct air/glass placement."""
        # IMPORTANT: cladding_material="air" so the core region defaults to AIR
        fiber = HollowCoreFiber(
            outer_radius=self.outer_radius,
            core_radius=self.core_radius,
            cladding_material="air",  # KEY: Core region is AIR, not glass!
            metadata={
                "name": f"NANF_{self.n_tubes}tube",
                "topology": "nested_tubular",
                "params": self.to_params(),
            },
        )

        # 1. Add outer glass cladding (solid glass ring)
        jacket_outer_radius = self.jacket_inner_radius + self.jacket_thickness
        cladding = Ring(
            cx=0, cy=0,
            r_inner=jacket_outer_radius,
            r_outer=self.outer_radius,
            material="glass",
        )
        fiber.add_element(cladding)

        # 2. Add jacket tube (thin glass ring)
        jacket = Ring(
            cx=0, cy=0,
            r_inner=self.jacket_inner_radius,
            r_outer=jacket_outer_radius,
            material="glass",
        )
        fiber.add_element(jacket)

        # 3. Core region is AIR by default (cladding_material="air")
        # Tubes float in this air region

        # 4. Add tube sets
        # MANUFACTURING CONSTRAINT: All contact points on CLADDING side
        # Outer tube touches jacket, nested tube touches outer on same side
        # (fuse_overlap_um > 0 converts both tangent contacts into fused glass necks;
        # see the attribute docstring / leaky_mode_solver_methods.md sec 7.4.3)

        # Outer tube position: outer edge touches (or fuses into) the jacket inner wall
        outer_cx = self.jacket_inner_radius - self.outer_tube_radius + self.fuse_overlap_um

        # Create outer tube (glass wall)
        outer_wall = Ring(
            cx=outer_cx,
            cy=0,
            r_inner=self.outer_tube_inner_radius,
            r_outer=self.outer_tube_radius,
            material="glass",
        )

        # Outer tube air region
        outer_air = Circle(
            cx=outer_cx,
            cy=0,
            r=self.outer_tube_inner_radius,
            material="air",
        )

        # Nested tube position: outer edge touches (or fuses into) the outer tube inner
        # wall on the CLADDING side. Contact at outer_cx + outer_tube_inner_radius.
        nested_cx = (
            outer_cx
            + self.outer_tube_inner_radius
            - self.inner_tube_radius
            + self.fuse_overlap_um
        )

        # Nested tube (glass wall)
        nested_wall = Ring(
            cx=nested_cx,
            cy=0,
            r_inner=self.inner_tube_inner_radius,
            r_outer=self.inner_tube_radius,
            material="glass",
        )

        # Nested tube air
        nested_air = Circle(
            cx=nested_cx,
            cy=0,
            r=self.inner_tube_inner_radius,
            material="air",
        )

        # Create polar arrays
        outer_walls_array = Array_Polar(outer_wall, count=self.n_tubes, center=(0, 0))
        outer_airs_array = Array_Polar(outer_air, count=self.n_tubes, center=(0, 0))
        nested_walls_array = Array_Polar(nested_wall, count=self.n_tubes, center=(0, 0))
        nested_airs_array = Array_Polar(nested_air, count=self.n_tubes, center=(0, 0))

        fiber.add_element(outer_walls_array)
        fiber.add_element(outer_airs_array)
        fiber.add_element(nested_walls_array)
        fiber.add_element(nested_airs_array)

        return fiber

    def to_params(self) -> Dict[str, Any]:
        """Export parameters as dictionary."""
        return {
            "topology": "nested_tubular",
            "core_radius": self.core_radius,
            "n_tubes": self.n_tubes,
            "outer_tube_radius": self.outer_tube_radius,
            "outer_wall_thickness": self.outer_wall_thickness,
            "inner_tube_radius": self.inner_tube_radius,
            "inner_wall_thickness": self.inner_wall_thickness,
            "nesting_depth": self.nesting_depth,
            "jacket_inner_radius": self.jacket_inner_radius,
            "jacket_thickness": self.jacket_thickness,
            "outer_radius": self.outer_radius,
            "fuse_overlap_um": self.fuse_overlap_um,
        }

    def to_free_form(self) -> "FreeFormTopology":
        """Convert this NestedTubular to a FreeFormTopology for open-space mutation.

        Each outer tube is placed at its computed position and contains one
        nested tube positioned on the cladding side (matching the generate()
        geometry).  The result uses explicit coordinates so each tube and
        nested tube can be independently mutated.
        """
        tubes = []
        # Outer tube center: outer edge touches (or fuses into) the jacket inner wall
        outer_cx_base = (
            self.jacket_inner_radius - self.outer_tube_radius + self.fuse_overlap_um
        )
        # Nested tube center within the outer tube (cladding side)
        nested_cx_base = (
            outer_cx_base
            + self.outer_tube_inner_radius
            - self.inner_tube_radius
            + self.fuse_overlap_um
        )

        for i in range(self.n_tubes):
            angle = 2 * np.pi * i / self.n_tubes
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)

            outer_cx = outer_cx_base * cos_a
            outer_cy = outer_cx_base * sin_a
            nested_cx = nested_cx_base * cos_a
            nested_cy = nested_cx_base * sin_a

            nested_tube = TubeDefinition(
                cx=nested_cx,
                cy=nested_cy,
                outer_radius=self.inner_tube_radius,
                wall_thickness=self.inner_wall_thickness,
            )
            tubes.append(TubeDefinition(
                cx=outer_cx,
                cy=outer_cy,
                outer_radius=self.outer_tube_radius,
                wall_thickness=self.outer_wall_thickness,
                nested_tubes=[nested_tube],
            ))

        return FreeFormTopology(
            core_radius=self.core_radius,
            tubes=tubes,
            azimuthal_symmetry=None,
            outer_radius=self.outer_radius,
        )

    @classmethod
    def from_params(cls, params: Dict[str, Any]) -> "NestedTubular":
        """Create generator from parameter dictionary."""
        return cls(
            core_radius=params.get("core_radius", 15.0),
            n_tubes=params.get("n_tubes", 6),
            outer_tube_radius=params.get("outer_tube_radius", 7.0),
            outer_wall_thickness=params.get("outer_wall_thickness", 0.5),
            inner_tube_radius=params.get("inner_tube_radius", 3.0),
            inner_wall_thickness=params.get("inner_wall_thickness", 0.4),
            nesting_depth=params.get("nesting_depth", 0.5),
            jacket_inner_radius=params.get("jacket_inner_radius"),
            jacket_thickness=params.get("jacket_thickness", 1.0),
            outer_radius=params.get("outer_radius", 62.5),
        )


@dataclass
class DoubleNestedTubular(TopologyGenerator):
    """
    Double Nested Antiresonant Nodeless Fiber (DNANF) generator.

    State-of-the-art structure achieving 0.08-0.174 dB/km loss.
    Each cladding element consists of three nested tubes (large, middle, small).

    CORRECT STRUCTURE (from outside to inside):
    1. Solid glass cladding (outer region)
    2. Jacket tube (thin glass ring) at inner edge of cladding
    3. Air core region (where the tube sets float) - THIS IS AIR, NOT GLASS!
    4. Tube sets arranged around the core, each containing:
       - Large tube (glass ring with air inside)
       - Middle tube nested inside large (glass ring with air inside)
       - Small tube nested inside middle (glass ring with air inside)

    Reference: Jasion et al., OFC 2022 - "0.174 dB/km Hollow Core DNANF"

    Attributes:
        core_radius: Radius of the hollow core (um)
        n_sets: Number of tube sets (typically 5-6)
        large_tube_radius: Outer radius of large (outermost) tubes (um)
        large_wall_thickness: Wall thickness of large tubes (um)
        middle_tube_radius: Outer radius of middle tubes (um)
        middle_wall_thickness: Wall thickness of middle tubes (um)
        small_tube_radius: Outer radius of small (innermost) tubes (um)
        small_wall_thickness: Wall thickness of small tubes (um)
        jacket_inner_radius: Inner radius of jacket tube (um), auto-calculated if None
        jacket_thickness: Thickness of jacket tube wall (um)
        outer_radius: Fiber outer radius (um)
    """

    core_radius: float = 14.0  # ~28um diameter as in paper
    n_sets: int = 5  # 5 sets as in the 0.174 dB/km paper
    large_tube_radius: float = 8.0
    large_wall_thickness: float = 0.37  # Anti-resonance at 1550nm
    middle_tube_radius: float = 5.0
    middle_wall_thickness: float = 0.37
    small_tube_radius: float = 2.5
    small_wall_thickness: float = 0.37
    jacket_inner_radius: Optional[float] = None  # Auto-calculated if None
    jacket_thickness: float = 1.0
    outer_radius: float = 62.5

    def __post_init__(self):
        if self.core_radius <= 0:
            raise ValueError(f"Core radius must be positive, got {self.core_radius}")
        if self.n_sets < 3:
            raise ValueError(f"Need at least 3 sets, got {self.n_sets}")
        # Validate nesting: large > middle > small
        if not (self.large_tube_radius > self.middle_tube_radius > self.small_tube_radius):
            raise ValueError("Tube sizes must be: large > middle > small")

        # Auto-calculate jacket inner radius if not specified
        # Large tube center = jacket_inner_radius - large_tube_radius
        # Large tube must not extend into core, so:
        # large_cx - large_tube_radius >= core_radius
        # jacket_inner_radius - 2*large_tube_radius >= core_radius
        # jacket_inner_radius >= core_radius + 2*large_tube_radius
        if self.jacket_inner_radius is None:
            self.jacket_inner_radius = self.core_radius + 2 * self.large_tube_radius + 0.5

    @property
    def large_tube_center_radius(self) -> float:
        """Radial distance from fiber center to large tube centers."""
        return self.core_radius + self.large_tube_radius

    def generate(self) -> HollowCoreFiber:
        """Generate the DNANF fiber structure with correct air/glass placement."""
        # IMPORTANT: cladding_material="air" so the core region defaults to AIR
        fiber = HollowCoreFiber(
            outer_radius=self.outer_radius,
            core_radius=self.core_radius,
            cladding_material="air",  # KEY: Core region is AIR, not glass!
            metadata={
                "name": f"DNANF_{self.n_sets}set",
                "topology": "double_nested_tubular",
                "params": self.to_params(),
            },
        )

        # 1. Add outer glass cladding (solid glass ring from jacket outer to fiber outer)
        jacket_outer_radius = self.jacket_inner_radius + self.jacket_thickness
        cladding = Ring(
            cx=0, cy=0,
            r_inner=jacket_outer_radius,
            r_outer=self.outer_radius,
            material="glass",
        )
        fiber.add_element(cladding)

        # 2. Add jacket tube (thin glass ring separating cladding from core)
        jacket = Ring(
            cx=0, cy=0,
            r_inner=self.jacket_inner_radius,
            r_outer=jacket_outer_radius,
            material="glass",
        )
        fiber.add_element(jacket)

        # 3. The core region (inside jacket) is AIR by default (cladding_material="air")
        # Tubes float in this air region - the space BETWEEN tubes is AIR!

        # 4. Add tube sets (large -> middle -> small nested)
        # MANUFACTURING CONSTRAINT: All contact points on CLADDING side
        # Large tube touches jacket, nested tubes touch parent on same side
        large_inner = self.large_tube_radius - self.large_wall_thickness
        middle_inner = self.middle_tube_radius - self.middle_wall_thickness
        small_inner = self.small_tube_radius - self.small_wall_thickness

        # Large tube position: outer edge touches jacket inner wall
        large_cx = self.jacket_inner_radius - self.large_tube_radius

        # Large tube (outermost)
        large_wall = Ring(
            cx=large_cx, cy=0,
            r_inner=large_inner,
            r_outer=self.large_tube_radius,
            material="glass",
        )
        large_air = Circle(cx=large_cx, cy=0, r=large_inner, material="air")

        # Middle tube position: outer edge touches large tube inner wall on CLADDING side
        # Contact point at: large_cx + large_inner (toward cladding)
        middle_cx = large_cx + large_inner - self.middle_tube_radius

        middle_wall = Ring(
            cx=middle_cx, cy=0,
            r_inner=middle_inner,
            r_outer=self.middle_tube_radius,
            material="glass",
        )
        middle_air = Circle(cx=middle_cx, cy=0, r=middle_inner, material="air")

        # Small tube position: outer edge touches middle tube inner wall on CLADDING side
        # Contact point at: middle_cx + middle_inner (toward cladding)
        small_cx = middle_cx + middle_inner - self.small_tube_radius

        small_wall = Ring(
            cx=small_cx, cy=0,
            r_inner=small_inner,
            r_outer=self.small_tube_radius,
            material="glass",
        )
        small_air = Circle(cx=small_cx, cy=0, r=small_inner, material="air")

        # Create polar arrays
        fiber.add_element(Array_Polar(large_wall, count=self.n_sets, center=(0, 0)))
        fiber.add_element(Array_Polar(large_air, count=self.n_sets, center=(0, 0)))
        fiber.add_element(Array_Polar(middle_wall, count=self.n_sets, center=(0, 0)))
        fiber.add_element(Array_Polar(middle_air, count=self.n_sets, center=(0, 0)))
        fiber.add_element(Array_Polar(small_wall, count=self.n_sets, center=(0, 0)))
        fiber.add_element(Array_Polar(small_air, count=self.n_sets, center=(0, 0)))

        return fiber

    def to_params(self) -> Dict[str, Any]:
        """Export parameters as dictionary."""
        return {
            "topology": "double_nested_tubular",
            "core_radius": self.core_radius,
            "n_sets": self.n_sets,
            "large_tube_radius": self.large_tube_radius,
            "large_wall_thickness": self.large_wall_thickness,
            "middle_tube_radius": self.middle_tube_radius,
            "middle_wall_thickness": self.middle_wall_thickness,
            "small_tube_radius": self.small_tube_radius,
            "small_wall_thickness": self.small_wall_thickness,
            "jacket_inner_radius": self.jacket_inner_radius,
            "jacket_thickness": self.jacket_thickness,
            "outer_radius": self.outer_radius,
        }

    @classmethod
    def from_params(cls, params: Dict[str, Any]) -> "DoubleNestedTubular":
        """Create generator from parameter dictionary."""
        return cls(
            core_radius=params.get("core_radius", 14.0),
            n_sets=params.get("n_sets", 5),
            large_tube_radius=params.get("large_tube_radius", 8.0),
            large_wall_thickness=params.get("large_wall_thickness", 0.37),
            middle_tube_radius=params.get("middle_tube_radius", 5.0),
            middle_wall_thickness=params.get("middle_wall_thickness", 0.37),
            small_tube_radius=params.get("small_tube_radius", 2.5),
            small_wall_thickness=params.get("small_wall_thickness", 0.37),
            jacket_inner_radius=params.get("jacket_inner_radius"),
            jacket_thickness=params.get("jacket_thickness", 1.0),
            outer_radius=params.get("outer_radius", 62.5),
        )


@dataclass
class ConjoinedTube(TopologyGenerator):
    """
    Conjoined-Tube Negative-Curvature Fiber (CTF) generator.

    Twin or triplet tubes conjoined radially for multiple anti-resonant interfaces.
    Achieves low loss through enhanced mode confinement.

    Reference: Nature Communications (2018) - "Hollow-core conjoined-tube
    negative-curvature fibre with ultralow loss"

    Attributes:
        core_radius: Radius of the hollow core (um)
        n_sets: Number of conjoined tube sets
        outer_tube_radius: Outer radius of outer tube in each set (um)
        inner_tube_radius: Outer radius of inner tube in each set (um)
        wall_thickness: Wall thickness of all tubes (um)
        tube_overlap: How much tubes overlap (fraction of inner tube radius)
        outer_radius: Fiber outer radius (um)
    """

    core_radius: float = 15.0
    n_sets: int = 5  # 5 sets common for CTF
    outer_tube_radius: float = 7.0
    inner_tube_radius: float = 4.0
    wall_thickness: float = 0.5
    tube_overlap: float = 0.3  # Fraction of inner tube that overlaps
    outer_radius: float = 62.5

    def __post_init__(self):
        if self.core_radius <= 0:
            raise ValueError(f"Core radius must be positive, got {self.core_radius}")
        if self.n_sets < 3:
            raise ValueError(f"Need at least 3 sets, got {self.n_sets}")

    @property
    def outer_tube_center_radius(self) -> float:
        """Radial distance from fiber center to outer tube centers."""
        return self.core_radius + self.outer_tube_radius

    def generate(self) -> HollowCoreFiber:
        """Generate the conjoined-tube fiber structure."""
        fiber = HollowCoreFiber(
            outer_radius=self.outer_radius,
            core_radius=self.core_radius,
            metadata={
                "name": f"CTF_{self.n_sets}set",
                "topology": "conjoined_tube",
                "params": self.to_params(),
            },
        )

        # Add hollow core
        core = Circle(0, 0, self.core_radius, material="air")
        fiber.add_element(core)

        # Outer tube (closer to core)
        outer_cx = self.outer_tube_center_radius
        outer_inner = self.outer_tube_radius - self.wall_thickness

        outer_wall = Ring(
            cx=outer_cx, cy=0,
            r_inner=outer_inner,
            r_outer=self.outer_tube_radius,
            material="glass",
        )
        outer_air = Circle(cx=outer_cx, cy=0, r=outer_inner, material="air")

        # Inner tube (conjoined, positioned radially outward)
        # The tubes are conjoined with some overlap
        inner_inner = self.inner_tube_radius - self.wall_thickness
        overlap_distance = self.inner_tube_radius * self.tube_overlap
        inner_cx = outer_cx + self.outer_tube_radius + self.inner_tube_radius - overlap_distance

        inner_wall = Ring(
            cx=inner_cx, cy=0,
            r_inner=inner_inner,
            r_outer=self.inner_tube_radius,
            material="glass",
        )
        inner_air = Circle(cx=inner_cx, cy=0, r=inner_inner, material="air")

        # Create polar arrays
        fiber.add_element(Array_Polar(outer_wall, count=self.n_sets, center=(0, 0)))
        fiber.add_element(Array_Polar(outer_air, count=self.n_sets, center=(0, 0)))
        fiber.add_element(Array_Polar(inner_wall, count=self.n_sets, center=(0, 0)))
        fiber.add_element(Array_Polar(inner_air, count=self.n_sets, center=(0, 0)))

        return fiber

    def to_params(self) -> Dict[str, Any]:
        """Export parameters as dictionary."""
        return {
            "topology": "conjoined_tube",
            "core_radius": self.core_radius,
            "n_sets": self.n_sets,
            "outer_tube_radius": self.outer_tube_radius,
            "inner_tube_radius": self.inner_tube_radius,
            "wall_thickness": self.wall_thickness,
            "tube_overlap": self.tube_overlap,
            "outer_radius": self.outer_radius,
        }

    def to_free_form(self) -> "FreeFormTopology":
        """Convert this ConjoinedTube to a FreeFormTopology for open-space mutation.

        Each conjoined pair (outer + inner tube) is converted to two separate
        TubeDefinition objects at their computed positions so that the
        evolution engine can independently reposition or resize them.
        """
        tubes = []
        overlap_distance = self.inner_tube_radius * self.tube_overlap
        outer_cx_base = self.outer_tube_center_radius
        inner_cx_base = (
            outer_cx_base + self.outer_tube_radius
            + self.inner_tube_radius - overlap_distance
        )

        for i in range(self.n_sets):
            angle = 2 * np.pi * i / self.n_sets
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)

            tubes.append(TubeDefinition(
                cx=outer_cx_base * cos_a,
                cy=outer_cx_base * sin_a,
                outer_radius=self.outer_tube_radius,
                wall_thickness=self.wall_thickness,
            ))
            tubes.append(TubeDefinition(
                cx=inner_cx_base * cos_a,
                cy=inner_cx_base * sin_a,
                outer_radius=self.inner_tube_radius,
                wall_thickness=self.wall_thickness,
            ))

        return FreeFormTopology(
            core_radius=self.core_radius,
            tubes=tubes,
            azimuthal_symmetry=None,
            outer_radius=self.outer_radius,
        )

    @classmethod
    def from_params(cls, params: Dict[str, Any]) -> "ConjoinedTube":
        """Create generator from parameter dictionary."""
        return cls(
            core_radius=params.get("core_radius", 15.0),
            n_sets=params.get("n_sets", 5),
            outer_tube_radius=params.get("outer_tube_radius", 7.0),
            inner_tube_radius=params.get("inner_tube_radius", 4.0),
            wall_thickness=params.get("wall_thickness", 0.5),
            tube_overlap=params.get("tube_overlap", 0.3),
            outer_radius=params.get("outer_radius", 62.5),
        )


@dataclass
class TubeDefinition:
    """
    Definition of a single tube element.

    Allows arbitrary positioning and nesting without predefined topology.

    MANUFACTURING CONSTRAINTS (per US20240230998A9 patent):
    1. Maximum 2 layers of nesting (outer tube + 1 nested inner tube)
    2. Nested tubes must contact parent tube on CLADDING side (away from core center)
    """
    cx: float  # Center x position (um)
    cy: float  # Center y position (um)
    outer_radius: float  # Outer radius (um); circumradius for polygons
    wall_thickness: float  # Wall thickness (um)
    # Optional: nested tubes within this tube
    nested_tubes: Optional[list] = None  # List of TubeDefinition
    shape: str = "circle"  # "circle" | "polygon" | "ellipse" | "d_shape" | "sector" | "spline"
    n_sides: Optional[int] = None  # Polygon edge count (>=3), only for shape="polygon"
    rotation_deg: float = 0.0  # Rotation angle in degrees
    shape_params: Optional[Dict[str, Any]] = None  # Shape-specific parameters

    @property
    def inner_radius(self) -> float:
        return self.outer_radius - self.wall_thickness

    def polygon_vertices(self, use_inner: bool = False) -> list:
        """Return vertices of the regular polygon (outer or inner contour).

        Uses outer_radius as circumradius. Inner contour shrinks by wall_thickness.

        Args:
            use_inner: If True, return inner contour (circumradius reduced by wall_thickness).

        Returns:
            List of (x, y) tuples for the polygon vertices.
        """
        import math

        n = self.n_sides if self.n_sides and self.n_sides >= 3 else 6
        r = self.inner_radius if use_inner else self.outer_radius
        rot = math.radians(self.rotation_deg)
        return [
            (
                self.cx + r * math.cos(2 * math.pi * i / n + rot),
                self.cy + r * math.sin(2 * math.pi * i / n + rot),
            )
            for i in range(n)
        ]

    def shape_vertices(self, use_inner: bool = False) -> list:
        """Return vertices for the tube's cross-section shape.

        Dispatches to the appropriate sampling function based on ``self.shape``.
        For ``"polygon"`` delegates to ``polygon_vertices()``.
        For ``"ellipse"``, ``"d_shape"``, ``"spline"`` uses ``tube_shapes`` module.

        Args:
            use_inner: If True, return inner contour (shrunk by wall_thickness).

        Returns:
            List of (x, y) tuples for the contour vertices.

        Raises:
            ValueError: If shape is ``"circle"`` (uses Ring/Circle, not vertices).
        """
        from hcf_fem.geometry.tube_shapes import (
            sample_d_shape,
            sample_ellipse,
            sample_sector,
            sample_spline,
        )

        sp = self.shape_params or {}

        if self.shape == "polygon":
            return self.polygon_vertices(use_inner)
        elif self.shape == "ellipse":
            return sample_ellipse(
                self.cx, self.cy, self.outer_radius,
                aspect_ratio=sp.get("aspect_ratio", 1.5),
                rotation_deg=self.rotation_deg,
                wall_thickness=self.wall_thickness,
                use_inner=use_inner,
            )
        elif self.shape == "d_shape":
            return sample_d_shape(
                self.cx, self.cy, self.outer_radius,
                flat_fraction=sp.get("flat_fraction", 0.25),
                rotation_deg=self.rotation_deg,
                wall_thickness=self.wall_thickness,
                use_inner=use_inner,
            )
        elif self.shape == "sector":
            return sample_sector(
                self.cx, self.cy, self.outer_radius,
                angle_deg=sp.get("angle_deg", 90.0),
                rotation_deg=self.rotation_deg,
                wall_thickness=self.wall_thickness,
                use_inner=use_inner,
            )
        elif self.shape == "spline":
            return sample_spline(
                self.cx, self.cy, self.outer_radius,
                control_points=sp.get("control_points"),
                rotation_deg=self.rotation_deg,
                wall_thickness=self.wall_thickness,
                use_inner=use_inner,
            )
        else:
            raise ValueError(
                f"circle shape uses Ring+Circle, not vertices; got shape={self.shape!r}"
            )

    def get_nesting_depth(self) -> int:
        """Get the maximum nesting depth of this tube (1 = no nesting)."""
        if not self.nested_tubes:
            return 1
        return 1 + max(t.get_nesting_depth() for t in self.nested_tubes)

    def correct_nested_positions(self, core_center: tuple = (0, 0)) -> "TubeDefinition":
        """
        Correct nested tube positions to comply with manufacturing constraints.

        MANUFACTURING CONSTRAINT: Nested tubes must contact parent tube inner wall
        on the CLADDING side (same azimuthal position as jacket attachment).

        Formula: nested_cx = parent_cx + (parent_inner_radius - nested_outer_radius) * direction
        Where direction is unit vector from core center through parent center (toward cladding).

        Args:
            core_center: Position of fiber core center (default: origin)

        Returns:
            New TubeDefinition with corrected nested positions
        """
        if not self.nested_tubes:
            return self

        # Direction from core center through this tube center (toward cladding)
        dx = self.cx - core_center[0]
        dy = self.cy - core_center[1]
        dist = np.sqrt(dx*dx + dy*dy)
        if dist < 1e-6:
            # Tube at center - use default direction
            dir_x, dir_y = 1.0, 0.0
        else:
            dir_x, dir_y = dx / dist, dy / dist

        corrected_nested = []
        for nested in self.nested_tubes:
            # Position nested tube so it touches parent inner wall on CLADDING side
            # nested outer edge touches parent inner edge on the cladding side
            nested_cx = self.cx + (self.inner_radius - nested.outer_radius) * dir_x
            nested_cy = self.cy + (self.inner_radius - nested.outer_radius) * dir_y

            # Create corrected nested tube (also correct its nested tubes)
            corrected = TubeDefinition(
                cx=nested_cx,
                cy=nested_cy,
                outer_radius=nested.outer_radius,
                wall_thickness=nested.wall_thickness,
                nested_tubes=nested.nested_tubes,
                shape=nested.shape,
                n_sides=nested.n_sides,
                rotation_deg=nested.rotation_deg,
                shape_params=nested.shape_params,
            )
            # Recursively correct positions
            corrected = corrected.correct_nested_positions(core_center)
            corrected_nested.append(corrected)

        return TubeDefinition(
            cx=self.cx,
            cy=self.cy,
            outer_radius=self.outer_radius,
            wall_thickness=self.wall_thickness,
            nested_tubes=corrected_nested,
            shape=self.shape,
            n_sides=self.n_sides,
            rotation_deg=self.rotation_deg,
            shape_params=self.shape_params,
        )

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "cx": self.cx,
            "cy": self.cy,
            "outer_radius": self.outer_radius,
            "wall_thickness": self.wall_thickness,
        }
        if self.nested_tubes:
            result["nested_tubes"] = [t.to_dict() if isinstance(t, TubeDefinition) else t
                                       for t in self.nested_tubes]
        # Only serialize non-circle shape fields (backward compat)
        if self.shape != "circle":
            result["shape"] = self.shape
            if self.shape == "polygon":
                result["n_sides"] = self.n_sides
            result["rotation_deg"] = self.rotation_deg
            if self.shape_params is not None:
                result["shape_params"] = self.shape_params
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TubeDefinition":
        nested = None
        if "nested_tubes" in data and data["nested_tubes"]:
            nested = [cls.from_dict(t) for t in data["nested_tubes"]]

        # Infer shape from LLM-generated keys when explicit "shape" is absent
        shape = data.get("shape", "circle")
        shape_params = data.get("shape_params")
        if shape == "circle" and shape_params is None:
            if "sector_opening_angle" in data:
                shape = "sector"
                shape_params = {"opening_angle": data["sector_opening_angle"]}
            elif "aspect_ratio" in data:
                shape = "ellipse"
                shape_params = {"aspect_ratio": data["aspect_ratio"]}
            elif "flat_fraction" in data:
                shape = "d_shape"
                shape_params = {"flat_fraction": data["flat_fraction"]}

        return cls(
            cx=data["cx"],
            cy=data["cy"],
            outer_radius=data["outer_radius"],
            wall_thickness=data["wall_thickness"],
            nested_tubes=nested,
            shape=shape,
            n_sides=data.get("n_sides"),
            rotation_deg=data.get("rotation_deg", 0.0),
            shape_params=shape_params,
        )


@dataclass
class ConstraintViolationRecord:
    """
    Record of a constraint violation detected and corrected.

    Used for Stage 2 training data - records what the LLM proposed vs
    what was corrected for manufacturing compliance.
    """
    constraint_id: str  # e.g., "MC002"
    constraint_name: str  # e.g., "Nested Tube Contact Point Alignment"
    tube_index: int  # Which tube was affected
    nested_index: Optional[int]  # Which nested tube (if applicable)
    original_value: Dict[str, Any]  # Original LLM-proposed values
    corrected_value: Dict[str, Any]  # Auto-corrected values
    description: str  # Human-readable description of the correction

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "constraint_id": self.constraint_id,
            "constraint_name": self.constraint_name,
            "tube_index": self.tube_index,
            "nested_index": self.nested_index,
            "original_value": self.original_value,
            "corrected_value": self.corrected_value,
            "description": self.description,
        }


@dataclass
class FreeFormTopology(TopologyGenerator):
    """
    Free-form topology generator allowing arbitrary tube arrangements.

    This enables the LLM to generate truly novel structures by specifying
    individual tube positions, sizes, and nesting relationships.

    The LLM can define:
    - Arbitrary number of tubes at any position
    - Arbitrary nesting depth (not limited to 1, 2, or 3 levels)
    - Asymmetric arrangements
    - Novel configurations like:
      - Partial nesting (tube only partially inside another)
      - Offset nested tubes
      - Non-uniform tube sizes
      - Clusters of small tubes

    Example usage:
    ```python
    topology = FreeFormTopology(
        core_radius=15.0,
        tubes=[
            TubeDefinition(cx=20, cy=0, outer_radius=7, wall_thickness=0.37,
                          nested_tubes=[
                              TubeDefinition(cx=17, cy=0, outer_radius=3, wall_thickness=0.37)
                          ]),
            # ... more tubes
        ],
        azimuthal_symmetry=6,  # Replicate pattern 6 times (optional)
    )
    ```

    Constraint Violation Tracking (for Stage 2 training):
    - `constraint_violations` attribute stores all detected violations
    - Each violation records original vs corrected values
    - Use `get_constraint_violations()` to retrieve for training data
    """

    core_radius: float = 15.0
    tubes: list = None  # List of TubeDefinition or dicts
    azimuthal_symmetry: Optional[int] = None  # If set, replicate tubes N times around center
    outer_radius: float = 62.5
    description: str = ""  # LLM can describe the novel structure
    enforce_manufacturing_constraints: bool = True  # Auto-correct for manufacturability

    # Constraint violation tracking for Stage 2 training data
    constraint_violations: List["ConstraintViolationRecord"] = field(default_factory=list)

    def __post_init__(self):
        if self.tubes is None:
            self.tubes = []
        # Convert dicts to TubeDefinition
        self.tubes = [
            TubeDefinition.from_dict(t) if isinstance(t, dict) else t
            for t in self.tubes
        ]

        if self.enforce_manufacturing_constraints:
            self._validate_and_correct_manufacturing_constraints()

    def _validate_and_correct_manufacturing_constraints(self):
        """
        Validate and auto-correct designs to comply with manufacturing constraints.

        MANUFACTURING CONSTRAINTS (per US20240230998A9 patent):
        1. Maximum 2 layers of nesting (outer tube + 1 nested inner tube)
        2. Nested tubes must contact parent tube on CLADDING side
        3. Nested tubes must fit inside parent tubes (no overlap)
        4. Multiple nested tubes within same parent must not overlap each other

        Violations are tracked in self.constraint_violations for Stage 2 training.

        Raises:
            ValueError: If constraints cannot be satisfied
        """
        import logging
        logger = logging.getLogger(__name__)

        # Clear any previous violations
        self.constraint_violations = []

        corrected_tubes = []
        for i, tube in enumerate(self.tubes):
            # Check nesting depth constraint (max 2 layers) - MC001
            depth = tube.get_nesting_depth()
            if depth > 2:
                self.constraint_violations.append(ConstraintViolationRecord(
                    constraint_id="MC001",
                    constraint_name="Nesting Depth Limit",
                    tube_index=i,
                    nested_index=None,
                    original_value={"nesting_depth": depth},
                    corrected_value={"nesting_depth": "CANNOT_FIX"},
                    description=f"Tube {i} has nesting depth {depth}, exceeds manufacturing limit of 2."
                ))
                logger.warning(
                    "MC001: Tube %d nesting depth %d exceeds limit of 2 — "
                    "recording penalty instead of rejecting", i, depth,
                )

            # Validate nested tubes fit inside parent - MC004
            if tube.nested_tubes:
                for j, nested in enumerate(tube.nested_tubes):
                    # Nested tube outer radius must be less than parent inner radius
                    if nested.outer_radius >= tube.inner_radius:
                        self.constraint_violations.append(ConstraintViolationRecord(
                            constraint_id="MC004",
                            constraint_name="Size Hierarchy",
                            tube_index=i,
                            nested_index=j,
                            original_value={
                                "nested_outer_radius": nested.outer_radius,
                                "parent_inner_radius": tube.inner_radius
                            },
                            corrected_value={"status": "CANNOT_FIX"},
                            description=f"Nested tube outer_radius ({nested.outer_radius:.2f}) >= parent inner_radius ({tube.inner_radius:.2f})"
                        ))
                        logger.warning(
                            "MC004: Tube %d nested %d size hierarchy violated — "
                            "recording penalty instead of rejecting", i, j,
                        )

                # Check for overlap between multiple nested tubes in same parent - MC003/MC006
                if len(tube.nested_tubes) > 1:
                    for j in range(len(tube.nested_tubes)):
                        for k in range(j + 1, len(tube.nested_tubes)):
                            n1, n2 = tube.nested_tubes[j], tube.nested_tubes[k]
                            dist = np.sqrt((n1.cx - n2.cx)**2 + (n1.cy - n2.cy)**2)
                            min_dist = n1.outer_radius + n2.outer_radius
                            if dist < min_dist:
                                self.constraint_violations.append(ConstraintViolationRecord(
                                    constraint_id="MC006",
                                    constraint_name="Tube Containment",
                                    tube_index=i,
                                    nested_index=j,
                                    original_value={
                                        "tube_j_position": (n1.cx, n1.cy),
                                        "tube_k_position": (n2.cx, n2.cy),
                                        "distance": dist,
                                        "min_required": min_dist
                                    },
                                    corrected_value={"status": "CANNOT_FIX"},
                                    description=f"Nested tubes {j} and {k} overlap (distance={dist:.2f}, min required={min_dist:.2f})"
                                ))
                                logger.warning(
                                    "MC006: Tube %d nested tubes %d and %d overlap — "
                                    "recording penalty instead of rejecting", i, j, k,
                                )

            # Auto-correct nested tube positions to be on cladding side - MC002
            corrected_tube = tube.correct_nested_positions(core_center=(0, 0))

            # Track and log if position was corrected
            if tube.nested_tubes:
                for j, (orig, corr) in enumerate(zip(tube.nested_tubes, corrected_tube.nested_tubes)):
                    if abs(orig.cx - corr.cx) > 0.01 or abs(orig.cy - corr.cy) > 0.01:
                        # Record the violation (was auto-corrected)
                        violation = ConstraintViolationRecord(
                            constraint_id="MC002",
                            constraint_name="Nested Tube Contact Point Alignment",
                            tube_index=i,
                            nested_index=j,
                            original_value={
                                "cx": orig.cx,
                                "cy": orig.cy,
                            },
                            corrected_value={
                                "cx": corr.cx,
                                "cy": corr.cy,
                            },
                            description=(
                                f"Position corrected from ({orig.cx:.2f}, {orig.cy:.2f}) to "
                                f"({corr.cx:.2f}, {corr.cy:.2f}) for cladding-side contact"
                            )
                        )
                        self.constraint_violations.append(violation)

                        logger.info(
                            f"Tube {i} nested {j}: corrected position from "
                            f"({orig.cx:.2f}, {orig.cy:.2f}) to ({corr.cx:.2f}, {corr.cy:.2f}) "
                            f"for cladding-side contact (manufacturing constraint MC002)"
                        )

            corrected_tubes.append(corrected_tube)

        self.tubes = corrected_tubes

    def _add_tube_recursive(
        self,
        fiber: HollowCoreFiber,
        tube: TubeDefinition,
        parent_angle: float = 0,
    ):
        """Recursively add a tube and its nested tubes."""
        from hcf_fem.geometry.primitives import Polygon

        # Apply rotation if using azimuthal symmetry
        cx = tube.cx
        cy = tube.cy

        if tube.shape in ("ellipse", "d_shape", "sector", "spline"):
            outer_verts = tube.shape_vertices(use_inner=False)
            inner_verts = tube.shape_vertices(use_inner=True)
            wall = Polygon(vertices=outer_verts, material="glass")
            air = Polygon(vertices=inner_verts, material="air")
        elif tube.shape == "polygon" and tube.n_sides and tube.n_sides >= 3:
            outer_verts = tube.polygon_vertices(use_inner=False)
            inner_verts = tube.polygon_vertices(use_inner=True)
            wall = Polygon(vertices=outer_verts, material="glass")
            air = Polygon(vertices=inner_verts, material="air")
        else:
            # Standard circular tube
            wall = Ring(
                cx=cx, cy=cy,
                r_inner=tube.inner_radius,
                r_outer=tube.outer_radius,
                material="glass",
            )
            air = Circle(cx=cx, cy=cy, r=tube.inner_radius, material="air")

        if self.azimuthal_symmetry and self.azimuthal_symmetry > 1:
            fiber.add_element(Array_Polar(wall, count=self.azimuthal_symmetry, center=(0, 0)))
            fiber.add_element(Array_Polar(air, count=self.azimuthal_symmetry, center=(0, 0)))
        else:
            fiber.add_element(wall)
            fiber.add_element(air)

        # Recursively add nested tubes
        if tube.nested_tubes:
            for nested in tube.nested_tubes:
                self._add_tube_recursive(fiber, nested, parent_angle)

    def generate(self) -> HollowCoreFiber:
        """Generate the free-form fiber structure."""
        fiber = HollowCoreFiber(
            outer_radius=self.outer_radius,
            core_radius=self.core_radius,
            metadata={
                "name": f"FreeForm_{len(self.tubes)}tube",
                "topology": "free_form",
                "description": self.description,
                "params": self.to_params(),
            },
        )

        # Add hollow core
        core = Circle(0, 0, self.core_radius, material="air")
        fiber.add_element(core)

        # Add all tubes
        for tube in self.tubes:
            self._add_tube_recursive(fiber, tube)

        return fiber

    def to_params(self) -> Dict[str, Any]:
        """Export parameters as dictionary."""
        return {
            "topology": "free_form",
            "core_radius": self.core_radius,
            "tubes": [t.to_dict() for t in self.tubes],
            "azimuthal_symmetry": self.azimuthal_symmetry,
            "outer_radius": self.outer_radius,
            "description": self.description,
        }

    def get_constraint_violations(self) -> List[Dict[str, Any]]:
        """
        Get all constraint violations detected during geometry construction.

        This is used for Stage 2 training data - to record what the LLM
        proposed vs what was corrected for manufacturing compliance.

        Returns:
            List of violation dictionaries, each containing:
            - constraint_id: ID of the violated constraint (e.g., "MC002")
            - constraint_name: Human-readable name
            - tube_index: Which tube was affected
            - nested_index: Which nested tube (if applicable)
            - original_value: Original LLM-proposed values
            - corrected_value: Auto-corrected values
            - description: Human-readable description
        """
        return [v.to_dict() for v in self.constraint_violations]

    def has_violations(self) -> bool:
        """Check if any constraint violations were detected."""
        return len(self.constraint_violations) > 0

    def get_violation_summary(self) -> Dict[str, Any]:
        """
        Get a summary of constraint violations for logging/reporting.

        Returns:
            Dictionary with violation counts and details
        """
        if not self.constraint_violations:
            return {"has_violations": False, "count": 0, "violations": []}

        by_constraint = {}
        for v in self.constraint_violations:
            cid = v.constraint_id
            if cid not in by_constraint:
                by_constraint[cid] = {"constraint_name": v.constraint_name, "count": 0}
            by_constraint[cid]["count"] += 1

        return {
            "has_violations": True,
            "count": len(self.constraint_violations),
            "by_constraint": by_constraint,
            "violations": self.get_constraint_violations(),
        }

    @classmethod
    def from_params(cls, params: Dict[str, Any]) -> "FreeFormTopology":
        """Create generator from parameter dictionary."""
        tubes_data = params.get("tubes", [])
        tubes = [TubeDefinition.from_dict(t) for t in tubes_data]
        return cls(
            core_radius=params.get("core_radius", 15.0),
            tubes=tubes,
            azimuthal_symmetry=params.get("azimuthal_symmetry"),
            outer_radius=params.get("outer_radius", 62.5),
            description=params.get("description", ""),
        )


# Factory function for creating topology generators
@dataclass
class StepIndexFiber(TopologyGenerator):
    """Step-index solid-core fiber (e.g. standard single-mode fiber, SMF).

    A solid raised-index core (Ge-doped silica) of radius ``core_radius`` in a
    pure-silica cladding. Unlike the hollow-core topologies, the core is a
    ``doped_core`` region with index ``n_glass(λ) + index_delta``.

    Defaults approximate SMF-28: a≈4.1 µm core, Δn≈0.0050 (NA≈0.12,
    cutoff ≈1.25 µm). ``clad_radius`` is the mode-solving domain radius (a few
    mode-field diameters); it need not equal the physical 62.5 µm cladding,
    since the bound mode decays well before the boundary.

    Attributes:
        core_radius: Core radius (µm).
        index_delta: Core index step above the cladding (Δn).
        clad_radius: Cladding / modelling-domain radius (µm).
    """

    core_radius: float = 4.1
    index_delta: float = 0.0050
    clad_radius: float = 25.0

    def __post_init__(self):
        if self.core_radius <= 0:
            raise ValueError(f"Core radius must be positive, got {self.core_radius}")
        if self.index_delta <= 0:
            raise ValueError(f"index_delta must be positive, got {self.index_delta}")
        if self.clad_radius <= self.core_radius:
            raise ValueError(
                f"clad_radius ({self.clad_radius}) must exceed "
                f"core_radius ({self.core_radius})"
            )

    def generate(self) -> HollowCoreFiber:
        """Generate the step-index solid-core fiber."""
        core = Circle(cx=0.0, cy=0.0, r=self.core_radius, material="doped_core")
        return HollowCoreFiber(
            outer_radius=self.clad_radius,
            elements=[core],
            core_radius=self.core_radius,
            cladding_material="glass",
            core_index_delta=self.index_delta,
            metadata={"topology": "step_index", "name": "step_index_fiber"},
        )

    def to_params(self) -> Dict[str, Any]:
        """Export parameters as dictionary."""
        return {
            "core_radius": self.core_radius,
            "index_delta": self.index_delta,
            "clad_radius": self.clad_radius,
        }

    @classmethod
    def from_params(cls, params: Dict[str, Any]) -> "StepIndexFiber":
        """Create generator from parameter dictionary."""
        return cls(
            core_radius=params.get("core_radius", 4.1),
            index_delta=params.get("index_delta", 0.0050),
            clad_radius=params.get("clad_radius", 25.0),
        )


def create_topology(topology_type: str, **params) -> TopologyGenerator:
    """
    Factory function to create topology generators.

    Args:
        topology_type: Type of topology ("simple_tubular", "nested_tubular", etc.)
        **params: Parameters for the topology generator

    Returns:
        TopologyGenerator instance
    """
    generators = {
        "simple_tubular": SimpleTubular,
        "nested_tubular": NestedTubular,
        "double_nested_tubular": DoubleNestedTubular,
        "dnanf": DoubleNestedTubular,  # Alias
        "conjoined_tube": ConjoinedTube,
        "ctf": ConjoinedTube,  # Alias
        "free_form": FreeFormTopology,
        "step_index": StepIndexFiber,
        "smf": StepIndexFiber,  # Alias
    }

    if topology_type not in generators:
        raise ValueError(
            f"Unknown topology type: {topology_type}. "
            f"Available: {list(generators.keys())}"
        )

    return generators[topology_type].from_params(params)
