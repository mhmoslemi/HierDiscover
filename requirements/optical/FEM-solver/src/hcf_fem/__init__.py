"""Standalone body-fitted FEM mode solver for hollow-core fibers.

Extracted from NEXUS-HCF (``nexus_hcf.simulation.fem_bodyfitted``, 260710 tree)
with only import paths changed, so results match the validated NEXUS solver.
"""

from hcf_fem.base import ModeResult, ModeSolver, SimulationResult
from hcf_fem.dispersion import (
    DispersionCalculator,
    DispersionConfig,
    DispersionError,
    DispersionResult,
    compute_dispersion,
)
from hcf_fem.fem_bodyfitted import (
    FEM_DEPS_AVAILABLE,
    AdaptiveConfig,
    AdaptiveResult,
    BendingConfig,
    BodyFittedFEMConfig,
    BodyFittedFEMError,
    BodyFittedFEMSolver,
    FEMFormulation,
    StructuredMeshConfig,
    sellmeier_silica,
)
from hcf_fem.geometry import Circle, HollowCoreFiber, Polygon, Ring
from hcf_fem.ssl import compute_interface_overlap, core_power_fraction

__version__ = "0.1.0"

__all__ = [
    "AdaptiveConfig",
    "AdaptiveResult",
    "BendingConfig",
    "BodyFittedFEMConfig",
    "BodyFittedFEMError",
    "BodyFittedFEMSolver",
    "Circle",
    "DispersionCalculator",
    "DispersionConfig",
    "DispersionError",
    "DispersionResult",
    "FEMFormulation",
    "FEM_DEPS_AVAILABLE",
    "HollowCoreFiber",
    "ModeResult",
    "ModeSolver",
    "Polygon",
    "Ring",
    "SimulationResult",
    "StructuredMeshConfig",
    "compute_dispersion",
    "compute_interface_overlap",
    "core_power_fraction",
    "sellmeier_silica",
]
