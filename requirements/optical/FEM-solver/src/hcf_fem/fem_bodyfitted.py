"""Body-fitted (boundary-conforming) FEM mode solver for hollow-core fibers.

This module implements **Tier 2** of the numerical-accuracy roadmap documented in
:doc:`docs/design/dispersion_solver.md` (§7) and detailed in
:doc:`docs/design/vectorial_fem_bodyfitted.md`.

Motivation
----------
The legacy :class:`~nexus_hcf.simulation.vectorial_fem.VectorialFEMSolver` discretises
the cross-section on a **uniform Cartesian grid**. Curved dielectric boundaries
(circles, rings, polygons) are therefore *staircased*: as the wavelength changes the
mode redistributes and re-samples the jagged boundary differently, so ``n_eff(λ)`` picks
up grid-correlated noise. Because chromatic dispersion is the *second* derivative
``D ∝ d²n_eff/dλ²`` (a ~1e-7 signal sitting on a ~1e-5 staircase floor), the dispersion
computed from the uniform grid is unreliable (it can have the wrong sign).

This solver removes the staircasing ceiling by meshing the **exact analytic geometry**
with Gmsh into a boundary-conforming unstructured triangular mesh (fine near thin glass
membranes / the core boundary, coarse in the bulk) and solving the modal eigenproblem
with finite elements. With no staircasing ``n_eff(λ)`` is smooth, so the second
derivative — and therefore the dispersion ``D`` — is trustworthy.

Formulations
------------
Two field formulations are provided, selected automatically (or via
:attr:`BodyFittedFEMConfig.formulation`):

* **Scalar Helmholtz** (``ElementTriP2`` — quadratic Lagrange). For weakly guiding
  fibers the transverse field obeys::

      ∇²ψ + (k₀²n²(x,y) − β²) ψ = 0

  whose weak form yields the generalized eigenproblem ``A x = β² B x`` with
  ``A = k₀² M_{n²} − K`` and ``B = M`` (``K`` stiffness, ``M`` mass,
  ``M_{n²}`` the n²-weighted mass). This is the path used for the step-index
  proof-of-concept; it reproduces the analytic LP01 ``n_eff`` to < 1e-6.

* **Full-vectorial curl–curl** (``ElementTriN1`` — first-order Nédélec/edge elements
  for the transverse field plus ``ElementTriP2`` for the axial field). Edge elements
  enforce tangential-field continuity while *allowing* the normal-E discontinuity at
  dielectric interfaces, eliminating the spurious modes that plague nodal vector
  discretisations. This is the physically correct path for hollow-core anti-resonant
  fibers; see :doc:`docs/design/vectorial_fem_bodyfitted.md` §3.2.

The solver implements the project-wide :class:`~hcf_fem.base.ModeSolver`
interface, so it is a **drop-in backend** for
:func:`~nexus_hcf.simulation.dispersion.compute_dispersion` and any other consumer.

Dependencies
------------
Requires ``scikit-fem``, ``gmsh`` and ``meshio`` (the ``simulation`` optional-dependency
group in ``pyproject.toml``). If they are unavailable the module still imports; calling
:meth:`BodyFittedFEMSolver.compute_modes` raises a clear
:class:`BodyFittedFEMError` naming the missing package (graceful degradation —
see design doc §6.2).

References
----------
1. A. W. Snyder & J. D. Love, *Optical Waveguide Theory*, Chapman & Hall (1983) —
   LP-mode characteristic equation.
2. J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley (2014) —
   curl–curl formulation, edge elements, eigen-analysis of waveguides.
3. Gmsh: C. Geuzaine & J.-F. Remacle, *Int. J. Numer. Meth. Engng* 79(11) (2009).
4. scikit-fem: T. Gustafsson & G. D. McBain, *J. Open Source Softw.* 5(52) (2020).
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass
from dataclasses import field as dc_field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hcf_fem.geometry.fiber import HollowCoreFiber
from hcf_fem.geometry.primitives import Circle, Polygon, Ring
from hcf_fem.base import ModeResult, ModeSolver, SimulationResult
from hcf_fem.eig_refine import RefineConfig

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Optional-dependency probing (graceful degradation)
# --------------------------------------------------------------------------- #
def _probe_dependencies() -> Tuple[bool, Optional[str]]:
    """Return ``(available, missing_name)`` for the FEM backend dependencies.

    Imports are attempted lazily so the module can be imported (and its design /
    skeleton inspected, and its non-FEM helpers unit-tested) on machines without
    ``gmsh`` / ``scikit-fem`` / ``meshio`` installed.

    Returns:
        Tuple of a boolean (all three importable) and, when not, the name of the
        first missing package.
    """
    for name in ("gmsh", "skfem", "meshio"):
        try:
            __import__(name)
        except ImportError:
            return False, name
    return True, None


FEM_DEPS_AVAILABLE, _MISSING_DEP = _probe_dependencies()


class BodyFittedFEMError(RuntimeError):
    """Raised when the body-fitted FEM solver cannot complete a computation.

    Common causes: a required dependency (gmsh/scikit-fem/meshio) is missing, mesh
    generation failed, or the eigensolver found no physical guided mode.
    """


def _intensity_overlap(field_a: np.ndarray, field_b: np.ndarray) -> float:
    """Normalized intensity overlap of two common-grid field samples (0..1)."""
    ia = np.abs(np.asarray(field_a)) ** 2
    ib = np.abs(np.asarray(field_b)) ** 2
    num = float(np.sum(ia * ib))
    den = math.sqrt(float(np.sum(ia * ia)) * float(np.sum(ib * ib)))
    if den <= 0.0:
        return 0.0
    return num / den


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class FEMFormulation(Enum):
    """Field formulation used by the body-fitted solver."""

    AUTO = "auto"
    """Pick scalar for solid weakly-guiding cores, vectorial otherwise."""

    SCALAR = "scalar"
    """Scalar Helmholtz with quadratic Lagrange (ElementTriP2)."""

    VECTORIAL = "vectorial"
    """Full-vectorial curl-curl with Nédélec edge elements (ElementTriN1)."""

    VECTORIAL_FULL = "vectorial_full"
    """Mixed (Eₜ, Ez) full-vector formulation (N1 × P2, Kikuchi form).

    Fixes the Et-only reduction's missing Ez/grad-div coupling, which imposes wrong
    normal-D continuity at high-contrast interfaces and inflates thin-wall leakage
    (measured 11.4x on the tube-in-air isolator, compounding to ~3e5x on multi-tube
    benchmarks). See docs/design/mixed_vectorial_formulation.md.
    """


@dataclass
class BendingConfig:
    """Configuration for a bent-fiber simulation (equivalent-straight-waveguide).

    The bend is modelled by the conformal index transform ``n(x,y) -> n·exp(x'/R)``
    (``x'`` = coordinate along the bend-plane radial direction), applied to the index
    **before** assembly. Combined with the annular PML, the bend radiation appears in
    ``Im(n_eff)``. This is a genuine simulation of the bent eigenproblem, not a
    closed-form bend-loss formula.

    Attributes:
        bend_radius_m: Bend radius of curvature in metres (``None`` => straight fiber).
        bend_orientation_deg: Azimuth of the bend plane measured from +x, in degrees.
            The outer (higher-index) side is along this direction.
    """

    bend_radius_m: Optional[float] = None
    bend_orientation_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.bend_radius_m is not None and self.bend_radius_m <= 0:
            raise ValueError(
                f"bend_radius_m must be positive, got {self.bend_radius_m}"
            )


@dataclass
class StructuredMeshConfig:
    """Cn-symmetric structured annular mesh for CONCENTRIC-CIRCULAR geometries.

    Concentric rings x ``n_theta`` sectors with a rotation-identical triangle split
    (and a rotation-identical central fan), giving a mesh EXACTLY invariant under
    rotation by 2*pi/n_theta. Combined with the transpose-symmetric (A=A^T) vectorial
    pencil this keeps the HE11 polarization pair degenerate, collapsing the numerical
    birefringence/PDL floor by ~9 orders (see docs/design/vectorial_polarization_floor.md
    sec 12). Circular-core only this tier (capillary / step-index-like); multi-tube C6
    is the next step. Radial spacing reuses the parent config's membrane/bulk sizes.

    Attributes:
        n_theta: Angular sectors (>= 3 to protect the HE11 degeneracy; nθ=2 fails).
        interface_band_um: Half-width of the dense radial band around each circular
            material interface (membrane spacing inside it, bulk spacing outside).
    """

    n_theta: int = 72
    interface_band_um: float = 3.0

    def __post_init__(self) -> None:
        if self.n_theta < 3:
            raise ValueError(
                f"n_theta must be >= 3 to keep the HE11 pair degenerate, got {self.n_theta}"
            )
        if self.interface_band_um <= 0:
            raise ValueError(
                f"interface_band_um must be positive, got {self.interface_band_um}"
            )


@dataclass
class PerturbativePolarization:
    """Quantitative birefringence B (+ differential loss -> PDL) from an arbitrary index
    perturbation ``delta(n^2)(x,y)`` on a symmetry-preserved base, via degenerate
    first-order perturbation theory on the exactly-degenerate HE11 pair.

    Why perturbative (not a direct solve): for *weak* asymmetry the direct leaky
    eigensolve cannot resolve the tiny HE11 split -- ARPACK latches onto the dense
    spurious continuum at the air line (n_eff -> 1) and returns garbage. The perturbative
    split needs only the (well-converged) symmetric base solve plus a cheap 2x2 overlap,
    so it sidesteps that failure entirely.

    Validation (``docs/design/arbitrary_pdl_pmd.md`` sec 6.1): against an exact DENSE
    eigensolve of the *identical* perturbed operator (coarse mesh, no ARPACK), the
    birefringence ``B`` (real part) converges to the exact split with ratio -> 1.000 as
    the perturbation -> 0 (0.973 / 0.998 / 1.000 at gmax 1e-3 / 3e-4 / 1e-4). The
    differential loss / PDL uses the same complex 2x2 and is validated the same way with an
    ABSORPTIVE perturbation (PDL ratio -> 1.000: 1.015 / 1.002 / 1.000). For a *real*
    (lossless) perturbation the loss split is correctly ~machine-zero by construction.

    Scope: circular-symmetric base with an ISOLATED HE11 (capillary / step-index). A dense
    near-degenerate cluster (some ARFs) would need an enlarged quasi-degenerate subspace;
    ``trustworthy`` flags this via the measured HE11 isolation.

    Attributes:
        birefringence: ``B = |Re(dn_eff_+ - dn_eff_-)|`` (phase birefringence). VALIDATED.
        pdl_dB_km: Differential loss ``|loss_+ - loss_-|`` (dB/km) from the imaginary split.
        dgd_ps_km: Deterministic DGD/L = ``B / c`` (ps/km), or ``None`` unless requested.
        base_neff: Real part of the base HE11 ``n_eff``.
        base_degeneracy: ``|neff_0 - neff_1|`` of the base pair (~0 for a symmetry-preserved
            base; a large value means the base is not symmetric -> untrustworthy).
        he11_isolation: ``|neff_1 - neff_2|`` gap to the next mode (must exceed the
            perturbation matrix element for the isolated 2x2 to be complete).
        delta_neff_split: Complex ``dn_eff_+ - dn_eff_-``.
        trustworthy: base degenerate AND HE11 isolated AND a structured (exact) base.
        note / pdl_note: status / caveat strings.
    """

    birefringence: float
    pdl_dB_km: float  # noqa: N815 -- project dB-unit naming convention
    dgd_ps_km: Optional[float]
    base_neff: float
    base_degeneracy: float
    he11_isolation: float
    delta_neff_split: complex
    trustworthy: bool
    note: str = ""
    pdl_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-friendly dictionary (complex split as real/imag)."""
        return {
            "birefringence": self.birefringence,
            "pdl_dB_km": self.pdl_dB_km,
            "dgd_ps_km": self.dgd_ps_km,
            "base_neff": self.base_neff,
            "base_degeneracy": self.base_degeneracy,
            "he11_isolation": self.he11_isolation,
            "delta_neff_split_re": float(self.delta_neff_split.real),
            "delta_neff_split_im": float(self.delta_neff_split.imag),
            "trustworthy": self.trustworthy,
            "note": self.note,
            "pdl_note": self.pdl_note,
        }


def elliptical_core_delta_n2(
    core_radius_um: float,
    n_in: float,
    n_out: float,
    ellipticity: float,
    orientation_deg: float = 0.0,
) -> Any:
    """Build a ``delta(n^2)(x,y)`` callable for a slightly ELLIPTICAL boundary deformation.

    Turns an arbitrary *geometric* cross-section asymmetry into the index-field
    perturbation the validated :meth:`BodyFittedFEMSolver.compute_birefringence_perturbative`
    consumes. The circular interface ``r = a`` deforms to an ellipse with semi-axes
    ``a(1+e)`` along ``orientation_deg`` and ``a(1-e)`` perpendicular. In the crescent where
    the ellipse extends beyond the circle the medium switches ``n_out -> n_in``
    (``delta(n^2) = n_in^2 - n_out^2``); where the circle extends beyond the ellipse,
    ``n_in -> n_out`` (the opposite sign). To first order in ``e`` this crescent field IS the
    boundary perturbation whose modal overlap gives the shape birefringence (standard
    first-order boundary perturbation theory); the *engine* that integrates it is validated
    to ratio -> 1.0 (see :class:`PerturbativePolarization`). For a hollow core pass
    ``n_in = n_air``, ``n_out = n_glass``.

    Args:
        core_radius_um: Radius ``a`` of the (circular) base interface, in microns.
        n_in: Refractive index just inside the interface (e.g. air core).
        n_out: Refractive index just outside (e.g. glass cladding).
        ellipticity: Fractional semi-axis deviation ``e`` (``0 < e < 1``; keep small for
            first-order validity, e.g. <= 0.1).
        orientation_deg: Azimuth of the long axis from +x, in degrees.

    Returns:
        A callable ``(x_um, y_um) -> delta(n^2)`` (arrays in, array out) suitable as the
        ``delta_n2`` argument of ``compute_birefringence_perturbative``.

    Raises:
        ValueError: If ``core_radius_um <= 0`` or ``ellipticity`` is outside ``(0, 1)``.
    """
    if core_radius_um <= 0:
        raise ValueError(f"core_radius_um must be positive, got {core_radius_um}")
    if not 0.0 < ellipticity < 1.0:
        raise ValueError(f"ellipticity must be in (0, 1), got {ellipticity}")
    a = core_radius_um
    dn2 = n_in**2 - n_out**2
    phi = math.radians(orientation_deg)
    ax, ay = a * (1.0 + ellipticity), a * (1.0 - ellipticity)
    cos_p, sin_p = math.cos(phi), math.sin(phi)

    def field(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xr = x * cos_p + y * sin_p
        yr = -x * sin_p + y * cos_p
        in_circle = (x**2 + y**2) < a**2
        in_ellipse = (xr / ax) ** 2 + (yr / ay) ** 2 < 1.0
        out = np.zeros_like(x, dtype=float)
        out[in_ellipse & ~in_circle] = dn2  # was outside, now inside
        out[in_circle & ~in_ellipse] = -dn2  # was inside, now outside
        return out

    return field


@dataclass
class BodyFittedFEMConfig:
    """Configuration for :class:`BodyFittedFEMSolver`.

    Attributes:
        formulation: Field formulation (:class:`FEMFormulation`). ``AUTO`` chooses
            scalar for solid weakly-guiding cores (``core_index_delta`` small and no
            air features) and vectorial otherwise.
        mesh_size_membrane_um: Target element size on thin glass membranes / tube walls
            and the core boundary (the finest region of the mesh) in micrometres.
        mesh_size_bulk_um: Target element size in the bulk glass / far cladding (the
            coarsest region) in micrometres.
        mesh_growth_dist_um: Distance over which the element size grows from
            ``mesh_size_membrane_um`` to ``mesh_size_bulk_um`` away from refined
            features, in micrometres.
        domain_factor: Modelling-domain radius as a multiple of the fiber outer radius.
            The bound mode decays before the (Dirichlet or PML) outer boundary.
        pml_enabled: If True, add an annular PML region (complex coordinate stretching)
            for leaky-mode confinement-loss extraction. If False, a Dirichlet wall is
            applied (bound-mode / real-``n_eff`` problems such as SMF).
        pml_thickness_um: Radial thickness of the annular PML region in micrometres.
        pml_strength: PML conductivity scaling (dimensionless). Higher absorbs more but
            can reflect if too abrupt.
        pml_profile: Complex-stretch profile of the annular PML — ``"polynomial"``
            (default; ``sigma ~ t^pml_order``) or ``"conformal"`` (rational stretch
            ``sigma ~ 1/(k0·(R_pml−r))`` that maps the PML edge to infinity, zero
            theoretical reflection). NOTE (validated, see design doc §6.12): neither
            option lowers the confinement-loss noise floor — they are provided for
            completeness / experimentation, not because they improve accuracy.
        pml_order: Polynomial grading order ``m`` of the ``"polynomial"`` profile
            (``sigma_max·t^m``). Default 2 (quadratic). Higher m gives a smoother
            turn-on; ignored for the ``"conformal"`` profile.
        n_eig: Number of eigenpairs to request from the sparse eigensolver. Should be
            >= ``n_modes`` with headroom to discard spurious / radiation modes.
        eig_tol: Convergence tolerance for the sparse eigensolver.
        eig_maxiter: Maximum Arnoldi/Lanczos iterations.
        neff_search_offset: Shift-invert target is placed this far *below* the maximum
            refractive index (``n_max − neff_search_offset``) to bracket guided modes.
        clamp_min_neff: Modes with ``Re(n_eff)`` below this are discarded as radiation /
            spurious.
        high_precision_loss: Opt-in high-precision loss extraction (default False =
            behaviour byte-for-byte unchanged). When True, accepted modes' coarse
            eigenpairs are refined (fixed-shift inverse iteration, one shared LU) and
            beta^2 re-extracted with the stationary T-symmetric Dot2 quotient, pushing
            the confinement-loss algebraic floor from ~300 dB/km to ~1e-4 dB/km class
            (docs/design/high_precision_eigensolver.md). Scalar formulation only.
        refine: :class:`~hcf_fem.eig_refine.RefineConfig` settings used
            when ``high_precision_loss`` is True.
        mesh_order: Geometric mesh order (opt-in Tier B). ``2`` runs gmsh
            ``setOrder(2)`` producing an isoparametric curved-triangle mesh
            (``skfem.MeshTri2``); default 1 = straight edges (unchanged behaviour).
        element_degree: Lagrange degree of the scalar basis: 2 (default,
            unchanged), 3 or 4. Scalar formulation only; combining non-defaults
            with the vectorial formulation raises ``ValueError`` (fail-fast).
        verbose_mesh: If True, let Gmsh print its meshing log (debugging).
    """

    formulation: FEMFormulation = FEMFormulation.AUTO

    # --- meshing ---
    mesh_size_membrane_um: float = 0.25
    mesh_size_bulk_um: float = 3.0
    mesh_growth_dist_um: float = 12.0
    domain_factor: float = 1.0

    # --- PML / boundary ---
    pml_enabled: bool = False
    pml_thickness_um: float = 8.0
    pml_strength: float = 5.0
    pml_profile: str = "polynomial"  # "polynomial" | "conformal" (opt-in; see design doc)
    pml_order: int = 2  # polynomial grading order m (default 2 = validated behaviour)
    # Radiation-band mesh cap (opt-in; leaky_mode_solver_methods.md sec 7.4.1). The leaky
    # field in the OUTER GLASS (jacket + PML annulus) is a radially TRAVELING wave with
    # lambda_t = 2*pi/(k0*sqrt(n_glass^2-n_eff^2)) ~ lambda/n_glass; the default bulk mesh
    # (~2-4 um) samples it at <1 point/wavelength => the radiation channel is aliased and
    # the computed Im(n_eff) becomes domain-truncation-dependent garbage (measured 5e6x
    # swing on the arXiv:2603.13302 benchmark). When set, every element with
    # r >= radiation_resolve_r_um (through the PML) is capped at radiation_mesh_size_um
    # (choose <= lambda_t/4, e.g. 0.30-0.35 um at 1400-1550 nm).
    radiation_resolve_r_um: Optional[float] = None
    radiation_mesh_size_um: Optional[float] = None
    # Offset-ring wall layering (opt-in; leaky sec 7.2 lever 2, re-scoped after the
    # gmsh 2D BoundaryLayer field proved unusable on internal interfaces). Each thin
    # Ring wall (thickness <= wall_layers_max_thickness_um) is split into wall_layers
    # conforming sub-annuli by injecting intermediate circles before fragmentation;
    # the mesher fills each thin sub-annulus with a single strip of stretched
    # triangles, so the wall's NORMAL resolution comes from the layer count while the
    # TANGENTIAL size stays at mesh_size_membrane_um -- raise the latter for an
    # anisotropic dof saving (poor-man's boundary layer; pairs well with
    # full_element_order=2).
    wall_layers: Optional[int] = None
    wall_layers_max_thickness_um: float = 3.0
    # Element order of the mixed (Et, Ez) VECTORIAL_FULL formulation: 1 = N1 x P1
    # (lowest-order de Rham pair, default), 2 = N2 x P2 (second-order pair; grad P2
    # subset of N2 -- drops the absolute-Im discretization floor by orders at the same
    # mesh, the lever needed for record-class losses; mixed doc sec 9.5).
    full_element_order: int = 1

    # --- eigensolver ---
    n_eig: int = 8
    eig_tol: float = 0.0  # 0 => solver default (machine precision for ARPACK)
    eig_maxiter: int = 5000
    neff_search_offset: float = 1e-3
    clamp_min_neff: float = 0.3

    # --- high-precision loss extraction (opt-in; defaults byte-for-byte OFF) ---
    # When True, the coarse ARPACK eigenpairs of the accepted (<= n_modes) modes
    # are refined by fixed-shift inverse iteration + stationary T-symmetric Dot2
    # extraction (simulation/eig_refine.py), breaking the ~300 dB/km Im(n_eff)
    # Ritz-value noise floor. Scalar formulation only (design spec section 10).
    high_precision_loss: bool = False
    refine: RefineConfig = dc_field(default_factory=RefineConfig)

    # --- Tier B high-order discretization (opt-in; defaults byte-for-byte OFF) ---
    # mesh_order=2 => gmsh setOrder(2) -> triangle6 -> skfem MeshTri2 isoparametric
    # curved mesh (removes the straight-edge sagitta error at circular walls).
    # element_degree in {2,3,4} => Lagrange P2/P3/P4 on the scalar path.
    # Scalar formulation only (docs/design/mesh_convergence_adaptivity.md sec. 3.2).
    mesh_order: int = 1
    element_degree: int = 2

    # Opt-in Cn-symmetric structured mesh for concentric-circular geometries
    # (polarization floor closure; see docs/design/vectorial_polarization_floor.md sec 12).
    # None => default gmsh unstructured mesh.
    structured_mesh: Optional[StructuredMeshConfig] = None

    verbose_mesh: bool = False

    def __post_init__(self) -> None:
        if self.mesh_size_membrane_um <= 0:
            raise ValueError(
                f"mesh_size_membrane_um must be positive, got {self.mesh_size_membrane_um}"
            )
        if self.mesh_size_bulk_um < self.mesh_size_membrane_um:
            raise ValueError(
                "mesh_size_bulk_um must be >= mesh_size_membrane_um "
                f"({self.mesh_size_bulk_um} < {self.mesh_size_membrane_um})"
            )
        if self.domain_factor <= 0:
            raise ValueError(f"domain_factor must be positive, got {self.domain_factor}")
        if self.n_eig < 1:
            raise ValueError(f"n_eig must be >= 1, got {self.n_eig}")
        if self.pml_profile not in ("polynomial", "conformal"):
            raise ValueError(
                f"pml_profile must be 'polynomial' or 'conformal', got {self.pml_profile!r}"
            )
        if self.pml_order < 1:
            raise ValueError(f"pml_order must be >= 1, got {self.pml_order}")
        if (self.radiation_resolve_r_um is None) != (self.radiation_mesh_size_um is None):
            raise ValueError(
                "radiation_resolve_r_um and radiation_mesh_size_um must be set together"
            )
        if self.radiation_resolve_r_um is not None and self.radiation_resolve_r_um <= 0:
            raise ValueError(
                f"radiation_resolve_r_um must be positive, got {self.radiation_resolve_r_um}"
            )
        if self.radiation_mesh_size_um is not None and self.radiation_mesh_size_um <= 0:
            raise ValueError(
                f"radiation_mesh_size_um must be positive, got {self.radiation_mesh_size_um}"
            )
        if self.full_element_order not in (1, 2):
            raise ValueError(
                f"full_element_order must be 1 (N1xP1) or 2 (N2xP2), got {self.full_element_order}"
            )
        if self.wall_layers is not None and self.wall_layers < 2:
            raise ValueError(f"wall_layers must be >= 2, got {self.wall_layers}")
        if self.wall_layers_max_thickness_um <= 0:
            raise ValueError(
                f"wall_layers_max_thickness_um must be positive, got {self.wall_layers_max_thickness_um}"
            )
        if self.mesh_order not in (1, 2):
            raise ValueError(f"mesh_order must be 1 or 2, got {self.mesh_order}")
        if self.element_degree not in (2, 3, 4):
            raise ValueError(
                f"element_degree must be 2, 3 or 4, got {self.element_degree}"
            )
        if self.formulation == FEMFormulation.VECTORIAL and (
            self.mesh_order != 1 or self.element_degree != 2
        ):
            raise ValueError(
                "mesh_order/element_degree upgrades support the scalar "
                "formulation only (vectorial high-order is a future enhancement)"
            )
        if self.mesh_order == 2 and self.element_degree != 2:
            raise ValueError(
                "mesh_order=2 supports element_degree=2 only: P3/P4 on the "
                "isoparametric MeshTri2 measured numerically unreliable in "
                "skfem 12.0.2 (wrong n_eff/loss); use either curved+P2 or "
                "straight+P3/P4"
            )


@dataclass
class AdaptiveConfig:
    """Settings for a-posteriori local h-adaptive refinement (Tier 1).

    See docs/design/local_mesh_adaptivity.md. The loop refines the elements that
    dominate the confinement-loss error (glass-wall field intensity x area),
    iterating until ``Im(n_eff)`` -> ``loss_dB_km`` converges.

    Attributes:
        indicator: Error-indicator kind. ``"field_glass"`` (default) = per-element
            ``area * mean|psi|^2`` restricted to physical glass walls.
        theta: Doerfler bulk-marking fraction (mark the smallest element set whose
            indicator sum reaches ``theta`` of the total).
        loss_rel_tol: Relative ``loss_dB_km`` change deemed converged.
        consecutive: Require ``loss_rel_tol`` met this many consecutive rounds.
        max_iters: Maximum refinement rounds.
        max_dofs: Skip a refinement whose estimated DOFs exceed this (no OOM).
        overlap_min: Minimum common-grid intensity overlap to track the same mode.
        strategy: Refinement mechanism. ``"topological"`` (default) = ``skfem``
            ``mesh.refined(marked)`` -- straight-edged children on a frozen seed
            polygon; valid for O(100+) dB/km scales but converges to a jagged
            staircase-geometry limit at record-class Im (mixed doc sec 9.11).
            ``"remesh"`` = feed the marked-element sizes back as a gmsh PostView
            background size field and re-mesh the exact curved OCC geometry each
            round, so geometric fidelity improves together with field resolution.
    """

    indicator: str = "field_glass"
    theta: float = 0.5
    loss_rel_tol: float = 0.05
    consecutive: int = 2
    max_iters: int = 6
    max_dofs: int = 1_500_000
    overlap_min: float = 0.7
    strategy: str = "topological"

    def __post_init__(self) -> None:
        if self.indicator not in ("field_glass",):
            raise ValueError(f"unknown indicator {self.indicator!r}")
        if self.strategy not in ("topological", "remesh"):
            raise ValueError(
                f"unknown strategy {self.strategy!r} (expected 'topological' or 'remesh')"
            )
        if not 0.0 < self.theta < 1.0:
            raise ValueError(f"theta must be in (0, 1), got {self.theta}")
        if self.loss_rel_tol <= 0.0:
            raise ValueError(f"loss_rel_tol must be positive, got {self.loss_rel_tol}")
        if self.max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {self.max_iters}")


@dataclass
class AdaptiveIterResult:
    """One local-refinement round (cf. MeshRungResult in mesh_convergence)."""

    iteration: int
    dofs: int
    loss_dB_km: float  # noqa: N815 -- project dB-unit naming convention
    n_eff: complex
    indicator_total: float
    marked_count: int

    def to_dict(self) -> Dict[str, Any]:
        """Serialize (complex n_eff -> real/imag, JSON-friendly)."""
        return {
            "iteration": self.iteration,
            "dofs": self.dofs,
            "loss_dB_km": self.loss_dB_km,
            "n_eff": {"re": self.n_eff.real, "im": self.n_eff.imag},
            "indicator_total": self.indicator_total,
            "marked_count": self.marked_count,
        }


@dataclass
class AdaptiveResult:
    """Trajectory and verdict of a local-adaptive refinement run."""

    trajectory: List[AdaptiveIterResult]
    final_loss_dB_km: float  # noqa: N815 -- project dB-unit naming convention
    final_n_eff: complex
    converged: bool
    iterations: int
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "trajectory": [r.to_dict() for r in self.trajectory],
            "final_loss_dB_km": self.final_loss_dB_km,
            "final_n_eff": {"re": self.final_n_eff.real, "im": self.final_n_eff.imag},
            "converged": self.converged,
            "iterations": self.iterations,
            "note": self.note,
        }


# --------------------------------------------------------------------------- #
# Material model
# --------------------------------------------------------------------------- #
def sellmeier_silica(wavelength_um: float) -> float:
    """Fused-silica refractive index via the Sellmeier equation (Malitson 1965).

    Matches the coefficients used elsewhere in the project
    (``VectorialFEMSolver``, the dispersion solver tests) so that all backends share a
    consistent material-dispersion model.

    Args:
        wavelength_um: Wavelength in micrometres.

    Returns:
        Refractive index of fused silica at the given wavelength.
    """
    b1, b2, b3 = 0.6961663, 0.4079426, 0.8974794
    c1, c2, c3 = 0.0684043**2, 0.1162414**2, 9.896161**2
    lam2 = wavelength_um**2
    n_sq = (
        1.0
        + b1 * lam2 / (lam2 - c1)
        + b2 * lam2 / (lam2 - c2)
        + b3 * lam2 / (lam2 - c3)
    )
    return math.sqrt(n_sq)


@dataclass
class _MaterialModel:
    """Resolved per-material refractive indices at a fixed wavelength.

    Attributes:
        n_air: Refractive index of air regions.
        n_glass: Refractive index of glass / silica regions (dispersion-corrected).
        n_doped: Refractive index of doped-core regions (``n_glass + core_index_delta``).
    """

    n_air: float
    n_glass: float
    n_doped: float

    def index_for(self, material: str) -> float:
        """Return the refractive index for a DSL material tag."""
        if material == "air":
            return self.n_air
        if material == "doped_core":
            return self.n_doped
        # "glass" and "silica" both map to fused silica.
        return self.n_glass


# --------------------------------------------------------------------------- #
# Mesh region description
# --------------------------------------------------------------------------- #
@dataclass
class _MeshRegions:
    """Container for a generated body-fitted mesh and its material map.

    Attributes:
        mesh: The ``skfem.MeshTri`` instance (boundary-conforming).
        material_of_element: Integer material code per triangle (see
            :data:`_MAT_CODE`), aligned with ``mesh.t`` columns.
        outer_boundary_name: Name of the outermost boundary facet set (Dirichlet wall)
            on the ``skfem`` mesh. Always set; with a PML the field is absorbed before
            reaching it so the Dirichlet condition there is harmless and standard.
        pml_region_name: Name of the PML subdomain on the ``skfem`` mesh, or ``None``
            when PML is disabled.
        domain_radius_um: Radius of the physical (non-PML) modelling domain (µm).
        pml_outer_radius_um: Outer radius of the PML annulus (µm), or ``None`` when PML
            is disabled. PML occupies the annulus ``[domain_radius_um, this]``.
    """

    mesh: Any
    material_of_element: np.ndarray
    outer_boundary_name: Optional[str]
    pml_region_name: Optional[str]
    domain_radius_um: float
    pml_outer_radius_um: Optional[float] = None


# Integer codes for materials on mesh elements (compact, fast to compare).
_MAT_CODE = {"air": 0, "glass": 1, "silica": 1, "doped_core": 2}


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #
class BodyFittedFEMSolver(ModeSolver):
    """High-accuracy body-fitted FEM mode solver (Tier 2).

    Drop-in :class:`~hcf_fem.base.ModeSolver` backend that meshes the exact
    analytic fiber geometry (no staircasing) and solves the modal eigenproblem with
    finite elements. Produces smooth ``n_eff(λ)`` suitable for reliable chromatic
    dispersion via :func:`~nexus_hcf.simulation.dispersion.compute_dispersion`.

    Example:
        >>> from hcf_fem.geometry.topologies import StepIndexFiber
        >>> fiber = StepIndexFiber(core_radius=4.1, index_delta=0.005,
        ...                        clad_radius=40.0).generate()
        >>> solver = BodyFittedFEMSolver()
        >>> result = solver.compute_modes(fiber, wavelength_nm=1550, n_modes=4)
        >>> result.fundamental_mode.n_eff_real  # doctest: +SKIP
        1.4461...

    Args:
        config: Solver configuration. Defaults to :class:`BodyFittedFEMConfig`.
        use_dispersion: If True, use the Sellmeier equation for the glass index;
            otherwise use ``n_glass_default``.
        n_glass_default: Glass index used when ``use_dispersion`` is False.
        n_air: Refractive index of air regions.
    """

    def __init__(
        self,
        config: Optional[BodyFittedFEMConfig] = None,
        *,
        use_dispersion: bool = True,
        n_glass_default: float = 1.444,
        n_air: float = 1.0,
    ) -> None:
        self.config = config or BodyFittedFEMConfig()
        self.use_dispersion = use_dispersion
        self.n_glass_default = n_glass_default
        self.n_air = n_air
        self._last_mesh_info: Dict[str, Any] = {}
        # Condensed-system context for high-precision refinement (scalar path only;
        # populated per-solve when config.high_precision_loss is True).
        self._hp_ctx: Optional[Dict[str, Any]] = None
        # Raw mode-field context of the last compute_modes call, parallel to the
        # returned ModeResult list. Exposed read-only via ``last_raw_modes`` for
        # field-based post-processing (e.g. surface-scattering interface integrals in
        # simulation/fiber_metrics.py). See :meth:`last_raw_modes`.
        self._last_raw_modes: Optional[List[Dict[str, Any]]] = None
        # Live T-symmetry residual ||A - A^T||_1 / ||A||_1 of the last VECTORIAL
        # assembly (None for scalar). Consumed by polarization gating to verify the
        # curl-curl pencil is transpose-symmetric (vectorial_polarization_floor.md).
        self._last_vectorial_tsym: Optional[float] = None
        # Flat gmsh "ST" list data (x1 x2 x3 y1 y2 y3 z1 z2 z3 v1 v2 v3 per triangle)
        # carrying per-element target sizes for the adaptive "remesh" strategy; set by
        # compute_modes_adaptive around a _build_mesh call, consumed by
        # _apply_size_field as a PostView background field (mixed doc sec 9.11).
        self._adaptive_size_data: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ #
    # ModeSolver interface
    # ------------------------------------------------------------------ #
    def compute_modes(
        self,
        fiber: HollowCoreFiber,
        wavelength_nm: float,
        n_modes: int = 5,
        **kwargs: Any,
    ) -> SimulationResult:
        """Compute optical modes on a body-fitted mesh.

        Args:
            fiber: Fiber cross-section geometry (DSL).
            wavelength_nm: Operating wavelength in nanometres.
            n_modes: Number of modes to return (lowest-loss first).
            **kwargs: Optional per-call parameters:

                * ``formulation`` — override the configured formulation.
                * ``bend_radius_m`` (float) — simulate a bent fiber by the conformal
                  index transform (see :class:`BendingConfig`); ``None`` => straight.
                * ``bend_orientation_deg`` (float) — bend-plane azimuth (default 0).
                * ``bending`` (:class:`BendingConfig`) — alternative to the two scalars.

        Returns:
            A :class:`~hcf_fem.base.SimulationResult` with up to ``n_modes``
            :class:`~hcf_fem.base.ModeResult` entries, each carrying the
            complex ``n_eff``, confinement ``loss_dB_km``, effective area and the sampled
            E-field. When bending is requested, ``metadata`` includes ``bend_radius_m``
            and the mode-centroid outward shift ``bend_centroid_shift_um``.

        Raises:
            BodyFittedFEMError: If a backend dependency is missing, mesh generation
                fails, or no physical guided mode is found.
        """
        if not FEM_DEPS_AVAILABLE:
            raise BodyFittedFEMError(
                f"Body-fitted FEM backend requires the optional dependency "
                f"'{_MISSING_DEP}'. Install with: pip install scikit-fem gmsh meshio"
            )

        start = time.time()
        self._current_wavelength_m = wavelength_nm * 1e-9
        self._hp_ctx = None  # fresh per solve; populated by _solve_scalar when enabled
        wavelength_um = wavelength_nm * 1e-3
        materials = self._resolve_materials(fiber, wavelength_um)
        formulation = self._select_formulation(fiber, kwargs.get("formulation"))
        if formulation != FEMFormulation.SCALAR and (
            self.config.mesh_order != 1 or self.config.element_degree != 2
        ):
            raise ValueError(
                "mesh_order/element_degree upgrades support the scalar "
                "formulation only (requested vectorial at solve time)"
            )
        bending = self._resolve_bending(kwargs)

        # Bending requires a PML: the bent mode radiates, and that radiation must be
        # absorbed for the loss to appear in Im(n_eff).
        pml_active = self._pml_active(fiber) or bending.bend_radius_m is not None
        if self.config.structured_mesh is not None:
            regions = self._build_structured_mesh(fiber, pml_active=pml_active)
        else:
            regions = self._build_mesh(fiber, wavelength_um, pml_active=pml_active)
        self._last_mesh_info = {
            "n_elements": int(regions.mesh.t.shape[1]),
            "n_vertices": int(regions.mesh.p.shape[1]),
            "domain_radius_um": regions.domain_radius_um,
            "pml": regions.pml_region_name is not None,
        }

        if formulation == FEMFormulation.SCALAR:
            raw_modes = self._solve_scalar(
                regions, materials, wavelength_um, n_modes, bending=bending
            )
        elif formulation == FEMFormulation.VECTORIAL_FULL:
            # MX gates passed (mixed_vectorial_formulation.md sec 9.5): MX-1b 0.994/1.002,
            # MX-2 0.993, MX-3 via full_element_order=2 (0.26 dB/km on the 6-tube fused
            # benchmark, 3.3x of the scalar path). Record-class ABSOLUTE values should
            # still be wrapped in a mesh-convergence certificate.
            logger.info(
                "VECTORIAL_FULL (order %d): exact-anchored formulation; use "
                "full_element_order=2 for record-class losses.",
                self.config.full_element_order,
            )
            raw_modes = self._solve_vectorial_full(
                regions, materials, wavelength_um, n_modes, bending=bending
            )
        else:
            raw_modes = self._solve_vectorial(
                regions, materials, wavelength_um, n_modes, bending=bending
            )

        if not raw_modes:
            raise BodyFittedFEMError(
                "No physical guided mode found "
                f"(wavelength={wavelength_nm} nm, formulation={formulation.value}). "
                "Check geometry, domain_factor and mesh sizing."
            )

        modes, selected_raws = self._assemble_mode_results(raw_modes, n_modes)
        # Expose the selected raw mode-field context (read-only) for downstream
        # field-based post-processing (surface-scattering interface integral, etc.).
        self._last_raw_modes = selected_raws

        refine_meta: Dict[str, Any] = {}
        if self.config.high_precision_loss:
            refine_meta = self._refine_final_modes(
                modes, selected_raws, wavelength_um, formulation
            )
        elapsed = time.time() - start

        metadata = {
            "solver": "fem_bodyfitted",
            "formulation": formulation.value,
            "n_elements": self._last_mesh_info["n_elements"],
            "n_vertices": self._last_mesh_info["n_vertices"],
            "pml": self._last_mesh_info["pml"],
            "body_fitted": True,
        }
        if formulation == FEMFormulation.VECTORIAL:
            # Live T-symmetry gate for polarization metrics (see fiber_metrics.compute_polarization_gated).
            metadata["vectorial_tsym_residual"] = self._last_vectorial_tsym
        metadata.update(refine_meta)
        if bending.bend_radius_m is not None:
            metadata["bend_radius_m"] = bending.bend_radius_m
            metadata["bend_orientation_deg"] = bending.bend_orientation_deg
            # Outward shift of the fundamental's centroid (robust real-part bend signature).
            fm_raw = self._match_raw_mode(raw_modes, modes)
            if fm_raw is not None:
                metadata["bend_centroid_shift_um"] = self._mode_centroid_x(
                    fm_raw, bending
                )
        return SimulationResult(
            fiber=fiber,
            wavelength_nm=wavelength_nm,
            modes=modes,
            computation_time_s=elapsed,
            metadata=metadata,
        )

    def compute_modes_adaptive(
        self,
        fiber: HollowCoreFiber,
        wavelength_nm: float,
        n_modes: int = 2,
        adaptive: Optional[AdaptiveConfig] = None,
    ) -> Tuple[SimulationResult, "AdaptiveResult"]:
        """Solve with a-posteriori local h-refinement targeting Im(n_eff) (Tier 1).

        Iterates solve -> per-element glass-wall error indicator -> Doerfler mark ->
        refine -> re-solve, until the fundamental ``loss_dB_km`` (Im(n_eff)) converges
        (or a guard fires). Concentrates DOFs on the thin walls that set the leakage.
        Refinement mechanism per ``AdaptiveConfig.strategy``: ``"topological"``
        (``skfem`` local refine + geometric re-tag; frozen seed-polygon geometry --
        NOT valid for record-class Im, mixed doc sec 9.11) or ``"remesh"`` (per-element
        size constraints fed back as a gmsh background field; exact curved geometry
        re-meshed each round). See docs/design/local_mesh_adaptivity.md.

        Scalar path forces ``high_precision_loss=True`` for the run (certificate +
        adaptive admission), restoring the prior setting on return. Supports the
        SCALAR and VECTORIAL_FULL formulations (mixed doc sec 9.10: the seed mode is
        chosen by geometric core-power fraction, and marking uses the edge-field
        element intensity on the mixed path); straight (no bending).

        Returns:
            ``(SimulationResult, AdaptiveResult)`` -- the final-mesh modes and the
            refinement trajectory + convergence verdict (``converged=False`` is a valid,
            honest outcome and is reported with the full trajectory).
        """
        if not FEM_DEPS_AVAILABLE:
            raise BodyFittedFEMError(
                f"Body-fitted FEM backend requires '{_MISSING_DEP}'. "
                "Install with: pip install scikit-fem gmsh meshio"
            )
        adaptive = adaptive or AdaptiveConfig()
        wavelength_um = wavelength_nm * 1e-3
        self._current_wavelength_m = wavelength_nm * 1e-9
        materials = self._resolve_materials(fiber, wavelength_um)
        formulation = self._select_formulation(fiber, None)
        if formulation not in (FEMFormulation.SCALAR, FEMFormulation.VECTORIAL_FULL):
            raise ValueError(
                "compute_modes_adaptive supports the scalar and vectorial_full "
                "formulations (the Et-only vectorial path is condemned for absolute "
                "loss; mixed doc sec 9.5)"
            )
        is_scalar = formulation == FEMFormulation.SCALAR
        pml_active = self._pml_active(fiber)
        regions = self._build_mesh(fiber, wavelength_um, pml_active=pml_active)

        orig_hp = self.config.high_precision_loss
        if is_scalar:
            # certificate + adaptive admission mandatory (scalar refinement layer)
            self.config.high_precision_loss = True
        trajectory: List[AdaptiveIterResult] = []
        ref_field: Optional[np.ndarray] = None
        prev_loss: Optional[float] = None
        consecutive = 0
        converged = False
        note = ""
        last_result: Optional[SimulationResult] = None
        last_loss = float("nan")
        last_neff = complex(0.0, 0.0)
        try:
            for it in range(adaptive.max_iters + 1):
                self._hp_ctx = None
                try:
                    if is_scalar:
                        raw_modes = self._solve_scalar(
                            regions, materials, wavelength_um, n_modes
                        )
                    else:
                        raw_modes = self._solve_vectorial_full(
                            regions, materials, wavelength_um, n_modes
                        )
                except BodyFittedFEMError as exc:
                    logger.warning("adaptive iter %d solve failed: %s", it, exc, exc_info=True)
                    note = f"solve failed at iter {it}: {exc}"
                    break
                except MemoryError as exc:
                    # The sparse factorization is the memory wall (measured: mixed-o2
                    # ~2.7M dofs exceeds 32 GB, mixed doc sec 9.13). Return the completed
                    # trajectory honestly instead of losing it to a crash.
                    logger.warning(
                        "adaptive iter %d out of memory: %s", it, exc, exc_info=True
                    )
                    note = f"out of memory at iter {it} (factorization); trajectory kept"
                    break
                modes, selected = self._assemble_mode_results(raw_modes, n_modes)
                self._last_raw_modes = selected
                if is_scalar:
                    self._refine_final_modes(modes, selected, wavelength_um, formulation)

                if ref_field is None:
                    # Seed by GEOMETRIC core-power fraction (power within r < core_radius):
                    # the assembled "fundamental" (min loss) can be a gap/pocket/jacket
                    # mode on multi-tube geometries -- the campaign-wide mode-ID lesson.
                    fm_idx = self._seed_core_mode(selected, getattr(fiber, "core_radius", None))
                else:
                    fm_idx = self._track_adaptive_mode(selected, ref_field, adaptive.overlap_min)
                if fm_idx is None:
                    note = (f"mode tracking failed at iter {it} "
                            f"(best overlap < {adaptive.overlap_min})")
                    break
                fm_mode = modes[fm_idx]
                fm_raw = selected[fm_idx]
                ref_field = self._sample_field(fm_raw)
                loss = fm_mode.loss_dB_km
                neff = fm_mode.n_eff
                dofs = int(self._last_mesh_info.get("dofs", regions.mesh.p.shape[1]))

                eta, marked = self._adaptive_mark(fm_raw, regions, adaptive.theta)
                trajectory.append(
                    AdaptiveIterResult(
                        iteration=it, dofs=dofs, loss_dB_km=loss, n_eff=neff,
                        indicator_total=float(eta.sum()), marked_count=int(marked.size),
                    )
                )
                last_result = SimulationResult(
                    fiber=fiber, wavelength_nm=wavelength_nm, modes=modes,
                    metadata={
                        "solver": "fem_bodyfitted", "adaptive": True,
                        "adaptive_iteration": it, "dofs": dofs,
                        "n_elements": int(regions.mesh.t.shape[1]),
                        "body_fitted": True,
                    },
                )
                last_loss, last_neff = loss, neff
                logger.info(
                    "adaptive iter %d: dofs=%d loss=%.4g dB/km neff=%.7f marked=%d",
                    it, dofs, loss, neff.real, int(marked.size),
                )

                if prev_loss is not None:
                    if abs(loss - prev_loss) / max(abs(loss), 1e-30) < adaptive.loss_rel_tol:
                        consecutive += 1
                        if consecutive >= adaptive.consecutive:
                            converged = True
                            note = "converged"
                            break
                    else:
                        consecutive = 0
                prev_loss = loss

                if it >= adaptive.max_iters:
                    note = f"max_iters ({adaptive.max_iters}) reached without convergence"
                    break
                if marked.size == 0:
                    note = "no glass-wall elements marked (indicator empty)"
                    break
                if adaptive.strategy == "remesh":
                    # Size-field re-meshing (mixed doc sec 9.11): halving h on marked
                    # elements quadruples them, so predicted triangles T + 3*marked;
                    # dofs/triangle: scalar P2 ~2 (V+E), mixed N2xP2 ~7 (2E+2T+V+E).
                    est_t = int(regions.mesh.t.shape[1] + 3 * marked.size)
                    est_dofs = 2 * est_t if is_scalar else 7 * est_t
                    if est_dofs > adaptive.max_dofs:
                        note = (f"next re-mesh ~{est_dofs} dofs exceeds max_dofs "
                                f"{adaptive.max_dofs}; stopping")
                        break
                    self._adaptive_size_data = self._size_constraints_from_mesh(
                        regions.mesh, marked
                    )
                    try:
                        regions = self._build_mesh(
                            fiber, wavelength_um, pml_active=pml_active
                        )
                    except BodyFittedFEMError as exc:
                        logger.warning(
                            "adaptive re-mesh failed at iter %d: %s", it, exc, exc_info=True
                        )
                        note = f"re-mesh failed at iter {it}: {exc}"
                        break
                    finally:
                        self._adaptive_size_data = None
                else:
                    try:
                        new_mesh = regions.mesh.refined(marked)
                    except Exception as exc:  # noqa: BLE001 - refine can fail on bad marking
                        logger.warning(
                            "adaptive refine failed at iter %d: %s", it, exc, exc_info=True
                        )
                        note = f"refine failed at iter {it}: {exc}"
                        break
                    if is_scalar:
                        est_dofs = int(new_mesh.p.shape[1] + new_mesh.facets.shape[1])  # P2
                    else:  # N2xP2 mixed: 2E + 2T (N2) + V + E (P2)
                        est_dofs = int(
                            new_mesh.p.shape[1]
                            + 3 * new_mesh.facets.shape[1]
                            + 2 * new_mesh.t.shape[1]
                        )
                    if est_dofs > adaptive.max_dofs:
                        note = (f"next refinement ~{est_dofs} dofs exceeds max_dofs "
                                f"{adaptive.max_dofs}; stopping")
                        break
                    regions = self._rebuild_regions(new_mesh, fiber, regions)
        finally:
            self.config.high_precision_loss = orig_hp
            self._adaptive_size_data = None

        if last_result is None:
            raise BodyFittedFEMError(f"adaptive solve produced no usable result: {note}")
        return last_result, AdaptiveResult(
            trajectory=trajectory, final_loss_dB_km=last_loss, final_n_eff=last_neff,
            converged=converged, iterations=len(trajectory), note=note,
        )

    def _seed_core_mode(
        self, selected: List[Dict[str, Any]], core_radius: Optional[float]
    ) -> int:
        """Index of the mode with the largest power fraction inside r < core_radius.

        Falls back to 0 (the assembled fundamental) when no core radius is known or
        the fractions cannot be computed. Formulation-aware (edge vs scalar fields).
        """
        if not selected:
            return 0
        if not core_radius or core_radius <= 0:
            return 0
        best_idx, best_frac = 0, -1.0
        for i, raw in enumerate(selected):
            try:
                if raw.get("field_ez") is not None:
                    inten, cent = self._edge_field_intensity(
                        raw["basis"], raw["mesh"], raw["field_nodal"]
                    )
                else:
                    inten, cent = self._element_intensity_scalar(
                        raw["basis"], raw["mesh"], raw["field_nodal"]
                    )
                areas = self._element_areas(raw["mesh"])
                r = np.sqrt(cent[0] ** 2 + cent[1] ** 2)
                dom = raw["regions"].domain_radius_um
                p_el = np.asarray(inten) * areas
                tot = float(p_el[r < dom].sum())
                if tot <= 0:
                    continue
                frac = float(p_el[r < core_radius].sum()) / tot
            except Exception:  # noqa: BLE001 - defensive: fall back to fundamental
                logger.warning("core-seed fraction failed for mode %d", i, exc_info=True)
                continue
            if frac > best_frac:
                best_frac, best_idx = frac, i
        return best_idx

    @staticmethod
    def _size_constraints_from_mesh(mesh: Any, marked: np.ndarray) -> np.ndarray:
        """Flat gmsh ``"ST"`` list data carrying per-element target mesh sizes.

        For every triangle of *mesh* the target size is its equilateral-equivalent
        edge length ``h = sqrt(4*area/sqrt(3))``, halved on *marked* elements.
        Pinning unmarked elements at their current size makes the constraint
        self-accumulating across re-mesh rounds (the previous mesh already embodies
        all earlier refinements), while the Min-combination with the static fields
        prevents any coarsening below them.

        Returns:
            ``(12*T,)`` float array: per triangle
            ``x1 x2 x3  y1 y2 y3  z1 z2 z3  v1 v2 v3`` (gmsh list-data layout).
        """
        p, t = mesh.p, mesh.t
        xs = p[0][t]  # (3, T)
        ys = p[1][t]
        x1, y1 = p[0][t[0]], p[1][t[0]]
        x2, y2 = p[0][t[1]], p[1][t[1]]
        x3, y3 = p[0][t[2]], p[1][t[2]]
        areas = 0.5 * np.abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        h = np.sqrt(4.0 * areas / np.sqrt(3.0))
        h[np.asarray(marked, dtype=int)] *= 0.5
        zeros = np.zeros_like(xs)
        vals = np.broadcast_to(h, xs.shape)
        # (12, T) rows = [x1 x2 x3 | y1 y2 y3 | z1 z2 z3 | v1 v2 v3] -> (T, 12) flat.
        return np.vstack([xs, ys, zeros, vals]).T.reshape(-1).astype(float)

    def _track_adaptive_mode(
        self, selected: List[Dict[str, Any]], ref_field: Optional[np.ndarray],
        overlap_min: float,
    ) -> Optional[int]:
        """Index of the mode matching ``ref_field`` by common-grid intensity overlap.

        First iteration (``ref_field is None``) returns 0 (the assembled fundamental).
        Later iterations pick the max-overlap mode across the (refined) mesh; returns
        ``None`` if the best overlap is below ``overlap_min`` (tracking lost).
        """
        if not selected:
            return None
        if ref_field is None:
            return 0
        best_idx, best_ov = None, -1.0
        for i, raw in enumerate(selected):
            ov = _intensity_overlap(ref_field, self._sample_field(raw))
            if ov > best_ov:
                best_ov, best_idx = ov, i
        return best_idx if best_ov >= overlap_min else None

    def _adaptive_mark(
        self, fm_raw: Dict[str, Any], regions: _MeshRegions, theta: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Per-element indicator + Doerfler-marked element indices.

        Indicator ``eta_K = area_K * mean|psi|^2 on K`` restricted to physical glass
        walls (code 1, radius < domain), using PER-ELEMENT intensity (not nodal).
        """
        if fm_raw.get("field_ez") is not None:  # mixed-formulation raw (edge field)
            intensity, centroids = self._edge_field_intensity(
                fm_raw["basis"], fm_raw["mesh"], fm_raw["field_nodal"]
            )
        else:
            intensity, centroids = self._element_intensity_scalar(
                fm_raw["basis"], fm_raw["mesh"], fm_raw["field_nodal"]
            )
        areas = self._element_areas(fm_raw["mesh"])
        codes = regions.material_of_element
        rc = np.sqrt(centroids[0] ** 2 + centroids[1] ** 2)
        in_wall = (codes == _MAT_CODE["glass"]) & (rc < regions.domain_radius_um)
        eta = areas * intensity * in_wall
        total = float(eta.sum())
        if total <= 0.0:
            return eta, np.array([], dtype=int)
        order = np.argsort(eta)[::-1]
        cum = np.cumsum(eta[order])
        k = int(np.searchsorted(cum, theta * total)) + 1
        return eta, np.sort(order[:k])

    def _rebuild_regions(
        self, new_mesh: Any, fiber: HollowCoreFiber, base: _MeshRegions
    ) -> _MeshRegions:
        """Rebuild _MeshRegions on a refined mesh: re-derive material codes by geometry.

        skfem adaptive refinement invalidates named boundaries/subdomains, so tags are
        NOT propagated -- material codes are re-sampled from the DSL, PML/Dirichlet are
        radius-based (geometry unchanged; only the mesh was refined).
        """
        codes = self._element_material_codes(
            new_mesh, fiber, domain_r=base.domain_radius_um,
            pml_outer_r=base.pml_outer_radius_um,
        )
        return _MeshRegions(
            mesh=new_mesh, material_of_element=codes, outer_boundary_name=None,
            pml_region_name=base.pml_region_name, domain_radius_um=base.domain_radius_um,
            pml_outer_radius_um=base.pml_outer_radius_um,
        )

    def _resolve_bending(self, kwargs: Dict[str, Any]) -> BendingConfig:
        """Build a :class:`BendingConfig` from call kwargs (scalars or a config)."""
        bending = kwargs.get("bending")
        if isinstance(bending, BendingConfig):
            return bending
        return BendingConfig(
            bend_radius_m=kwargs.get("bend_radius_m"),
            bend_orientation_deg=kwargs.get("bend_orientation_deg", 0.0),
        )

    @staticmethod
    def _match_raw_mode(
        raw_modes: List[Dict[str, Any]], modes: List[ModeResult]
    ) -> Optional[Dict[str, Any]]:
        """Return the raw-mode dict whose n_eff matches the fundamental ModeResult."""
        if not modes:
            return None
        target = modes[0].n_eff
        best = None
        best_d = np.inf
        for rm in raw_modes:
            d = abs(rm["n_eff"] - target)
            if d < best_d:
                best_d = d
                best = rm
        return best

    @staticmethod
    def _mode_centroid_x(mode: Dict[str, Any], bending: BendingConfig) -> float:
        """Power-weighted centroid of the mode along the bend-plane direction (um).

        Positive => mode shifted toward the outer (higher-index) bend edge, the expected
        equivalent-straight-waveguide behaviour.
        """
        mesh = mode["mesh"]
        intensity = mode["intensity_nodal"]
        regions = mode.get("regions")
        if intensity.shape[0] == mesh.p.shape[1]:
            coords = mesh.p
        else:
            coords = mesh.p[:, mesh.t].mean(axis=1)
        # Restrict to the physical domain (exclude the PML annulus) so the centroid
        # reflects the guided field, not absorbed radiation tails in the PML.
        rc = np.sqrt(coords[0] ** 2 + coords[1] ** 2)
        dom_r = regions.domain_radius_um if regions is not None else float(np.max(rc))
        in_dom = rc <= dom_r + 1e-9
        phi = math.radians(bending.bend_orientation_deg)
        x_prime = coords[0] * math.cos(phi) + coords[1] * math.sin(phi)
        weight = intensity * in_dom
        total = float(np.sum(weight))
        if total <= 0:
            return 0.0
        return float(np.sum(x_prime * weight) / total)

    @property
    def last_raw_modes(self) -> Optional[List[Dict[str, Any]]]:
        """Read-only raw mode-field context from the last ``compute_modes`` call.

        Returns the list of raw-mode dicts parallel to the returned ``ModeResult``
        objects (same order), or ``None`` before any solve. Each dict carries the
        fields needed for field-based post-processing:

        * ``mesh`` -- the ``skfem`` mesh (vertices ``mesh.p``, triangles ``mesh.t``);
        * ``regions`` -- the :class:`_MeshRegions` (``material_of_element`` codes:
          0 = air, 1 = glass, 2 = doped core; ``domain_radius_um`` excludes the PML);
        * ``intensity_nodal`` -- ``|field|^2`` at mesh vertices (scalar path) or per
          element (vectorial path);
        * ``coords`` -- vertex coordinates aligned with the nodal intensity;
        * ``n_eff`` (complex), ``core_fraction``, ``element_n2``, ``basis``, ``field_nodal``.

        Consumed by :mod:`nexus_hcf.simulation.fiber_metrics` (surface-scattering
        ``compute_ssl``). This is a live reference, not a copy -- treat it as read-only.
        """
        return self._last_raw_modes

    def get_solver_info(self) -> Dict[str, Any]:
        """Return solver identity and capabilities (see base interface)."""
        return {
            "name": "Body-Fitted FEM Mode Solver",
            "type": "Body-fitted unstructured FEM (Tier 2)",
            "available": FEM_DEPS_AVAILABLE,
            "missing_dependency": None if FEM_DEPS_AVAILABLE else _MISSING_DEP,
            "formulation": self.config.formulation.value,
            "features": [
                "Boundary-conforming Gmsh triangular mesh (no staircasing)",
                "Adaptive element sizing (fine at membranes / core boundary)",
                "Scalar Helmholtz (P2) and full-vectorial curl-curl (Nedelec N1)",
                "Generalized eigenproblem A x = n_eff^2 B x",
                "Annular PML for leaky-mode confinement loss",
                "Smooth n_eff(lambda) for reliable chromatic dispersion",
                "Bend-loss simulation via equivalent-straight-waveguide conformal transform",
            ],
            "last_mesh": dict(self._last_mesh_info),
        }

    # ------------------------------------------------------------------ #
    # Material + formulation selection
    # ------------------------------------------------------------------ #
    def _resolve_materials(
        self, fiber: HollowCoreFiber, wavelength_um: float
    ) -> _MaterialModel:
        """Resolve per-material indices at *wavelength_um*.

        The doped-core index is ``n_glass(λ) + fiber.core_index_delta`` so solid raised-
        index cores (e.g. SMF) are modelled correctly and with the right material
        dispersion.
        """
        n_glass = (
            sellmeier_silica(wavelength_um)
            if self.use_dispersion
            else self.n_glass_default
        )
        n_doped = n_glass + float(getattr(fiber, "core_index_delta", 0.0))
        return _MaterialModel(n_air=self.n_air, n_glass=n_glass, n_doped=n_doped)

    def _is_hollow_core(self, fiber: HollowCoreFiber) -> bool:
        """True for an air-guided fiber: has an air feature and no raised solid core."""
        has_air_feature = any(
            self._element_material(el) == "air" for el in fiber.elements
        )
        return has_air_feature and fiber.core_index_delta <= 0.0

    def _pml_active(self, fiber: HollowCoreFiber) -> bool:
        """Whether to build an annular PML for this fiber.

        PML is used when explicitly requested (``config.pml_enabled``) or, automatically,
        for hollow-core fibers — their air-guided modes are *leaky* (radiate through the
        finite glass), so a PML is required both to expose the confinement loss
        (``Im(n_eff)``) and to find the air-core mode at all rather than only bound
        glass-region modes.
        """
        return self.config.pml_enabled or self._is_hollow_core(fiber)

    def _select_formulation(
        self, fiber: HollowCoreFiber, override: Optional[Any]
    ) -> FEMFormulation:
        """Resolve the effective formulation for a call.

        ``AUTO`` chooses **scalar** Helmholtz for both solid weakly-guiding cores (SMF)
        and air-guided hollow-core fibers. For air-guided modes the field is LP-like
        (``n_eff`` just below 1) and the scalar formulation with a cylindrical PML
        reproduces ``n_eff`` (~1e-5) and dispersion (correct sign/magnitude) — validated
        against the Marcatili capillary. The full-vectorial edge-element path remains
        available via an explicit ``formulation="vectorial"`` override for cases needing
        polarization splitting / quantitative vector effects.
        """
        if override is not None:
            return override if isinstance(override, FEMFormulation) else FEMFormulation(override)
        if self.config.formulation != FEMFormulation.AUTO:
            return self.config.formulation
        return FEMFormulation.SCALAR

    @staticmethod
    def _element_material(element: Any) -> str:
        """Best-effort material tag of a (possibly composite) DSL element."""
        if hasattr(element, "material"):
            return element.material
        if hasattr(element, "element"):
            return BodyFittedFEMSolver._element_material(element.element)
        if hasattr(element, "elements") and element.elements:
            return BodyFittedFEMSolver._element_material(element.elements[0])
        if hasattr(element, "base"):
            return BodyFittedFEMSolver._element_material(element.base)
        return "glass"

    # ------------------------------------------------------------------ #
    # Mesh generation (Gmsh -> meshio -> skfem)
    # ------------------------------------------------------------------ #
    def _build_mesh(
        self, fiber: HollowCoreFiber, wavelength_um: float, *, pml_active: bool = False
    ) -> _MeshRegions:
        """Generate a boundary-conforming mesh of *fiber* and tag materials.

        Strategy:
            1. Collect analytic boundary curves from the DSL (outer disk, plus the
               outer/inner contours of every Circle / Ring / Polygon element).
            2. Build the planar OCC geometry and ``fragment`` it so all internal
               interfaces are shared (conformal) and every face is a distinct region.
            3. Classify each face's material by sampling the DSL at the face centroid.
            4. Apply a Distance+Threshold size field (fine at internal interfaces, coarse
               in the bulk); optionally add an annular PML ring.
            5. Read back through meshio into a ``skfem.MeshTri`` and build a per-element
               material-code array.

        Args:
            fiber: Fiber geometry.
            wavelength_um: Wavelength (only used to size the optional PML sensibly).
            pml_active: If True, append an annular PML region outside the domain.

        Returns:
            A :class:`_MeshRegions` bundle.

        Raises:
            BodyFittedFEMError: If Gmsh fails to produce a valid 2-D mesh.
        """
        import gmsh
        import meshio
        from skfem.io.meshio import from_meshio

        outer_r = float(fiber.outer_radius)
        domain_r = outer_r * self.config.domain_factor
        pml_outer_r = domain_r + self.config.pml_thickness_um if pml_active else None

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1 if self.config.verbose_mesh else 0)
            gmsh.model.add("nexus_hcf_bodyfitted")
            occ = gmsh.model.occ

            # --- outermost disk (domain, plus PML annulus if enabled) ---
            domain_disk = occ.addDisk(0.0, 0.0, 0.0, domain_r, domain_r)
            all_faces = [(2, domain_disk)]
            if pml_outer_r is not None:
                pml_disk = occ.addDisk(0.0, 0.0, 0.0, pml_outer_r, pml_outer_r)
                all_faces.append((2, pml_disk))

            # --- internal feature curves from the DSL ---
            feature_faces = self._add_feature_faces(occ, fiber)
            all_faces.extend(feature_faces)

            # Fragment everything so interfaces are shared and faces are distinct.
            occ.fragment(all_faces, [])
            occ.synchronize()

            faces = gmsh.model.getEntities(2)
            material_curves, outer_curve_tags, pml_face_tags = self._tag_faces(
                gmsh, fiber, faces, domain_r, pml_outer_r
            )

            self._apply_size_field(gmsh, material_curves, domain_r)

            gmsh.model.mesh.generate(2)
            if self.config.mesh_order == 2:
                # Tier B: isoparametric curved triangles (triangle6 -> MeshTri2).
                # Boundary node tags do not survive the meshio round-trip for
                # second-order meshes, so the Dirichlet ring is then selected
                # geometrically (see _outer_dirichlet_dofs).
                gmsh.model.mesh.setOrder(2)

            fd, path = tempfile.mkstemp(suffix=".msh")
            os.close(fd)
            try:
                gmsh.write(path)
                mio = meshio.read(path)
            finally:
                if os.path.exists(path):
                    os.remove(path)
        except Exception as exc:  # noqa: BLE001 - re-raised as domain error with context
            raise BodyFittedFEMError(f"Gmsh mesh generation failed: {exc}") from exc
        finally:
            gmsh.finalize()

        mesh = from_meshio(mio)
        if mesh.t.shape[1] == 0:
            raise BodyFittedFEMError("Generated mesh has no elements.")

        material_of_element = self._element_material_codes(
            mesh, fiber, domain_r=domain_r, pml_outer_r=pml_outer_r
        )
        pml_name = "pml" if pml_outer_r is not None else None
        # The outermost circle always carries a Dirichlet wall. With a PML the mode is
        # absorbed in the annulus before reaching it, so this is harmless; without a PML
        # it is the bound-mode boundary condition.
        return _MeshRegions(
            mesh=mesh,
            material_of_element=material_of_element,
            outer_boundary_name="outer",
            pml_region_name=pml_name,
            domain_radius_um=domain_r,
            pml_outer_radius_um=pml_outer_r,
        )

    # ------------------------------------------------------------------ #
    # Cn-symmetric structured mesh (polarization floor closure, sec 12)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_concentric_circular(fiber: HollowCoreFiber) -> bool:
        """True iff every geometry element is a Circle centred at the origin.

        Concentric-circular geometries (capillary, step-index-like) are the ones a
        Cn-symmetric annular mesh can represent exactly; anything else (Polygon,
        eccentric/arrayed tubes, free-form) is rejected by the structured path.
        """
        from hcf_fem.geometry.primitives import Circle

        flat = list(getattr(fiber, "elements", []) or [])
        if not flat:
            return False
        tol = 1e-6
        return all(
            isinstance(el, Circle) and abs(el.cx) < tol and abs(el.cy) < tol
            for el in flat
        )

    @staticmethod
    def _cn_annular_mesh(radii: np.ndarray, n_theta: int) -> Any:
        """Build a MeshTri with EXACT C_{n_theta} rotational symmetry.

        Concentric rings at ``radii`` (starting at 0) x ``n_theta`` sectors; every
        annular quad is split by the SAME local diagonal and the centre is a fan of
        ``n_theta`` rotation-identical triangles, so the whole mesh maps to itself
        under rotation by 2*pi/n_theta (the property that protects HE11 degeneracy).
        """
        import skfem

        radii = np.asarray(radii, dtype=float)
        thetas = np.arange(n_theta) * (2.0 * np.pi / n_theta)
        pts = [(0.0, 0.0)]  # centre node 0
        for ri in radii[1:]:
            for th in thetas:
                pts.append((ri * np.cos(th), ri * np.sin(th)))
        p = np.array(pts).T

        def node(r_idx: int, j: int) -> int:  # r_idx >= 1
            return 1 + (r_idx - 1) * n_theta + (j % n_theta)

        tris = []
        for j in range(n_theta):  # centre fan (rotation-identical)
            tris.append((0, node(1, j), node(1, j + 1)))
        for r_idx in range(1, len(radii) - 1):  # annular quads (same-rule diagonal)
            for j in range(n_theta):
                a, b = node(r_idx, j), node(r_idx + 1, j)
                c, d = node(r_idx + 1, j + 1), node(r_idx, j + 1)
                tris.append((a, b, c))
                tris.append((a, c, d))
        return skfem.MeshTri(p, np.array(tris).T)

    def _structured_radii(
        self, interfaces: List[float], r_max: float, band: float
    ) -> np.ndarray:
        """Radial ring positions: membrane spacing within ``band`` of any interface,
        bulk spacing elsewhere (reuses the parent config's mesh sizes)."""
        h_fine = self.config.mesh_size_membrane_um
        h_bulk = self.config.mesh_size_bulk_um
        radii = [0.0]
        r = 0.0
        while r < r_max - 1e-9:
            near = any(abs(r - ri) < band for ri in interfaces)
            r += h_fine if near else h_bulk
            radii.append(min(r, r_max))
        return np.unique(np.array(radii))

    def _build_structured_mesh(
        self, fiber: HollowCoreFiber, pml_active: bool
    ) -> _MeshRegions:
        """Build a Cn-symmetric structured mesh + regions for a concentric-circular fiber.

        Raises:
            ValueError: if the geometry is not concentric-circular (structured path is
                opt-in and must not silently fall back to gmsh -- fail fast).
        """
        from hcf_fem.geometry.primitives import Circle

        cfg = self.config.structured_mesh
        assert cfg is not None  # routed here only when set
        if not self._is_concentric_circular(fiber):
            raise ValueError(
                "structured_mesh requires a concentric-circular geometry (all elements "
                "Circles centred at the origin); got a non-circular fiber. Use the "
                "default gmsh mesh (structured_mesh=None) for such geometries."
            )
        if not pml_active:
            raise ValueError(
                "structured_mesh currently requires a PML (the leaky vectorial "
                "polarization case); the apothem-based Dirichlet ring needs the PML "
                "outer radius. Bound-mode structured meshing is a future extension."
            )
        outer_r = float(fiber.outer_radius)
        domain_r = outer_r * self.config.domain_factor
        pml_outer_r = domain_r + self.config.pml_thickness_um
        r_max = pml_outer_r

        # Material interfaces = concentric circle radii inside the domain + the domain edge.
        try:
            flat = self._flatten_elements(list(fiber.elements))
        except Exception:  # noqa: BLE001
            flat = list(fiber.elements)
        interfaces = sorted(
            {float(el.r) for el in flat if isinstance(el, Circle) and 0 < el.r < r_max}
            | {domain_r}
        )
        radii = self._structured_radii(interfaces, r_max, cfg.interface_band_um)
        mesh = self._cn_annular_mesh(radii, cfg.n_theta)

        material_of_element = self._element_material_codes(
            mesh, fiber, domain_r=domain_r, pml_outer_r=pml_outer_r
        )
        # The n-gon outer boundary's edge midpoints sit at the apothem r*cos(pi/n);
        # use it as the Dirichlet/PML-outer radius so the geometric ring selection
        # (_outer_dirichlet_dofs) picks the outer edges (sec 12.3).
        apothem = r_max * math.cos(math.pi / cfg.n_theta)
        return _MeshRegions(
            mesh=mesh,
            material_of_element=material_of_element,
            outer_boundary_name=None,  # structured mesh carries no named boundary
            pml_region_name="pml",
            domain_radius_um=domain_r,
            pml_outer_radius_um=apothem,
        )

    def _add_feature_faces(self, occ: Any, fiber: HollowCoreFiber) -> List[Tuple[int, int]]:
        """Create OCC faces for each DSL element's analytic contour.

        Circles and the inner air of Rings become disks; Ring walls are an outer disk
        (the inner air disk is added separately so the wall is the set difference after
        fragmentation classification); Polygons become wire loops filled to surfaces.

        Args:
            occ: ``gmsh.model.occ`` handle.
            fiber: Fiber geometry.

        Returns:
            List of ``(dim, tag)`` face entities to include in the fragment operation.
        """
        faces: List[Tuple[int, int]] = []
        for element in self._flatten_elements(fiber.elements):
            if isinstance(element, Circle):
                faces.append((2, occ.addDisk(element.cx, element.cy, 0.0, element.r, element.r)))
            elif isinstance(element, Ring):
                faces.append(
                    (2, occ.addDisk(element.cx, element.cy, 0.0, element.r_outer, element.r_outer))
                )
                faces.append(
                    (2, occ.addDisk(element.cx, element.cy, 0.0, element.r_inner, element.r_inner))
                )
                # Offset-ring wall layering: split thin walls into conforming sub-annuli
                # (normal resolution by layer count; see config.wall_layers docstring).
                n_lay = self.config.wall_layers
                t_wall = element.r_outer - element.r_inner
                if n_lay and 0 < t_wall <= self.config.wall_layers_max_thickness_um:
                    for k in range(1, n_lay):
                        r_k = element.r_inner + t_wall * k / n_lay
                        faces.append((2, occ.addDisk(element.cx, element.cy, 0.0, r_k, r_k)))
            elif isinstance(element, Polygon):
                faces.append((2, self._polygon_face(occ, element.vertices)))
        return faces

    def _flatten_elements(self, elements: List[Any]) -> List[Any]:
        """Expand composite DSL elements (Array_Polar / Rotate / Union ...) to leaves.

        Returns concrete :class:`Circle` / :class:`Ring` / :class:`Polygon` instances
        with their transforms baked into coordinates, so each becomes an analytic OCC
        face.
        """
        from hcf_fem.geometry.operations import (
            Array_Polar,
            Intersect,
            Rotate,
            Subtract,
            Union,
        )

        leaves: List[Any] = []
        for el in elements:
            if isinstance(el, (Circle, Ring, Polygon)):
                leaves.append(el)
            elif isinstance(el, Rotate):
                leaves.extend(self._flatten_elements([self._apply_rotation(el)]))
            elif isinstance(el, Array_Polar):
                leaves.extend(self._flatten_elements(el.generate()))
            elif isinstance(el, (Union, Intersect)):
                leaves.extend(self._flatten_elements(el.elements))
            elif isinstance(el, Subtract):
                leaves.extend(self._flatten_elements([el.base, el.tool]))
        return leaves

    @staticmethod
    def _apply_rotation(rot: Any) -> Any:
        """Return a concrete primitive with *rot*'s rotation baked into coordinates."""
        cx, cy = rot.center
        cos_a, sin_a = math.cos(rot.angle), math.sin(rot.angle)

        def _rot(px: float, py: float) -> Tuple[float, float]:
            dx, dy = px - cx, py - cy
            return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a

        inner = rot.element
        if isinstance(inner, Circle):
            nx, ny = _rot(inner.cx, inner.cy)
            return Circle(nx, ny, inner.r, material=inner.material)
        if isinstance(inner, Ring):
            nx, ny = _rot(inner.cx, inner.cy)
            return Ring(nx, ny, inner.r_inner, inner.r_outer, material=inner.material)
        if isinstance(inner, Polygon):
            return Polygon([_rot(px, py) for px, py in inner.vertices], material=inner.material)
        # Nested composite: rotate by composing — handled by recursion in caller.
        return inner

    @staticmethod
    def _polygon_face(occ: Any, vertices: List[Tuple[float, float]]) -> int:
        """Build an OCC surface from polygon *vertices* and return its tag."""
        pts = [occ.addPoint(vx, vy, 0.0) for vx, vy in vertices]
        lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        loop = occ.addCurveLoop(lines)
        return occ.addPlaneSurface([loop])

    @staticmethod
    def _face_probe_point(gmsh: Any, dim: int, tag: int) -> Tuple[float, float, float]:
        """Return a point guaranteed inside face *tag*, plus its outer radius.

        The centre of mass (COM) is a valid interior point for solid or **off-centre**
        faces (e.g. a tube on the side of an ARF). But for a **concentric annulus**
        centred on the origin (air core / glass cladding / PML ring all share COM at the
        origin) the COM lies in the hole, not the material. Such an annulus is detected
        by its COM sitting essentially at the origin while its bounding box is large; for
        it the probe is taken at the mid-radius ``(r_in + r_out)/2`` along +x, where
        ``r_in = sqrt(r_out² − A/π)`` is recovered from the area ``A``.

        Args:
            gmsh: ``gmsh`` module handle.
            dim: Entity dimension (2 for a face).
            tag: Entity tag.

        Returns:
            ``(probe_x, probe_y, r_out)`` — an interior sample point and the face's
            bounding-box outer radius (used to detect the PML annulus).
        """
        occ = gmsh.model.occ
        area = occ.getMass(dim, tag)
        bbox = gmsh.model.getBoundingBox(dim, tag)
        r_out = max(abs(bbox[0]), abs(bbox[3]), abs(bbox[1]), abs(bbox[4]))
        com = occ.getCenterOfMass(dim, tag)
        com_r = math.hypot(com[0], com[1])
        # Concentric annulus: COM near origin but the face extends far out.
        if com_r < 0.05 * r_out:
            r_in_sq = r_out**2 - area / math.pi
            r_in = math.sqrt(r_in_sq) if r_in_sq > 0 else 0.0
            return 0.5 * (r_in + r_out), 0.0, r_out
        return com[0], com[1], r_out

    def _tag_faces(
        self,
        gmsh: Any,
        fiber: HollowCoreFiber,
        faces: List[Tuple[int, int]],
        domain_r: float,
        pml_outer_r: Optional[float],
    ) -> Tuple[Dict[str, List[int]], List[int], List[int]]:
        """Assign physical groups to faces and the outermost boundary curve.

        Each 2-D face is classified by sampling the fiber DSL at its centre of mass
        (and the PML ring by radius); physical *surface* groups are created per material
        plus an optional ``pml`` group. The physical *curve* group ``outer`` is set to
        only the single outermost circle so the Dirichlet condition is applied at the
        domain edge — never at the internal core/cladding interface (a subtle bug that
        otherwise pins the field to zero at the interface).

        Returns:
            ``(material_curves, outer_curve_tags, pml_face_tags)`` where
            ``material_curves`` maps a material name to the boundary curve tags of its
            faces (used to drive mesh refinement at interfaces).
        """
        by_material: Dict[str, List[int]] = {}
        pml_faces: List[int] = []

        for dim, tag in faces:
            px, py, r_out = self._face_probe_point(gmsh, dim, tag)
            if pml_outer_r is not None and r_out > domain_r + 1e-6:
                pml_faces.append(tag)
                continue
            material = fiber.get_material_at(px, py)
            by_material.setdefault(material, []).append(tag)

        next_phys = 1
        for material, tags in by_material.items():
            gmsh.model.addPhysicalGroup(2, tags, next_phys, name=material)
            next_phys += 1
        if pml_faces:
            gmsh.model.addPhysicalGroup(2, pml_faces, next_phys, name="pml")
            next_phys += 1

        # Outermost boundary curve: the circle at the largest radius.
        target_r = pml_outer_r if pml_outer_r is not None else domain_r
        outer_curves: List[int] = []
        for dim, tag in gmsh.model.getEntities(1):
            bbox = gmsh.model.getBoundingBox(dim, tag)
            curve_r = max(abs(bbox[0]), abs(bbox[3]), abs(bbox[1]), abs(bbox[4]))
            if abs(curve_r - target_r) < 0.01 * target_r:
                outer_curves.append(tag)
        if outer_curves:
            gmsh.model.addPhysicalGroup(1, outer_curves, next_phys, name="outer")

        # Interface curves for refinement: boundaries of every non-domain feature face.
        material_curves: Dict[str, List[int]] = {}
        for material, tags in by_material.items():
            curve_tags: List[int] = []
            for tag in tags:
                for _d, ctag in gmsh.model.getBoundary([(2, tag)], oriented=False):
                    bbox = gmsh.model.getBoundingBox(1, abs(ctag))
                    curve_r = max(abs(bbox[0]), abs(bbox[3]), abs(bbox[1]), abs(bbox[4]))
                    if abs(curve_r - target_r) >= 0.01 * target_r:
                        curve_tags.append(abs(ctag))
            if curve_tags:
                material_curves[material] = curve_tags
        return material_curves, outer_curves, pml_faces

    def _apply_size_field(
        self, gmsh: Any, material_curves: Dict[str, List[int]], domain_r: float
    ) -> None:
        """Set up a Distance+Threshold mesh-size field for adaptive refinement.

        The element size grows from ``mesh_size_membrane_um`` near internal interface
        curves to ``mesh_size_bulk_um`` in the bulk over ``mesh_growth_dist_um``.
        """
        refine_curves: List[int] = []
        for tags in material_curves.values():
            refine_curves.extend(tags)
        refine_curves = sorted(set(refine_curves))

        f = gmsh.model.mesh.field
        if refine_curves:
            f.add("Distance", 1)
            f.setNumbers(1, "CurvesList", refine_curves)
            f.setNumber(1, "Sampling", 400)
            f.add("Threshold", 2)
            f.setNumber(2, "InField", 1)
            f.setNumber(2, "SizeMin", self.config.mesh_size_membrane_um)
            f.setNumber(2, "SizeMax", self.config.mesh_size_bulk_um)
            f.setNumber(2, "DistMin", 0.0)
            f.setNumber(2, "DistMax", self.config.mesh_growth_dist_um)
            bg_field = 2
            if self.config.radiation_resolve_r_um is not None:
                # Radiation-band cap (sec 7.4.1): the leaky field in the outer glass +
                # PML is a radially traveling wave (lambda_t ~ lambda/n_glass); cap the
                # size there so it is actually resolved (>= ~4 points/wavelength), else
                # the radiation channel is aliased and Im(n_eff) becomes
                # domain-truncation-dependent garbage.
                r0 = float(self.config.radiation_resolve_r_um)
                cap = float(self.config.radiation_mesh_size_um)
                # Ball field: no constraint (1e22) inside r0, cap outside. (MathEval
                # comparisons are not supported by gmsh's mathex parser -- hard crash.)
                f.add("Ball", 3)
                f.setNumber(3, "XCenter", 0.0)
                f.setNumber(3, "YCenter", 0.0)
                f.setNumber(3, "ZCenter", 0.0)
                f.setNumber(3, "Radius", r0)
                f.setNumber(3, "VIn", 1e22)
                f.setNumber(3, "VOut", cap)
                f.add("Min", 4)
                f.setNumbers(4, "FieldsList", [2, 3])
                bg_field = 4
            if self._adaptive_size_data is not None:
                # Adaptive "remesh" strategy (mixed doc sec 9.11): the previous
                # iteration's mesh carries per-element target sizes (marked elements
                # halved, others pinned at their current size so refinement
                # accumulates across rounds). Points outside the view's triangles get
                # a huge size from PostView, so the Min keeps the static fields there.
                data = np.asarray(self._adaptive_size_data, dtype=float)
                view = gmsh.view.add("adaptive_size")
                gmsh.view.addListData(view, "ST", data.size // 12, data)
                f.add("PostView", 5)
                f.setNumber(5, "ViewTag", view)
                f.add("Min", 6)
                f.setNumbers(6, "FieldsList", [bg_field, 5])
                bg_field = 6
            f.setAsBackgroundMesh(bg_field)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        else:
            gmsh.option.setNumber("Mesh.MeshSizeMax", self.config.mesh_size_bulk_um)
        # Curvature refinement so circles are well-resolved regardless of fields.
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)

    def _element_material_codes(
        self,
        mesh: Any,
        fiber: HollowCoreFiber,
        *,
        domain_r: Optional[float] = None,
        pml_outer_r: Optional[float] = None,
    ) -> np.ndarray:
        """Return an integer material code per triangle by sampling the DSL.

        For elements in the **PML annulus** (radius between ``domain_r`` and
        ``pml_outer_r``) the material is sampled at the domain boundary instead of the
        element centroid, so the PML *continues the background cladding* (e.g. the glass
        of a capillary or ARF) rather than reverting to the air that ``get_material_at``
        returns beyond ``outer_radius``. Putting the PML in the correct background is
        essential: a hollow-core mode leaks into the (effectively infinite) glass
        cladding, so the PML must absorb in glass, not air.

        Args:
            mesh: ``skfem.MeshTri`` instance.
            fiber: Fiber geometry.
            domain_r: Physical domain radius (µm); elements beyond it are PML.
            pml_outer_r: Outer PML radius (µm), or ``None`` when PML is disabled.

        Returns:
            ``int`` array of length ``mesh.t.shape[1]`` with codes from :data:`_MAT_CODE`.
        """
        centroids = mesh.p[:, mesh.t].mean(axis=1)  # (2, n_elem)
        rc = np.sqrt(centroids[0] ** 2 + centroids[1] ** 2)
        codes = np.empty(centroids.shape[1], dtype=np.int64)
        # Background material at the domain edge (used to fill the PML annulus).
        bg_material = fiber.cladding_material if pml_outer_r is not None else None
        if bg_material is not None and domain_r is not None:
            # Sample just inside the domain boundary on +x for robustness.
            bg_material = fiber.get_material_at(domain_r * 0.999, 0.0)
        for k in range(centroids.shape[1]):
            if pml_outer_r is not None and domain_r is not None and rc[k] > domain_r:
                material = bg_material
            else:
                material = fiber.get_material_at(float(centroids[0, k]), float(centroids[1, k]))
            codes[k] = _MAT_CODE.get(material, 1)
        return codes

    def _element_index_squared(
        self, mesh: Any, codes: np.ndarray, materials: _MaterialModel
    ) -> np.ndarray:
        """Map per-element material codes to per-element n² values."""
        n_by_code = np.array(
            [materials.n_air**2, materials.n_glass**2, materials.n_doped**2]
        )
        return n_by_code[codes]

    def _air_core_neff_estimate(self, regions: _MeshRegions) -> float:
        """Estimate the air-core fundamental ``n_eff`` for the eigensolver shift target.

        Uses the capillary leading order ``n_eff ~ sqrt(1 - (j01/(k0 a))^2)`` where ``a``
        is the radius of the central air region (estimated from the air-coded element
        area near the centre) and ``j01 = 2.405``. Only used to *place the shift target*;
        the eigensolve and confinement-based selection determine the actual mode. Falls
        back to ``0.999`` if the core radius cannot be inferred.
        """
        mesh = regions.mesh
        codes = regions.material_of_element
        # Central air region radius: largest r among air elements connected to the centre,
        # approximated by the area of air elements inside the domain.
        centroids = mesh.p[:, mesh.t].mean(axis=1)
        rc = np.sqrt(centroids[0] ** 2 + centroids[1] ** 2)
        air_central = (codes == 0) & (rc < regions.domain_radius_um)
        if not np.any(air_central):
            return 0.999
        # Use the max radius reached by a contiguous-from-centre air estimate: take the
        # area of the central air blob (elements with r below the first glass ring).
        glass_r = rc[(codes == 1) & (rc < regions.domain_radius_um)]
        a_core = float(np.min(glass_r)) if glass_r.size else float(np.max(rc[air_central]))
        if a_core <= 0:
            return 0.999
        wavelength_um = getattr(self, "_current_wavelength_m", 1.55e-6) * 1e6
        k0 = 2.0 * np.pi / wavelength_um
        j01 = 2.4048255577
        arg = 1.0 - (j01 / (k0 * a_core)) ** 2
        return float(np.sqrt(arg)) if arg > 0 else 0.999

    def _pml_stretch_fields(
        self, basis: Any, regions: _MeshRegions
    ) -> Optional[Dict[str, np.ndarray]]:
        """Compute the cylindrical-PML complex coordinate-stretch fields at quadrature points.

        Implements an annular (cylindrical) PML via complex coordinate stretching of the
        radial coordinate, ``r -> r_tilde`` with ``dr_tilde/dr = s_r(r)``. Two profiles
        (selected by ``config.pml_profile``)::

            polynomial (default):  s_r = 1 - i sigma_max t^m,  t = (r-R0)/(R_pml-R0)
            conformal (opt-in):    s_r = 1 - i sigma_max/(k0 (R_pml - r))   (edge -> inf)

        ``r_tilde`` is the exact integral of ``s_r`` from ``R0`` to ``r`` for each
        profile; ``s_theta = r_tilde / r``. Inside the physical domain (``r <= R0``)
        ``s_r = s_theta = 1``. (Validated finding, design doc §6.12: neither profile nor
        ``pml_order`` lowers the confinement-loss floor; defaults reproduce the validated
        polynomial ``m=2`` behaviour exactly.)

        Under this transform the scalar/curl operators acquire an anisotropic material
        tensor; in Cartesian form, with radial unit vector ``(cos, sin)``::

            Lambda = (s_theta/s_r) * r_hat r_hat + (s_r/s_theta) * theta_hat theta_hat

        and the mass term is scaled by ``det = s_r * s_theta``. Returning these per
        quadrature point lets the (complex) bilinear forms be assembled directly.

        Args:
            basis: The assembled FE basis (provides quadrature-point global coordinates).
            regions: Mesh regions carrying ``domain_radius_um`` / ``pml_outer_radius_um``.

        Returns:
            Dict of complex arrays ``{"Lxx","Lyy","Lxy","massw"}`` shaped like the
            quadrature-point grid, or ``None`` when PML is disabled.
        """
        if regions.pml_outer_radius_um is None:
            return None

        r0 = regions.domain_radius_um
        r_pml = regions.pml_outer_radius_um
        sigma_max = self.config.pml_strength

        coords = basis.global_coordinates().value  # (2, n_elem, n_qp)
        x = coords[0]
        y = coords[1]
        r = np.sqrt(x**2 + y**2)

        in_pml = r > r0
        denom = max(r_pml - r0, 1e-12)
        r_safe = np.maximum(r, 1e-12)

        if self.config.pml_profile == "conformal":
            # Rational conformal stretch sigma = sigma_max/(k0 (R_pml - r)), which diverges
            # at R_pml (maps the PML edge to infinity; zero theoretical reflection).
            k0 = 2.0 * np.pi / (self._current_wavelength_m * 1e6)  # 1/um
            eps = 1e-6 * denom
            dist_edge = np.maximum(r_pml - r, eps)
            sigma = np.where(in_pml, sigma_max / (k0 * dist_edge), 0.0)
            s_r = np.where(in_pml, 1.0 - 1j * sigma, 1.0 + 0j)
            # r_tilde = r + i*(sigma_max/k0)*ln((R_pml-r)/(R_pml-r0))   [<=0 imag part]
            sigma_int = np.where(
                in_pml,
                (sigma_max / k0) * np.log(np.maximum(r_pml - r, eps) / denom),
                0.0,
            )
            r_tilde = np.where(in_pml, r + 1j * sigma_int, r)
        else:
            # Polynomial grading sigma = sigma_max * t^m (t = normalised PML depth).
            m = self.config.pml_order
            t = np.clip((r - r0) / denom, 0.0, 1.0)
            sigma = sigma_max * t**m
            s_r = np.where(in_pml, 1.0 - 1j * sigma, 1.0 + 0j)
            sigma_int = sigma_max * (r - r0) / (m + 1) * t**m
            r_tilde = np.where(in_pml, r - 1j * sigma_int, r)

        s_theta = np.where(in_pml & (r > 1e-12), r_tilde / r_safe, 1.0 + 0j)

        cos = np.where(r > 1e-12, x / r_safe, 1.0)
        sin = np.where(r > 1e-12, y / r_safe, 0.0)
        a_rr = s_theta / s_r
        a_tt = s_r / s_theta

        return {
            "Lxx": (a_rr * cos**2 + a_tt * sin**2).astype(np.complex128),
            "Lyy": (a_rr * sin**2 + a_tt * cos**2).astype(np.complex128),
            "Lxy": ((a_rr - a_tt) * cos * sin).astype(np.complex128),
            "massw": (s_r * s_theta).astype(np.complex128),
        }

    def _bend_n2_factor(
        self, basis: Any, regions: _MeshRegions, bending: BendingConfig
    ) -> Optional[np.ndarray]:
        """Equivalent-straight-waveguide ``exp(2 x'/R)`` factor on ``n²`` at quad points.

        For a bend of radius ``R`` in the plane at azimuth ``bend_orientation_deg``, the
        conformal map replaces ``n -> n·exp(x'/R)`` (``x'`` = bend-plane coordinate), so
        ``n² -> n²·exp(2 x'/R)``. Inside the PML annulus ``x'`` is frozen at the domain
        edge so the (already complex-stretched) PML medium does not blow up exponentially.

        Returns:
            Real array (quad-point shaped) of the ``exp(2 x'/R)`` factor, or ``None`` for
            a straight fiber.
        """
        if bending.bend_radius_m is None:
            return None
        r_bend_um = bending.bend_radius_m * 1e6
        coords = basis.global_coordinates().value  # (2, n_elem, n_qp)
        x = coords[0]
        y = coords[1]
        phi = math.radians(bending.bend_orientation_deg)
        x_prime = x * math.cos(phi) + y * math.sin(phi)
        # Freeze the tilt at the domain edge inside the PML to keep the PML medium bounded.
        x_clipped = np.clip(x_prime, -regions.domain_radius_um, regions.domain_radius_um)
        return np.exp(2.0 * x_clipped / r_bend_um)

    # ------------------------------------------------------------------ #
    # Scalar Helmholtz solve
    # ------------------------------------------------------------------ #
    def _solve_scalar(
        self,
        regions: _MeshRegions,
        materials: _MaterialModel,
        wavelength_um: float,
        n_modes: int,
        bending: Optional[BendingConfig] = None,
    ) -> List[Dict[str, Any]]:
        """Solve the scalar Helmholtz eigenproblem ``A x = n_eff² B x``.

        Weak form of ``∇²ψ + (k₀²n² − β²)ψ = 0`` with ψ = 0 on the outer boundary::

            (k₀² M_{n²} − K) ψ = β² M ψ

        The largest eigenvalues correspond to the most strongly guided modes; n_eff is
        ``sqrt(β²)/k₀``.

        When PML is enabled the stiffness picks up the anisotropic stretch tensor
        ``Lambda`` and both mass terms the ``det = s_r·s_theta`` weight (complex
        assembly), so leaky modes acquire a complex ``β²`` (loss in ``Im(n_eff)``).

        Returns:
            List of raw-mode dicts with keys ``n_eff`` (complex), ``intensity_nodal``,
            ``coords``, ``codes`` and ``element_n2`` for downstream metric extraction.
        """
        from skfem import Basis, BilinearForm, condense
        from skfem.helpers import dot, grad
        from scipy.sparse.linalg import eigs, eigsh

        mesh = regions.mesh
        element = self._scalar_element()
        basis = Basis(mesh, element, intorder=2 * self.config.element_degree)
        self._last_mesh_info["dofs"] = int(basis.N)
        k0 = 2.0 * np.pi / wavelength_um  # 1/um

        element_n2 = self._element_index_squared(mesh, regions.material_of_element, materials)
        # Per-element constant n² broadcast to quadrature points.
        n2_qp = element_n2[:, np.newaxis] * np.ones((1, basis.X.shape[1]))
        # Equivalent-straight-waveguide bend transform: n^2 -> n^2 * exp(2 x'/R).
        if bending is not None:
            bend_factor = self._bend_n2_factor(basis, regions, bending)
            if bend_factor is not None:
                n2_qp = n2_qp * bend_factor
        pml = self._pml_stretch_fields(basis, regions)
        n_max = max(materials.n_glass, materials.n_doped, materials.n_air)

        if pml is None:
            # --- Real, isotropic assembly (bound modes / no PML) ---
            @BilinearForm
            def stiffness(u, v, _w):
                return dot(grad(u), grad(v))

            @BilinearForm
            def mass(u, v, _w):
                return u * v

            @BilinearForm
            def mass_n2(u, v, w):
                return w["n2"] * u * v

            k_mat = stiffness.assemble(basis)
            m_mat = mass.assemble(basis)
            m_n2 = mass_n2.assemble(basis, n2=n2_qp)
            a_mat = k0**2 * m_n2 - k_mat
            b_mat = m_mat
            # Bound modes have real n_eff; target just below the peak index.
            sigma = (k0 * (n_max - self.config.neff_search_offset)) ** 2
        else:
            # --- Complex anisotropic assembly (cylindrical PML, leaky modes) ---
            def stiffness_pml(u, v, w):
                gu = grad(u)
                gv = grad(v)
                lgu0 = w["Lxx"] * gu[0] + w["Lxy"] * gu[1]
                lgu1 = w["Lxy"] * gu[0] + w["Lyy"] * gu[1]
                return lgu0 * gv[0] + lgu1 * gv[1]

            def mass_pml(u, v, w):
                return w["massw"] * u * v

            def mass_n2_pml(u, v, w):
                return w["massw"] * w["n2"] * u * v

            k_form = BilinearForm(stiffness_pml, dtype=np.complex128)
            m_form = BilinearForm(mass_pml, dtype=np.complex128)
            mn_form = BilinearForm(mass_n2_pml, dtype=np.complex128)
            k_mat = k_form.assemble(basis, Lxx=pml["Lxx"], Lyy=pml["Lyy"], Lxy=pml["Lxy"])
            m_mat = m_form.assemble(basis, massw=pml["massw"])
            m_n2 = mn_form.assemble(basis, massw=pml["massw"], n2=n2_qp)
            a_mat = k0**2 * m_n2 - k_mat
            b_mat = m_mat
            # Shift target: a *solid* raised-index core (e.g. a bent SMF) has a bound-like
            # n_eff just below the peak index; an air core has n_eff just below 1. Either
            # way the shift sits at the guided band, away from the radiation/PML continuum.
            if materials.n_doped > materials.n_glass + 1e-9:
                sigma = (k0 * (n_max - self.config.neff_search_offset)) ** 2
            else:
                sigma = (k0 * self._air_core_neff_estimate(regions)) ** 2

        dirichlet = self._outer_dirichlet_dofs(basis, regions)
        a_c, b_c = condense(a_mat, b_mat, D=dirichlet, expand=False)

        k_request = min(self.config.n_eig, a_c.shape[0] - 2)
        if pml is None:
            vals, vecs = self._eigsh_safe(eigsh, a_c, b_c, k_request, sigma)
        else:
            vals, vecs = self._eigs_safe(eigs, a_c, b_c, k_request, sigma)

        if self.config.high_precision_loss:
            # Keep the condensed pencil + coarse shift alive for the refinement stage
            # (scipy's eigs does not expose its internal LU; eig_refine factors once
            # at this same sigma and shares it across all accepted modes).
            self._hp_ctx = {"a_mat": a_c, "b_mat": b_c, "sigma": complex(sigma), "k0": k0}

        # With a PML on a *hollow* core the guided modes are air-leaky: cap n_eff below the
        # air index to exclude the radiation/PML continuum at n>=1. A solid raised-index
        # core keeps the peak-index cap so its bound-like (bent) mode is retained.
        solid_core = materials.n_doped > materials.n_glass + 1e-9
        if pml is not None and not solid_core:
            n_eff_cap = self.n_air - 1e-5
            if self.config.high_precision_loss:
                # High-precision mode admission (measured 2026-07, see
                # docs/design/high_precision_eigensolver.md "shice jieguo"): for LARGE
                # air cores the fundamental sits closer to n_air than the fixed 1e-5
                # margin (1 - n_eff ~ (j01/(k0 a))^2/2, e.g. 7e-7 at a=500um), so the
                # fixed cap silently promoted a higher-order mode (u ~ j03/j04) whose
                # u^2-scaled loss produced the apparent ~300 dB/km floor. Admit down to
                # a quarter-gap above the air-core estimate -- still strictly below
                # n_air, so the radiation/PML continuum at Re(n_eff) >= n_air remains
                # excluded and small-core behaviour (gap >> 1e-5) is unchanged.
                gap = max(1.0 - self._air_core_neff_estimate(regions), 1e-12)
                n_eff_cap = max(n_eff_cap, self.n_air - 0.25 * gap)
                n_eff_cap = min(n_eff_cap, self.n_air - 1e-12)
        else:
            n_eff_cap = n_max + 1e-3
        return self._collect_scalar_modes(
            vals, vecs, basis, regions, k0, n_eff_cap, element_n2, n_modes, dirichlet
        )

    def _collect_scalar_modes(
        self,
        vals: np.ndarray,
        vecs: np.ndarray,
        basis: Any,
        regions: _MeshRegions,
        k0: float,
        n_eff_cap: float,
        element_n2: np.ndarray,
        n_modes: int,
        dirichlet: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """Filter, reconstruct and package scalar eigenpairs into raw-mode dicts.

        Discards radiation / spurious eigenpairs (``n_eff.real`` outside
        ``[clamp_min_neff, n_eff_cap]``), computes per-mode core confinement, and returns
        the candidates. ``n_eff_cap`` is the peak index for bound modes, or just below the
        air index when a PML is present (air-guided modes must sit below ``n_air``).

        For the default P2-on-straight-mesh path the intensity is sampled at mesh
        vertices (fast path, behaviour unchanged); for Tier-B high-order paths
        (``mesh_order=2`` or ``element_degree != 2``) it is sampled at element
        centroids via the basis interpolator, avoiding any assumption about nodal
        DOF ordering on curved / higher-degree meshes.
        """
        mesh = regions.mesh
        higher_order = self.config.mesh_order != 1 or self.config.element_degree != 2
        order = np.argsort(np.real(vals))[::-1]
        results: List[Dict[str, Any]] = []
        for idx in order:
            beta_sq = vals[idx]
            n_eff = np.sqrt(complex(beta_sq)) / k0
            if n_eff.real < self.config.clamp_min_neff or n_eff.real > n_eff_cap:
                continue
            full = self._expand_solution(basis, dirichlet, vecs[:, idx])
            if higher_order:
                intensity, coords = self._element_intensity_scalar(basis, mesh, full)
            else:
                intensity = self._nodal_intensity(basis, full)
                # Vertex coordinates align 1:1 with the P2 nodal intensity.
                coords = mesh.p
            core_frac = self._core_confinement(mesh, intensity, regions)
            results.append(
                {
                    "n_eff": complex(n_eff),
                    "beta_sq": complex(beta_sq),
                    # Condensed-system eigenvector (view), the refinement seed.
                    "reduced_vec": vecs[:, idx],
                    "field_nodal": full,
                    "intensity_nodal": intensity,
                    "coords": coords,
                    "codes": regions.material_of_element,
                    "element_n2": element_n2,
                    "core_fraction": core_frac,
                    "basis": basis,
                    "mesh": mesh,
                    "regions": regions,
                }
            )
        return results

    # ------------------------------------------------------------------ #
    # Vectorial curl-curl solve
    # ------------------------------------------------------------------ #
    def _solve_vectorial(
        self,
        regions: _MeshRegions,
        materials: _MaterialModel,
        wavelength_um: float,
        n_modes: int,
        bending: Optional[BendingConfig] = None,
    ) -> List[Dict[str, Any]]:
        """Solve the full-vectorial transverse curl-curl eigenproblem.

        Discretises the transverse electric field with first-order Nédélec edge elements
        (``ElementTriN1``) so tangential continuity is enforced while the normal
        component is free to jump across dielectric interfaces (correct physics, no
        spurious modes). The transverse vector-wave equation::

            ∇ₜ × (∇ₜ × Eₜ) − k₀² n² Eₜ = −β² Eₜ

        assembles to the generalized eigenproblem ``(S − k₀² T) Eₜ = −β² T_e Eₜ`` where
        ``S`` is the curl-curl stiffness, ``T`` the n²-weighted edge mass and ``T_e`` the
        plain edge mass. The largest ``β²`` give the guided modes; n_eff = sqrt(β²)/k₀.

        Returns:
            List of raw-mode dicts (see :meth:`_solve_scalar`); the field is sampled to a
            transverse intensity for metric extraction.
        """
        from skfem import Basis, BilinearForm, ElementTriN1, condense
        from skfem.helpers import curl, dot
        from scipy.sparse.linalg import eigs

        mesh = regions.mesh
        basis = Basis(mesh, ElementTriN1(), intorder=4)
        self._last_mesh_info["dofs"] = int(basis.N)
        k0 = 2.0 * np.pi / wavelength_um

        element_n2 = self._element_index_squared(mesh, regions.material_of_element, materials)
        n2_qp = element_n2[:, np.newaxis] * np.ones((1, basis.X.shape[1]))
        if bending is not None:
            bend_factor = self._bend_n2_factor(basis, regions, bending)
            if bend_factor is not None:
                n2_qp = n2_qp * bend_factor
        pml = self._pml_stretch_fields(basis, regions)
        n_max = max(materials.n_glass, materials.n_doped, materials.n_air)

        if pml is None:
            @BilinearForm
            def curlcurl(u, v, _w):
                # 2-D scalar curl of an in-plane vector field: ∂Ey/∂x − ∂Ex/∂y.
                return curl(u) * curl(v)

            @BilinearForm
            def edge_mass(u, v, _w):
                return dot(u, v)

            @BilinearForm
            def edge_mass_n2(u, v, w):
                return w["n2"] * dot(u, v)

            s_mat = curlcurl.assemble(basis)
            t_e = edge_mass.assemble(basis)
            t_n2 = edge_mass_n2.assemble(basis, n2=n2_qp)
            sigma = (k0 * (n_max - self.config.neff_search_offset)) ** 2
        else:
            # Cylindrical PML for curl-curl: the out-of-plane curl term scales by the
            # inverse Jacobian determinant ``1/det``; the (n²-weighted) edge-mass term
            # by the in-plane stretch tensor ``Lambda``. Complex assembly yields leaky
            # eigenmodes with loss in ``Im(n_eff)``.
            inv_det = (1.0 / pml["massw"]).astype(np.complex128)

            def curlcurl_pml(u, v, w):
                return w["inv_det"] * curl(u) * curl(v)

            def edge_mass_pml(u, v, w):
                lu0 = w["Lxx"] * u[0] + w["Lxy"] * u[1]
                lu1 = w["Lxy"] * u[0] + w["Lyy"] * u[1]
                return lu0 * v[0] + lu1 * v[1]

            def edge_mass_n2_pml(u, v, w):
                lu0 = w["Lxx"] * u[0] + w["Lxy"] * u[1]
                lu1 = w["Lxy"] * u[0] + w["Lyy"] * u[1]
                return w["n2"] * (lu0 * v[0] + lu1 * v[1])

            s_mat = BilinearForm(curlcurl_pml, dtype=np.complex128).assemble(
                basis, inv_det=inv_det
            )
            t_e = BilinearForm(edge_mass_pml, dtype=np.complex128).assemble(
                basis, Lxx=pml["Lxx"], Lyy=pml["Lyy"], Lxy=pml["Lxy"]
            )
            t_n2 = BilinearForm(edge_mass_n2_pml, dtype=np.complex128).assemble(
                basis, Lxx=pml["Lxx"], Lyy=pml["Lyy"], Lxy=pml["Lxy"], n2=n2_qp
            )
            sigma = (k0 * self._air_core_neff_estimate(regions)) ** 2

        # (S − k₀² T_{n²}) Eₜ = −β² T_e Eₜ  ⇒  A x = β² B x with A = k₀² T_{n²} − S, B = T_e
        a_mat = k0**2 * t_n2 - s_mat
        b_mat = t_e

        # Live T-symmetry residual ||A - A^T||_1 / ||A||_1 (must be ~machine-zero for
        # the transpose-symmetric curl-curl pencil; polarization gating reads it).
        a_norm = float(abs(a_mat).sum())
        self._last_vectorial_tsym = (
            float(abs(a_mat - a_mat.T).sum()) / a_norm if a_norm > 0.0 else None
        )

        dirichlet = self._outer_dirichlet_dofs(basis, regions)
        a_c, b_c = condense(a_mat, b_mat, D=dirichlet, expand=False)

        k_request = min(self.config.n_eig, a_c.shape[0] - 2)
        vals, vecs = self._eigs_safe(eigs, a_c, b_c, k_request, sigma)

        n_eff_cap = self.n_air - 1e-5 if pml is not None else n_max + 1e-3
        order = np.argsort(np.real(vals))[::-1]
        results: List[Dict[str, Any]] = []
        for idx in order:
            beta_sq = vals[idx]
            n_eff = np.sqrt(complex(beta_sq)) / k0
            if n_eff.real < self.config.clamp_min_neff or n_eff.real > n_eff_cap:
                continue
            full = self._expand_solution(basis, dirichlet, vecs[:, idx])
            intensity, coords = self._edge_field_intensity(basis, mesh, full)
            core_frac = self._core_confinement(mesh, intensity, regions)
            results.append(
                {
                    "n_eff": complex(n_eff),
                    "field_nodal": full,
                    "intensity_nodal": intensity,
                    "coords": coords,
                    "codes": regions.material_of_element,
                    "element_n2": element_n2,
                    "core_fraction": core_frac,
                    "basis": basis,
                    "mesh": mesh,
                    "regions": regions,
                }
            )
        return results

    def _solve_vectorial_full(
        self,
        regions: _MeshRegions,
        materials: _MaterialModel,
        wavelength_um: float,
        n_modes: int,
        bending: Optional[BendingConfig] = None,
    ) -> List[Dict[str, Any]]:
        """Solve the MIXED (Eₜ, Ez) full-vector eigenproblem (N1 × P2, Kikuchi form).

        With êₜ = β·Eₜ and êz = −i·Ez the system is the symmetric generalized EVP
        ``A x = β² B x`` (design doc :doc:`docs/design/mixed_vectorial_formulation.md`)::

            A = [[k₀²T_{n²} − S_curl, 0], [0, 0]]
            B = [[T_e, −G], [−Gᵀ, S_zz]]

        where ``G = (Λ∇ₜêz, fₜ)`` (N1×P2 coupling — exactly what the Et-only reduction
        omits; it enforces the weak ``∇·(n²E)=0`` and hence the correct normal-D
        continuity at high-contrast interfaces) and
        ``S_zz = (Λ∇ₜêz, ∇ₜĝz) − k₀²(n²·det·êz, ĝz)``. PML weights: in-plane pairings
        take the Λ stretch tensor, the out-of-plane curl 1/det, the scalar mass det —
        the same mapping as the existing scalar/vectorial paths. β²=0 carries a large
        pure-gradient kernel; the shift-invert target at the air-core estimate keeps
        ARPACK away from it.

        Returns:
            List of raw-mode dicts (field_nodal = the êₜ edge part, so all downstream
            intensity/confinement post-processing is unchanged; the axial part is
            provided as ``field_ez``).
        """
        from scipy.sparse import bmat
        from scipy.sparse.linalg import eigs
        from skfem import Basis, BilinearForm, ElementTriN1, ElementTriN2, ElementTriP1, ElementTriP2
        from skfem.helpers import curl, grad

        mesh = regions.mesh
        # de Rham-COMPATIBLE pairs only: grad(P_k) subset N_k. Mixing orders (e.g. the
        # first-draft N1xP2) leaves the gradient kernel unrepresentable and leaks
        # spurious "core-like" modes across the physical window (measured: eight
        # frac~1.0 modes over 0.9984..0.9998 where only the HE11 pair belongs).
        order = self.config.full_element_order
        if order == 2:
            elem_t, elem_z, intorder = ElementTriN2(), ElementTriP2(), 6
        else:
            elem_t, elem_z, intorder = ElementTriN1(), ElementTriP1(), 4
        basis = Basis(mesh, elem_t, intorder=intorder)
        basis_z = Basis(mesh, elem_z, intorder=intorder)
        n_edge = int(basis.N)
        n_z = int(basis_z.N)
        self._last_mesh_info["dofs"] = n_edge + n_z
        k0 = 2.0 * np.pi / wavelength_um

        element_n2 = self._element_index_squared(mesh, regions.material_of_element, materials)
        n2_qp = element_n2[:, np.newaxis] * np.ones((1, basis.X.shape[1]))
        if bending is not None:
            bend_factor = self._bend_n2_factor(basis, regions, bending)
            if bend_factor is not None:
                n2_qp = n2_qp * bend_factor
        pml = self._pml_stretch_fields(basis, regions)
        n_max = max(materials.n_glass, materials.n_doped, materials.n_air)

        if pml is None:
            ones = np.ones_like(n2_qp)
            lxx = ones
            lyy = ones
            lxy = np.zeros_like(n2_qp)
            inv_det = ones
            det_w = ones
            sigma = (k0 * (n_max - self.config.neff_search_offset)) ** 2
        else:
            lxx, lyy, lxy = pml["Lxx"], pml["Lyy"], pml["Lxy"]
            inv_det = (1.0 / pml["massw"]).astype(np.complex128)
            det_w = pml["massw"]
            sigma = (k0 * self._air_core_neff_estimate(regions)) ** 2

        def curlcurl_w(u, v, w):
            return w["inv_det"] * curl(u) * curl(v)

        def edge_mass_lam(u, v, w):
            lu0 = w["Lxx"] * u[0] + w["Lxy"] * u[1]
            lu1 = w["Lxy"] * u[0] + w["Lyy"] * u[1]
            return lu0 * v[0] + lu1 * v[1]

        def edge_mass_n2_lam(u, v, w):
            lu0 = w["Lxx"] * u[0] + w["Lxy"] * u[1]
            lu1 = w["Lxy"] * u[0] + w["Lyy"] * u[1]
            return w["n2"] * (lu0 * v[0] + lu1 * v[1])

        def grad_coupling(u, v, w):
            # u: P2 scalar (êz trial), v: N1 vector (test) -> (Λ∇u)·v
            gu = grad(u)
            lg0 = w["Lxx"] * gu[0] + w["Lxy"] * gu[1]
            lg1 = w["Lxy"] * gu[0] + w["Lyy"] * gu[1]
            return lg0 * v[0] + lg1 * v[1]

        def zz_form(u, v, w):
            gu = grad(u)
            gv = grad(v)
            lg0 = w["Lxx"] * gu[0] + w["Lxy"] * gu[1]
            lg1 = w["Lxy"] * gu[0] + w["Lyy"] * gu[1]
            return (lg0 * gv[0] + lg1 * gv[1]) - k0**2 * w["n2"] * w["det_w"] * u * v

        largs = {"Lxx": lxx, "Lyy": lyy, "Lxy": lxy}
        s_curl = BilinearForm(curlcurl_w, dtype=np.complex128).assemble(basis, inv_det=inv_det)
        t_e = BilinearForm(edge_mass_lam, dtype=np.complex128).assemble(basis, **largs)
        t_n2 = BilinearForm(edge_mass_n2_lam, dtype=np.complex128).assemble(
            basis, n2=n2_qp, **largs
        )
        g_mat = BilinearForm(grad_coupling, dtype=np.complex128).assemble(
            basis_z, basis, **largs
        )  # shape (n_edge, n_z): rows = N1 test, cols = P2 trial
        s_zz = BilinearForm(zz_form, dtype=np.complex128).assemble(
            basis_z, n2=n2_qp, det_w=det_w, **largs
        )

        a_tt = k0**2 * t_n2 - s_curl

        # The mixed pencil is intentionally NON-symmetric (the divergence-constraint row
        # carries no lambda -- a test function must not depend on the eigenvalue), so the
        # transpose-symmetry polarization gate does not apply here.
        self._last_vectorial_tsym = None

        # Combined Dirichlet: tangential-E edge dofs on the outer circle + Ez = 0 there.
        d_edge = np.asarray(self._outer_dirichlet_dofs(basis, regions), dtype=np.int64)
        d_z = np.asarray(basis_z.get_dofs().flatten(), dtype=np.int64)
        free_e = np.setdiff1d(np.arange(n_edge, dtype=np.int64), d_edge)
        free_z = np.setdiff1d(np.arange(n_z, dtype=np.int64), d_z)
        a_e = a_tt[free_e][:, free_e].tocsc()
        t_ec = t_e[free_e][:, free_e].tocsc()
        g_c = g_mat[free_e][:, free_z].tocsc()
        s_zzc = s_zz[free_z][:, free_z].tocsc()

        # SCHUR-COMPLEMENT shift-invert. Eliminating ez via the constraint
        # (ez = S_zz^{-1} G^T et) gives  a_e et = lambda (t_e - G S_zz^{-1} G^T) et  with a
        # NONSINGULAR effective B. The naive stacked pencil has a rank-deficient B whose
        # ARPACK iterations returned polluted eigenvectors (an outer-air mode at nearly the
        # HE11 n_eff was picked up as an 81.8x-loss "core" mode; eigenpair residual of the
        # Schur path is ~1e-13). The shift system stays SPARSE as the block matrix
        # K = [[a_e - sigma*t_e, sigma*G], [-G^T, S_zz]]; OP = (A - sigma*B)^{-1} B.
        from scipy.sparse.linalg import LinearOperator, splu

        lu_szz = splu(s_zzc)

        def _apply_b(x: np.ndarray) -> np.ndarray:
            return t_ec @ x - g_c @ lu_szz.solve(np.asarray(g_c.T @ x).ravel())

        k_mat = bmat(
            [[a_e - sigma * t_ec, sigma * g_c], [-g_c.T, s_zzc]], format="csc"
        )
        lu_k = splu(k_mat)
        n_free_e = free_e.size

        def _op(x: np.ndarray) -> np.ndarray:
            rhs = np.concatenate(
                [_apply_b(x), np.zeros(free_z.size, dtype=np.complex128)]
            )
            return lu_k.solve(rhs)[:n_free_e]

        op = LinearOperator((n_free_e, n_free_e), matvec=_op, dtype=np.complex128)
        k_request = min(self.config.n_eig, n_free_e - 2)
        mu, vecs = eigs(op, k=k_request, which="LM")
        vals = sigma + 1.0 / mu

        n_eff_cap = self.n_air - 1e-5 if pml is not None else n_max + 1e-3
        order = np.argsort(np.real(vals))[::-1]
        results: List[Dict[str, Any]] = []
        for idx in order:
            beta_sq = vals[idx]
            n_eff = np.sqrt(complex(beta_sq)) / k0
            if n_eff.real < self.config.clamp_min_neff or n_eff.real > n_eff_cap:
                continue
            et = np.zeros(n_edge, dtype=np.complex128)
            et[free_e] = vecs[:, idx]
            ez = np.zeros(n_z, dtype=np.complex128)
            ez[free_z] = lu_szz.solve(np.asarray(g_c.T @ vecs[:, idx]).ravel())
            intensity, coords = self._edge_field_intensity(basis, mesh, et)
            core_frac = self._core_confinement(mesh, intensity, regions)
            results.append(
                {
                    "n_eff": complex(n_eff),
                    "field_nodal": et,
                    "field_ez": ez,
                    "intensity_nodal": intensity,
                    "coords": coords,
                    "codes": regions.material_of_element,
                    "element_n2": element_n2,
                    "core_fraction": core_frac,
                    "basis": basis,
                    "mesh": mesh,
                    "regions": regions,
                }
            )
        return results

    # ------------------------------------------------------------------ #
    # Eigensolver wrappers (robust to ARPACK convergence hiccups)
    # ------------------------------------------------------------------ #
    def _eigsh_safe(
        self, eigsh: Any, a_c: Any, b_c: Any, k_request: int, sigma: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Symmetric shift-invert solve with a graceful fallback.

        Args:
            eigsh: ``scipy.sparse.linalg.eigsh`` callable.
            a_c, b_c: Condensed system matrices.
            k_request: Number of eigenpairs.
            sigma: Shift-invert target.

        Returns:
            ``(eigenvalues, eigenvectors)``.

        Raises:
            BodyFittedFEMError: If both the primary and fallback solves fail.
        """
        kwargs: Dict[str, Any] = {"k": k_request, "M": b_c.tocsc(), "sigma": sigma, "which": "LM"}
        if self.config.eig_tol > 0:
            kwargs["tol"] = self.config.eig_tol
        if self.config.eig_maxiter:
            kwargs["maxiter"] = self.config.eig_maxiter
        try:
            return eigsh(a_c.tocsc(), **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Primary symmetric eigensolver failed (%s); retrying with relaxed settings.",
                exc,
                exc_info=True,
            )
            try:
                return eigsh(a_c.tocsc(), k=max(1, k_request - 2), M=b_c.tocsc(),
                             sigma=sigma, which="LM", tol=1e-7)
            except Exception as exc2:  # noqa: BLE001
                raise BodyFittedFEMError(
                    f"Scalar eigensolver failed to converge: {exc2}"
                ) from exc2

    def _eigs_safe(
        self, eigs: Any, a_c: Any, b_c: Any, k_request: int, sigma: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Non-symmetric shift-invert solve (vectorial / PML) with fallback."""
        kwargs: Dict[str, Any] = {"k": k_request, "M": b_c.tocsc(), "sigma": sigma, "which": "LM"}
        if self.config.eig_tol > 0:
            kwargs["tol"] = self.config.eig_tol
        if self.config.eig_maxiter:
            kwargs["maxiter"] = self.config.eig_maxiter
        try:
            return eigs(a_c.tocsc(), **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Primary vectorial eigensolver failed (%s); retrying with relaxed settings.",
                exc,
                exc_info=True,
            )
            try:
                return eigs(a_c.tocsc(), k=max(1, k_request - 2), M=b_c.tocsc(),
                            sigma=sigma, which="LM", tol=1e-7)
            except Exception as exc2:  # noqa: BLE001
                raise BodyFittedFEMError(
                    f"Vectorial eigensolver failed to converge: {exc2}"
                ) from exc2

    # ------------------------------------------------------------------ #
    # Solution post-processing
    # ------------------------------------------------------------------ #
    def _scalar_element(self) -> Any:
        """Return the scalar Lagrange element for ``config.element_degree``."""
        from skfem import ElementTriP2, ElementTriP3, ElementTriP4

        return {2: ElementTriP2, 3: ElementTriP3, 4: ElementTriP4}[
            self.config.element_degree
        ]()

    def _outer_dirichlet_dofs(self, basis: Any, regions: _MeshRegions) -> np.ndarray:
        """Flat DOF indices of the outermost (Dirichlet) circle.

        Tries the named boundary first (default straight meshes carry the ``outer``
        tag). Second-order gmsh meshes lose boundary tags through the meshio
        round-trip (measured; skfem prints "Failure to parse tags"), so the ring is
        then selected GEOMETRICALLY: all DOFs within a relative tolerance of the
        outermost radius (PML outer radius when present, else the domain radius).
        """
        name = regions.outer_boundary_name
        if name is not None:
            try:
                return np.asarray(basis.get_dofs(name).flatten())
            except Exception:  # noqa: BLE001 - fall through to geometric selection
                logger.info(
                    "named boundary %r unavailable on this mesh (second-order "
                    "meshes lose tags); selecting the Dirichlet ring geometrically.",
                    name,
                )
        radius = (
            regions.pml_outer_radius_um
            if regions.pml_outer_radius_um is not None
            else regions.domain_radius_um
        )
        locs = basis.doflocs
        r = np.sqrt(locs[0] ** 2 + locs[1] ** 2)
        tol = max(1e-4 * radius, 1e-9)
        dofs = np.flatnonzero(r >= radius - tol)
        if dofs.size == 0:
            raise BodyFittedFEMError(
                f"no Dirichlet DOFs found at outer radius {radius} um "
                "(geometric boundary selection failed)"
            )
        return dofs

    @staticmethod
    def _expand_solution(
        basis: Any, dirichlet: np.ndarray, reduced: np.ndarray
    ) -> np.ndarray:
        """Re-insert Dirichlet zeros so a reduced eigenvector spans all DOFs."""
        full = np.zeros(basis.N, dtype=reduced.dtype)
        interior = np.setdiff1d(np.arange(basis.N), np.asarray(dirichlet).ravel())
        full[interior] = reduced
        return full

    @staticmethod
    def _nodal_intensity(basis: Any, field: np.ndarray) -> np.ndarray:
        """Return |ψ|² sampled at mesh vertices for a scalar nodal field."""
        # P2 carries vertex + edge DOFs; the first n_vertices are the vertex values.
        n_vert = basis.mesh.p.shape[1]
        psi = field[:n_vert]
        return np.abs(psi) ** 2

    @staticmethod
    def _element_intensity_scalar(
        basis: Any, mesh: Any, field: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Per-element |ψ|² and element centroids for high-order scalar paths.

        Evaluates the field at quadrature points via the basis interpolator and
        averages per element -- no assumption about nodal DOF ordering on curved
        (``MeshTri2``) or P3/P4 meshes. Mirrors :meth:`_edge_field_intensity` for
        the scalar case.
        """
        interp = basis.interpolate(field)
        val = interp.value if hasattr(interp, "value") else interp
        val = np.asarray(val)
        intensity = np.mean(np.abs(val) ** 2, axis=-1)
        centroids = mesh.p[:, mesh.t[:3]].mean(axis=1)
        return intensity, centroids

    @staticmethod
    def _core_confinement(
        mesh: Any, intensity: np.ndarray, regions: _MeshRegions
    ) -> float:
        """Fraction of mode power inside the air core, excluding the PML annulus.

        Used to distinguish a genuine air-guided mode (fraction near 1) from spurious
        PML / cladding modes (fraction near 0). The "core" is taken as the union of all
        air-tagged elements (code 0); the normalisation excludes the PML annulus so
        absorbed tails do not skew the ratio. Computed on vertices when *intensity* is
        nodal, else per element.

        Returns:
            Power fraction in ``[0, 1]`` (0 if the field carries no power in-domain).
        """
        codes = regions.material_of_element
        r_dom = regions.domain_radius_um
        if intensity.shape[0] == mesh.p.shape[1]:
            # Nodal: map element material/radius to vertices via element membership.
            rv = np.sqrt(mesh.p[0] ** 2 + mesh.p[1] ** 2)
            in_domain = rv <= r_dom + 1e-9
            # A vertex is "air" if any incident element is air-coded.
            air_vertex = np.zeros(mesh.p.shape[1], dtype=bool)
            air_elems = mesh.t[:, codes == 0]
            air_vertex[np.unique(air_elems)] = True
            denom = float(np.sum(intensity[in_domain]))
            if denom <= 0:
                return 0.0
            return float(np.sum(intensity[in_domain & air_vertex]) / denom)
        # Element-based intensity.
        centroids = mesh.p[:, mesh.t].mean(axis=1)
        rc = np.sqrt(centroids[0] ** 2 + centroids[1] ** 2)
        in_domain = rc <= r_dom + 1e-9
        areas = BodyFittedFEMSolver._element_areas(mesh)
        denom = float(np.sum(intensity[in_domain] * areas[in_domain]))
        if denom <= 0:
            return 0.0
        air = (codes == 0) & in_domain
        return float(np.sum(intensity[air] * areas[air]) / denom)

    @staticmethod
    def _edge_field_intensity(
        basis: Any, mesh: Any, field: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project an edge-element vector field to per-element |Eₜ|² and centroids.

        Edge (Nédélec) DOFs are circulations on edges, not nodal values, so the field is
        evaluated at element centroids via the basis interpolator.

        Returns:
            ``(intensity_per_element, centroid_coords)``.
        """
        interp = basis.interpolate(field)
        # interp.value has shape (2, n_elem, n_qp) for a vector field.
        val = interp.value if hasattr(interp, "value") else interp
        val = np.asarray(val)
        if val.ndim == 3:
            intensity = np.mean(np.abs(val[0]) ** 2 + np.abs(val[1]) ** 2, axis=1)
        else:  # pragma: no cover - shape guard
            intensity = np.mean(np.abs(val) ** 2, axis=-1)
        centroids = mesh.p[:, mesh.t].mean(axis=1)
        return intensity, centroids

    def _assemble_mode_results(
        self, raw_modes: List[Dict[str, Any]], n_modes: int
    ) -> Tuple[List[ModeResult], List[Dict[str, Any]]]:
        """Convert raw-mode dicts into sorted :class:`ModeResult` objects.

        Two regimes:

        * **Air-guided (hollow-core)**: when any candidate is well confined in the air
          core (``core_fraction`` above :attr:`_AIR_CORE_FRACTION_THRESHOLD`), only such
          confined candidates are kept and ordered by **descending** ``n_eff.real``. The
          fundamental air-core mode is the most strongly bound — highest ``n_eff`` just
          below 1 — exactly as LP01 has the highest index of any mode. (Ordering by raw
          confinement loss is unreliable here because well-confined air modes all have
          near-zero, numerically noisy ``Im(n_eff)``.) This rejects the spurious
          glass-region / PML modes that share the spectral window.
        * **Bound (solid core / no PML)**: all candidates kept, ordered by ascending loss
          (``Im(n_eff) ~ 0`` ⇒ effectively by descending ``n_eff`` via the upstream sort).

        Computes confinement loss from ``Im(n_eff)``, the effective area, and stores the
        sampled field. Loss is reported as a finite (possibly very large) value — the
        extreme-loss capillary regime is handled gracefully, not clamped to infinity.

        Returns:
            ``(modes, selected_raws)`` — the final ModeResult list (<= n_modes) and the
            PARALLEL list of the raw-mode dicts they came from (consumed by the
            high-precision refinement stage, which needs the condensed eigenvectors).
        """
        core_fracs = [m.get("core_fraction", 0.0) for m in raw_modes]
        air_guided = any(f >= self._AIR_CORE_FRACTION_THRESHOLD for f in core_fracs)

        if air_guided:
            candidates = [
                m for m in raw_modes
                if m.get("core_fraction", 0.0) >= self._AIR_CORE_FRACTION_THRESHOLD
            ]
            # Fundamental = most strongly bound air mode (highest n_eff just below 1).
            candidates.sort(key=lambda m: -m["n_eff"].real)
        else:
            candidates = list(raw_modes)

        pairs: List[Tuple[ModeResult, Dict[str, Any]]] = []
        for mode in candidates:
            n_eff = mode["n_eff"]
            loss_db_km = self._confinement_loss_db_km(n_eff, mode)
            aeff = self._effective_area_um2(mode)
            field_e = self._sample_field(mode)
            pairs.append(
                (
                    ModeResult(
                        mode_index=0,
                        n_eff=n_eff,
                        loss_dB_km=loss_db_km,
                        effective_area_um2=aeff,
                        field_E=field_e,
                    ),
                    mode,
                )
            )

        if not air_guided:
            # Bound modes: order by loss (fundamental = lowest loss / highest n_eff).
            pairs.sort(key=lambda p: p[0].loss_dB_km)
        # (Air-guided already ordered by descending n_eff above.)
        pairs = pairs[:n_modes]
        for i, (mode, _raw) in enumerate(pairs):
            mode.mode_index = i
        return [p[0] for p in pairs], [p[1] for p in pairs]

    # Minimum air-core power fraction for a mode to count as air-guided (vs spurious
    # glass-region / PML modes which sit near ~0.05).
    _AIR_CORE_FRACTION_THRESHOLD: float = 0.5

    def _confinement_loss_db_km(self, n_eff: complex, mode: Dict[str, Any]) -> float:
        """Confinement loss in dB/km from the imaginary part of n_eff.

        ``α = (4π/λ)·Im(n_eff)`` [1/m] and ``loss[dB/km] = α·10³·(10/ln10)``. Without a
        PML the imaginary part is ~0 (bound mode); the value is then a clean ~0 rather
        than noise.
        """
        wavelength_m = self._current_wavelength_m
        alpha_per_m = 4.0 * np.pi * abs(n_eff.imag) / wavelength_m
        loss_db_per_m = alpha_per_m * (10.0 / np.log(10.0))
        return float(loss_db_per_m * 1000.0)

    # ------------------------------------------------------------------ #
    # Arbitrary-asymmetry birefringence / PDL (degenerate perturbation)  #
    # ------------------------------------------------------------------ #
    def compute_birefringence_perturbative(
        self,
        fiber: HollowCoreFiber,
        wavelength_nm: float,
        delta_n2: Any,
        *,
        n_modes: int = 4,
        want_dgd: bool = False,
        isolation_tol: float = 1e-5,
    ) -> PerturbativePolarization:
        """Quantitative birefringence / PDL from an arbitrary index perturbation.

        Degenerate first-order perturbation theory on the exactly-degenerate HE11 pair of
        a symmetry-preserved (structured-mesh) base: any asymmetry expressible as an index
        field ``delta(n^2)(x,y)`` (stress birefringence, thermo-optic, the l=2 part of a
        bend, an elliptical-deformation ``delta(eps)`` on the crescents, ...) lifts the
        degeneracy via a 2x2 overlap whose complex eigenvalue split gives ``B`` (real) and
        the differential loss / PDL (imaginary). This *avoids* the direct leaky eigensolve,
        which cannot resolve weak splits (ARPACK latches onto the air-line continuum).

        See :class:`PerturbativePolarization` for the validation (B ratio -> 1.000 vs an
        exact dense solve) and scope (isolated-HE11 circular base).

        Args:
            fiber: A concentric-circular base fiber (capillary / step-index).
            wavelength_nm: Wavelength in nm.
            delta_n2: The perturbation ``delta(n^2)``. Either a callable
                ``(x_um, y_um) -> array`` (both inputs ``(n_elem, n_qp)`` arrays; may
                return complex for an absorptive perturbation) or a pre-evaluated
                ``(n_elem, n_qp)`` array.
            n_modes: Base modes to solve (>= 2 to form the HE11 pair).
            want_dgd: Also return the deterministic DGD/L = ``B / c`` (ps/km).
            isolation_tol: Minimum base-degeneracy / HE11-isolation threshold for
                ``trustworthy``.

        Returns:
            A :class:`PerturbativePolarization`.

        Raises:
            ValueError: If ``config.structured_mesh`` is unset (the exact-degenerate base
                is mandatory), fewer than 2 base modes are found, the base did not activate
                the PML, or ``delta_n2`` has the wrong shape.
        """
        if self.config.structured_mesh is None:
            raise ValueError(
                "compute_birefringence_perturbative requires config.structured_mesh "
                "(the exactly-degenerate symmetric base); got None."
            )
        from scipy.linalg import eig as _dense_eig
        from skfem import BilinearForm

        self.compute_modes(fiber, wavelength_nm, n_modes=n_modes)
        raws = self.last_raw_modes
        if raws is None or len(raws) < 2:
            raise ValueError(
                f"need >= 2 base modes for the HE11 pair, got "
                f"{0 if raws is None else len(raws)}"
            )
        order = sorted(range(len(raws)), key=lambda i: -raws[i]["n_eff"].real)
        r0, r1 = raws[order[0]], raws[order[1]]
        neff0 = float(r0["n_eff"].real)
        base_degeneracy = abs(r0["n_eff"].real - r1["n_eff"].real)
        isolation = (
            abs(r1["n_eff"].real - raws[order[2]]["n_eff"].real)
            if len(order) > 2
            else float("inf")
        )
        x0, x1 = r0["field_nodal"], r1["field_nodal"]
        basis = r0["basis"]
        regions = r0["regions"]
        element_n2 = r0["element_n2"]
        k0 = 2.0 * math.pi / (wavelength_nm / 1000.0)  # per micron

        pml = self._pml_stretch_fields(basis, regions)
        if pml is None:
            raise ValueError(
                "structured-mesh base did not activate the PML; cannot assemble the "
                "vectorial perturbation operator."
            )
        n_qp = basis.X.shape[1]
        coords = basis.global_coordinates().value  # (2, n_elem, n_qp)
        if callable(delta_n2):
            dn2_qp = np.asarray(delta_n2(coords[0], coords[1]))
        else:
            dn2_qp = np.asarray(delta_n2)
        if dn2_qp.shape != (element_n2.shape[0], n_qp):
            raise ValueError(
                f"delta_n2 must evaluate to shape {(element_n2.shape[0], n_qp)}, "
                f"got {dn2_qp.shape}"
            )

        largs = {"Lxx": pml["Lxx"], "Lyy": pml["Lyy"], "Lxy": pml["Lxy"]}

        # Mass forms weighted by the anisotropic PML Lambda tensor -- MUST match the
        # solver's vectorial t_n2/b_mat (edge_mass_n2_pml); the scalar massw determinant
        # is the WRONG weight for the vectorial pencil (see design doc sec 6.1).
        def _emass(u: Any, v: Any, w: Any) -> Any:
            lu0 = w["Lxx"] * u[0] + w["Lxy"] * u[1]
            lu1 = w["Lxy"] * u[0] + w["Lyy"] * u[1]
            return lu0 * v[0] + lu1 * v[1]

        def _emass_dn2(u: Any, v: Any, w: Any) -> Any:
            lu0 = w["Lxx"] * u[0] + w["Lxy"] * u[1]
            lu1 = w["Lxy"] * u[0] + w["Lyy"] * u[1]
            return w["dn2"] * (lu0 * v[0] + lu1 * v[1])

        t_e = BilinearForm(_emass, dtype=np.complex128).assemble(basis, **largs)
        d_a = (k0**2) * BilinearForm(_emass_dn2, dtype=np.complex128).assemble(
            basis, dn2=dn2_qp, **largs
        )
        xs = (x0, x1)
        m_mat = np.array([[xs[a] @ (d_a @ xs[b]) for b in range(2)] for a in range(2)])
        n_mat = np.array([[xs[a] @ (t_e @ xs[b]) for b in range(2)] for a in range(2)])
        # Generalized 2x2 (complex-symmetric, T-product) -> first-order d(beta^2) split.
        dlam = _dense_eig(m_mat, n_mat, right=False)
        dlam = dlam[np.argsort(dlam.real)]
        dneff = (dlam[1] - dlam[0]) / (2.0 * k0**2 * neff0)  # complex n_eff split
        birefringence = float(abs(dneff.real))
        wavelength_m = wavelength_nm * 1e-9
        pdl_db_km = float(
            4.0 * math.pi * abs(dneff.imag) / wavelength_m
            * (10.0 / math.log(10.0)) * 1000.0
        )
        dgd_ps_km = None
        if want_dgd:
            c_m_s = 2.99792458e8
            dgd_ps_km = float(birefringence / c_m_s * 1e3 * 1e12)  # (B/c) s/m -> ps/km

        trustworthy = bool(
            base_degeneracy < isolation_tol and isolation > isolation_tol
        )
        note = ""
        if base_degeneracy >= isolation_tol:
            note = (
                f"base HE11 pair not degenerate (split {base_degeneracy:.2e} >= "
                f"{isolation_tol:.0e}); base is not symmetry-preserved -> untrustworthy."
            )
        elif isolation <= isolation_tol:
            note = (
                f"HE11 not isolated (gap {isolation:.2e} <= {isolation_tol:.0e}); the "
                f"isolated 2x2 may be incomplete (enlarged quasi-degenerate subspace needed)."
            )
        return PerturbativePolarization(
            birefringence=birefringence,
            pdl_dB_km=pdl_db_km,
            dgd_ps_km=dgd_ps_km,
            base_neff=neff0,
            base_degeneracy=float(base_degeneracy),
            he11_isolation=float(isolation),
            delta_neff_split=complex(dneff),
            trustworthy=trustworthy,
            note=note,
            pdl_note=(
                "PDL (imaginary split) is validated against the exact dense solve via an "
                "absorptive perturbation (ratio -> 1.0); for a real (lossless) perturbation "
                "the loss split is ~machine-zero by construction."
            ),
        )

    # ------------------------------------------------------------------ #
    # High-precision loss refinement (opt-in; design spec section 5 dataflow)
    # ------------------------------------------------------------------ #
    def _refine_final_modes(
        self,
        modes: List[ModeResult],
        raws: List[Dict[str, Any]],
        wavelength_um: float,
        formulation: FEMFormulation,
    ) -> Dict[str, Any]:
        """Refine the accepted modes' eigenvalues in place; return refine metadata.

        Pipeline stages 2-4 of docs/design/high_precision_eigensolver.md: one shared
        ``splu(A - sigma*B)`` (same sigma as the coarse solve), fixed-shift inverse
        iteration per mode, stationary T-symmetric Dot2 extraction, then overlap /
        convergence self-checks with graceful degradation (coarse value kept +
        WARNING; never silent, never raises for numerical stalls).

        Returns:
            Metadata dict: per-mode entries under ``"refine_modes"`` plus the spec's
            fundamental-mode convenience keys (``n_eff_refined``, ``refine_residual``,
            ``refine_iterations``, ``loss_algebraic_floor_db_km``). Empty-ish dict with
            ``n_eff_refined=False`` on any degradation that skips refinement entirely.
        """
        if formulation != FEMFormulation.SCALAR:
            logger.warning(
                "high_precision_loss supports the scalar formulation only; "
                "coarse eigenvalues kept (formulation=%s).",
                formulation.value,
            )
            return {"n_eff_refined": False}
        ctx = self._hp_ctx
        if ctx is None:
            logger.warning(
                "high_precision_loss enabled but no condensed-system context is "
                "available; coarse eigenvalues kept."
            )
            return {"n_eff_refined": False}
        try:
            from scipy.sparse.linalg import splu

            from hcf_fem.eig_refine import refine_eigenpair
        except Exception as exc:  # noqa: BLE001 - degradation per design spec section 7
            logger.warning(
                "eig_refine unavailable (%s); coarse eigenvalues kept.",
                exc,
                exc_info=True,
            )
            return {"n_eff_refined": False}

        a_mat = ctx["a_mat"]
        b_mat = ctx["b_mat"]
        sigma = ctx["sigma"]
        k0 = ctx["k0"]
        try:
            lu = splu((a_mat - sigma * b_mat).tocsc())
        except Exception as exc:  # noqa: BLE001 - degradation per design spec section 7
            logger.warning(
                "refinement LU factorization failed (%s); coarse eigenvalues kept.",
                exc,
                exc_info=True,
            )
            return {"n_eff_refined": False}

        cfg = self.config.refine
        per_mode: List[Dict[str, Any]] = []
        for mode, raw in zip(modes, raws):
            beta0 = raw.get("beta_sq")
            x0 = raw.get("reduced_vec")
            if beta0 is None or x0 is None:
                per_mode.append(self._refine_meta_entry(mode.mode_index, False,
                                                        float("inf"), 0, float("inf")))
                continue
            result = refine_eigenpair(
                a_mat, b_mat, beta0, x0, sigma=sigma, lu=lu, config=cfg
            )
            overlap = self._seed_overlap(x0, result.eigenvector)
            floor_db = self._loss_scale_db_km(
                abs(result.residual * result.eigenvalue), k0, mode.n_eff.real
            )
            if result.converged and overlap >= cfg.overlap_min:
                n_eff_new = complex(np.sqrt(complex(result.eigenvalue)) / k0)
                logger.info(
                    "mode %d refined: Im(n_eff) %.3e -> %.3e, residual %.2e, "
                    "iterations %d, refactored %d, overlap %.4f",
                    mode.mode_index, mode.n_eff.imag, n_eff_new.imag,
                    result.residual, result.iterations, result.refactored, overlap,
                )
                mode.n_eff = n_eff_new
                mode.loss_dB_km = self._confinement_loss_db_km(n_eff_new, raw)
                per_mode.append(self._refine_meta_entry(
                    mode.mode_index, True, result.residual, result.iterations, floor_db
                ))
            else:
                logger.warning(
                    "refinement degraded for mode %d (converged=%s, overlap=%.4f, "
                    "residual=%.2e, iterations=%d); coarse eigenvalue kept.",
                    mode.mode_index, result.converged, overlap,
                    result.residual, result.iterations,
                )
                per_mode.append(self._refine_meta_entry(
                    mode.mode_index, False, result.residual, result.iterations, floor_db
                ))

        meta: Dict[str, Any] = {"refine_modes": per_mode}
        if per_mode:
            # Spec section 4.3 convenience keys refer to the fundamental (index 0).
            for key in ("n_eff_refined", "refine_residual", "refine_iterations",
                        "loss_algebraic_floor_db_km"):
                meta[key] = per_mode[0][key]
        return meta

    @staticmethod
    def _refine_meta_entry(
        mode_index: int, refined: bool, residual: float, iterations: int,
        floor_db: float,
    ) -> Dict[str, Any]:
        """Per-mode refinement metadata entry (spec section 4.3 keys)."""
        return {
            "mode_index": mode_index,
            "n_eff_refined": refined,
            "refine_residual": float(residual),
            "refine_iterations": int(iterations),
            "loss_algebraic_floor_db_km": float(floor_db),
        }

    @staticmethod
    def _seed_overlap(seed: np.ndarray, refined: np.ndarray) -> float:
        """|Hermitian overlap| between the seed and refined eigenvectors (0..1)."""
        a = np.asarray(seed, dtype=np.complex128).ravel()
        b = np.asarray(refined, dtype=np.complex128).ravel()
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(abs(np.vdot(a, b)) / (na * nb))

    def _loss_scale_db_km(
        self, delta_im_beta_sq: float, k0: float, n_eff_real: float
    ) -> float:
        """Convert an |Im(beta^2)| uncertainty to a dB/km loss scale.

        ``Im(n_eff) = Im(beta^2) / (2 k0^2 n_re)`` then the standard loss conversion.
        Used for the conservative first-order algebraic-floor estimate
        ``|beta^2| * residual`` reported as ``loss_algebraic_floor_db_km``.
        """
        n_re = max(abs(n_eff_real), 1e-12)
        d_im_neff = delta_im_beta_sq / (2.0 * k0 * k0 * n_re)
        wavelength_m = self._current_wavelength_m
        alpha_per_m = 4.0 * np.pi * d_im_neff / wavelength_m
        return float(alpha_per_m * (10.0 / np.log(10.0)) * 1000.0)

    def _effective_area_um2(self, mode: Dict[str, Any]) -> Optional[float]:
        """Effective mode area ``A_eff = (∫I dA)² / ∫I² dA`` in µm².

        Uses the element-area-weighted intensity. For the scalar (vertex) intensity the
        element value is the mean of its three vertices.
        """
        mesh = mode["mesh"]
        areas = self._element_areas(mesh)
        intensity = mode["intensity_nodal"]
        if intensity.shape[0] == mesh.p.shape[1]:
            elem_intensity = intensity[mesh.t].mean(axis=0)
        else:
            elem_intensity = intensity
        i1 = float(np.sum(elem_intensity * areas))
        i2 = float(np.sum(elem_intensity**2 * areas))
        if i2 <= 0:
            return None
        return i1**2 / i2  # mesh coords are in µm -> area already in µm²

    @staticmethod
    def _element_areas(mesh: Any) -> np.ndarray:
        """Return triangle areas (µm²) for *mesh* via the shoelace formula."""
        p = mesh.p
        t = mesh.t
        x = p[0, t]
        y = p[1, t]
        return 0.5 * np.abs(
            (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
        )

    @staticmethod
    def _sample_field(mode: Dict[str, Any], grid: int = 64) -> np.ndarray:
        """Resample the mode intensity onto a regular grid for overlap metrics.

        The project's :meth:`SimulationResult.compute_mode_overlap` accepts a field
        array; a single-component intensity-amplitude grid is sufficient for the
        intensity-overlap fallback and keeps results JSON-light.

        Returns:
            ``(grid, grid)`` complex array of field amplitude (sqrt of intensity).
        """
        mesh = mode["mesh"]
        intensity = mode["intensity_nodal"]
        n_intensity = intensity.shape[0]
        # Align coordinates to the intensity sampling (vertices vs element centroids).
        if n_intensity == mesh.p.shape[1]:
            coords = mesh.p
        elif n_intensity == mesh.t.shape[1]:
            coords = mesh.p[:, mesh.t].mean(axis=1)
        else:  # defensive: use the stored coords, truncated to a common length
            coords = mode["coords"][:, :n_intensity]
            intensity = intensity[: coords.shape[1]]
        xs = coords[0]
        ys = coords[1]
        r = float(np.max(np.hypot(xs, ys))) or 1.0
        gx = np.linspace(-r, r, grid)
        gy = np.linspace(-r, r, grid)
        gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
        from scipy.interpolate import griddata

        amp = np.sqrt(np.maximum(intensity, 0.0))
        sampled = griddata(
            (xs, ys), amp, (gxx, gyy), method="linear", fill_value=0.0
        )
        return sampled.astype(np.complex128)

    # ``compute_modes`` sets this so loss conversion has the wavelength in metres.
    _current_wavelength_m: float = 1.55e-6

    # ------------------------------------------------------------------ #
    # Group index
    # ------------------------------------------------------------------ #
    def compute_group_index(
        self,
        fiber: HollowCoreFiber,
        wavelength_nm: float,
        *,
        mode_index: int = 0,
        delta_lambda_nm: float = 2.0,
    ) -> float:
        """Group index ``n_g`` from a smooth two-point wavelength derivative.

        ``n_g = n_eff − λ · dn_eff/dλ``. Because the body-fitted mesh removes staircasing,
        ``n_eff(λ)`` is smooth and its **first** derivative is well conditioned (unlike the
        second derivative that drives dispersion, ``n_g`` needs only first order, so a
        modest central difference suffices). This is the derivative-free-in-spirit,
        high-accuracy route discussed in ``dispersion_solver.md`` §7.2 — on the
        proof-of-concept SMF it recovers ``n_g ≈ 1.468`` (literature).

        The fiber geometry is fixed across the wavelength pair, so the same mesh is reused
        and only the material indices change — keeping the derivative free of mesh noise.

        Args:
            fiber: Fiber geometry.
            wavelength_nm: Centre wavelength in nanometres.
            mode_index: Which mode (0 = fundamental).
            delta_lambda_nm: Half-step for the central difference, in nanometres.

        Returns:
            The modal group index ``n_g`` (dimensionless).

        Raises:
            BodyFittedFEMError: If dependencies are missing or no mode is found.
        """
        if not FEM_DEPS_AVAILABLE:
            raise BodyFittedFEMError(
                f"Body-fitted FEM backend requires '{_MISSING_DEP}'."
            )
        lam0 = wavelength_nm
        h = delta_lambda_nm
        n_minus = self._neff_real_at(fiber, lam0 - h, mode_index)
        n_center = self._neff_real_at(fiber, lam0, mode_index)
        n_plus = self._neff_real_at(fiber, lam0 + h, mode_index)
        # dn_eff/dλ via central difference (per nm).
        dn_dlambda = (n_plus - n_minus) / (2.0 * h)
        return float(n_center - lam0 * dn_dlambda)

    def _neff_real_at(
        self, fiber: HollowCoreFiber, wavelength_nm: float, mode_index: int
    ) -> float:
        """Return ``Re(n_eff)`` of mode *mode_index* at *wavelength_nm*."""
        result = self.compute_modes(fiber, wavelength_nm, n_modes=mode_index + 1)
        if len(result.modes) <= mode_index:
            raise BodyFittedFEMError(
                f"Mode index {mode_index} unavailable at {wavelength_nm} nm "
                f"(found {len(result.modes)} modes)."
            )
        return result.modes[mode_index].n_eff_real


# --------------------------------------------------------------------------- #
# Convenience constructors
# --------------------------------------------------------------------------- #
class HighAccuracyBodyFittedSolver(BodyFittedFEMSolver):
    """Body-fitted solver pre-tuned for accuracy (fine membrane mesh, more eigenpairs)."""

    def __init__(self, **kwargs: Any) -> None:
        config = BodyFittedFEMConfig(
            mesh_size_membrane_um=0.15,
            mesh_size_bulk_um=2.5,
            mesh_growth_dist_um=15.0,
            n_eig=12,
        )
        super().__init__(config=config, **kwargs)


class FastBodyFittedSolver(BodyFittedFEMSolver):
    """Body-fitted solver pre-tuned for speed (coarser mesh) for optimization loops."""

    def __init__(self, **kwargs: Any) -> None:
        config = BodyFittedFEMConfig(
            mesh_size_membrane_um=0.4,
            mesh_size_bulk_um=4.0,
            mesh_growth_dist_um=10.0,
            n_eig=6,
        )
        super().__init__(config=config, **kwargs)
