"""
Chromatic dispersion solver for hollow-core fibers.

Computes the chromatic dispersion parameter ``D``, the group-velocity
dispersion (GVD) ``β₂``, the group index ``n_g`` and the group velocity
``v_g`` from the wavelength dependence of the modal effective index produced
by any :class:`~hcf_fem.base.ModeSolver`.

Physics
-------
=========================  ==========================================  =============
Quantity                   Formula                                     Unit
=========================  ==========================================  =============
Dispersion parameter ``D`` ``D  = -(λ/c)·d²n_eff/dλ²``                 ps/(nm·km)
GVD ``β₂``                  ``β₂ = (λ³/2πc²)·d²n_eff/dλ² = -Dλ²/2πc``   ps²/km
Dispersion slope ``S``     ``S = dD/dλ = -(1/c)·(d²n/dλ² + λ·d³n/dλ³)`` ps/(nm²·km)
Group index ``n_g``        ``n_g = n_eff - λ·dn_eff/dλ``               –
Group velocity ``v_g``     ``v_g = c / n_g``                           m/s
=========================  ==========================================  =============

The slope ``S`` reuses the already-sampled ``n_eff(λ)`` points — zero extra
solves. On the 5-point stencil path ``d³n/dλ³`` uses the coefficients
``[-1/2, 1, 0, -1, 1/2]/h³`` (nodes -2..+2), which is only **2nd-order**
accurate (the 5-point d² stencil is 4th-order), so the slope carries its own,
stricter step-convergence self-check (``slope_reliable``; disagreement is
WARNING-logged, never silent). With ``n_points=3`` no d³ stencil exists and the
slope stays ``None`` (documented, not an error). The polyfit path reports a
slope for ``fit_degree >= 4`` only (analytic ``np.polyder`` of the fit).

Because the effective index already contains material dispersion when the
underlying solver runs with ``use_dispersion=True`` (Sellmeier), the reported
``D`` is the *total* chromatic dispersion (material + waveguide).

.. note::
   ``D`` is a *second* derivative of ``n_eff(λ)`` and is sensitive to the
   solver's ``n_eff`` precision and to mode-identity swaps across wavelengths.
   The default ``field_overlap`` tracking follows one physical mode and makes
   ``VectorialFEMSolver`` produce grid-stable air-core (HCF) dispersion
   (SimpleTubular core=15µm: D(1550)≈+0.4–0.8 ps/(nm·km), reliable at grid≥180).
   For the highest accuracy use a high-precision backend (COMSOL via
   ``COMSOLSolver``). ``VectorialFEMSolver`` cannot represent a solid raised-index
   core (SMF) — its index map is binary air/glass. With a 5-point stencil this
   module runs a step-convergence self-check and sets
   ``DispersionResult.reliable = False`` when the result is under-resolved.

Usage
-----
    from hcf_fem import BodyFittedFEMSolver, compute_dispersion

    solver = BodyFittedFEMSolver(use_dispersion=True)
    disp = compute_dispersion(solver, fiber, center_wavelength_nm=1550)
    print(f"D = {disp.D_ps_nm_km:.2f} ps/(nm·km), n_g = {disp.group_index:.4f}")
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from hcf_fem.geometry.fiber import HollowCoreFiber
from hcf_fem.base import ModeResult, ModeSolver, SimulationResult

logger = logging.getLogger(__name__)

# Speed of light in vacuum (m/s), exact SI definition.
SPEED_OF_LIGHT: float = 299792458.0

# Valid finite-difference stencil sizes.
_VALID_N_POINTS = (3, 5)

# Valid mode-tracking strategies.
_VALID_TRACKING = ("field_overlap", "nearest_neff", "lowest_loss", "fixed_index")

# Valid derivative-extraction methods.
_VALID_FIT = ("stencil", "polyfit", "auto")

# Relative tolerance of the slope step-convergence self-check. Stricter than the
# 0.25 used for D: the d³ stencil is only 2nd-order accurate, so disagreement is
# flagged earlier (fiber_metrics_extended.md §2.1).
_SLOPE_REL_TOL = 0.20

# Minimum polyfit degree for which a dispersion slope is reported (a cubic fit's
# constant d³ is too noise-sensitive; §2.1 recommends deg >= 4 for S).
_SLOPE_MIN_POLY_DEGREE = 4


class DispersionError(RuntimeError):
    """Raised when dispersion cannot be computed (e.g. a required mode is missing)."""


@dataclass
class DispersionConfig:
    """Configuration for the chromatic dispersion solver.

    Attributes:
        delta_lambda_nm: Wavelength step (nm) for the finite-difference stencil.
        n_points: Stencil size, 3 or 5 (central differences).
        mode_tracking: How the target mode is followed across wavelengths:
            ``"field_overlap"`` (default) follows the same physical mode by
            maximizing modal field overlap with the reference — robust to the
            loss-ordering / n_eff-crossing swaps that corrupt FEM dispersion;
            it falls back to n_eff proximity when the solver returns no fields.
            ``"nearest_neff"`` follows the closest effective index,
            ``"lowest_loss"`` always takes the fundamental (lowest-loss) mode,
            ``"fixed_index"`` always takes a fixed mode index (requires
            ``mode_index``).
        n_modes: Number of modes to request from the solver at each wavelength
            (needed so the tracker has candidates to choose from).
        fit_method: How derivatives are extracted from the sampled n_eff(λ):
            ``"stencil"`` (default) uses a local 3/5-point central finite
            difference; ``"polyfit"`` least-squares fits a polynomial over a
            wider window of ``fit_window_points`` samples and differentiates it
            analytically; ``"auto"`` sweeps several wavelength-window widths
            (``auto_windows_nm``) and returns the value on the convergence
            plateau — robust for low-signal cases (e.g. ARF) where the right
            window is not known a priori. polyfit averages out per-solve noise.
        fit_window_points: Number of sample wavelengths for ``polyfit`` (odd).
        fit_degree: Polynomial degree for ``polyfit``.
        auto_windows_nm: Candidate finite-difference step widths (nm) swept by
            ``fit_method="auto"``; the converged plateau is selected.
        auto_rel_tol: Relative tolerance for the ``auto`` convergence plateau.
    """

    delta_lambda_nm: float = 5.0
    n_points: int = 5
    mode_tracking: str = "field_overlap"
    n_modes: int = 4
    fit_method: str = "stencil"
    fit_window_points: int = 11
    fit_degree: int = 4
    auto_windows_nm: tuple[float, ...] = (10.0, 20.0, 40.0, 80.0)
    auto_rel_tol: float = 0.15

    def validate(self) -> None:
        """Validate configuration; raise ``ValueError`` on bad parameters."""
        if self.n_points not in _VALID_N_POINTS:
            raise ValueError(
                f"n_points must be one of {_VALID_N_POINTS}, got {self.n_points}"
            )
        if self.delta_lambda_nm <= 0:
            raise ValueError(
                f"delta_lambda_nm must be > 0, got {self.delta_lambda_nm}"
            )
        if self.mode_tracking not in _VALID_TRACKING:
            raise ValueError(
                f"mode_tracking must be one of {_VALID_TRACKING}, got {self.mode_tracking!r}"
            )
        if self.fit_method not in _VALID_FIT:
            raise ValueError(
                f"fit_method must be one of {_VALID_FIT}, got {self.fit_method!r}"
            )
        if self.fit_method == "polyfit":
            if self.fit_degree < 2:
                raise ValueError(f"fit_degree must be >= 2, got {self.fit_degree}")
            if self.fit_window_points % 2 == 0:
                raise ValueError(
                    f"fit_window_points must be odd, got {self.fit_window_points}"
                )
            if self.fit_window_points < self.fit_degree + 1:
                raise ValueError(
                    f"fit_window_points ({self.fit_window_points}) must be "
                    f">= fit_degree+1 ({self.fit_degree + 1})"
                )
        if self.fit_method == "auto":
            if len(self.auto_windows_nm) < 2:
                raise ValueError("auto_windows_nm needs >= 2 widths for convergence")
            if any(w <= 0 for w in self.auto_windows_nm):
                raise ValueError("auto_windows_nm values must all be > 0")
            if not 0.0 < self.auto_rel_tol < 1.0:
                raise ValueError(f"auto_rel_tol must be in (0,1), got {self.auto_rel_tol}")


@dataclass
class DispersionResult:
    """Chromatic dispersion of a single mode at a center wavelength.

    Attributes:
        center_wavelength_nm: Wavelength at which dispersion is evaluated.
        mode_index: Index of the tracked mode at the center wavelength.
        n_eff_center: Real effective index at the center wavelength.
        group_index: Group index ``n_g = n_eff - λ·dn_eff/dλ``.
        group_velocity_m_s: Group velocity ``c / n_g`` (m/s).
        D_ps_nm_km: Dispersion parameter ``D`` in ps/(nm·km).
        beta2_ps2_km: Group-velocity dispersion ``β₂`` in ps²/km.
        dn_eff_dlambda: First derivative ``dn_eff/dλ`` in 1/µm.
        d2n_eff_dlambda2: Second derivative ``d²n_eff/dλ²`` in 1/µm².
        samples: Sampled ``(wavelength_nm, n_eff_real)`` pairs (ascending λ).
        method: Description of the numerical method used.
        slope_ps_nm2_km: Dispersion slope ``S = dD/dλ`` in ps/(nm²·km); ``None``
            when d³n/dλ³ is unavailable (3-point stencil, polyfit degree < 4).
        slope_reliable: Outcome of the slope-specific self-check; ``None`` when
            no slope was computed, ``False`` when the check failed (the value
            must then not be merged into performance metrics, per
            fiber_metrics_extended.md §7).
    """

    center_wavelength_nm: float
    mode_index: int
    n_eff_center: float
    group_index: float
    group_velocity_m_s: float
    D_ps_nm_km: float
    beta2_ps2_km: float
    dn_eff_dlambda: float
    d2n_eff_dlambda2: float
    samples: list[tuple[float, float]] = field(default_factory=list)
    method: str = ""
    reliable: bool = True
    reliability_note: str = ""
    slope_ps_nm2_km: float | None = None
    slope_reliable: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "center_wavelength_nm": self.center_wavelength_nm,
            "mode_index": self.mode_index,
            "n_eff_center": self.n_eff_center,
            "group_index": self.group_index,
            "group_velocity_m_s": self.group_velocity_m_s,
            "D_ps_nm_km": self.D_ps_nm_km,
            "beta2_ps2_km": self.beta2_ps2_km,
            "dn_eff_dlambda": self.dn_eff_dlambda,
            "d2n_eff_dlambda2": self.d2n_eff_dlambda2,
            "samples": [[wl, neff] for wl, neff in self.samples],
            "method": self.method,
            "reliable": self.reliable,
            "reliability_note": self.reliability_note,
            "slope_ps_nm2_km": self.slope_ps_nm2_km,
            "slope_reliable": self.slope_reliable,
        }


class DispersionCalculator:
    """Computes chromatic dispersion by differentiating ``n_eff(λ)``."""

    def __init__(
        self,
        config: DispersionConfig | None = None,
        *,
        center_mode_selector: Callable[[SimulationResult], ModeResult] | None = None,
    ):
        """Initialize with an optional configuration.

        Args:
            config: Dispersion configuration.
            center_mode_selector: Optional ``result -> ModeResult`` hook that picks
                the mode to track at the CENTER wavelength (e.g. by geometric
                core-power fraction). ``None`` keeps the default rule (the
                result's fundamental mode). Ignored for ``fixed_index`` tracking.
        """
        self.config = config or DispersionConfig()
        self.center_mode_selector = center_mode_selector

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def compute(
        self,
        solver: ModeSolver,
        fiber: HollowCoreFiber,
        center_wavelength_nm: float,
        *,
        mode_index: int | None = None,
    ) -> DispersionResult:
        """Compute dispersion at ``center_wavelength_nm`` for one tracked mode.

        Args:
            solver: Any mode solver implementing ``compute_modes``.
            fiber: Fiber geometry to simulate.
            center_wavelength_nm: Wavelength (nm) at which to evaluate dispersion.
            mode_index: Required for ``mode_tracking="fixed_index"``; otherwise
                used as the initial branch seed for ``nearest_neff``.

        Returns:
            A :class:`DispersionResult`.

        Raises:
            ValueError: Invalid configuration or missing ``mode_index`` for
                fixed-index tracking.
            DispersionError: A required mode is unavailable at a sample wavelength.
        """
        cfg = self.config
        cfg.validate()
        if cfg.mode_tracking == "fixed_index" and mode_index is None:
            raise ValueError("mode_tracking='fixed_index' requires mode_index")

        if cfg.fit_method == "auto":
            return self._compute_auto(
                solver, fiber, center_wavelength_nm, mode_index=mode_index
            )

        # Sample n_eff on one tracked mode over a symmetric offset window.
        half = (cfg.fit_window_points // 2) if cfg.fit_method == "polyfit" else (cfg.n_points // 2)
        offsets = list(range(-half, half + 1))
        offset_to_neff, tracked_index, ref_neff = self._sample_branch(
            solver, fiber, center_wavelength_nm, half, mode_index
        )

        # Extract derivatives w.r.t. λ (in µm).
        h_um = cfg.delta_lambda_nm * 1e-3
        fit_rms: float | None = None
        d3n_dl3_um3: float | None = None
        if cfg.fit_method == "polyfit":
            dn_dl_um, d2n_dl2_um2, d3_fit, fit_rms = self._polyfit_derivatives(
                offset_to_neff, h_um, cfg.fit_degree
            )
            if cfg.fit_degree >= _SLOPE_MIN_POLY_DEGREE:
                d3n_dl3_um3 = d3_fit
        else:
            dn_dl_um, d2n_dl2_um2 = self._finite_difference(offset_to_neff, h_um, cfg.n_points)
            if cfg.n_points == 5:
                d3n_dl3_um3, _, _ = self._third_derivative_5pt(offset_to_neff, h_um)

        # Convert to physical quantities (SI internally).
        result = self._assemble_result(
            center_wavelength_nm=center_wavelength_nm,
            mode_index=tracked_index,
            n_eff_center=ref_neff,
            dn_dl_um=dn_dl_um,
            d2n_dl2_um2=d2n_dl2_um2,
            offsets=offsets,
            offset_to_neff=offset_to_neff,
            d3n_dl3_um3=d3n_dl3_um3,
        )

        # Reliability self-checks (D first, then the stricter slope check which
        # also inherits a failed D verdict — S contains d²n/dλ²).
        if cfg.fit_method == "polyfit":
            result.method = (
                f"polyfit{cfg.fit_degree}_{cfg.fit_window_points}pts"
                f"_d{cfg.delta_lambda_nm:g}nm_{cfg.mode_tracking}"
            )
            self._check_polyfit_reliability(
                result, offset_to_neff, h_um, center_wavelength_nm, fit_rms
            )
            self._check_slope_reliability_polyfit(
                result, offset_to_neff, h_um, center_wavelength_nm
            )
        elif half >= 2:
            self._check_stencil_reliability(
                result, offset_to_neff, h_um, center_wavelength_nm
            )
            self._check_slope_reliability_stencil(
                result, offset_to_neff, h_um, center_wavelength_nm
            )
        return result

    def _compute_auto(
        self,
        solver: ModeSolver,
        fiber: HollowCoreFiber,
        center_wavelength_nm: float,
        *,
        mode_index: int | None = None,
    ) -> DispersionResult:
        """Auto window-width selection: sweep step widths and return the plateau.

        Computes D with a 5-point stencil at each ``auto_windows_nm`` step width,
        finds the widest run of consecutive widths whose D agrees within
        ``auto_rel_tol`` (a convergence plateau), and returns that result (the
        widest window in the plateau — most signal above the noise floor). If no
        plateau exists, returns the widest-window result flagged ``reliable=False``.
        This makes dispersion robust when the right window is unknown a priori
        (e.g. low-signal ARF, where a single fixed window is config-sensitive).
        """
        cfg = self.config
        widths = sorted(cfg.auto_windows_nm)
        results: list[DispersionResult] = []
        for dl in widths:
            sub = replace(cfg, fit_method="stencil", n_points=5, delta_lambda_nm=dl)
            results.append(
                DispersionCalculator(sub).compute(
                    solver, fiber, center_wavelength_nm, mode_index=mode_index
                )
            )
        d_vals = [r.D_ps_nm_km for r in results]

        # Longest run of consecutive widths with rel-stable, same-sign D.
        best = (0, 0)
        i = 0
        while i < len(d_vals):
            j = i
            while j + 1 < len(d_vals):
                denom = max(abs(d_vals[j]), abs(d_vals[j + 1]), 1e-9)
                stable = abs(d_vals[j + 1] - d_vals[j]) / denom <= cfg.auto_rel_tol
                if stable and d_vals[j] * d_vals[j + 1] >= 0:
                    j += 1
                else:
                    break
            if (j - i) > (best[1] - best[0]):
                best = (i, j)
            i = j + 1

        start, end = best
        d_summary = [round(d, 2) for d in d_vals]
        if end > start:
            chosen = results[end]  # widest window within the plateau
            chosen.reliable = True
            chosen.reliability_note = (
                f"auto-window converged over {widths[start]:g}-{widths[end]:g} nm "
                f"(D={chosen.D_ps_nm_km:.2f} ps/(nm·km); sweep={d_summary})"
            )
            chosen.method = (
                f"auto_window[{widths[start]:g}-{widths[end]:g}nm]_{cfg.mode_tracking}"
            )
        else:
            chosen = results[-1]  # widest window; no plateau
            chosen.reliable = False
            chosen.reliability_note = (
                f"auto-window did NOT converge across {list(widths)} nm "
                f"(D sweep={d_summary}); dispersion unreliable — refine the "
                "solver mesh/resolution or use a higher-precision backend"
            )
            chosen.method = f"auto_window[no-converge]_{cfg.mode_tracking}"
            if chosen.slope_ps_nm2_km is not None:
                # S contains d²n/dλ²: a non-convergent D invalidates S too.
                chosen.slope_reliable = False
            logger.warning("Auto-window dispersion did not converge: %s",
                           chosen.reliability_note)
        return chosen

    def compute_spectrum(
        self,
        solver: ModeSolver,
        fiber: HollowCoreFiber,
        wavelengths_nm: Sequence[float],
        *,
        mode_index: int | None = None,
    ) -> list[DispersionResult]:
        """Compute dispersion at each wavelength in ``wavelengths_nm``.

        Returns a list of :class:`DispersionResult` in the same order.
        """
        return [
            self.compute(solver, fiber, wl, mode_index=mode_index)
            for wl in wavelengths_nm
        ]

    def find_zero_dispersion_wavelength(
        self,
        solver: ModeSolver,
        fiber: HollowCoreFiber,
        wavelengths_nm: Sequence[float],
        *,
        mode_index: int | None = None,
    ) -> float | None:
        """Locate the zero-dispersion wavelength (ZDW) by scanning a range.

        Computes ``D`` at each wavelength and linearly interpolates the first
        sign change of ``D``. Returns the ZDW in nm, or ``None`` if ``D`` does
        not change sign over the supplied range.
        """
        spectrum = self.compute_spectrum(
            solver, fiber, wavelengths_nm, mode_index=mode_index
        )
        for i in range(len(spectrum) - 1):
            d0 = spectrum[i].D_ps_nm_km
            d1 = spectrum[i + 1].D_ps_nm_km
            if d0 == 0.0:
                return spectrum[i].center_wavelength_nm
            if d0 * d1 < 0:
                wl0 = spectrum[i].center_wavelength_nm
                wl1 = spectrum[i + 1].center_wavelength_nm
                # Linear interpolation of the zero crossing.
                return wl0 + (wl1 - wl0) * (0.0 - d0) / (d1 - d0)
        # Exact zero exactly at the final sample (loop above stops at len-2).
        if spectrum and spectrum[-1].D_ps_nm_km == 0.0:
            return spectrum[-1].center_wavelength_nm
        return None

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _solve(
        self, solver: ModeSolver, fiber: HollowCoreFiber, wavelength_nm: float
    ) -> SimulationResult:
        """Run the solver at a single wavelength."""
        logger.debug("Dispersion sweep: solving at %.3f nm", wavelength_nm)
        return solver.compute_modes(
            fiber, wavelength_nm=wavelength_nm, n_modes=self.config.n_modes
        )

    def _sample_branch(
        self,
        solver: ModeSolver,
        fiber: HollowCoreFiber,
        center_wavelength_nm: float,
        half: int,
        mode_index: int | None,
    ) -> tuple[dict[int, float], int, float]:
        """Sample n_eff on one tracked mode at offsets -half..+half (×delta_lambda).

        Walks outward from the center on each side, chaining the reference mode so
        the tracker follows a single physical branch.

        Returns ``(offset_to_neff, tracked_mode_index, n_eff_center)``.
        """
        center_result = self._solve(solver, fiber, center_wavelength_nm)
        center_mode = self._select_center_mode(center_result, mode_index)
        ref_neff = center_mode.n_eff_real
        tracked_index = center_mode.mode_index

        offset_to_neff: dict[int, float] = {0: ref_neff}
        for direction in (+1, -1):
            running_ref = center_mode
            for k in range(1, half + 1):
                off = direction * k
                wl = center_wavelength_nm + off * self.config.delta_lambda_nm
                result = self._solve(solver, fiber, wl)
                mode = self._select_neighbor_mode(result, running_ref, mode_index)
                offset_to_neff[off] = mode.n_eff_real
                running_ref = mode
        return offset_to_neff, tracked_index, ref_neff

    def _select_center_mode(
        self, result: SimulationResult, mode_index: int | None
    ) -> ModeResult:
        """Pick the mode to track at the center wavelength."""
        tracking = self.config.mode_tracking
        if tracking == "fixed_index":
            mode = result.get_mode(mode_index) if mode_index is not None else None
            if mode is None:
                raise DispersionError(
                    f"Mode index {mode_index} not found at center wavelength "
                    f"{result.wavelength_nm} nm"
                )
            return mode
        if self.center_mode_selector is not None:
            return self.center_mode_selector(result)
        # For nearest_neff, an explicit mode_index seeds the branch to follow.
        if tracking == "nearest_neff" and mode_index is not None:
            seed = result.get_mode(mode_index)
            if seed is not None:
                return seed
        fm = result.fundamental_mode
        if fm is None:
            raise DispersionError(
                f"No modes found at center wavelength {result.wavelength_nm} nm"
            )
        return fm

    def _select_neighbor_mode(
        self,
        result: SimulationResult,
        ref_mode: ModeResult,
        mode_index: int | None,
    ) -> ModeResult:
        """Pick the mode to track at a neighbor wavelength per the strategy."""
        tracking = self.config.mode_tracking
        if tracking == "fixed_index":
            mode = result.get_mode(mode_index) if mode_index is not None else None
            if mode is None:
                raise DispersionError(
                    f"Mode index {mode_index} not found at {result.wavelength_nm} nm"
                )
            return mode
        if tracking == "lowest_loss":
            fm = result.fundamental_mode
            if fm is None:
                raise DispersionError(f"No modes found at {result.wavelength_nm} nm")
            return fm
        if not result.modes:
            raise DispersionError(f"No modes found at {result.wavelength_nm} nm")
        if tracking == "field_overlap":
            # Follow the same physical mode by maximizing modal field overlap with
            # the reference. Robust to loss-ordering swaps (the FEM failure mode).
            # Requires field data; falls back to n_eff proximity if overlap is 0.
            scored = [
                (SimulationResult.compute_mode_overlap(ref_mode, m), m)
                for m in result.modes
            ]
            best_overlap, best_mode = max(scored, key=lambda t: t[0])
            if best_overlap > 0.0:
                return best_mode
            return min(result.modes, key=lambda m: abs(m.n_eff_real - ref_mode.n_eff_real))
        # nearest_neff
        return min(result.modes, key=lambda m: abs(m.n_eff_real - ref_mode.n_eff_real))

    @staticmethod
    def _finite_difference(
        offset_to_neff: dict[int, float], h_um: float, n_points: int
    ) -> tuple[float, float]:
        """Central finite differences of ``n_eff`` w.r.t. λ (µm).

        Returns ``(dn/dλ, d²n/dλ²)`` in 1/µm and 1/µm².
        """
        if n_points == 3:
            n_m1 = offset_to_neff[-1]
            n0 = offset_to_neff[0]
            n_p1 = offset_to_neff[1]
            first = (n_p1 - n_m1) / (2.0 * h_um)
            second = (n_p1 - 2.0 * n0 + n_m1) / (h_um * h_um)
            return first, second
        # 5-point stencil
        n_m2 = offset_to_neff[-2]
        n_m1 = offset_to_neff[-1]
        n0 = offset_to_neff[0]
        n_p1 = offset_to_neff[1]
        n_p2 = offset_to_neff[2]
        first = (-n_p2 + 8.0 * n_p1 - 8.0 * n_m1 + n_m2) / (12.0 * h_um)
        second = (-n_p2 + 16.0 * n_p1 - 30.0 * n0 + 16.0 * n_m1 - n_m2) / (
            12.0 * h_um * h_um
        )
        return first, second

    @staticmethod
    def _d_and_beta2(d2n_dl2_um2: float, lam_nm: float) -> tuple[float, float]:
        """Convert d²n/dλ² [1/µm²] to (D [ps/(nm·km)], β₂ [ps²/km])."""
        c = SPEED_OF_LIGHT
        lam_m = lam_nm * 1e-9
        d2_si = d2n_dl2_um2 * 1e12  # 1/µm² -> 1/m²
        d_ps = -(lam_m / c) * d2_si * 1e6
        beta2 = (lam_m**3 / (2.0 * math.pi * c**2)) * d2_si * 1e27
        return d_ps, beta2

    @staticmethod
    def _third_derivative_5pt(
        offset_to_neff: dict[int, float], h_um: float
    ) -> tuple[float, float, float]:
        """Third derivative d³n/dλ³ [1/µm³] from the same 5 stencil samples.

        Central coefficients ``[-1/2, 1, 0, -1, 1/2]/h³`` on nodes -2..+2
        (fiber_metrics_extended.md §2.1). Only **2nd-order** accurate — hence
        the stricter slope self-check. Also returns the forward/backward
        shifted third differences (each ≈ d³n/dλ³ at ±h/2, and whose mean is
        exactly the central value); their disagreement measures the local
        4th-difference noise that drives the ``slope_reliable`` verdict.

        Returns:
            ``(d3_central, d3_forward, d3_backward)`` in 1/µm³.
        """
        n_m2, n_m1 = offset_to_neff[-2], offset_to_neff[-1]
        n0, n_p1, n_p2 = offset_to_neff[0], offset_to_neff[1], offset_to_neff[2]
        h3 = h_um**3
        d3_fwd = (n_p2 - 3.0 * n_p1 + 3.0 * n0 - n_m1) / h3
        d3_bwd = (n_p1 - 3.0 * n0 + 3.0 * n_m1 - n_m2) / h3
        return 0.5 * (d3_fwd + d3_bwd), d3_fwd, d3_bwd

    @staticmethod
    def _slope_from_derivatives(
        d2n_dl2_um2: float, d3n_dl3_um3: float, lam_nm: float
    ) -> float:
        """Convert d²n/dλ² [1/µm²] + d³n/dλ³ [1/µm³] to S [ps/(nm²·km)].

        ``S = dD/dλ = -(1/c)·(d²n/dλ² + λ·d³n/dλ³)`` (product rule on
        ``D = -(λ/c)·d²n/dλ²``). SI internally, mirroring :meth:`_d_and_beta2`:
        1/µm² -> 1/m² (×1e12), 1/µm³ -> 1/m³ (×1e18), then
        ``S[ps/(nm²·km)] = S[s/m³] × 1e-3``.
        """
        c = SPEED_OF_LIGHT
        lam_m = lam_nm * 1e-9
        d2_si = d2n_dl2_um2 * 1e12
        d3_si = d3n_dl3_um3 * 1e18
        s_si = -(d2_si + lam_m * d3_si) / c
        return s_si * 1e-3

    @staticmethod
    def _polyfit_derivatives(
        offset_to_neff: dict[int, float], h_um: float, degree: int
    ) -> tuple[float, float, float | None, float]:
        """Least-squares polynomial fit of n_eff vs λ; analytic derivatives at center.

        Fitting over a wide window and differentiating the smooth fit averages out
        per-sample noise (regression), unlike a local finite difference.

        Returns ``(dn/dλ [1/µm], d²n/dλ² [1/µm²], d³n/dλ³ [1/µm³] or None,
        fit_rms)``; the third derivative is ``None`` for ``degree < 3``.
        """
        offs = sorted(offset_to_neff)
        x = np.array([o * h_um for o in offs])  # λ - λ0 in µm
        y = np.array([offset_to_neff[o] for o in offs])
        coeffs = np.polyfit(x, y, degree)
        poly = np.poly1d(coeffs)
        rms = float(np.sqrt(np.mean((y - poly(x)) ** 2)))
        d1 = float(np.polyder(poly, 1)(0.0))
        d2 = float(np.polyder(poly, 2)(0.0))
        d3 = float(np.polyder(poly, 3)(0.0)) if degree >= 3 else None
        return d1, d2, d3, rms

    def _check_stencil_reliability(
        self,
        result: DispersionResult,
        offset_to_neff: dict[int, float],
        h_um: float,
        center_wavelength_nm: float,
    ) -> None:
        """Step-convergence self-check for the finite-difference path.

        Compares the 3-point 2nd-derivative at step h vs step 2h (both from the
        existing inner ±2 samples). Disagreement => n_eff(λ) under-resolved for
        d²n/dλ². A SAFETY NET, not a grid-convergence guarantee.
        """
        n_m2, n_m1, n0 = offset_to_neff[-2], offset_to_neff[-1], offset_to_neff[0]
        n_p1, n_p2 = offset_to_neff[1], offset_to_neff[2]
        d2_h = (n_p1 - 2.0 * n0 + n_m1) / (h_um * h_um)
        d2_2h = (n_p2 - 2.0 * n0 + n_m2) / (4.0 * h_um * h_um)
        d_h, _ = self._d_and_beta2(d2_h, center_wavelength_nm)
        d_2h, _ = self._d_and_beta2(d2_2h, center_wavelength_nm)
        denom = max(abs(d_h), abs(d_2h), 1e-9)
        if d_h * d_2h < 0 or abs(d_h - d_2h) / denom > 0.25:
            result.reliable = False
            result.reliability_note = (
                f"dispersion not step-convergent "
                f"(D[h]={d_h:.1f}, D[2h]={d_2h:.1f} ps/(nm·km)); "
                "n_eff(λ) likely under-resolved for d²n/dλ² — use a "
                "higher-precision solver (e.g. COMSOL) or analytic n_eff"
            )
            logger.warning("Dispersion result flagged unreliable: %s",
                           result.reliability_note)

    def _check_polyfit_reliability(
        self,
        result: DispersionResult,
        offset_to_neff: dict[int, float],
        h_um: float,
        center_wavelength_nm: float,
        fit_rms: float | None,
    ) -> None:
        """Degree-stability self-check for the polyfit path.

        Compares D from the configured degree against a lower-degree fit. If the
        dispersion swings with polynomial degree (or flips sign), the data is
        noise-dominated / under-resolved. Records the fit RMS in the note.
        """
        deg_lo = max(2, self.config.fit_degree - 2)
        _, d2_lo, _, _ = self._polyfit_derivatives(offset_to_neff, h_um, deg_lo)
        d_lo, _ = self._d_and_beta2(d2_lo, center_wavelength_nm)
        d_hi = result.D_ps_nm_km
        denom = max(abs(d_hi), abs(d_lo), 1e-9)
        note = f"polyfit rms={fit_rms:.1e}" if fit_rms is not None else "polyfit"
        if d_hi * d_lo < 0 or abs(d_hi - d_lo) / denom > 0.25:
            result.reliable = False
            result.reliability_note = (
                f"polyfit D unstable vs degree "
                f"(D[deg{self.config.fit_degree}]={d_hi:.1f}, "
                f"D[deg{deg_lo}]={d_lo:.1f} ps/(nm·km); {note}); "
                "n_eff(λ) likely under-resolved — use a higher-precision solver"
            )
            logger.warning("Dispersion result flagged unreliable: %s",
                           result.reliability_note)
        else:
            result.reliability_note = note

    # ------------------------------------------------------------------ #
    # Slope (S = dD/dλ) self-checks — stricter than the D checks because the
    # d³ estimate is one accuracy order lower (fiber_metrics_extended.md §2.1).
    # ------------------------------------------------------------------ #
    def _check_slope_reliability_stencil(
        self,
        result: DispersionResult,
        offset_to_neff: dict[int, float],
        h_um: float,
        center_wavelength_nm: float,
    ) -> None:
        """Step-convergence self-check for the stencil-path slope.

        Compares S built from the forward- vs backward-shifted third
        differences (their mean is exactly the reported central d³; their
        spread is the local 4th-difference noise, the d³ analogue of the
        h-vs-2h D check but a full accuracy order more sensitive). Any
        disagreement beyond ``_SLOPE_REL_TOL`` — or a failed D check, since S
        contains d²n/dλ² — flags ``slope_reliable=False`` with a WARNING.
        """
        if result.slope_ps_nm2_km is None:
            return
        _, d3_fwd, d3_bwd = self._third_derivative_5pt(offset_to_neff, h_um)
        d2 = result.d2n_eff_dlambda2
        s_fwd = self._slope_from_derivatives(d2, d3_fwd, center_wavelength_nm)
        s_bwd = self._slope_from_derivatives(d2, d3_bwd, center_wavelength_nm)
        self._apply_slope_verdict(result, s_fwd, s_bwd, "fwd/bwd d3")

    def _check_slope_reliability_polyfit(
        self,
        result: DispersionResult,
        offset_to_neff: dict[int, float],
        h_um: float,
        center_wavelength_nm: float,
    ) -> None:
        """Degree-stability self-check for the polyfit-path slope.

        Compares S at the configured degree against the degree-1 fit (still
        >= 3, so d³ remains defined). A slope that swings with polynomial
        degree is noise-dominated. Inherits a failed D check.
        """
        if result.slope_ps_nm2_km is None:
            return
        deg_lo = self.config.fit_degree - 1
        _, d2_lo, d3_lo, _ = self._polyfit_derivatives(offset_to_neff, h_um, deg_lo)
        if d3_lo is None:  # defensive: cannot happen for fit_degree >= 4
            return
        s_hi = result.slope_ps_nm2_km
        s_lo = self._slope_from_derivatives(d2_lo, d3_lo, center_wavelength_nm)
        self._apply_slope_verdict(
            result, s_hi, s_lo, f"deg{self.config.fit_degree}/deg{deg_lo}"
        )

    @staticmethod
    def _apply_slope_verdict(
        result: DispersionResult, s_a: float, s_b: float, what: str
    ) -> None:
        """Set ``slope_reliable`` from two slope estimates + the D verdict."""
        denom = max(abs(s_a), abs(s_b), 1e-12)
        sign_flip = s_a * s_b < 0 and max(abs(s_a), abs(s_b)) > 1e-12
        consistent = (not sign_flip) and abs(s_a - s_b) / denom <= _SLOPE_REL_TOL
        result.slope_reliable = bool(result.reliable and consistent)
        if not result.slope_reliable:
            note = (
                f"slope not step-convergent ({what}: S_a={s_a:.4g}, "
                f"S_b={s_b:.4g} ps/(nm^2*km))"
                if not consistent
                else "slope inherits the failed D self-check"
            )
            result.reliability_note = (
                f"{result.reliability_note}; {note}" if result.reliability_note else note
            )
            logger.warning("Dispersion slope flagged unreliable: %s", note)

    def _assemble_result(
        self,
        *,
        center_wavelength_nm: float,
        mode_index: int,
        n_eff_center: float,
        dn_dl_um: float,
        d2n_dl2_um2: float,
        offsets: list[int],
        offset_to_neff: dict[int, float],
        d3n_dl3_um3: float | None = None,
    ) -> DispersionResult:
        """Convert derivatives to D / β₂ / S / n_g / v_g and build the result."""
        c = SPEED_OF_LIGHT
        lam0_m = center_wavelength_nm * 1e-9

        # D and β₂ from d²n/dλ² (shared conversion, also used by the self-check).
        d_ps_nm_km, beta2_ps2_km = self._d_and_beta2(d2n_dl2_um2, center_wavelength_nm)

        # Dispersion slope S from d³n/dλ³ (None when the stencil cannot form d³).
        slope_ps_nm2_km: float | None = None
        if d3n_dl3_um3 is not None:
            slope_ps_nm2_km = self._slope_from_derivatives(
                d2n_dl2_um2, d3n_dl3_um3, center_wavelength_nm
            )

        # Group index and group velocity (dn/dλ: 1/µm -> 1/m).
        dn_dl_si = dn_dl_um * 1e6
        n_g = n_eff_center - lam0_m * dn_dl_si
        v_g = c / n_g if n_g != 0 else float("inf")

        samples = sorted(
            (
                (center_wavelength_nm + off * self.config.delta_lambda_nm, offset_to_neff[off])
                for off in offsets
            ),
            key=lambda t: t[0],
        )

        method = (
            f"central_fd_{self.config.n_points}pt"
            f"_d{self.config.delta_lambda_nm:g}nm"
            f"_{self.config.mode_tracking}"
        )

        return DispersionResult(
            center_wavelength_nm=center_wavelength_nm,
            mode_index=mode_index,
            n_eff_center=n_eff_center,
            group_index=n_g,
            group_velocity_m_s=v_g,
            D_ps_nm_km=d_ps_nm_km,
            beta2_ps2_km=beta2_ps2_km,
            dn_eff_dlambda=dn_dl_um,
            d2n_eff_dlambda2=d2n_dl2_um2,
            samples=samples,
            method=method,
            slope_ps_nm2_km=slope_ps_nm2_km,
            slope_reliable=True if slope_ps_nm2_km is not None else None,
        )


def compute_dispersion(
    solver: ModeSolver,
    fiber: HollowCoreFiber,
    center_wavelength_nm: float,
    *,
    config: DispersionConfig | None = None,
    mode_index: int | None = None,
) -> DispersionResult:
    """Convenience wrapper around :class:`DispersionCalculator`.

    Args:
        solver: Any mode solver implementing ``compute_modes``.
        fiber: Fiber geometry to simulate.
        center_wavelength_nm: Wavelength (nm) at which to evaluate dispersion.
        config: Optional :class:`DispersionConfig`.
        mode_index: Optional mode index (required for fixed-index tracking).

    Returns:
        A :class:`DispersionResult`.
    """
    return DispersionCalculator(config).compute(
        solver, fiber, center_wavelength_nm, mode_index=mode_index
    )
