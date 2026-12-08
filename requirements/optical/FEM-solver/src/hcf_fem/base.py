"""
Base classes for simulation interfaces.

This module defines the abstract interface that all simulation
backends must implement.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np

from hcf_fem.geometry.fiber import HollowCoreFiber

# ---------------------------------------------------------------------------
# Performance metric registry — single source of truth for labels/units/format
# ---------------------------------------------------------------------------
METRIC_REGISTRY: Dict[str, Dict[str, str]] = {
    "loss_dB_km":              {"label": "Loss",  "unit": "dB/km", "format": ".4f"},
    "neff":                    {"label": "neff",  "unit": "",      "format": ".6f"},
    "effective_area_um2":      {"label": "Aeff",  "unit": "um^2",  "format": ".1f"},
    "hom_extinction_ratio_dB": {"label": "HOMER", "unit": "dB",    "format": ".1f"},
    "imi_dB":                  {"label": "IMI",   "unit": "dB",    "format": ".1f"},
    "effective_mode_count":    {"label": "Modes", "unit": "",      "format": "d"},
    "mpi_dB":                  {"label": "MPI",   "unit": "dB",    "format": ".1f"},
    "fm_mode_purity":          {"label": "Purity","unit": "",      "format": ".4f"},
    "dispersion_ps_nm_km":     {"label": "Dispersion", "unit": "ps/(nm·km)", "format": ".2f"},
    "group_index":             {"label": "n_g",   "unit": "",      "format": ".4f"},
    "dispersion_slope_ps_nm2_km": {"label": "Dispersion slope", "unit": "ps/(nm^2*km)", "format": ".4f"},
    "fab_difficulty_score":    {"label": "Fab difficulty", "unit": "/10", "format": ".1f"},
    "stability_score":         {"label": "Stability", "unit": "", "format": ".3f"},
    "min_delta_neff":          {"label": "Min dn_eff (FM-HOM)", "unit": "", "format": ".2e"},
    "polarization_sensitivity_b_per_pct": {"label": "Pol. sensitivity", "unit": "B/%ellip", "format": ".2e"},
    "verified_loss_dB_km":     {"label": "Verified loss", "unit": "dB/km", "format": ".4f"},
}


def get_metric_label(name: str) -> str:
    """Return the human-readable label for a metric, falling back to *name*."""
    return METRIC_REGISTRY.get(name, {}).get("label", name)


def get_metric_unit(name: str) -> str:
    """Return the unit string for a metric, falling back to empty string."""
    return METRIC_REGISTRY.get(name, {}).get("unit", "")


def format_metric_value(name: str, value: Any) -> str:
    """Format a metric value using the registry format spec.

    Falls back to ``str(value)`` for unknown metrics.
    """
    if value is None:
        return "-"
    fmt = METRIC_REGISTRY.get(name, {}).get("format")
    if fmt is None:
        return str(value)
    try:
        return f"{value:{fmt}}"
    except (ValueError, TypeError):
        return str(value)


@dataclass
class ModeResult:
    """
    Result for a single optical mode.

    Attributes:
        mode_index: Mode number (0 = fundamental)
        n_eff: Effective refractive index (complex for lossy modes)
        loss_dB_km: Propagation loss in dB/km
        effective_area_um2: Effective mode area in um^2
        field_E: Electric field distribution (optional)
        field_H: Magnetic field distribution (optional)
    """

    mode_index: int
    n_eff: complex
    loss_dB_km: float
    effective_area_um2: Optional[float] = None
    field_E: Optional[np.ndarray] = None
    field_H: Optional[np.ndarray] = None

    @property
    def n_eff_real(self) -> float:
        """Real part of effective index."""
        return self.n_eff.real

    @property
    def n_eff_imag(self) -> float:
        """Imaginary part of effective index (related to loss)."""
        return self.n_eff.imag

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary (excluding field arrays)."""
        return {
            "mode_index": self.mode_index,
            "n_eff_real": self.n_eff_real,
            "n_eff_imag": self.n_eff_imag,
            "loss_dB_km": self.loss_dB_km,
            "effective_area_um2": self.effective_area_um2,
        }


@dataclass
class SimulationResult:
    """
    Complete simulation result for a fiber geometry.

    Attributes:
        fiber: The simulated fiber geometry
        wavelength_nm: Simulation wavelength in nm
        modes: List of computed modes
        computation_time_s: Time taken for simulation
        metadata: Additional simulation metadata
    """

    fiber: HollowCoreFiber
    wavelength_nm: float
    modes: List[ModeResult] = field(default_factory=list)
    computation_time_s: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence: Optional[Dict[str, Any]] = None

    @property
    def fundamental_mode(self) -> Optional[ModeResult]:
        """Get the fundamental mode (lowest loss)."""
        if not self.modes:
            return None
        return min(self.modes, key=lambda m: m.loss_dB_km)

    @property
    def n_modes(self) -> int:
        """Number of computed modes."""
        return len(self.modes)

    @property
    def hom_extinction_ratio_dB(self) -> Optional[float]:
        """HOMER = 10*log10(loss_HOM1 / loss_FM) (dB). Higher is better; >10 dB is effective single-mode.

        A *ratio* of the two propagation losses expressed in dB — not their
        difference. Subtracting two dB/km figures instead scales with the
        absolute loss level, so an identically single-mode design would score
        an order of magnitude lower merely for being an order of magnitude less
        lossy.
        """
        if len(self.modes) < 2:
            return None
        sorted_modes = sorted(self.modes, key=lambda m: m.loss_dB_km)
        fm_loss = sorted_modes[0].loss_dB_km
        hom_loss = sorted_modes[1].loss_dB_km
        if fm_loss <= 0 or hom_loss <= 0:
            return None
        return 10.0 * math.log10(hom_loss / fm_loss)

    @property
    def imi_dB(self) -> Optional[float]:
        """IMI = -HOMER (dB). Lower (more negative) is better; <-30 dB is good single-mode."""
        homer = self.hom_extinction_ratio_dB
        if homer is None:
            return None
        return -homer

    @property
    def effective_mode_count(self) -> int:
        """Number of modes with loss within 10 dB of the fundamental mode."""
        if not self.modes:
            return 0
        fm = self.fundamental_mode
        if fm is None:
            return 0
        fm_loss = fm.loss_dB_km
        return sum(1 for m in self.modes if m.loss_dB_km - fm_loss < 10.0)

    @property
    def mode_loss_spectrum(self) -> List[float]:
        """All mode losses sorted ascending (dB/km)."""
        return sorted(m.loss_dB_km for m in self.modes)

    @property
    def mode_overlap_matrix(self) -> Optional[np.ndarray]:
        """N×N mode overlap matrix. Returns None if no field data available.

        Element [i, j] is the normalized power overlap between mode i and mode j.
        Diagonal is ~1 (self-overlap). Off-diagonal indicates inter-modal coupling.
        """
        if not self.modes:
            return None
        # Check that at least one mode has field data
        if all(m.field_E is None for m in self.modes):
            return None
        n = len(self.modes)
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                matrix[i, j] = self.compute_mode_overlap(self.modes[i], self.modes[j])
        return matrix

    @property
    def mpi_dB(self) -> Optional[float]:
        """Multi-Path Interference metric (dB).

        MPI = 10*log10(sum_i overlap_i * exp(-delta_alpha_i * L))
        where delta_alpha_i = alpha_HOM_i - alpha_FM (in neper/km)
        and L = 1 km reference length.

        Lower (more negative) is better. < -30 dB is excellent single-mode.
        Returns None if field data is unavailable.
        """
        if len(self.modes) < 2:
            return None
        fm = self.fundamental_mode
        if fm is None or fm.field_E is None:
            return None
        # Check at least one HOM has field data
        homs = [m for m in self.modes if m is not fm]
        if not homs or all(m.field_E is None for m in homs):
            return None

        # loss_dB_km to neper/km: alpha = loss_dB_km / 4.343
        alpha_fm = fm.loss_dB_km / 4.343
        L_km = 1.0  # reference fiber length

        total = 0.0
        for hom in homs:
            overlap = self.compute_mode_overlap(fm, hom)
            if overlap <= 0:
                continue
            alpha_hom = hom.loss_dB_km / 4.343
            delta_alpha = alpha_hom - alpha_fm
            total += overlap * np.exp(-delta_alpha * L_km)

        if total <= 0:
            return None
        return float(10.0 * np.log10(total))

    @property
    def fm_mode_purity(self) -> Optional[float]:
        """Fundamental mode purity: 1 - sum(overlap(FM, HOM_i)).

        1.0 = perfectly pure fundamental mode (all HOMs orthogonal).
        Lower values indicate coupling to higher-order modes.
        Returns None if field data is unavailable.
        """
        if len(self.modes) < 2:
            return None
        fm = self.fundamental_mode
        if fm is None or fm.field_E is None:
            return None
        homs = [m for m in self.modes if m is not fm]
        if not homs or all(m.field_E is None for m in homs):
            return None

        overlap_sum = sum(self.compute_mode_overlap(fm, hom) for hom in homs)
        return float(max(0.0, 1.0 - overlap_sum))

    @staticmethod
    def compute_mode_overlap(mode_a: ModeResult, mode_b: ModeResult) -> float:
        """Normalized power overlap integral between two modes.

        Uses the Poynting-vector cross-product formulation when both E and H
        fields are available (vectorial, shape ``(2, nx, ny)``):

            η = |Re ∫∫ (E_a × H_b*) · ẑ dA|² / (P_a · P_b)

        where P_i = Re ∫∫ (E_i × H_i*) · ẑ dA.

        Falls back to the simpler intensity overlap |∫E_a*·E_b|²/(P_a·P_b)
        when H-field data is absent (backward-compatible).

        Returns 0 for orthogonal modes, 1 for identical modes.
        """
        if mode_a.field_E is None or mode_b.field_E is None:
            return 0.0

        Ea = mode_a.field_E
        Eb = mode_b.field_E
        Ha = mode_a.field_H
        Hb = mode_b.field_H

        # --- Poynting path: requires (2, nx, ny) E *and* H for both modes ---
        if (Ha is not None and Hb is not None
                and Ea.ndim == 3 and Ea.shape[0] == 2
                and Ha.ndim == 3 and Ha.shape[0] == 2
                and Eb.ndim == 3 and Eb.shape[0] == 2
                and Hb.ndim == 3 and Hb.shape[0] == 2):
            # ẑ-component of (E × H*): Ex·Hy* − Ey·Hx*
            def _sz(E, H):
                return E[0] * np.conj(H[1]) - E[1] * np.conj(H[0])

            cross_ab = np.sum(_sz(Ea, Hb)).real
            cross_ba = np.sum(_sz(Eb, Ha)).real
            Pa = np.sum(_sz(Ea, Ha)).real
            Pb = np.sum(_sz(Eb, Hb)).real

            if Pa <= 0 or Pb <= 0:
                return 0.0
            # Symmetrised overlap (standard in HFSS / COMSOL)
            return float(abs(0.5 * (cross_ab + cross_ba)) ** 2 / (Pa * Pb))

        # --- Fallback: intensity overlap (no H-field) ---
        cross = np.sum(np.conj(Ea) * Eb)
        power_a = np.sum(np.abs(Ea) ** 2)
        power_b = np.sum(np.abs(Eb) ** 2)
        if power_a == 0 or power_b == 0:
            return 0.0
        return float(abs(cross) ** 2 / (power_a * power_b))

    def to_performance_dict(self) -> Dict[str, Any]:
        """Dynamically extract all non-None performance metrics.

        Returns a flat dict keyed by metric name (matching METRIC_REGISTRY keys).
        This is the **single source of truth** for pipeline performance dicts —
        callers should never manually construct one.
        """
        d: Dict[str, Any] = {}
        fm = self.fundamental_mode
        if fm is not None:
            d["loss_dB_km"] = fm.loss_dB_km
            d["neff"] = fm.n_eff_real
            if fm.effective_area_um2 is not None:
                d["effective_area_um2"] = fm.effective_area_um2
        # Result-level derived metrics
        homer = self.hom_extinction_ratio_dB
        if homer is not None:
            d["hom_extinction_ratio_dB"] = homer
        imi = self.imi_dB
        if imi is not None:
            d["imi_dB"] = imi
        emc = self.effective_mode_count
        if emc:
            d["effective_mode_count"] = emc
        mpi = self.mpi_dB
        if mpi is not None:
            d["mpi_dB"] = mpi
        purity = self.fm_mode_purity
        if purity is not None:
            d["fm_mode_purity"] = purity
        return d

    def compute_high_precision_imi(
        self,
        config: Optional[Any] = None,
    ) -> Optional[Any]:
        """
        Compute high-precision IMI metrics using commercial-grade algorithms.
        
        This method provides more accurate IMI calculations than the basic
        properties, using methods aligned with HFSS/CST/FEKO/COMSOL.
        
        Args:
            config: Optional IMIPrecisionConfig for fine-tuning
        
        Returns:
            IMIMetrics object or None if insufficient data
        """
        try:
            from hcf_fem.imi_precision import (
                compute_imi_from_simulation_result,
            )
            return compute_imi_from_simulation_result(self, config)
        except ImportError:
            return None
        except Exception:
            return None

    def get_mode(self, index: int) -> Optional[ModeResult]:
        """Get mode by index."""
        for mode in self.modes:
            if mode.mode_index == index:
                return mode
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        d: Dict[str, Any] = {
            "fiber": self.fiber.to_dict(),
            "wavelength_nm": self.wavelength_nm,
            "modes": [m.to_dict() for m in self.modes],
            "computation_time_s": self.computation_time_s,
            "metadata": self.metadata,
            "hom_extinction_ratio_dB": self.hom_extinction_ratio_dB,
            "imi_dB": self.imi_dB,
            "effective_mode_count": self.effective_mode_count,
            "mode_loss_spectrum": self.mode_loss_spectrum,
            "mpi_dB": self.mpi_dB,
            "fm_mode_purity": self.fm_mode_purity,
        }
        if self.confidence is not None:
            d["confidence"] = self.confidence
        return d


class ModeSolver(ABC):
    """
    Abstract base class for mode solvers.

    All simulation backends (Meep, FEM, etc.) must implement this interface.
    """

    @abstractmethod
    def compute_modes(
        self,
        fiber: HollowCoreFiber,
        wavelength_nm: float,
        n_modes: int = 5,
        **kwargs,
    ) -> SimulationResult:
        """
        Compute optical modes for a fiber geometry.

        Args:
            fiber: The fiber geometry to simulate
            wavelength_nm: Wavelength in nanometers
            n_modes: Number of modes to compute
            **kwargs: Additional solver-specific parameters

        Returns:
            SimulationResult containing computed modes
        """
        pass

    @abstractmethod
    def get_solver_info(self) -> Dict[str, Any]:
        """
        Get information about the solver.

        Returns:
            Dictionary with solver name, version, capabilities, etc.
        """
        pass
