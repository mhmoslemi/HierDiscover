"""Heuristic surface-scattering loss for the Full-COMSOL SSL template.

COMSOL supplies the normalized interface field intensity ``F`` in um^-1.  This
module owns the empirical conversion and the public meaning of ``loss_dB_km``:

    alpha_ssl = eta0 * (reference_nm / wavelength_nm)**exponent * F
    loss      = confinement_loss + alpha_ssl

The normalized-interface-field construction follows the formulation summarized
by Fokoua et al., Advances in Optics and Photonics 15, 1-85 (2023), DOI
10.1364/AOP.470592. The coefficient and exponent below are task-level heuristic
defaults, not roughness parameters recovered from the reference MPH. The
calibration is deliberately kept in Python: changing it must not rerun an
otherwise identical electromagnetic solve.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping


MODEL_NAME = "normalized-interface-field-heuristic-aop2023"
DEFAULT_ETA0 = 100.0
DEFAULT_REFERENCE_NM = 1550.0
DEFAULT_EXPONENT = 2.5


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "1" if default else "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1 (got {raw!r})")
    return raw == "1"


def settings_from_env() -> dict:
    """Return resolved SSL settings for provenance and post-processing."""
    settings = {
        "ssl_enabled": _flag("HCF_COMSOL_SSL", True),
        "ssl_model": MODEL_NAME,
        "ssl_eta0": float(os.environ.get("HCF_COMSOL_SSL_ETA0", DEFAULT_ETA0)),
        "ssl_reference_nm": float(os.environ.get(
            "HCF_COMSOL_SSL_REFERENCE_NM", DEFAULT_REFERENCE_NM)),
        "ssl_exponent": float(os.environ.get(
            "HCF_COMSOL_SSL_EXPONENT", DEFAULT_EXPONENT)),
    }
    validate_settings(settings)
    return settings


def validate_settings(settings: Mapping) -> None:
    if not isinstance(settings.get("ssl_enabled"), bool):
        raise ValueError("ssl_enabled must be boolean")
    eta0 = float(settings["ssl_eta0"])
    reference_nm = float(settings["ssl_reference_nm"])
    exponent = float(settings["ssl_exponent"])
    if not math.isfinite(eta0) or eta0 < 0:
        raise ValueError(f"HCF_COMSOL_SSL_ETA0 must be finite and non-negative (got {eta0!r})")
    if not math.isfinite(reference_nm) or reference_nm <= 0:
        raise ValueError(
            "HCF_COMSOL_SSL_REFERENCE_NM must be finite and positive "
            f"(got {reference_nm!r})")
    if not math.isfinite(exponent) or exponent <= 0:
        raise ValueError(
            f"HCF_COMSOL_SSL_EXPONENT must be finite and positive (got {exponent!r})")


def ssl_loss_dB_km(surface_overlap_um_inv: float, wavelength_nm: float,
                   settings: Mapping) -> float:
    """Convert normalized interface intensity to heuristic SSL in dB/km."""
    validate_settings(settings)
    overlap = float(surface_overlap_um_inv)
    wavelength = float(wavelength_nm)
    if not math.isfinite(overlap) or overlap < 0:
        raise ValueError(
            f"surface_overlap_um_inv must be finite and non-negative (got {overlap!r})")
    if not math.isfinite(wavelength) or wavelength <= 0:
        raise ValueError(f"wavelength_nm must be finite and positive (got {wavelength!r})")
    if not settings["ssl_enabled"]:
        return 0.0
    return (float(settings["ssl_eta0"])
            * (float(settings["ssl_reference_nm"]) / wavelength)
            ** float(settings["ssl_exponent"])
            * overlap)


def annotate_sweep(sweep: dict, settings: Mapping) -> None:
    """Attach confinement, SSL, and total loss to every mode, in place."""
    validate_settings(settings)
    wavelength_nm = float(sweep["wavelength_nm"])
    conv = 2 * math.pi / (wavelength_nm * 1e-9) * 8.685889638 * 1000
    for mode in sweep.get("modes", []):
        if "surface_overlap_um_inv" not in mode:
            raise RuntimeError(
                "COMSOL result has no surface_overlap_um_inv; refusing to reuse a "
                "pre-SSL cache or silently treat surface scattering as zero")
        confinement = abs(float(mode["neff_imag"])) * conv
        ssl = ssl_loss_dB_km(mode["surface_overlap_um_inv"], wavelength_nm, settings)
        total = confinement + ssl
        # Radiation/PML modes may legitimately carry non-finite neff_imag; the
        # mode selector ignores them. F and the empirical SSL itself must still
        # be valid so a broken COMSOL integral never masquerades as zero loss.
        mode["confinement_loss_dB_km"] = confinement
        mode["surface_scattering_loss_dB_km"] = ssl
        mode["loss_dB_km"] = total
