"""Worst-wavelength objective with optional dispersion scoring."""

from __future__ import annotations

import json
import math
import pathlib
import sys
from collections.abc import Mapping

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import band_metrics  # noqa: E402
from _fem import env as comsol_env  # noqa: E402


LOADED_ENV_FILES = comsol_env.load_environment()
DISP_N_POINTS = band_metrics.dispersion_points_from_env(default=1)
DISPERSION_ENABLED = DISP_N_POINTS in (3, 5)
SCORE_VERSION = (
    "capped-linear-worstwave-total-loss-ssl-dispersion-v1"
    if DISPERSION_ENABLED
    else "capped-linear-worstwave-total-loss-ssl-center-only-v1"
)
BAND_WAVELENGTHS_NM = band_metrics.wavelengths_from_env()
BAND_LABELS = tuple(band_metrics.band_label(w) for w in BAND_WAVELENGTHS_NM)
PER_BAND_METRICS = ("loss_dB_km", "hom_extinction_ratio_dB") + (
    ("chromatic_dispersion_ps_nm_km",) if DISPERSION_ENABLED else ()
)
REQUIRED_METRICS = band_metrics.band_keys(BAND_WAVELENGTHS_NM, PER_BAND_METRICS)
LOWER_IS_BETTER = True


def score_params() -> dict:
    """Fixed constants in the worst-band objective."""
    return {
        "loss_floor_dB_km": 0.1,
        "homer_cap_dB": 20.0,
        "dispersion_cap_ps_nm_km": 100.0,
        "band_reduction": "worst-band-per-term",
        "disp_n_points": DISP_N_POINTS,
        "dispersion_enabled": DISPERSION_ENABLED,
        "loss_definition": "confinement_plus_surface_scattering",
    }


def _band_values(label: str, metrics: Mapping) -> dict:
    try:
        loss = float(metrics["loss_dB_km"])
        homer = float(metrics["hom_extinction_ratio_dB"])
        dispersion_abs = (
            abs(float(metrics["chromatic_dispersion_ps_nm_km"]))
            if DISPERSION_ENABLED else None
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"band {label!r} has incomplete/non-numeric metrics") from exc
    checks = [("loss", loss), ("HOMER", homer)]
    if DISPERSION_ENABLED:
        checks.append(("absolute dispersion", dispersion_abs))
    for name, value in checks:
        if not math.isfinite(value):
            raise ValueError(f"band {label} {name} must be finite (got {value!r})")
    return {
        "loss_dB_km": loss,
        "hom_extinction_ratio_dB": homer,
        "dispersion_abs": dispersion_abs,
    }


def compute_score(metrics: Mapping) -> dict:
    """Take the worst band on each term, then apply the capped linear formula."""
    params = score_params()
    bands, _shared = band_metrics.group_by_band(metrics, BAND_LABELS)
    values = {label: _band_values(label, band) for label, band in bands.items()}

    worst_loss_band = max(values, key=lambda b: values[b]["loss_dB_km"])
    worst_homer_band = min(values, key=lambda b: values[b]["hom_extinction_ratio_dB"])
    worst_dispersion_band = (
        max(values, key=lambda b: values[b]["dispersion_abs"])
        if DISPERSION_ENABLED else None
    )

    loss_term = max(params["loss_floor_dB_km"], values[worst_loss_band]["loss_dB_km"])
    homer_term = min(params["homer_cap_dB"],
                     values[worst_homer_band]["hom_extinction_ratio_dB"])
    dispersion_term = (
        min(params["dispersion_cap_ps_nm_km"],
            values[worst_dispersion_band]["dispersion_abs"])
        if DISPERSION_ENABLED else None
    )
    return {
        "final_score": loss_term - homer_term + (dispersion_term or 0.0)*20,
        "score_version": SCORE_VERSION,
        "loss_term": loss_term,
        "homer_term": homer_term,
        "dispersion_term": dispersion_term,
        "worst_loss_band": worst_loss_band,
        "worst_homer_band": worst_homer_band,
        "worst_dispersion_band": worst_dispersion_band,
        "dispersion_scored": DISPERSION_ENABLED,
        "dispersion_skipped": not DISPERSION_ENABLED,
        "band_scores": values,
    }


def explain() -> str:
    p = score_params()
    bands = ", ".join(f"{w:g} nm" for w in BAND_WAVELENGTHS_NM)
    if not DISPERSION_ENABLED:
        return f"""Final Validation Score is minimized. Over the co-equal requested wavelengths ({bands}):

    max({p['loss_floor_dB_km']:g}, highest loss_dB_km over the wavelengths)
  - min({p['homer_cap_dB']:g}, lowest hom_extinction_ratio_dB over the wavelengths)

HCF_DISP_N_POINTS=1 (the default), so only each requested centre wavelength is
solved and chromatic dispersion is NOT computed or scored. Each term is taken
from the worst wavelength independently. Loss below {p['loss_floor_dB_km']:g}
dB/km and HOMER above {p['homer_cap_dB']:g} dB earn no further credit. Set
HCF_DISP_N_POINTS=3 or 5 before starting the evaluator to restore side-wavelength
solves and the dispersion term. Here loss_dB_km is TOTAL modeled loss:
confinement loss plus heuristic surface-scattering loss."""
    return f"""Final Validation Score is minimized. Over the co-equal requested wavelengths ({bands}):

    max({p['loss_floor_dB_km']:g}, highest loss_dB_km over the bands)
  - min({p['homer_cap_dB']:g}, lowest hom_extinction_ratio_dB over the bands)
  + min({p['dispersion_cap_ps_nm_km']:g}, highest abs(chromatic_dispersion_ps_nm_km) over the bands)

HCF_DISP_N_POINTS={DISP_N_POINTS}, so dispersion side wavelengths are enabled.
Each term is taken from the WORST band for that term, independently: the band
with the highest loss sets the loss term, the band with the lowest HOMER sets the
HOMER term, and the band with the largest |dispersion| sets the dispersion term.
Improving a band that is not the worst on a term does not change the score.
Loss below {p['loss_floor_dB_km']:g} dB/km and HOMER above {p['homer_cap_dB']:g} dB earn
no further credit; the dispersion term is capped at
{p['dispersion_cap_ps_nm_km']:g} ps/(nm km). ``disp_reliable`` remains available as a
solver diagnostic but is not used by this objective. Here loss_dB_km is TOTAL
modeled loss: confinement loss plus heuristic surface-scattering loss."""


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--params":
        print(json.dumps(score_params(), indent=2, sort_keys=True))
        return 0
    if argv and argv[0] == "--bands":
        print(band_metrics.describe())
        return 0
    if argv and argv[0] not in ("--explain",):
        print(__doc__)
        return 2
    print(f"=== Objective: {SCORE_VERSION} ===")
    print("final_score orientation: lower is better")
    print(f"bands scored: {', '.join(f'{w:g} nm' for w in BAND_WAVELENGTHS_NM)}")
    print(f"metrics used: {', '.join(REQUIRED_METRICS)}")
    print()
    print(explain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
