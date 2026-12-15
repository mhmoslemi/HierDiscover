"""MULTI-WAVELENGTH LOCAL FEM mode-solver backend. SWAP POINT — ships COMPLETE.

The COMSOL SSL template's backend with the solver swapped for the local
body-fitted finite-element solver (the ``hcf_fem`` package, installed from
``naiveflow-main_pivot/FEM-solver``). Module API, metric names, total-loss
definition, mode selection, screen and environment keys are the COMSOL
backend's, so ``score_func.py``, ``hcf_evaluate.py`` and the Pareto skill work
unchanged. No license, no GPU, no cost.

=============================================================================
WHERE THE WORK ACTUALLY HAPPENS

    fem_geometry.py     your design -> visible elements -> hcf_fem geometry
    _fem/job.py         ONE solve in a child process (adaptive centre, or dispersion)
    _fem/runner.py      child process, BLAS thread pinning, timeout, cleanup

Those are FIXED. This file only picks the numbers, schedules the jobs and
assembles the metrics.

=============================================================================
ENVIRONMENT — the COMSOL backend's keys, read with the same meaning

    HCF_WAVELENGTHS_NM, HCF_DISP_N_POINTS, HCF_DISP_DELTA_NM, HCF_EVAL_TIMEOUT_S
    HCF_COMSOL_SSL, HCF_COMSOL_SSL_ETA0, HCF_COMSOL_SSL_REFERENCE_NM, HCF_COMSOL_SSL_EXPONENT
    HCF_COMSOL_SCREEN_LOSS_DB_KM   centre-wavelength total-loss gate (default inf)
    HCF_COMSOL_WAVELENGTH_JOBS     concurrent solver processes (FEM default 1; ~6.5+ GB each at order 2)
    HCF_COMSOL_BAND_JOBS           bands in flight (default: all)
    HCF_COMSOL_N_MODES             modes kept from each centre solve (default 20)
    HCF_COMSOL_SIDE_N_MODES        modes per dispersion-stencil solve (default N_MODES)
    HCF_COMSOL_MEMBRANE_UM         tangential mesh size on membranes (FEM default 1.5 um x lambda/1550)
    HCF_COMSOL_BULK_UM             bulk mesh size (FEM default 6.0 um x lambda/1550)
    HCF_COMSOL_PML_THICKNESS_UM    annular PML thickness (FEM default 8 um x lambda/1550)
    HCF_COMSOL_PML_FACTOR          scales the PML strength (FEM base strength 5)
    HCF_COMSOL_GLASS_MODEL / HCF_COMSOL_GLASS_INDEX   sellmeier | constant
    HCF_COMSOL_KEEP_MPH            keep the whole tmp work tree (job + result JSON)
    HCF_COMSOL_FORCE               ignore cached job results
    HCF_COMSOL_DRY_RUN             mesh every band, report sizes, solve nothing

Mesh defaults are the FEM's validated values, NOT COMSOL's lambda/6 and
lambda/4: the FEM resolves thin walls through their thickness by conforming
sub-layers, so its tangential size is much coarser. An explicit override
applies to EVERY band, as in the COMSOL backend.

COMSOL-only keys (GPU, NP, CLI, KEEP_MODE, VERSION_TAG, GLOBAL_UM,
PML_RADIAL_LAYERS, PML_MESH_UM, MODE_SEARCH_NEFF) have no FEM meaning; when
set they are listed in the log as ignored.

FEM-only knobs, with no COMSOL counterpart (names shared with the earlier
fembodyfitted task):

    HCF_FEM_ORDER          mixed element order 1|2 (default 2; 1 = plumbing check only)
    HCF_FEM_MAX_ITERS      adaptive remesh rounds (default 2)
    HCF_FEM_MAX_DOFS       refinement dof budget (default 800000 x (1550/lambda)^2, capped at 1.2M)
    HCF_FEM_N_EIG          eigenpairs requested (default 20; doubled once on a miss)
    HCF_FEM_WALL_LAYERS    conforming sub-layers per thin Ring wall (default 4)
    HCF_FEM_RAD_MESH_UM    radiation-band mesh cap (default 0.45 um x lambda/1550; 0 disables)
    HCF_FEM_THREADS        BLAS/OpenMP threads per solver process (default 1)
    HCF_FEM_CORE_FRACTION_MIN  min power fraction inside the core for a fundamental (0.5)
    HCF_FEM_DEGENERACY_TOL     |dn_eff| treated as the same polarization pair (1e-5)

=============================================================================
WHAT EACH BAND MEASURES

One adaptive solve per band centre (remesh toward the walls that carry field,
until the tracked core-mode loss converges or the dof budget is hit). Every
returned mode carries Im(n_eff) and the normalized glass-air interface field F,
computed with the COMSOL template's definition. Total loss = confinement +
calibrated SSL, exactly as in the COMSOL template (_fem/surface_scattering.py
is a verbatim copy).

The fundamental is the lowest-total-loss mode AMONG CORE-GUIDED MODES
(core-power fraction >= HCF_FEM_CORE_FRACTION_MIN). The COMSOL backend takes
the lowest total loss outright; on FEM output that can be a tube-lumen or gap
mode. HOMER uses the COMSOL rule with the FEM degeneracy tolerance.

HCF_DISP_N_POINTS=3|5 adds one dispersion job per band: the library's
DispersionCalculator, all stencil wavelengths on ONE fixed mesh, the branch
followed by modal field overlap from the core-seeded centre mode. With 5
points it runs an h-vs-2h self-check (``disp_reliable``); 3 points has none.

If one band fails, the whole evaluation fails.

=============================================================================
SCHEDULING AND COST

With the screen OFF (default) every job of every band goes into ONE pool of
HCF_COMSOL_WAVELENGTH_JOBS processes. With a finite screen, bands run serially
and a band's dispersion job runs only after its centre passed.

Measured (16 GB Mac, 6-tube c20/t18/w0.369, 1550 nm): an order-2 adaptive
centre solve takes ~19 min and peaks at ~6.5 GB; shorter bands and nested
designs cost more. Keep jobs x peak memory below RAM.

=============================================================================
TMP IS CLEANED WHEN THE EVALUATION ENDS

Each design's work tree lives in ``tmp/fem-multiwave/<design digest>/<physics
key>/``; on success and on failure everything in it but ``*.log`` is deleted
(HCF_COMSOL_KEEP_MPH=1 keeps it, and with it the per-job result cache).
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import sys

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import band_metrics  # noqa: E402
import fem_geometry  # noqa: E402
from _fem import env as fem_env  # noqa: E402
from _fem import runner as fem_runner  # noqa: E402
from _fem import surface_scattering  # noqa: E402

LOADED_ENV_FILES = fem_env.load_environment()

# A FEM lineage is never pooled with a COMSOL lineage: same metric names,
# different numerical experiment.
SOLVER_VERSION = "localfem-bodyfitted-multiwave-ssl-v1"

# Resolved through band_metrics so score_func cannot disagree about the bands.
BAND_WAVELENGTHS_NM = band_metrics.wavelengths_from_env()
BAND_LABELS = tuple(band_metrics.band_label(w) for w in BAND_WAVELENGTHS_NM)
DISP_N_POINTS = band_metrics.dispersion_points_from_env(default=1)
DISPERSION_ENABLED = DISP_N_POINTS in (3, 5)

# Measured in EVERY band, unprefixed. PROVIDED_METRICS is built from these two,
# so the declared keys can never drift from the declared bands.
PER_BAND_METRICS = (
    "loss_dB_km",
    "confinement_loss_dB_km",
    "surface_overlap_um_inv",
    "surface_scattering_loss_dB_km",
    "hom_extinction_ratio_dB",
) + (
    ("chromatic_dispersion_ps_nm_km",) if DISPERSION_ENABLED else ()
)
PROVIDED_METRICS = band_metrics.band_keys(BAND_WAVELENGTHS_NM, PER_BAND_METRICS)

# The validated fembodyfitted recipe at 1550 nm; mesh sizes scale with lambda.
_REFERENCE_NM = 1550.0
_MEMBRANE_UM_AT_REF = 1.5
_BULK_UM_AT_REF = 6.0
_RAD_MESH_UM_AT_REF = 0.45
_PML_THICKNESS_UM = 8.0
_MAX_DOFS_AT_REF = 800000
_MAX_DOFS_CAP = 1200000
_PML_BASE_STRENGTH = 5.0
_LOSS_SANITY_DB_KM = 1e5

# Set but meaningless for this backend: reported, never silently obeyed.
_COMSOL_ONLY_KEYS = (
    "HCF_COMSOL_GPU", "HCF_COMSOL_GPU_ID", "HCF_COMSOL_GPU_MULTI", "HCF_COMSOL_NP",
    "HCF_COMSOL_CLI", "HCF_COMSOL_KEEP_MODE", "HCF_COMSOL_VERSION_TAG",
    "HCF_COMSOL_GLOBAL_UM", "HCF_COMSOL_PML_RADIAL_LAYERS", "HCF_COMSOL_PML_MESH_UM",
    "HCF_COMSOL_MODE_SEARCH_NEFF",
)


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def select_hom_mode(modes, fundamental, neff_tol):
    """Match hcf_evaluate.py's polarization-degeneracy-collapsed HOM rule."""
    fm_neff=float(fundamental['neff_real'])
    fm_loss=float(fundamental['loss_dB_km'])
    candidates=[m for m in modes
                if abs(float(m['neff_real'])-fm_neff) > neff_tol
                and float(m['loss_dB_km']) > fm_loss-1e-12]
    return min(candidates,key=lambda m:float(m['loss_dB_km'])) if candidates else None


def annotate_losses(sweep, ssl_config=None) -> None:
    """Attach confinement, surface-scattering, and total loss to every mode.

    Idempotent: safe to call again on a sweep that already carries losses, which
    is what lets the screen and the final metric share it.
    """
    settings = ssl_config or surface_scattering.settings_from_env()
    surface_scattering.annotate_sweep(sweep, settings)


def _core_guided(mode, core_fraction_min) -> bool:
    fraction = mode.get('core_fraction')
    return fraction is not None and math.isfinite(float(fraction)) \
        and float(fraction) >= core_fraction_min


def fundamental_mode(sweep, ssl_config=None):
    """The guided fundamental of one wavelength: lowest FINITE total loss
    among core-guided modes.

    ONE definition, used for both the centre-wavelength screen and the reported
    ``loss_dB_km``. If the screen picked a different mode than the metric
    reports, a design could clear the screen on one mode's loss and then be
    scored on another's — with no error anywhere to reveal it.

    Returns ``None`` when no core-guided mode has a finite loss.
    """
    annotate_losses(sweep, ssl_config)
    core_fraction_min = (ssl_config or {}).get(
        'core_fraction_min', _env_float('HCF_FEM_CORE_FRACTION_MIN', 0.5))
    finite = [m for m in sweep.get('modes', [])
              if math.isfinite(float(m.get('loss_dB_km', math.inf)))
              and _core_guided(m, core_fraction_min)]
    selected = min(finite, key=lambda m: float(m['loss_dB_km'])) if finite else None
    if selected is not None:
        sweep['selected_mode_index'] = selected.get('mode_index')
    return selected


def metrics_from_center(center_result, ssl_config=None):
    """Return loss and HOMER from one requested centre."""
    cfg = ssl_config or {}
    fundamental = fundamental_mode(center_result, ssl_config)
    if fundamental is None:
        best = max((float(m['core_fraction']) for m in center_result.get('modes', [])
                    if m.get('core_fraction') is not None), default=float('nan'))
        raise RuntimeError(
            'no core-guided mode with a finite total loss at the centre wavelength '
            f'(best core-power fraction {best:.3g}, threshold '
            f"{cfg.get('core_fraction_min', 0.5):g} HCF_FEM_CORE_FRACTION_MIN)")
    hom = select_hom_mode(center_result.get('modes', []), fundamental,
                          cfg.get('degeneracy_tol', 1e-5))
    homer = (10 * math.log10(hom['loss_dB_km'] / fundamental['loss_dB_km'])
             if hom is not None and fundamental['loss_dB_km'] > 0 else None)
    adaptive = center_result.get('adaptive', {})
    return {
        'neff': fundamental['neff_real'],
        'neff_imag': fundamental['neff_imag'],
        'confinement_loss_dB_km': fundamental['confinement_loss_dB_km'],
        'surface_overlap_um_inv': fundamental['surface_overlap_um_inv'],
        'surface_scattering_loss_dB_km': fundamental['surface_scattering_loss_dB_km'],
        'loss_dB_km': fundamental['loss_dB_km'],
        'mode_index': fundamental['mode_index'],
        'core_fraction': fundamental.get('core_fraction'),
        'tracked_mode_index': center_result.get('tracked_mode_index'),
        'hom_extinction_ratio_dB': homer,
        'hom_mode_index': hom.get('mode_index') if hom else None,
        'hom_neff': hom.get('neff_real') if hom else None,
        'hom_confinement_loss_dB_km': hom.get('confinement_loss_dB_km') if hom else None,
        'hom_surface_overlap_um_inv': hom.get('surface_overlap_um_inv') if hom else None,
        'hom_surface_scattering_loss_dB_km': hom.get('surface_scattering_loss_dB_km') if hom else None,
        'hom_loss_dB_km': hom.get('loss_dB_km') if hom else None,
        'adaptive_iterations': adaptive.get('iterations'),
        'adaptive_converged': adaptive.get('converged'),
        'adaptive_note': adaptive.get('note'),
        'dofs_trajectory': adaptive.get('dofs_trajectory'),
        'final_dofs': adaptive.get('final_dofs'),
        'loss_trajectory_dB_km': adaptive.get('loss_trajectory_dB_km'),
        'mesh_budget_exhausted_at_iter0': adaptive.get('mesh_budget_exhausted_at_iter0'),
        'disp_reliable': False,
        'dispersion_skipped': True,
        'dispersion_method': 'disabled_center_only',
    }, fundamental, hom


def _band_settings(wavelength_nm: float) -> dict:
    """Mesh sizes for ONE band, scaled to that band's wavelength.

    An explicit HCF_COMSOL_* / HCF_FEM_* override applies to EVERY band, which
    is what you want when a design forces a finer mesh everywhere.
    """
    scale = float(wavelength_nm) / _REFERENCE_NM
    return {
        "wavelength_nm": float(wavelength_nm),
        "membrane_mesh_size_um": _env_float("HCF_COMSOL_MEMBRANE_UM", _MEMBRANE_UM_AT_REF * scale),
        "bulk_mesh_size_um": _env_float("HCF_COMSOL_BULK_UM", _BULK_UM_AT_REF * scale),
        "radiation_mesh_size_um": _env_float("HCF_FEM_RAD_MESH_UM", _RAD_MESH_UM_AT_REF * scale),
        "pml_thickness_um": _env_float("HCF_COMSOL_PML_THICKNESS_UM", _PML_THICKNESS_UM * scale),
        # The radiation band and PML are meshed at a lambda-scaled size, so a
        # shorter band needs ~(1550/lambda)^2 more unknowns for the SAME relative
        # refinement headroom (measured: the 6-tube design starts at ~530k dofs
        # at 1550 nm and ~950k at 1015 nm). Capped, because the order-2 LU grows
        # superlinearly (measured ~6.5 GB peak at 843k dofs).
        "max_dofs": _env_int("HCF_FEM_MAX_DOFS", min(_MAX_DOFS_CAP,
                                                     int(round(_MAX_DOFS_AT_REF / scale ** 2)))),
    }


def solver_config() -> dict:
    """Every resolved knob. Provenance only — never part of the design key."""
    n_modes = _env_int("HCF_COMSOL_N_MODES", 20)
    disp_n_points = band_metrics.dispersion_points_from_env(default=1)
    return {
        "backend_revision": SOLVER_VERSION,
        "geometry_conversion": "gmsh-occ-bodyfitted",
        "wavelengths_nm": list(BAND_WAVELENGTHS_NM),
        "band_settings": {
            band_metrics.band_label(w): _band_settings(w) for w in BAND_WAVELENGTHS_NM
        },
        "disp_delta_nm": _env_float("HCF_DISP_DELTA_NM", 1.0),
        "disp_n_points": disp_n_points,
        "dispersion_enabled": disp_n_points in (3, 5),
        "screen_loss_dB_km": _env_float("HCF_COMSOL_SCREEN_LOSS_DB_KM", math.inf),
        "center_n_modes": n_modes,
        "side_n_modes": _env_int("HCF_COMSOL_SIDE_N_MODES", n_modes),
        "glass_model": os.environ.get("HCF_COMSOL_GLASS_MODEL", "sellmeier").strip().lower(),
        "glass_index": _env_float("HCF_COMSOL_GLASS_INDEX", 1.444),
        "pml_scaling_factor": _env_float("HCF_COMSOL_PML_FACTOR", 1.0),
        # One order-2 solve peaks at ~6.5 GB (6-tube, 1550 nm) and more at
        # shorter wavelengths, so two at once do not fit a 16 GB machine. Raise
        # it on a large-memory host.
        "wavelength_jobs": _env_int("HCF_COMSOL_WAVELENGTH_JOBS", 1),
        "band_jobs": _env_int("HCF_COMSOL_BAND_JOBS", len(BAND_WAVELENGTHS_NM)),
        "timeout_s": _env_int("HCF_EVAL_TIMEOUT_S", 21600),
        "force": os.environ.get("HCF_COMSOL_FORCE", "0") == "1",
        "dry_run": os.environ.get("HCF_COMSOL_DRY_RUN", "0") == "1",
        "keep_mph": fem_runner.keep_workdir_enabled(),
        "fem_formulation": "vectorial_full",
        "fem_order": _env_int("HCF_FEM_ORDER", 2),
        "fem_max_iters": _env_int("HCF_FEM_MAX_ITERS", 2),
        "fem_n_eig": _env_int("HCF_FEM_N_EIG", 20),
        "fem_wall_layers": _env_int("HCF_FEM_WALL_LAYERS", 4),
        "fem_threads": _env_int("HCF_FEM_THREADS", 1),
        "core_fraction_min": _env_float("HCF_FEM_CORE_FRACTION_MIN", 0.5),
        "degeneracy_tol": _env_float("HCF_FEM_DEGENERACY_TOL", 1e-5),
        "mode_selection": "core-guided-lowest-total-loss",
        "dispersion_tracking": "core-seeded_field-overlap_fixed-mesh",
        "ignored_comsol_keys": sorted(k for k in _COMSOL_ONLY_KEYS if os.environ.get(k)),
        **surface_scattering.settings_from_env(),
    }


def _validate_config(cfg: dict) -> None:
    positive = (
        "disp_delta_nm", "center_n_modes", "side_n_modes", "pml_scaling_factor",
        "wavelength_jobs", "band_jobs", "timeout_s", "glass_index",
        "fem_max_iters", "fem_n_eig", "fem_threads", "degeneracy_tol",
    )
    for name in positive:
        value = cfg[name]
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be finite and positive (got {value!r})")

    if not cfg["band_settings"]:
        raise ValueError("no bands resolved; check HCF_WAVELENGTHS_NM")
    for label, settings in cfg["band_settings"].items():
        for name in ("wavelength_nm", "membrane_mesh_size_um", "bulk_mesh_size_um",
                     "pml_thickness_um", "max_dofs"):
            value = settings[name]
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(
                    f"band {label}: {name} must be finite and positive (got {value!r})")
        if settings["bulk_mesh_size_um"] < settings["membrane_mesh_size_um"]:
            raise ValueError(
                f"band {label}: HCF_COMSOL_BULK_UM must be >= HCF_COMSOL_MEMBRANE_UM")
        if not settings["radiation_mesh_size_um"] >= 0:
            raise ValueError(f"band {label}: HCF_FEM_RAD_MESH_UM must be >= 0 (0 disables)")
    if cfg["disp_n_points"] not in (1, 3, 5):
        raise ValueError("HCF_DISP_N_POINTS must be 1, 3, or 5")
    # inf is allowed and means "no screen"; zero or negative would reject every
    # design, including a perfect one, so it is a misconfiguration rather than a
    # very strict setting.
    if not (cfg["screen_loss_dB_km"] > 0):
        raise ValueError(
            "HCF_COMSOL_SCREEN_LOSS_DB_KM must be positive (use inf to disable "
            f"the centre-wavelength screen); got {cfg['screen_loss_dB_km']!r}"
        )
    if cfg["glass_model"] not in ("sellmeier", "constant"):
        raise ValueError("HCF_COMSOL_GLASS_MODEL must be sellmeier or constant")
    if cfg["fem_order"] not in (1, 2):
        raise ValueError("HCF_FEM_ORDER must be 1 or 2")
    if cfg["fem_wall_layers"] < 2:
        raise ValueError("HCF_FEM_WALL_LAYERS must be >= 2")
    if not 0.0 <= cfg["core_fraction_min"] < 1.0:
        raise ValueError("HCF_FEM_CORE_FRACTION_MIN must be in [0, 1)")
    surface_scattering.validate_settings(cfg)


def _physics_cache_key(cfg: dict) -> str:
    # SSL calibration and mode selection are post-processing of the same stored
    # solve. Changing them must not spend another solve.
    excluded = {
        "force", "dry_run", "timeout_s", "wavelength_jobs", "band_jobs", "keep_mph",
        "fem_threads", "ignored_comsol_keys", "core_fraction_min", "degeneracy_tol",
        "ssl_enabled", "ssl_model", "ssl_eta0", "ssl_reference_nm", "ssl_exponent",
    }
    payload = {k: v for k, v in cfg.items() if k not in excluded}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def fem_kwargs(cfg: dict, band: dict, radiation_from_um: float) -> dict:
    """``BodyFittedFEMConfig`` keyword arguments for ONE band (JSON-serialisable)."""
    rad = band["radiation_mesh_size_um"]
    use_rad = rad > 0 and radiation_from_um > 0
    return {
        "formulation": cfg["fem_formulation"],
        "full_element_order": cfg["fem_order"],
        "n_eig": cfg["fem_n_eig"],
        "mesh_size_membrane_um": band["membrane_mesh_size_um"],
        "mesh_size_bulk_um": band["bulk_mesh_size_um"],
        "wall_layers": cfg["fem_wall_layers"],
        "pml_thickness_um": band["pml_thickness_um"],
        "pml_strength": _PML_BASE_STRENGTH * cfg["pml_scaling_factor"],
        "radiation_resolve_r_um": radiation_from_um if use_rad else None,
        "radiation_mesh_size_um": rad if use_rad else None,
    }


def fem_config(cfg: dict, band: dict, radiation_from_um: float):
    """The ``hcf_fem.BodyFittedFEMConfig`` for ONE band."""
    from hcf_fem import BodyFittedFEMConfig, FEMFormulation

    kwargs = fem_kwargs(cfg, band, radiation_from_um)
    kwargs["formulation"] = FEMFormulation(kwargs["formulation"])
    return BodyFittedFEMConfig(**kwargs)


def _jobs_for_band(cfg, center, fiber_dict, radiation_from_um) -> list:
    """The centre job, plus the dispersion job when enabled, for ONE band."""
    band = cfg["band_settings"][band_metrics.band_label(center)]
    common = {
        "wavelength_nm": float(center),
        "fiber": fiber_dict,
        "fem": fem_kwargs(cfg, band, radiation_from_um),
        "solver": {
            "use_dispersion": cfg["glass_model"] == "sellmeier",
            "n_glass_default": cfg["glass_index"],
        },
        "n_eig": cfg["fem_n_eig"],
    }
    jobs = [{
        **common, "kind": "center", "n_modes": cfg["center_n_modes"],
        "loss_sanity_dB_km": _LOSS_SANITY_DB_KM,
        "adaptive": {
            "theta": 0.5, "max_iters": cfg["fem_max_iters"],
            "max_dofs": band["max_dofs"], "loss_rel_tol": 0.05, "consecutive": 2,
        },
    }]
    if cfg["dispersion_enabled"]:
        jobs.append({
            **common, "kind": "dispersion",
            "dispersion": {"n_points": cfg["disp_n_points"],
                           "delta_nm": cfg["disp_delta_nm"],
                           "n_modes": cfg["side_n_modes"]},
        })
    return jobs


def _merge_band_metrics(merged, metrics, fundamental, hom, center, log_lines,
                        dispersion_enabled):
    """Validate and add one band's metrics to the flat public namespace."""
    if metrics.get("hom_extinction_ratio_dB") is None:
        metrics["hom_extinction_ratio_dB"] = 0.0
        log_lines.append(
            f"[fem] WARNING: band={center:g} nm found no distinct HOM; "
            "HOMER fallback is 0 dB")
    names = (
        "loss_dB_km", "confinement_loss_dB_km", "surface_overlap_um_inv",
        "surface_scattering_loss_dB_km", "hom_extinction_ratio_dB",
    ) + (
        ("chromatic_dispersion_ps_nm_km",) if dispersion_enabled else ())
    for name in names:
        value = metrics[name]
        if not math.isfinite(float(value)):
            raise RuntimeError(
                f"FEM returned non-finite {name} in band {center:g} nm: {value!r}")
        merged[band_metrics.band_key(center, name)] = value
    for name in (
        "neff", "neff_imag", "mode_index", "core_fraction", "tracked_mode_index",
        "disp_reliable", "dispersion_skipped", "dispersion_method", "hom_mode_index",
        "hom_neff", "hom_loss_dB_km", "hom_confinement_loss_dB_km",
        "hom_surface_overlap_um_inv", "hom_surface_scattering_loss_dB_km",
        "adaptive_iterations", "adaptive_converged", "final_dofs",
        "loss_trajectory_dB_km", "mesh_budget_exhausted_at_iter0",
        "adaptive_note", "dofs_trajectory",
    ):
        if name in metrics:
            merged[band_metrics.band_key(center, name)] = metrics[name]
    merged[band_metrics.band_key(center, "hom_found")] = hom is not None
    merged[band_metrics.band_key(center, "screen_passed")] = True


def _band_metrics(cfg, center, results, log_lines) -> tuple:
    """Metrics of ONE band from its finished job results."""
    center_result = results["center"]
    metrics, fundamental, hom = metrics_from_center(center_result, cfg)
    if (center_result.get("tracked_mode_index") is not None
            and center_result["tracked_mode_index"] != fundamental.get("mode_index")):
        log_lines.append(
            f"[fem] note: band={center:g} nm reports mode {fundamental.get('mode_index')} "
            f"(lowest total loss among core-guided modes); the adaptive refinement "
            f"tracked mode {center_result['tracked_mode_index']}")
    if metrics.get("mesh_budget_exhausted_at_iter0"):
        log_lines.append(
            f"[fem] WARNING: band={center:g} nm: the first mesh already exceeded "
            f"HCF_FEM_MAX_DOFS, so no refinement round ran; the loss is a coarse "
            f"single-solve value (can read several times too LOW on nested designs)")
    if "dispersion" in results:
        disp = results["dispersion"]
        metrics.update(
            chromatic_dispersion_ps_nm_km=disp["chromatic_dispersion_ps_nm_km"],
            disp_reliable=disp["disp_reliable"],
            dispersion_skipped=False,
            dispersion_method=disp["dispersion_method"],
        )
        if not disp["disp_reliable"]:
            log_lines.append(
                f"[fem] WARNING: band={center:g} nm dispersion failed its step-"
                f"convergence self-check (disp_reliable=false)")
    return metrics, fundamental, hom


def _screen(cfg, center, center_result, log_lines) -> None:
    fundamental = fundamental_mode(center_result, cfg)
    if fundamental is None:
        return  # metrics_from_center raises the descriptive error
    loss = float(fundamental["loss_dB_km"])
    threshold = cfg["screen_loss_dB_km"]
    log_lines.append(
        f"[fem] band={center:g} nm centre loss {loss:.4g} dB/km "
        f"(screen threshold {threshold:g} dB/km)")
    if loss > threshold:
        raise RuntimeError(
            f"centre-wavelength screen FAILED in band {center:g} nm: "
            f"loss = {loss:.4g} dB/km, above the {threshold:g} dB/km threshold "
            "(HCF_COMSOL_SCREEN_LOSS_DB_KM). No partial score is produced. Check "
            "the cross-section with python dataset/hcf_plot.py.")


def simulate(algo_path: pathlib.Path) -> dict:
    """Convert once, then solve every band's jobs and assemble the metrics."""
    log_lines: list = []
    work = None
    payload: dict = {}
    dry_run = False
    try:
        cfg = solver_config()
        _validate_config(cfg)
        dry_run = cfg["dry_run"]
        log_lines.append(
            "[fem] ssl_enabled={ssl_enabled} ssl_model={ssl_model} "
            "ssl_eta0={ssl_eta0:g} ssl_reference_nm={ssl_reference_nm:g} "
            "ssl_exponent={ssl_exponent:g}".format(**cfg))
        log_lines.append(
            "[fem] order={fem_order} max_iters={fem_max_iters} "
            "n_eig={fem_n_eig} wall_layers={fem_wall_layers} threads/job={fem_threads} "
            "jobs={wavelength_jobs}".format(**cfg))
        for label, band in cfg["band_settings"].items():
            log_lines.append(
                f"[fem] band {label}: membrane {band['membrane_mesh_size_um']:.3g} um, "
                f"bulk {band['bulk_mesh_size_um']:.3g} um, radiation "
                f"{band['radiation_mesh_size_um']:.3g} um, PML "
                f"{band['pml_thickness_um']:.3g} um, dof budget {band['max_dofs']:,}")
        if cfg["ignored_comsol_keys"]:
            log_lines.append(
                "[fem] ignored COMSOL-only setting(s): "
                + ", ".join(cfg["ignored_comsol_keys"]))
        algo_path = pathlib.Path(algo_path).resolve()
        if not algo_path.is_file():
            raise FileNotFoundError(f"topology algorithm not found: {algo_path}")

        fiber = fem_geometry.load_fiber(algo_path)
        spec, notes = fem_geometry.geometry_spec(fiber)
        log_lines.extend(notes)
        fem_fiber = fem_geometry.to_fem_fiber(spec)
        radiation_from = fem_geometry.air_extent_radius(spec)
        log_lines.append(
            f"[fem] core radius {fem_fiber.core_radius:.4g} um; radiation band from "
            f"{radiation_from:.4g} um")
        design_digest = hashlib.sha1(algo_path.read_bytes()).hexdigest()[:12]
        work = pathlib.Path("tmp") / "fem-multiwave" / design_digest / _physics_cache_key(cfg)
        work.mkdir(parents=True, exist_ok=True)
        (work / "geometry.json").write_text(
            json.dumps(fem_geometry.spec_to_json(spec), indent=2) + "\n",
            encoding="utf-8")

        if cfg["dry_run"]:
            stats = [fem_geometry.mesh_stats(spec, cfg, w) for w in BAND_WAVELENGTHS_NM]
            (work / "mesh_stats.json").write_text(json.dumps(stats, indent=2) + "\n",
                                                  encoding="utf-8")
            for s in stats:
                log_lines.append(
                    f"[fem] dry run band={s['wavelength_nm']:g} nm: {s['triangles']:,} "
                    f"triangles, ~{s['estimated_dofs']:,} dofs (budget {s['max_dofs']:,})")
            payload = {
                "ok": False, "metrics": {},
                "error": ("HCF_COMSOL_DRY_RUN=1: meshed every band, solved nothing; "
                          f"see {work.resolve()}"),
            }
            return payload

        fiber_dict = fem_fiber.to_dict()
        band_jobs = {center: _jobs_for_band(cfg, center, fiber_dict, radiation_from)
                     for center in BAND_WAVELENGTHS_NM}

        def run_one(center, job):
            label = band_metrics.band_label(center)
            result = fem_runner.run_job(
                job, work / f"band_{label}" / job["kind"], cfg["timeout_s"],
                cfg["fem_threads"], force=cfg["force"])
            return result

        def describe_result(center, result):
            extra = ""
            if result["kind"] == "center":
                a = result.get("adaptive", {})
                extra = (f" iters={a.get('iterations')} dofs={a.get('final_dofs')} "
                         f"converged={a.get('converged')}")
            resumed = " (cached)" if result.get("resumed") else ""
            return (f"[fem] band={center:g} nm {result['kind']} "
                    f"wall_s={result.get('wall_s', 0):g}{extra}{resumed}")

        threshold = cfg["screen_loss_dB_km"]
        results: dict = {}
        if math.isinf(threshold):
            # No screen, so nothing is gained by holding a band back: every job
            # of every band goes into ONE pool, whose size caps concurrent
            # solver processes. HCF_COMSOL_BAND_JOBS limits bands in flight.
            total = sum(len(j) for j in band_jobs.values())
            job_workers = min(cfg["wavelength_jobs"], total)
            band_workers = min(cfg["band_jobs"], len(BAND_WAVELENGTHS_NM))
            log_lines.append(
                f"[fem] solving {total} job(s) across {len(BAND_WAVELENGTHS_NM)} "
                f"band(s) with {job_workers} process(es), at most {band_workers} "
                f"band(s) in flight")

            def run_band(center):
                futures = {job_pool.submit(run_one, center, job): job["kind"]
                           for job in band_jobs[center]}
                out, lines = {}, []
                try:
                    for future in concurrent.futures.as_completed(futures):
                        result = future.result()
                        out[futures[future]] = result
                        lines.append(describe_result(center, result))
                finally:
                    for future in futures:
                        future.cancel()
                return out, lines

            # Two levels, and only the INNER one bounds solver processes: a band
            # thread just submits and waits, so it never holds a solver slot.
            with concurrent.futures.ThreadPoolExecutor(max_workers=job_workers) as job_pool:
                with concurrent.futures.ThreadPoolExecutor(max_workers=band_workers) as band_pool:
                    band_futures = {c: band_pool.submit(run_band, c)
                                    for c in BAND_WAVELENGTHS_NM}
                    for center in BAND_WAVELENGTHS_NM:
                        results[center], lines = band_futures[center].result()
                        log_lines.extend(lines)
            bands_run_serially = False
        else:
            # Screened: bands serial; a band's dispersion job only after its
            # centre passed, and a failed centre stops every later band.
            for center in BAND_WAVELENGTHS_NM:
                jobs = band_jobs[center]
                center_result = run_one(center, jobs[0])
                log_lines.append(describe_result(center, center_result))
                _screen(cfg, center, center_result, log_lines)
                results[center] = {"center": center_result}
                for job in jobs[1:]:
                    result = run_one(center, job)
                    log_lines.append(describe_result(center, result))
                    results[center][job["kind"]] = result
            bands_run_serially = True

        # Validate and merge in declared wavelength order, independent of
        # completion order, so logs and metric dictionaries are stable.
        merged: dict = {}
        for center in BAND_WAVELENGTHS_NM:
            if math.isinf(threshold):
                _screen(cfg, center, results[center]["center"], log_lines)
            metrics, fundamental, hom = _band_metrics(cfg, center, results[center], log_lines)
            _merge_band_metrics(merged, metrics, fundamental, hom, center, log_lines,
                                cfg["dispersion_enabled"])
            log_lines.append(f"[fem] completed band={center:g} nm")

        merged.update(
            center_n_modes=cfg["center_n_modes"], side_n_modes=cfg["side_n_modes"],
            fem_order=cfg["fem_order"],
            bands_run_serially=bands_run_serially,
            wavelength_jobs=cfg["wavelength_jobs"], band_jobs=cfg["band_jobs"],
            dispersion_enabled=cfg["dispersion_enabled"],
            dispersion_skipped=not cfg["dispersion_enabled"],
            ssl_enabled=cfg["ssl_enabled"], ssl_model=cfg["ssl_model"],
            ssl_eta0=cfg["ssl_eta0"], ssl_reference_nm=cfg["ssl_reference_nm"],
            ssl_exponent=cfg["ssl_exponent"], core_radius_um=fem_fiber.core_radius,
            screen_loss_dB_km=threshold, solution_workdir=str(work.resolve()),
        )
        payload = {"ok": True, "metrics": merged, "error": None}
        return payload
    except (Exception, SystemExit) as exc:
        payload = {
            "ok": False, "metrics": {}, "error": f"FEM evaluation failed: {exc}",
        }
        return payload
    finally:
        # Success or failure, the scratch tree goes; only *.log survives.
        if work is not None and not dry_run:
            removed = fem_runner.cleanup_workdir(work)
            if removed:
                log_lines.append(
                    f"[fem] removed {removed} scratch file(s) from {work}")
            for parent in (work.parent, work.parent.parent):
                try:
                    parent.rmdir()
                except OSError:
                    break
        payload["log"] = "\n".join(log_lines) + ("\n" if log_lines else "")


def describe() -> str:
    cfg = solver_config()
    bands = ", ".join(f"{w:g} nm" for w in BAND_WAVELENGTHS_NM)
    ssl_text = (
        f"Surface scattering is {'enabled' if cfg['ssl_enabled'] else 'disabled'} "
        f"with model {cfg['ssl_model']}, eta0={cfg['ssl_eta0']:g}, "
        f"reference={cfg['ssl_reference_nm']:g} nm, exponent={cfg['ssl_exponent']:g}; "
        "loss_dB_km and all mode decisions use confinement plus this SSL term. "
    )
    budgets = ", ".join(f"{b['max_dofs']:,}" for b in cfg["band_settings"].values())
    solve = (
        f"Local body-fitted FEM (full-vectorial, element order {cfg['fem_order']}) "
        f"in {len(BAND_WAVELENGTHS_NM)} band(s) ({bands}). Each band centre is ONE "
        f"adaptive solve that re-meshes toward the walls carrying field, up to "
        f"{cfg['fem_max_iters']} refinement rounds and a per-band unknown budget "
        f"({budgets}); circular walls are meshed as exact arcs. The fundamental is the "
        f"lowest-total-loss mode with at least {cfg['core_fraction_min']:g} of its "
        f"power inside the core. ")
    if cfg["dispersion_enabled"]:
        disp = (
            f"HCF_DISP_N_POINTS={cfg['disp_n_points']}: each band adds one dispersion "
            f"solve series ({cfg['disp_n_points']} wavelengths, "
            f"{cfg['disp_delta_nm']:g} nm apart, one fixed mesh, mode followed by "
            f"field overlap). ")
    else:
        disp = "HCF_DISP_N_POINTS=1: dispersion is not solved and not scored. "
    if math.isinf(cfg["screen_loss_dB_km"]):
        schedule = (
            f"All jobs run in one pool of {cfg['wavelength_jobs']} solver processes "
            f"(HCF_COMSOL_WAVELENGTH_JOBS); there is no early screen "
            f"(HCF_COMSOL_SCREEN_LOSS_DB_KM=inf). ")
    else:
        schedule = (
            f"Bands run SERIALLY; if a band centre's total loss exceeds "
            f"{cfg['screen_loss_dB_km']:g} dB/km (HCF_COMSOL_SCREEN_LOSS_DB_KM) the "
            f"evaluation stops there with no score. ")
    return (solve + disp + schedule + ssl_text
            + "One failed band fails the whole evaluation. Per-band metrics are named "
            "band_<label>_<metric>. Evaluations take minutes (6-tube) to tens of "
            "minutes (nested); run `python dataset/fem_geometry.py --dump` first to "
            "see the mesh size.")


def main(argv: list) -> int:
    if argv and argv[0] == "--config":
        print(json.dumps(solver_config(), indent=2, sort_keys=True, default=str))
        return 0
    if argv and argv[0] == "--bands":
        print(band_metrics.describe())
        return 0
    if argv and argv[0] not in ("--describe",):
        print(__doc__)
        return 2
    print(f"=== Solver: {SOLVER_VERSION} ===")
    print(f"bands: {', '.join(f'{w:g} nm' for w in BAND_WAVELENGTHS_NM)}")
    print(f"metrics provided: {', '.join(PROVIDED_METRICS)}")
    print()
    print(describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
