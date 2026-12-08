"""One FEM solve, run as a child process by ``_fem/runner.py``. FIXED FILE.

    python job.py <job.json> <result.json>

The job file is fully resolved by ``solver_backend.py``: the converted
``hcf_fem`` fiber (``HollowCoreFiber.to_dict()``), the solver configuration and
the wavelength. This process imports nothing from ``dataset/`` — only the
``hcf_fem`` package — so a solve cannot depend on which design module happens
to be cached.

Two kinds of job:

``center``
    ``compute_modes_adaptive`` (remesh strategy) at one band centre. Every
    returned mode is written with its complex n_eff, the normalized air-glass
    interface field ``F`` (``surface_overlap_um_inv``, the COMSOL template's
    definition) and its geometric core-power fraction. Loss, SSL, mode
    selection and HOMER are computed by the PARENT from these numbers, so
    recalibrating SSL never re-solves.

``dispersion``
    ``DispersionCalculator`` with field-overlap mode tracking on a fixed mesh:
    every stencil wavelength is solved with the same mesh settings, and the
    tracked branch starts from the mode with the largest core-power fraction.
"""

from __future__ import annotations

import json
import math
import sys
import time


def _fem_config(job: dict, n_eig: int):
    from hcf_fem import BodyFittedFEMConfig, FEMFormulation

    fem = dict(job["fem"])
    fem["formulation"] = FEMFormulation(fem["formulation"])
    fem["n_eig"] = n_eig
    return BodyFittedFEMConfig(**fem)


def _solver(job: dict, n_eig: int):
    from hcf_fem import BodyFittedFEMSolver

    return BodyFittedFEMSolver(config=_fem_config(job, n_eig), **job["solver"])


def _run_center(job: dict, fiber) -> dict:
    from hcf_fem import AdaptiveConfig, compute_interface_overlap, core_power_fraction

    wavelength = float(job["wavelength_nm"])
    core_r = fiber.core_radius

    def attempt(n_eig):
        solver = _solver(job, n_eig)
        res, ar = solver.compute_modes_adaptive(
            fiber, wavelength, n_modes=int(job["n_modes"]),
            adaptive=AdaptiveConfig(strategy="remesh", **job["adaptive"]))
        return solver, res, ar

    # Sanity gate + retry: on some geometries ARPACK's n_eig-pair window misses
    # the physical air-guided fundamental entirely and every returned mode is a
    # spurious radiation/PML mode (measured 6e5 dB/km). Widening the window
    # recovers it. If even the retry is non-physical, fail rather than report it.
    n_eig = int(job["n_eig"])
    solver, res, ar = attempt(n_eig)
    if not float(ar.final_loss_dB_km) < job["loss_sanity_dB_km"]:
        print(f"[fem] tracked loss {ar.final_loss_dB_km:.3g} dB/km is non-physical; "
              f"retrying with n_eig={2 * n_eig}", flush=True)
        n_eig *= 2
        solver, res, ar = attempt(n_eig)
    if not float(ar.final_loss_dB_km) < job["loss_sanity_dB_km"]:
        raise RuntimeError(
            f"eigensolver could not lock onto a physical air-guided core mode at "
            f"{wavelength:g} nm (tracked loss {ar.final_loss_dB_km:.3g} dB/km even "
            f"at n_eig={n_eig}). The design may have no guided core mode.")

    raws = solver.last_raw_modes or []
    modes = []
    for index, (mode, raw) in enumerate(zip(res.modes, raws)):
        overlap = compute_interface_overlap(raw, wavelength)
        modes.append({
            "mode_index": index,
            "neff_real": float(mode.n_eff.real),
            "neff_imag": float(mode.n_eff.imag),
            "surface_overlap_um_inv": float(overlap["surface_overlap_um_inv"]),
            "core_fraction": core_power_fraction(raw, core_r),
        })
    tracked = min(range(len(res.modes)),
                  key=lambda i: abs(complex(res.modes[i].n_eff) - complex(ar.final_n_eff)),
                  default=None)
    trajectory = ar.trajectory
    return {
        "result_schema": "hcf-fem-ssl-v1",
        "kind": "center",
        "wavelength_nm": wavelength,
        "n_glass": solver._resolve_materials(fiber, wavelength * 1e-3).n_glass,
        "core_radius_um": core_r,
        "modes": modes,
        "tracked_mode_index": tracked,
        "n_eig_used": n_eig,
        "interface_facets": overlap["interface_facets"] if modes else 0,
        "overlap_method": overlap["method"] if modes else None,
        "adaptive": {
            "iterations": int(ar.iterations),
            "converged": bool(ar.converged),
            "note": str(ar.note),
            "final_dofs": int(trajectory[-1].dofs) if trajectory else None,
            "loss_trajectory_dB_km": [float(t.loss_dB_km) for t in trajectory],
            "dofs_trajectory": [int(t.dofs) for t in trajectory],
            # The FIRST mesh already exceeded max_dofs, so no remesh round ran and
            # the loss is a single coarse solve (measured 3-5x LOW on nested designs).
            "mesh_budget_exhausted_at_iter0": bool(
                ar.iterations == 1 and "exceeds max_dofs" in ar.note),
        },
    }


def _run_dispersion(job: dict, fiber) -> dict:
    from hcf_fem import DispersionCalculator, DispersionConfig

    wavelength = float(job["wavelength_nm"])
    solver = _solver(job, int(job["n_eig"]))
    disp = job["dispersion"]

    def core_seeded(result):
        # The default centre pick is the min-loss mode, which on multi-tube
        # geometries can be a gap/lumen mode. Track the core mode instead.
        return result.modes[solver._seed_core_mode(solver.last_raw_modes, fiber.core_radius)]

    calc = DispersionCalculator(
        DispersionConfig(delta_lambda_nm=float(disp["delta_nm"]),
                         n_points=int(disp["n_points"]),
                         mode_tracking="field_overlap",
                         n_modes=int(disp["n_modes"])),
        center_mode_selector=core_seeded)
    result = calc.compute(solver, fiber, wavelength)
    out = result.to_dict()
    return {
        "result_schema": "hcf-fem-dispersion-v1",
        "kind": "dispersion",
        "wavelength_nm": wavelength,
        "chromatic_dispersion_ps_nm_km": float(result.D_ps_nm_km),
        "disp_reliable": bool(result.reliable),
        "dispersion_method": str(result.method),
        "dispersion_detail": out,
    }


def main(argv) -> int:
    job_path, result_path = argv[1], argv[2]
    with open(job_path, encoding="utf-8") as handle:
        job = json.load(handle)

    import numpy as np

    # scipy's ARPACK draws its start vector from the GLOBAL numpy RNG; pin it so
    # the same design scores the same twice (measured: 73 vs 6e5 dB/km unpinned).
    np.random.seed(0)

    from hcf_fem import HollowCoreFiber

    fiber = HollowCoreFiber.from_dict(job["fiber"])
    start = time.time()
    payload = (_run_center if job["kind"] == "center" else _run_dispersion)(job, fiber)
    payload["wall_s"] = round(time.time() - start, 3)

    def finite_or_none(value):
        return value if not isinstance(value, float) or math.isfinite(value) else None

    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        if isinstance(obj, complex):
            return {"re": obj.real, "im": obj.imag}
        if isinstance(obj, (np.floating, np.integer, np.bool_)):
            obj = obj.item()
        return finite_or_none(obj)

    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(clean(payload), handle, indent=1)
    print(f"[fem] {job['kind']} {job['wavelength_nm']:g} nm done in {payload['wall_s']:g} s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
