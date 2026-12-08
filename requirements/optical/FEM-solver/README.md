# hcf-fem — body-fitted FEM mode solver for hollow-core fibers

A standalone copy of the NEXUS-HCF body-fitted solver
(`nexus_hcf.simulation.fem_bodyfitted`, `Nexus-hcf-260710` tree). It has no
`nexus_hcf` dependency. Only import paths were changed, so results match the
NEXUS solver bit-for-bit (verified on a 6-tube design: identical `Re n_eff`,
`Im n_eff` equal to ~1e-15 relative).

Used by `tasks/_hcf-task-localFEM` as a local replacement for COMSOL.

## Install

```bash
.venv/bin/pip install -e FEM-solver          # from naiveflow-main_pivot/
```

Dependencies: numpy, scipy, scikit-fem ≥ 12, gmsh, meshio, matplotlib.

## Layout

| Module | Origin | Notes |
|---|---|---|
| `hcf_fem/fem_bodyfitted.py` | `simulation/fem_bodyfitted.py` | `_intensity_overlap` inlined from `mesh_convergence.py` |
| `hcf_fem/dispersion.py` | `simulation/dispersion.py` | + optional `center_mode_selector` hook (default behaviour unchanged) |
| `hcf_fem/base.py`, `eig_refine.py` | `simulation/` | verbatim |
| `hcf_fem/geometry/{primitives,fiber,operations,topologies}.py` | `geometry/` | verbatim |
| `hcf_fem/ssl.py` | **new** | interface-field overlap F and core-power fraction |
| `tests/` | NEXUS `test_simulation_fem_bodyfitted.py`, `test_simulation_dispersion.py` | the legacy-`VectorialFEMSolver` integration test is dropped |

## Usage

```python
import numpy as np
from hcf_fem import (AdaptiveConfig, BodyFittedFEMConfig, BodyFittedFEMSolver,
                     FEMFormulation, HollowCoreFiber, Circle, Ring,
                     compute_interface_overlap, core_power_fraction)

np.random.seed(0)                       # ARPACK start vector -> reproducible
fiber = HollowCoreFiber(outer_radius=62.5, core_radius=20.0)
fiber.add_element(Circle(0, 0, 56.0, material="air"))
# ... glass Ring tubes ...

cfg = BodyFittedFEMConfig(
    formulation=FEMFormulation.VECTORIAL_FULL, full_element_order=2, n_eig=20,
    mesh_size_membrane_um=1.5, mesh_size_bulk_um=6.0, wall_layers=4,
    radiation_resolve_r_um=56.0, radiation_mesh_size_um=0.45)
solver = BodyFittedFEMSolver(config=cfg)
result, trajectory = solver.compute_modes_adaptive(
    fiber, 1550.0, n_modes=20,
    adaptive=AdaptiveConfig(strategy="remesh", max_iters=2, max_dofs=800_000))
for mode, raw in zip(result.modes, solver.last_raw_modes):
    F = compute_interface_overlap(raw, 1550.0)["surface_overlap_um_inv"]
    print(mode.n_eff, mode.loss_dB_km, F, core_power_fraction(raw, 20.0))
```

## `ssl.py`: the interface-field overlap

`compute_interface_overlap` uses the COMSOL SSL template's definition:

```
F = ∮_{air–glass} |E|² dl  /  ∫_{air ∪ glass, no PML} Re(Ex Hy* − Ey Hx*) dA     [µm⁻¹]
```

(impedance factors cancel). For VECTORIAL_FULL modes, E_t = ê_t/β,
E_z = i·ê_z, and Z0·H_t = (∇×E)_t/(i k0). The line integral uses facet
quadrature on the air–glass interior facets and averages the air-side and
glass-side traces, since normal E jumps across the interface. Scalar modes fall
back to ∮|ψ|²/∫|ψ|². NEXUS's own `fiber_metrics.compute_ssl` handles scalar
nodal fields only.

## Practical notes (measured)

- **BLAS threads: use 1 per solve.** SuperLU + ARPACK are dominated by tiny BLAS
  calls and lose to thread sync when over-threaded. To use more cores, run more
  independent solves in parallel.
- **Seed numpy** (`np.random.seed(0)`) before solving. Otherwise ARPACK's start
  vector varies and the core mode can be missed run to run.
- **Set `fiber.core_radius`.** The adaptive solver seeds its tracked mode by
  core-power fraction; without it, it falls back to the lowest-loss mode, which
  can be a spurious radiation, lumen or gap mode.
- `full_element_order=1` is a fast relative-ranking screen. Absolute
  confinement losses need order 2.
- Memory: the order-2 sparse LU dominates. See the localFEM task README for
  measured peak RSS per band.
