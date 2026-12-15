# Optical iteration-0 construction

`OpticalFiber.seed_states()` supplies `natphot2025_fig1.py` as the starting code
for every iteration-0 parent. No score is assumed; generated candidates receive
their scores from the existing fixed FEM evaluator. Use the existing optical
YAML and launch scripts. Resuming a checkpoint preserves its saved archive.

The converged-v2 evaluator allows six adaptive remesh rounds and 1.6 million
unknowns per wavelength, with wavelengths solved serially. Both reported modes
must pass the solver's convergence check; missing evidence, nonconvergence, or
a mismatch between the reported and tracked mode produces a numerical failure,
not a valid score. Stopping reasons and refinement trajectories are saved.
The score formula is unchanged. Earlier v1 checkpoints require a fresh run
because their accepted scores did not require convergence.

This runner adapts the colleague's geometry rules and design objective to one
submitted program per rollout, followed by external validation and evaluation.
Subsequent generations receive selected parents and their measured feedback.
The original `_hcf-dual-task-evoFEM/description_lite.md` instead describes a
continuous tool-using workspace that can validate, simulate and repair within
one attempt, and includes `abs(D_1530 + D_1570)` in its objective. Our benchmark
keeps dispersion disabled and scores loss and HOMER only; it is not an exact
reproduction of that task. The prompt makes the available workflow explicit.

The existing launch allows two hours per candidate and keeps 140 workers as
an upper limit. Each optical job reserves 32 GiB through the shared RAM admission
system, so jobs queue when memory is busy. This is an admission estimate, not a
measured peak-memory guarantee. More refinement may still reach the mesh or
time budget; those outcomes are reported instead of accepting an unstable score.

`six_tube.py` remains a geometry example. `natphot2025_fig1.py` is copied
from `Eval/dev/natphot2025_fig1_dnanf/topology_algorithm.py` in the local
`figures/Optical/naiveflow-main_pivot` checkout so deployment does not depend on
that ignored directory.

The latter approximates the five-group DNANF in Fig. 1a of Petrovich et al.,
*Broadband optical fibre with an attenuation lower than 0.1 decibel per
kilometre*, Nature Photonics (2025), DOI: 10.1038/s41566-025-01747-5.
Source data: https://doi.org/10.5258/SOTON/D3594 (CC BY).

It uses circular fits to the SEM tube walls, a 0.16083 µm/pixel scale, and a
computational jacket margin of 7.5 µm. Apparent SEM wall widths are multiplied
by 1.26 in the supplied reconstruction; these are estimates, not exact
manufacturing dimensions. This is the Fig. 1 calibration sample, not the
Fig. 2 HCF2 record-loss sample. Geometry validity alone establishes no optical
score. The model receives the full construction and can change its parameters
or topology. No additional YAML, manifest or preparation command is required.
