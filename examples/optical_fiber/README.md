# Optical iteration-0 construction

`OpticalFiber.seed_states()` supplies `natphot2025_fig1.py` as the starting code
for every iteration-0 parent. No score is assumed; generated candidates receive
their scores from the existing fixed FEM evaluator. Use the existing optical
YAML and launch scripts. Resuming a checkpoint preserves its saved archive.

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
