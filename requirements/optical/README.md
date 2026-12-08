# Optical evaluation sources

This directory contains the fixed local FEM task and `hcf_fem` solver used by
`evaluation/optical_fiber.py`. It was copied from the local
`figures/Optical/naiveflow-main_pivot` checkout of `hcf-release` (`35a7dfb`).
Evaluation and worker deployment use this copy; the original checkout is not required.

Install the dependencies from the HierDiscover repository root:

```bash
python -m pip install -r requirements/requirements-optical.txt
```

The task sources are in `tasks/_hcf-task-localFEM-template/seed/`.
The solver package and its technical notes are in `FEM-solver/`.

Optical runs automatically refresh `best_optical_fiber.png` and `.svg` after
each evaluated step. These show the exact saved winning geometry with a
magnified glass–air interface. To regenerate a run's plot:

```bash
python -m analysis.plot_optical_fiber runs/YOUR_OPTICAL_RUN
```

To draw and validate the bundled geometry example without running FEM:

```bash
python -m analysis.plot_optical_fiber --file examples/optical_fiber/six_tube.py
```
