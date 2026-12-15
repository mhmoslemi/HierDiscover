"""Hollow-core fiber design with the fixed local-FEM, centre-only objective.

Source: requirements/optical/tasks/_hcf-task-localFEM-template.
This prompt selects 1530/1570 nm, HCF_DISP_N_POINTS=1, and the default geometry
and surface-scattering settings. The Problem adapter must use the same settings.
"""

import inspect

from evaluation.optical_fiber import TARGET, score_metrics



TASK_PROMPT = """You are an expert in fiber optics, electromagnetic modeling, and computational geometry.

Your task is to write a Python program that generates a hollow-core anti-resonant fiber cross-section with the lowest Final Validation Score.

{description}

Geometry API (the complete starting or parent program follows below):
```python
{geometry_api}
```

We will validate your geometry and run a fixed full-vectorial finite-element mode solver. The solver measures the metrics used by this read-only scoring function:
```python
{evaluator}
```

{state_ctx}

Refinement workflow for this runner:
- Each response submits one complete design. The runner validates and simulates it after submission; you cannot run the evaluator inside this response.
- When a measured parent is supplied, use its actual per-wavelength results to identify the limiting loss mechanism or HOMER, then propose a focused change with a physical reason. Preserve useful features of that parent unless your hypothesis requires changing them.
- When the starting design is unmeasured, begin with a modest, explicit parameter change to the supplied construction. Do not assume replacing the entire topology improves it.
- Check the proposed contacts, jacket thickness, lumen survival, and wall thickness analytically before returning code. Address any supplied failure feedback before pursuing further optimization.
- Later generations receive a selected parent and its evaluation feedback. Do not invent an intermediate evaluation or claim that your proposed change has improved the score.

Reason about how you could improve this fiber. Consider:
- Which measured wavelength and loss mechanism limits the parent? If it has no measurements yet, treat its performance as unknown.
- Begin with a physically motivated change to wall thickness, tube size, nesting, or spacing. Keep glass contacts and surviving membranes intact.
- Could a different tube arrangement, nesting pattern, or cross-sectional shape improve guidance at both wavelengths?
- Could different wall thicknesses or gaps reduce the worst-wavelength loss?
- Could you increase higher-order-mode suppression without sacrificing the weaker wavelength?
- Does every feature preserve the structural constraints and remain practical to mesh?

{rules}

Include a short docstring at the top summarizing your design. Briefly describe your strategy, then return the complete program in one final ```python ``` block.
"""


DESCRIPTION = """One geometry must guide at both 1530 nm and 1570 nm. All geometry lengths are in micrometres.

For each wavelength, the evaluator selects a core-guided fundamental mode and measures:
- loss_dB_km: confinement loss plus surface-scattering loss, in dB/km. Lower is better.
- hom_extinction_ratio_dB: HOMER, the higher-order-mode extinction ratio, in dB. Higher is better.

HOMER is 10 * log10(higher-order-mode total loss / fundamental-mode total loss), using the evaluator's mode-selection rules. The surface-scattering contribution is 100 * (1550 / wavelength_nm)**2.5 * surface_overlap_um_inv, where the interface field is measured by the solver.

The score takes the highest loss and the lowest HOMER across the two wavelengths independently. Loss below 0.1 dB/km and HOMER above 20 dB earn no further credit. The score can be negative; lower is always better. The target -19.9 is the mathematical score floor, not a measured literature result. Chromatic dispersion is disabled and does not contribute to this task.

Both wavelengths must pass mesh-convergence validation for the reported fundamental mode. The solver allows up to six refinement rounds and 1.6 million unknowns per wavelength, stopping early when its tracked loss changes by less than 5% for two consecutive rounds. Unconverged results, missing convergence evidence, or a reported mode different from the tracked mode receive no valid score. Preserve meshable features and avoid tiny accidental gaps. Failure feedback includes the numerical stopping reason when available.

A geometry violation, a failed wavelength solve, or missing or nonfinite required metrics rejects the whole candidate. Successful results at only one wavelength are insufficient. The runner performs the validation and physical evaluation after your program constructs its geometry."""


INITIAL_CONTEXT = """The starting program below is a five-group double-nested anti-resonant fiber (DNANF), reconstructed from the SEM image in Petrovich et al., Nature Photonics (2025), Fig. 1a (doi:10.1038/s41566-025-01747-5).
It is the Fig. 1 calibration sample, with estimated circular walls and wall_scale=1.26; it is not the Fig. 2 record-loss fiber. Its geometry passes our structural checks, but its score under this benchmark has not been measured. Use it as a starting construction and return an improved complete program. Its constants and topology are editable; there is no requirement to preserve five groups or the original nesting."""


GEOMETRY_API = '''import math
from hcf_geometry import Circle, HollowCoreFiber, Polygon, Ring, TopologyGenerator

# Circle(cx, cy, r, material="air" or "glass")
# Ring(cx, cy, r_inner, r_outer, material="glass")
# Polygon(vertices=[(x, y), ...], material="air" or "glass")
# Later elements overwrite earlier material where they overlap.
# Unpainted space is glass, including the outer jacket.
# HollowCoreFiber(outer_radius=...) creates the glass disk.
# fiber.add_element(...) paints a primitive onto it.
# Define DiscoveredTopology(TopologyGenerator) with:
#   generate(self) -> HollowCoreFiber
#   to_params(self) -> dict
#   @classmethod from_params(cls, params) -> DiscoveredTopology
# DiscoveredTopology() must work with no arguments.
'''


EVALUATOR = "import math\n\n" + inspect.getsource(score_metrics)


RULES = """Geometry constraints:
- Use only the supplied Circle, Ring, and Polygon element types with air or glass materials. Generate custom curves as Polygon vertices.
- Use finite coordinates and positive radii, with r_inner < r_outer for a Ring. Polygon vertices must be distinct, counter-clockwise, and free of self-intersections. Omit a repeated closing vertex.
- Set outer_radius between 40 and 62.5 micrometres, inclusive. No glass may extend beyond that boundary.
- Leave a solid outer glass jacket between 5 and 10 micrometres thick. Its thickness is outer_radius minus the greatest radial extent of any air feature.
- Every glass tube must connect to the jacket through glass contacts. Nested tubes may touch their parent's inner surface. Disconnected glass remaining after all material overlays is rejected.
- Each air element must create a real glass-air interface in the final material map. An inert air shape floating inside an existing air region is rejected.
- Include at least one enclosed air lumen separated from the main hollow core by a surviving anti-resonant glass membrane. A solid spoke, an erased wall, or a ring painted entirely into the glass jacket is insufficient. Membranes thinner than 0.05 micrometres do not count.
- Overlapping elements are allowed. The final material map follows insertion order, with later elements taking precedence. Add the air region before its glass tube walls.

Program rules:
- Define class DiscoveredTopology inheriting from TopologyGenerator. It must be instantiable with no arguments.
- Implement generate(self) -> HollowCoreFiber, to_params(self) -> dict, and from_params(cls, params). Parameters must reproduce the same geometry; an empty dictionary is valid for a design with fixed constants.
- Construct one deterministic geometry. You may change topology, tube counts, positions, gaps, wall thicknesses, and shapes subject to the constraints.
- Make all helper functions top level. Do not use closures or lambda functions.
- No filesystem or network IO, subprocesses, or calls to the physical evaluator from your program.
- Use the supplied geometry classes unchanged. Do not modify the verifier, solver, scoring function, material model, or evaluation settings.
- Return geometry, not predicted metrics or a claimed score. The fixed evaluator supplies all physical measurements.
- When improving a parent, change the generated geometry. Editing only comments or docstrings does not create a new design."""
