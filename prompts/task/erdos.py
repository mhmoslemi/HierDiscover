"""Upstream TTT-Discover task for Erdős minimum overlap."""


TARGET = 0.3808


TASK_PROMPT = '''You are an expert in harmonic analysis, numerical optimization, and mathematical discovery.
Your task is to find an improved upper bound for the Erdős minimum overlap problem constant C₅.

## Problem

Find a step function h: [0, 2] → [0, 1] that **minimizes** the overlap integral:

$$C_5 = \\max_k \\int h(x)(1 - h(x+k)) dx$$

**Constraints**:
1. h(x) ∈ [0, 1] for all x
2. ∫₀² h(x) dx = 1

**Discretization**: Represent h as n_points samples over [0, 2].
With dx = 2.0 / n_points:
- 0 ≤ h[i] ≤ 1 for all i
- sum(h) * dx = 1 (equivalently: sum(h) == n_points / 2 exactly)

The evaluation computes: C₅ = max(np.correlate(h, 1-h, mode="full") * dx)

Smaller sequences with less than 1k samples are preferred - they are faster to optimize and evaluate.

**Lower C₅ values are better** - they provide tighter upper bounds on the Erdős constant.

{literature}

## Budget & Resources
- **Time budget**: {budget_s:g}s for your code to run
- **CPUs**: 2 available

## Rules
- Define `run(seed=42, budget_s={budget_s:g}, **kwargs)` that returns `(h_values, c5_bound, n_points)`
- Use scipy, numpy, cvxpy[CBC,CVXOPT,GLOP,GLPK,GUROBI,MOSEK,PDLP,SCIP,XPRESS,ECOS], math
- Make all helper functions top level, no closures or lambdas
- No filesystem or network IO
- `evaluate_erdos_solution()` and `initial_h_values` (an initial construction, if available) are pre-imported
- Your function must complete within budget_s seconds and return the best solution found

**Lower is better**. Current record: C₅ ≤ 0.38092. Our goal is to find a construction that shows C₅ ≤ 0.38080.

{state_ctx}
{construction_section}
{code_section}
'''


PARENT_CONSTRUCTION = """
You may want to start your search from the current construction, which you can access through the `initial_h_values` global variable (n={size} samples).
You are encouraged to explore solutions that use other starting points to prevent getting stuck in a local optimum.
"""


IMPROVE_PROGRAM = '''Reason about how you could further improve this construction.
Ideally, try to do something different than the above algorithm. Could be using different algorithmic ideas, adjusting your heuristics, adjusting / sweeping your hyperparemeters, etc.\x20
Unless you make a meaningful improvement, you will not be rewarded.'''


WRITE_PROGRAM = '''Write code to optimize this construction.'''


LITERATURE = """Successful constructions can have hundreds of shifts simultaneously attaining nearly the same maximum overlap. Such equioscillating configurations can be difficult to improve through ordinary local descent. An effective approach is to combine structural exploration with high-precision minimax refinement.

Use FFT-based cross-correlations and analytical gradients to optimize a log-sum-exp approximation of the maximum over all shifts. Project onto the box and integral constraints, progressively sharpen the approximation, and consider active-set Newton or trust-region linear programming for final refinement.

To explore different local optima, consider coordinated perturbations of the supplied construction, breaking approximate reflection symmetry, modifying its central region, or transferring it between non-nested discretizations. After a structural change, restart the optimization from a smoother objective and progressively sharpen it again. A temporarily worse construction may converge to a better optimum after refinement.

Preserve the best feasible construction independently throughout the search and compare candidates using the exact unsmoothed objective. Choose a coherent strategy appropriate to the supplied construction and available runtime. These are suggestions. You are encouraged to develop other methods."""
