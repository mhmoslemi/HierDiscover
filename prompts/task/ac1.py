"""TTT-Discover AC1 task with guidance for search from constant seeds."""


TARGET = 1.5027
PROMPT_REVISION = "guided-ac1-v1"


TASK_PROMPT = """Act as an expert software developer and inequality specialist specializing in creating step functions with certain properties.

Your task is to generate the sequence of non-negative heights of a step function that minimizes the following evaluation function.

{evaluator}

{literature}

Write a search function that returns the best sequence it found within {budget_s:g} seconds. You may choose any search method. The supplied evaluate_sequence() determines the score. You can use an equivalent float64 FFT calculation during the search.

{state_ctx}

Suggested focus for this parent
{focus}

You can access the current construction through the global variable height_sequence_1. Start by scoring it unchanged. Keep a separate copy of the best feasible sequence. You may explore independent starts and temporarily worse trials. Discover solutions using only the supplied parent and your own search. Do not embed a published construction.

Read the previous program and its output. Identify one limitation, design a change to test it, and compare the best true score before and after. Adapt as the search progresses. The displayed target is a milestone. Continue past it if possible. An ambitious goal under the same point limit is C < 1.5026646133.

Rules:
- Define `propose_candidate` as the entry point. Return a nonempty Python list of at most {max_points:,} finite nonnegative heights. Rescale together so the largest is 1 before returning. Check positive mass first.
- Use at most {max_cpus} CPU cores. Scientific libraries such as NumPy, SciPy, CVXPY and math are available.
- Use a monotonic deadline. Give each planned stage its own cutoff, check elapsed time inside expensive loops and solver callbacks, and leave time to return the best sequence even if a later stage stalls.
- Make all helpers top-level functions without closures or lambdas.
- No filesystem or network IO. Do not import evaluate_sequence or height_sequence_1.
- Include a short docstring summarizing your algorithm. Return the final program between ```python and ```.
- Print a final summary under 500 characters. Include the parent and best scores to 15 decimal places, n, active peak count and tolerance, stages actually run, best settings, and what stalled. The next iteration sees the end of stdout."""


EVALUATOR = '''```python
import numpy as np

def evaluate_sequence(sequence: list[float]) -> float:
    """
    Evaluates a sequence of coefficients with enhanced security checks.
    Returns np.inf if the input is invalid.
    """
    # --- Security Checks ---

    # Verify that the input is a list
    if not isinstance(sequence, list):
        return np.inf

    # Reject empty lists
    if not sequence:
        return np.inf

    # Check each element in the list for validity
    for x in sequence:
        # Reject boolean types (as they are a subclass of int) and
        # any other non-integer/non-float types (like strings or complex numbers).
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return np.inf

        # Reject Not-a-Number (NaN) and infinity values.
        if np.isnan(x) or np.isinf(x):
            return np.inf

    # Convert all elements to float for consistency
    sequence = [float(x) for x in sequence]

    # Protect against negative numbers
    sequence = [max(0, x) for x in sequence]

    # Protect against numbers that are too large
    sequence = [min(1000.0, x) for x in sequence]

    n = len(sequence)
    b_sequence = np.convolve(sequence, sequence)
    max_b = max(b_sequence)
    sum_a = np.sum(sequence)

    # Protect against the case where the sum is too close to zero
    if sum_a < 0.01:
        return np.inf

    return float(2 * n * max_b / (sum_a**2))
```'''


LITERATURE = """Research ideas for iterative discovery

1. Geometry of the objective
For nonnegative a with S = sum(a) > 0, let p = a/S and use * for full linear convolution. The score is C = max(q) with q = 2n (p*p). Compute all 2n-1 entries using an FFT padded to at least 2n-1 and an inverse transform of the squared spectrum. Using the squared magnitude would compute a different quantity. Keep FFT padding separate from the returned heights.

For sum(d) = 0 and p+t d >= 0, the score along a direction is exactly
    C(t) = 2n max_k [(p*p)[k] + 2t (p*d)[k] + t² (d*d)[k]].
Cache these three convolutions to test many feasible step lengths cheaply. Use this full quadratic to judge a direction even when a linear model proposed it.

2. Discovering shapes
A constant seed scores 2. At that seed, the central peak has zero first derivative along every mass-preserving direction. Break symmetry with asymmetric perturbations, unequal blocks or mass transfers. Try multiple cheap coarse starts, including shapes with gaps or endpoint concentrations. Refine promising distinct shapes before increasing resolution.

3. Smooth minimax search
Use F = m + log(sum(exp(beta (q-m)))) / beta with m = max(q). If w = softmax(beta q), then for the unnormalized variables a,
    grad_i F = (4n/S) sum_j w[i+j] p[j] - (2/S) dot(w,q).
Compute the sum by correlation with the correct offset. Check the gradient on a small grid. Use nonnegative L-BFGS-B or projected updates. Increase beta gradually as each solve settles. The smoothing error is at most log(2n-1)/beta. Track the unsmoothed maximum throughout, including intermediate iterates.

4. Lowering competing peaks
A classical linear program fixes p and M = max(p*p), then maximizes sum(g) over g >= 0 subject to p*g <= M at every lag. Normalize g to mass one and search along g-p. Use dense LPs only on small grids. On larger grids, start with near-maximum lags, scan the full convolution for violations, add the missing constraints and solve again.

For a requested decrease delta, seek sum(d) = 0, p+d >= 0 and
    4n (p*d)[k] <= C - delta - q[k]  for all k.
Try an augmented Lagrangian with one multiplier per lag, or Douglas-Rachford splitting between these bounds and the graph of the convolution operator. For y = A d with padded Fourier multiplier H, the graph projection of (u,v) has d_hat = (u_hat + conj(H) v_hat)/(1 + abs(H)²) and y_hat = H d_hat. Enforce the zero tail of d in the bounds projection. Check the full quadratic, shrink delta if needed and rebuild around each accepted improvement.

5. Refinement across grids
Repeating each height an equal number of times preserves the step function and its score. When doubling fits, try np.repeat(a, 2), then split equal pairs asymmetrically while preserving their mass. For example, 131,072 can grow to 262,144. Interpolation can destroy a good score. Measure any alternative resize against the unchanged incumbent. Increase n only when the new variables justify the cost.

6. Escaping a plateau
When small updates just move the worst lag, examine the set of near-tied peaks and which heights are zero. Activate selected zeros, move a gap boundary or transfer mass between distant blocks. Re-optimize each branch before judging it. Compare with an equal-time continuation of the old method. Preserve the incumbent independently of exploratory trials.

7. Learning from each iteration
Choose a few compatible ideas or derive a new method. Measure improvement per second and switch when progress stalls. Reserve time for a different method before the first solver exhausts the budget. Recheck the normalized result against every lag. Treat changes comparable to floating-point error as unresolved."""


def search_focus(score: float | None) -> str:
    """Select a starting experiment from the parent’s raw upper bound."""
    if score is None or score > 1.520:
        return ("Start with several asymmetric shapes on small grids. A fresh height_sequence_1 "
                "is constant even if the LP example calls it SOTA. Compare against that baseline "
                "and carry several promising shapes into local refinement.")
    if score > 1.510:
        return ("Compare coarse-grid restarts with refinement of the parent. Vary gaps, endpoint "
                "mass and block widths, then sharpen the best few shapes on their current grids.")
    if score > 1.505:
        return ("Alternate smooth minimax refinement with LP directions from near-active lags. "
                "Measure the true peak after each stage and reserve time to test the other method.")
    if score > 1.503:
        return ("Track the active lags as the grid changes. Compare a constrained step on the "
                "current grid against a score-preserving split followed by re-optimization.")
    if score > 1.5027:
        return ("Reduce near-tied peaks simultaneously. Compare a linearized feasibility solve "
                "with a branch that changes the zero set, then correct both using the full quadratic.")
    return ("Seek small verified improvements. Rebuild the feasibility problem after each gain, "
            "adapt the requested decrease and preconditioning, and test a support change if progress "
            "stalls. Recheck close comparisons with an independent calculation.")
