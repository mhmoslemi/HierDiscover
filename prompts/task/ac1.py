"""AC1 prompt for iterative, parent-preserving numerical refinement."""


TARGET = 1.5030


TASK_PROMPT = '''Improve a nonnegative step function for the first autocorrelation inequality. Write a numerical search program that returns its best sequence of heights. LOWER scores are better; every genuine decrease from the supplied parent matters.

The authoritative evaluation function is:

{evaluator}

{runtime_guidance}

{state_ctx}

Use the injected global `height_sequence_1`, when available, as the starting construction (check with globals().get('height_sequence_1')). Copy it, score it, and retain it as the fallback. First refine its heights at their existing resolution. Preserve useful parts of the previous solver; a different algorithm is not required each iteration. Treat the target as a reference, never as an early-stop condition: keep seeking a lower score even after crossing it.

{literature}

The following numerical kernel supplies the normalized objective and its analytic gradient. Copy it into your returned program and build the search around it; it is guidance, not an already imported helper.

{numerical_kernel}

For AC1 call `ac_value_gradient(a, beta, 'ac1')`, which returns `(loss_to_minimize, gradient, true_score)`. Wrap it in a top-level objective that checks the deadline, checkpoints a copy whenever the true score improves, and returns only `(loss, gradient)` to SciPy. Use `scipy.optimize.minimize` with `method='L-BFGS-B'`, `jac=True`, nonnegative bounds, and `args=(beta,)`. Warm-start each stage from the previous solution while preserving the best true-score candidate separately. Catch a dedicated deadline exception outside the optimizer and return that saved candidate. A finite-difference directional check on a small positive vector can verify any changes to the kernel before a long solve.

After a measured stall, try one targeted change and re-optimize it. Useful changes include sharpening the objective, a small perturbation, changing which near-maximum constraints receive attention, or affordable resolution refinement. Compare each trial by the true score. Avoid spending the run on thousands of fresh shape guesses or replacing a good parent with an interpolated coarse version. If no valid parent is available, use a small set of feasible nonuniform initializations and refine the best one.

Rules:
- You must define the `propose_candidate` function as this is what will be invoked.
- You can use scientific libraries such as scipy, numpy and math.
- Make all helper functions top level and have no closures from function nesting. Don't use any lambda functions.
- No filesystem or network IO.
- Do not import `evaluate_sequence` or `height_sequence_1`; the evaluator is already available and the heights are injected when a parent construction exists.
- Return a plain Python list of finite nonnegative floats. Retain the valid parent if no improvement survives true-score checks.
- Finish with a compact progress summary containing parent score, best score, length, elapsed time, and the change that helped. Print scores to 12 decimal places so the next iteration can see small gains.
- Include a short docstring at the top summarizing your algorithm.

Make sure to think and return the final program between ```python and ```.'''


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


LITERATURE = r"""Use the following refinement strategy, motivated by published smooth-minimax and near-active-constraint methods.

For n heights a, let S=sum(a), c=a*a (full linear convolution), and q=2*n*c/S**2. The true score is max(q). Compute convolution and gradients with zero-padded FFTs. Minimize the stable smooth maximum F_beta=max(q)+log(sum(exp(beta*(q-max(q)))))/beta using nonnegative L-BFGS-B. Its gradient must include the derivative of S**2; the supplied kernel does this. This normalized objective makes beta independent of the arbitrary height scale.

Use a continuation schedule: begin with moderate sharpness for a weak or substantially perturbed parent, then INCREASE beta geometrically as each stage settles. For an already refined parent, start sharper and use smaller increments. The smoothing bias is at most log(2*n-1)/beta; use this bound to relate sharpness to the score improvement being sought. Do not jump to extreme beta from a weak start, and do not reduce beta while calling it finer maximum refinement. Check actual max(q) throughout: improvement of the smoothed loss alone is insufficient. Many convolution positions can nearly tie for the maximum, so use their combined softmax gradient rather than only the largest position.

Once height refinement stalls, try small perturb-and-refine cycles, retaining the best true score. Direct nonnegative height optimization allows zero heights to become positive; if using a squared parameterization instead, explicitly activate selected zeros before refinement when testing support changes. If runtime and archive limits permit, np.repeat(a, 2) preserves the starting score and opens new degrees of freedom. Refine the enlarged sequence before considering another increase. Do not automatically double every iteration, interpolate or downsample the incumbent, or add zero padding: zero padding worsens AC1 through its explicit n factor.

As an optional stalled-search branch, solve a restricted LP or local minimax step using positions close to the convolution maximum. Add violated constraints as needed and validate the proposed step against the full nonlinear convolution before accepting it. Avoid constructing a dense all-position LP at large n. Allow a promising trial to refine away from the incumbent while keeping the best original-score sequence safe."""
