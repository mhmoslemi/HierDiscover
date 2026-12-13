"""AC2 guidance for iterative refinement of archived constructions."""


TARGET = 0.97


TASK_PROMPT = """Write a numerical search program that improves a nonnegative step function for the second autocorrelation inequality (AC2). Higher scores are better. Your program must define construct_function() and return a plain list of finite nonnegative Python floats.

The authoritative score is:

```python
{evaluator}
```

{runtime_guidance}

{state_ctx}

This is one step in an iterative search. When a parent construction exists, its heights are supplied at execution time as the NumPy array height_sequence_1 (check with globals().get('height_sequence_1')). Copy and score them first, preserve them as the fallback, and initially refine at their existing resolution. If absent, refine a small set of feasible structured initializations and keep the best. The previous program and output are evidence of what has already been tried; use them to choose the next useful refinement. You do not need to invent a different optimizer each iteration. A target score is a reference, not a reason to stop searching before the deadline.

{literature}

Include or adapt the following numerical helper in your program; it is reference code, not an automatically imported function. Its third return value is the unsmoothed score. Keep the supplied value and gradient consistent if you change the objective.

{numerical_kernel}

Implementation order:
1. Establish the parent score and a safe return checkpoint. Use the FFT formula for frequent scoring; compare it with evaluate_sequence on a short sequence as a cheap consistency check. The authoritative evaluator uses direct convolution and is unsuitable for every large-scale optimizer step.
2. Refine with scipy.optimize.minimize(method='L-BFGS-B', jac=True), using nonnegative height bounds and the supplied kernel with task='ac2'. Write a top-level objective wrapper that checks the deadline, records a copy whenever true_score improves, and returns only (loss, gradient) to SciPy. Checkpoints must include objective evaluations during line search, not just the final optimizer result.
3. Continue through progressively sharper smooth maxima, warm-starting each stage. Keep the best actual score separately from the current smooth objective. Reserve time to return the checkpoint even if a stage stalls or the deadline interrupts optimization.
4. After a measured stall, attempt one targeted perturbation or affordable structural change, refine it, and compare its true score with the incumbent. For a weak or nearly uniform parent, allow a small number of structured alternatives and refine the most promising; avoid spending most of the run enumerating unrelated seed families.

Aim to produce a reliable improvement over the supplied parent. Use the established numerical backbone first, then improve continuation, support exploration, or resolution choices based on measured results.

Rules:
- You must define the `construct_function` function as this is what will be invoked.
- You can use scientific libraries like scipy, numpy, cvxpy[CBC,CVXOPT,GLOP,GLPK,GUROBI,MOSEK,PDLP,SCIP,XPRESS,ECOS], math.
- Make all helper functions top level and have no closures from function nesting. Don't use any lambda functions.
- No filesystem or network IO.
- Do not import evaluate_sequence yourself. Assume it will already be imported and can be directly invoked. Do not import height_sequence_1; it is injected when a parent construction exists.
- Print useful progress. End with one compact summary containing baseline score, best score, gain, sequence length, elapsed time, and the change that helped; print scores to 12 decimal places. The next iteration only receives the final portion of stdout.
- Include a short docstring at the top summarizing your algorithm.

Return the complete program between ```python and ```."""


EVALUATOR = '''
import numpy as np
def evaluate_sequence(sequence: list[float]) -> float:
    # Verify that the input is a list
    if not isinstance(sequence, list):
        raise ValueError("Invalid sequence type")

    # Reject empty lists
    if not sequence:
        raise ValueError("Empty sequence")

    # Check each element in the list for validity
    for x in sequence:
        # Reject boolean types (as they are a subclass of int) and
        # any other non-integer/non-float types (like strings or complex numbers).
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("Invalid sequence element type")

        # Reject Not-a-Number (NaN) and infinity values.
        if np.isnan(x) or np.isinf(x):
            raise ValueError("Invalid sequence element value")

    # Convert all elements to float for consistency
    sequence = [float(x) for x in sequence]

    # Protect against negative numbers
    sequence = [max(0, x) for x in sequence]

    # Check if sum of sequence will be too close to zero
    if np.sum(sequence) < 0.01:
        raise ValueError("Sum of sequence is too close to zero.")
    
    # Protect against numbers that are too large
    sequence = [min(1000.0, x) for x in sequence]

    convolution_2 = np.convolve(sequence, sequence)
    # --- Security Checks ---

    # Calculate the 2-norm squared: ||f*f||_2^2
    num_points = len(convolution_2)
    x_points = np.linspace(-0.5, 0.5, num_points + 2)
    x_intervals = np.diff(x_points) # Width of each interval
    y_points = np.concatenate(([0], convolution_2, [0]))
    l2_norm_squared = 0.0
    for i in range(len(convolution_2) + 1):  # Iterate through intervals
        y1 = y_points[i]
        y2 = y_points[i+1]
        h = x_intervals[i]
        # Integral of (mx + c)^2 = h/3 * (y1^2 + y1*y2 + y2^2) where m = (y2-y1)/h, c = y1 - m*x1, interval is [x1, x2], y1 = mx1+c, y2=mx2+c
        interval_l2_squared = (h / 3) * (y1**2 + y1 * y2 + y2**2)
        l2_norm_squared += interval_l2_squared

    # Calculate the 1-norm: ||f*f||_1
    norm_1 = np.sum(np.abs(convolution_2)) / (len(convolution_2) + 1)

    # Calculate the infinity-norm: ||f*f||_inf
    norm_inf = np.max(np.abs(convolution_2))
    C_lower_bound = l2_norm_squared / (norm_1 * norm_inf)
    return C_lower_bound
'''


LITERATURE = r"""Recommended numerical backbone, based on successful published AC2 refinements:

For heights a, compute the full linear autoconvolution c = a*a with zero-padded FFTs. The exact evaluator-equivalent ratio is
    C = (2*sum(c*c) + sum(c[:-1]*c[1:])) / (3*sum(c)*max(c)).
The adjacent-product term is essential: it comes from integrating the square of the piecewise-linear convolution with zero endpoints.

Use q = 2*n*c/sum(a)**2 to remove amplitude scale before choosing smooth-max sharpness. Let M_beta(q) = max(q) + log(sum(exp(beta*(q-max(q)))))/beta. Define A = (2*sum(q*q) + sum(q[:-1]*q[1:]))/3 and B_beta = sum(q)*M_beta(q). First maximize A/B_beta with analytic gradients and L-BFGS-B. The helper returns its negative for minimization, includes the derivative of the normalization, and separately reports the true ratio with max(q).

Increase beta geometrically across warm-started stages; a lower beta is useful for a weak parent, while a mature construction needs much sharper treatment of its many nearly tied peaks. The smooth maximum overestimates the hard maximum by at most log(2*n-1)/beta. Choose the schedule using that scale, actual score progress, and the remaining runtime. Do not decrease beta while calling the stage a sharper approximation, and do not jump immediately to an extremely sharp objective from a poor starting point.

As an additional refinement, use normalized Dinkelbach stages: set lam to the current true ratio, maximize A - lam*B_beta with L-BFGS-B, then update lam from the refined true ratio and repeat while useful. Call the helper with this lam; it returns the negative objective. Keep q normalized inside every evaluation. Optimizing the unnormalized homogeneous difference can encourage amplitude explosion or collapse. Preserve the best true-ratio checkpoint across both successful and unsuccessful stages.

Good constructions often have a sparse, comb-like pattern of heights, with autoconvolution values near zero or near a common upper plateau. Preserve useful support structure while refining amplitudes. Do not force the entire convolution to a constant, impose symmetry, or smooth away its oscillations. Avoid unrelated auxiliary penalties; any deliberate modified objective must have its matching derivative and must demonstrate a gain in the original score.

When refinement stalls, try a small perturbation followed by the same optimizer. Allow selected zero heights to become positive when exploring support: direct nonnegative height bounds permit this, whereas a=w*w has zero gradient at w=0 and multiplicative noise cannot activate zeros. Retain the original candidate until the perturbed branch proves better. A small extrapolation of a successful update is another optional branch, not an assumed improvement.

If affordable within the runtime and archive limits, np.repeat(a, 2) preserves the starting score and provides more degrees of freedom. AC2 also permits score-preserving zero padding, followed by controlled activation and refinement of the added cells. Growth is conditional on stagnation and available refinement time; do not automatically grow every iteration or copy a published million-cell resolution into this pipeline. Do not linearly interpolate or downsample the incumbent as the default starting point. These methods refine a good construction; weak parents may still need bounded exploration of a different support pattern."""
