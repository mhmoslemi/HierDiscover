"""AC1 search task in the TTT-Discover prompt format."""


TARGET = 1.5027


TASK_PROMPT = '''Act as an expert software developer and inequality specialist specializing in creating step functions with certain properties.

Your task is to generate the sequence of non-negative heights of a step function, that minimizes the following evaluation function:

{evaluator}

{literature}

Your task is to write a search function that searches for the best sequence of coefficients. Your function has {budget_s:g} seconds to return the best sequence it found. Check elapsed time during the search and retain the best candidate so you can return it before the deadline.

You may code up any search method you want. The evaluate_sequence() function is already available and determines the final score. You may use a mathematically equivalent FFT-based objective and gradients internally to make the search faster. Use float64 for numerical optimization and compare candidates using the unsmoothed score.

{state_ctx}

You may want to start your search from one of the constructions we have found so far, which you can access through the 'height_sequence_1' global variable.\x20
However, you are encouraged to explore solutions that use other starting points to prevent getting stuck in a local minimum.

Reason about how you could further improve this construction.
Ideally, try to do something different than the above algorithm. Could be using different algorithmic ideas, adjusting your heuristics, adjusting / sweeping your hyperparemeters, etc.\x20
Unless you make a meaningful improvement, you will not be rewarded.

Rules:
- You must define the `propose_candidate` function as this is what will be invoked.
- Return a nonempty Python list of at most {max_points:,} finite, nonnegative heights. The evaluator clips heights above 1000; if necessary, rescale all heights together before returning them. Uniform positive rescaling preserves the score.
- You can use scientific libraries like scipy, numpy, cvxpy[CBC,CVXOPT,GLOP,GLPK,GUROBI,MOSEK,PDLP,SCIP,XPRESS,ECOS], math.
- You can use up to {max_cpus} CPUs.
- Make all helper functions top level and have no closures from function nesting. Don't use any lambda functions.
- No filesystem or network IO.
- Do not import evaluate_sequence yourself. Assume it will already be imported and can be directly invoked.
- **Print statements**: Use `print()` to log progress, intermediate bounds, timing info, etc. Your output will be shown back to you.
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


LITERATURE = """Useful approaches in the literature include FFT-based minimax optimization and linear programming on the convolution constraints that are close to binding. One approach minimizes a smooth approximation to the largest normalized autoconvolution value with L-BFGS-B, then progressively sharpens that approximation. Perturbations, mass transfers, and restarts can explore different constructions. Repeating every height an equal number of times preserves the represented step function and permits refinement at higher resolution. These are suggestions; you are encouraged to explore other methods."""
