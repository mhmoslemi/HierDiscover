"""AC2 search task in the TTT-Discover prompt format."""

# - Return a nonempty Python list of at most {max_points:,} finite, nonnegative heights. The evaluator clips heights above 1000; if necessary, rescale all heights together before returning them. Uniform positive rescaling preserves the score.
TARGET = 0.9629


TASK_PROMPT = """Act as an expert software developer and inequality specialist specializing in creating step functions with certain properties.

Your task is to generate the sequence of non-negative heights of a step functions, that maximizes the following evaluation function:

```python
{evaluator}
```

{literature}
Your task is to write a search function, construct_function(), that searches for the best sequence of coefficients. Your function has {budget_s:g} seconds to return the best sequence it found. Check elapsed time during the search and retain the best candidate so you can return it before the deadline.

You may code up any search method you want. The evaluate_sequence() function is already available and determines the final score. You may use a mathematically equivalent FFT-based objective and gradients internally to make the search faster. Use float64 for numerical optimization and compare candidates using the unsmoothed score.

{state_ctx}

You may want to start your search from one of the constructions we have found so far, which you can access through the 'height_sequence_1' global variable.\x20
However, you are encouraged to explore solutions that use other starting points to prevent getting stuck in a local minimum.

Reason about how you could further improve this construction.
Ideally, try to do something different than the above algorithm. Could be using different algorithmic ideas, adjusting your heuristics, adjusting / sweeping your hyperparemeters, etc.\x20
Unless you make a meaningful improvement, you will not be rewarded, if you are stuck you should think about how to get unstuck.

Rules:
- You must define the `construct_function` function as this is what will be invoked.
- You can use scientific libraries like scipy, numpy, cvxpy[CBC,CVXOPT,GLOP,GLPK,GUROBI,MOSEK,PDLP,SCIP,XPRESS,ECOS], math.
- You can use up to {max_cpus} CPUs.
- Make all helper functions top level and have no closures from function nesting. Don't use any lambda functions.
- No filesystem or network IO.
- Do not import evaluate_sequence yourself. Assume it will already be imported and can be directly invoked. Do not import height_sequence_1 yourself; it will already be available.
- **Print statements**: Use `print()` to log progress, intermediate bounds, timing info, etc. Your output will be shown back to you.
- Include a short docstring at the top summarizing your algorithm.

Make sure to think and return the final program between ```python and ```."""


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




LITERATURE = """One useful approach combines FFT-based evaluation with fractional optimization: for a ratio N(h)/D(h), refine N(h) - lambda D(h) and update lambda to the candidate's ratio (Dinkelbach iteration). A smooth approximation to the convolution maximum permits L-BFGS-B refinement, followed by progressively sharper approximations. Local refinement can be combined with changes to the positions, widths, and masses of nonzero blocks to explore different support patterns. Repeating every height an equal number of times preserves the represented step function before higher-resolution refinement. These are suggestions; you are encouraged to explore other methods."""



# LITERATURE = """A useful strategy is to build a different search around the supplied construction while retaining its strongest features. Use the supplied program and feedback to identify a concrete limitation in its optimization method, and address that limitation in the new program.

# When a parent construction is available, score and preserve it before making changes. During execution, inspect its support, concentration of mass, and self-convolution to choose useful search coordinates. Coordinated changes to block positions, widths, gaps, and relative masses can explore directions that independent height updates handle poorly. Apply these changes around the supplied construction, then refine the resulting candidates with FFT-based optimization. Allow exploratory branches to pass through worse scores while maintaining a separate best-so-far construction.

# For the convolution maximum, consider a local active-set or epigraph formulation that handles competing peaks jointly. Identify and refresh the relevant peak locations from the actual convolution; do not assume a fixed maximizing index. Derive gradients consistently from the evaluator-equivalent objective and compare candidates using the unsmoothed score.

# Give each exploration and refinement phase a bounded share of the available runtime. Choose resolution according to computational cost and the features being optimized; the permitted output length is a ceiling, not a target. Preserve the original parent independently of any resizing or normalization. These are suggestions: choose a coherent improvement to the supplied method and implement it fully within the execution budget."""

# # 