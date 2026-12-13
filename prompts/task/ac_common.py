"""Pipeline context and reference numerics shown to both AC solvers."""


CONSTRUCTION_LENGTH = "\nLength of the construction: {size}"


# This is reference code in the prompt, not an extra sandbox global. Keep the
# shared normalization and convolution adjoint identical for both objectives.
NUMERICAL_KERNEL = '''Reference numerical kernel (include it and its imports in your final program; it is not pre-imported). It returns a loss to MINIMIZE, its analytic gradient, and the original unsmoothed score. Work in float64. Start from nonnegative heights with positive mass, rescaled to sum 1; use nonnegative bounds in the optimizer. The normalized convolution makes the objective and sharpness independent of height scale. No auxiliary penalties are needed.

```python
import numpy as np
from scipy.signal import fftconvolve

def ac_value_gradient(a, beta, task, lam=None):
    a = np.asarray(a, dtype=np.float64)
    n = a.size
    S = float(a.sum())
    if n == 0 or S <= 0 or not np.isfinite(S):
        bad_score = np.inf if task == "ac1" else -np.inf
        return np.inf, np.zeros_like(a), bad_score
    scale = 2.0 * n / (S * S)
    q = scale * fftconvolve(a, a, mode="full")
    peak = float(q.max())
    weights = np.exp(beta * (q - peak))
    Z = float(weights.sum())
    p = weights / Z
    smooth_peak = peak + np.log(Z) / beta
    if task == "ac1":
        loss, w, true_score = smooth_peak, p, peak
    else:
        T = float(q.sum())
        A = (2.0 * np.dot(q, q) + np.dot(q[:-1], q[1:])) / 3.0
        dA = 4.0 * q.copy()
        dA[:-1] += q[1:]
        dA[1:] += q[:-1]
        dA /= 3.0
        B = T * smooth_peak
        dB = smooth_peak + T * p
        true_score = float(A / (T * peak))
        if lam is None:
            loss = -A / B
            w = -dA / B + (A / (B * B)) * dB
        else:
            loss = -(A - lam * B)
            w = -dA + lam * dB
    grad = 2.0 * scale * fftconvolve(w, a[::-1], mode="valid")
    grad -= 2.0 * np.dot(w, q) / S
    return float(loss), grad, float(true_score)
```

Use FFT scores for inner-loop checks; they implement the supplied evaluator's formula up to floating-point error. Verify any modified kernel on a small positive vector against evaluate_sequence and a directional finite-difference gradient before expensive search. Validate the final output against the original score, not the smooth surrogate. Rescale heights instead of clipping large values, since clipping changes the shape; sum-1 nonnegative output satisfies the evaluator's mass and height limits.'''


RUNTIME_GUIDANCE = '''Pipeline contract:
- Your search budget is {budget_s:g} seconds, with up to {max_cpus} CPU(s) and no GPU. Use time.monotonic(), reserve time for final checks and returning the list, and check the deadline inside objective calls and between optimizer stages. Catch your own deadline signal in the entrypoint and return the best checkpoint instead of losing the run.
- {length_guidance}
- Start from a copy of height_sequence_1 when present. Keep the unchanged parent as a fallback and measure its actual score. The next iteration receives the selected parent's code, construction, score, and output; local optimizer history and mutations of globals do not persist. Return the improved heights to carry progress forward.
- Spend most of the budget refining the parent. Keep escape experiments bounded, measure their true-score gains, and do not restart the whole search just to change algorithms. A weak or uniform parent may need a few structured initializations before local refinement; retain the best of those and the parent.
- Print a final summary under 500 characters: parent score, best score and gain to 12 decimals, sequence length, best sharpness, elapsed time, and the change that helped or stalled. Only the last 500 output characters are included in the next prompt.
- Reference targets are milestones, never early-stop conditions. Continue seeking improvement over the incumbent even after passing a target.'''
