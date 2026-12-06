"""
Search for a non‑negative step‑function that minimises the provided
evaluate_sequence() function.

The algorithm is a modernised version of the published LP‑based method:

1.  Start from a random simplex point (or the SOTA construction if it
    exists).
2.  Let f be the current sequence, n = len(f), M = max(conv(f,f)).
    Solve the linear programme
        maximise   Σ b_j
        subject to conv(f,b) ≤ M   (component‑wise) ,   b ≥ 0 .
    The solution g has a larger ℓ₁‑norm than f while keeping the
    convolution bound unchanged.
3.  For the convex combination h(t) = (1‑t)f + t g we can write the
    convolution explicitly:

        conv(h,h) = (1‑t)² conv(f,f) + 2t(1‑t) conv(f,g) + t² conv(g,g)

    The evaluation metric is then a simple function of t.
    We perform a cheap line‑search on a dense grid (extra points near 1)
    and pick the t giving the smallest value.
4.  If the line‑search yields improvement we adopt the new h(t) as f;
    otherwise we perform a tiny random walk (transfer a small amount
    between two coordinates) to escape possible stagnation.
5.  The whole process is repeated many times with different random
    initialisations and lengths (120 – 400).  The best sequence found
    before the time budget expires is returned.

All heavy operations (convolutions, LP) are kept small (n ≤ 400) so the
search comfortably finishes inside the 1000 s limit.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ------------------------------------------------------------
# Helper: fast convolution using FFT (real valued)
def _conv_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the linear convolution x*y using FFT (real inputs)."""
    n = len(x) + len(y) - 1
    m = 1 << (n - 1).bit_length()          # next power of two
    X = np.fft.rfft(x, m)
    Y = np.fft.rfft(y, m)
    return np.fft.irfft(X * Y, m)[:n]

# Helper: solve the LP   max Σ b_j   s.t. conv(f,b) ≤ M, b ≥ 0
def _solve_lp(f: np.ndarray, M: float) -> np.ndarray | None:
    n = len(f)
    # Build matrix A where A[k, j] = f[k‑j] for all valid indices
    rows = np.zeros((2 * n - 1, n), dtype=float)
    for k in range(2 * n - 1):
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        # j runs from lo … hi, coefficient = f[k‑j]
        rows[k, lo : hi + 1] = f[k - np.arange(lo, hi + 1)]
    # Objective: maximise Σ b → minimise –Σ b
    c = -np.ones(n, dtype=float)
    bounds = [(0, None)] * n                 # b ≥ 0
    res = linprog(c, A_ub=rows, b_ub=np.full(2 * n - 1, M),
                  bounds=bounds, method='highs')
    if res.success:
        return res.x
    return None

# ------------------------------------------------------------
def propose_candidate(seed: int = 0, budget_s: int = 1000, **kwargs) -> list[float]:
    """Return a sequence of non‑negative heights with a low evaluation score."""
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5   # safety margin

    # --------------------------------------------------------------------
    # Wrapper around the external evaluate_sequence (already imported)
    def _evaluate(arr: np.ndarray) -> float:
        return evaluate_sequence(arr.tolist())

    # --------------------------------------------------------------------
    # Keep the best solution seen so far
    best_seq = None
    best_score = np.inf

    # Try the known SOTA construction if the variable exists
    try:
        init = list(height_sequence_1)        # type: ignore[name-defined]
        sc = _evaluate(np.asarray(init, dtype=float))
        if sc < best_score:
            best_score = sc
            best_seq = np.asarray(init, dtype=float)
    except Exception:
        pass

    # --------------------------------------------------------------------
    # Main optimisation loop – many independent restarts
    while time.time() < deadline:
        # Random length (larger lengths give a tighter theoretical bound)
        n = np.random.randint(120, 401)       # 120 … 400

        # Random start on the simplex (positive entries, sum = 1)
        a = np.random.exponential(scale=1.0, size=n)
        a /= a.sum()

        cur_score = _evaluate(a)
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()

        # Local optimisation for this start – time‑limited (≈2 s)
        local_deadline = time.time() + min(2.0, deadline - time.time())
        while time.time() < local_deadline:
            n = len(a)
            sum_a = a.sum()

            # self‑convolution of the current vector
            conv_a = _conv_fft(a, a)          # length 2n‑1
            max_a = conv_a.max()

            # --------------------------------------------------------
            # LP step: find a direction g that can increase the total sum
            g = _solve_lp(a, max_a)
            if g is None:
                # LP failed – tiny random walk
                i, j = np.random.choice(n, size=2, replace=False)
                eps = min(a[i], 0.01) * np.random.rand()
                a[i] -= eps
                a[j] += eps
                a = np.maximum(a, 0.0)
                a /= a.sum()
                cur_score = _evaluate(a)
                continue

            # Prepare the three convolutions needed for any mixture
            conv_ag = _conv_fft(a, g)         # a * g
            conv_g  = _conv_fft(g, g)         # g * g
            sum_g   = g.sum()

            # --------------------------------------------------------
            # Line‑search on t ∈ [0,1]  – exact evaluation of the metric
            # (mixing formula is quadratic in t)
            t_grid = np.concatenate([
                np.linspace(0.0, 1.0, 31),
                np.array([0.9, 0.95, 0.98, 0.99, 0.995, 0.999])
            ])
            t_grid = np.clip(t_grid, 0.0, 1.0)

            best_t = 0.0
            best_local = cur_score

            for t in t_grid:
                if t == 0.0:
                    continue
                # convolution of the mixture using the bilinear expansion
                mix_conv = ((1.0 - t) ** 2) * conv_a \
                           + 2.0 * t * (1.0 - t) * conv_ag \
                           + (t ** 2) * conv_g
                mix_max = mix_conv.max()
                mix_sum = (1.0 - t) * sum_a + t * sum_g
                val = 2.0 * n * mix_max / (mix_sum * mix_sum)
                if val < best_local:
                    best_local = val
                    best_t = t

            if best_t > 0.0:
                # Accept the best mixture
                a = (1.0 - best_t) * a + best_t * g
                cur_score = best_local
                if cur_score < best_score:
                    best_score = cur_score
                    best_seq = a.copy()
                # early termination if we get very close to the theoretical limit
                if best_score < 1.05:
                    break
            else:
                # No improvement – perform a small random perturbation
                i, j = np.random.choice(n, size=2, replace=False)
                eps = np.random.randn() * 0.02 * a[i]
                eps = np.clip(eps, -a[i], np.inf)   # keep a[i] ≥ 0
                a[i] -= eps
                a[j] += eps
                a = np.maximum(a, 0.0)
                a /= a.sum()
                cur_score = _evaluate(a)
                if cur_score < best_score:
                    best_score = cur_score
                    best_seq = a.copy()

        # If we have already found a very good bound we can stop early
        if best_score < 1.05:
            break

    # Return the best sequence as a plain list (the caller expects a list)
    return best_seq.tolist()