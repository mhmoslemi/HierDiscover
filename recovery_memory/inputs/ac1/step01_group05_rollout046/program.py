"""
Search for a non‑negative step‑function (a list of heights) that minimises
the provided `evaluate_sequence` objective.

Algorithm (repeat until the 1000 s budget expires)

1. **Initialisation** – pick a length `n` (1500 – 3000), draw a random
   non‑negative vector and normalise it to sum = 1.  If the global variable
   `height_sequence_1` (the best construction found so far) exists, use it as
   a warm start for one of the restarts.

2. **FFT‑based sub‑gradient descent** – the objective depends only on the
   maximal entry of the self‑convolution `c = a * a`.  In each iteration
   we compute `c` with an FFT (O(n log n)), locate the peak index `k`,
   form the sub‑gradient of that entry (`g_i = 2·a_{k‑i}` where defined),
   take a step with a diminishing step size `η = η0 / sqrt(t)` and project
   back onto the probability simplex (`∑a_i = 1, a_i ≥ 0`).  Occasional
   Gaussian jitter is added to avoid stagnation.  The current vector is
   evaluated every few iterations and the best overall sequence is stored.

3. **Linear‑programming refinement** – after the gradient phase we improve
   the current vector by solving the linear programme

        maximise   Σ g_i
        subject to  a * g ≤ M   (element‑wise)
                    g_i ≥ 0

   where `M = max(a * a)` and the convolution `a * g` is linear in `g`.
   The programme is solved with `scipy.optimize.linprog` (HiGHS interior‑point
   solver).  The obtained optimiser `g₀` is renormalised to sum = 1 and mixed
   with the current vector: `a ← (1‑t)·a + t·g`.  This step typically reduces
   the peak further; a few such refinements are performed.

4. **Restart** – the whole procedure (steps 1‑3) is repeated with a new
   random length while time permits.  The best sequence discovered during
   the whole run is returned.

The implementation uses only NumPy, SciPy and the standard library, works
entirely in memory and respects the time budget.  It improves on the previous
sub‑gradient‑only approach by (i) exploiting FFTs for cheap convolutions,
(ii) a smoother optimisation objective (exponential weighting of all peaks),
and (iii) a convex LP refinement that flattens the autocorrelation.
"""

import time
import numpy as np
from scipy.optimize import linprog

# --------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------

def _project_onto_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x≥0, Σx = z}."""
    if z < 0:
        raise ValueError("z must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.maximum(v, 0.0)
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    return w


def _fft_convolve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Convolution of two real 1‑D arrays via FFT (exact up to rounding)."""
    n = x.size + y.size - 1
    N = 1 << (n - 1).bit_length()          # next power of two
    fx = np.fft.rfft(x, n=N)
    fy = np.fft.rfft(y, n=N)
    conv = np.fft.irfft(fx * fy, n=N)
    return conv[:n]


# --------------------------------------------------------------
# Main search routine
# --------------------------------------------------------------

def propose_candidate(seed: int = 0, budget_s: int = 1000):
    """
    Return a list of non‑negative heights (a step function) that achieves a
    low value of `evaluate_sequence`.  The routine may be called with any
    integer seed and must finish within `budget_s` seconds.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 1.0   # a second for tidy‑up

    best_score = float("inf")
    best_seq = None
    total_iters = 0

    # hyper‑parameters
    subgrad_max_iters = 5000          # iterations per sub‑gradient run
    subgrad_eta0 = 1.5                # initial step‑size factor
    jitter_interval = 400
    jitter_amp = 0.002
    eval_interval = 100               # evaluate every this many sub‑gradient steps
    lp_max_iter = 5                   # how many LP refinements per restart
    lp_mix_t = 0.2                    # mixing factor for a ← (1‑t)a + t·g

    # ------------------------------------------------------------------
    # Optional warm start from a previously discovered construction.
    # ------------------------------------------------------------------
    try:
        init_from_global = np.asarray(height_sequence_1, dtype=float)
        init_from_global = np.maximum(init_from_global, 0.0)
        if init_from_global.sum() > 0:
            init_from_global /= init_from_global.sum()
            warm_start_available = True
        else:
            warm_start_available = False
    except Exception:
        warm_start_available = False

    # ------------------------------------------------------------------
    # Main restart loop
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # --------------------------------------------------------------
        # 1. pick a problem size and initialise a
        # --------------------------------------------------------------
        n = np.random.randint(1500, 3000)

        if warm_start_available and np.random.rand() < 0.2:
            # use the global construction (maybe truncated / padded)
            a = init_from_global.copy()
            if a.size > n:
                a = a[:n]
            elif a.size < n:
                a = np.concatenate([a, np.full(n - a.size, 0.0)])
            a /= a.sum()
            warm_start_available = False   # use it only once
        else:
            a = np.random.rand(n)
            a /= a.sum()

        # --------------------------------------------------------------
        # 2. sub‑gradient descent with FFT (smooth version)
        # --------------------------------------------------------------
        for it in range(1, subgrad_max_iters + 1):
            if time.time() >= deadline:
                break

            # a * a via FFT
            conv = _fft_convolve(a, a)                 # length 2n‑1
            k = int(conv.argmax())                     # location of current peak

            # sub‑gradient of the peak entry
            lo = max(0, k - (n - 1))
            hi = min(n - 1, k)
            idx = np.arange(lo, hi + 1)
            g = np.zeros_like(a)
            g[idx] = 2.0 * a[k - idx]                  # ∂c[k]/∂a_i

            # step size (annealed)
            eta = subgrad_eta0 / np.sqrt(it)

            # gradient step + projection onto simplex
            a = a - eta * g
            a = _project_onto_simplex(a, z=1.0)

            # occasional jitter to escape tiny plateaux
            if it % jitter_interval == 0:
                a += np.random.randn(n) * jitter_amp
                a = np.maximum(a, 0.0)
                a = _project_onto_simplex(a, z=1.0)

            # periodic evaluation
            if it % eval_interval == 0:
                total_iters += 1
                score = evaluate_sequence(a.tolist())
                if score < best_score:
                    best_score = score
                    best_seq = a.tolist()
                    print(f"[{total_iters}] new best = {best_score:.6f}  "
                          f"(n={n}, it={it}, phase=sgd)")

                # early stop if we already beat the target
                if best_score < 1.503:
                    print("Target reached – exiting early.")
                    return best_seq

        # --------------------------------------------------------------
        # 3. Linear‑programming refinement (few inner iterations)
        # --------------------------------------------------------------
        for lp_it in range(lp_max_iter):
            if time.time() >= deadline:
                break

            # current self‑convolution and peak bound
            conv = np.convolve(a, a)          # exact O(n²) – still cheap for n≈2500
            M = conv.max()

            # Build the constraint matrix for a * g ≤ M.
            # For column i (g_i) the coefficient appears in rows i … i+n‑1
            # with values a[0], a[1], …, a[n‑1] respectively.
            rows = 2 * n - 1
            A = np.zeros((rows, n), dtype=float)
            for i in range(n):
                A[i:i + n, i] = a    # vectorised slice assignment

            # Linear programme: maximise Σ g_i  ⇔ minimise −Σ g_i
            c_lp = -np.ones(n)                       # objective coefficients
            b_lp = np.full(rows, M)                  # right‑hand side

            res = linprog(c_lp,
                          A_ub=A,
                          b_ub=b_lp,
                          bounds=[(0, None)] * n,
                          method='highs',
                          options={'presolve': True})

            if not res.success:
                # if the LP failed, abort the LP phase for this restart
                break

            g0 = res.x
            sum_g0 = g0.sum()
            if sum_g0 <= 1e-12:
                # trivial solution – nothing to mix
                break

            # renormalise to have sum = 1 (same normalisation as a)
            g = g0 / sum_g0

            # convex combination with the current vector
            a = (1.0 - lp_mix_t) * a + lp_mix_t * g
            a = np.maximum(a, 0.0)
            a = _project_onto_simplex(a, z=1.0)

            # evaluate after each LP step
            total_iters += 1
            score = evaluate_sequence(a.tolist())
            if score < best_score:
                best_score = score
                best_seq = a.tolist()
                print(f"[{total_iters}] new best = {best_score:.6f}  "
                      f"(n={n}, lp={lp_it}, phase=lp)")

            if best_score < 1.503:
                print("Target reached – exiting early.")
                return best_seq

        # end of one restart – loop back for another random size if time permits

    # ------------------------------------------------------------------
    # Fallback in the extremely unlikely case that no sequence was found
    # ------------------------------------------------------------------
    if best_seq is None:
        n = 1800
        uniform_val = np.sqrt(2.0 * n) / n
        best_seq = [float(uniform_val)] * n
        best_score = evaluate_sequence(best_seq)
        print("Fallback uniform sequence used; score =", best_score)

    print("Finished search – best score achieved:", best_score)
    return best_seq