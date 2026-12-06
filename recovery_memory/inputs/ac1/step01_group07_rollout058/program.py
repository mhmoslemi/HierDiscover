"""
Propose a low‑scoring step‑function.

The objective of ``evaluate_sequence`` is scale‑invariant, therefore we keep
the coefficients normalized to a unit sum.  With this normalization the
objective reduces to

    score = 2·n·max(conv(a, a))

where ``conv`` is the linear convolution.  The algorithm mixes two complementary
optimisation techniques:

1. **Fast projected sub‑gradient descent** – a few thousand cheap iterations
   quickly improve a random (or the historic) start.  The gradient of the
   active convolution entry is computed analytically and the iterate is
   projected onto the probability simplex.

2. **Linear‑programming refinement** – given the current vector `f` we solve

        max   ∑ g_j
        s.t.  (f * g)_k ≤ M   for all k
              g_j ≥ 0

   where `M = max(f * f)`.  The LP pushes mass to positions that are weakly
   constrained by the current shape of `f`.  The solution `g` is renormalised
   to unit sum and mixed with `f` (convex combination).  Repeating this step
   monotonically lowers `M`.

Both phases respect the total time budget (default 1000 s).  The best vector
found is returned as a plain list of floats.  The final score is printed for
reference.
"""

import time
import math
import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _simplex_projection(v: np.ndarray) -> np.ndarray:
    """
    Project a vector onto the probability simplex {x ≥ 0, Σ x = 1}.
    """
    if v.ndim != 1:
        raise ValueError("simplex projection works on 1‑D arrays")
    n = v.shape[0]
    # sort v in descending order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # All entries are zero – return uniform vector
        return np.full_like(v, 1.0 / n)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


def _max_convolution_fft(a: np.ndarray) -> (float, int):
    """
    Return (max value, arg‑max index) of the linear convolution a*a.
    Computed via FFT for speed.
    """
    n = a.shape[0]
    L = 1 << ((2 * n - 1).bit_length())
    a_hat = np.fft.rfft(a, n=L)
    conv = np.fft.irfft(a_hat * a_hat, n=L)[: 2 * n - 1]
    idx = int(np.argmax(conv))
    return float(conv[idx]), idx


def _gradient_of_max(a: np.ndarray, k_max: int) -> np.ndarray:
    """
    Sub‑gradient of the maximum convolution term at index k_max.
    """
    n = a.shape[0]
    start = max(0, k_max - (n - 1))
    end = min(n - 1, k_max)
    i = np.arange(start, end + 1, dtype=np.int64)
    grad = np.zeros_like(a)
    grad[i] = 2.0 * a[k_max - i]
    return grad


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list:
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    `evaluate_sequence`.  The algorithm respects the given time budget.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # safety margin

    # -----------------------------------------------------------------
    # Determine problem size (use historic sequence if present)
    # -----------------------------------------------------------------
    try:
        old = np.array(globals()["height_sequence_1"], dtype=float)
        n = old.size
    except Exception:
        n = 2500          # a comfortable size for the LP phase
        old = None

    # -----------------------------------------------------------------
    # Initial vector (unit‑sum, non‑negative)
    # -----------------------------------------------------------------
    if old is not None and old.size == n:
        f = np.maximum(0.0, old)
        if f.sum() < 1e-12:
            f = np.random.rand(n)
        f = f / f.sum()
    else:
        # random Dirichlet‑like start
        f = np.random.rand(n)
        f = f / f.sum()

    # keep the best solution seen so far
    max_val, _ = _max_convolution_fft(f)
    best_f = f.copy()
    best_score = 2.0 * n * max_val
    print(f"[init] n={n}  score={best_score:.6f}")

    # -----------------------------------------------------------------
    # Phase 1 – projected sub‑gradient descent (fast coarse optimisation)
    # -----------------------------------------------------------------
    momentum = np.zeros_like(f)
    iter_sub = 0
    max_sub_iters = 8000
    while time.time() < deadline and iter_sub < max_sub_iters:
        cur_max, k_max = _max_convolution_fft(f)
        grad = _gradient_of_max(f, k_max)

        # Momentum update (exponential moving average)
        momentum = 0.9 * momentum + 0.1 * grad

        # Step‑size schedule  (decays like 1/√t)
        lr = 0.6 / math.sqrt(iter_sub + 1.0)

        # Small random jitter occasionally to escape plateaus
        if iter_sub % 250 == 0:
            jitter = np.random.randn(n) * 0.001
        else:
            jitter = 0.0

        cand = f - lr * momentum + jitter
        cand = _simplex_projection(cand)          # enforce non‑negativity & unit sum

        cand_max, _ = _max_convolution_fft(cand)
        cand_score = 2.0 * n * cand_max

        if cand_score < best_score:
            best_score = cand_score
            best_f = cand.copy()
            print(f"[subgrad improve] iter={iter_sub}  score={best_score:.6f}")

        # Accept if we made progress, otherwise keep the old point
        if cand_score < 2.0 * n * cur_max or np.random.rand() < 0.01:
            f = cand

        iter_sub += 1
        # Give the LP phase a chance when time runs low
        if time.time() > deadline - 200:
            break

    # -----------------------------------------------------------------
    # Phase 2 – linear‑programming refinement
    # -----------------------------------------------------------------
    lp_iter = 0
    max_lp_iters = 30
    while time.time() < deadline and lp_iter < max_lp_iters:
        cur_max, _ = _max_convolution_fft(f)
        M = cur_max

        # Build the (2n‑1) × n convolution matrix A where
        # A[k, j] = f_{k‑j} if 0 ≤ k‑j < n else 0.
        # Using a sparse representation (one diagonal per offset) keeps memory low.
        diag_data = np.broadcast_to(f[:, None], (n, n))       # each row = constant for one diagonal
        offsets = np.arange(n)                               # 0 … n‑1
        A = sp.diags(diag_data, offsets, shape=(2 * n - 1, n), format="csr")

        b_ub = np.full(2 * n - 1, M, dtype=float)
        c = -np.ones(n, dtype=float)                         # maximise Σ g_j  →  minimise –Σ g_j
        bounds = [(0, None)] * n

        # Solve the LP (HiGHS interior‑point method – fast and robust)
        res = opt.linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                          method="highs", options={"presolve": True})
        if not res.success:
            print(f"[LP fail] iter={lp_iter}  {res.message}")
            break

        g = res.x
        sum_g = g.sum()
        if sum_g <= 0:
            break

        # Renormalise g to unit sum (keeps scale‑invariance)
        g = g * (1.0 / sum_g)

        # Convex combination – step size shrinks with iterations
        t = 0.4 / (lp_iter + 2)
        f_new = (1.0 - t) * f + t * g
        f_new = _simplex_projection(f_new)

        new_max, _ = _max_convolution_fft(f_new)
        new_score = 2.0 * n * new_max

        if new_score < best_score:
            best_score = new_score
            best_f = f_new.copy()
            print(f"[LP improve] iter={lp_iter}  score={best_score:.6f}")

        # Accept the new point only if it does not increase the objective
        if new_score < 2.0 * n * cur_max:
            f = f_new
        else:
            # occasional random perturbation to escape possible stagnation
            f = f + np.random.randn(n) * 5e-4
            f = _simplex_projection(f)

        lp_iter += 1

    # -----------------------------------------------------------------
    # Phase 3 – short fine‑tuning with sub‑gradient (optional)
    # -----------------------------------------------------------------
    fin_iters = 0
    max_fine = 2000
    while time.time() < deadline and fin_iters < max_fine:
        cur_max, k_max = _max_convolution_fft(f)
        grad = _gradient_of_max(f, k_max)
        lr = 0.3 / math.sqrt(fin_iters + 1.0)
        cand = f - lr * grad
        cand = _simplex_projection(cand)

        cand_max, _ = _max_convolution_fft(cand)
        cand_score = 2.0 * n * cand_max
        if cand_score < best_score:
            best_score = cand_score
            best_f = cand.copy()
            print(f"[fine improve] iter={fin_iters}  score={best_score:.6f}")

        if cand_score < 2.0 * n * cur_max:
            f = cand
        fin_iters += 1

    # -----------------------------------------------------------------
    # Return the best sequence found (plain Python list)
    # -----------------------------------------------------------------
    print(f"[final] best_score={best_score:.6f}")
    return best_f.tolist()