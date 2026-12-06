"""
Propose a step‑function sequence that minimizes ``evaluate_sequence``.

The algorithm mixes two complementary ideas:

1. **Linear‑programming update** – given the current sequence `f` and its
   maximal self‑convolution `M = max(f*f)`, we solve the LP

        max   Σ g_j
        s.t.  (f * g)[k] ≤ M   for all k,
              g_j ≥ 0.

   The matrix of the constraints is a simple Toeplitz‑like band matrix.
   After the LP we rescale `g` to the required ℓ¹‑norm
   `√(2n)` and move the current vector towards it with a small step
   size `t`.  This step is exactly the one described in the paper excerpt
   and quickly reduces the peak of the convolution.

2. **Short projected‑gradient refinements** – after each LP we perform a
   few cheap sub‑gradient moves that directly decrease the active
   convolution entries.  The move is projected back onto the simplex
   `{x ≥ 0, Σ x = √(2n)}` so the normalisation stays exact.

The routine starts from the known construction ``height_sequence_1`` if it
exists (otherwise from a uniform distribution), alternates the two
updates while respecting the 1000 s wall‑clock budget and keeps the best
sequence found.  Random jitter is injected when the search stalls.
All numbers are non‑negative and the ℓ¹‑norm is exactly `√(2n)`, therefore
the returned sequence is a valid candidate for the scorer.
"""

import time
import math
import random
import numpy as np

# ----------------------------------------------------------------------
# Optional SciPy import – used for the linear‑programming step.
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    _SCIPY_AVAILABLE = True
except Exception:          # pragma: no cover – SciPy may be absent
    _SCIPY_AVAILABLE = False


def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """
    Project a vector onto the simplex {x ≥ 0, Σ x = s}.
    Implements the algorithm of Duchi et al. (2008).
    """
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        theta = 0.0
    else:
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


def max_convolution(x: np.ndarray) -> float:
    """
    Return the maximal entry of the (non‑circular) self‑convolution of ``x``.
    The normalisation ``Σ x = √(2n)`` ensures that the scorer value equals
    this maximum.
    """
    return np.convolve(x, x).max()


def subgradient_max_conv(a: np.ndarray):
    """
    Compute a sub‑gradient of the function ``max(a*a)`` (the peak of the
    self‑convolution) using the active set of indices where the maximum is
    attained.  Returns the sub‑gradient vector and the current maximum value.
    """
    n = a.shape[0]
    conv = np.convolve(a, a)
    max_val = conv.max()
    tol = max_val * 1e-12 + 1e-15
    active = np.where(conv >= max_val - tol)[0]

    g = np.zeros_like(a)
    for k in active:
        lo = max(0, k - (n - 1))
        hi = min(k, n - 1)
        i_vals = np.arange(lo, hi + 1, dtype=int)
        j_vals = k - i_vals
        # each pair (i,j) contributes 2*a_j to the derivative w.r.t. a_i
        g[i_vals] += 2.0 * a[j_vals]
    return g, max_val


def lp_update(f: np.ndarray, M: float, target_sum: float, t: float) -> np.ndarray:
    """
    One linear‑programming update:
    maximise Σ g_j subject to (f * g)[k] ≤ M and g ≥ 0.
    The returned vector is a convex combination (1‑t)·f + t·g,
    renormalised onto the ℓ¹‑simplex of radius ``target_sum``.
    If SciPy is unavailable or the LP fails, the original ``f`` is returned.
    """
    if not _SCIPY_AVAILABLE:
        return f

    n = f.shape[0]
    rows = 2 * n - 1

    # Build the Toeplitz‑like constraint matrix: A[k, j] = f_{k-j} (or 0)
    A = np.zeros((rows, n), dtype=float)
    for j in range(n):
        A[j:j + n, j] = f

    b = np.full(rows, M, dtype=float)
    c = -np.ones(n, dtype=float)               # maximise Σ g  <=> minimise -Σ g

    # Solve the LP (high‑performance interior‑point solver)
    res = linprog(c=c, A_ub=A, b_ub=b,
                  bounds=[(0, None)] * n,
                  method='highs',
                  options={'presolve': True})
    if not res.success:
        return f

    g0 = res.x
    sum_g0 = g0.sum()
    if sum_g0 <= 0:
        return f

    # Rescale to the required ℓ¹‑norm and take a convex step.
    g = g0 * (target_sum / sum_g0)
    new_f = (1.0 - t) * f + t * g
    new_f = simplex_projection(new_f, target_sum)
    new_f = np.maximum(new_f, 0.0)   # guard against tiny negatives
    return new_f


def propose_candidate(seed: int = 42, budget_s: float = 1000.0) -> list[float]:
    """
    Search for a non‑negative step‑function sequence that minimises
    ``evaluate_sequence``.  The algorithm alternates LP updates with short
    projected‑gradient refinements, injects random jitter when stagnating,
    and respects the 1000 s time budget.  The best sequence found is
    returned as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5      # safety margin

    # ------------------------------------------------------------------
    # Initialise the problem size and the starting vector.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init.size
        init = np.clip(init, 0.0, None)        # ensure non‑negative
        target_sum = math.sqrt(2.0 * n)
        if init.sum() > 0:
            init = init * (target_sum / init.sum())
        else:
            init = np.full(n, target_sum / n)
        a = init.copy()
    else:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        a = np.full(n, target_sum / n)

    cur_score = max_convolution(a)
    best_seq = a.copy()
    best_score = cur_score
    print(f"[init] n={n}, score={cur_score:.6f}")

    # ------------------------------------------------------------------
    # Hyper‑parameters
    # ------------------------------------------------------------------
    t = 0.2                     # step size for LP → new point blend
    grad_step = target_sum / (10 * n)   # base magnitude for gradient moves
    it = 0
    last_improve = 0

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------
    while time.time() < deadline:
        it += 1

        # ---- 1) Linear‑programming step (if SciPy available) ----
        if _SCIPY_AVAILABLE:
            M = max_convolution(a)
            a_new = lp_update(a, M, target_sum, t)
            new_score = max_convolution(a_new)
            if new_score < cur_score:
                a = a_new
                cur_score = new_score
                if new_score < best_score:
                    best_score = new_score
                    best_seq = a.copy()
                    last_improve = it
                    print(f"[Iter {it:5d}] LP improvement → best score = {best_score:.6f}")

        # ---- 2) A few cheap projected‑gradient refinements ----
        for _ in range(3):
            g_sub, max_val = subgradient_max_conv(a)
            cand = a - grad_step * g_sub
            cand = simplex_projection(cand, target_sum)
            cand = np.maximum(cand, 0.0)

            cand_score = max_convolution(cand)
            if cand_score < cur_score:
                a = cand
                cur_score = cand_score
                if cand_score < best_score:
                    best_score = cand_score
                    best_seq = a.copy()
                    last_improve = it
                    print(f"[Iter {it:5d}] gradient step → best score = {best_score:.6f}")

        # ---- 3) Random jitter when the search is stagnant ----
        if it % 200 == 0 and (it - last_improve) > 500:
            jitter = np.random.randn(n) * (target_sum * 0.005)
            cand = a + jitter
            cand = np.maximum(cand, 0.0)
            cand = simplex_projection(cand, target_sum)
            cand_score = max_convolution(cand)
            if cand_score < cur_score:
                a = cand
                cur_score = cand_score
                if cand_score < best_score:
                    best_score = cand_score
                    best_seq = a.copy()
                    last_improve = it
                print(f"[Iter {it:5d}] jitter → best score = {best_score:.6f}")

        # ---- 4) Optional restart if we have been stuck a long time ----
        if it % 500 == 0 and (it - last_improve) > 2000:
            # restart from a fresh random point (still on the simplex)
            a = np.random.rand(n)
            a = a / a.sum() * target_sum
            cur_score = max_convolution(a)
            print(f"[Iter {it:5d}] restart → score = {cur_score:.6f}")

        # ---- 5) Early stop if we have reached the target bound ----
        if best_score <= 1.503:
            print("[stop] target bound reached")
            break

    print(f"Finished after {it} iterations – best score = {best_score:.6f}")
    return best_seq.tolist()