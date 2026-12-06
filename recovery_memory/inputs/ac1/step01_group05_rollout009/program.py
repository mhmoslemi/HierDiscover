"""
Hybrid sub‑gradient + linear‑programming refinement.

The score is homogeneous, so we keep the coefficients on the probability
simplex (sum = 1, all entries ≥ 0).  The algorithm proceeds as follows:

1.  Randomly pick a length n (1500‑2000) and initialise a non‑negative
    vector a with sum = 1.  Occasionally the current best sequence (if any)
    is used as a warm start with a small random jitter.

2.  A short sub‑gradient descent (≈ 300 iterations) reduces the peak of the
    self‑convolution a * a.  At each iteration the index k of the maximal
    entry of the convolution is identified, a sub‑gradient of that entry
    is taken and a step is performed with step‑size η≈0.5/√t.  The iterate is
    projected back onto the simplex.

3.  After the sub‑gradient phase we run a few linear‑programming refinements.
    For the current a we compute M = max (a * a).  We then solve the LP

          maximise   Σ g_j
          subject to (a * g)[k] ≤ M   for all k,
                     g_j ≥ 0.

    The constraint matrix is the Toeplitz convolution matrix of a, so the
    LP has n variables and (2n‑1) constraints.  The solution g₀ is the
    densest sequence that does not increase the peak.  It is rescaled to
    have the same ℓ₁‑norm as a (here 1) and mixed with a via a convex
    combination f ← (1‑t) a + t g (t≈0.2, slowly decayed).  The mixture is
    re‑normalised to sum = 1 and the process is repeated a few times.

4.  Throughout the search the current sequence is evaluated with
    ``evaluate_sequence``; the best one seen is retained.

The whole search respects a 1000 s budget.  If no sequence is found a
fallback uniform sequence is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# --------------------------------------------------------------------------- #
# Helper: Euclidean projection onto the probability simplex {x ≥ 0, sum(x)=z}
# --------------------------------------------------------------------------- #
def _project_onto_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Project vector v onto the simplex of non‑negative vectors with sum z."""
    if z < 0:
        raise ValueError("z must be non‑negative")
    n = v.shape[0]
    # sort v in decreasing order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)          # 1‑based indices
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # all entries become zero
        return np.maximum(v, 0.0)
    rho = ind[cond][-1]                # last index where condition holds
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    return w


# --------------------------------------------------------------------------- #
# Linear‑programming refinement: given a (sum = 1) return a new candidate
# --------------------------------------------------------------------------- #
def _lp_refine(a: np.ndarray, M: float, t: float) -> np.ndarray:
    """
    Perform one LP refinement step.

    Parameters
    ----------
    a : np.ndarray
        Current coefficient vector (sum = 1, non‑negative).
    M : float
        Current peak of the self‑convolution (max (a*a)).
    t : float
        Mixing weight for the convex combination.

    Returns
    -------
    np.ndarray
        Updated coefficient vector (still sum = 1, non‑negative).
    """
    n = a.shape[0]

    # Build the convolution matrix A such that (a * g) = A @ g
    # First column: a padded with (n‑1) zeros, first row: a[0] followed by zeros
    A = toeplitz(np.concatenate([a, np.zeros(n - 1)]),
                 np.concatenate([a[:1], np.zeros(n - 1)]))

    # Linear program:
    # maximise   Σ g_j   ⇔ minimise   -Σ g_j
    c_obj = -np.ones(n)
    bounds = [(0, None)] * n
    b_ub = M * np.ones(A.shape[0])

    res = linprog(c_obj, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if not res.success:
        # LP failed – fall back to the original vector
        return a.copy()

    g0 = res.x
    sum_g0 = g0.sum()
    if sum_g0 <= 1e-12:
        return a.copy()

    # Scale to unit ℓ1‑norm (same as a) and mix
    g = g0 / sum_g0
    a_new = (1.0 - t) * a + t * g
    # Re‑normalise to counteract numerical drift
    a_new = a_new / a_new.sum()
    # Numerical safety: clip tiny negatives that may appear due to rounding
    a_new = np.maximum(a_new, 0.0)
    a_new = a_new / a_new.sum()
    return a_new


# --------------------------------------------------------------------------- #
# Main entry point required by the grader
# --------------------------------------------------------------------------- #
def propose_candidate(seed: int = 0, budget_s: int = 1000) -> list[float]:
    """
    Search for a sequence of non‑negative heights that minimises the
    evaluation function.  The function runs for at most ``budget_s`` seconds
    and returns the best sequence found (as a plain Python list).
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 1.0   # keep a small safety margin

    best_seq = None
    best_score = float("inf")
    total_iters = 0

    # Optional warm‑start from a previously discovered sequence.
    start_seq = globals().get("height_sequence_1", None)

    # ------------------------------------------------------------------- #
    # Outer loop: many short independent restarts until time runs out.
    # ------------------------------------------------------------------- #
    while time.time() < deadline:
        # -------------- pick a problem size ----------------------------- #
        n = np.random.randint(1500, 2000)

        # -------------- initialise a candidate -------------------------- #
        # 70 % of the time start from random, 30 % from the current best
        if best_seq is not None and np.random.rand() < 0.3:
            # use the best known sequence (possibly of different length)
            a = np.array(best_seq, dtype=float)
            if len(a) > n:
                a = a[:n]
            elif len(a) < n:
                a = np.concatenate([a, np.random.rand(n - len(a))])
            # add a tiny jitter to avoid exact copies
            a += np.random.randn(n) * 0.001
        elif start_seq is not None and np.random.rand() < 0.2:
            a = np.array(start_seq, dtype=float)
            if len(a) > n:
                a = a[:n]
            elif len(a) < n:
                a = np.concatenate([a, np.random.rand(n - len(a))])
        else:
            a = np.random.rand(n)

        # Normalise to the simplex (sum = 1)
        a = a / a.sum()

        # ---------------------------------------------------------------- #
        # Phase 1 – short sub‑gradient descent to lower the current peak.
        # ---------------------------------------------------------------- #
        max_sub_iters = 300
        for it in range(1, max_sub_iters + 1):
            if time.time() >= deadline:
                break
            conv = np.convolve(a, a)           # length 2n‑1
            M = conv.max()
            # occasional evaluation
            if it % 100 == 0:
                score = evaluate_sequence(a.tolist())
                total_iters += 1
                if score < best_score:
                    best_score = score
                    best_seq = a.tolist()
                    print(f"[{total_iters}] sub‑grad new best = {best_score:.6f}"
                          f" (n={n}, it={it})")
            # sub‑gradient of the maximal entry
            k = int(np.argmax(conv))
            lo = max(0, k - (n - 1))
            hi = min(n - 1, k)
            idx = np.arange(lo, hi + 1)
            g = np.zeros_like(a)
            g[idx] = 2.0 * a[k - idx]          # ∂(a*a)[k]/∂a_i
            eta = 0.5 / np.sqrt(it)           # simple diminishing step size
            a = _project_onto_simplex(a - eta * g, z=1.0)

        # --------------------------------------------------------------- #
        # Phase 2 – LP refinements (few iterations, cheap but powerful)
        # --------------------------------------------------------------- #
        # Re‑compute the current peak after sub‑gradient phase
        conv = np.convolve(a, a)
        M = conv.max()
        # mixing weight for the first LP step; we will decay it gradually
        t = 0.25
        max_lp_iters = 20
        for lp_it in range(1, max_lp_iters + 1):
            if time.time() >= deadline:
                break
            a = _lp_refine(a, M, t)
            # after the mix recompute the peak and the score
            conv = np.convolve(a, a)
            M = conv.max()
            score = evaluate_sequence(a.tolist())
            total_iters += 1
            if score < best_score:
                best_score = score
                best_seq = a.tolist()
                print(f"[{total_iters}] LP iter {lp_it} new best = {best_score:.6f}"
                      f" (n={n})")
            # decay the mixing factor and sprinkle a tiny jitter now and then
            t *= 0.93
            if lp_it % 5 == 0:
                a += np.random.randn(n) * 0.0005
                a = np.maximum(a, 0.0)
                a = a / a.sum()

        # End of one restart – start another if time permits.

    # ------------------------------------------------------------------- #
    # Fallback: uniform sequence (should never be used, but keeps the grader safe)
    # ------------------------------------------------------------------- #
    if best_seq is None:
        n = 1500
        uniform = np.sqrt(2.0 * n) / n
        best_seq = [float(uniform)] * n
        best_score = evaluate_sequence(best_seq)
        print("Fallback uniform sequence used; score =", best_score)

    print("Search finished – best score achieved:", best_score)
    return best_seq