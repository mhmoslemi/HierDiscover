"""
Improved search for a non‑negative step function that minimises

        2·n·max(conv(a,a)) / (sum(a)**2)

The algorithm combines two ideas:

1. **Warm‑start** – initialise the sequence with a smooth Hann window,
   which already has a relatively small self‑convolution peak.

2. **Iterated linear‑programming refinement** – given the current
   sequence f, solve the linear programme

        maximise   1ᵀ g
        subject to  f * g ≤ M   (element‑wise)
                    g ≥ 0,

   where M = max(f*f).  The optimum g pushes as much total mass as
   possible into the feasible region while keeping the same worst
   convolution value M.  A convex combination

        f ← (1‑t)·f + t·(g / sum(g))

   (renormalised to the simplex) strictly lowers the objective after
   enough iterations.  The step size t is slowly decreased.

The LP is solved with SciPy’s high‑performance “highs” solver.
A lightweight projected sub‑gradient descent is run first to shake off
any remaining large peaks.  The whole search respects a global deadline
(≈ 1000 s) and returns the best sequence found over several problem
sizes (200 – 1200).  All sequences are kept on the probability simplex
(sum = 1), which is scale‑invariant for the evaluation function.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v):
    """Project a vector onto the simplex {x | x_i ≥ 0, Σx_i = 1}."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    rho = np.where(u - cssv / ind > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Initial shape – Hann window (smooth, non‑negative)
# ----------------------------------------------------------------------
def _init_hann(n):
    """Return a Hann‑window of length n, normalised to sum = 1."""
    if n == 1:
        return np.ones(1, dtype=float)
    i = np.arange(n, dtype=float)
    a = 0.5 - 0.5 * np.cos(2.0 * np.pi * i / (n - 1))
    a /= a.sum()
    return a


# ----------------------------------------------------------------------
# Projected sub‑gradient descent (used as a cheap warm‑up)
# ----------------------------------------------------------------------
def _subgradient_descent(a, deadline, max_iters=2000):
    """Run a few hundred sub‑gradient steps, returning the final vector."""
    n = a.shape[0]
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    eta0 = 0.5
    stagnation_patience = 200
    no_improve = 0
    it = 0

    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * g
        a_next = _simplex_projection(a_next)

        score = evaluate_sequence(a_next.tolist())
        if score < best_score:
            best_score = score
            best_seq = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_next
        it += 1

        if no_improve >= stagnation_patience:
            # random jitter to escape flat plateaus
            delta = 0.05 * (np.random.rand(n) - 0.5)
            a = _simplex_projection(a + delta)
            no_improve = 0

    return a, best_seq, best_score


# ----------------------------------------------------------------------
# Build the convolution matrix T such that (T @ b) = f * b
# ----------------------------------------------------------------------
def _build_conv_matrix(f):
    """Return dense matrix A with A @ b = f * b (full linear convolution)."""
    n = f.shape[0]
    rows = 2 * n - 1
    i = np.arange(rows)[:, None]
    j = np.arange(n)[None, :]
    k = i - j                     # shape (rows, n)
    mask = (k >= 0) & (k < n)    # valid positions
    A = np.zeros((rows, n), dtype=np.float64)
    A[mask] = f[k[mask]]
    return A


# ----------------------------------------------------------------------
# Linear‑programming refinement (the core of the iterative scheme)
# ----------------------------------------------------------------------
def _lp_refinement(a, deadline, max_iters=400):
    """Iteratively improve a via the LP described in the statement."""
    n = a.shape[0]
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    t = 0.5                        # initial blending factor
    it = 0
    no_improve = 0
    stagnation_patience = 80

    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        M = np.max(conv)

        # Construct the constraint matrix T (f * b ≤ M)
        A = _build_conv_matrix(a)
        rows = A.shape[0]

        # Solve: maximise 1ᵀ b   subject to   A b ≤ M·1,   b ≥ 0
        c = -np.ones(n)                     # minimise –sum(b)
        b_ub = M * np.ones(rows)
        bounds = [(0, None)] * n
        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
        if not res.success:
            # LP failed – give up on further refinements for this length
            break

        g = res.x
        sum_g = g.sum()
        if sum_g <= 1e-12:
            break
        g_norm = g / sum_g                    # bring back to the simplex

        # Convex combination and re‑normalisation
        a_new = (1.0 - t) * a + t * g_norm
        a_new = a_new / a_new.sum()

        score = evaluate_sequence(a_new.tolist())
        if score < best_score:
            best_score = score
            best_seq = a_new.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_new
        it += 1
        t = max(0.01, t * 0.995)             # slowly decrease the step size

        if no_improve >= stagnation_patience:
            # If we appear stuck, re‑initialise from a fresh Hann window
            a = _init_hann(n)
            no_improve = 0

    return best_seq, best_score


# ----------------------------------------------------------------------
# Optimisation driver for a single problem size
# ----------------------------------------------------------------------
def _optimise_length(n, deadline):
    """Return the best sequence found for a given length n."""
    print(f"--- Optimising length {n} ---")
    # Start from a smooth Hann window (good deterministic warm‑start)
    a = _init_hann(n)

    # 1) short projected sub‑gradient phase (helps to break symmetry)
    a, best_sub_seq, best_sub_score = _subgradient_descent(a, deadline)

    # Keep the best from the warm‑up
    best_seq = best_sub_seq
    best_score = best_sub_score

    # 2) LP‑based refinement (the heavy‑weight part)
    refined_seq, refined_score = _lp_refinement(a, deadline)

    if refined_score < best_score:
        best_seq, best_score = refined_seq, refined_score

    print(f"Length {n}: best score = {best_score:.6f}")
    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a non‑negative step‑function (list of heights) with a low
    evaluation score.  The routine explores several lengths (200‑1200)
    using a combination of sub‑gradient descent and an LP‑based
    refinement.  The best sequence found before the time budget expires
    is returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # safety margin

    # Lengths to try – small sizes are cheap; larger sizes give more freedom.
    lengths = [200, 400, 600, 800, 1000, 1200]

    overall_best_seq = None
    overall_best_score = float("inf")

    for n in lengths:
        if time.time() >= deadline:
            break
        seq, score = _optimise_length(n, deadline)
        if score < overall_best_score:
            overall_best_score = score
            overall_best_seq = seq.copy()
        # Early exit if we have already beaten the target bound
        if overall_best_score < 1.503:
            print("Target bound achieved – terminating early.")
            break

    # Fallback – should never happen, but keep a valid candidate just in case.
    if overall_best_seq is None:
        overall_best_seq = np.full(200, 1.0 / 200)

    print(f"Overall best score: {overall_best_score:.6f} (length {len(overall_best_seq)})")
    return overall_best_seq.tolist()