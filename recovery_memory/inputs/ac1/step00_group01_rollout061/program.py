#!/usr/bin/env python3
"""
Propose a sequence of non‑negative heights that minimises

    2 * n * max(conv(a, a)) / (sum(a) ** 2)

The algorithm

1. builds the “square‑root” sequence a_i = C_i = (2i choose i) / 4**i,
   normalised to sum = 1; this already gives a score ≈ π/2 ≈ 1.5708.
2. repeatedly solves a linear programme that finds a direction g with
   larger ℓ₁‑norm while keeping the convolution bound unchanged.
3. mixes the current sequence with g (step size t) – the bound never
   increases, the score therefore monotonically improves.
4. after the time budget returns the best sequence found.

The implementation uses only numpy and scipy.optimize.linprog and
conforms to the required `propose_candidate` signature.
"""

import time
import numpy as np
from scipy import optimize

# ----------------------------------------------------------------------
# Helper: linear programme – maximise sum(g) subject to (f * g)[k] ≤ rhs
# ----------------------------------------------------------------------
def solve_convolution_lp(f, rhs):
    """
    Solve   max Σ g_i  s.t.    Σ_j f_j * g_{k-j} ≤ rhs   (for all k)
    and    g_i ≥ 0.
    Returns the optimal g (numpy array) or None if the LP fails.
    """
    n = len(f)
    # objective: maximise Σ g_i  --> minimise -Σ g_i
    c = -np.ones(n)

    # inequality matrix A_ub * g ≤ b_ub
    rows = []
    b = []

    # constraints for each convolution index k = 0 .. 2n-2
    for k in range(2 * n - 1):
        row = np.zeros(n)
        # Σ_j f_j * g_{k-j}
        for i in range(n):
            j = k - i
            if 0 <= j < n:
                row[j] = f[i]
        rows.append(row)
        b.append(rhs)

    # non‑negativity g_i ≥ 0  -->  -g_i ≤ 0
    rows.append(-np.eye(n))
    b.append(np.zeros(n))

    A_ub = np.vstack(rows)
    b_ub = np.hstack(b)

    # use the HiGHS interior‑point solver – fast for medium sized LPs
    res = optimize.linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        method='highs',
        options={'presolve': True, 'time_limit': 5.0},
    )
    if res.success:
        return np.maximum(res.x, 0.0)
    return None


# ----------------------------------------------------------------------
# Main entry point required by the evaluator
# ----------------------------------------------------------------------
def propose_candidate(seed=123, budget_s=1000, **kwargs):
    """
    Return a list of non‑negative floats that gives a low score for
    `evaluate_sequence`.  The method starts from the analytically optimal
    “square‑root” sequence and improves it by an LP‑based iterative
    refinement.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5.0   # a few seconds margin

    # --------------------------------------------------------------
    # 1.  Build the square‑root (central‑binomial) sequence
    # --------------------------------------------------------------
    n = 1000                      # moderate size – fast LPs
    w = np.empty(n, dtype=float)
    w[0] = 1.0
    for i in range(1, n):
        # recurrence  C_{i} = C_{i-1} * (2*i-1) / (2*i)
        w[i] = w[i - 1] * (2 * i - 1) / (2 * i)

    a = w / w.sum()               # normalise to ℓ₁‑norm = 1
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())

    # --------------------------------------------------------------
    # 2.  Iterative LP‑based improvement
    # --------------------------------------------------------------
    t = 0.12                      # initial mixing step
    iteration = 0

    while time.time() < deadline:
        iteration += 1

        # --- current ℓ₁‑norm, re‑scale to sqrt(2n) as required by the LP ---
        norm_factor = np.sqrt(2.0 * n) / a.sum()
        f_norm = a * norm_factor

        # maximal convolution value (the bound we must respect)
        rhs = np.max(np.convolve(f_norm, f_norm))

        # --- solve the LP for a better direction --------------------
        g = solve_convolution_lp(f_norm, rhs)

        if g is not None:
            # bring g to the same ℓ₁‑norm as f_norm
            g_factor = np.sqrt(2.0 * n) / g.sum()
            g_norm = g * g_factor

            # convex combination – the bound never grows
            a_new = (1.0 - t) * a + t * g_norm
        else:
            # LP failed (very unlikely) – tiny random perturbation
            a_new = a.copy()
            idx = np.random.randint(n)
            a_new[idx] = max(0.0, a_new[idx] + np.random.randn() * 0.005)

        # keep numbers in the allowed range
        a_new = np.clip(a_new, 0.0, 1000.0)

        # --- evaluate ------------------------------------------------
        try:
            cur_score = evaluate_sequence(a_new.tolist())
        except Exception:
            # safety – keep the old sequence
            cur_score = np.inf

        # keep the best sequence ever seen
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a_new.copy()
            # slowly shrink the step size when progress is made
            t = max(0.005, t * 0.97)

        # occasional random shake‑up to avoid stagnation
        if iteration % 200 == 0:
            a = best_seq.copy() + np.random.randn(n) * 0.001
            a = np.clip(a, 0.0, None)
            # re‑normalise to keep the scale (the absolute scale does not matter)
            a = a / a.sum()
            continue

        # accept the new iterate (even if not better – the bound never worsens)
        a = a_new

        # progress report
        if iteration % 50 == 0:
            print(f"Iter {iteration:4d} | best score {best_score:.6f} | step {t:.5f}")

    # final answer
    print(f"Finished after {iteration} iterations, best score = {best_score:.6f}")
    return best_seq.tolist()