"""
Propose a sequence of non‑negative heights that (hopefully) beats the
uniform bound 2.0 for

    2 * n * max(conv(a,a)) / (sum(a)**2)

The algorithm is an accelerated Frank‑Wolfe / conditional‑gradient
method:

1. Keep the sequence `a` normalised so that  Σa = sqrt(2·n).  With this
   normalisation the evaluation value is exactly the maximal
   convolution entry `M = max(conv(a,a))`.

2. Given the current `a` and its maximal convolution `M`,
   solve the linear programme

        maximise   Σ b
        subject to conv(a,b) ≤ M      (2·n‑1 linear constraints)
                    b ≥ 0

   The LP finds a direction `b` that can increase the total mass
   while keeping all convolution entries bounded by the current
   maximum `M`.

3. Rescale `b` to the same ℓ₁‑norm as `a` ( √(2·n) ) and form a
   convex combination

        aₜ = (1‑t)·a + t·b   ,   t ∈ (0,1].

   Because `conv(a,b) ≤ M`, the function
   `M(t)=max(conv(aₜ,aₜ))` is decreasing for small `t`.  We perform a
   tiny line‑search (t = 1, ½, ¼, …) and keep the largest `t` that
   actually lowers the maximal convolution.

4. Whenever the LP fails or no improvement is possible we apply a
   small random perturbation to escape possible stagnation.

5. The whole process is repeated until the time budget is exhausted.
   The best sequence seen so far is returned.

The routine works for moderate lengths (n≈200–300) – the LP has only
`n` variables and about `3·n` constraints, which fits comfortably into
the allotted time.  Larger `n` can be tried by changing the constant
`INIT_LEN`, but the default is safe for the 1000 s budget.
"""

import time
import numpy as np
from scipy.optimize import linprog

# --------------------------------------------------------------
# Helper: solve the LP  max Σ b  s.t. conv(a,b) ≤ M , b ≥ 0 .
# --------------------------------------------------------------
def solve_convolution_lp(a, M):
    """Return a feasible b (numpy array) or None.
    a must be a 1‑D numpy array with positive entries.
    """
    n = a.shape[0]

    # Build A_ub * b ≤ b_ub  (conv constraints + -I for non‑negativity)
    rows = 2 * n - 1 + n                # conv rows + non‑neg rows
    A = np.zeros((rows, n), dtype=float)

    # convolution constraints: (a * b)[k] ≤ M
    # (a * b)[k] = Σ_i a[i] * b[k-i] , where indices out of range are ignored.
    for k in range(2 * n - 1):
        # i runs over indices where both i and k-i are valid
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        i_vals = np.arange(lo, hi + 1)
        j_vals = k - i_vals                      # b‑indices
        A[k, j_vals] = a[i_vals]                 # coefficient a[i]

    # non‑negativity constraints: -b ≤ 0
    A[2 * n - 1:, np.arange(n)] = -1.0

    # right‑hand side
    b_ub = np.concatenate([np.full(2 * n - 1, M), np.zeros(n)])

    # maximise Σ b  → minimise -Σ b
    c = -np.ones(n, dtype=float)

    # solve with HiGHS (fast and supports dense matrices)
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=(0, None), method='highs')
    if res.success:
        return res.x
    return None


# --------------------------------------------------------------
# Main entry point required by the evaluation harness
# --------------------------------------------------------------
def propose_candidate(seed: int = 123, budget_s: int = 1000, **kwargs):
    """
    Return a list of non‑negative floats – a step‑function height sequence.
    The routine runs for at most `budget_s` seconds and uses a
    Frank‑Wolfe style conditional‑gradient method with line‑search.
    """
    import random

    np.random.seed(seed)
    random.seed(seed)

    # ----------------------------------------------------------
    # 1. Choose the length of the sequence.
    #    Use the length of the provided construction if it exists,
    #    otherwise fall back to a modest size that keeps the LP cheap.
    # ----------------------------------------------------------
    if 'height_sequence_1' in globals():
        base = np.array(height_sequence_1, dtype=float)
        INIT_LEN = max(100, min(300, base.size))   # keep it reasonable
        a = base[:INIT_LEN].copy()
    else:
        INIT_LEN = 200
        a = np.random.rand(INIT_INIT_LEN)

    n = a.size
    target_sum = np.sqrt(2.0 * n)

    # ----------------------------------------------------------
    # 2. Normalise the initial vector so that Σa = sqrt(2·n)
    # ----------------------------------------------------------
    a = np.maximum(a, 0.0)                     # safety
    a = a * (target_sum / a.sum())

    # keep best ever seen
    best_seq = a.copy()
    best_score = float('inf')
    # evaluate via the provided function (adds clipping etc.)
    try:
        best_score = evaluate_sequence(best_seq.tolist())
    except Exception:
        best_score = float('inf')

    # ----------------------------------------------------------
    # 3. Main optimisation loop
    # ----------------------------------------------------------
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # a few seconds margin
    iteration = 0
    stagnation_counter = 0

    while time.time() < deadline:
        iteration += 1
        # current maximal convolution (the value we actually want to shrink)
        conv_full = np.convolve(a, a)
        M_cur = conv_full.max()

        # ------------------------------------------------------
        # Solve LP to obtain a promising direction `b`
        # ------------------------------------------------------
        b = solve_convolution_lp(a, M_cur)

        if b is None:
            # LP failed – fall back to a tiny random perturbation
            idx = np.random.randint(n)
            a[idx] = max(0.0, a[idx] + np.random.randn() * 1e-2 * a[idx])
            # re‑normalise to keep the ℓ₁‑norm fixed
            a = a * (target_sum / a.sum())
            continue

        # Normalise `b` to the same ℓ₁‑norm as `a`
        sum_b = b.sum()
        if sum_b <= 0:
            # numerically degenerate, skip this direction
            continue
        b = b * (target_sum / sum_b)

        # ------------------------------------------------------
        # Line search: find the largest step size t that actually lowers M
        # ------------------------------------------------------
        improved = False
        for t in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            cand = (1.0 - t) * a + t * b
            # small renormalisation to fight round‑off drift
            cand = cand * (target_sum / cand.sum())
            M_cand = np.convolve(cand, cand).max()
            if M_cand < M_cur - 1e-12:
                a = cand
                M_cur = M_cand
                improved = True
                break

        if not improved:
            # No progress – a tiny random nudge may help later
            idx = np.random.randint(n)
            a[idx] = max(0.0, a[idx] + np.random.randn() * 5e-3 * a[idx])
            a = a * (target_sum / a.sum())
            stagnation_counter += 1
        else:
            stagnation_counter = 0

        # ------------------------------------------------------
        # Evaluate the candidate (using the official scorer)
        # ------------------------------------------------------
        try:
            cur_score = evaluate_sequence(a.tolist())
        except Exception:
            cur_score = float('inf')

        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[{iteration:05d}] New best: {best_score:.6f}")

        # ------------------------------------------------------
        # If we have been stuck for a while, restart from a fresh random point
        # ------------------------------------------------------
        if stagnation_counter >= 40:
            a = np.random.rand(n)
            a = a * (target_sum / a.sum())
            stagnation_counter = 0
            print(f"[{iteration:05d}] Restarted after stagnation.")

    print(f"Finished – best score {best_score:.6f} after {iteration} iterations.")
    return best_seq.tolist()