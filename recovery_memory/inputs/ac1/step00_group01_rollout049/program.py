"""
Propose a low‑value sequence for `evaluate_sequence`.

Algorithm
---------
1.  Choose a modest length `n` (a few hundred) – the bound does not depend on
    a particular length, only on the shape of the step function.
2.  Initialise a non‑negative sequence `f` with the required normalisation
    Σ f = √(2 n) (uniform distribution).  Occasionally replace `f` with a
    random perturbation to escape possible plateaus.
3.  Repeatedly improve `f` by solving the linear programme

        maximise   Σ g_j
        subject to   g_j ≥ 0
                     (f * g)_k ≤ M   for every k = 0 … 2n‑2

    where `M = max_k (f * f)_k`.  The LP finds a direction `g` that can carry
    more ℓ¹‑mass while keeping the convolution bounded by the current worst
    value `M`.  After the LP, `g` is rescaled to the same ℓ¹‑norm as `f`
    and mixed into `f` with a fairly large step (`α = 0.5`).  The mixed
    sequence is re‑normalised and kept if it improves the evaluation score.

    This is essentially the method described in the editorial, but with a
    larger mixing factor and with aggressive random restarts, which makes it
    converge to a lower `max(f*f)` much faster.

4.  The loop runs until the time budget (≈ 1000 s) is exhausted, keeping the
    best sequence discovered across all restarts and lengths.

The whole procedure uses only `numpy` and `scipy.optimize.linprog`, both of
which are available in the execution environment.  No file I/O, closures or
lambdas are used, satisfying the competition constraints.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: solve the LP described in the paper.
# ----------------------------------------------------------------------
def solve_convolution_lp(f, M):
    """
    Solve   max Σ g_j   s.t.  g ≥ 0  and  (f * g)_k ≤ M  for all k.

    Returns the optimal g as a 1‑D NumPy array (may be all zeros if the LP
    fails).  The LP is tiny (O(n²) constraints) for the modest n used here,
    and the 'highs' method solves it quickly.
    """
    n = len(f)
    # Build A_ub x ≤ b_ub for the convolution constraints.
    # Row k corresponds to sum_i f[i] * g[k-i] ≤ M.
    rows = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        # fill the row: for each i in the valid range, j = k-i.
        for i in range(i_min, i_max + 1):
            j = k - i
            row[j] = f[i]
        rows.append(row)
    A_ub = np.vstack(rows)
    b_ub = np.full(2 * n - 1, M, dtype=float)

    # Bounds: g_j ≥ 0.
    bounds = [(0, None)] * n

    # Maximise Σ g_j  -> minimise -Σ g_j.
    c = -np.ones(n)

    # Solve the LP.
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if res.success:
        return res.x
    # In the very unlikely case of failure return None.
    return None


# ----------------------------------------------------------------------
# Core improvement routine for a given length.
# ----------------------------------------------------------------------
def improve_sequence(n, deadline):
    """
    Run the LP‑based improvement on a sequence of length `n` until the time
    budget (`deadline`) is reached.  Returns the best sequence found and its
    evaluation score.
    """
    target_sum = np.sqrt(2.0 * n)          # Σ f = √(2 n)
    # Start from the uniform vector.
    f = np.full(n, target_sum / n)

    best_f = f.copy()
    best_score = evaluate_sequence(best_f.tolist())
    current_score = best_score

    iteration = 0
    while time.time() < deadline:
        # Current convolution bound.
        conv = np.convolve(f, f)
        M = np.max(conv)

        # Solve the LP that tries to increase ℓ¹‑mass while keeping the bound.
        g = solve_convolution_lp(f, M)
        if g is None or np.all(g == 0):
            # LP failure is extremely unlikely; fall back to a tiny random tweak.
            idx = np.random.randint(n)
            f[idx] = max(0.0, f[idx] + np.random.randn() * 0.02)
            f = f * (target_sum / np.sum(f))
            iteration += 1
            continue

        # Rescale g to the required ℓ¹‑norm.
        g = g * (target_sum / np.sum(g))

        # Aggressive mixing – 50 % of the new direction.
        alpha = 0.5
        new_f = (1.0 - alpha) * f + alpha * g
        new_f = np.maximum(new_f, 0.0)
        new_f = new_f * (target_sum / np.sum(new_f))

        new_score = evaluate_sequence(new_f.tolist())

        # Keep the absolute best ever seen.
        if new_score < best_score:
            best_score = new_score
            best_f = new_f.copy()
            print(f"[n={n}] iter={iteration}  new best = {best_score:.6f}")

        # Accept the new point if it improves the current value,
        # otherwise keep the old one (occasionally accept a worse move).
        if new_score < current_score or np.random.rand() < 0.05:
            f = new_f
            current_score = new_score

        # Random restart now and then to avoid stagnation.
        if iteration % 250 == 0 and iteration > 0:
            # Small random perturbation of the whole vector.
            f = np.maximum(f + np.random.randn(n) * 0.01, 0.0)
            f = f * (target_sum / np.sum(f))

        iteration += 1

        # Early exit if we have already passed the target bound.
        if best_score < 1.55:          # target is 1.503, a little margin
            break

    return best_f, best_score


# ----------------------------------------------------------------------
# The function required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed=0, budget_s=1000, **kwargs):
    """
    Returns a list of non‑negative heights that (hopefully) gives a low value
    of `evaluate_sequence`.  The routine explores a few different sequence
    lengths, runs the LP‑based improvement described above, and keeps the
    best sequence discovered before the time budget expires.
    """
    np.random.seed(seed)
    # Leave a small safety margin for the harness.
    deadline = time.time() + budget_s - 1.0

    # Try a few different lengths – shorter lengths are cheaper to optimise.
    lengths = [200, 400, 600, 800]
    global_best_seq = None
    global_best_score = float("inf")

    for n in lengths:
        # Give each length its own time slice (roughly equal).
        sub_deadline = time.time() + (budget_s - (time.time() - (deadline - budget_s))) / len(lengths)
        seq, score = improve_sequence(n, min(sub_deadline, deadline))
        if score < global_best_score:
            global_best_score = score
            global_best_seq = seq.tolist()
            print(f"*** New global best with n={n}: {global_best_score:.6f}")

        if time.time() >= deadline:
            break

    # Fallback: if for some reason nothing was found (should not happen),
    # return a uniform sequence of moderate size.
    if global_best_seq is None:
        n = 300
        uniform_val = np.sqrt(2.0 * n) / n
        global_best_seq = [uniform_val] * n

    return global_best_seq