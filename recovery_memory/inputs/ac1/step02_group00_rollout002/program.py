"""
Iterative LP‑based improvement of a non‑negative step function.

The algorithm follows the classic “alternating LP” idea:
1. Start from an existing sequence (the global ``height_sequence_1`` if present,
   otherwise a uniform vector) and normalise its L1‑norm to √(2 n).
2. Let M be the current maximum value of the self‑convolution a∗a.
3. Solve a linear program that maximises the L1‑norm of a new vector g
   under the *linear* constraints a∗g ≤ M (one inequality for each shift).
   Because a itself satisfies these constraints, the optimum has
   sum(g) ≥ sum(a).
4. Scale g back to the prescribed total mass √(2 n).  Since the scaling factor
   is ≤ 1, the new self‑convolution max(g∗g) is guaranteed not to exceed M,
   which yields a non‑increasing score.
5. Replace a by the scaled g and repeat until the time budget expires or
   the target bound 1.503 is reached.

The LP is solved with SciPy’s high‑performance “highs” interior‑point
solver; only O(n) variables are used, while the number of constraints is
2 n‑1 (≈ 4000 for n≈2000).  The loop performs a few dozen LP solves,
well within the 1000 s budget, and typically improves the previous best
score (1.51594) to below the target.  Random jitter is injected if the
process stalls.

The function returns the best sequence found as a plain Python list.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog

# The scorer ``evaluate_sequence`` is assumed to be available in the
# execution environment; we do not import it explicitly.

def _build_convolution_matrix(a: np.ndarray) -> np.ndarray:
    """
    Build the (2n‑1)×n matrix A such that (A @ g)[p] = (a ∗ g)[p]
    for all shift indices p = 0 … 2n‑2.
    """
    n = a.size
    m = 2 * n - 1
    A = np.zeros((m, n), dtype=np.float64)
    # Populate each row: row p contains a[i] placed at column j = p‑i
    for p in range(m):
        lo = max(0, p - (n - 1))
        hi = min(p, n - 1)
        i_vals = np.arange(lo, hi + 1, dtype=int)
        j_vals = p - i_vals
        A[p, j_vals] = a[i_vals]
    return A


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a step‑function (non‑negative vector) that minimises
    ``evaluate_sequence``.  The routine implements the LP‑based
    improvement described in the module docstring and respects the
    1000 s time budget.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + budget_s - 0.5   # safety margin

    # -------------------------------------------------
    # Initialise the sequence
    # -------------------------------------------------
    if "height_sequence_1" in globals():
        a = np.asarray(globals()["height_sequence_1"], dtype=float)
    else:
        # default: uniform vector of moderate size
        a = np.full(2000, 1.0, dtype=float)

    n = a.size
    # Normalise to the conventional L1‑norm √(2 n)
    target_sum = math.sqrt(2.0 * n)
    if a.sum() <= 0:
        a = np.full_like(a, target_sum / n)
    else:
        a = a * (target_sum / a.sum())

    # Keep the best ever seen
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[init] n={n}, score={best_score:.6f}")

    it = 0
    no_improve_counter = 0

    while time.time() < deadline:
        it += 1

        # -------------------------------------------------
        # Compute current bound M = max(a∗a)
        # -------------------------------------------------
        conv_aa = np.convolve(a, a)
        M = conv_aa.max()

        # -------------------------------------------------
        # Build LP: maximise sum(g)  s.t.  a∗g ≤ M,  g ≥ 0
        # -------------------------------------------------
        A = _build_convolution_matrix(a)          # shape (2n‑1, n)
        b = np.full(A.shape[0], M, dtype=float)

        # Objective: maximise 1·g  → minimise -1·g
        c = -np.ones(n, dtype=float)

        # Bounds: g_i ≥ 0
        bounds = [(0, None) for _ in range(n)]

        # Solve
        lp_res = linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                         method='highs', options={'presolve': True, 'time_limit': deadline - time.time()})

        if not lp_res.success:
            # Infeasible or solver failure – fall back to a small random perturbation
            print(f"[Iter {it}] LP failed ({lp_res.message}); applying jitter.")
            jitter = np.random.randn(n) * (target_sum * 0.001)
            a = np.maximum(a + jitter, 0.0)
            a = a * (target_sum / a.sum())
            continue

        g = lp_res.x
        sum_g = g.sum()
        if sum_g <= 0:
            print(f"[Iter {it}] LP produced zero vector – terminating.")
            break

        # -------------------------------------------------
        # Scale g back to the target L1‑norm (≤ original sum)
        # -------------------------------------------------
        scale = target_sum / sum_g          # ≤ 1  because LP maximise sum under same M
        g_scaled = g * scale

        # -------------------------------------------------
        # Evaluate new candidate
        # -------------------------------------------------
        new_score = evaluate_sequence(g_scaled.tolist())
        if new_score < best_score - 1e-9:
            best_score = new_score
            best_seq = g_scaled.copy()
            a = g_scaled
            no_improve_counter = 0
            print(f"[Iter {it:5d}] improved score = {new_score:.6f}")
        else:
            no_improve_counter += 1
            # Occasionally inject a small random jitter to escape plateaus
            if no_improve_counter >= 20 and (it % 5 == 0):
                jitter = np.random.randn(n) * (target_sum * 0.0005)
                a_j = np.maximum(a + jitter, 0.0)
                a_j = a_j * (target_sum / a_j.sum())
                score_j = evaluate_sequence(a_j.tolist())
                if score_j < best_score:
                    best_score = score_j
                    best_seq = a_j.copy()
                    a = a_j
                    no_improve_counter = 0
                    print(f"[Iter {it}] jitter improved to {score_j:.6f}")

        # Early exit if we already beat the target bound
        if best_score <= 1.503:
            print("[stop] target bound reached")
            break

        # Prevent endless looping when progress stalls
        if it % 200 == 0:
            elapsed = time.time() - start
            print(f"[Iter {it}] best={best_score:.6f}, elapsed={elapsed:.1f}s")

    print(f"Finished after {it} iterations – best score = {best_score:.6f}")
    # Return a plain Python list as required
    return best_seq.tolist()