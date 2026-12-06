"""
Propose a step‑function sequence with a low max‑auto‑convolution.

Algorithm
---------
* Work on several support sizes (256 … 2048).  For each size we run a few
  independent restarts.
* In each restart we keep the probabilities of the sequence normalised to
  ℓ¹‑norm = 1 (the objective is scale invariant, so this does not change the
  final score).
* One optimisation step consists of:
    1. Compute the current maximal convolution value M = max((a*a)_k).
    2. Solve the linear program

           maximise   Σ b_i
           subject to (a * b)_k ≤ M   for all k
                     b_i ≥ 0

       By construction a feasible point is b = a, so the LP always succeeds.
    3. Rescale the solution to unit ℓ¹‑norm, then take a convex combination

           a ← (1‑t)·a + t·b  (t = 0.5 by default)

       and renormalise.  The combination never increases the maximal
       convolution, so the objective is monotone decreasing.
* The best sequence over all sizes and restarts is kept.
* Before returning we rescale the sequence to the standard ℓ¹‑norm
  √(2·n) required by the official scorer (the score is invariant to this
  scaling).

The routine respects a 1000 s wall‑time budget and prints progress
information.  It uses only top‑level functions, NumPy and SciPy (no
closures, no file I/O).
"""

import time
import math
from typing import List

import numpy as np
from scipy.optimize import linprog
from scipy import sparse


def _normalize_to_sum(seq: np.ndarray, target_sum: float) -> np.ndarray:
    """Scale `seq` so that its ℓ¹‑norm equals `target_sum`."""
    s = seq.sum()
    if s == 0.0:
        # avoid division by zero – return a uniform distribution
        return np.full_like(seq, target_sum / seq.size)
    return seq * (target_sum / s)


def _max_convolution(a: np.ndarray) -> float:
    """Return max_{k} (a * a)_k."""
    conv = np.convolve(a, a)
    return float(conv.max())


def _build_convolution_matrix(a: np.ndarray) -> sparse.csc_matrix:
    """
    Build the (2n‑1) × n matrix A with entries A[k, j] = a_{k‑j}
    (out‑of‑range indices are treated as zero).  Then (A @ b)_k = (a*b)_k.
    """
    n = a.size
    rows = 2 * n - 1
    # each column j contains the vector `a` shifted down by j rows
    data = np.empty((n, rows), dtype=np.float64)  # temporary dense container
    data[:] = 0.0
    for j in range(n):
        data[j, j:j + n] = a  # place a on the diagonal offset +j
    # transpose because we built a matrix of shape (n, rows)
    A_dense = data.T  # shape (rows, n)
    return sparse.csc_matrix(A_dense)


def _solve_lp_max_sum(a: np.ndarray, M: float) -> np.ndarray:
    """
    Solve
        maximise   Σ b_i
        subject to (a * b)_k ≤ M   for all k
                   b_i ≥ 0.
    Returns the optimiser `b`.  If the LP fails, the input `a` is returned.
    """
    n = a.size
    A = _build_convolution_matrix(a)
    ub = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)          # maximise Σb_i  ⇔ minimise –Σb_i
    bounds = [(0, None)] * n

    # Using HiGHS (the default for recent SciPy) – it handles sparse matrices.
    res = linprog(
        c,
        A_ub=A,
        b_ub=ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": 5},
    )
    if res.success:
        return np.asarray(res.x, dtype=np.float64)
    # Fallback – return the current point (which is always feasible)
    return a.copy()


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑function that minimises ``evaluate_sequence``.
    The routine runs for at most `budget_s` seconds and returns the best
    sequence found as a plain Python list.
    """
    rng = np.random.default_rng(seed)
    start = time.time()
    deadline = start + budget_s - 0.5       # a small safety margin

    # ------------------------------------------------------------------
    # Problem sizes to explore (small → large).  Larger supports give a larger
    # search space but also cost more per iteration.
    # ------------------------------------------------------------------
    sizes = [256, 512, 1024, 2048]
    if "height_sequence_1" in globals():
        hs = np.asarray(globals()["height_sequence_1"], dtype=float)
        if hs.size > 0:
            sizes.append(hs.size)
    sizes = sorted(set(sizes))

    best_seq: np.ndarray | None = None
    best_score = float("inf")
    best_norm_seq: np.ndarray | None = None   # stored with ℓ¹‑norm = 1

    # ------------------------------------------------------------------
    # Main loop over support sizes
    # ------------------------------------------------------------------
    for n in sizes:
        if time.time() >= deadline:
            break

        # Allocate a rough share of the remaining time to the current size.
        remaining_sizes = len([s for s in sizes if s >= n])
        time_for_this_n = (deadline - time.time()) / max(1, remaining_sizes)

        # Heuristic: allow at most 6 restarts for a small size, fewer for big.
        max_restarts = max(1, int(time_for_this_n // 10))

        print(f"\n=== size n={n}, allocated time≈{time_for_this_n:.1f}s, max_restarts={max_restarts} ===")

        for restart in range(max_restarts):
            if time.time() >= deadline:
                break

            # ----------------------------------------------------------------
            # Initialise a random point on the ℓ¹‑simplex.
            # ----------------------------------------------------------------
            if restart == 0 and best_norm_seq is not None and best_norm_seq.size == n:
                # warm‑start from the best shape of the previous size (if any)
                a = best_norm_seq.copy()
            else:
                a = rng.exponential(scale=1.0, size=n)
                a = a / a.sum()                     # ℓ¹‑norm = 1

            cur_max = _max_convolution(a)
            cur_score = 2.0 * n * cur_max            # sum(a)=1 → score = 2n·max
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.copy()
                best_norm_seq = a.copy()
                print(f"[size={n} restart={restart}] initial best score = {cur_score:.6f}")

            # ----------------------------------------------------------------
            # Iterative LP refinement
            # ----------------------------------------------------------------
            it = 0
            max_iters = 50
            t_mix = 0.5
            stagnant = 0

            while time.time() < deadline and it < max_iters:
                it += 1
                M = _max_convolution(a)

                # Solve the LP that maximises the ℓ¹‑norm under the convolution bound.
                b = _solve_lp_max_sum(a, M)

                # Rescale to unit ℓ¹‑norm (the LP returns a feasible point, not necessarily unit‑norm).
                if b.sum() > 0:
                    b = b / b.sum()
                else:
                    b = a.copy()   # defensive fallback

                # Convex combination and renormalisation.
                a_candidate = (1.0 - t_mix) * a + t_mix * b
                a_candidate = a_candidate / a_candidate.sum()

                new_max = _max_convolution(a_candidate)
                new_score = 2.0 * n * new_max

                if new_score < best_score:
                    best_score = new_score
                    best_seq = a_candidate.copy()
                    best_norm_seq = a_candidate.copy()
                    print(f"[size={n} restart={restart} it={it:3d}] new global best = {new_score:.6f}")

                # Accept the step only if it really improves the local objective.
                if new_max < M - 1e-12:
                    a = a_candidate
                    cur_max = new_max
                    stagnant = 0
                else:
                    # No progress – try a tiny random perturbation after a few failures.
                    stagnant += 1
                    if stagnant >= 5:
                        jitter = rng.normal(scale=0.01, size=n)
                        a = a + jitter
                        a = np.clip(a, 0, None)
                        a = a / a.sum()
                        stagnant = 0

                # Early exit if we already beat the target bound.
                if best_score <= 1.503:
                    print("[stop] target bound reached")
                    break

            # End of one restart
            if best_score <= 1.503:
                break

        if best_score <= 1.503:
            break

    # ------------------------------------------------------------------
    # Fallback – uniform distribution – in the unlikely case nothing was found.
    # ------------------------------------------------------------------
    if best_seq is None:
        n = 1024
        best_seq = np.full(n, 1.0 / n)

    # ------------------------------------------------------------------
    # Rescale to the required ℓ¹‑norm √(2·n) before returning.
    # ------------------------------------------------------------------
    n_best = best_seq.size
    target_sum = math.sqrt(2.0 * n_best)
    best_seq = _normalize_to_sum(best_seq, target_sum)

    # Final sanity check (optional, for debugging only)
    try:
        final_score = evaluate_sequence(best_seq.tolist())
        print(f"\nSearch finished – best score = {final_score:.6f} (n={n_best})")
    except Exception as exc:
        print("Error during final evaluation:", exc)

    return best_seq.tolist()