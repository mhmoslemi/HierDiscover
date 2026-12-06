"""
Propose a sequence minimising the evaluation function.

Algorithm
---------
1.  Choose a few problem sizes `n` (the length of the step function).
2.  For each size perform several *gradient* restarts:
    * Randomly initialise a non‑negative vector `a` and renormalise it so
      that Σa = √(2·n) (the objective is scale‑invariant).
    * Run a simple projected sub‑gradient descent on the non‑smooth
      objective `max(conv(a,a))`.  The sub‑gradient is the sum of the
      gradients of the active (maximal) convolution entries.
    * Keep the best vector found.
3.  Refine the best vector of each size with a *linear‑programming* step
    inspired by the literature:
    * For the current `a` compute `M = max(conv(a,a))`.
    * Solve the LP
          maximise    Σ b_j
          subject to  conv(a,b) ≤ M   (elementwise)
                     b_j ≥ 0
      The convolution constraints are linear in `b`; they are encoded
      by a sparse Toeplitz matrix built from `a`.
    * Scale the LP solution `b` to the required ℓ¹‑norm and mix it with
      `a` (convex combination).  Accept the mixture if it improves the
      score; otherwise reduce the mixing factor.
    * Repeat a few LP iterations.
4.  Keep the globally best sequence across all sizes and restarts.
5.  If nothing was found, fall back to a uniform distribution.

The code respects a 1000 s wall‑time budget, prints progress, and
contains only top‑level helper functions (no closures).  It uses NumPy,
SciPy (linprog with the HiGHS solver) and the provided `evaluate_sequence`
function.
"""

import math
import time
from typing import List

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp


def _max_convolution_subgradient(a: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Sub‑gradient of max_k (a * a)_k with respect to a.
    Returns the gradient vector and the current maximal convolution value.
    """
    n = a.size
    conv = np.convolve(a, a)
    max_val = conv.max()
    # active shifts (within tolerance)
    tol = max_val * 1e-12 + 1e-15
    active = np.where(conv >= max_val - tol)[0]

    grad = np.zeros_like(a)
    for k in active:
        lo = max(0, k - (n - 1))
        hi = min(k, n - 1)
        i_vals = np.arange(lo, hi + 1, dtype=int)
        j_vals = k - i_vals
        # derivative of a_i * a_j appears twice (i!=j) and once if i=j
        grad[i_vals] += 2.0 * a[j_vals]
    return grad, max_val


def _build_conv_matrix_sparse(a: np.ndarray) -> sp.csr_matrix:
    """
    Build the sparse matrix representing the linear map b ↦ conv(a, b).
    Shape: (2·n-1, n).  Each diagonal -j (j≥0) is filled with a[j].
    """
    n = a.size
    # each diagonal has length n and constant value a[j]
    diags = [np.full(n, a[j], dtype=float) for j in range(n)]
    offsets = -np.arange(n)  # negative offsets because rows = cols + offset
    return sp.diags(diags, offsets, shape=(2 * n - 1, n), format="csr")


def _solve_lp_for_g(a: np.ndarray, M: float, target_sum: float) -> np.ndarray:
    """
    Solve the linear program:
        maximise Σ b_j
        subject to conv(a, b) ≤ M (elementwise)
                   b ≥ 0
    Returns the optimal b scaled to have ℓ¹‑norm = target_sum.
    If the LP fails, the input vector a is returned unchanged.
    """
    n = a.size
    # sparse constraint matrix
    A = _build_conv_matrix_sparse(a)
    # right‑hand side (add a tiny epsilon for numerical safety)
    b_ub = np.full(2 * n - 1, M + 1e-12, dtype=float)

    c = -np.ones(n)                     # minimise -Σb  → maximise Σb
    bounds = [(0.0, None)] * n

    # HiGHS (default) handles sparse matrices efficiently
    res = opt.linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return a.copy()

    b_opt = res.x
    sum_b = b_opt.sum()
    if sum_b <= 0.0:
        return a.copy()

    # rescale to the required ℓ¹‑norm (the objective is scale invariant)
    return b_opt * (target_sum / sum_b)


def _gradient_descent(
    a: np.ndarray,
    target_sum: float,
    rng: np.random.Generator,
    deadline: float,
    max_iters: int = 3000,
) -> tuple[np.ndarray, float]:
    """
    Simple projected sub‑gradient descent on max(conv(a,a)).
    Returns the best vector seen and its score.
    """
    best_a = a.copy()
    best_score = evaluate_sequence(a.tolist())
    cur_score = best_score

    eta0 = 0.5  # initial step size

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        grad, _ = _max_convolution_subgradient(a)
        eta = eta0 / math.sqrt(it)  # diminishing step size
        a_new = a - eta * grad
        a_new = np.maximum(0.0, a_new)
        s = a_new.sum()
        if s < 1e-12:                         # avoid collapse to zero
            a_new = np.full_like(a_new, target_sum / a_new.size)
        else:
            a_new *= (target_sum / s)          # project onto the simplex

        cur_score = evaluate_sequence(a_new.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_a = a_new.copy()

        a = a_new

    return best_a, best_score


def _lp_refinement(
    a: np.ndarray,
    target_sum: float,
    rng: np.random.Generator,
    deadline: float,
    max_iters: int = 12,
) -> tuple[np.ndarray, float]:
    """
    Repeatedly apply the LP‑based improvement described in the
    problem statement.  Returns the best vector encountered.
    """
    best_a = a.copy()
    best_score = evaluate_sequence(a.tolist())
    cur_score = best_score

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        # current maximal convolution value
        conv = np.convolve(a, a)
        M = conv.max()

        # solve the LP to obtain a better direction
        g = _solve_lp_for_g(a, M, target_sum)

        # stop if LP yields essentially the same vector
        if np.linalg.norm(g - a) < 1e-10:
            break

        # try a convex combination (line‑search on mixing factor)
        t = 0.5
        improved = False
        while t > 1e-4:
            a_candidate = (1.0 - t) * a + t * g
            # the ℓ¹‑norm is already target_sum (convex combo of two vectors
            # with the same norm), so no re‑normalisation is required.
            cand_score = evaluate_sequence(a_candidate.tolist())
            if cand_score < cur_score - 1e-12:
                a = a_candidate
                cur_score = cand_score
                improved = True
                if cand_score < best_score:
                    best_score = cand_score
                    best_a = a_candidate.copy()
                break
            t *= 0.5

        if not improved:
            # if no improvement, inject a small jitter and continue
            jitter = rng.normal(scale=0.01, size=a.size)
            a = np.maximum(0.0, a + jitter)
            s = a.sum()
            a *= (target_sum / max(s, 1e-12))
            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score:
                best_score = cur_score
                best_a = a.copy()

    return best_a, best_score


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step function that minimises ``evaluate_sequence``.
    The routine respects a 1000 s wall‑time budget and returns the best
    sequence found as a plain Python list.
    """
    rng = np.random.default_rng(seed)
    start = time.time()
    deadline = start + budget_s - 0.5  # safety margin

    # ------------------------------------------------------------------
    # Problem sizes to explore (more points give a richer search space).
    # ------------------------------------------------------------------
    n_candidates = [1024, 2048, 3000, 4096]

    # historic construction, if available
    if "height_sequence_1" in globals():
        hs = np.asarray(globals()["height_sequence_1"], dtype=float)
        n_candidates.append(hs.size)

    n_candidates = sorted(set(n_candidates))

    best_seq = None
    best_score = float("inf")
    target_goal = 1.503  # stop early if we ever reach this bound

    for n in n_candidates:
        if time.time() >= deadline:
            break

        target_sum = math.sqrt(2.0 * n)
        print(f"\n=== Searching with length n = {n} (target sum = {target_sum:.3f}) ===")

        # --------------------------------------------------------------
        # Gradient‑descent phase (multiple random restarts)
        # --------------------------------------------------------------
        max_restarts = 5
        for restart in range(max_restarts):
            if time.time() >= deadline:
                break

            # initialise either from historic data (if size matches) or randomly
            if restart == 0 and "height_sequence_1" in globals() and hs.size == n:
                a0 = hs.copy()
                a0 = np.maximum(0.0, a0)
                a0_sum = a0.sum()
                if a0_sum > 0:
                    a0 *= (target_sum / a0_sum)
                else:
                    a0 = rng.exponential(scale=1.0, size=n)
                    a0 *= (target_sum / a0.sum())
            else:
                a0 = rng.exponential(scale=1.0, size=n)
                a0 *= (target_sum / a0.sum())

            # run projected sub‑gradient descent
            a_opt, score_opt = _gradient_descent(a0, target_sum, rng, deadline)

            if score_opt < best_score:
                best_score = score_opt
                best_seq = a_opt.copy()
                print(f"[n={n} restart={restart}] gradient best = {score_opt:.6f}")

            if best_score <= target_goal:
                print("[stop] target bound reached during gradient phase")
                return best_seq.tolist()

        # --------------------------------------------------------------
        # LP refinement phase (only if we obtained a candidate of this size)
        # --------------------------------------------------------------
        if best_seq is not None and best_seq.size == n:
            a_ref, score_ref = _lp_refinement(best_seq.copy(), target_sum, rng, deadline)
            if score_ref < best_score:
                best_score = score_ref
                best_seq = a_ref.copy()
                print(f"[n={n}] LP refinement best = {score_ref:.6f}")

            if best_score <= target_goal:
                print("[stop] target bound reached after LP refinement")
                return best_seq.tolist()

    # ------------------------------------------------------------------
    # Fallback: return a uniform sequence if nothing better was found.
    # ------------------------------------------------------------------
    if best_seq is None:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        best_seq = np.full(n, target_sum / n)

    print(f"\nSearch finished – best score = {best_score:.6f}")
    return best_seq.tolist()