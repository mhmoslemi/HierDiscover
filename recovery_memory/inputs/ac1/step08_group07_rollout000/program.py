"""
Iterative linear programming + hill‑climbing search for minimizing the
maximal coefficient of the self‑convolution of a non‑negative step
function.

The algorithm works as follows:

1. Initialise a vector `a` (length n) from a warm‑start if it exists,
   otherwise from a random sparse equal‑weight support (≈450 non‑zeros).
   The ℓ¹‑norm is forced to √(2n) so that the evaluation function equals
   the maximal entry of the self‑convolution.

2. Repeatedly:
   * Compute `M = max(a*a)`.
   * Solve a linear programme:
         maximise   Σ b_j
         subject to (a * b)[k] ≤ M   for all k
                   b_j ≥ 0
     The convolution matrix of `a` provides the linear inequalities.
   * Normalise the LP solution `b` to the required ℓ¹‑norm and form a
     convex combination `a←(1‑t)a + t·b` with several trial step sizes
     `t`.  Keep the combination that yields the smallest new `M`.
   * If no improvement occurs for many iterations, restart from a fresh
     random sparse vector.

3. When the time budget is almost exhausted, a cheap deterministic
   hill‑climber performs tiny mass transfers between coordinates to
   polish the best vector found.

The whole search runs for at most ``budget_s`` seconds (default 1000 s)
and returns the best sequence (as a plain Python list) before the
deadline.  All intermediate results are printed for progress monitoring.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Convolution utilities
# ----------------------------------------------------------------------


def linear_convolution(a: np.ndarray) -> np.ndarray:
    """Full linear convolution a*a via FFT, length 2·len(a)‑1."""
    n = a.shape[0]
    m = 2 * n                     # zero‑pad length to avoid wrap‑around
    fa = np.fft.rfft(a, n=m)
    conv = np.fft.irfft(fa * fa, n=m)
    return conv[: 2 * n - 1]


def max_self_conv(seq: np.ndarray) -> float:
    """Maximum entry of the self‑convolution of ``seq``."""
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Random sparse candidate generator
# ----------------------------------------------------------------------


def random_sparse_candidate(
    n: int, target_sum: float, m: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Produce a length‑``n`` vector with exactly ``m`` equal non‑zero entries,
    each equal to ``target_sum / m`` and placed on a random support.
    """
    idx = rng.choice(n, size=m, replace=False)
    w = target_sum / m
    cand = np.zeros(n, dtype=float)
    cand[idx] = w
    return cand


# ----------------------------------------------------------------------
# Build convolution matrix (Toeplitz) for a given vector
# ----------------------------------------------------------------------


def build_conv_matrix(f: np.ndarray) -> sparse.csr_matrix:
    """
    Build the (2n‑1) × n matrix A such that (A @ b) = (f * b) (full linear convolution).
    Row k, column j contains f_{k‑j} if 0 ≤ k‑j < n, otherwise 0.
    Implemented as a sum of diagonals, which is efficient for sparse ``f``.
    """
    n = f.shape[0]
    diags = []
    data = []
    # Only non‑zero entries of f generate a diagonal
    for offset, fi in enumerate(f):
        if fi == 0.0:
            continue
        # Diagonal of length n‑offset, constant value fi
        diags.append(offset)
        data.append(np.full(n - offset, fi, dtype=float))
    A = sparse.diags(data, diags, shape=(2 * n - 1, n), format="csr")
    return A


# ----------------------------------------------------------------------
# Linear‑programming step: given current vector f and its max convolution M,
# compute a new vector b that maximises its ℓ¹‑norm under the same bound.
# ----------------------------------------------------------------------


def lp_step(
    f: np.ndarray, M: float, target_sum: float, rng: np.random.Generator
) -> np.ndarray:
    """
    Solve the LP described in the docstring and return the normalised solution b.
    If the LP fails or is unbounded, the original vector ``f`` is returned.
    """
    n = f.shape[0]
    A = build_conv_matrix(f)                     # (2n‑1) × n sparse matrix
    b_ub = np.full(2 * n - 1, M, dtype=float)   # upper bound for each convolution entry
    # maximise Σ b_j  ⇔ minimise −Σ b_j
    c = -np.ones(n, dtype=float)

    # solve with HiGHS (fast and supports sparse A)
    res = linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=[(0, None)] * n,
        method="highs",
        options={"presolve": True, "time_limit": 30},
    )
    if not res.success:
        return f.copy()
    b = res.x
    s = b.sum()
    if s <= 0.0:
        return f.copy()
    # Normalise to the exact ℓ¹‑norm required by the evaluation function
    b = b * (target_sum / s)
    return b


# ----------------------------------------------------------------------
# Simple deterministic hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------


def hill_climb(
    seq: np.ndarray, target_sum: float, deadline: float, rng: np.random.Generator
) -> np.ndarray:
    """
    Perform a cheap hill‑climber that transfers a tiny amount of mass
    from a random non‑zero coordinate to another coordinate.
    Only moves that strictly decrease the max‑convolution are kept.
    """
    n = seq.shape[0]
    eps = 0.001 * target_sum / n  # small transfer amount
    best = seq.copy()
    best_val = max_self_conv(best)

    while time.time() < deadline:
        i, j = rng.integers(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = cand * (target_sum / cand.sum())
        val = max_self_conv(cand)
        if val < best_val - 1e-12:
            best_val = val
            best = cand
            print(f"[HC] improved max={best_val:.8f}")
    return best


# ----------------------------------------------------------------------
# Main search routine required by the evaluation harness
# ----------------------------------------------------------------------


def propose_candidate(
    seed: int = 42, budget_s: float = 1000.0, **kwargs
) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimizes
    ``evaluate_sequence`` (equivalently, the maximal self‑convolution
    coefficient after normalising the ℓ¹‑norm to √(2 n)).
    The function respects the time budget ``budget_s`` and returns the
    best sequence found as a plain Python list.
    """
    # ------------------------------------------------------------------
    # Reproducibility and random generators
    # ------------------------------------------------------------------
    random.seed(seed)
    rng = np.random.default_rng(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.15  # safety margin

    # ------------------------------------------------------------------
    # Determine problem size (use warm‑start if available)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = prev.size
        f = prev.copy()
        target_sum = math.sqrt(2.0 * n)
        # re‑normalise exactly (protect against rounding drift)
        if abs(f.sum() - target_sum) > 1e-12:
            f *= target_sum / f.sum()
    else:
        # default size used in earlier experiments
        n = 3000
        target_sum = math.sqrt(2.0 * n)
        # start from a random sparse vector (≈450 non‑zeros)
        f = random_sparse_candidate(n, target_sum, m=rng.integers(430, 471), rng=rng)

    best_seq = f.copy()
    best_val = max_self_conv(best_seq)
    print(f"[INIT] n={n}, initial max={best_val:.8f}")

    iteration = 0
    no_improve_counter = 0
    max_no_improve_before_restart = 200

    # ------------------------------------------------------------------
    # Main iterative LP / convex‑combination loop
    # ------------------------------------------------------------------
    while time.time() < deadline - 5.0:  # reserve a few seconds for final polishing
        iteration += 1
        M_cur = max_self_conv(f)

        # ------------------------------------------------------------------
        # Linear‑programming update
        # ------------------------------------------------------------------
        b = lp_step(f, M_cur, target_sum, rng)

        # Normalise b (already done inside lp_step)
        # ------------------------------------------------------------------
        # Try several convex‑combination step sizes and keep the best improvement
        # ------------------------------------------------------------------
        improved = False
        for t in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02):
            cand = (1.0 - t) * f + t * b
            cand = np.maximum(cand, 0.0)
            cand = cand * (target_sum / cand.sum())
            M_new = max_self_conv(cand)
            if M_new < best_val - 1e-12:
                best_val = M_new
                best_seq = cand.copy()
                print(f"[LP] iter={iteration} t={t:.2f} new best max={best_val:.8f}")
            if M_new < M_cur - 1e-12:
                f = cand
                improved = True
                break  # accept first improving step size

        if improved:
            no_improve_counter = 0
            continue

        # ------------------------------------------------------------------
        # No improvement: try a tiny hill‑climb move as a fallback
        # ------------------------------------------------------------------
        i, j = rng.integers(0, n, size=2)
        eps = 0.001 * target_sum / n
        if i != j and f[i] >= eps:
            cand = f.copy()
            cand[i] -= eps
            cand[j] += eps
            cand = np.maximum(cand, 0.0)
            cand = cand * (target_sum / cand.sum())
            M_new = max_self_conv(cand)
            if M_new < M_cur - 1e-12:
                f = cand
                improved = True
                no_improve_counter = 0
                continue

        # ------------------------------------------------------------------
        # Still no progress: count stagnation
        # ------------------------------------------------------------------
        no_improve_counter += 1
        if no_improve_counter >= max_no_improve_before_restart:
            # Random restart to escape possible local minima
            m_restart = rng.integers(430, 471)
            f = random_sparse_candidate(n, target_sum, int(m_restart), rng)
            no_improve_counter = 0
            print(f"[RST] iteration={iteration} restart with m={m_restart}")

        # ------------------------------------------------------------------
        # Early exit if we already beat the target bound
        # ------------------------------------------------------------------
        if best_val < 1.503:
            print("[INFO] Target bound reached, terminating early.")
            break

    # ------------------------------------------------------------------
    # Final polishing with a cheap hill‑climber (uses remaining time)
    # ------------------------------------------------------------------
    if time.time() < deadline:
        print("[HC] Starting final hill‑climbing polish.")
        final_deadline = deadline
        best_seq = hill_climb(best_seq, target_sum, final_deadline, rng)
        best_val = max_self_conv(best_seq)
        print(f"[HC] final max after polishing = {best_val:.8f}")

    # ------------------------------------------------------------------
    # Safety post‑processing: enforce exact ℓ¹‑norm and non‑negativity
    # ------------------------------------------------------------------
    best_seq = np.maximum(best_seq, 0.0)
    total = best_seq.sum()
    if abs(total - target_sum) > 1e-12:
        best_seq = best_seq * (target_sum / total)

    # expose for possible warm‑starts in later runs
    globals()["height_sequence_1"] = best_seq.tolist()

    print(f"Search finished – best max={best_val:.8f}, length={len(best_seq)}")
    return best_seq.tolist()