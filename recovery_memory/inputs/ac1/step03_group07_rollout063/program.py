"""
search for a non‑negative step function with a low evaluation score.

The score returned by ``evaluate_sequence`` simplifies to the maximal
self‑convolution value when the ℓ¹‑norm of the sequence is fixed to
√(2·n).  The algorithm therefore tries to minimise that maximum.

For each chosen length *n* we run a few random restarts.
A restart consists of an outer loop that repeatedly

1. evaluates the current maximal convolution  M = max(conv(f,f)),
2. solves a linear programme that maximises Σ g_i subject to the linear
   constraints   conv(f,g) ≤ M   and  g ≥ 0,
3. rescales g so that Σ g_i = Σ f_i = √(2·n),
4. performs a back‑tracking line‑search on a mixing weight  t∈{½,¼,…}
   and accepts the first t that yields a strict decrease of M.
   The new point is   f ← (1‑t)·f + t·g.

The best sequence seen over all sizes and restarts is kept and returned.
The whole procedure respects the 1000 s wall‑time budget.
"""

import time
import math
from typing import List

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
# cache for the sparse convolution matrix (identical for a given length)
# ----------------------------------------------------------------------
_indices_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _conv_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return row/column index arrays that describe the matrix A such that
    A @ g == np.convolve(f, g)  for a given vector f of length n.
    The pattern of indices depends only on *n*.
    """
    if n in _indices_cache:
        return _indices_cache[n]

    rows = []
    cols = []
    for k in range(2 * n - 1):
        i_start = max(0, k - (n - 1))
        i_end = min(k, n - 1)
        length = i_end - i_start + 1
        rows.extend([k] * length)
        cols.extend(range(i_start, i_end + 1))

    rows_arr = np.array(rows, dtype=np.int32)
    cols_arr = np.array(cols, dtype=np.int32)
    _indices_cache[n] = (rows_arr, cols_arr)
    return rows_arr, cols_arr


def _normalize(vec: np.ndarray, target_sum: float) -> np.ndarray:
    """Scale a non‑negative vector so that its ℓ¹‑norm equals *target_sum*."""
    s = vec.sum()
    if s == 0.0:
        # fall back to a uniform vector (should never happen in practice)
        return np.full_like(vec, target_sum / vec.size)
    return vec * (target_sum / s)


def _solve_lp_max_sum(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   maximise Σ g_i   subject to   conv(f,g) ≤ M   and   g ≥ 0.
    Returns the optimal g or None if the optimisation fails.
    """
    n = f.size
    rows, cols = _conv_indices(n)
    data = f[cols]                     # each row of the convolution matrix
    A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    b = np.full(2 * n - 1, M, dtype=np.float64)

    # linprog solves  min c·x  with  A_ub·x ≤ b .  To maximise Σg we minimise -Σg.
    res = linprog(c=-np.ones(n), A_ub=A, b_ub=b,
                  bounds=(0, None), method='highs')
    if not res.success:
        return None
    return res.x


def propose_candidate(seed: int = 42, budget_s: float = 1000.0,
                     **kwargs) -> List[float]:
    """
    Search for a step‑function that minimises ``evaluate_sequence``.
    The routine respects the 1000 s wall‑time budget and returns the best
    sequence found as a plain Python list.
    """
    rng = np.random.default_rng(seed)
    start = time.time()
    deadline = start + budget_s - 0.5          # safety margin

    # ------------------------------------------------------------------
    # problem sizes – try a few increasing lengths
    # ------------------------------------------------------------------
    n_candidates = [512, 1024, 2048, 4096]

    # historic construction, if present, is also tried
    if "height_sequence_1" in globals():
        hs = np.asarray(globals()["height_sequence_1"], dtype=float)
        n_candidates.append(hs.size)

    n_candidates = sorted(set(n_candidates))

    best_seq: np.ndarray | None = None
    best_score = float("inf")

    for n in n_candidates:
        if time.time() >= deadline:
            break

        target_sum = math.sqrt(2.0 * n)      # fixes the evaluation to max(conv)

        # ----------------------------------------------------------------
        #  restarts for this size
        # ----------------------------------------------------------------
        max_restarts = 3
        for restart in range(max_restarts):
            if time.time() >= deadline:
                break

            # ---- initialise f ------------------------------------------------
            if restart == 0 and "height_sequence_1" in globals() and hs.size == n:
                f = _normalize(hs.astype(float), target_sum)
            else:
                f = _normalize(rng.exponential(scale=1.0, size=n), target_sum)

            cur_score = evaluate_sequence(f.tolist())
            if cur_score < best_score:
                best_score, best_seq = cur_score, f.copy()
                print(f"[n={n} restart={restart}] initial score = {cur_score:.6f}")

            # ---- outer refinement loop ----------------------------------------
            max_outer_iters = 60          # enough to drive M close to the lower bound
            for outer in range(max_outer_iters):
                if time.time() >= deadline:
                    break

                # current maximal self‑convolution
                M = np.convolve(f, f).max()

                # linear programme for the next direction
                g = _solve_lp_max_sum(f, M)
                if g is None:
                    print(f"[n={n} restart={restart} outer={outer}] LP failed")
                    break

                # bring g to the same ℓ¹‑norm as f
                g = _normalize(g, target_sum)

                # ---- back‑tracking line‑search on mixing weight t --------------
                improved = False
                # candidate mixing coefficients (geometric series, descending)
                for t in (0.5, 0.25, 0.125, 0.0625, 0.03125,
                          0.015625, 0.0078125, 0.00390625,
                          0.001953125, 0.0009765625):
                    f_candidate = (1.0 - t) * f + t * g
                    M_new = np.convolve(f_candidate, f_candidate).max()
                    if M_new < M - 1e-9:               # strict decrease
                        f = f_candidate
                        improved = True
                        cand_score = evaluate_sequence(f.tolist())
                        if cand_score < best_score:
                            best_score, best_seq = cand_score, f.copy()
                            print(f"[n={n} rst={restart} outer={outer} t={t:.6f}] "
                                  f"global best = {cand_score:.6f}")
                        # early exit if the target has been reached
                        if best_score <= 1.503:
                            print("[stop] target bound reached")
                            return best_seq.tolist()
                        break
                if not improved:
                    # no mixing coefficient could lower the max‑convolution – stop this restart
                    print(f"[n={n} restart={restart} outer={outer}] stagnation")
                    break

    # ------------------------------------------------------------------
    # fallback: uniform sequence (should never be needed)
    # ------------------------------------------------------------------
    if best_seq is None:
        n = 1024
        best_seq = np.full(n, math.sqrt(2.0 * n) / n)

    print(f"Search finished – best score = {best_score:.6f}")
    return best_seq.tolist()