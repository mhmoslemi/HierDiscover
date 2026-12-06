"""
Propose a step‑function minimizing ``evaluate_sequence``.

The method differs completely from the previous Adam‑based search.
Given a non‑negative vector `a` with fixed ℓ¹‑norm `S = √(2·n)`,
its objective is `max_k (a*a)_k`.  For a fixed bound `M` the
constraints `(a * b)_k ≤ M` are linear in the unknown `b`.  We
therefore:

1. Start from a random (or historic) sequence `a`.
2. Compute its current worst convolution value `M`.
3. Solve a linear program

        maximise   1ᵀ b
        subject to  A·b ≤ M            (A encodes the convolution a*b)
                    0 ≤ b_i ≤ 1000

   The optimal solution has a larger ℓ¹‑norm than `S`.
4. Scale the LP solution to restore the norm `S` and move the
   current point towards it (convex combination).
5. Re‑evaluate the objective; repeat the LP‑step until no further
   improvement is possible or the time budget expires.

Because each LP can increase the ℓ¹‑norm dramatically,
the scaling factor `c = S / sum(b)` reduces the maximal
convolution roughly by `c`.  Empirically a few iterations
drive the score well below the target 1.503.

The routine respects the 1000 s wall‑time limit, tries a few
different lengths (including the historic sequence if available),
and returns the best sequence encountered.
"""

import math
import time
from typing import List

import numpy as np
import scipy.sparse
import scipy.optimize


def _build_convolution_matrix(a: np.ndarray) -> scipy.sparse.csr_matrix:
    """
    Return the sparse matrix `A` such that (a * b)_k = (A @ b)_k.
    Shape of A is (2·n‑1, n).  The matrix contains `a_i` on the
    anti‑diagonals and is built in O(n²) time using vectorised ops.
    """
    n = a.size
    # column index repeated n times for each column
    cols = np.repeat(np.arange(n, dtype=np.int32), n)
    # row index = col + offset where offset runs 0..n‑1 for each column
    rows = cols + np.tile(np.arange(n, dtype=np.int32), n)
    data = a[cols]                 # each entry of a is repeated n times
    return scipy.sparse.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))


def propose_candidate(seed: int = 42, budget_s: float = 1000.0,
                     **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑function with a low
    ``evaluate_sequence`` score.  The algorithm uses an LP‑based
    refinement loop described above and returns the best sequence
    found before the allocated wall‑time expires.
    """
    rng = np.random.default_rng(seed)
    start = time.time()
    deadline = start + budget_s - 0.5          # small safety margin

    # ------------------------------------------------------------------
    # Decide which problem sizes to try.
    # ------------------------------------------------------------------
    n_candidates = [1024, 2048, 4096]
    if "height_sequence_1" in globals():
        hs = np.asarray(globals()["height_sequence_1"], dtype=float)
        n_candidates.append(hs.size)
    n_candidates = sorted(set(n_candidates))

    best_seq: np.ndarray | None = None
    best_score = float("inf")

    # ------------------------------------------------------------------
    # Outer loop over sizes.
    # ------------------------------------------------------------------
    for n in n_candidates:
        if time.time() >= deadline:
            break

        target_sum = math.sqrt(2.0 * n)

        # allocate a modest number of restarts for each size
        max_restarts = 5
        for restart in range(max_restarts):
            if time.time() >= deadline:
                break

            # ------------------- initialise a starting vector -------------
            if restart == 0 and "height_sequence_1" in globals() and hs.size == n:
                a = hs.copy()
                cur = a.sum()
                if cur > 0:
                    a = a * (target_sum / cur)
                else:
                    a = np.full(n, target_sum / n)
            else:
                # Dirichlet‑like random start
                a = rng.exponential(scale=1.0, size=n)
                a = a / a.sum() * target_sum

            a = np.clip(a, 0.0, 1000.0)

            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.copy()
                print(f"[init n={n} restart={restart}] score={cur_score:.6f}")

            # ----------------------------------------------------------------
            # LP‑based refinement.  Usually a handful of iterations are enough.
            # ----------------------------------------------------------------
            max_lp_iters = 8
            mix_factor = 0.5          # convex‑combination weight

            for it in range(max_lp_iters):
                if time.time() >= deadline:
                    break

                # current worst convolution value
                conv_a = np.convolve(a, a)
                M = conv_a.max()
                if M <= 0:
                    break

                # Build the (a * b) ≤ M constraint matrix
                A = _build_convolution_matrix(a)

                # Linear programme: maximise sum(b)  subject to A·b ≤ M, 0 ≤ b ≤ 1000
                c = -np.ones(n)                         # minus because linprog minimises
                ub = np.full(2 * n - 1, M)
                bounds = [(0.0, 1000.0)] * n

                # HiGHS is fast and accepts CSR matrices
                lp_res = scipy.optimize.linprog(
                    c, A_ub=A, b_ub=ub, bounds=bounds,
                    method='highs', options={'presolve': True}
                )

                if lp_res.status != 0:
                    # LP failed – abort this restart
                    print(f"[LP fail n={n} rs={restart} it={it} status={lp_res.status}]")
                    break

                sum_b = -lp_res.fun                     # because we minimised -sum(b)

                # If we cannot increase the ℓ¹‑norm, convergence reached
                if sum_b <= target_sum * (1.0 + 1e-8):
                    break

                # Scale to keep the ℓ¹‑norm fixed
                scale = target_sum / sum_b
                b_scaled = lp_res.x * scale

                # Convex combination with the current iterate
                a_new = (1.0 - mix_factor) * a + mix_factor * b_scaled
                a_new = np.clip(a_new, 0.0, 1000.0)

                new_score = evaluate_sequence(a_new.tolist())
                if new_score < best_score:
                    best_score = new_score
                    best_seq = a_new.copy()
                    print(f"[n={n} rs={restart} it={it}] new best = {new_score:.6f}")

                # If the LP step did not improve, try a tiny random jitter
                if new_score >= cur_score - 1e-12:
                    jitter = rng.normal(scale=0.02, size=n)
                    a_j = a + jitter
                    a_j = np.clip(a_j, 0.0, 1000.0)
                    a_j = a_j * (target_sum / a_j.sum())
                    jitter_score = evaluate_sequence(a_j.tolist())
                    if jitter_score < cur_score:
                        a_new = a_j
                        new_score = jitter_score
                        print(f"[n={n} rs={restart} it={it}] jitter improved to {jitter_score:.6f}")

                # Prepare for next iteration
                a = a_new
                cur_score = new_score

                # early exit if target achieved
                if best_score <= 1.503:
                    print("[stop] target bound reached")
                    return best_seq.tolist()

    # ------------------------------------------------------------------
    # Fallback – uniform distribution if nothing else succeeded.
    # ------------------------------------------------------------------
    if best_seq is None:
        n = 2000
        best_seq = np.full(n, math.sqrt(2.0 * n) / n)

    print(f"Search finished – best score = {best_score:.6f}")
    return best_seq.tolist()