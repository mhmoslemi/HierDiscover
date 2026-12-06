"""
Hybrid Simulated‑Annealing + occasional Linear‑Programming improvement.

The algorithm starts from the best known construction (global variable
``height_sequence_1``) or a uniform start, rescales it to the standard
ℓ₁‑norm √(2 n) and then performs a long simulated‑annealing walk that
preserves the sum.  Moves consist of transferring a random amount of
mass from one index to another; improvements are always accepted while
worse moves are accepted with probability exp(‑Δ / T).  The temperature
T is cooled linearly to zero over the time budget.

Every few thousand iterations a linear‑programming step is invoked (if
SciPy is available).  For the current sequence f the LP

    max   Σ b_j
    s.t.  (f * b)_k ≤ M   for all shifts k,
          b_j ≥ 0,

is solved, where M = max(f * f).  The optimal b is scaled back to the
target ℓ₁‑norm and blended with f; the best blend is kept.  This
LP‑step provably never increases the objective and often yields a
significant jump.

The loop stops when the time budget (≈ 1000 s) is exhausted or when a
score ≤ 1.503 is reached.  The best sequence encountered is returned.
"""

import time
import math
import random
import numpy as np

# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------


def compute_max_conv(a: np.ndarray) -> float:
    """Return max self‑convolution of a (i.e. the evaluation score)."""
    return float(np.max(np.convolve(a, a)))


def build_conv_matrix_indices(n: int):
    """
    Build row / column index arrays for the convolution matrix that maps
    a vector b to the convolution f * b (for a fixed length n).
    The non‑zero entries for column j are f[0…n‑1] placed in rows j…j+n‑1.
    """
    rows = np.concatenate([np.arange(j, j + n, dtype=np.int64) for j in range(n)])
    cols = np.repeat(np.arange(n, dtype=np.int64), n)
    shape = (2 * n - 1, n)
    return rows, cols, shape


def solve_lp_max_sum(f: np.ndarray, rows, cols, shape, M: float):
    """
    Solve the LP:
        max   Σ b_j
        s.t.  (f * b)_k ≤ M   for all k,
              b ≥ 0
    Returns the optimal b (numpy array) or None on failure.
    """
    try:
        from scipy.optimize import linprog
        import scipy.sparse as sp
    except Exception:  # SciPy not available
        return None

    n = f.size
    # data for the sparse matrix: f repeated n times
    data = np.tile(f, n)
    A_ub = sp.csr_matrix((data, (rows, cols)), shape=shape)
    b_ub = np.full(shape[0], M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)      # maximise sum(b)  => minimise -sum(b)
    bounds = [(0, None)] * n

    # Use the HiGHS interior‑point method – fast for medium sized LPs
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method="highs", options={"presolve": True})

    if res.success:
        return res.x
    return None


def jitter_sequence(a: np.ndarray, sigma: float, target_sum: float) -> np.ndarray:
    """Add Gaussian jitter, clip at 0 and re‑normalise to target ℓ₁‑norm."""
    cand = a + np.random.randn(a.size) * sigma
    cand = np.maximum(cand, 0.0)
    s = cand.sum()
    if s > 0:
        cand = cand * (target_sum / s)
    return cand


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: float = 1000.0) -> list[float]:
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    the evaluation function.  The routine mixes simulated annealing with
    occasional linear‑programming updates and respects the time budget.
    Returns the best sequence found as a plain Python list.
    """
    # ----- initialise ----------------------------------------------------
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # safety margin for the runner

    # start from the best known construction if available
    if "height_sequence_1" in globals():
        a = np.asarray(globals()["height_sequence_1"], dtype=float).copy()
    else:
        # fallback: uniform start of length 2000
        a = np.full(2000, 1.0, dtype=float)

    n = a.size
    target_sum = math.sqrt(2.0 * n)

    # normalise to the standard ℓ₁‑norm (scaling does not affect the score)
    cur_sum = a.sum()
    if cur_sum == 0:
        a = np.full(n, target_sum / n, dtype=float)
    else:
        a = a * (target_sum / cur_sum)

    cur_score = compute_max_conv(a)
    best_seq = a.copy()
    best_score = cur_score

    print(f"[init] n={n}, initial score={cur_score:.6f}")

    # ----- preprocessing for the LP step ---------------------------------
    rows_idx, cols_idx, mat_shape = build_conv_matrix_indices(n)
    have_lp = True
    try:
        # quick test that SciPy import works
        from scipy.optimize import linprog  # noqa: F401
        import scipy.sparse as sp  # noqa: F401
    except Exception:
        have_lp = False
        print("[info] SciPy not available – LP steps will be skipped.")

    # ----- annealing parameters -----------------------------------------
    iteration = 0
    last_improve = 0
    T0 = max(0.01, cur_score * 0.02)   # initial temperature (a few percent of score)

    # ----- main optimisation loop ----------------------------------------
    while time.time() < deadline:
        iteration += 1

        # linearly cool temperature to zero at the deadline
        progress = (time.time() - start_time) / (deadline - start_time)
        T = max(1e-12, T0 * (1.0 - progress))

        # ---- SA move ----------------------------------------------------
        # pick a donor index with positive mass
        i = np.random.randint(n)
        if a[i] <= 0:
            continue
        # pick a distinct receiver
        j = np.random.randint(n - 1)
        if j >= i:
            j += 1

        # size of transferred mass – up to half of a[i] early on,
        # shrinking as temperature drops
        max_move = a[i] * min(0.5, T / T0)
        if max_move <= 0:
            continue
        eps = np.random.rand() * max_move

        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps

        cand_score = compute_max_conv(a_candidate)
        delta = cand_score - cur_score
        accept = False
        if delta < 0:
            accept = True
        else:
            # Metropolis acceptance
            prob = math.exp(-delta / T) if T > 0 else 0.0
            if random.random() < prob:
                accept = True

        if accept:
            a = a_candidate
            cur_score = cand_score
            if cur_score < best_score - 1e-12:
                best_score = cur_score
                best_seq = a.copy()
                last_improve = iteration
                print(f"[Iter {iteration:6d}] new best score = {best_score:.6f}")

        # ---- periodic LP refinement ------------------------------------
        if have_lp and (iteration % 2000 == 0):
            M = compute_max_conv(a)
            b_opt = solve_lp_max_sum(a, rows_idx, cols_idx, mat_shape, M)
            if b_opt is not None and b_opt.size == n:
                # scale b_opt back to the target ℓ₁‑norm
                scale = target_sum / b_opt.sum()
                g = b_opt * scale

                # try several convex combinations (including full replacement)
                best_local_score = cur_score
                best_local_a = a
                for t in (0.1, 0.3, 0.5, 0.7, 1.0):
                    cand = (1.0 - t) * a + t * g
                    # renormalise (numerical drift)
                    s = cand.sum()
                    if s > 0:
                        cand = cand * (target_sum / s)
                    cand_score = compute_max_conv(cand)
                    if cand_score < best_local_score:
                        best_local_score = cand_score
                        best_local_a = cand

                if best_local_score < cur_score - 1e-12:
                    a = best_local_a
                    cur_score = best_local_score
                    if cur_score < best_score:
                        best_score = cur_score
                        best_seq = a.copy()
                        last_improve = iteration
                        print(f"[Iter {iteration:6d}] LP improve → best score = {best_score:.6f}")

        # ---- occasional jitter when stagnating ---------------------------
        if iteration % 4000 == 0 and (iteration - last_improve) > 5000:
            sigma = 0.02 * target_sum / n
            cand = jitter_sequence(a, sigma, target_sum)
            cand_score = compute_max_conv(cand)
            if cand_score < cur_score:
                a = cand
                cur_score = cand_score
                if cur_score < best_score:
                    best_score = cur_score
                    best_seq = a.copy()
                    last_improve = iteration
                    print(f"[Iter {iteration:6d}] jitter improved score = {best_score:.6f}")

        # ---- early exit if target reached --------------------------------
        if best_score <= 1.503:
            print(f"[stop] target bound reached at iteration {iteration}")
            break

        # occasional progress report
        if iteration % 5000 == 0:
            print(f"[Iter {iteration:6d}] best score so far = {best_score:.6f}")

    print(f"Finished after {iteration} iterations – best score = {best_score:.6f}")
    return best_seq.tolist()