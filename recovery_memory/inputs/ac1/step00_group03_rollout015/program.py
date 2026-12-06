"""
Iterative linear‑programming refinement of a non‑negative step sequence.

The routine starts from several simple initial sequences (uniform, a few
geometric decays, a random vector and, if available, the previously found
`height_sequence_1`).  For each start it repeatedly

1. computes M = max convolution(f, f),
2. solves the linear programme
        maximise   Σ g_i
        subject to ∑_i f_i·g_{k-i} ≤ M   for all k
                   g_i ≥ 0
   (the convolution constraints are linear because f is fixed),
3. mixes the current f with the LP solution, normalises to Σ f_i = 1.

Each iteration can only lower the bound M, therefore the objective
    2·n·M / (Σ f_i)²   (= evaluate_sequence(f))
monotonically improves.  The best sequence found before the time budget
expires is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog


def _build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build the (2n‑1) × n matrix A such that A @ g = conv(f, g) (vectorised).
    Row k (0‑based) contains the coefficients f[i] where i + j = k.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    # column j corresponds to g_j; its contribution starts at row j
    for j in range(n):
        A[j : j + n, j] = f
    return A


def _solve_lp_for_g(f: np.ndarray, bound: float) -> np.ndarray | None:
    """
    Solve   maximise Σ g_i   subject to   conv(f, g) ≤ bound, g ≥ 0.
    Returns the optimal g (numpy array) or None on failure.
    """
    n = f.shape[0]
    A_conv = _build_conv_matrix(f)               # (2n‑1)×n
    A_ub = np.vstack([A_conv, -np.eye(n)])       # add non‑negativity rows
    b_ub = np.concatenate([np.full(2 * n - 1, bound), np.zeros(n)])
    c = -np.ones(n)                              # minimise –Σ g_i  → maximise Σ g_i
    # HiGHS is the default and works well for these moderate‑size problems.
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, method="highs")
    if res.success:
        return res.x
    return None


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list[float]:
    """
    Search for a step‑function (list of non‑negative heights) that minimises
    `evaluate_sequence`.  The function runs for at most ``budget_s`` seconds
    and returns the best sequence found.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5.0        # a small safety margin

    # Length of the construction – we keep the size used in the reference solution.
    n = 1467

    best_seq: list[float] | None = None
    best_val = float("inf")

    # ------------------------------------------------------------------
    # 1) Build a collection of initial candidates
    # ------------------------------------------------------------------
    init_seqs: list[np.ndarray] = []

    # uniform
    init_seqs.append(np.ones(n, dtype=float) / n)

    # geometric decays with a few different rates (c = factor / n)
    for factor in (0.5, 1.0, 2.0, 4.0):
        c = factor / n
        r = np.exp(-c)
        seq = r ** np.arange(n, dtype=float)
        seq = seq / seq.sum()
        init_seqs.append(seq)

    # random positive vector
    rand_seq = np.random.rand(n)
    rand_seq = rand_seq / rand_seq.sum()
    init_seqs.append(rand_seq)

    # optionally start from the previously discovered construction
    try:
        if "height_sequence_1" in globals():
            hs = np.array(height_sequence_1, dtype=float)
            if hs.size > 0:
                hs = hs[:n]                     # truncate / pad if necessary
                hs = np.pad(hs, (0, max(0, n - hs.size)), constant_values=0.0)
                hs = hs / hs.sum()
                init_seqs.append(hs)
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 2) Main optimisation loop (one LP‑based refinement per start)
    # ------------------------------------------------------------------
    for start_id, f in enumerate(init_seqs):
        # Normalise to sum = 1 (the objective is scale‑invariant)
        f = f.astype(float)
        f = f / (f.sum() + 1e-30)

        it = 0
        while time.time() < deadline:
            # --- a) current bound M = max(f * f) ---------------------------------
            conv_ff = np.convolve(f, f)
            M = conv_ff.max()

            # --- b) solve LP for a better g ---------------------------------------
            g = _solve_lp_for_g(f, M)

            if g is None:
                # LP failed (should be rare); add a tiny random jitter and retry.
                f += 0.01 * np.random.randn(n)
                f = np.clip(f, 0.0, None)
                f /= f.sum() + 1e-30
                continue

            sum_g = g.sum()
            # If the LP cannot increase the total mass, we have reached a fixed point.
            if sum_g <= 1.0 + 1e-12:
                break

            # --- c) mix the old and the new sequence --------------------------------
            t = 0.3                      # mixing factor (0 < t ≤ 1)
            f = (1.0 - t) * f + t * (g / sum_g)

            # keep the vector in the feasible (non‑negative) region and renormalise
            f = np.clip(f, 0.0, None)
            total = f.sum()
            if total == 0.0:
                f = np.ones(n, dtype=float) / n
            else:
                f /= total

            # --- d) evaluate -------------------------------------------------------
            try:
                cur_val = evaluate_sequence(f.tolist())
                if cur_val < best_val:
                    best_val = cur_val
                    best_seq = f.tolist()
                    print(
                        f"[{time.time():.1f}] New best {best_val:.6f} "
                        f"(start {start_id}, iter {it})"
                    )
            except Exception:
                # Any unexpected issue with the evaluation – just ignore this step.
                pass

            it += 1
            # a modest hard limit per start to keep the total runtime in check
            if it >= 200:
                break

        # final check for the current start
        try:
            final_val = evaluate_sequence(f.tolist())
            if final_val < best_val:
                best_val = final_val
                best_seq = f.tolist()
                print(
                    f"[{time.time():.1f}] Final improvement from start {start_id}: {best_val:.6f}"
                )
        except Exception:
            pass

        # stop early if we are already very close to the target
        if best_val < 1.55:          # a small safety margin above the goal 1.503
            break

        # overall time check
        if time.time() >= deadline:
            break

    # ------------------------------------------------------------------
    # 3) Fallback – should never happen, but keep a valid return value.
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = [1.0] * n

    return best_seq