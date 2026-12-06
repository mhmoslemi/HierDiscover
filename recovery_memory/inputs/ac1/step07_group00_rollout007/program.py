"""
Search for a non‑negative step‑function minimizing the worst auto‑convolution.
The algorithm works in three stages:

1. Initialise a feasible sequence (using the previous best if available or a
   simple two‑block shape) and normalise its ℓ¹‑norm to √(2 n).

2. *Linear‑programming iteration* (the “alternating LP” scheme from the
   statement).  For the current f compute M = max (f*f).  Solve the LP

        maximise   Σ g_j
        subject to (f * g)_k ≤ M  for all k = 0…2n‑2,
                    g_j ≥ 0.

   Scale the LP solution to the required ℓ¹‑norm and replace f by a convex
   combination (1‑t) f + t g with a few candidate mixing factors.  Keep the
   best f that strictly reduces M.  Repeat while time permits (≈ 20 iterations).

3. *Local refinement* – a cheap hill‑climber that transfers a tiny amount of
   mass between two coordinates whenever it reduces the maximum convolution.
   This finishes the optimisation.

The whole routine respects the given time budget (default 1000 s) and stores
the best sequence found in the global name ``height_sequence_1`` for reuse.
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import math
import random
import time
import numpy as np

# SciPy is optional – we need only its LP solver.
try:
    from scipy.optimize import linprog
    _SCIPY_LP = True
except Exception:  # pragma: no cover
    _SCIPY_LP = False


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


def max_convolution(seq: np.ndarray) -> float:
    """
    Return max_{k} (seq * seq)_k using a real FFT.
    The length of seq is n; the convolution has length 2n‑1.
    """
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    # keep only the first 2n‑1 entries
    return conv[: 2 * n - 1].max()


def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build the (2n‑1)×n matrix A such that (A @ g) = f * g (full linear convolution).
    Each column j contains f shifted by j positions.
    """
    n = f.shape[0]
    m = 2 * n - 1
    A = np.zeros((m, n), dtype=np.float64)
    # columnwise fill – vectorised slice assignment is fast enough for n≈2 k
    for j in range(n):
        A[j:j + n, j] = f
    return A


def solve_lp_for_g(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve the LP:
        maximise   Σ g_j
        subject to (f * g)_k ≤ M   (k = 0…2n‑2)
                    g_j ≥ 0
    Returns the optimal g (unscaled) or None if the LP fails.
    """
    if not _SCIPY_LP:
        return None
    n = f.shape[0]
    A = build_conv_matrix(f)
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)
    # maximise Σ g => minimise -Σ g
    c = -np.ones(n, dtype=np.float64)
    bounds = [(0, None) for _ in range(n)]

    # Use HiGHS (default for recent SciPy) – fast and reliable.
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        return None
    return res.x


def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """
    Simple hill‑climbing: repeatedly move a tiny amount of mass from one
    coordinate to another if this reduces max_convolution(seq).
    """
    n = seq.shape[0]
    best_seq = seq.copy()
    best_val = max_convolution(best_seq)
    eps_factor = 0.001  # relative to target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue
        eps = min(eps_factor * target_sum / n, 0.5 * best_seq[i])
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_val = max_convolution(cand)
        if cur_val < best_val:
            best_val = cur_val
            best_seq = cand
            # occasional output for monitoring
            print(f"[HC] improved max = {best_val:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a step‑function (list of non‑negative heights) that minimises
    evaluate_sequence().  The routine respects the supplied time budget and
    stores the best sequence globally under the name ``height_sequence_1``.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5  # safety margin

    # ------------------------------------------------------------------
    # Choose problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        n = len(globals()["height_sequence_1"])
        print(f"[Info] Reusing previous length n = {n}")
    else:
        # a reasonable default that works well with the LP size
        n = 2000
        print(f"[Info] No previous solution – using default length n = {n}")

    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Initialise a feasible sequence
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        f = np.asarray(globals()["height_sequence_1"], dtype=float)
        # Clip to evaluator’s limits and project onto the simplex
        f = np.clip(f, 0.0, 1000.0)
        f = simplex_projection(f, target_sum)
    else:
        # Simple two‑block shape (outer heavy, inner light)
        outer_frac = 0.07
        outer_sz = max(1, int(round(outer_frac * n)))
        inner_sz = n - 2 * outer_sz
        mass_outer = 0.80          # fraction of total ℓ¹‑mass in the outer blocks
        outer_val = mass_outer * target_sum / (2 * outer_sz)
        inner_val = (1.0 - mass_outer) * target_sum / max(1, inner_sz)
        f = np.full(n, inner_val, dtype=float)
        f[:outer_sz] = outer_val
        f[-outer_sz:] = outer_val
        f = simplex_projection(f, target_sum)

    best_f = f.copy()
    best_M = max_convolution(best_f)
    print(f"[Init] max convolution = {best_M:.6f}")

    # ------------------------------------------------------------------
    # Stage 1 – LP alternating iteration
    # ------------------------------------------------------------------
    max_lp_iters = 20
    lp_iter = 0
    while time.time() < deadline - 5.0 and lp_iter < max_lp_iters:
        M_current = max_convolution(f)
        # Solve the LP for the current f
        g0 = solve_lp_for_g(f, M_current)
        if g0 is None:
            print("[LP] Solver failed – exiting LP loop")
            break
        sum_g0 = g0.sum()
        if sum_g0 <= 0:
            print("[LP] Trivial solution – exiting")
            break
        # Scale g0 to have the required ℓ¹‑norm
        g = g0 * (target_sum / sum_g0)

        # Try a few mixing factors and keep the best improvement (if any)
        t_values = (0.5, 0.2, 0.1, 0.05)
        improved = False
        best_local_f = f
        best_local_M = M_current

        for t in t_values:
            cand = (1.0 - t) * f + t * g
            cand = np.maximum(cand, 0.0)
            # Renormalise to eliminate tiny numerical drift
            cand = cand * (target_sum / cand.sum())
            cand_M = max_convolution(cand)
            if cand_M < best_local_M - 1e-12:
                best_local_M = cand_M
                best_local_f = cand
                improved = True
                print(f"[LP‑Iter {lp_iter}] t={t:.2f} reduced max to {cand_M:.6f}")
                # we accept the first improving t (largest step) and stop trying smaller ones
                break

        if improved:
            f = best_local_f
            if best_local_M < best_M - 1e-12:
                best_M = best_local_M
                best_f = f.copy()
                print(f"[Global] new best max = {best_M:.6f}")
        else:
            # No improvement with any mixing factor – stop the LP phase
            print(f"[LP‑Iter {lp_iter}] no improving mix found – terminating LP stage")
            break

        lp_iter += 1

    # ------------------------------------------------------------------
    # Stage 2 – short hill‑climbing refinement (uses remaining time)
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        print("[HC] Starting hill‑climbing refinement")
        best_f = hill_climb(best_f, target_sum, deadline)
        best_M = max_convolution(best_f)

    # ------------------------------------------------------------------
    # Final safety projection and evaluation
    # ------------------------------------------------------------------
    best_f = simplex_projection(best_f, target_sum)
    best_f = np.clip(best_f, 0.0, 1000.0)

    # Compute the true objective via the provided evaluator
    try:
        true_score = evaluate_sequence(best_f.tolist())
    except Exception as exc:  # pragma: no cover
        true_score = None
        print("[Error] evaluate_sequence raised:", exc)

    print(
        f"\n[Result] best max convolution = {best_M:.6f} – "
        f"evaluate_sequence = {true_score} – length = {n}"
    )

    # Store for the next run
    globals()["height_sequence_1"] = best_f.tolist()
    return best_f.tolist()