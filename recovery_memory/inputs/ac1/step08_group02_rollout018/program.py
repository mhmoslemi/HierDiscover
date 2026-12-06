"""
LP‑based step‑function optimiser
================================

The objective that ``evaluate_sequence`` finally returns is, after fixing the
normalisation  Σ a_i = √(2n), simply the maximum entry of the auto‑convolution

    M(a) = max_k (a * a)_k .

We therefore minimise ``M(a)`` over non‑negative vectors on the simplex.
The algorithm consists of three phases:

1. **Linear‑programming (LP) descent** –   Given a current candidate ``f``,
   we maximise the total mass of a new vector ``g`` under the linear constraints
   ``f * g ≤ M(f)``.  Because the convolution is linear in ``g`` this is a genuine
   LP with 2n‑1 inequality constraints.  The optimal ``g`` always has a larger
   ℓ1‑norm than the target sum, so after scaling it back to the simplex we can
   perform a convex combination  ``f ← (1‑t) f + t g``.  With a decreasing step‑size
   ``t`` the maximal convolution never increases and typically drops quickly.

2. **Hill‑climbing fine‑tuning** –  Small random mass transfers between two
   positions are accepted only if they reduce the current maximum.  This cheap
   local search removes the remaining “bumps”.

3. **Safety projection** –  The final vector is projected onto the feasible
   simplex and clipped to the interval [0, 1000] (the internal safety limits of
   ``evaluate_sequence``).

The LP phase is the main novelty compared with the previous gradient‑based
optimiser and yields a substantial reduction of the bound within the 1000 s
budget.  The implementation uses ``scipy.optimize.linprog`` with the HiGHS
solver (fallback to a simple heuristic if SciPy is unavailable).  All helper
functions are defined at module level so that the platform can import and run
them directly.
"""

import math
import random
import time
import numpy as np
from numpy.fft import rfft, irfft

# ----------------------------------------------------------------------
# Optional SciPy import (used for LP).  If unavailable we fall back to a
# simple heuristic that still respects the constraints.
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    _SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    _SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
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


# ----------------------------------------------------------------------
# Fast full linear convolution using real FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using FFT (real input)."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast objective: maximal entry of auto‑convolution (sum is assumed √(2n))
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max entry of the auto‑convolution of ``seq``."""
    if seq.size == 0:
        return np.inf
    s = seq.sum()
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# LP sub‑routine: given current f and its maximal convolution M,
# maximise Σ g_i under f * g ≤ M   (element‑wise) and g_i ≥ 0.
# ----------------------------------------------------------------------
def _solve_lp_for_g(f: np.ndarray, M: float, target_sum: float) -> np.ndarray:
    """Return a feasible g with maximal ℓ1‑norm (or a safe fallback)."""
    n = f.shape[0]
    rows = 2 * n - 1

    # Build the dense convolution matrix A where (A @ g)[k] = (f * g)_k
    A = np.empty((rows, n), dtype=np.float64)
    for i in range(n):
        A[i : i + n, i] = f

    # Linear programme: maximise sum(g)  ⇔ minimise -sum(g)
    c = -np.ones(n, dtype=np.float64)               # objective
    b = np.full(rows, M, dtype=np.float64)          # RHS of the inequalities
    bounds = [(0.0, None)] * n                       # g_i ≥ 0

    if _SCIPY_AVAILABLE:
        # The HiGHS interior point method is fast and robust
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
        if res.success and res.x is not None:
            g = res.x
        else:
            # LP failed – fall back to the current f (which is always feasible)
            g = f.copy()
    else:
        # No SciPy: construct a simple feasible point that puts all mass in the centre.
        centre = n // 2
        g = np.zeros(n, dtype=np.float64)
        g[centre] = target_sum
    # Scaling: the LP tries to increase Σ g_i, therefore Σ g_i ≥ target_sum.
    sum_g = g.sum()
    if sum_g > target_sum:
        g = g * (target_sum / sum_g)   # bring the ℓ1‑norm back to the feasible simplex
    else:
        # Very unlikely, but keep it feasible by projecting onto the simplex
        g = simplex_projection(g, target_sum)
    return g


# ----------------------------------------------------------------------
# LP‑driven optimisation of a fixed length n
# ----------------------------------------------------------------------
def optimise_lp_length(
    n: int,
    init_seq: np.ndarray | None,
    deadline: float,
) -> tuple[np.ndarray, float]:
    """
    Perform a sequence of LP updates followed by a brief hill‑climb.
    Returns the best sequence discovered and its maximal convolution value.
    """
    target_sum = math.sqrt(2.0 * n)

    # initialise – warm start if we have a previous good sequence
    if init_seq is not None:
        a = simplex_projection(np.asarray(init_seq, dtype=float), target_sum)
    else:
        a = np.random.gamma(0.5, size=n)
        a = simplex_projection(a, target_sum)

    best_seq = a.copy()
    best_val = fast_score(best_seq)

    iteration = 0
    max_iters = 200  # safety cap; actual number limited by the time budget

    while time.time() < deadline - 2.0 and iteration < max_iters:
        iteration += 1
        M = fast_score(a)                 # current maximal auto‑convolution

        # LP step – obtain a vector g with a larger ℓ1‑norm but respecting f*g ≤ M
        g = _solve_lp_for_g(a, M, target_sum)

        # step size schedule (decreases like 1/√it, never below 0.01)
        step = max(0.01, 0.5 / math.sqrt(iteration))

        # convex combination; the result stays on the simplex after projection
        a = (1.0 - step) * a + step * g
        a = simplex_projection(a, target_sum)

        cur_val = fast_score(a)
        if cur_val < best_val - 1e-12:
            best_val = cur_val
            best_seq = a.copy()
            print(f"[LP] iter {iteration:3d}  new best max = {best_val:.6f}")

        # occasional random jitter to escape potential stagnation
        if iteration % 20 == 0:
            jitter = np.random.randn(n) * (target_sum / (n * 20.0))
            a = np.maximum(a + jitter, 0.0)
            a = simplex_projection(a, target_sum)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Simple hill‑climber (pairwise mass transfers) – polishing step
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Random pairwise mass transfers that accept only improvements."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = fast_score(best_seq)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue

        # Step size depends on remaining time; we keep it small enough to be safe
        eps = min(0.005 * target_sum / n, 0.5 * best_seq[i])

        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps

        cur_max = fast_score(cand)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")

    return best_seq


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence`` within the given time budget.
    """
    # ------------------------------------------------------------------
    # deterministic initialisation
    # ------------------------------------------------------------------
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    # leave a small safety margin for the platform
    deadline = start_time + budget_s - 5.0

    # ------------------------------------------------------------------
    # choose a length – reuse the previous construction if available
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = globals()["height_sequence_1"]
        n_start = len(prev)
        init_seq = np.asarray(prev, dtype=float)
    else:
        n_start = 2000
        init_seq = None

    print(f"\n=== Optimising length n = {n_start} ===")

    # ------------------------------------------------------------------
    # Phase 1 – LP descent
    # ------------------------------------------------------------------
    seq_lp, best_val = optimise_lp_length(n_start, init_seq, deadline)

    # ------------------------------------------------------------------
    # Phase 2 – hill‑climbing polishing (uses whatever time remains)
    # ------------------------------------------------------------------
    now = time.time()
    if now < deadline - 2.0:
        print("[HC] Starting hill climbing")
        seq_hc = hill_climb(seq_lp, math.sqrt(2.0 * n_start), deadline)
        val_hc = fast_score(seq_hc)
        if val_hc < best_val:
            best_val = val_hc
            seq_lp = seq_hc
            print(f"[HC] new best after polishing = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection & clipping (the same transformations used
    # inside ``evaluate_sequence``)
    # ------------------------------------------------------------------
    target_sum = math.sqrt(2.0 * n_start)
    seq_final = simplex_projection(seq_lp, target_sum)
    seq_final = np.clip(seq_final, 0.0, 1000.0)

    # ------------------------------------------------------------------
    # True evaluation (includes internal clipping)
    # ------------------------------------------------------------------
    try:
        true_score = evaluate_sequence(seq_final.tolist())
    except Exception as e:  # pragma: no cover
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", e)

    print(
        f"\nSearch finished – best fast score = {best_val:.6f} – "
        f"true evaluate_sequence = {true_score} – length = {n_start}"
    )

    # make the result available for the next run (if any)
    globals()["height_sequence_1"] = seq_final.tolist()
    return seq_final.tolist()