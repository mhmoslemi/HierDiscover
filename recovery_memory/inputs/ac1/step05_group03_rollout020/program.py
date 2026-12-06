"""
LP‑based refinement for the step‑function attack.

The routine builds on three ideas:
1.  A cheap collection of analytic/random seeds to obtain an initial
    feasible candidate (non‑negative, Σa = √(2 n)).
2.  An *iterative linear‑program* step:
      given the current sequence f, minimise M such that
          f * b ≤ M (entrywise) and Σb = √(2 n), b ≥ 0.
      This LP is linear because f is fixed – the convolution
      f * b is a Toeplitz matrix times b.  The optimal b often shifts
      mass to positions where f is small, thereby decreasing the
      maximal self‑convolution.
3.  A very cheap hill‑climber that moves a tiny amount of mass
    from one index to another.  It is applied after every LP
    iteration and finally when the time budget is almost exhausted.

The algorithm respects the global budget (default 1000 s), keeps the
best vector seen and stores it in the global ``height_sequence_1``
so that later runs can start from the current best.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Linear convolution via FFT (full length 2·n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using a real FFT."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Build the Toeplitz matrix T_f such that (f * b) = T_f @ b
# ----------------------------------------------------------------------
def build_toeplitz(f: np.ndarray) -> np.ndarray:
    """Return the (2 n‑1) × n matrix representing convolution with f."""
    n = f.shape[0]
    rows = 2 * n - 1
    # broadcasting trick: mask[i,k] = 1 iff f contributes to output k
    idx_row = np.arange(rows)[:, None]            # shape (rows,1)
    idx_col = np.arange(n)[None, :]               # shape (1,n)
    mask = (idx_row - idx_col >= 0) & (idx_row - idx_col < n)
    T = mask * f                                   # each column i filled with f[i]
    return T.astype(np.float64)


# ----------------------------------------------------------------------
# Solve the LP:
#   minimise M
#   s.t.   T_f @ b  ≤  M    (entrywise)
#          Σ b      =  target_sum
#          b ≥ 0
# ----------------------------------------------------------------------
def lp_optimize(f: np.ndarray, target_sum: float):
    """Return (b_opt, M_opt) solving the LP described above.
    If the solver fails, (None, None) is returned.
    """
    n = f.shape[0]
    rows = 2 * n - 1

    # Toeplitz matrix for the fixed f
    T = build_toeplitz(f)                # (rows, n)

    # Inequalities  T @ b - M ≤ 0
    A_ub = np.hstack([T, -np.ones((rows, 1))])   # (rows, n+1)
    b_ub = np.zeros(rows)

    # Equality Σb = target_sum
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([target_sum])

    # Objective: minimise M (the last variable)
    c = np.zeros(n + 1)
    c[-1] = 1.0

    bounds = [(0.0, None)] * n + [(0.0, None)]   # b_i ≥ 0, M ≥ 0

    # Use HiGHS – fast and robust for medium‑size LPs
    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs', options={'presolve': True})

    if not res.success:
        return None, None

    x = res.x
    b_opt = x[:n]
    M_opt = x[-1]
    return b_opt, M_opt


# ----------------------------------------------------------------------
# Tiny hill‑climber: move a small ε from one index to another.
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Local search – repeatedly transfer a tiny mass ε between entries."""
    n = seq.shape[0]
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best = cand
            # occasional progress report
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Main entry point required by the evaluator
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑function that minimises
    ``evaluate_sequence`` (i.e. the maximal self‑convolution).

    The routine respects ``budget_s`` seconds, returns the best sequence
    found, and stores it in the global variable ``height_sequence_1``.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # small safety margin

    # --------------------------------------------------------------
    # Problem size – reuse a previous construction if available.
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 1926          # close to the size that performed well previously
        init_seq = None

    target_sum = math.sqrt(2.0 * n)   # required L¹‑norm (Σa = √(2 n))

    # --------------------------------------------------------------
    # Helper to evaluate a candidate (max of the full self‑convolution)
    # --------------------------------------------------------------
    def max_conv(vec: np.ndarray) -> float:
        return linear_convolution(vec).max()

    # --------------------------------------------------------------
    # Phase 0 – cheap analytic / random seeds
    # --------------------------------------------------------------
    best_seq = None
    best_max = np.inf

    def consider(cand: np.ndarray, label: str) -> None:
        nonlocal best_seq, best_max
        # enforce non‑negativity and exact normalisation
        cand = np.maximum(cand, 0.0)
        total = cand.sum()
        if total == 0.0:
            return
        cand = cand * (target_sum / total)
        cur = max_conv(cand)
        if cur < best_max:
            best_max = cur
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # 0.1 uniform
    consider(np.full(n, 1.0), "uniform")

    # 0.2 previous best (if any)
    if init_seq is not None:
        consider(init_seq, "prev_best")

    # 0.3 few random vectors
    for i in range(4):
        rnd = np.random.rand(n)
        consider(rnd, f"rand{i}")

    # 0.4 simple V‑shapes (often fruitful)
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.0, 7):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            consider(cand, f"Vshape p={p} β={beta:.3g}")

    print(f"[init] best max after seeding = {best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 1 – LP refinement loop (dominant part of the budget)
    # --------------------------------------------------------------
    lp_iter = 0
    while time.time() < deadline - 10.0 and lp_iter < 12:
        # The LP tries to move mass to indices where the current f is small
        b_opt, M_opt = lp_optimize(best_seq, target_sum)
        if b_opt is None:
            print("[LP] optimisation failed – exiting LP loop")
            break

        # Numerical cleanup and exact renormalisation
        b_opt = np.maximum(b_opt, 0.0)
        s = b_opt.sum()
        if s > 0.0:
            b_opt = b_opt * (target_sum / s)

        new_max = max_conv(b_opt)
        if new_max < best_max - 1e-8:
            best_max = new_max
            best_seq = b_opt.copy()
            print(f"[LP] iter {lp_iter} new best max={best_max:.6f}")
        else:
            print(f"[LP] iter {lp_iter} no improvement (max={new_max:.6f})")

        # ------------------------------------------------------------------
        # Short hill‑climb after each LP step – cheap local improvement
        # ------------------------------------------------------------------
        hc_deadline = min(deadline, time.time() + 4.0)
        cand_hc = hill_climb(b_opt, target_sum, hc_deadline)
        hc_max = max_conv(cand_hc)
        if hc_max < best_max:
            best_max = hc_max
            best_seq = cand_hc.copy()
            print(f"[HC] after LP iter {lp_iter} new best max={best_max:.6f}")

        lp_iter += 1

    # --------------------------------------------------------------
    # Phase 2 – final hill‑climber (use remaining time)
    # --------------------------------------------------------------
    if time.time() < deadline - 1.0:
        final_deadline = deadline
        best_seq = hill_climb(best_seq, target_sum, final_deadline)
        best_max = max_conv(best_seq)

    # --------------------------------------------------------------
    # Store the result for possible future restarts and return it
    # --------------------------------------------------------------
    globals()["height_sequence_1"] = best_seq.tolist()
    print(
        f"Search finished – best max={best_max:.6f}, "
        f"score={best_max:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()