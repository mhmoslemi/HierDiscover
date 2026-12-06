"""
Propose a low‑score step‑function.

Algorithm
---------
1.  Initialise a feasible sequence on the simplex Σa = √(2n) (use the
    previously best sequence if available, otherwise a random gamma draw).
2.  Repeatedly solve the linear programme  

        maximise    Σ b_i
        subject to  b_i ≥ 0
                    (a * b)_k ≤ M   for all k = 0 … 2n−2

    where a is the current sequence and M = max(a*a).  The convolution
    constraints are linear in the unknown vector b, so the LP is a dense
    (2n‑1) × n problem.  `scipy.optimize.linprog` with the HiGHS solver
    solves it quickly.

    The optimum gives a vector b with a larger L1‑norm than a while still
    respecting the same maximal convolution value M.  After scaling
    b back to the required sum √(2n) the maximal convolution is reduced
    by the factor  Σb / √(2n).  The scaled vector becomes the new a.
    Iterations stop when the improvement ratio falls below 1.0001
    or the time budget is exhausted.
3.  A cheap hill‑climber (tiny mass‑transfer moves) is run for the
    remaining time to polish the result.
4.  The final sequence is projected onto the simplex (to guard against
    numerical drift) and returned as a plain Python list.

The method combines the provably improving LP step from the reference
paper with a fast final local search, and fits comfortably inside the
1000 s budget.
"""

import math
import random
import time
from typing import List

import numpy as np
import scipy.linalg
import scipy.optimize


# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                # descending order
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
# Fast linear convolution (full, length 2n‑1) via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using a real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Linear‑programming improvement step
# ----------------------------------------------------------------------
def lp_improve(seq: np.ndarray, target_sum: float) -> tuple[np.ndarray, float, bool]:
    """
    One LP iteration.
    Returns (new_seq, new_max, improved_flag).
    """
    n = seq.shape[0]
    # current maximal convolution value
    cur_max = linear_convolution(seq).max()

    # Build the (2n‑1)×n convolution matrix A such that A @ b = a*b
    col = np.concatenate([seq, np.zeros(n - 1)])
    row = np.concatenate([seq[:1], np.zeros(n - 1)])
    A = scipy.linalg.toeplitz(col, row)[: 2 * n - 1, :n]

    # Linear programme: maximise Σ b_i  ⇔ minimise −Σ b_i
    c = -np.ones(n)
    bounds = [(0.0, None)] * n
    b_ub = np.full(A.shape[0], cur_max)

    # HiGHS solver – fast and reliable for dense problems of this size
    res = scipy.optimize.linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": 30},
    )

    if not res.success:
        # LP failed – fall back to the original sequence
        return seq, cur_max, False

    b = res.x
    sum_b = b.sum()
    ratio = sum_b / target_sum

    # No useful improvement?
    if ratio <= 1.0001:
        return seq, cur_max, False

    # Scale b back to the required L¹‑norm
    new_seq = b * (target_sum / sum_b)
    new_max = linear_convolution(new_seq).max()
    return new_seq, new_max, True


# ----------------------------------------------------------------------
# Very cheap hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> tuple[np.ndarray, float]:
    """
    Repeatedly move a tiny amount of mass from a random index i to j.
    Accepts the move only if the maximal convolution strictly decreases.
    """
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = max(1e-9, target_sum * 1e-4 / n)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
    return best_seq, best_max


# ----------------------------------------------------------------------
# Main optimisation entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # ------------------------------------------------------------------
    # Problem size
    # ------------------------------------------------------------------
    init_global = globals().get("height_sequence_1")
    if init_global is not None:
        init_seq = np.asarray(init_global, dtype=float)
        n = init_seq.shape[0]
    else:
        n = 1024                     # a convenient power of two
        init_seq = None

    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Initialise a feasible sequence on the simplex
    # ------------------------------------------------------------------
    if init_seq is not None:
        seq = init_seq.copy()
        seq = simplex_projection(seq, target_sum)
    else:
        # random Gamma draw, symmetrised to encourage a smooth shape
        shape = random.choice([0.2, 0.5, 0.8, 1.0, 1.5, 2.0])
        raw = np.random.gamma(shape, size=n)
        raw = (raw + raw[::-1]) / 2.0
        seq = simplex_projection(raw, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    print(f"[INIT] n={n}, initial max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – LP improvement loop
    # ------------------------------------------------------------------
    while time.time() < deadline - 5.0:
        seq, new_max, improved = lp_improve(seq, target_sum)
        if not improved:
            break
        if new_max < best_max - 1e-12:
            best_max = new_max
            best_seq = seq.copy()
            print(f"[LP] improved max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – cheap hill‑climbing refinement
    # ------------------------------------------------------------------
    best_seq, best_max = hill_climb(best_seq, target_sum, deadline)

    # final safeguard projection
    best_seq = simplex_projection(best_seq, target_sum)

    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)  # should be ≈ final_max
    print(
        f"Search finished – final max={final_max:.6f}, "
        f"score={final_score:.6f}, length={n}"
    )
    return best_seq.tolist()