"""
Improved search for a non‑negative step‑function that minimises
`evaluate_sequence`.  The algorithm works in two stages:

1. **Initialisation** – start from the best known global sequence (if
   available) or a uniform distribution, projected onto the simplex
   Σ a_i = √(2·n).

2. **Alternating linear‑programming updates** – for the current sequence
   `f` compute M = max(f∗f).  Then solve, by a cheap LP, the problem

        maximise   Σ b_i
        subject to 0 ≤ b_i ≤ 1000,
                   (f * b)_k ≤ M   for all k.

   The LP finds a vector `b` that spreads mass into positions where the
   overlap with `f` is small.  After scaling `b` to the required L¹‑norm we
   form several convex combinations of `f` and the scaled `b` (t = 1, 0.5)
   and keep the one with the smallest evaluation score.  The process is
   repeated until the time budget expires.

3. **Final cheap hill‑climbing** – a tiny mass‑transfer neighbourhood
   search refines the best sequence found.

All updates respect the simplex `{x ≥ 0, Σx = √(2·n)}`.  The routine
obeys the supplied time budget (default 1000 s) and returns the best
sequence as a plain Python list.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags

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
# Fast linear convolution using FFT (real, returns length 2n‑1 array)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution x*x using real FFT."""
    n = x.shape[0]
    m = 2 * n                     # zero‑padding length (power of two not required)
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]

# ----------------------------------------------------------------------
# Build sparse matrix A where (A @ b) == linear_convolution(f, b)
# ----------------------------------------------------------------------
def conv_matrix(f: np.ndarray, eps: float = 1e-12):
    """
    Build a (2n‑1)×n sparse matrix A such that A @ b = f * b
    (full linear convolution).  Zero diagonals below `eps` are omitted
    to keep the matrix small.
    """
    n = f.shape[0]
    offsets = []
    data = []
    for i, v in enumerate(f):
        if abs(v) > eps:               # skip essentially zero diagonals
            offsets.append(i)
            data.append(np.full(n, v, dtype=np.float64))
    if not offsets:                     # completely zero vector – should not happen
        return diags([], [], shape=(2 * n - 1, n), format='csc')
    return diags(data, offsets, shape=(2 * n - 1, n), format='csc')

# ----------------------------------------------------------------------
# Very cheap hill‑climber that moves a tiny amount of mass between two
# positions while staying on the simplex.
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill climbing on `seq`.  Returns an improved sequence."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_score = linear_convolution(best_seq).max()
    eps = 0.001 * target_sum / n    # typical step size

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_score:
            best_score = cur
            best_seq = cand
    return best_seq

# ----------------------------------------------------------------------
# Main optimisation entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises the
    `evaluate_sequence` score.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence discovered.
    """
    # ------------------------------------------------------------------
    # Setup – reproducibility and time budget
    # ------------------------------------------------------------------
    np.random.seed(seed)
    random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # ------------------------------------------------------------------
    # Determine problem size (use previous best if present)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 2000
        init_seq = None

    target_sum = math.sqrt(2.0 * n)          # required L¹‑norm

    # ------------------------------------------------------------------
    # Initialise a feasible starting point on the simplex
    # ------------------------------------------------------------------
    if init_seq is not None:
        f = simplex_projection(init_seq, target_sum)
        print(f"[INIT] Using global sequence of length {n}")
    else:
        f = np.full(n, target_sum / n)
        print(f"[INIT] No global sequence – start uniform of length {n}")

    best_seq = f.copy()
    best_score = linear_convolution(best_seq).max()
    print(f"[INIT] initial score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Alternating linear‑programming refinement
    # ------------------------------------------------------------------
    iteration = 0
    while time.time() < deadline - 8.0:   # reserve time for final hill‑climb
        iteration += 1
        # Current convolution and its maximum
        conv_f = linear_convolution(f)
        M = conv_f.max()

        # Keep global best if this f is better
        if M < best_score:
            best_score = M
            best_seq = f.copy()
            print(f"[LP {iteration:04d}] improved global best = {best_score:.6f}")

        # Build the constraint matrix A such that A @ b = f * b
        A = conv_matrix(f)

        # Upper‑bound for each convolution entry (≤ M)
        b_ub = np.full(2 * n - 1, M, dtype=np.float64)

        # Linear objective: maximise Σ b_i  ⇔ minimise - Σ b_i
        c = -np.ones(n, dtype=np.float64)

        # Variable bounds – non‑negative and limited to 1000 (the same as
        # the evaluation routine’s clipping bound)
        var_bounds = [(0.0, 1000.0) for _ in range(n)]

        # Solve the LP
        lp_res = linprog(c, A_ub=A, b_ub=b_ub,
                         bounds=var_bounds,
                         method='highs',
                         options={'presolve': True})
        if not lp_res.success:
            print(f"[LP {iteration:04d}] LP failed – {lp_res.message}")
            break

        b_vec = lp_res.x
        sum_b = b_vec.sum()
        if sum_b < 1e-12:
            print(f"[LP {iteration:04d}] Trivial solution – stop")
            break

        # Scale b to the required L¹‑norm
        g = b_vec * (target_sum / sum_b)

        # ------------------------------------------------------------------
        # Test a few convex combinations of f and g and keep the best one.
        # ------------------------------------------------------------------
        candidates = [f, g, 0.5 * f + 0.5 * g]
        cand_scores = []
        for idx, cand in enumerate(candidates):
            score = linear_convolution(cand).max()
            cand_scores.append(score)
            if score < best_score:
                best_score = score
                best_seq = cand.copy()
                print(f"[LP {iteration:04d}] new best with combo {idx} = {score:.6f}")

        # Choose the lowest‑scoring candidate as the new f for the next round
        best_idx = int(np.argmin(cand_scores))
        f = candidates[best_idx]

        # Occasionally inject a tiny random jitter to escape tiny plateaus
        if iteration % 10 == 0 and random.random() < 0.3:
            eps = 1e-4 * target_sum / n
            jitter = np.random.randn(n) * eps
            f = simplex_projection(np.maximum(f + jitter, 0.0), target_sum)

    # ------------------------------------------------------------------
    # Final cheap hill‑climbing refinement (uses the full evaluation)
    # ------------------------------------------------------------------
    if time.time() < deadline:
        refined = hill_climb(best_seq, target_sum, deadline)
        refined_score = linear_convolution(refined).max()
        if refined_score < best_score:
            best_score = refined_score
            best_seq = refined
            print(f"[HC] final improvement = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Ensure exact feasibility and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    print(f"Search finished – best score = {best_score:.6f} – length = {len(best_seq)}")
    return best_seq.tolist()