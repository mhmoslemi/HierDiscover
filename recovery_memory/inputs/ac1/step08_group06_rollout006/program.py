"""
Optimisation by alternating linear‑programming and local hill‑climbing.

The core idea follows the classic “alternating LP” scheme:

* Given a current step‑function f (non‑negative, Σf = √(2 n)), compute
  M = max(f*f).
* Solve the linear programme
      maximise   Σ b_j
      subject to   f * b ≤ M   (convolution, componentwise)
                   b_j ≥ 0 .
  The feasible region contains the zero vector, hence the LP is always
  solvable.  The optimiser b₀ is generally sparse and “pushes’’ mass to
  positions where f is small.
* Rescale b₀ to the required ℓ¹‑norm and replace
      f ← (1‑t)·f + t·b   (convex combination, 0<t≤1).
  The convexity of the max‑convolution ensures that the new maximum does
  not increase; empirically it drops steadily.

We repeat the LP step while time permits, adaptively lowering the mixing
parameter t if the objective stalls.  Finally a tiny hill‑climber moves
single ε‑masses between coordinates to mop up any remaining slack.

The routine respects the overall 1000 s budget, starts from the previously
found best sequence (if any), and returns a plain list of floats ready to
be evaluated by ``evaluate_sequence``.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
# Convolution utilities (full linear convolution via FFT, O(n log n))
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Helper to evaluate a raw candidate (normalise to target L1‑norm,
# return the maximal convolution entry)
# ----------------------------------------------------------------------
def evaluate_candidate_raw(cand_raw: np.ndarray,
                           target_sum: float) -> Tuple[np.ndarray, float]:
    """Clamp to [0,∞), renormalise to target_sum, and return max of f*f."""
    cand = np.maximum(cand_raw, 0.0)
    tot = cand.sum()
    if tot <= 0.0:
        return None, np.inf
    cand = cand * (target_sum / tot)
    cur_max = linear_convolution(cand).max()
    return cand, float(cur_max)


# ----------------------------------------------------------------------
# Build the (2n‑1) × n convolution matrix for a fixed left operand f.
# Each column i contains f[i] on rows i … i+n‑1.
# Returned as a CSR matrix (sparse) suitable for scipy.linprog.
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> csr_matrix:
    n = f.shape[0]
    # number of non‑zeros = n * n
    rows = np.concatenate([np.arange(i, i + n) for i in range(n)])
    cols = np.concatenate([np.full(n, i, dtype=int) for i in range(n)])
    data = np.repeat(f, n)
    return csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Fine local optimisation by moving a small ε from one index to another."""
    n = seq.shape[0]
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps_small = 0.001 * target_sum / n
    eps_big = 0.02 * target_sum / n

    while time.time() < deadline:
        eps = eps_big if random.random() < 0.07 else eps_small
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max - 1e-12:
            best_max = cur
            best = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Main entry point – respects the overall time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: float = 1000.0,
                     **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The method alternates a linear‑programming
    refinement (the “LP‑step’’) with a short hill‑climber.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2      # safety margin

    # ------------------------------------------------------------------
    # Problem size – reuse the previously discovered sequence if present
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        cur_seq = np.asarray(prev, dtype=float)
    else:
        n = 1920                     # a modest size that is fast to optimise
        cur_seq = np.full(n, 1.0)

    target_sum = math.sqrt(2.0 * n)   # we keep Σa = √(2·n)

    # ------------------------------------------------------------------
    # Initialise best record
    # ------------------------------------------------------------------
    cur_seq, cur_max = evaluate_candidate_raw(cur_seq, target_sum)
    best_seq = cur_seq.copy()
    best_max = cur_max
    print(f"[INIT] length={n}, initial max={best_max:.6f}")

    # ------------------------------------------------------------------
    # LP‑refinement loop
    # ------------------------------------------------------------------
    t = 0.30                 # starting convex‑combination weight
    no_improve = 0
    max_no_improve_allowed = 4

    while time.time() < deadline - 5.0:
        # recompute current maximum (might have changed in previous loop)
        cur_max = linear_convolution(cur_seq).max()

        # build the convolution matrix for the current sequence
        A = build_conv_matrix(cur_seq)

        # RHS of the constraints: (cur_seq * b) ≤ cur_max
        b_ub = np.full(2 * n - 1, cur_max, dtype=float)

        # Objective: maximise Σ b  → minimise -Σ b
        c = -np.ones(n, dtype=float)

        # solve LP (HiGHS, sparse)
        lp_res = linprog(c,
                         A_ub=A,
                         b_ub=b_ub,
                         bounds=[(0, None)] * n,
                         method='highs',
                         options={'presolve': True})

        if not lp_res.success:
            print("[LP] solver failed – exiting LP phase")
            break

        b_opt = lp_res.x
        sum_b = b_opt.sum()
        if sum_b <= 0.0:
            print("[LP] trivial solution – terminating")
            break

        # scale to meet the ℓ¹‑norm constraint
        b_scaled = b_opt * (target_sum / sum_b)

        # try a few mixing coefficients, start with current t
        improved = False
        for trial_t in (t, t * 0.6, t * 0.3, 0.1, 0.05):
            if trial_t <= 0:
                continue
            cand = (1.0 - trial_t) * cur_seq + trial_t * b_scaled
            cand, cand_max = evaluate_candidate_raw(cand, target_sum)
            if cand is None:
                continue
            if cand_max < best_max - 1e-9:
                # accept the improvement
                best_seq = cand.copy()
                best_max = cand_max
                cur_seq = cand.copy()
                cur_max = cand_max
                t = trial_t            # keep the successful step size
                no_improve = 0
                improved = True
                print(f"[LP] t={trial_t:.3f} new best max={best_max:.6f}")
                break
        if not improved:
            no_improve += 1
            if no_improve >= max_no_improve_allowed:
                # shrink the mixing weight and reset counter
                t *= 0.5
                no_improve = 0
                if t < 0.01:
                    print("[LP] step size too small – stop LP phase")
                    break
    # ------------------------------------------------------------------
    # Final fine‑grained hill‑climber
    # ------------------------------------------------------------------
    if time.time() < deadline - 1.0:
        cur_seq = hill_climb(best_seq, target_sum, deadline - 1.0)
        # one last evaluation to be safe
        cur_seq, cur_max = evaluate_candidate_raw(cur_seq, target_sum)
        if cur_max < best_max - 1e-12:
            best_seq = cur_seq.copy()
            best_max = cur_max
            print(f"[HC‑final] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Sanity – project back onto the simplex (just in case)
    # ------------------------------------------------------------------
    # a simple Euclidean projection onto the simplex {x≥0, Σx = target_sum}
    def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
        """Project `v` onto the simplex of non‑negative vectors with sum `s`."""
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

    best_seq = simplex_projection(best_seq, target_sum)

    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # equals `final_max`
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={n}")

    return best_seq.tolist()