"""
LP‑augmented local search for the step‑function attack.

The routine works in three phases:

1. **Initialisation** – start from the provided `height_sequence_1`
   (interpolated to a moderate length) and project it onto the ℓ₁‑simplex
   with ‖a‖₁ = √(2 n).  The evaluation value then equals
   max(a * a).

2. **Alternating linear program** – when a has a non‑uniform shape,
   we can increase the total ℓ₁‑mass while keeping the cross‑convolution
   a * b bounded by the current peak `M = max(a*a)`.  The LP
   `max Σb_j  s.t. a*b ≤ M, b≥0` is solved (SciPy ‑ highs).  The optimal
   `b` is scaled to the simplex and mixed with the current `a`.  The
   mixing factor `t` is reduced until the new self‑convolution peak drops.
   This step strictly decreases the objective.

3. **Fast hill‑climbing** – after the LP phase we polish the best
   sequence with many cheap “transfer” moves (move a tiny amount of mass
   from one index to another) using an incremental convolution update.
   Only moves that lower the current peak are kept.

The whole search respects the 1000 s budget and finally returns the best
sequence discovered.  All numbers are non‑negative and the ℓ₁‑norm is
exactly √(2 n), so the evaluator will return simply the maximum
convolution value.
"""

import time
import math
import random
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz


def _project_to_simplex(v: np.ndarray, target_sum: float) -> np.ndarray:
    """Project a non‑negative vector onto the simplex {x≥0, Σx = target_sum}."""
    if target_sum < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - target_sum
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    # re‑normalise to eliminate tiny numerical drift
    w *= target_sum / (w.sum() + 1e-20)
    return w


def _full_convolution(a: np.ndarray) -> np.ndarray:
    """Return the full linear convolution a * a (length 2·len(a)‑1)."""
    return np.convolve(a, a)


def propose_candidate(seed: int = 123, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function minimizing `evaluate_sequence`.

    The algorithm consists of an LP based improvement phase followed by a
    fast hill‑climbing polish.  It returns a plain Python list.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # keep a few seconds for finalisation

    # ------------------------------------------------------------------
    # 1. Determine problem size and initialise a
    base_seq = globals().get("height_sequence_1")
    if base_seq is not None:
        base_seq = np.asarray(base_seq, dtype=float)

    # Target length – a compromise between expressive power and LP cost.
    # If a base sequence exists we interpolate it, otherwise we start
    # from a random vector of length ≈2000.
    if base_seq is not None:
        n_target = min(3000, max(1500, int(0.8 * base_seq.size)))  # down‑sample a bit
        x_old = np.arange(base_seq.size)
        x_new = np.linspace(0, base_seq.size - 1, n_target)
        a = np.interp(x_new, x_old, base_seq)
    else:
        n_target = 2000
        a = np.random.rand(n_target)

    target_sum = math.sqrt(2.0 * n_target)      # ℓ₁‑norm we will enforce
    a = _project_to_simplex(a, target_sum)

    # ------------------------------------------------------------------
    # Helper to evaluate the current objective (max of self‑convolution)
    def _cur_max(v):
        return _full_convolution(v).max()

    cur_max = _cur_max(a)
    best_seq = a.copy()
    best_val = evaluate_sequence(best_seq.tolist())
    best_max = cur_max

    print(f"[INIT] n={n_target}, target_sum={target_sum:.4f}, cur_max={cur_max:.6f}, score={best_val:.6f}")

    # ------------------------------------------------------------------
    # 2. Alternating linear‑program phase
    max_lp_iters = 25          # safety bound – we stop early if no progress
    lp_iter = 0

    while time.time() < deadline and lp_iter < max_lp_iters:
        lp_iter += 1

        # current peak M
        M = cur_max

        # Build the convolution matrix A such that (a * b) = A @ b
        # A has shape (2n‑1, n).  Toeplitz with first column [a, 0,…,0]
        # and first row [a0, 0,…,0] yields exactly that matrix.
        n = n_target
        first_col = np.concatenate([a, np.zeros(n - 1, dtype=float)])
        first_row = np.concatenate([a[:1], np.zeros(n - 1, dtype=float)])
        A = toeplitz(first_col, first_row)

        # Linear program: maximise Σb_j  (i.e. minimise –Σb_j)
        c = -np.ones(n, dtype=float)                # minimise –sum(b)
        b_ub = np.full(A.shape[0], M, dtype=float)  # each convolution entry ≤ M
        bounds = [(0.0, None)] * n

        # Solve with the high‑performance HiGHS interior‑point LP solver.
        # Give it a small time budget so we never exceed the global limit.
        remaining = max(0.0, deadline - time.time())
        # HiGHS understands a "time_limit" option (seconds).  Use a fraction
        # of the remaining budget to be safe.
        options = {"time_limit": min(10.0, remaining * 0.25)}  # ≤10 s per LP

        result = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                         method="highs", options=options)

        if not result.success:
            print(f"[LP {lp_iter}] LP failed (status {result.status}); terminating LP phase.")
            break

        b_opt = result.x
        sum_b = b_opt.sum()

        # If we cannot increase the ℓ₁‑mass, the LP has reached its limit.
        if sum_b <= target_sum * (1.0 + 1e-9):
            print(f"[LP {lp_iter}] No ℓ₁‑gain (sum_b={sum_b:.6f} ≤ target).")
            break

        # Scale b to the simplex (preserve feasibility of cross‑convolution)
        scale = target_sum / sum_b
        g = b_opt * scale

        # --------------------------------------------------------------
        # Mixing step: find a convex combination a' = (1‑t)·a + t·g that
        # strictly lowers the peak of the self‑convolution.
        # Try decreasing t until improvement is observed.
        conv_a = _full_convolution(a)
        conv_g = _full_convolution(g)
        conv_ag = np.convolve(a, g)

        t = 0.5
        mixed = False
        while t > 1e-4:
            coeff_self = (1.0 - t) ** 2
            coeff_cross = 2.0 * t * (1.0 - t)
            coeff_g = t ** 2
            conv_new = (coeff_self * conv_a +
                        coeff_cross * conv_ag +
                        coeff_g * conv_g)
            new_max = conv_new.max()
            if new_max < cur_max - 1e-12:
                # Accept the mix
                a = (1.0 - t) * a + t * g
                # Re‑project onto the simplex to erase tiny numerical drift.
                a = _project_to_simplex(a, target_sum)
                cur_max = new_max
                mixed = True
                break
            t *= 0.5

        if not mixed:
            print(f"[LP {lp_iter}] Mixing failed to improve; terminating LP phase.")
            break

        # --------------------------------------------------------------
        # Record best solution so far
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_val:
            best_val = cur_score
            best_seq = a.copy()
            best_max = cur_max
            print(f"[LP {lp_iter}] Improved: cur_max={cur_max:.6f}, score={cur_score:.6f}")

        # Simple stagnation guard – if improvement is tiny, stop early.
        if cur_max > best_max * (1.0 - 1e-5):
            # No substantive progress in this iteration
            if lp_iter >= 5:   # give it a few tries before giving up
                print("[LP] Stagnation detected – exiting LP phase.")
                break

    # ------------------------------------------------------------------
    # 3. Fast hill‑climbing polish (incremental convolution updates)
    a = best_seq.copy()
    n = len(a)
    conv = _full_convolution(a)
    cur_max = conv.max()
    best_hill_seq = a.copy()
    best_hill_val = best_val

    # Determine how many hill‑climb moves we can afford.
    remaining_time = max(0.0, deadline - time.time())
    # Roughly 100 µs per move ⇒ allocate ~0.9 · remaining_time seconds.
    max_moves = int(min(5_000_000, remaining_time * 9e5))

    print(f"[HILL] Starting hill‑climb: allowed moves ≈ {max_moves}")

    for move in range(max_moves):
        # Randomly pick donor and recipient indices
        i, j = np.random.choice(n, 2, replace=False)
        if a[i] <= 0.0:
            continue
        # Transfer a small fraction of the donor mass
        eps = a[i] * (0.005 + 0.015 * np.random.rand())   # between 0.5 % and 2 %

        # Incremental update of the convolution (O(n) work)
        conv_cand = conv.copy()
        conv_cand[i:i + n] -= 2.0 * eps * a
        conv_cand[j:j + n] += 2.0 * eps * a
        conv_cand[2 * i] += eps * eps
        conv_cand[2 * j] += eps * eps
        conv_cand[i + j] -= 2.0 * eps * eps

        new_max = conv_cand.max()
        if new_max < cur_max:
            # Accept the move
            a[i] -= eps
            a[j] += eps
            conv = conv_cand
            cur_max = new_max
            # Update best record occasionally
            if (move & 0xFFF) == 0:   # every 4096 moves
                cur_val = evaluate_sequence(a.tolist())
                if cur_val < best_hill_val:
                    best_hill_val = cur_val
                    best_hill_seq = a.copy()
                    print(f"[HILL] move={move} new_score={cur_val:.6f} cur_max={cur_max:.6f}")

    # Final answer – ensure it satisfies the simplex exactly.
    final_seq = _project_to_simplex(best_hill_seq, target_sum)
    final_score = evaluate_sequence(final_seq.tolist())
    total_time = time.time() - start_time
    print(f"[DONE] total_time={total_time:.1f}s final_score={final_score:.6f} "
          f"final_max={_cur_max(final_seq):.6f}")

    return final_seq.tolist()