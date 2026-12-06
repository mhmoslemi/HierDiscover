"""
Propose a step‑function with a low self‑convolution peak.

The algorithm implements an alternating‑projection scheme that follows the
idea described in the statement:

1.  Keep the ℓ₁‑norm fixed to √(2 n) (the scaling used by the official
    evaluator cancels out, but fixing the sum makes the linear programme
    well‑defined).
2.  Given the current sequence `f`, compute the current peak
    `M = max(f * f)`.
3.  Solve a linear programme
        maximise   Σ b_j
        subject to   f ⋆ b ≤ M  (component‑wise)
                     b ≥ 0
   The convolution `f ⋆ b` is linear in `b`, therefore the constraints are
   ordinary linear inequalities.  The LP is solved with SciPy’s HiGHS
   optimiser.
4.  Scale the LP solution `b` to the required ℓ₁‑norm → `g`.
5.  Move a small step towards `g`:
        f ← (1‑t)·f + t·g   (t decays from 0.5 to 0.2)
   and re‑normalise to the target sum.
6.  If the score does not improve for a while, restart around the best
   discovered point with a tiny random perturbation.
7.  After the time budget is exhausted a deterministic “peak‑balancing”
   hill‑climb is applied to the best sequence found.  This move repeatedly
   transfers mass from the index that contributes most to the maximal
   convolution entry to the globally smallest entry.

The whole routine stops when the allocated wall‑clock time (~1000 s) is
nearly exhausted and returns the best sequence as a plain Python list.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog


def _peak_balancing_hill_climb(a: np.ndarray,
                               target_sum: float,
                               max_steps: int = 5000) -> np.ndarray:
    """
    Deterministic hill‑climb that reduces the convolution peak.
    Repeatedly moves a fraction of mass from the index that contributes most
    to the current peak to the smallest entry.
    """
    n = a.shape[0]
    conv = np.convolve(a, a)
    cur_max = conv.max()

    for _ in range(max_steps):
        k_max = int(np.argmax(conv))

        # indices that participate in this convolution entry
        lo = max(0, k_max - (n - 1))
        hi = min(n - 1, k_max)
        idx = np.arange(lo, hi + 1, dtype=int)

        # contribution of each index to the peak (gradient magnitude)
        contrib = a[idx] * a[k_max - idx]
        src = idx[np.argmax(contrib)]

        dst = int(np.argmin(a))
        if dst == src:
            break

        eps = a[src] * 0.5
        if eps <= 1e-12:
            break

        a_candidate = a.copy()
        a_candidate[src] -= eps
        a_candidate[dst] += eps
        conv_candidate = np.convolve(a_candidate, a_candidate)
        new_max = conv_candidate.max()

        if new_max < cur_max:
            a = a_candidate
            conv = conv_candidate
            cur_max = new_max
            continue

        # try a smaller step
        eps = a[src] * 0.1
        if eps <= 1e-12:
            break
        a_candidate = a.copy()
        a_candidate[src] -= eps
        a_candidate[dst] += eps
        conv_candidate = np.convolve(a_candidate, a_candidate)
        new_max = conv_candidate.max()
        if new_max < cur_max:
            a = a_candidate
            conv = conv_candidate
            cur_max = new_max
            continue
        break

    # re‑normalise (numerical drift)
    a = np.maximum(a, 0.0)
    a = a / a.sum() * target_sum
    return a


def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step function that minimises ``evaluate_sequence``.
    The search runs for at most ``budget_s`` seconds and returns the best
    sequence discovered.  The implementation follows the alternating‑projection
    strategy described above.
    """
    start = time.time()
    deadline = start + budget_s - 5.0          # a few seconds safety margin

    # ------------------------------------------------------------------
    # Choose the length of the vector.
    base_seq = globals().get("height_sequence_1")
    if base_seq is not None:
        n0 = len(base_seq)
    else:
        n0 = 4000
    # Aim for a few thousand entries – enough to give a good bound but still
    # cheap enough for many LP solves.
    n_target = min(5000, max(1500, int(n0 // 2)))

    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Initialise f on the ℓ₁‑simplex (∑ f = √(2 n)).
    target_sum = math.sqrt(2.0 * n_target)

    if base_seq is not None:
        # Resample the provided construction to the new length by linear interpolation.
        base = np.asarray(base_seq, dtype=float)
        old_x = np.linspace(0.0, 1.0, base.shape[0])
        new_x = np.linspace(0.0, 1.0, n_target)
        f = np.interp(new_x, old_x, base)
    else:
        f = rng.random(n_target)

    f = np.maximum(f, 0.0)
    f = f / f.sum() * target_sum

    # ------------------------------------------------------------------
    # Evaluation of the initial point.
    best_seq = f.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[init] n={n_target}  score={best_score:.6f}")

    # ------------------------------------------------------------------
    # Main alternating‑projection loop.
    max_iters = 80                     # upper bound; actual number limited by time
    last_improve = 0
    stagnation_limit = 15_000          # iterations without improvement before restart
    it = 0

    # step‑size schedule: linear decay from 0.5 → 0.2
    t_start = 0.5
    t_end = 0.2

    while time.time() < deadline and it < max_iters:
        it += 1

        # current convolution peak M
        conv_f = np.convolve(f, f)
        M = conv_f.max()

        n = n_target
        rows = 2 * n - 1

        # Build the convolution matrix A such that A @ b = f ⋆ b .
        # Column i is a copy of f[i] on rows i … i+n‑1.
        A = np.empty((rows, n), dtype=np.float64)
        A[:] = 0.0
        for i in range(n):
            A[i:i + n, i] = f[i]

        # Linear programme: maximise Σ b_j  → minimise –Σ b_j
        c = -np.ones(n, dtype=np.float64)
        ub = np.full(rows, M, dtype=np.float64)
        bounds = [(0.0, None)] * n

        # Solve with HiGHS (fast interior‑point/simplex hybrid)
        res = linprog(c, A_ub=A, b_ub=ub, bounds=bounds,
                      method='highs', options={'presolve': True})

        if not res.success:
            print(f"[iter {it}] LP failed ({res.message}); aborting.")
            break

        b = res.x
        b_sum = b.sum()
        if b_sum <= 0.0:
            print(f"[iter {it}] LP returned zero mass; aborting.")
            break

        # Scale b to the required ℓ₁‑norm → g
        g = b * (target_sum / b_sum)

        # Convex combination step
        t = t_start + (t_end - t_start) * (it / max_iters)
        f_new = (1.0 - t) * f + t * g

        # Numerical housekeeping
        f_new = np.maximum(f_new, 0.0)
        f_new = f_new / f_new.sum() * target_sum

        # Evaluate the new point
        cur_score = evaluate_sequence(f_new.tolist())

        # Keep the best solution
        if cur_score + 1e-12 < best_score:
            best_score = cur_score
            best_seq = f_new.copy()
            last_improve = it
            print(f"[iter {it:04d}] improvement -> score={cur_score:.6f}")

        # Stagnation detection – restart around the best point
        if it - last_improve > stagnation_limit:
            f_new = best_seq.copy()
            # tiny random perturbation to escape flat regions
            f_new += rng.normal(scale=target_sum * 0.003, size=n)
            f_new = np.maximum(f_new, 0.0)
            f_new = f_new / f_new.sum() * target_sum
            last_improve = it
            print(f"[iter {it:04d}] RESTART (no improvement)")

        f = f_new

        # Light diagnostics
        if it % 10 == 0:
            elapsed = time.time() - start
            print(f"[iter {it:04d}] time={elapsed:.1f}s  cur={cur_score:.6f}  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final deterministic polishing on the best sequence found.
    best_seq = _peak_balancing_hill_climb(best_seq, target_sum, max_steps=5000)

    final_score = evaluate_sequence(best_seq.tolist())
    total = time.time() - start
    print(f"[DONE] total_time={total:.1f}s  final_score={final_score:.6f}")

    return best_seq.tolist()