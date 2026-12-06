"""
Propose a step‑function (non‑negative sequence) that minimises
evaluate_sequence(sequence).  The objective after normalising the ℓ₁‑norm
to √(2 n) is exactly the maximal entry of the self‑convolution
a ∗ a.  The algorithm mixes three complementary ideas:

1. **Projected gradient descent** on the simplex (as in the previous
   baseline).  The sub‑gradient of the current peak is computed and a
   line‑search on a few step‑sizes is performed.

2. **Targeted mass‑transfer moves** that move probability mass from a
   coefficient that contributes heavily to the current peak to a
   coefficient that contributes little.

3. **Periodic linear‑programming “boost” steps**.
   For the current vector a with maximal convolution value M, we solve

        maximise   1ᵀ b
        subject to  a ∗ b ≤ M   (2 n‑1 linear constraints)
                    b ≥ 0

   (a ∗ b denotes the usual convolution).  The optimal b has a larger
   ℓ₁‑norm than a, so after rescaling to the required ℓ₁‑norm we mix it
   with a:   a ← (1‑t) a + t b̂   (t≈0.2).  This step can give a strong
   drop in the maximal convolution value.

The search runs for at most ``budget_s`` seconds, keeps the best vector
seen and finishes with a cheap hill‑climbing refinement.
"""

import time
import math
import random
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x≥0, sum(x)=z}."""
    if z < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # Numerical safety: enforce exact sum
    if w.sum() > 0:
        w *= z / w.sum()
    else:
        w = np.full_like(v, z / n)
    return w


# ----------------------------------------------------------------------
def _score_and_max(a: np.ndarray) -> tuple[float, float]:
    """Return (objective value, maximal convolution entry) for ``a``."""
    n = a.shape[0]
    b = np.convolve(a, a)
    max_b = float(b.max())
    # The evaluation function divides by (sum_a)**2, but we keep sum_a
    # explicit to stay consistent with evaluate_sequence.
    sum_a = float(a.sum())
    if sum_a < 0.01:                 # guard – should never happen
        return float("inf"), max_b
    score = 2.0 * n * max_b / (sum_a ** 2)
    return score, max_b


# ----------------------------------------------------------------------
def _lp_step(a: np.ndarray, M: float, target_sum: float):
    """
    Solve the linear programme:
        maximise   1ᵀ b
        subject to  a ∗ b ≤ M   (element‑wise)
                    b ≥ 0
    Return a scaled vector  b̂ with ℓ₁‑norm = target_sum, or ``None`` if
    the LP fails or yields a zero solution.
    """
    try:
        import scipy.linalg
        import scipy.optimize
    except Exception as exc:               # SciPy not available – skip LP
        print("LP step skipped (SciPy missing):", exc)
        return None

    n = a.shape[0]

    # Build Toeplitz matrix that implements the convolution a ∗ b.
    # First column: a followed by (n‑1) zeros.
    first_col = np.concatenate([a, np.zeros(n - 1, dtype=float)])
    # First row: a[0] followed by zeros (length n).
    first_row = np.concatenate([a[:1], np.zeros(n - 1, dtype=float)])
    A = scipy.linalg.toeplitz(first_col, first_row)   # shape (2n‑1, n)

    # Upper‑bound vector: each entry must be ≤ M.
    b_ub = np.full(2 * n - 1, M, dtype=float)

    # Objective: maximise sum(b)  →  minimise -sum(b)
    c = -np.ones(n, dtype=float)

    # Bounds: b_j ≥ 0.
    bounds = [(0.0, None)] * n

    # Solve with the HiGHS interior‑point method (fast and reliable).
    res = scipy.optimize.linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )

    if not res.success:
        # Occasionally the LP is infeasible (e.g. numerical noise).
        return None

    g0 = res.x
    sum_g0 = float(g0.sum())
    if sum_g0 < 1e-12:
        return None

    # Rescale so that ℓ₁‑norm matches the target (the same as ‖a‖₁).
    factor = target_sum / sum_g0
    g = g0 * factor
    # Numerical clipping (should be non‑negative already).
    g = np.maximum(g, 0.0)
    return g


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative sequence that minimises ``evaluate_sequence``.
    The search mixes projected gradient steps, targeted mass‑transfer,
    and occasional LP‑based improvement steps.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 4.0          # a small safety margin

    # ------------------- problem size -------------------
    if "height_sequence_1" in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000                # reasonable default
        base_seq = None

    target_sum = math.sqrt(2.0 * n)   # ℓ₁‑norm we keep throughout

    # ------------------- initial vector -----------------
    if base_seq is not None and np.random.rand() < 0.5:
        a = base_seq.copy()
        s = a.sum()
        if s == 0.0:
            a = np.full(n, target_sum / n)
        else:
            a = a * (target_sum / s)
    else:
        # Random point on the simplex
        rand = np.random.rand(n)
        a = _project_to_simplex(rand, target_sum)

    a = np.maximum(a, 0.0)

    # ------------------- bookkeeping --------------------
    best_seq = a.copy()
    best_score, _ = _score_and_max(best_seq)
    print(f"[INIT] n={n}, initial_score={best_score:.6f}")

    # Parameters
    iteration = 0
    no_improve = 0
    step_factor = 0.8          # base multiplier for the gradient step
    decay = 2e-3               # step‑size decay
    prob_random = 0.12
    prob_targeted = 0.38
    restart_thr = 3500
    lp_interval = 2500         # how many iterations between LP attempts
    mix_t = 0.22               # mixing factor with LP‑solution
    max_refine = 600           # final hill‑climbing steps

    # ------------------- main loop ----------------------
    while time.time() < deadline:
        iteration += 1

        # Compute current convolution max (needed for several move types)
        cur_score, cur_max = _score_and_max(a)

        # -------------------------------------------------- move choice
        rand_move = np.random.rand()
        if rand_move < prob_random:
            # ---- simple random mass‑transfer (exploration) ----
            i, j = np.random.choice(n, 2, replace=False)
            eps = (np.random.rand() - 0.5) * a[i] * 0.2   # up to ±10 % of a[i]
            if eps > 0.0:
                delta = min(eps, a[i])
                a[i] -= delta
                a[j] += delta
            else:
                delta = min(-eps, a[j])
                a[j] -= delta
                a[i] += delta
            # ℓ₁‑norm unchanged, non‑negativity preserved
        elif rand_move < prob_random + prob_targeted:
            # ---- targeted transfer based on the current peak ----
            # Find a handful of indices with the largest convolution values
            b_full = np.convolve(a, a)
            # take the top 3 peaks (including the current maximum)
            top_idxs = np.argpartition(b_full, -3)[-3:]
            k = int(np.random.choice(top_idxs))
            # contributions c_i = a_i * a_{k-i}
            lo = max(0, k - (n - 1))
            hi = min(n - 1, k)
            idxs = np.arange(lo, hi + 1, dtype=int)
            contrib = a[idxs] * a[k - idxs]               # vector of contributions
            if contrib.sum() == 0:
                # fall back to random move
                i, j = np.random.choice(n, 2, replace=False)
                eps = (np.random.rand() - 0.5) * a[i] * 0.15
                if eps > 0.0:
                    delta = min(eps, a[i])
                    a[i] -= delta
                    a[j] += delta
                else:
                    delta = min(-eps, a[j])
                    a[j] -= delta
                    a[i] += delta
            else:
                # pick a source index weighted by its contribution
                prob_src = contrib / contrib.sum()
                src = np.random.choice(idxs, p=prob_src)
                # pick a destination index that currently has small contribution
                # (uniformly among the rest)
                dst_candidates = np.setdiff1d(np.arange(n), [src])
                dst = np.random.choice(dst_candidates)
                # fraction of source mass to move – decays over time
                frac = 0.12 * (1.0 / (1.0 + iteration * 1e-4))
                delta = min(frac * a[src], a[src])
                a[src] -= delta
                a[dst] += delta
        else:
            # ---- projected gradient step towards reducing the current peak ----
            # gradient of the peak (sub‑gradient of max convolution entry)
            grad = np.zeros_like(a)
            lo = max(0, cur_max_idx := int(np.argmax(np.convolve(a, a))) - (n - 1))
            hi = min(n - 1, cur_max_idx)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad[idx] = 2.0 * a[cur_max_idx - idx]

            # try a few step‑sizes and keep the best candidate
            best_local_a = a
            best_local_score = cur_score
            base_eta = step_factor / (1.0 + iteration * decay)

            for factor in (1.0, 0.5, 2.0):
                eta = base_eta * factor
                cand = a - eta * grad
                cand = _project_to_simplex(cand, target_sum)
                cand_score, _ = _score_and_max(cand)
                if cand_score < best_local_score:
                    best_local_score = cand_score
                    best_local_a = cand

            a = best_local_a

        # -------------------------------------------------- evaluate
        cur_score, _ = _score_and_max(a)

        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 200 == 0:
                print(f"[{iteration:06d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # -------------------------------------------------- restarts
        if no_improve >= restart_thr:
            rand = np.random.rand(n)
            a = _project_to_simplex(rand, target_sum)
            no_improve = 0
            step_factor = 0.8
            print(f"[{iteration:06d}] RESTART (no improvement)")

        # -------------------------------------------------- periodic LP boost
        if iteration % lp_interval == 0 and time.time() < deadline - 5.0:
            # recompute the current maximal convolution value
            _, cur_M = _score_and_max(a)
            g = _lp_step(a, cur_M, target_sum)
            if g is not None:
                # convex mixing
                a = (1.0 - mix_t) * a + mix_t * g
                a = _project_to_simplex(a, target_sum)   # clean small drifts
                cur_score, _ = _score_and_max(a)
                if cur_score < best_score - 1e-12:
                    best_score = cur_score
                    best_seq = a.copy()
                    print(f"[{iteration:06d}] LP BOOST  score={best_score:.6f}")

        # -------------------------------------------------- occasional step‑size decay
        if iteration % 5000 == 0:
            step_factor *= 0.85
            print(f"[{iteration:06d}] step_factor → {step_factor:.4f}")

        # Light progress output
        if iteration % 2000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ------------------- final refinement -----------------
    a = best_seq.copy()
    for _ in range(max_refine):
        i, j = np.random.choice(n, 2, replace=False)
        # move a tiny fraction (1 % of the source entry)
        eps = a[i] * 0.01
        if eps <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps
        cand[j] += eps
        cand_score, _ = _score_and_max(cand)
        if cand_score < best_score - 1e-13:
            a = cand
            best_score = cand_score
            best_seq = a.copy()

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return plain Python list as required by the external harness
    return best_seq.tolist()