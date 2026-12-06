"""
Propose a step‑function (non‑negative vector) that minimizes
evaluate_sequence().  The method combines three ideas:

1.  Projected (Adam) gradient descent on a smooth approximation of the
    ℓ∞‑norm of the self‑convolution (the same objective used by the
    reference code).

2.  Every `lp_interval` iterations a small linear‑program (LP) is solved.
    For the current vector `a` we compute the current bound
    `M = max(a⊛a)`.  Keeping this bound fixed we maximise the total mass
    `∑b_j` subject to the linear constraints `a⊛b ≤ M`.  The optimum
    (a sparse extreme point) is rescaled to the required ℓ₁‑norm and
    mixed with the current iterate.  This step is provably able to
    reduce the maximal convolution entry and helps escape plateaus.

3.  A cheap hill‑climbing post‑process explores random mass‑transfer
    moves to shave off any remaining improvement.

All vectors are kept on the simplex `{x≥0, Σx = √(2n)}` by Euclidean
projection, guaranteeing that the returned score is exactly the
maximum entry of the (full) convolution.  The algorithm respects the
1000 s time budget, prints progress, and returns the best sequence found
as a plain Python list.
"""

import time
import math
import random
import numpy as np

# Optional: use SciPy for the LP step; if unavailable we simply skip LP.
try:
    import scipy.optimize as _opt
    import scipy.sparse as _sp
    _HAS_SCIPY = True
except Exception:      # pragma: no cover
    _HAS_SCIPY = False


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of v onto {x ≥ 0, Σ x = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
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
    # Numerical safety – enforce the exact sum
    if w.sum() > 0:
        w *= z / w.sum()
    else:
        w[:] = z / n
    return w


def propose_candidate(seed: int = 0, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step‑function that minimises
    evaluate_sequence().  Uses gradient descent with Adam, periodic
    linear‑program refinements (if SciPy is available) and a final
    hill‑climbing stage.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 1.0   # safety margin

    # --------------------------------------------------------------
    # Choose problem size.  If a previous construction is supplied we use it,
    # otherwise start from a random vector of moderate length.
    if 'height_sequence_1' in globals():
        base = np.asarray(height_sequence_1, dtype=float)
        n = int(base.size)
        a = base.copy()
    else:
        n = 2000                 # a size that fits comfortably into the time budget
        a = np.random.rand(n)

    target_sum = math.sqrt(2.0 * n)

    # Ensure strictly positive entries (otherwise the LP would become unbounded)
    eps_min = 1e-8
    a = np.maximum(a, eps_min)
    a = _project_to_simplex(a, target_sum)

    # --------------------------------------------------------------
    # bookkeeping
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # Adam hyper‑parameters
    m = np.zeros_like(a)
    v = np.zeros_like(a)
    beta1 = 0.9
    beta2 = 0.999
    eps_adam = 1e-8
    step0 = 0.8            # initial (effective) step size
    step_decay = 4e-4      # analogous to the reference code

    # soft‑max temperature
    beta = 0.5
    beta_growth = 0.005
    beta_max = 200.0

    # How often to call the LP refinement (if SciPy available)
    lp_interval = 800      # a few hundred gradient steps between LP solves
    t_mix = 0.7            # mixing weight for the LP‑produced vector

    iteration = 0
    no_improve = 0

    # --------------------------------------------------------------
    # Main optimisation loop
    while time.time() < deadline:
        iteration += 1

        # 1) full self‑convolution and current score
        conv = np.convolve(a, a)                # length 2n‑1
        max_conv = float(conv.max())
        cur_score = max_conv                     # because Σa = √(2n)
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 200 == 0:
                print(f"[{iteration:06d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # 2) soft‑max over convolution entries (smooth surrogate of max)
        beta = min(beta_max, beta + beta_growth)
        w = np.exp(beta * (conv - max_conv))    # shift by max to avoid overflow
        w_sum = w.sum()
        if w_sum == 0.0:                        # under‑flow safe‑guard
            w = np.full_like(conv, 1.0 / conv.size)
        else:
            w /= w_sum

        # 3) gradient of the smoothed max (valid correlation)
        grad = 2.0 * np.correlate(w, a, mode='valid')   # shape (n,)

        # 4) Adam update + projection onto simplex
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)

        # bias‑corrected estimates
        m_hat = m / (1.0 - beta1 ** iteration)
        v_hat = v / (1.0 - beta2 ** iteration)

        step = step0 / (1.0 + iteration * step_decay)
        a_candidate = a - step * (m_hat / (np.sqrt(v_hat) + eps_adam))

        # enforce strict positivity before projection
        a_candidate = np.maximum(a_candidate, eps_min)
        a = _project_to_simplex(a_candidate, target_sum)

        # 5) occasional random mass‑transfer (exploration)
        if np.random.rand() < 0.03:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * (np.random.rand() * 0.15)   # move up to 15 % of source
            a[i] -= delta
            a[j] += delta
            a = np.maximum(a, eps_min)
            a = _project_to_simplex(a, target_sum)

        # 6) Linear‑program refinement (if SciPy is available)
        if _HAS_SCIPY and (iteration % lp_interval == 0):
            # Build the Toeplitz‑like matrix that represents the convolution a⊛b.
            # Row k, column i contains a[i] iff i ≤ k ≤ i+n‑1, otherwise 0.
            rows = []
            cols = []
            data = []
            for i in range(n):
                row_start = i
                row_end = i + n  # exclusive
                # repeat a[i] exactly n times
                rows.extend(range(row_start, row_end))
                cols.extend([i] * n)
                data.extend([a[i]] * n)

            A = _sp.coo_matrix((data, (rows, cols)),
                               shape=(2 * n - 1, n)).tocsr()
            b_ub = np.full(2 * n - 1, max_conv, dtype=float)
            c = -np.ones(n)                     # maximise sum(b)  ⇔ minimise −∑b
            bounds = [(0, None)] * n

            # Solve the LP (highs is fast and reliable for dense problems)
            res = _opt.linprog(c, A_ub=A, b_ub=b_ub,
                               bounds=bounds, method='highs')
            if res.success and res.x.sum() > 0:
                b_opt = res.x
                # Scale to the correct ℓ₁‑norm
                g = b_opt * (target_sum / b_opt.sum())
                # Mix the current iterate with the LP solution
                a = (1.0 - t_mix) * a + t_mix * g
                a = np.maximum(a, eps_min)
                a = _project_to_simplex(a, target_sum)
                # (optional) report LP progress
                lp_score = evaluate_sequence(a.tolist())
                if lp_score < best_score:
                    best_score = lp_score
                    best_seq = a.copy()
                    print(f"[{iteration:06d}] LP IMPROVEMENT score={best_score:.6f}")
            else:
                # If LP fails we simply continue – it is non‑essential.
                pass

        # 7) restart policy to avoid dead‑ends
        if no_improve >= 12000:
            # perturb the best solution with modest Gaussian noise
            noise = np.random.randn(n) * (target_sum * 0.008)
            a = best_seq + noise
            a = np.maximum(a, eps_min)
            a = _project_to_simplex(a, target_sum)
            no_improve = 0
            print(f"[{iteration:06d}] RESTART (stagnation)")

        # occasional progress report
        if iteration % 2000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s best={best_score:.6f}")

    # -----------------------------------------------------------------
    # Final deterministic hill‑climbing phase (tiny random transfers)
    a = best_seq.copy()
    for _ in range(2500):
        i, j = np.random.choice(n, 2, replace=False)
        eps_move = a[i] * 0.01
        if eps_move <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps_move
        cand[j] += eps_move
        cand_score = evaluate_sequence(cand.tolist())
        if cand_score < best_score - 1e-12:
            a = cand
            best_seq = cand.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration} time={total_time:.1f}s best_score={best_score:.6f}")

    # Return a plain Python list, as required by the harness.
    return best_seq.tolist()