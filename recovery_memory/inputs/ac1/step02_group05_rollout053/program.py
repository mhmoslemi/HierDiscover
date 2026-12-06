"""
Propose a step‑function (non‑negative list) whose ℓ∞‑convolution bound is
as small as possible.  

The algorithm works in three stages:

1️⃣ **Adam‑gradient descent with a p‑norm surrogate** – a smooth approximation
   of the max‑convolution is minimised.  The surrogate exponent `p` grows
   from a modest value to a large one, turning the objective into an
   increasingly sharp approximation of the true ℓ∞‑norm.  After each
   gradient step the iterate is projected onto the simplex
   `{x≥0, Σx = √(2·n)}` to keep the evaluation function invariant.

2️⃣ **Linear‑programming refinement** – for the current iterate `f`,
   we solve  

        maximise   Σ g_j
        subject to g ≥ 0,  (f * g)_k ≤ M   for all k,

   where `M = max_k (f * f)_k`.  The LP finds a direction `g` that spreads
   the mass while keeping the convolution below the current worst value.
   After scaling `g` to the correct ℓ₁‑norm we take a convex combination  
   `f ← (1‑t)·f + t·g` (with `t≈0.5`) and repeat this refinement a few
   times.

3️⃣ **Hill‑climbing** – cheap random mass‑transfer moves are accepted when
   they improve the true score.  This polishes the solution until the
   time budget expires.

All steps respect the non‑negativity constraint and keep the total
mass constant, so the final score equals the maximum entry of the
self‑convolution.  The routine returns the best sequence found before
the allotted 1000 s are exhausted.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of v onto {x≥0, Σx = z}."""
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
    # re‑normalise to hit the target sum exactly (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    ``evaluate_sequence`` within the time budget.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a safety margin for clean termination
    deadline = start_time + budget_s - 2.0

    # ------------------------------------------------------------------
    # Initialise sequence ------------------------------------------------
    if "height_sequence_1" in globals():
        base = np.asarray(height_sequence_1, dtype=float)
        n = base.size
        a = base.copy()
    else:
        n = 2500                     # a reasonably large size
        a = np.random.rand(n)

    # Normalise to the invariant ℓ1‑norm √(2·n)
    target_sum = math.sqrt(2.0 * n)
    a = np.maximum(a, 0.0)
    s = a.sum()
    a = a * (target_sum / s) if s > 0 else np.full(n, target_sum / n)

    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # 1️⃣ Adam‑gradient descent with p‑norm surrogate --------------------
    m = np.zeros_like(a)        # first moment
    v = np.zeros_like(a)        # second moment
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    lr0 = 0.10
    iteration = 0
    p = 4.0                     # start exponent
    p_max = 120.0
    # increase p roughly linearly over the allotted gradient steps
    p_increment = (p_max - p) / 150_000

    # reserve ~300 s for the gradient phase; the rest is for LP + hill‑climb
    while time.time() < deadline - 300.0:
        iteration += 1

        # convolution and surrogate weights
        b = np.convolve(a, a)               # length 2n‑1
        w = np.power(b + 1e-12, p - 1.0)    # b^{p‑1}
        # gradient of (∑ b^p)^{1/p}
        grad = 2.0 * p * np.correlate(w, a, mode='valid')

        # Adam update
        lr = lr0 / (1.0 + iteration * 1e-5)
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** iteration)
        v_hat = v / (1.0 - beta2 ** iteration)
        a_candidate = a - lr * m_hat / (np.sqrt(v_hat) + eps)

        # project back onto the simplex (keeps Σa = √(2·n))
        a = _project_to_simplex(a_candidate, target_sum)

        # occasional random mass‑transfer for extra exploration
        if np.random.rand() < 0.06:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * np.random.rand() * 0.12
            a[i] -= delta
            a[j] += delta
            a = _project_to_simplex(a, target_sum)

        # record progress every few thousand iterations
        if iteration % 2000 == 0:
            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score - 1e-9:
                best_score = cur_score
                best_seq = a.copy()
                print(f"[{iteration:06d}] NEW BEST (grad) score={best_score:.6f}")
            else:
                print(f"[{iteration:06d}] grad iter, cur={cur_score:.6f}")

        # increase p slowly – makes the surrogate sharper over time
        if p < p_max:
            p += p_increment

    # ------------------------------------------------------------------
    # 2️⃣ LP refinement (repeat until time runs out) --------------------
    lp_iter = 0
    while time.time() < deadline - 100.0:
        lp_iter += 1

        # current worst convolution value
        M = np.convolve(a, a).max()

        # Build the full convolution matrix A (shape (2n‑1, n)):
        # each row k contains a shifted copy of `a`
        col = np.concatenate([a, np.zeros(n - 1)])
        row = np.concatenate([a[:1], np.zeros(n - 1)])
        A = toeplitz(col, row)            # dense (2n‑1) × n matrix

        # Linear programme: maximise Σ g_j  subject to  A·g ≤ M , g ≥ 0
        c = -np.ones(n)                   # minimise -Σ g_j  == maximise Σ g_j
        bounds = [(0, None)] * n
        res = linprog(
            c,
            A_ub=A,
            b_ub=np.full(2 * n - 1, M),
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            print(f"[LP {lp_iter}] LP failed (status={res.status}); aborting LP phase.")
            break

        g0 = res.x
        s0 = g0.sum()
        if s0 <= 0:
            print(f"[LP {lp_iter}] Trivial LP solution; aborting.")
            break

        # Rescale to the required ℓ1‑norm
        g = g0 * (target_sum / s0)

        # Convex combination – move halfway towards the LP direction
        t = 0.5
        a = (1.0 - t) * a + t * g
        a = _project_to_simplex(a, target_sum)

        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-10:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[LP {lp_iter}] NEW BEST score={best_score:.6f}  (M={M:.6f})")
        else:
            print(f"[LP {lp_iter}] no improvement, cur={cur_score:.6f}")

        # stop early if we already spent most of the budget
        if time.time() > deadline - 20.0:
            break

    # ------------------------------------------------------------------
    # 3️⃣ Hill‑climbing fine‑tuning --------------------------------------
    hill_iter = 0
    while time.time() < deadline:
        hill_iter += 1
        i, j = np.random.choice(n, 2, replace=False)
        eps_move = a[i] * 0.01          # shift 1 % of source mass
        if eps_move <= 0.0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps_move
        a_candidate[j] += eps_move
        cand_score = evaluate_sequence(a_candidate.tolist())
        if cand_score < best_score - 1e-12:
            a = a_candidate
            best_seq = a_candidate.copy()
            best_score = cand_score
            if hill_iter % 500 == 0:
                print(f"[Hill {hill_iter}] NEW BEST score={best_score:.6f}")

    total_time = time.time() - start_time
    print(f"[DONE] total_time={total_time:.1f}s, best_score={best_score:.6f}, n={n}")

    # Return a plain Python list as required by the harness
    return best_seq.tolist()