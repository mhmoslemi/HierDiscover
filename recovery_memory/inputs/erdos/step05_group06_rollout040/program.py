import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
from typing import Tuple

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx = s}."""
    lo = -np.max(v) - 1.0          # certainly too low
    hi =  np.max(v) + 1.0          # certainly too high
    for _ in range(60):
        lam = (lo + hi) * 0.5
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) * 0.5, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2. Correlation / mismatches
def mismatches(h: np.ndarray) -> np.ndarray:
    """Vector m[ℓ] = Σ_i h_i·(1‑h_{i+ℓ})   for ℓ = -(n‑1)…(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smooth surrogate (log‑sum‑exp) together with its gradient
def smooth_obj_and_grad(h: np.ndarray, beta: float) -> Tuple[float, np.ndarray]:
    """
    Returns (φβ(h), ∇φβ(h)) where
        φβ(h) = (1/β)·log Σℓ exp(β·mℓ(h))
    and mℓ are the mismatches.
    """
    n = h.shape[0]
    m = mismatches(h)                     # length 2n‑1
    # stable log‑sum‑exp
    beta_m = beta * m
    logZ = sp.logsumexp(beta_m)
    w = np.exp(beta_m - logZ)             # weights, sum to 1

    # value
    val = logZ / beta

    # gradient: Σℓ wℓ·(1‑h_{i+ℓ}‑h_{i‑ℓ})
    grad = np.zeros(n, dtype=np.float64)
    for idx, shift in enumerate(range(-(n - 1), n)):
        weight = w[idx]
        # the constant “+1” part
        grad += weight
        if shift >= 0:
            grad[: n - shift] -= weight * h[shift:]
            grad[shift:]      -= weight * h[: n - shift]
        else:
            s = -shift
            grad[s:]          -= weight * h[: n - s]
            grad[: n - s]     -= weight * h[s:]
    return val, grad


# ----------------------------------------------------------------------
# 4. Pairwise hill‑climbing (same idea as the original code but kept)
def pairwise_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, float]:
    """Move whole pairs for the current worst shift."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h, best_val = h.copy(), cur_val
    cur_h, cur_val = h.copy(), cur_val
    t0 = time.time()
    step = 0.05

    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        max_idx = int(np.argmax(m))
        shift = max_idx - (n - 1)          # ℓ*

        # special case ℓ=0  – just move mass between the two extreme points
        if shift == 0:
            src = int(np.argmin(cur_h))
            dst = int(np.argmax(cur_h))
            max_delta = min(step, cur_h[src], 1.0 - cur_h[dst])
            if max_delta <= 0.0:
                step *= 0.9
                continue
            delta = rng.rand() * max_delta
            trial = cur_h.copy()
            trial[src] -= delta
            trial[dst] += delta
            val = compute_c5(trial)
            if val < cur_val - 1e-13:
                cur_h, cur_val = trial, val
                if val < best_val:
                    best_h, best_val = trial.copy(), val
                step = min(0.2, step * 1.05)
            else:
                step *= 0.93
            continue

        # indices forming a valid pair for this shift
        if shift > 0:
            start, end = 0, n - shift
        else:
            start, end = -shift, n
        valid = np.arange(start, end)
        pair_sums = cur_h[valid] + cur_h[valid + shift]

        src = valid[int(np.argmin(pair_sums))]
        dst = valid[int(np.argmax(pair_sums))]
        if src == dst:
            step *= 0.9
            continue
        src2 = src + shift
        dst2 = dst + shift

        max_delta = min(step,
                        cur_h[src],
                        cur_h[src2],
                        1.0 - cur_h[dst],
                        1.0 - cur_h[dst2])
        if max_delta <= 0.0:
            step *= 0.9
            continue
        delta = rng.rand() * max_delta

        trial = cur_h.copy()
        trial[src]  -= delta
        trial[src2] -= delta
        trial[dst]  += delta
        trial[dst2] += delta

        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)

        val = compute_c5(trial)
        if val < cur_val - 1e-13:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.2, step * 1.07)
        else:
            step *= 0.95
    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Linear‑programming refinement (first‑order model)
def lp_refine(
    h: np.ndarray,
    cur_val: float,
    time_budget: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, float]:
    """
    One‑shot LP that minimises an affine approximation of the max‑overlap.
    Returns a (possibly) improved h and its true C5.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h, best_val = h.copy(), cur_val
    start = time.time()

    # Build the gradient matrix g[ℓ,i] = ∂m_ℓ/∂h_i
    #   g_ℓ = 1 - (h_{i+ℓ}+h_{i-ℓ})
    grads = np.empty((2 * n - 1, n), dtype=np.float64)
    for idx, shift in enumerate(range(-(n - 1), n)):
        g = np.ones(n)
        if shift >= 0:
            g[: n - shift] -= h[shift:]
            g[shift:] -= h[: n - shift]
        else:
            s = -shift
            g[s:] -= h[: n - s]
            g[: n - s] -= h[s:]
        grads[idx] = g

    m = mismatches(best_h)                 # current mismatches

    # Build LP:   min t
    #   s.t.  m_ℓ + g_ℓ·Δ ≤ t   (∀ℓ)
    #         Σ Δ_i = 0
    #         -h_i ≤ Δ_i ≤ 1‑h_i
    #         t ≥ 0
    A_ub = np.hstack([grads, -np.ones((2 * n - 1, 1))])   # shape (2n‑1, n+1)
    b_ub = -m
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = np.array([0.0])

    bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)] + [(0.0, None)]

    c = np.concatenate([np.zeros(n), [1.0]])               # minimise t

    # Solve the LP once; if it reports improvement we accept it.
    res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method='highs')
    if not res.success:
        return best_h, best_val

    delta = res.x[:n]                     # suggested move
    # back‑track line search (α ∈ {1,½,¼,…})
    alpha = 1.0
    while alpha > 1e-6 and time.time() - start < time_budget:
        trial = best_h + alpha * delta
        val = compute_c5(trial)
        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            break
        alpha *= 0.5
    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Main optimisation driver
def run(seed: int = 42,
        budget_s: int = 1000,
        **kwargs) -> Tuple[np.ndarray, float, int]:
    """
    Returns (h_values, c5_bound, n_points).
    The routine first smoothes the max‑overlap objective with SLSQP,
    then performs a first‑order LP refinement and finally a short
    pairwise hill‑climb.  All phases respect the constraints
        0 ≤ h_i ≤ 1,
        Σ h_i = n/2 .
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 6.1  Working discretisation – 500 points (still fast)
    n = 500                     # even,  dx = 0.004
    target_sum = n / 2.0
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 6.2  Warm start – interpolated version of the supplied construction.
    init = np.asarray(initial_h_values, dtype=float)   # supplied globally
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 6.3  Smooth optimisation (log‑sum‑exp) with analytic gradient.
    #       Allocate up to 25 % of the total budget.
    time_for_slsqp = min(budget_s * 0.25, 250.0)
    betas = [15., 40., 120., 350., 1000., 3000., 8000., 20000.]
    for beta in betas:
        if time.time() - start_time > budget_s - time_for_slsqp:
            break

        def fun(x):
            val, grad = smooth_obj_and_grad(x, beta)
            return val, grad

        cons = ({'type': 'eq',
                 'fun': lambda x: np.sum(x) - target_sum,
                 'jac': lambda x: np.ones_like(x)},)

        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 2500,
                'ftol': 1e-12,
                'disp': False}
        res = opt.minimize(fun,
                           best_h,
                           method='SLSQP',
                           jac=True,
                           bounds=bounds,
                           constraints=cons,
                           options=opts)
        if res.success:
            cand = proj_capsimplex(res.x, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < best_c5:
                best_h, best_c5 = cand, cand_val

    # --------------------------------------------------------------
    # 6.4  Linear‑programming refinement (first‑order model)
    #       Give it about 30 % of the remaining time.
    remaining = max(0.0, budget_s - (time.time() - start_time) - 30.0)
    if remaining > 20.0:
        lp_budget = remaining * 0.30
        best_h, best_c5 = lp_refine(best_h, best_c5, lp_budget, rng)

    # --------------------------------------------------------------
    # 6.5  Pairwise hill‑climbing – quick polishing
    remaining = max(0.0, budget_s - (time.time() - start_time) - 5.0)
    if remaining > 5.0:
        best_h, best_c5 = pairwise_hill_climb(best_h, best_c5,
                                              remaining, rng)

    # --------------------------------------------------------------
    # 6.6  Random‑restart exploration (very cheap, if time left)
    while time.time() - start_time < budget_s - 5.0:
        # use a tiny budget (≈ 6 s) per restart
        chunk = min(7.0, budget_s - (time.time() - start_time) - 5.0)
        if chunk < 5.0:
            break
        # binary random start with the correct total mass
        h0 = np.zeros(n)
        ones = rng.choice(n, size=n // 2, replace=False)
        h0[ones] = 1.0
        cur = compute_c5(h0)
        # a short pairwise hill‑climb
        h1, val1 = pairwise_hill_climb(h0, cur, chunk, rng)
        if val1 < best_c5:
            best_h, best_c5 = h1, val1

    # --------------------------------------------------------------
    # 6.7  Final feasibility check
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    return best_h, final_c5, n