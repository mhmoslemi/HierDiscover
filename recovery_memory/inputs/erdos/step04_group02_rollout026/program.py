import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
from typing import Tuple


# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, sum(x) = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of v onto {0≤x≤1, sum(x)=s} using a short
    bisection on the Lagrange multiplier.
    """
    lo = -np.max(v) - 1.0                # definitely too low
    hi =  np.max(v) + 1.0                # definitely too high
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
# 2. Discrete correlation / mismatches
def mismatches(h: np.ndarray) -> np.ndarray:
    """
    Vector m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = -(n‑1) … (n‑1).
    """
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Sub‑gradient descent for the exact max‑overlap objective
def subgradient_descent(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, float]:
    """
    Sub‑gradient descent on  f(h)=max_ℓ  Σ_i h_i(1‑h_{i+ℓ})
    using the explicit sub‑gradient
        g_j = 1 - h_{j+ℓ*} - h_{j-ℓ*},
    where ℓ* is a shift attaining the current maximum.
    The step size is 0.2/√(t+1) and we project onto the capped simplex
    after every step.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    start = time.time()
    it = 0
    while time.time() - start < budget_sec:
        m = mismatches(cur_h)
        idx = int(np.argmax(m))
        shift = idx - (n - 1)          # ℓ*
        # sub‑gradient
        g = np.ones_like(cur_h)
        if shift >= 0:
            g[: n - shift] -= cur_h[shift:]        # -h_{j+ℓ}
            g[shift:]      -= cur_h[: n - shift]   # -h_{j-ℓ}
        else:
            s = -shift
            g[s:]          -= cur_h[: n - s]       # -h_{j+ℓ}=h_{j-s}
            g[: n - s]     -= cur_h[s:]            # -h_{j-ℓ}=h_{j+s}
        # diminishing step size
        step = 0.2 / np.sqrt(it + 1.0)
        trial = cur_h - step * g
        trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < best_val - 1e-12:
            best_h, best_val = trial.copy(), val
        cur_h = trial
        it += 1
    return best_h, best_val


# ----------------------------------------------------------------------
# 4. Targeted hill‑climbing – attack the worst shift directly
def targeted_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, float]:
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    t0 = time.time()
    step = 0.10
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        idx = int(np.argmax(m))
        shift = idx - (n - 1)                 # true integer shift ℓ

        # choose a feasible ordered pair (src , tgt = src+ℓ)
        if shift >= 0:
            max_i = n - shift
            if max_i <= 0:
                continue
            src = rng.randint(max_i)          # src ∈ [0, n‑ℓ‑1]
            tgt = src + shift
        else:
            s = -shift
            src = rng.randint(s, n)           # src ∈ [s, n‑1]
            tgt = src - s

        max_transfer = min(
            step,
            cur_h[src],          # src must stay ≥0
            1.0 - cur_h[tgt]     # tgt must stay ≤1
        )
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[src] -= delta
        trial[tgt] += delta
        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < cur_val - 1e-12:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.3, step * 1.07)
        else:
            step *= 0.94
    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Linear‑programming refinement
def compute_coefficients(h: np.ndarray) -> np.ndarray:
    """
    Build the matrix A where row ℓ contains the coefficients
    a_i = 1 - h_{i+ℓ} - h_{i-ℓ} (zero outside the array).
    """
    n = h.shape[0]
    m = 2 * n - 1
    A = np.empty((m, n), dtype=float)

    for row, shift in enumerate(range(-n + 1, n)):
        a = np.ones(n)
        if shift >= 0:
            L = n - shift
            if L > 0:
                a[:L] -= h[shift:]       # -h_{i+ℓ}
                a[shift:] -= h[:L]       # -h_{i-ℓ}
        else:
            s = -shift
            L = n - s
            if L > 0:
                a[s:] -= h[:L]           # -h_{i+ℓ}=h_{i-s}
                a[:L] -= h[s:]           # -h_{i-ℓ}=h_{i+s}
        A[row] = a
    return A


def lp_step(cur_h: np.ndarray) -> np.ndarray:
    """
    One linear‑programming improvement step.
    Returns a feasible h with a (weakly) smaller C5.
    """
    n = cur_h.shape[0]
    target_sum = n / 2.0
    A = compute_coefficients(cur_h)            # shape (2n‑1, n)

    m = A.shape[0]
    # inequality: A h  - t ≤ 0    →   [A, -1] * [h; t] ≤ 0
    A_ub = np.hstack([A, -np.ones((m, 1))])
    b_ub = np.zeros(m)

    # equality: Σ h_i = n/2
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = np.array([target_sum])

    # bounds for h_i and t
    bounds = [(0.0, 1.0)] * n + [(0.0, None)]

    # minimise t
    c = np.concatenate([np.zeros(n), [1.0]])

    res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                     A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds,
                     method='highs',
                     options={'presolve': True, 'disp': False})
    if not res.success:
        # fallback – keep the current point
        return cur_h
    new_h = res.x[:n]
    # Clip tiny numerical overshoots and re‑project for safety
    new_h = np.clip(new_h, 0.0, 1.0)
    new_h = proj_capsimplex(new_h, target_sum)
    return new_h


# ----------------------------------------------------------------------
# 6. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs) -> Tuple[np.ndarray, float, int]:
    """
    Returns (h_values, c5_bound, n_points) such that
    0 ≤ h_i ≤ 1,   Σ h_i = n/2   and   C5 is as small as possible.
    The routine tries to beat the reference bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # ------------------------------------------------------------------
    # 6.1  Working discretisation – we stay with 400 points (dx = 0.005)
    n = 400                     # even,  dx = 0.005
    target_sum = n / 2.0

    # ------------------------------------------------------------------
    # 6.2  Warm start – interpolated version of the supplied construction.
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + (2.0 / init.shape[0]) / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + (2.0 / n) / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 6.3  Phase‑1 : deterministic LP‑based refinement of the warm start
    phase1_time = min(250.0, budget_s * 0.25)   # use up to 25 % of the budget
    t0 = time.time()
    lp_iters = 0
    while time.time() - t0 < phase1_time and lp_iters < 60:
        cand_h = lp_step(best_h)
        cand_c5 = compute_c5(cand_h)
        if cand_c5 + 1e-12 < best_c5:
            best_h, best_c5 = cand_h, cand_c5
            # a short sub‑gradient polishing
            sub_budget = min(5.0, phase1_time - (time.time() - t0))
            if sub_budget > 0.5:
                best_h, best_c5 = subgradient_descent(best_h, best_c5, sub_budget, rng)
        else:
            # no improvement → stop early
            break
        lp_iters += 1

    # ------------------------------------------------------------------
    # 6.4  Phase‑2 : random restarts with short sub‑gradient + LP polishing
    remaining = budget_s - (time.time() - start_time) - 30.0   # keep 30 s for final polishing
    min_restart_time = 20.0
    while remaining > min_restart_time:
        # random start (uniform and projected)
        rand_vec = rng.rand(n)
        rand_h = proj_capsimplex(rand_vec, target_sum)

        # short sub‑gradient descent
        sub_time = min(8.0, remaining * 0.4)
        rand_h, rand_c5 = subgradient_descent(rand_h, compute_c5(rand_h), sub_time, rng)

        # LP polishing – a few iterations are enough
        for _ in range(5):
            tmp_h = lp_step(rand_h)
            tmp_c5 = compute_c5(tmp_h)
            if tmp_c5 + 1e-12 < rand_c5:
                rand_h, rand_c5 = tmp_h, tmp_c5
            else:
                break

        if rand_c5 < best_c5:
            best_h, best_c5 = rand_h, rand_c5

        # update remaining time
        remaining = budget_s - (time.time() - start_time) - 30.0

    # ------------------------------------------------------------------
    # 6.5  Phase‑3 : final hill‑climbing on whatever time is left
    leftover = max(0.0, budget_s - (time.time() - start_time) - 5.0)
    if leftover > 5.0:
        best_h, best_c5 = targeted_hill_climb(best_h, best_c5, leftover, rng)

    # ------------------------------------------------------------------
    # 6.6  Final feasibility check
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 6.7  Return the solution
    return best_h, final_c5, n