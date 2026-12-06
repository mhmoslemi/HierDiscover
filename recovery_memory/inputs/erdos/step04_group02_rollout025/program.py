import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
from typing import Tuple

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of v onto {0≤x≤1, Σx = s}.
    Uses a bisection on the Lagrange multiplier.
    """
    lo = -np.max(v) - 1.0          # definitely too low
    hi =  np.max(v) + 1.0          # definitely too high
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
    """Vector m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = -(n‑1)…(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Build the coefficient matrix for the LP (sub‑gradient of each shift)
def build_c_matrix(h: np.ndarray) -> np.ndarray:
    """
    Returns a matrix C with shape (2n‑1, n) where
    C[ℓ + n‑1, i] = 1 - h[i+ℓ] - h[i‑ℓ]  (out‑of‑range entries are zero).
    """
    n = h.shape[0]
    # pad with zeros on both sides – length 3n‑2 – to avoid index checks
    pad = np.concatenate([np.zeros(n - 1), h, np.zeros(n - 1)])
    offset = n - 1
    i = np.arange(n)[:, None]                 # (n,1)
    shifts = np.arange(-(n - 1), n)[None, :]   # (1,2n‑1)

    # forward = h[i+ℓ] (zero outside the original interval)
    forward = pad[(offset + i + shifts).astype(int)]
    # backward = h[i‑ℓ]
    backward = pad[(offset + i - shifts).astype(int)]

    C = 1.0 - forward - backward               # shape (n, 2n‑1)
    return C.T                                 # shape (2n‑1, n)


# ----------------------------------------------------------------------
# 4. One LP step (solve the linearised max‑overlap problem)
def lp_step(h: np.ndarray):
    """
    Solves the linear programme that minimises the worst shifted overlap
    using a first‑order model around the current h.
    Returns (Δ, t_est) where Δ is the feasible change vector and t_est
    the estimated new maximum (both before any back‑tracking).
    """
    n = h.shape[0]
    M = mismatches(h)                 # raw mismatches, length 2n‑1
    C_T = build_c_matrix(h)           # shape (2n‑1, n)

    # Inequalities:  C_T·Δ - t ≤ -M
    A_ub = np.hstack([C_T, -np.ones((2 * n - 1, 1))])
    b_ub = -M

    # Equality: Σ Δ_i = 0  (mass is preserved)
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = np.array([0.0])

    # Objective: minimise t
    c = np.concatenate([np.zeros(n), np.array([1.0])])

    # Variable bounds:   -h_i ≤ Δ_i ≤ 1‑h_i,   t ≥ 0
    var_bounds = [(-h[i], 1.0 - h[i]) for i in range(n)] + [(0.0, None)]

    res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=var_bounds, method='highs')
    if not res.success:
        return None, None, None
    delta = res.x[:n]
    t_est = res.x[-1]
    return delta, t_est, res


# ----------------------------------------------------------------------
# 5. Projected LP‑descent (with back‑tracking)
def lp_optimize(h: np.ndarray,
                cur_val: float,
                budget_sec: float,
                rng: np.random.RandomState) -> Tuple[np.ndarray, float]:
    """
    Repeatedly solves the LP described above and accepts a (possibly
    scaled) step whenever the true C5 decreases.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    start = time.time()
    min_alpha = 0.01            # smallest scaling factor we are willing to try
    while time.time() - start < budget_sec:
        delta, t_est, _ = lp_step(cur_h)
        if delta is None:
            break                     # LP failed → give up

        # try the full step first, then halve until improvement is seen
        alpha = 1.0
        improved = False
        while alpha >= min_alpha:
            trial = cur_h + alpha * delta
            # tiny numerical drift may push a few entries out of [0,1]
            trial = proj_capsimplex(trial, target_sum)
            trial_val = compute_c5(trial)
            if trial_val < cur_val - 1e-12:          # genuine improvement
                cur_h, cur_val = trial, trial_val
                if trial_val < best_val:
                    best_h, best_val = trial.copy(), trial_val
                improved = True
                break
            alpha *= 0.5
        if not improved:          # no progress → stop the LP phase
            break
    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Simple generic hill‑climbing (kept from the original code)
def generic_hill_climb(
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
    step = 0.25
    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_transfer = min(
            step,
            cur_h[i],
            1.0 - cur_h[j]
        )
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < cur_val - 1e-12:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.4, step * 1.03)
        else:
            step *= 0.97
    return best_h, best_val


# ----------------------------------------------------------------------
# 7. Targeted hill‑climbing – attack the worst shift directly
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
        shift = idx - (n - 1)

        # choose a feasible ordered pair (src , tgt = src+ℓ)
        if shift >= 0:
            max_i = n - shift
            if max_i <= 0:
                continue
            src = rng.randint(max_i)
            tgt = src + shift
        else:
            s = -shift
            src = rng.randint(s, n)
            tgt = src - s

        max_transfer = min(
            step,
            cur_h[src],
            1.0 - cur_h[tgt]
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
# 8. Sub‑gradient descent (kept from the original code)
def subgradient_descent(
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
    start = time.time()
    it = 0
    while time.time() - start < budget_sec:
        m = mismatches(cur_h)
        idx = int(np.argmax(m))
        shift = idx - (n - 1)

        g = np.ones_like(cur_h)
        if shift >= 0:
            g[: n - shift] -= cur_h[shift:]
            g[shift:]     -= cur_h[: n - shift]
        else:
            s = -shift
            g[s:]        -= cur_h[: n - s]
            g[: n - s]   -= cur_h[s:]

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
# 9. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs) -> Tuple[np.ndarray, float, int]:
    """
    Returns (h_values, c5_bound, n_points) such that
        0 ≤ h_i ≤ 1,
        Σ h_i = n/2,
        C5 is as small as possible.
    The routine tries to beat the reference bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 9.1 Working discretisation – start with 400 points.
    n = 400                     # even,  dx = 0.005
    target_sum = n / 2.0
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 9.2 Warm start – interpolate the supplied construction.
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 9.3 Heuristic phase (same as the original code)
    generic_budget = budget_s * 0.20
    targeted_budget = budget_s * 0.15
    subgrad_budget = budget_s * 0.10
    best_h, best_c5 = generic_hill_climb(best_h, best_c5, generic_budget, rng)
    best_h, best_c5 = targeted_hill_climb(best_h, best_c5, targeted_budget, rng)
    best_h, best_c5 = subgradient_descent(best_h, best_c5, subgrad_budget, rng)

    # --------------------------------------------------------------
    # 9.4 LP‑descent phase (the new ingredient)
    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed - 5.0)      # keep a few seconds margin
    if remaining > 5.0:
        # main run on the current best point
        best_h, best_c5 = lp_optimize(best_h, best_c5, remaining * 0.6, rng)

        # a few random restarts – they occasionally escape shallow minima
        restart_budget = remaining * 0.4
        n_restarts = max(1, int(restart_budget // 20.0))   # ~20 s per restart
        per_restart = restart_budget / n_restarts
        for _ in range(n_restarts):
            h0 = rng.rand(n)
            h0 = proj_capsimplex(h0, target_sum)
            val0 = compute_c5(h0)
            h1, v1 = lp_optimize(h0, val0, per_restart, rng)
            if v1 < best_c5:
                best_h, best_c5 = h1, v1

    # --------------------------------------------------------------
    # 9.5 Optional refinement on a finer grid (800 points)
    if time.time() - start_time < budget_s - 5.0:
        n2 = 800
        target_sum2 = n2 / 2.0
        xs_old = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n2, endpoint=False) + (2.0 / n2) / 2
        h2 = np.interp(xs_new, xs_old, best_h)
        h2 = np.clip(h2, 0.0, 1.0)
        h2 = proj_capsimplex(h2, target_sum2)

        finer_budget = max(0.0, budget_s - (time.time() - start_time) - 2.0)
        if finer_budget > 2.0:
            h2, c5_2 = subgradient_descent(h2, compute_c5(h2), finer_budget, rng)
            if c5_2 < best_c5:
                best_h, best_c5, n = h2, c5_2, n2

    # --------------------------------------------------------------
    # 9.6 Final feasibility check and return
    final_target_sum = n / 2.0
    best_h = proj_capsimplex(best_h, final_target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n