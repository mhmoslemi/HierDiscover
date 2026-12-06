import time
import numpy as np
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 0.  Helper: projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto {0≤x≤1, Σx=s} via a bisection on the Lagrange multiplier."""
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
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
# 1.  Correlation‑based evaluation
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C₅ for the current discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 2.  Smooth surrogate of the max (log‑sum‑exp) and its gradient
def smooth_obj(h: np.ndarray, beta: float) -> float:
    """Fβ(h) = (1/β)·log∑ℓ exp(β·m[ℓ])  (smooth approximation of max)."""
    m = mismatches(h)
    mmax = np.max(m)
    sumexp = np.sum(np.exp(beta * (m - mmax)))
    return mmax + np.log(sumexp) / beta


def compute_gradient(h: np.ndarray, beta: float) -> np.ndarray:
    """
    Gradient of smooth_obj w.r.t. h.
    Uses the weights w[ℓ] = exp(β·m[ℓ]) / Σ exp(β·m) .
    ∂m[ℓ]/∂h[i] = (1‑h[i+ℓ]) − h[i‑ℓ] .
    """
    n = h.shape[0]
    m = mismatches(h)
    mmax = np.max(m)
    w = np.exp(beta * (m - mmax))
    w_sum = np.sum(w)
    if w_sum == 0.0:
        w = np.ones_like(w) / w.size
    else:
        w /= w_sum

    grad = np.zeros_like(h)

    for shift in range(-n + 1, n):
        idx = shift + n - 1
        weight = w[idx]
        if weight == 0.0:
            continue
        if shift >= 0:
            # (1‑h[i+ℓ]) part
            grad[: n - shift] += weight * (1.0 - h[shift:])
            # –h[i‑ℓ] part
            grad[shift:] -= weight * h[: n - shift]
        else:
            s = -shift
            # (1‑h[i‑s]) part   (i ≥ s)
            grad[s:] += weight * (1.0 - h[: n - s])
            # –h[i+s] part      (i ≤ n‑1‑s)
            grad[: n - s] -= weight * h[s:]
    return grad


# ----------------------------------------------------------------------
# 3.  Step‑size that respects the box constraints
def max_step_allowed(h: np.ndarray, d: np.ndarray) -> float:
    """Largest α ≥ 0 such that 0 ≤ h + α·d ≤ 1 component‑wise."""
    pos = d > 0
    neg = d < 0
    α = np.inf
    if np.any(pos):
        α = min(α, np.min((1.0 - h[pos]) / d[pos]))
    if np.any(neg):
        α = min(α, np.min((-h[neg]) / d[neg]))
    if not np.isfinite(α):
        return 0.0
    return α


# ----------------------------------------------------------------------
# 4.  Local projected gradient descent on the smooth surrogate
def gradient_descent_local(
    h0: np.ndarray,
    target_sum: float,
    time_budget: float,
    rng: np.random.RandomState,
    beta_seq: list,
) -> (np.ndarray, float):
    """
    Multi‑β projected gradient descent starting from `h0`.
    Returns the best (h, C₅) found before the budget expires.
    """
    n = h0.shape[0]
    cur_h = h0.copy()
    best_h = cur_h.copy()
    best_val = compute_c5(cur_h)

    start = time.time()
    for beta in beta_seq:
        inner_iters = 500                     # a generous inner budget
        for _ in range(inner_iters):
            if time.time() - start >= time_budget:
                break

            grad = compute_gradient(cur_h, beta)
            d = -grad
            α_max = max_step_allowed(cur_h, d)
            if α_max <= 0.0:
                break

            # back‑tracking line search on the smooth objective
            cur_obj = smooth_obj(cur_h, beta)
            step_factor = 1.0
            improved = False
            for _ in range(12):
                α = α_max * step_factor
                trial = proj_capsimplex(cur_h + α * d, target_sum)
                trial_obj = smooth_obj(trial, beta)
                if trial_obj < cur_obj - 1e-14:
                    cur_h = trial
                    improved = True
                    break
                step_factor *= 0.5
                if step_factor * α_max < 1e-12:
                    break
            if not improved:          # could not improve for this β
                break

            cur_c5 = compute_c5(cur_h)
            if cur_c5 < best_val:
                best_h, best_val = cur_h.copy(), cur_c5

        if time.time() - start >= time_budget:
            break
    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Greedy descent (polishing of the worst shift)
def greedy_descent(
    h0: np.ndarray,
    target_sum: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """Aggressive movement of mass from a source to a target based on the worst shift."""
    n = h0.shape[0]
    cur_h = h0.copy()
    cur_val = compute_c5(cur_h)
    best_h = cur_h.copy()
    best_val = cur_val
    t0 = time.time()
    step_factor = 1.0

    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        idx = int(np.argmax(m))
        shift = idx - (n - 1)

        # gradient of the worst shift
        if shift >= 0:
            h_right = np.concatenate((cur_h[shift:], np.zeros(shift)))
            h_left = np.concatenate((np.zeros(shift), cur_h[: n - shift]))
        else:
            s = -shift
            h_right = np.concatenate((np.zeros(s), cur_h[: n - s]))
            h_left = np.concatenate((cur_h[s:], np.zeros(s)))
        grad = 1.0 - h_right - h_left

        src_cand = np.where((grad > 1e-12) & (cur_h > 1e-12))[0]
        tgt_cand = np.where((grad < -1e-12) & (cur_h < 1.0 - 1e-12))[0]

        if src_cand.size and tgt_cand.size:
            src = src_cand[np.argmax(grad[src_cand])]
            tgt = tgt_cand[np.argmin(grad[tgt_cand])]
            max_transfer = min(cur_h[src], 1.0 - cur_h[tgt])
            delta = max_transfer * step_factor
            trial = cur_h.copy()
            trial[src] -= delta
            trial[tgt] += delta
        else:
            i, j = rng.randint(n, size=2)
            while i == j or cur_h[i] == 0.0 or cur_h[j] == 1.0:
                i, j = rng.randint(n, size=2)
            max_transfer = min(cur_h[i], 1.0 - cur_h[j])
            delta = max_transfer * step_factor
            trial = cur_h.copy()
            trial[i] -= delta
            trial[j] += delta

        val = compute_c5(trial)

        if val < cur_val - 1e-12:                    # improvement
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step_factor = min(1.0, step_factor * 1.05)
        else:
            step_factor = max(step_factor * 0.70, 0.01)

        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)
            cur_val = compute_c5(cur_h)

    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Linear‑programming refinement (one‑step linearisation of all shifts)
def lp_refine(
    h0: np.ndarray,
    target_sum: float,
    time_budget: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Repeatedly solve a small LP that linearly approximates every shift.
    The LP variables are the changes `d_i` (with Σ d_i = 0) and a scalar `t`
    representing an upper bound on all shifted overlaps.
    """
    cur_h = h0.copy()
    cur_val = compute_c5(cur_h)
    best_h = cur_h.copy()
    best_val = cur_val
    n = cur_h.shape[0]
    start = time.time()

    while time.time() - start < time_budget:
        # ----- build gradient matrix (one row per shift) -----
        grads = np.empty((2 * n - 1, n), dtype=np.float64)
        for shift in range(-n + 1, n):
            grad = np.ones(n, dtype=np.float64)
            if shift >= 0:
                if shift < n:
                    grad[: n - shift] -= cur_h[shift:]
                    grad[shift:]     -= cur_h[: n - shift]
            else:
                s = -shift
                grad[s:]     -= cur_h[: n - s]
                grad[: n - s] -= cur_h[s:]
            grads[shift + n - 1] = grad

        m = mismatches(cur_h)

        # ----- linear programme (variables = d_0..d_{n-1}, t) -----
        N = n
        M = 2 * n - 1
        c = np.zeros(N + 1, dtype=np.float64)
        c[-1] = 1.0                     # minimise t

        # inequality: grad·d - t ≤ -m   (equivalent to m + grad·d ≤ t)
        A_ub = np.empty((M, N + 1), dtype=np.float64)
        A_ub[:, :N] = grads
        A_ub[:, N] = -1.0
        b_ub = -m.astype(np.float64)

        # equality: Σ d_i = 0
        A_eq = np.ones((1, N + 1), dtype=np.float64)
        A_eq[0, N] = 0.0
        b_eq = np.array([0.0])

        # bounds for d_i and t
        bounds = [( -cur_h[i], 1.0 - cur_h[i]) for i in range(N)] + [(None, None)]

        # solve the LP
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                         A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
        if res.status != 0:
            break                         # unable to improve

        d_opt = res.x[:N]
        # line‑search along the direction returned by the LP
        improved = False
        for frac in (1.0, 0.5, 0.25, 0.125):
            trial = proj_capsimplex(cur_h + frac * d_opt, target_sum)
            trial_val = compute_c5(trial)
            if trial_val < cur_val - 1e-12:
                cur_h, cur_val = trial, trial_val
                if trial_val < best_val:
                    best_h, best_val = trial.copy(), trial_val
                improved = True
                break
        if not improved:
            break                         # LP direction does not give a true improvement

    return best_h, best_val


# ----------------------------------------------------------------------
# 7.  Simulated‑annealing refinement
def simulated_annealing(
    h0: np.ndarray,
    target_sum: float,
    time_budget: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Random mass transfers are accepted with Metropolis probability.
    The temperature is linearly cooled from 1e‑3 to 1e‑6.
    """
    cur_h = h0.copy()
    cur_val = compute_c5(cur_h)
    best_h = cur_h.copy()
    best_val = cur_val
    n = cur_h.shape[0]
    start = time.time()

    T_start = 1.0e-3
    T_end   = 1.0e-6
    eps = 1e-12

    while time.time() - start < time_budget:
        # pick a source with some mass and a target with room
        src = rng.randint(n)
        while cur_h[src] <= eps:
            src = rng.randint(n)
        tgt = rng.randint(n)
        while tgt == src or cur_h[tgt] >= 1.0 - eps:
            tgt = rng.randint(n)

        max_transfer = min(cur_h[src], 1.0 - cur_h[tgt])
        if max_transfer <= 0.0:
            continue
        delta = max_transfer * rng.rand()               # random fraction of the allowed transfer

        trial = cur_h.copy()
        trial[src] -= delta
        trial[tgt] += delta

        trial_val = compute_c5(trial)

        # cooling schedule (linear in elapsed time)
        elapsed = time.time() - start
        progress = elapsed / time_budget
        T = T_start * (1.0 - progress) + T_end * progress

        if trial_val < cur_val - 1e-12:
            accept = True
        else:
            # Metropolis rule
            prob = np.exp(-(trial_val - cur_val) / T) if T > 0 else 0.0
            accept = rng.rand() < prob

        if accept:
            cur_h, cur_val = trial, trial_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val

    return best_h, best_val


# ----------------------------------------------------------------------
# 8.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points).

    The driver runs the following stages (all respect the global time budget):
        1. initialise from the supplied construction,
        2. many short projected‑gradient runs on a smooth surrogate,
        3. linear‑programming refinement,
        4. simulated‑annealing,
        5. final greedy polishing,
        6. feasibility clean‑up.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 1. Discretisation (a few hundred points – enough resolution, still fast)
    n = 600                     # < 1 k points – a good trade‑off
    target_sum = n / 2.0        # because ∫₀² h = 1 ⇒ Σh = n/2
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 2. Warm start from the provided construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + (2.0 / init.shape[0]) / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 3. Projected gradient descent with an extended β‑schedule (many restarts)
    remaining = max(0.0, budget_s - (time.time() - start_time) - 30.0)
    gd_budget = remaining * 0.55          # allocate just over half of the remaining time
    gd_start = time.time()
    beta_seq = [5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0,
                1000.0, 2000.0, 5000.0, 10000.0, 20000.0,
                50000.0, 100000.0, 200000.0]

    while time.time() - gd_start < gd_budget - 2.0:
        # occasional use of the current best as a start point
        if rng.rand() < 0.3:
            h0 = best_h.copy()
        else:
            h0 = rng.rand(n)
            h0 = proj_capsimplex(h0, target_sum)

        # budget for this single run (a few seconds)
        run_budget = min(6.0, (gd_budget - (time.time() - gd_start)) / 4.0)
        if run_budget <= 0.0:
            break

        h_loc, c5_loc = gradient_descent_local(h0, target_sum,
                                                run_budget, rng, beta_seq)
        if c5_loc < best_c5 - 1e-12:
            best_h, best_c5 = h_loc, c5_loc

    # --------------------------------------------------------------
    # 4. Linear‑programming refinement (simultaneous improvement of all shifts)
    remaining = max(0.0, budget_s - (time.time() - start_time) - 15.0)
    if remaining > 5.0:
        h_lp, c5_lp = lp_refine(best_h.copy(), target_sum, remaining * 0.4, rng)
        if c5_lp < best_c5:
            best_h, best_c5 = h_lp, c5_lp

    # --------------------------------------------------------------
    # 5. Simulated‑annealing refinement (exploratory random moves)
    remaining = max(0.0, budget_s - (time.time() - start_time) - 10.0)
    if remaining > 5.0:
        h_sa, c5_sa = simulated_annealing(best_h.copy(), target_sum,
                                          remaining * 0.4, rng)
        if c5_sa < best_c5:
            best_h, best_c5 = h_sa, c5_sa

    # --------------------------------------------------------------
    # 6. Final greedy descent polish
    remaining = max(0.0, budget_s - (time.time() - start_time) - 2.0)
    if remaining > 2.0:
        h_fin, c5_fin = greedy_descent(best_h.copy(), target_sum,
                                       remaining, rng)
        if c5_fin < best_c5:
            best_h, best_c5 = h_fin, c5_fin

    # --------------------------------------------------------------
    # 7. Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 8. Return the solution
    return best_h, final_c5, n