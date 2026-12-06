import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Euclidean projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the set {0≤x≤1, Σx = s}."""
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) / 2.0
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) / 2.0, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2.  Correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])   for ℓ = −(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Pair‑balancing (the reference deterministic improvement)
def pair_balancing_optimal(h: np.ndarray,
                           m: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float, np.ndarray):
    """
    Repeatedly improve the current worst shift by moving mass from a
    source (positive derivative) to a target (negative derivative)
    with an exact line‑search.
    """
    n = h.shape[0]
    best_h = h.copy()
    best_m = m.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        worst_idx = int(np.argmax(best_m))
        ell = worst_idx - (n - 1)

        # derivative of that shift
        d = np.zeros(n)
        if ell >= 0:
            d[: n - ell] += 1.0 - best_h[ell:]
            d[ell:]       -= best_h[: n - ell]
        else:
            dshift = -ell
            d[dshift:]    += 1.0 - best_h[: n - dshift]
            d[: n - dshift] -= best_h[dshift:]

        src_cand = np.where((d > eps) & (best_h > eps))[0]
        tgt_cand = np.where((d < -eps) & (best_h < 1.0 - eps))[0]

        if src_cand.size == 0 or tgt_cand.size == 0:
            break

        src = src_cand[np.argmax(d[src_cand])]
        tgt = tgt_cand[np.argmin(d[tgt_cand])]

        delta_max = min(best_h[src], 1.0 - best_h[tgt])
        if delta_max <= eps:
            break

        # change of every shift per unit δ
        d_vec = np.zeros_like(best_m)
        for shift in range(-n + 1, n):
            idx = shift + n - 1
            val = 0.0
            i1 = src + shift
            if 0 <= i1 < n:
                val += best_h[i1]
            i2 = src - shift
            if 0 <= i2 < n:
                val += best_h[i2]
            j1 = tgt + shift
            if 0 <= j1 < n:
                val -= best_h[j1]
            j2 = tgt - shift
            if 0 <= j2 < n:
                val -= best_h[j2]
            d_vec[idx] = val

        # exact line‑search on a convex piece‑wise linear function
        lo, hi = 0.0, delta_max
        for _ in range(30):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            f1 = np.max(best_m + m1 * d_vec)
            f2 = np.max(best_m + m2 * d_vec)
            if f1 < f2:
                hi = m2
            else:
                lo = m1
        delta_opt = (lo + hi) / 2.0

        new_m = best_m + delta_opt * d_vec
        new_val = np.max(new_m) * (2.0 / n)

        if new_val < best_val - 1e-13:
            best_h[src] -= delta_opt
            best_h[tgt] += delta_opt
            best_m = new_m
            best_val = new_val
        else:
            break

    return best_h, best_val, best_m


# ----------------------------------------------------------------------
# 4.  Projected gradient descent on the smoothed max (exact gradient)
def smooth_gradient_descent_corrected(h: np.ndarray,
                                      cur_val: float,
                                      budget_sec: float,
                                      rng: np.random.RandomState) -> (np.ndarray, float):
    """Continuation on β with the exact gradient of the smooth‑max."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val

    betas = [5., 20., 80., 300., 1200., 4000., 15000., 50000.]
    t0 = time.time()

    for beta in betas:
        step = 0.6
        min_step = 1e-7
        it = 0
        while time.time() - t0 < budget_sec:
            it += 1
            m = mismatches(best_h)
            max_m = np.max(m)
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()

            # kernel Kℓ = wℓ + w_{‑ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]                # ℓ = 0
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]

            conv_full = np.convolve(best_h, K, mode="full")
            conv = conv_full[n - 1:n - 1 + n]
            grad = 1.0 - conv

            trial = best_h - step * grad
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target_sum)

            val = compute_c5(trial)

            if val < best_val - 1e-13:
                best_h, best_val = trial, val
                step = min(step * 1.04, 2.0)
            else:
                step = max(step * 0.88, min_step)

            if it >= 3000:
                break

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Final SLSQP optimisation (high‑β smooth max)
def sum_constraint(x, target):
    return np.sum(x) - target


def final_slsqp_opt(h: np.ndarray,
                    cur_val: float,
                    budget_sec: float,
                    rng: np.random.RandomState) -> (np.ndarray, float):
    """A short SLSQP run on the smooth‑max with increasingly large β."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    betas = [500., 2500., 10000., 40000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            return sp.logsumexp(b * mismatches(x)) / b

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target_sum,)},)

        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 1500,
                'ftol': 1e-10,
                'disp': False}

        res = opt.minimize(obj,
                           best_h,
                           method='SLSQP',
                           bounds=bounds,
                           constraints=cons,
                           options=opts)

        if res.success:
            cand = proj_capsimplex(res.x, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < best_val:
                best_h, best_val = cand, cand_val

    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Derivative of a single shift (used by the LP‑descent)
def derivative_for_shift(h: np.ndarray, ell: int) -> np.ndarray:
    """∂/∂h of  mℓ = Σ_i h[i]·(1‑h[i+ℓ]) ."""
    n = h.shape[0]
    g = np.ones(n)
    if ell >= 0:
        g[: n - ell] -= h[ell:]
        g[ell:]       -= h[: n - ell]
    else:
        dshift = -ell
        g[dshift:]    -= h[: n - dshift]
        g[: n - dshift] -= h[dshift:]
    return g


# ----------------------------------------------------------------------
# 7.  LP‑descent (new component)
def lp_descent(h: np.ndarray,
               budget_sec: float,
               rng: np.random.RandomState) -> (np.ndarray, float):
    """
    At each iteration solve a tiny linear programme that finds the
    best feasible direction d that reduces the current maximal shift
    by the largest possible amount ε.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = compute_c5(best_h)
    t0 = time.time()
    eps_tol = 1e-10               # stop when the LP cannot improve any more

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)
        max_m = np.max(m)

        # active shifts – those attaining (or almost attaining) the maximum
        active = np.where(m >= max_m - 1e-12)[0]
        if active.size == 0:
            break

        # build matrix G where G[k, i] = ∂mℓk / ∂h[i]
        G = np.empty((active.size, n), dtype=np.float64)
        for k, idx in enumerate(active):
            ell = idx - (n - 1)
            G[k] = derivative_for_shift(best_h, ell)

        # Linear programme:
        # variables: d_0..d_{n-1}, ε
        # maximise ε  ⇔ minimise -ε
        c = np.zeros(n + 1)
        c[-1] = -1.0

        # bounds for d_i  (box) and ε ≥ 0
        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)] + [(0.0, None)]

        # equality: Σ d_i = 0 (integral stays unchanged)
        A_eq = np.zeros((1, n + 1))
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0])

        # inequality: G·d + ε ≤ 0   for every active shift
        A_ub = np.hstack([G, np.ones((active.size, 1))])
        b_ub = np.zeros(active.size)

        # solve
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds, method='highs')
        if not res.success:
            break

        eps = res.x[-1]
        if eps < eps_tol:
            break

        d = res.x[:n]

        # try a full step first; if it does not improve, back‑off.
        improved = False
        for factor in (1.0, 0.5, 0.25, 0.125):
            trial = best_h + factor * d
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target_sum)
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h = trial
                best_val = val
                improved = True
                break
        if not improved:
            # cannot make progress – exit the LP phase
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 8.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a triple (h_values, c5_bound, n_points) that satisfies the
    Erdős constraints and beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # ---------------------------------------------------------
    # 8.1  Discretisation – we keep n = 600 (the value used in the
    #        reference implementation).  The value is even, therefore the
    #        target integral n/2 is an integer.
    n = 600
    dx = 2.0 / n
    target_sum = n / 2.0

    # ---------------------------------------------------------
    # 8.2  Warm‑start – interpolate the supplied construction if needed
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # ---------------------------------------------------------
    # 8.3  Keep the best solution found so far
    best_h = init.copy()
    best_m = mismatches(best_h)
    best_c5 = np.max(best_m) * dx

    # ---------------------------------------------------------
    # 8.4  Time‑budget handling
    total_budget = float(budget_s)
    t0 = time.time()

    # allocate roughly 70 % to random‑restart / pair‑balancing,
    # 20 % to the new LP phase and the remaining 10 % to polishing.
    polishing_budget = total_budget * 0.10
    lp_budget = total_budget * 0.20
    restart_budget = total_budget - polishing_budget - lp_budget

    min_run_time = 30.0               # seconds per random restart
    remaining = restart_budget
    n_runs = max(1, int(remaining // min_run_time))

    # ---------------------------------------------------------
    # 8.5  Random‑restart loop (including the warm start as first run)
    for run_id in range(n_runs):
        time_left = total_budget - (time.time() - start_time)
        # ensure room for later phases
        if time_left < min_run_time + polishing_budget + lp_budget + 5.0:
            break

        if run_id == 0:
            h_start = best_h.copy()
        else:
            # random feasible start
            h_start = rng.rand(n)
            h_start = proj_capsimplex(h_start, target_sum)

        m_start = mismatches(h_start)
        c5_start = np.max(m_start) * dx

        # deterministic optimal pair‑balancing for the allocated slice
        h_opt, c5_opt, m_opt = pair_balancing_optimal(
            h_start, m_start, c5_start,
            budget_sec=min_run_time, rng=rng)

        if c5_opt < best_c5:
            best_h, best_m, best_c5 = h_opt, m_opt, c5_opt

    # ---------------------------------------------------------
    # 8.6  LP‑descent phase (new component)
    time_left = total_budget - (time.time() - start_time) - polishing_budget - 5.0
    if time_left > 5.0:
        best_h, best_c5 = lp_descent(best_h, time_left, rng)

    # ---------------------------------------------------------
    # 8.7  Refine the current best with projected gradient descent
    time_left = total_budget - (time.time() - start_time) - polishing_budget - 0.5
    if time_left > 1.0:
        best_h, best_c5 = smooth_gradient_descent_corrected(
            best_h, best_c5, time_left, rng)

    # ---------------------------------------------------------
    # 8.8  Final SLSQP refinement (high‑β smooth max)
    time_left = total_budget - (time.time() - start_time) - 0.5
    if time_left > 1.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5, time_left, rng)

    # ---------------------------------------------------------
    # 8.9  Guard against numeric drift and compute the final bound
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ---------------------------------------------------------
    # 8.10  Return the solution
    return best_h, final_c5, n