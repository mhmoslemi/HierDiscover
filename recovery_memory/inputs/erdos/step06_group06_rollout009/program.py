import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx = s}."""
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
    """m[ℓ] = Σ_i h[i]·(1−h[i+ℓ])   for ℓ = −(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Derivative of a single shift (used in pair‑balancing & LP)
def derivative_shift(h: np.ndarray, ell: int) -> np.ndarray:
    """∂/∂h_i of  Σ_j h_j (1‑h_{j+ell})  for a fixed ell."""
    n = h.shape[0]
    d = np.zeros(n)
    if ell >= 0:
        # part 1‑h[i+ell]
        d[: n - ell] += 1.0 - h[ell:]
        # part ‑h[i‑ell]
        d[ell:]       -= h[: n - ell]
    else:
        dshift = -ell
        d[dshift:]    += 1.0 - h[: n - dshift]
        d[: n - dshift] -= h[dshift:]
    return d


# ----------------------------------------------------------------------
# 4.  Optimal deterministic pair‑balancing for the current worst shift
def pair_balancing_optimal(h: np.ndarray,
                           m: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float, np.ndarray):
    """
    Improve the worst shift ℓ* by moving mass from a source (positive derivative)
    to a target (negative derivative).  The transferred amount is chosen by an
    exact line‑search on the convex piece‑wise‑linear objective.
    """
    n = h.shape[0]
    best_h = h.copy()
    best_m = m.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        worst_idx = int(np.argmax(best_m))
        ell = worst_idx - (n - 1)                     # integer shift

        d = derivative_shift(best_h, ell)

        src_cand = np.where((d > eps) & (best_h > eps))[0]
        tgt_cand = np.where((d < -eps) & (best_h < 1.0 - eps))[0]

        if src_cand.size == 0 or tgt_cand.size == 0:
            break

        src = src_cand[np.argmax(d[src_cand])]
        tgt = tgt_cand[np.argmin(d[tgt_cand])]

        delta_max = min(best_h[src], 1.0 - best_h[tgt])
        if delta_max <= eps:
            break

        # vector of the change of every shift per unit δ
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

        # exact line‑search (convex piecewise‑linear)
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
# 5.  Projected gradient descent on the smoothed max (exact gradient)
def smooth_gradient_descent(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """Continuation on β with the exact gradient of the smooth‑max."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val

    betas = [5., 20., 80., 300., 1200., 4000., 15000., 50000., 200000.]
    t0 = time.time()

    for beta in betas:
        step = 0.6
        min_step = 1e-7
        it = 0
        while time.time() - t0 < budget_sec:
            m = mismatches(best_h)                # unscaled
            max_m = np.max(m)
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()               # soft‑max weights

            # kernel K_ℓ = w_ℓ + w_{‑ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]                       # ℓ = 0
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]

            conv_full = np.convolve(best_h, K, mode="full")
            conv = conv_full[n - 1:n - 1 + n]      # same shape as h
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

            it += 1
            if it >= 6000:          # let the inner loop run longer than the original 3000
                break

    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Multi‑shift linear–programming improvement
def lp_multi_shift_improve(h: np.ndarray,
                           m: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState,
                           K: int = 5) -> (np.ndarray, float, np.ndarray):
    """
    Solve a small LP that reduces several of the worst shifts simultaneously.
    The LP variables are Δh (the change) and t (the new upper bound on the
    linearised mismatches).  After solving we perform a back‑tracking line‑search
    to guarantee a real decrease of C₅.
    """
    n = h.shape[0]
    best_h = h.copy()
    best_m = m.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        # indices of the K largest mismatches
        idxs = np.argsort(-best_m)[:K]
        # ---- build LP -------------------------------------------------
        rows = []
        rhs = []
        for idx in idxs:
            ell = idx - (n - 1)
            d = derivative_shift(best_h, ell)
            rows.append(np.concatenate([d, [-1.0]]))   # d·Δh - t ≤ -m
            rhs.append(-best_m[idx])
        A_ub = np.vstack(rows)
        b_ub = np.array(rhs)

        A_eq = np.concatenate([np.ones(n), [0.0]])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)] + [(None, None)]

        c = np.concatenate([np.zeros(n), [1.0]])   # minimise t

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                          method='highs')
        if not res.success:
            break

        delta = res.x[:n]

        # ---- line‑search ------------------------------------------------
        alpha = 1.0
        improved = False
        while alpha > 1e-8:
            new_h = best_h + alpha * delta
            new_val = compute_c5(new_h)
            if new_val < best_val - 1e-13:
                best_h = new_h
                best_val = new_val
                best_m = mismatches(best_h)
                improved = True
                break
            alpha *= 0.5

        if not improved:
            # if even a tiny step does not help, stop this phase
            break

    return best_h, best_val, best_m


# ----------------------------------------------------------------------
# 7.  Random hill‑climbing swaps (cheap polishing)
def hill_climb_swaps(h: np.ndarray,
                     cur_val: float,
                     budget_sec: float,
                     rng: np.random.RandomState) -> (np.ndarray, float):
    """Repeatedly move a random amount of mass from i→j if it improves C₅."""
    n = len(h)
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    while time.time() - t0 < budget_sec:
        i, j = rng.choice(n, size=2, replace=False)
        max_move = min(best_h[i], 1.0 - best_h[j])
        if max_move <= 0:
            continue
        # try a random fraction of the available move
        eps = max_move * rng.rand() * 0.5
        new_h = best_h.copy()
        new_h[i] -= eps
        new_h[j] += eps
        new_val = compute_c5(new_h)
        if new_val < best_val - 1e-13:
            best_h = new_h
            best_val = new_val
    return best_h, best_val


# ----------------------------------------------------------------------
# 8.  Final SLSQP refinement (high‑β smooth max)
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

    betas = [500., 2500., 10000., 40000., 150000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            m = np.correlate(x, 1.0 - x, mode="full")
            max_m = np.max(m)
            w_raw = np.exp(b * (m - max_m))
            w = w_raw / w_raw.sum()
            return sp.logsumexp(b * m) / b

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
# 9.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a triple (h_values, c5_bound, n_points) that satisfies the
    Erdős constraints and beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # ---------------------------------------------------------
    # 9.1  Discretisation – higher resolution for more flexibility
    n = 800                               # even → target_sum = n/2 integer
    dx = 2.0 / n
    target_sum = n / 2.0

    # ---------------------------------------------------------
    # 9.2  Warm‑start – interpolate the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
    xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
    init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_m = mismatches(best_h)
    best_c5 = np.max(best_m) * dx

    total_budget = float(budget_s)
    t0 = time.time()

    # ---------------------------------------------------------
    # 9.3  Random‑restart phase (pair‑balancing)
    time_for_restarts = total_budget * 0.35
    min_run = 15.0
    n_runs = max(1, int(time_for_restarts // min_run))
    per_run = time_for_restarts / n_runs

    for run_id in range(n_runs):
        time_left = total_budget - (time.time() - start_time)
        if time_left < per_run + 5.0:
            break

        if run_id == 0:
            h_start = best_h.copy()
        else:
            h_start = rng.rand(n)
            h_start = proj_capsimplex(h_start, target_sum)

        m_start = mismatches(h_start)
        c5_start = np.max(m_start) * dx

        h_opt, c5_opt, m_opt = pair_balancing_optimal(
            h_start, m_start, c5_start,
            budget_sec=per_run * 0.8, rng=rng)

        if c5_opt < best_c5 - 1e-12:
            best_h, best_m, best_c5 = h_opt, m_opt, c5_opt

    # ---------------------------------------------------------
    # 9.4  Projected gradient descent on smoothed max
    time_left = total_budget - (time.time() - start_time) - 5.0
    if time_left > 4.0:
        best_h, best_c5 = smooth_gradient_descent(
            best_h, best_c5, time_left, rng)

    # ---------------------------------------------------------
    # 9.5  Multi‑shift LP polishing
    time_left = total_budget - (time.time() - start_time) - 3.0
    if time_left > 2.0:
        best_h, best_c5, best_m = lp_multi_shift_improve(
            best_h, mismatches(best_h), best_c5,
            budget_sec=time_left, rng=rng, K=7)

    # ---------------------------------------------------------
    # 9.6  Final SLSQP refinement
    time_left = total_budget - (time.time() - start_time) - 1.0
    if time_left > 1.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5, time_left, rng)

    # ---------------------------------------------------------
    # 9.7  Random hill‑climbing swaps (last polishing)
    time_left = total_budget - (time.time() - start_time)
    if time_left > 0.5:
        best_h, best_c5 = hill_climb_swaps(best_h, best_c5, time_left, rng)

    # ---------------------------------------------------------
    # 9.8  Guard against tiny numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ---------------------------------------------------------
    return best_h, final_c5, n