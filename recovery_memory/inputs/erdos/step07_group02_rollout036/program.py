import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1. Euclidean projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto {0≤x≤1, Σx = s}."""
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
# 2. Correlation / mismatches
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1−h[i+ℓ])   for ℓ = −(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C₅ for a step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smoothed max (β·log‑sum‑exp) – exact gradient is used in the descent
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Projected gradient descent on the smoothed max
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
            # kernel K_ℓ = w_ℓ + w_{-ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]                       # ℓ = 0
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
# 5. Final SLSQP refinement (high‑β smooth max)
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
            return smooth_max_obj(x, b)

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
# 6. Randomised pair‑balancing with exact line‑search
def random_pair_balancing(h: np.ndarray,
                          cur_val: float,
                          budget_sec: float,
                          rng: np.random.RandomState) -> (np.ndarray, float):
    """Improve h by repeatedly moving mass between a source and a target.
       The source and target are drawn from the sets suggested by the
       derivative of the current worst shift.  For each candidate pair a
       convex piece‑wise‑linear line‑search is performed."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    dx = 2.0 / n
    eps = 1e-12
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        # worst shift and its derivative
        m = mismatches(best_h)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # derivative d_i = 1 - (h_{i+ell}+h_{i-ell})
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

        # try a few random source/target pairs and keep the best improving one
        best_move_val = best_val
        best_move = None
        n_trials = 12
        for _ in range(n_trials):
            src = rng.choice(src_cand)
            tgt = rng.choice(tgt_cand)
            delta_max = min(best_h[src], 1.0 - best_h[tgt])
            if delta_max <= eps:
                continue

            # vector of changes of all shifts per unit Δ
            d_vec = np.zeros_like(m)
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

            # exact line‑search (convex piece‑wise‑linear)
            lo, hi = 0.0, delta_max
            for __ in range(30):
                m1 = lo + (hi - lo) / 3.0
                m2 = hi - (hi - lo) / 3.0
                f1 = np.max(m + m1 * d_vec)
                f2 = np.max(m + m2 * d_vec)
                if f1 < f2:
                    hi = m2
                else:
                    lo = m1
            delta_opt = (lo + hi) / 2.0
            new_val = np.max(m + delta_opt * d_vec) * dx

            if new_val < best_move_val - 1e-13:
                best_move_val = new_val
                best_move = (src, tgt, delta_opt, d_vec)

        if best_move is None:
            break

        src, tgt, delta_opt, _ = best_move
        best_h[src] -= delta_opt
        best_h[tgt] += delta_opt
        best_val = best_move_val

    # final projection (tiny numerical drift may appear)
    best_h = proj_capsimplex(best_h, target_sum)
    return best_h, best_val


# ----------------------------------------------------------------------
# 7. LP‑based global linearised improvement
def lp_local_improve(h: np.ndarray,
                    cur_val: float,
                    budget_sec: float,
                    rng: np.random.RandomState) -> (np.ndarray, float):
    """Linearised min‑max step solved with a linear program."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    rows = 2 * n - 1
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        # current mismatches
        m = mismatches(best_h)                     # length rows
        # build the derivative matrix D (rows × n)
        D = np.empty((rows, n), dtype=float)
        for ell in range(-(n - 1), n):
            ridx = ell + n - 1
            row = D[ridx]
            row[:] = 0.0
            if ell >= 0:
                # first part: 1 - h[i+ell]  for i = 0 … n-ell-1
                row[: n - ell] = 1.0 - best_h[ell:]
                # second part: -h[i-ell]   for i = ell … n-1
                row[ell:] -= best_h[: n - ell]
            else:
                d = -ell
                # first part: 1 - h[i+ell] = 1 - h[i-d]  for i = d … n-1
                row[d:] = 1.0 - best_h[: n - d]
                # second part: -h[i-ell] = -h[i+d]      for i = 0 … n-d-1
                row[: n - d] -= best_h[d:]

        # Linear programme:
        #   minimise   t
        #   subject to D·dx - t ≤ -m
        #   Σ dx = 0
        #   -h ≤ dx ≤ 1‑h
        A_ub = np.hstack([D, -np.ones((rows, 1))])
        b_ub = -m
        A_eq = np.zeros((1, n + 1))
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0])

        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)] + [(0.0, None)]

        c = np.zeros(n + 1)
        c[-1] = 1.0

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs')
        if not res.success:
            break

        dx = res.x[:n]
        t_val = res.x[-1]

        # No improvement in the linearised model → stop
        if t_val >= best_val - 1e-12:
            break

        # Apply the move, re‑project and evaluate the true objective
        cand = best_h + dx
        cand = np.clip(cand, 0.0, 1.0)
        cand = proj_capsimplex(cand, target_sum)
        cand_val = compute_c5(cand)

        if cand_val < best_val - 1e-13:
            best_h, best_val = cand, cand_val
            continue

        # If the raw step was too large, backtrack geometrically
        alpha = 1.0
        improved = False
        while alpha > 1e-4:
            alpha *= 0.5
            cand = best_h + alpha * dx
            cand = np.clip(cand, 0.0, 1.0)
            cand = proj_capsimplex(cand, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < best_val - 1e-13:
                best_h, best_val = cand, cand_val
                improved = True
                break
        if not improved:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Main driver – produces the requested triple (h, C₅, n_points)
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a triple (h_values, c5_bound, n_points) that satisfies the
    Erdős constraints and (hopefully) beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ---------------------------------------------------------
    # 8.1 Discretisation – we stick to the 800‑point grid of the
    #     supplied construction (even, so target_sum = n/2 is integer).
    n = 800
    target_sum = n / 2.0

    # ---------------------------------------------------------
    # 8.2 Warm‑start – interpolate the supplied construction if needed
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False)
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False)
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # ---------------------------------------------------------
    # 8.3 Initial value
    h = init.copy()
    cur_c5 = compute_c5(h)

    # ---------------------------------------------------------
    # 8.4 Split the total budget
    total_budget = float(budget_s)
    t0 = time.time()
    t_grad = total_budget * 0.25
    t_pair = total_budget * 0.25
    t_lp   = total_budget * 0.20

    # ---------------------------------------------------------
    # 8.5 Phase 1 – smooth‑max gradient descent (quick basin finding)
    if t_grad > 1.0:
        h, cur_c5 = smooth_gradient_descent_corrected(h, cur_c5, t_grad, rng)

    # ---------------------------------------------------------
    # 8.6 Phase 2 – randomised pair‑balancing (intensive local search)
    if t_pair > 1.0:
        h, cur_c5 = random_pair_balancing(h, cur_c5, t_pair, rng)

    # ---------------------------------------------------------
    # 8.7 Phase 3 – LP‑based global linearised refinement
    if t_lp > 1.0:
        h, cur_c5 = lp_local_improve(h, cur_c5, t_lp, rng)

    # ---------------------------------------------------------
    # 8.8 Phase 4 – final polishing (short GD + SLSQP)
    t_left = total_budget - (time.time() - start) - 0.5
    if t_left > 1.0:
        # a short continuation of the smoothed‑max GD
        h, cur_c5 = smooth_gradient_descent_corrected(h, cur_c5,
                                                      t_left * 0.5, rng)
        t_left = total_budget - (time.time() - start) - 0.5
        if t_left > 1.0:
            h, cur_c5 = final_slsqp_opt(h, cur_c5, t_left, rng)

    # ---------------------------------------------------------
    # 8.9 Guard against tiny drift and compute final bound
    h = proj_capsimplex(h, target_sum)
    final_c5 = compute_c5(h)

    # ---------------------------------------------------------
    # 8.10 Return the solution
    return h, final_c5, n