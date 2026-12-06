import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σ x = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of vector v onto {0 ≤ x ≤ 1, Σ x = s}.
    Simple bisection on the Lagrange multiplier.
    """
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
# 2. Full (non‑cyclic) correlation h ⋆ (1‑h)
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full (non‑cyclic) correlation  h ⋆ (1‑h)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C₅ for a step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smooth‑max (β·log‑sum‑exp) – exact gradient is used in the descent
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Projected gradient descent on the smoothed max
def smooth_gradient_descent(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Continuation on β with the exact gradient of the smooth‑max.
    No hard iteration limit – runs until the time budget expires.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val

    # schedule of increasing β (more aggressive toward the true max)
    betas = [5., 20., 80., 300., 1200., 4000., 15000., 50000., 200000., 500000.]
    t0 = time.time()

    for beta in betas:
        step = 0.6
        min_step = 1e-8
        while time.time() - t0 < budget_sec:
            m = mismatches(best_h)
            max_m = np.max(m)

            # weights for the smoothed max
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()

            # kernel K_ℓ = w_ℓ + w_{‑ℓ}
            k = np.empty(n, dtype=best_h.dtype)
            k[0] = w[n - 1]                     # ℓ = 0
            # ℓ = 1 … n‑1
            k[1:] = w[n:] + w[n - 2::-1]

            # convolution h * K (full) → take the central n entries
            conv_full = np.convolve(best_h, k, mode="full")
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
    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Exact derivative of every shift for a single index
def derivative_vec_i(h: np.ndarray, i: int) -> np.ndarray:
    """
    Return the vector d_i[ℓ] = ∂ m_ℓ / ∂ h_i   (ℓ = -(n‑1)…+(n‑1)).
    Non‑cyclic shifts, exactly as used in ``mismatches``.
    """
    n = h.shape[0]
    dv = np.empty(2 * n - 1, dtype=h.dtype)
    for ell in range(-n + 1, n):
        term = 0.0
        idx_plus = i + ell
        if 0 <= idx_plus < n:
            term += 1.0 - h[idx_plus]
        idx_minus = i - ell
        if 0 <= idx_minus < n:
            term -= h[idx_minus]
        dv[ell + n - 1] = term
    return dv


# ----------------------------------------------------------------------
# 6. Random pair‑balancing (stochastic hill‑climbing)
def random_pair_balancing(h: np.ndarray,
                          cur_val: float,
                          budget_sec: float,
                          rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Stochastic moves: pick random source / target and perform an exact
    line‑search.  Accepts the move only if it strictly improves the current
    max‑overlap.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    dx = 2.0 / n
    eps = 1e-12
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        i = rng.randint(n)
        j = rng.randint(n - 1)
        if j >= i:
            j += 1
        if best_h[i] <= eps or best_h[j] >= 1.0 - eps:
            continue

        d_i = derivative_vec_i(best_h, i)
        d_j = derivative_vec_i(best_h, j)
        d_vec = d_j - d_i

        delta_max = min(best_h[i], 1.0 - best_h[j])
        if delta_max <= eps:
            continue

        lo, hi = 0.0, delta_max
        m = mismatches(best_h)
        for _ in range(30):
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

        if new_val < best_val - 1e-13:
            best_h[i] -= delta_opt
            best_h[j] += delta_opt
            best_val = new_val
    best_h = proj_capsimplex(best_h, target_sum)
    return best_h, best_val


# ----------------------------------------------------------------------
# 7. Enhanced deterministic pair‑balancing (multiple worst shifts, more candidates)
def enhanced_pair_balancing_extended(h: np.ndarray,
                                     cur_val: float,
                                     budget_sec: float,
                                     rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Deterministic improvement that examines a few of the worst shifts
    (instead of only the single worst) and a larger set of source/target
    candidates.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    dx = 2.0 / n
    eps = 1e-12
    t0 = time.time()

    top_k_src = 10          # number of source candidates examined
    top_k_tgt = 10          # number of target candidates examined
    worst_shifts = 3        # how many of the worst shifts are considered

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)
        # indices of the `worst_shifts` largest mismatches
        worst_idx_list = np.argsort(m)[-worst_shifts:]

        improved = False
        best_move_val = best_val
        best_move = None

        for worst_idx in worst_idx_list:
            ell = worst_idx - (n - 1)                 # shift of this worst overlap
            # derivative of this shift w.r.t h
            d = np.zeros(n, dtype=best_h.dtype)
            if ell >= 0:
                d[: n - ell] += 1.0 - best_h[ell:]
                d[ell:]       -= best_h[: n - ell]
            else:
                dshift = -ell
                d[dshift:]    += 1.0 - best_h[: n - dshift]
                d[: n - dshift] -= best_h[dshift:]

            src_all = np.where((d > eps) & (best_h > eps))[0]
            tgt_all = np.where((d < -eps) & (best_h < 1.0 - eps))[0]
            if src_all.size == 0 or tgt_all.size == 0:
                continue

            src_idx = src_all[np.argsort(-d[src_all])][:top_k_src]
            tgt_idx = tgt_all[np.argsort(d[tgt_all])][:top_k_tgt]

            # pre‑compute derivative vectors for these candidates
            d_src = {i: derivative_vec_i(best_h, i) for i in src_idx}
            d_tgt = {j: derivative_vec_i(best_h, j) for j in tgt_idx}

            for i in src_idx:
                for j in tgt_idx:
                    if i == j:
                        continue
                    d_vec = d_tgt[j] - d_src[i]
                    delta_max = min(best_h[i], 1.0 - best_h[j])
                    if delta_max <= eps:
                        continue
                    lo, hi = 0.0, delta_max
                    for _ in range(30):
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
                        best_move = (i, j, delta_opt)

        if best_move is not None:
            i, j, delta_opt = best_move
            best_h[i] -= delta_opt
            best_h[j] += delta_opt
            best_val = best_move_val
            improved = True

        if not improved:
            break

    best_h = proj_capsimplex(best_h, target_sum)
    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Linearised global step (LP on the linearised max‑overlap)
def linearised_lp_step(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """
    One global move obtained by solving a linear programme that
    linearises the max‑overlap around the current point.
    """
    n = h.shape[0]
    dx = 2.0 / n
    t0 = time.time()
    best_h = h.copy()
    best_val = cur_val

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)                     # shape (2n-1,)

        # ----------------  build the Jacobian matrix J  -----------------
        # J[ell, i] = ∂ m_ell / ∂ h_i
        J = np.empty((2 * n - 1, n), dtype=np.float64)
        # ell >= 0
        for ell in range(n):
            idx = ell + n - 1
            r = n - ell
            if r > 0:
                J[idx, :r] = 1.0 - best_h[ell:]
                J[idx, ell:] -= best_h[:r]
            else:
                J[idx, :] = 0.0
        # ell < 0
        for ell in range(-n + 1, 0):
            idx = ell + n - 1
            shift = -ell
            r = n - shift
            if r > 0:
                J[idx, shift:] = 1.0 - best_h[:r]
                J[idx, :r] -= best_h[shift:]
            else:
                J[idx, :] = 0.0

        # ------------------------  LP  ---------------------------------
        # variables: Δh_0 … Δh_{n‑1},   t
        c = np.concatenate([np.zeros(n), [1.0]])           # minimise t

        A_ub = np.hstack([J, -np.ones((2 * n - 1, 1))])     # J·Δh - t ≤ -m
        b_ub = -m

        A_eq = np.concatenate([np.ones((1, n)), np.zeros((1, 1))], axis=1)
        b_eq = np.array([0.0])

        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)] + [(None, None)]

        # solve
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds, method='highs')
        if not res.success:
            break

        delta = res.x[:n]
        t_opt = res.x[-1]
        current_max = np.max(m)

        # if the linearised optimum does not improve the true max, stop
        if t_opt >= current_max - 1e-12:
            break

        # back‑track line‑search (full step first)
        new_h = best_h + delta
        new_h = proj_capsimplex(new_h, n / 2.0)
        new_val = compute_c5(new_h)

        if new_val < best_val - 1e-13:
            best_h, best_val = new_h, new_val
            continue

        improved = False
        for alpha in [0.5, 0.25, 0.1, 0.05]:
            cand = best_h + alpha * delta
            cand = proj_capsimplex(cand, n / 2.0)
            cand_val = compute_c5(cand)
            if cand_val < best_val - 1e-13:
                best_h, best_val = cand, cand_val
                improved = True
                break
        if not improved:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 9. SLSQP polishing (high‑β smooth max)
def sum_constraint(x, target):
    return np.sum(x) - target


def final_slsqp_opt(h: np.ndarray,
                    cur_val: float,
                    budget_sec: float,
                    rng: np.random.RandomState) -> (np.ndarray, float):
    """A brief SLSQP run on the smooth‑max with increasing β."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    betas = [500., 2500., 10000., 40000., 120000., 300000.]

    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target_sum,)},)

        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 2500,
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
# 10. Main driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Optimise the step‑function h and return a bound C₅.
    The pipeline is:
        * several cheap start points,
        * quick smoothed‑max GD for each,
        * pick the best,
        * long GD,
        * deterministic multi‑shift pair‑balancing,
        * one global linearised LP move,
        * brief simulated‑annealing hill‑climbing,
        * final SLSQP polishing.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()
    total_budget = float(budget_s)

    # --------------------------------------------------------------
    # discretisation (use 800 points – a good trade‑off between speed
    # and resolution; the record was obtained with the same n)
    n = 800
    dx = 2.0 / n
    target_sum = n / 2.0

    # --------------------------------------------------------------
    # warm start from the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # --------------------------------------------------------------
    # generate a few diverse starts
    candidates = [init]

    # random start
    candidates.append(proj_capsimplex(rng.rand(n), target_sum))

    # cosine start (helps to explore a different basin)
    xs = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
    cos_start = (np.cos(np.pi * xs) + 1.0) * 0.5
    candidates.append(proj_capsimplex(cos_start, target_sum))

    # simple half‑interval step function
    step_start = np.zeros(n)
    step_start[: n // 2] = 1.0
    candidates.append(step_start)                     # already satisfies the sum

    # triangular shape (more mass in the centre)
    tri = np.clip(1.0 - np.abs(np.linspace(-1.0, 1.0, n)), 0.0, 1.0)
    candidates.append(proj_capsimplex(tri, target_sum))

    best_h = None
    best_val = np.inf

    # --------------------------------------------------------------
    # quick scan of all starts (about 15 % of total budget)
    scan_budget = total_budget * 0.15
    per_start = scan_budget / len(candidates)
    for cand in candidates:
        if time.time() - start_time > total_budget - 5.0:
            break
        h = cand.copy()
        cur_val = compute_c5(h)
        h, cur_val = smooth_gradient_descent(h, cur_val, per_start * 0.6, rng)
        # a few cheap random moves may already help
        h, cur_val = random_pair_balancing(h, cur_val, per_start * 0.2, rng)
        val = compute_c5(h)
        if val < best_val:
            best_h, best_val = h, val

    # fallback (should never happen)
    if best_h is None:
        best_h = init.copy()
        best_val = compute_c5(best_h)

    # --------------------------------------------------------------
    # main refinement – allocate the remaining time
    elapsed = time.time() - start_time
    remaining = total_budget - elapsed - 0.5   # safety margin
    if remaining <= 0.5:
        return best_h, best_val, n

    # 1) long smooth‑max gradient descent (≈45 % of the rest)
    t_grad = remaining * 0.45
    best_h, best_val = smooth_gradient_descent(best_h, best_val, t_grad, rng)

    # 2) deterministic multi‑shift pair‑balancing (≈25 %)
    t_pair = remaining * 0.25
    best_h, best_val = enhanced_pair_balancing_extended(best_h, best_val, t_pair, rng)

    # 3) one global LP linearised step (≈15 %)
    t_lp = remaining * 0.15
    best_h, best_val = linearised_lp_step(best_h, best_val, t_lp, rng)

    # 4) brief simulated‑annealing hill‑climbing (≈10 %)
    t_sa = remaining * 0.10
    best_h, best_val = random_pair_balancing(best_h, best_val, t_sa, rng)

    # 5) final SLSQP polishing (use whatever time is left)
    elapsed = time.time() - start_time
    remaining = total_budget - elapsed - 0.5
    if remaining > 1.0:
        best_h, best_val = final_slsqp_opt(best_h, best_val, remaining, rng)

    # final projection and exact bound
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n