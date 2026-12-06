import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σ x = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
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

            # weights for the smoothed max
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()

            # kernel K_ℓ = w_ℓ + w_{‑ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]                 # ℓ = 0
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
        opts = {'maxiter': 2000,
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
# 6. Exact derivative of every shift for a single index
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
# 7. Deterministic pair‑balancing (multiple candidates)
def enhanced_pair_balancing(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    dx = 2.0 / n
    eps = 1e-12
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # derivative of the worst shift w.r.t each entry of h
        d = np.zeros(n, dtype=h.dtype)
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
            break

        top_k = min(10, src_all.size, tgt_all.size)   # a bit larger than before
        src_idx = src_all[np.argsort(-d[src_all])][:top_k]
        tgt_idx = tgt_all[np.argsort(d[tgt_all])][:top_k]

        d_src = {i: derivative_vec_i(best_h, i) for i in src_idx}
        d_tgt = {j: derivative_vec_i(best_h, j) for j in tgt_idx}

        improved = False
        best_move_val = best_val
        best_move = None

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
                    best_move = (i, j, delta_opt, d_vec)

        if best_move is not None:
            i, j, delta_opt, _ = best_move
            best_h[i] -= delta_opt
            best_h[j] += delta_opt
            best_val = best_move_val
            improved = True
        if not improved:
            break

    best_h = proj_capsimplex(best_h, target_sum)
    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Random pair‑balancing (stochastic hill‑climbing)
def random_pair_balancing(h: np.ndarray,
                          cur_val: float,
                          budget_sec: float,
                          rng: np.random.RandomState) -> (np.ndarray, float):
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
# 9. Linear‑programming polishing (new)
def build_derivative_matrix(h: np.ndarray) -> np.ndarray:
    """Return the full matrix D_{ℓ,i}=∂m_ℓ/∂h_i."""
    n = h.shape[0]
    D = np.empty((2 * n - 1, n), dtype=np.float64)
    hp = 1.0 - h
    for ell in range(-n + 1, n):
        row = ell + n - 1
        if ell >= 0:
            # plus term for i+ℓ inside the interval
            D[row, :n - ell] = hp[ell:]
            # minus term for i‑ℓ inside the interval
            D[row, ell:] -= h[:n - ell]
        else:
            L = -ell
            D[row, L:] = hp[:n - L]
            D[row, :n - L] -= h[L:]
    return D


def lp_polish(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              step_start: float = 0.05) -> (np.ndarray, float):
    """Sequential linear‑programming refinement."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    step_limit = step_start
    t0 = time.time()
    no_improve = 0

    while time.time() - t0 < budget_sec:
        if step_limit < 1e-8 or no_improve >= 20:
            break

        m = mismatches(best_h)
        D = build_derivative_matrix(best_h)

        # ----- build LP -----
        A_ub = np.hstack([D, -np.ones((2 * n - 1, 1))])      # D·δ - t ≤ -m
        b_ub = -m
        A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])  # Σδ = 0
        b_eq = np.array([0.0])

        lo = np.maximum(-best_h, -step_limit)
        hi = np.minimum(1.0 - best_h, step_limit)
        bounds = [(low, high) for low, high in zip(lo, hi)] + [(0.0, None)]  # t≥0
        c = np.concatenate([np.zeros(n), np.array([1.0])])                # minimise t

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                         A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
        if not res.success:
            step_limit *= 0.5
            no_improve += 1
            continue

        delta = res.x[:n]
        if np.linalg.norm(delta) < 1e-12:
            step_limit *= 0.5
            no_improve += 1
            continue

        # ----- line‑search on the direction -----
        # we keep the step inside the box, therefore scaling does not break feasibility
        lo_a, hi_a = 0.0, 1.0
        best_alpha_val = best_val
        best_alpha = 0.0
        for _ in range(20):
            a1 = lo_a + (hi_a - lo_a) / 3.0
            a2 = hi_a - (hi_a - lo_a) / 3.0
            v1 = compute_c5(best_h + a1 * delta)
            v2 = compute_c5(best_h + a2 * delta)
            if v1 < v2:
                hi_a = a2
                if v1 < best_alpha_val:
                    best_alpha_val, best_alpha = v1, a1
            else:
                lo_a = a1
                if v2 < best_alpha_val:
                    best_alpha_val, best_alpha = v2, a2

        new_h = best_h + best_alpha * delta
        new_h = proj_capsimplex(new_h, target_sum)
        new_val = compute_c5(new_h)

        if new_val < best_val - 1e-13:
            best_h, best_val = new_h, new_val
            step_limit = min(step_limit * 1.2, 0.2)   # allow a slightly larger step now
            no_improve = 0
        else:
            step_limit *= 0.5
            no_improve += 1

    return best_h, best_val


# ----------------------------------------------------------------------
# 10. Main driver – returns (h, C₅, n)
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Optimise the step‑function h and return a bound C₅.
    The algorithm uses four stages:
        1. smooth‑max gradient descent,
        2. LP polishing (new),
        3. deterministic + stochastic pair‑balancing,
        4. final polishing (extra GD + SLSQP).
    """
    rng = np.random.RandomState(seed)
    start = time.time()
    total_budget = float(budget_s)

    # ------------------------------------------------------
    # 9.1 Discretisation – 800 points (even → n/2 is integer)
    n = 800
    dx = 2.0 / n
    target_sum = n / 2.0

    # ------------------------------------------------------
    # 9.2 Warm‑start from the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # ------------------------------------------------------
    # 9.3 Additional starts
    rand_start = proj_capsimplex(rng.rand(n), target_sum)

    xcos = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
    cos_start = (np.cos(np.pi * xcos) + 1.0) * 0.5
    cos_start = proj_capsimplex(cos_start, target_sum)

    candidates = [init, rand_start, cos_start]

    best_h, best_val = None, np.inf

    # ------------------------------------------------------
    # 9.4 Main optimisation loop over the starts
    for cand in candidates:
        elapsed = time.time() - start
        remaining = total_budget - elapsed
        if remaining < 30.0:
            break

        # time split for the four phases
        t_grad  = remaining * 0.12
        t_lp    = remaining * 0.27
        t_pair  = remaining * 0.45
        t_final = remaining - t_grad - t_lp - t_pair - 0.5   # safety margin

        h = cand.copy()
        cur_c5 = compute_c5(h)

        # --------------------------------------------------
        # Phase 1 – smooth‑max gradient descent
        if t_grad > 1.0:
            h, cur_c5 = smooth_gradient_descent_corrected(h, cur_c5,
                                                          t_grad, rng)

        # --------------------------------------------------
        # Phase 2 – LP polishing (new)
        if t_lp > 1.0:
            h, cur_c5 = lp_polish(h, cur_c5, t_lp, rng)

        # --------------------------------------------------
        # Phase 3 – deterministic + stochastic pair‑balancing
        if t_pair > 1.0:
            t_enh = t_pair * 0.60
            h, cur_c5 = enhanced_pair_balancing(h, cur_c5, t_enh, rng)

            t_rand = t_pair - t_enh
            if t_rand > 0.5:
                h, cur_c5 = random_pair_balancing(h, cur_c5, t_rand, rng)

        # --------------------------------------------------
        # Phase 4 – final polishing (extra GD + SLSQP)
        if t_final > 1.0:
            extra_gd = t_final * 0.30
            h, cur_c5 = smooth_gradient_descent_corrected(h, cur_c5,
                                                          extra_gd, rng)
            t_left = total_budget - (time.time() - start) - 0.5
            if t_left > 1.0:
                h, cur_c5 = final_slsqp_opt(h, cur_c5, t_left, rng)

        # final projection and exact bound
        h = proj_capsimplex(h, target_sum)
        final_c5 = compute_c5(h)

        if final_c5 < best_val:
            best_h, best_val = h, final_c5

    # ------------------------------------------------------------------
    # Fallback – should never happen, but keep a valid return value
    if best_h is None:
        best_h = init
        best_val = compute_c5(best_h)

    return best_h, best_val, n