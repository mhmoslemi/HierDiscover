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
# 2. Correlation / mismatches
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full (non‑cyclic) correlation  h ⋆ (1–h)."""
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

    # a schedule of increasing β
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

            # kernel K_ℓ = w_ℓ + w_{-ℓ}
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
    """A brief SLSQP run on the smooth‑max with increasing β."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    # extended list of β values for a tighter polishing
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
    # ℓ runs from -(n‑1) … (n‑1)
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
# 7. Deterministic LP‑pair‑balancing (global multi‑transfer)
def lp_pair_balancing(h: np.ndarray,
                      cur_val: float,
                      budget_sec: float,
                      rng: np.random.RandomState,
                      top_k_src: int = 10,
                      top_k_tgt: int = 10) -> (np.ndarray, float):
    """
    Deterministic improvement that solves a small linear programme.
    It moves mass simultaneously from a few best source indices to a few
    best target indices, guaranteeing that the maximal overlap cannot
    increase.  The LP variables are the transfer amounts δ_{i→j}.
    """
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
        ell = worst_idx - (n - 1)                 # shift corresponding to worst overlap

        # derivative d of the worst shift w.r.t. each coordinate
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

        # keep only the strongest candidates
        k_src = min(top_k_src, src_all.size)
        k_tgt = min(top_k_tgt, tgt_all.size)
        src_idx = src_all[np.argsort(-d[src_all])][:k_src]
        tgt_idx = tgt_all[np.argsort(d[tgt_all])][:k_tgt]

        # ---------
        # Build the linear programme
        # ----------

        # derivative vectors for every candidate index
        d_src = {i: derivative_vec_i(best_h, i) for i in src_idx}
        d_tgt = {j: derivative_vec_i(best_h, j) for j in tgt_idx}

        pair_list = []
        for i in src_idx:
            for j in tgt_idx:
                if i == j:
                    continue
                pair_list.append((i, j))
        if not pair_list:
            break

        N_pairs = len(pair_list)
        n_vars = N_pairs + 1               # the last variable is the auxiliary t
        n_src = len(src_idx)
        n_tgt = len(tgt_idx)
        n_shifts = 2 * n - 1

        # matrix of D_ℓ = d_j - d_i   (size N_pairs × n_shifts)
        D_mat = np.empty((N_pairs, n_shifts), dtype=np.float64)
        for p, (i, j) in enumerate(pair_list):
            D_mat[p, :] = d_tgt[j] - d_src[i]

        # ----- Build A_ub and b_ub -------------------------------------------------
        n_constraints = n_src + n_tgt + n_shifts
        A_ub = np.zeros((n_constraints, n_vars), dtype=np.float64)
        b_ub = np.empty(n_constraints, dtype=np.float64)

        # source capacity constraints   Σ_j δ_{i→j} ≤ h_i
        for s, i in enumerate(src_idx):
            for p, (si, _) in enumerate(pair_list):
                if si == i:
                    A_ub[s, p] = 1.0
            b_ub[s] = best_h[i]

        # target capacity constraints   Σ_i δ_{i→j} ≤ 1‑h_j
        offset = n_src
        for t, j in enumerate(tgt_idx):
            row = offset + t
            for p, (_, tj) in enumerate(pair_list):
                if tj == j:
                    A_ub[row, p] = 1.0
            b_ub[row] = 1.0 - best_h[j]

        # shift constraints   Σ δ_{i→j}·D_ℓ^{i→j} – t ≤ – m_ℓ
        offset = n_src + n_tgt
        for sh in range(n_shifts):
            row = offset + sh
            A_ub[row, :N_pairs] = D_mat[:, sh]
            A_ub[row, N_pairs] = -1.0
            b_ub[row] = -m[sh]

        # objective: minimise t
        c = np.zeros(n_vars, dtype=np.float64)
        c[-1] = 1.0

        bounds = [(0.0, None)] * N_pairs + [(0.0, None)]  # t ≥ 0

        # solve the LP (HiGHS is the default fast method)
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          bounds=bounds, method='highs')

        if not res.success:
            # LP failed – fall back to a simple pair‑wise move
            break

        delta = res.x[:N_pairs]
        t_val = res.x[-1]

        # Apply the transfers and re‑project (numerical safety)
        new_h = best_h.copy()
        for p, (i, j) in enumerate(pair_list):
            dtrans = delta[p]
            if dtrans > 0.0:
                new_h[i] -= dtrans
                new_h[j] += dtrans

        new_h = np.clip(new_h, 0.0, 1.0)
        new_h = proj_capsimplex(new_h, target_sum)

        new_val = compute_c5(new_h)
        if new_val < best_val - 1e-13:
            best_h, best_val = new_h, new_val
            continue               # try to improve further
        else:
            break                    # no improvement – stop

    best_h = proj_capsimplex(best_h, target_sum)
    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Random pair‑balancing (stochastic hill‑climbing)
def random_pair_balancing(h: np.ndarray,
                          cur_val: float,
                          budget_sec: float,
                          rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Stochastic moves: pick random source / target and perform an exact
    line‑search.  Accepts the move only if it strictly improves the
    current max‑overlap.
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
        # require a feasible direction
        if best_h[i] <= eps or best_h[j] >= 1.0 - eps:
            continue

        # exact influence vectors
        d_i = derivative_vec_i(best_h, i)
        d_j = derivative_vec_i(best_h, j)
        d_vec = d_j - d_i

        delta_max = min(best_h[i], 1.0 - best_h[j])
        if delta_max <= eps:
            continue

        # ternary search for the optimal transfer amount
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
# 9. Main driver – returns (h, C₅, n)
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Optimise the step‑function h and return a bound C₅.
    The algorithm uses four stages:
        1. smooth‑max gradient descent,
        2. deterministic LP‑pair‑balancing,
        3. stochastic pair‑balancing,
        4. final polishing (extra GD + SLSQP).
    Several diverse starts (warm‑start, cosine, block, alternating and
    a few random vectors) are tried and the best result is kept.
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
    # 9.3 Additional deterministic starts
    # random start
    rand_start = proj_capsimplex(rng.rand(n), target_sum)

    # smooth cosine start (helps to explore a different basin)
    xcos = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
    cos_start = (np.cos(np.pi * xcos) + 1.0) * 0.5
    cos_start = proj_capsimplex(cos_start, target_sum)

    # block start (first half 1, second half 0)
    block_start = np.concatenate([np.ones(n // 2), np.zeros(n // 2)])
    block_start = proj_capsimplex(block_start, target_sum)

    # alternating binary start (0,1,0,1,…)
    alt_start = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(n)], dtype=float)
    alt_start = proj_capsimplex(alt_start, target_sum)

    # a few extra pure random starts
    extra_random = [proj_capsimplex(rng.rand(n), target_sum) for _ in range(3)]

    candidates = [
        init,
        cos_start,
        alt_start,
        block_start,
        rand_start,
    ] + extra_random

    best_h, best_val = None, np.inf

    # ------------------------------------------------------
    # 9.4 Main optimisation loop over the starts
    for cand in candidates:
        elapsed = time.time() - start
        remaining = total_budget - elapsed
        if remaining < 30.0:
            break

        # time split for the three phases
        t_grad  = remaining * 0.18
        t_pair  = remaining * 0.62
        t_final = remaining - t_grad - t_pair - 0.5   # small safety margin

        h = cand.copy()
        cur_c5 = compute_c5(h)

        # --------------------------------------------------
        # Phase 1 – smooth‑max gradient descent (quick basin‑finding)
        if t_grad > 1.0:
            h, cur_c5 = smooth_gradient_descent_corrected(h, cur_c5,
                                                          t_grad, rng)

        # --------------------------------------------------
        # Phase 2 – deterministic LP‑pair‑balancing
        if t_pair > 1.0:
            # 70 % of the pair‑balancing budget is spent in the global LP
            t_lp = t_pair * 0.70
            h, cur_c5 = lp_pair_balancing(h, cur_c5, t_lp, rng,
                                          top_k_src=10, top_k_tgt=10)

            # remaining budget for a short classic deterministic pass
            t_det = t_pair - t_lp
            if t_det > 0.5:
                # we reuse the original ‘enhanced_pair_balancing’ as a cheap
                # fallback fine‑tuning step.
                h, cur_c5 = enhanced_pair_balancing(h, cur_c5, t_det, rng)

            # finally a small stochastic hill‑climb
            t_rand = t_pair - t_lp - t_det
            if t_rand > 0.5:
                h, cur_c5 = random_pair_balancing(h, cur_c5, t_rand, rng)

        # --------------------------------------------------
        # Phase 3 – final polishing (extra GD + SLSQP)
        if t_final > 1.0:
            # a short extra GD run (helps to escape tiny plateaus)
            extra_gd = t_final * 0.35
            h, cur_c5 = smooth_gradient_descent_corrected(h, cur_c5,
                                                          extra_gd, rng)
            # remaining time for SLSQP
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