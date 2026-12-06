import time
import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

# ----------------------------------------------------------------------
# 0. Basic utilities ---------------------------------------------------
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto 0≤x≤1, Σx = s."""
    lo = -np.max(v) - 1.0
    hi = np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) / 2.0
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) / 2.0, 0.0, 1.0)


def mismatches(h: np.ndarray) -> np.ndarray:
    """Full linear cross‑correlation   m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 1. Deterministic pair‑balancing (original) -------------------------
def deterministic_pair_balancing(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Improves the worst shift by moving mass from a “bad’’ entry to a “good’’ one."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    step = 0.15
    min_step = 1e-7

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h) * (2.0 / n)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # contribution S_i = h_{i+ℓ}+h_{i‑ℓ}
        S = np.zeros(n)
        if ell >= 0:
            S[:n - ell] += best_h[ell:]
            S[ell:] += best_h[:n - ell]
        else:
            d = -ell
            S[d:] += best_h[:n - d]
            S[:n - d] += best_h[d:]

        src_candidates = np.where(best_h > 0.0)[0]
        if src_candidates.size == 0:
            break
        src = src_candidates[np.argmax(S[src_candidates])]

        tgt_candidates = np.where(best_h < 1.0)[0]
        if tgt_candidates.size == 0:
            break
        tgt = tgt_candidates[np.argmin(S[tgt_candidates])]

        if src == tgt:
            continue

        max_transfer = min(step,
                           best_h[src],
                           1.0 - best_h[tgt])
        if max_transfer <= 0.0:
            step = max(step * 0.5, min_step)
            continue

        delta = rng.rand() * max_transfer
        trial = best_h.copy()
        trial[src] -= delta
        trial[tgt] += delta

        val = compute_c5(trial)
        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            step = min(0.5, step * 1.04)
        else:
            step = max(step * 0.97, min_step)

    return best_h, best_val


# ----------------------------------------------------------------------
# 2. Gap‑based deterministic pair‑balancing (new) --------------------
def balanced_pair_balancing(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Aggressively drives the worst shift down to the second‑worst value.
    """
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h) * (2.0 / n)

        # worst and runner‑up
        idx_max = int(np.argmax(m))
        m2 = m.copy()
        m2[idx_max] = -np.inf
        idx_sec = int(np.argmax(m2))
        gap = m[idx_max] - m[idx_sec]
        if gap < eps:
            break

        ell = idx_max - (n - 1)

        # sub‑gradient for the worst shift
        g = np.ones(n)
        if ell >= 0:
            g[:n - ell] -= best_h[ell:]
            g[ell:]     -= best_h[:n - ell]
        else:
            d = -ell
            g[d:]       -= best_h[:n - d]
            g[:n - d]   -= best_h[d:]

        pos = np.where(g > eps)[0]
        neg = np.where(g < -eps)[0]
        if pos.size == 0 or neg.size == 0:
            break

        src = pos[np.argmax(g[pos])]
        tgt = neg[np.argmin(g[neg])]

        max_transfer = min(best_h[src], 1.0 - best_h[tgt])
        if max_transfer <= eps:
            break

        # derivative of the worst mismatch w.r.t. a transfer Δ
        d = g[src] - g[tgt]          # > 0
        delta_opt = min(max_transfer, gap / (d + eps))
        delta_opt = max(eps, delta_opt * 0.99)   # stay a little away from equality

        trial = best_h.copy()
        trial[src] -= delta_opt
        trial[tgt] += delta_opt
        val = compute_c5(trial)

        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            continue

        # fallback: a random fraction
        delta = rng.rand() * max_transfer
        if delta > eps:
            trial = best_h.copy()
            trial[src] -= delta
            trial[tgt] += delta
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                continue
        break

    return best_h, best_val


# ----------------------------------------------------------------------
# 3. Gradient‑pair balancing (original) -------------------------------
def gradient_pair_balancing(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """Exact sub‑gradient move for the current worst shift."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h) * (2.0 / n)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # sub‑gradient g_i = 1 - (h_{i+ℓ}+h_{i‑ℓ})
        g = np.ones(n)
        if ell >= 0:
            g[:n - ell] -= best_h[ell:]
            g[ell:]     -= best_h[:n - ell]
        else:
            d = -ell
            g[d:]       -= best_h[:n - d]
            g[:n - d]   -= best_h[d:]

        pos = np.where(g > eps)[0]
        neg = np.where(g < -eps)[0]
        if pos.size == 0 or neg.size == 0:
            break

        src = pos[np.argmax(g[pos])]
        tgt = neg[np.argmin(g[neg])]

        max_transfer = min(best_h[src], 1.0 - best_h[tgt])
        if max_transfer <= eps:
            break

        # try a full transfer first
        trial = best_h.copy()
        trial[src] -= max_transfer
        trial[tgt] += max_transfer
        val = compute_c5(trial)
        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            continue

        # otherwise a random fraction
        delta = rng.rand() * max_transfer
        if delta > eps:
            trial = best_h.copy()
            trial[src] -= delta
            trial[tgt] += delta
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                continue
        break

    return best_h, best_val


# ----------------------------------------------------------------------
# 4. Simulated annealing ---------------------------------------------
def simulated_annealing(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """Simple SA with random mass swaps; respects the sum constraint."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val_local = cur_val
    t0 = time.time()

    T0 = max(1e-4, best_val * 0.02)
    T = T0
    decay = 0.9995
    it = 0

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue

        if rng.rand() < 0.5:
            src, tgt = i, j
        else:
            src, tgt = j, i

        max_transfer = min(cur_h[src], 1.0 - cur_h[tgt])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[src] -= delta
        trial[tgt] += delta
        val = compute_c5(trial)

        dE = val - cur_val_local
        if dE < 0 or rng.rand() < np.exp(-dE / max(T, 1e-15)):
            cur_h, cur_val_local = trial, val
            if val < best_val:
                best_h, best_val = trial, val

        it += 1
        T = T0 * (decay ** it)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Adam‑based smoothed‑max descent ----------------------------------
def adam_smooth_gradient_descent(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Adam optimiser on the log‑sum‑exp surrogate of the max,
    with increasingly tight smoothing (β).
    """
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    betas = [5., 50., 500., 5000., 20000.]
    t0 = time.time()

    for beta in betas:
        # Adam state
        m = np.zeros_like(best_h)
        v = np.zeros_like(best_h)
        lr = 0.02
        it = 0
        while time.time() - t0 < budget_sec:
            it += 1
            # smoothed weights
            vec = mismatches(best_h)
            max_vec = np.max(vec)
            w_raw = np.exp(beta * (vec - max_vec))
            w = w_raw / w_raw.sum()

            # kernel K_ℓ = w_{ℓ}+w_{-ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]

            # gradient of the smooth‑max objective
            grad = -np.convolve(best_h, K, mode="full")[n - 1 : n - 1 + n]

            # Adam update
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * (grad * grad)
            m_hat = m / (1 - 0.9**it)
            v_hat = v / (1 - 0.999**it)
            step = lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            trial = best_h - step
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target)

            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
        if time.time() - t0 > budget_sec:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Final SLSQP refinement -------------------------------------------
def sum_constraint(x, target):
    return np.sum(x) - target


def final_slsqp_opt(h: np.ndarray,
                    cur_val: float,
                    budget_sec: float,
                    rng: np.random.RandomState) -> (np.ndarray, float):
    """Short SLSQP runs with increasing β."""
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    t0 = time.time()
    betas = [200., 800., 2500., 8000., 20000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            m = mismatches(x)
            max_m = np.max(m)
            w_raw = np.exp(b * (m - max_m))
            w = w_raw / w_raw.sum()
            return np.dot(w, m)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target,)},)
        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 2000,
                'ftol': 1e-9,
                'disp': False}
        res = opt.minimize(obj,
                           best_h,
                           method='SLSQP',
                           bounds=bounds,
                           constraints=cons,
                           options=opts)
        if res.success:
            cand = proj_capsimplex(res.x, target)
            cand_val = compute_c5(cand)
            if cand_val < best_val:
                best_h, best_val = cand, cand_val
    return best_h, best_val


# ----------------------------------------------------------------------
# 7. Perturb‑and‑refine -----------------------------------------------
def perturb_and_refine(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Add tiny noise, re‑project and run a short deterministic refinement."""
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    t0 = time.time()
    while time.time() - t0 < budget_sec:
        noise = (rng.rand(n) - 0.5) * 2e-3
        trial = best_h + noise
        trial = np.clip(trial, 0.0, 1.0)
        trial = proj_capsimplex(trial, target)
        val = compute_c5(trial)
        if val < best_val:
            # a very short deterministic pair‑balancing to polish
            trial, val = deterministic_pair_balancing(trial, val,
                                                      0.05, rng)
            if val < best_val:
                best_h, best_val = trial, val
    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Extra helpers ----------------------------------------------------
def symmetrize_and_project(h: np.ndarray, target: float) -> np.ndarray:
    """Force (approximate) symmetry about the centre of the interval."""
    sym = 0.5 * (h + h[::-1])
    sym = np.clip(sym, 0.0, 1.0)
    return proj_capsimplex(sym, target)


def random_block_h(n: int,
                   rng: np.random.RandomState,
                   target_sum: float) -> np.ndarray:
    """
    Produce a piecewise‑constant start: a few blocks of equal width,
    heights drawn at random and projected onto the capped simplex.
    """
    B = rng.randint(3, 9)
    width = n // B
    hi = rng.rand(B)
    sum_target = target_sum / width
    hi = proj_capsimplex(hi, sum_target)
    h = np.repeat(hi, width)
    if h.shape[0] < n:
        h = np.concatenate([h, np.zeros(n - h.shape[0])])
    else:
        h = h[:n]
    return np.clip(h, 0.0, 1.0)


# ----------------------------------------------------------------------
# 9. LP based initialisation -----------------------------------------
def lp_initial_h(n: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Solve a linear relaxation (McCormick envelope) for a smaller grid.
    Returns the h‑part of the solution (length n) projected onto the
    capped simplex.
    """
    # number of (i,j) pairs with i≤j
    i_list, j_list, ell_list = [], [], []
    for ell in range(n):
        for i in range(n - ell):
            i_list.append(i)
            j_list.append(i + ell)
            ell_list.append(ell)
    i_arr = np.asarray(i_list, dtype=int)
    j_arr = np.asarray(j_list, dtype=int)
    ell_arr = np.asarray(ell_list, dtype=int)
    N_pair = i_arr.size

    # variable ordering: [h(0..n-1), y(0..N_pair-1), t]
    idx_h = np.arange(n)
    idx_y = n + np.arange(N_pair)
    idx_t = n + N_pair

    # ==== inequality constraints (A_ub @ x ≤ b_ub) ====
    rows = []
    cols = []
    data = []
    b_ub = []

    row = 0
    # three McCormick constraints per pair
    for p in range(N_pair):
        i = i_arr[p]
        j = j_arr[p]
        # y - h_i ≤ 0
        rows.extend([row, row])
        cols.extend([idx_y[p], i])
        data.extend([1.0, -1.0])
        b_ub.append(0.0)
        row += 1
        # y - h_j ≤ 0
        rows.extend([row, row])
        cols.extend([idx_y[p], j])
        data.extend([1.0, -1.0])
        b_ub.append(0.0)
        row += 1
        # -y + h_i + h_j ≤ 1
        rows.extend([row, row, row])
        cols.extend([idx_y[p], i, j])
        data.extend([-1.0, 1.0, 1.0])
        b_ub.append(1.0)
        row += 1

    # shift‑correlation lower‑bound: Σ y_{i,i+ℓ} ≥ t  →  -Σ y + t ≤ 0
    for ell in range(n):
        mask = (ell_arr == ell)
        pair_idx = np.nonzero(mask)[0]
        # coefficient for t
        rows.append(row)
        cols.append(idx_t)
        data.append(1.0)
        # coefficients for the involved y‑variables
        for p in pair_idx:
            rows.append(row)
            cols.append(idx_y[p])
            data.append(-1.0)
        b_ub.append(0.0)
        row += 1

    A_ub = sp.csr_matrix((data, (rows, cols)),
                         shape=(row, n + N_pair + 1))
    b_ub = np.asarray(b_ub, dtype=float)

    # ==== equality constraint Σ h_i = n/2 ====
    A_eq = np.zeros((1, n + N_pair + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([n / 2.0])

    # ==== variable bounds ====
    bounds = [(0.0, 1.0)] * n                # h_i
    bounds += [(0.0, 1.0)] * N_pair          # y_{i,j}
    bounds += [(0.0, None)]                 # t ≥ 0

    # ==== objective: maximise t  → minimise -t ====
    c = np.zeros(n + N_pair + 1)
    c[idx_t] = -1.0

    # solve
    res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds,
                      method='highs',
                      options={'presolve': True})

    if not res.success:
        # fallback: random feasible start
        h = rng.rand(n)
        return proj_capsimplex(h, n / 2.0)

    sol = res.x
    h = sol[:n]
    h = np.clip(h, 0.0, 1.0)
    return h


# ----------------------------------------------------------------------
# 10. Main driver ------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) satisfying the Erdős constraints.
    This version starts from a linear‑relaxation solution, then applies a
    rich refinement pipeline.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 10.1  Discretisation – 1000 points (dx ≈ 0.002)
    n = 1000                           # even → target_sum is integer
    dx = 2.0 / n
    target_sum = n / 2.0

    # --------------------------------------------------------------
    # 10.2  LP based warm‑start (coarse grid)
    n0 = 300
    try:
        h0 = lp_initial_h(n0, rng)
    except Exception:                     # safety net
        h0 = rng.rand(n0)
        h0 = proj_capsimplex(h0, n0 / 2.0)

    # interpolate to the final grid
    xs0 = np.linspace(0.0, 2.0, n0, endpoint=False) + (2.0 / n0) / 2
    xs  = np.linspace(0.0, 2.0, n,  endpoint=False) + dx / 2
    init = np.interp(xs, xs0, h0)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 10.3  Very short global random‑restart phase (optional)
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed)
    pre_budget = min(remaining * 0.10, 30.0)          # at most 30 s
    per_restart = 0.45
    max_restarts = int(pre_budget // per_restart)

    for _ in range(max_restarts):
        if time.time() - start > budget_s * 0.80:
            break
        method = rng.choice(['binary', 'continuous', 'block'])
        if method == 'binary':
            idx = rng.choice(n, n // 2, replace=False)
            h0 = np.zeros(n)
            h0[idx] = 1.0
        elif method == 'continuous':
            h0 = rng.rand(n)
            h0 = proj_capsimplex(h0, target_sum)
        else:   # block
            h0 = random_block_h(n, rng, target_sum)

        cur_val0 = compute_c5(h0)

        # cheap deterministic balancer
        bal_time = per_restart * 0.55
        h_bal, val_bal = balanced_pair_balancing(h0, cur_val0,
                                                 bal_time, rng)

        # short SA polish
        sa_time = per_restart - (time.time() - start) - bal_time
        if sa_time > 0.05:
            h_bal, val_bal = simulated_annealing(h_bal, val_bal,
                                                 sa_time, rng)

        if val_bal < best_c5 - 1e-12:
            best_h, best_c5 = h_bal, val_bal

    # --------------------------------------------------------------
    # 10.4  Intensive refinement (majority of the remaining budget)
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed)

    # 10.4.1 gradient‑pair balancing
    t_bal1 = remaining * 0.25
    best_h, best_c5 = gradient_pair_balancing(best_h, best_c5,
                                              t_bal1, rng)

    # 10.4.2 gap‑based deterministic pair‑balancing
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed)
    t_bal2 = remaining * 0.25
    best_h, best_c5 = balanced_pair_balancing(best_h, best_c5,
                                              t_bal2, rng)

    # 10.4.3 simulated annealing
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed)
    t_sa = remaining * 0.15
    best_h, best_c5 = simulated_annealing(best_h, best_c5,
                                          t_sa, rng)

    # 10.4.4 Adam‑smooth‑max descent
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed)
    t_adam = remaining * 0.20
    best_h, best_c5 = adam_smooth_gradient_descent(best_h, best_c5,
                                                   t_adam, rng)

    # 10.4.5 final SLSQP refinement (if time permits)
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed - 0.5)   # tiny safety buffer
    if remaining > 4.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5,
                                          remaining, rng)

    # 10.4.6 perturb‑and‑refine restarts
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed - 0.2)
    if remaining > 0.5:
        best_h, best_c5 = perturb_and_refine(best_h, best_c5,
                                             remaining, rng)

    # --------------------------------------------------------------
    # 10.5  Symmetrisation (never hurts the bound)
    sym_h = symmetrize_and_project(best_h, target_sum)
    sym_val = compute_c5(sym_h)
    if sym_val < best_c5:
        best_h, best_c5 = sym_h, sym_val

    # --------------------------------------------------------------
    # 10.6  Final projection to remove numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n