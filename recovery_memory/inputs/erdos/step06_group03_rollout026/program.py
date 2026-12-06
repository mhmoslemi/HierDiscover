import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
import cvxpy as cp

# ----------------------------------------------------------------------
# 0.  Basic utilities ---------------------------------------------------
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto 0≤x≤1, Σx = s."""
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


def mismatches(h: np.ndarray) -> np.ndarray:
    """Full linear cross‑correlation  m[ℓ]=∑_i h[i]·(1‑h[i+ℓ]) ."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 1.  Gradient of the max – smooth‑max objective -----------------------
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ mℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 2.  Projected Gradient Descent on the smoothed max --------------------
def smooth_gradient_descent(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """Continuation on the smoothing parameter β."""
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    betas = [5., 15., 50., 150., 500., 1500., 5000., 15000.]
    t0 = time.time()
    for beta in betas:
        step = 0.4
        min_step = 1e-7
        for it in range(2000):
            if time.time() - t0 > budget_sec:
                return best_h, best_val
            m = mismatches(best_h)
            max_m = np.max(m)
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()
            K = np.zeros(n)
            K[0] = w[n - 1]
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]
            conv_full = np.convolve(best_h, K, mode="full")
            g = -conv_full[n - 1 : n - 1 + n]
            trial = best_h - step * g
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target)
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                step = min(step * 1.03, 1.0)
            else:
                step = max(step * 0.96, min_step)
    return best_h, best_val


# ----------------------------------------------------------------------
# 3.  Final SLSQP refinement -------------------------------------------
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
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target,)},)
        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 1500,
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
# 4.  Small perturb‑and‑refine -----------------------------------------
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
            bal_time = 0.05
            trial, val = deterministic_pair_balancing(trial, val,
                                                       bal_time, rng)
            if val < best_val:
                best_h, best_val = trial, val
    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Deterministic pair‑balancing ------------------------------------
def deterministic_pair_balancing(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Improves the worst shift by moving mass from a “bad’’ entry to a “good’’ one."""
    n = h.shape[0]
    target_sum = n / 2.0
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
# 6.  Gradient‑pair balancing (original) -------------------------------
def gradient_pair_balancing(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Uses the exact sub‑gradient for the current worst shift.
    Moves mass from a coordinate with positive sub‑gradient to one with
    negative sub‑gradient (the direction that reduces the worst mismatch).
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h) * (2.0 / n)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # sub‑gradient g_i = 1 - (h_{i+ell}+h_{i-ell})
        g = np.ones(n)
        if ell >= 0:
            g[:n - ell] -= best_h[ell:]
            g[ell:] -= best_h[:n - ell]
        else:
            d = -ell
            g[d:] -= best_h[:n - d]
            g[:n - d] -= best_h[d:]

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

        # otherwise try a random fraction of the possible transfer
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
# 7.  Simulated annealing ---------------------------------------------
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
# 8.  Gap‑based deterministic pair‑balancing (new) --------------------
def balanced_pair_balancing(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Moves mass from the index with the largest positive sub‑gradient to the
    index with the most negative sub‑gradient, but the transfer amount Δ
    is chosen so that the current worst mismatch is driven down exactly to
    the second‑worst one (or as far as the available mass permits).
    """
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h) * (2.0 / n)

        idx_max = int(np.argmax(m))
        m2 = m.copy()
        m2[idx_max] = -np.inf
        idx_second = int(np.argmax(m2))
        gap = m[idx_max] - m[idx_second]
        if gap < eps:
            break

        ell = idx_max - (n - 1)

        g = np.ones(n)
        if ell >= 0:
            g[:n - ell] -= best_h[ell:]
            g[ell:] -= best_h[:n - ell]
        else:
            d = -ell
            g[d:] -= best_h[:n - d]
            g[:n - d] -= best_h[d:]

        pos = np.where(g > eps)[0]
        neg = np.where(g < -eps)[0]
        if pos.size == 0 or neg.size == 0:
            break

        src = pos[np.argmax(g[pos])]
        tgt = neg[np.argmin(g[neg])]

        max_transfer = min(best_h[src], 1.0 - best_h[tgt])
        if max_transfer <= eps:
            break

        d = g[src] - g[tgt]                # guaranteed >0
        delta_opt = min(max_transfer, gap / (d + eps))
        delta_opt = max(eps, delta_opt * 0.99)

        trial = best_h.copy()
        trial[src] -= delta_opt
        trial[tgt] += delta_opt
        val = compute_c5(trial)
        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            continue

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
# 9.  New component – successive linear‑programming step ---------------
def compute_J(h: np.ndarray) -> np.ndarray:
    """
    Linearisation matrix J (shape (2n‑1, n)) for the constraints
        m_ℓ(h+d) ≈ m_ℓ(h) + J_ℓ·d .
    For a shift ℓ the entry is
        J_ℓ[i] = (1‑h[i+ℓ])  (if i+ℓ inside)  –  h[i‑ℓ] (if i‑ℓ inside)
    """
    n = h.shape[0]
    J = np.zeros((2 * n - 1, n), dtype=np.float64)

    # ℓ ≥ 0   → rows n‑1 … 2n‑2
    for ell in range(n):
        row = n - 1 + ell
        # (1‑h[i+ℓ]) part
        J[row, :n - ell] = 1.0 - h[ell:]
        # –h[i‑ℓ] part
        J[row, ell:] -= h[:n - ell]

    # ℓ < 0   → rows 0 … n‑2
    for k in range(1, n):
        ell = -k
        row = n - 1 + ell          # = n‑1‑k
        # (1‑h[i‑ℓ]) = (1‑h[i+k])   for i where i+k < n
        J[row, :n - k] = 1.0 - h[k:]
        # –h[i‑ℓ] = –h[i‑k]   for i where i‑k ≥ 0
        J[row, k:] -= h[:n - k]

    return J


def lp_refine_step(h: np.ndarray,
                   cur_val: float,
                   budget_sec: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """
    One (or several) successive linear‑programming refinements.
    The LP is:

        minimise   t
        subject to m_ℓ(h) + J_ℓ·d ≤ t        (for all ℓ)
                   -d_i ≤  h_i
                    d_i ≤ 1‑h_i
                   Σ d_i = 0

    `d` is the correction, new point is h+d.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)                     # length 2n‑1, raw sums
        J = compute_J(best_h)                      # (2n‑1) × n

        # ----- build LP matrices (dense – still tiny) -----
        rows_box = 2 * n
        rows_shift = 2 * n - 1
        rows_total = rows_box + rows_shift

        A_ub = np.zeros((rows_total, n + 1), dtype=np.float64)
        b_ub = np.empty(rows_total, dtype=np.float64)

        # -d_i ≤ h_i
        np.fill_diagonal(A_ub[:n, :n], -1.0)
        b_ub[:n] = best_h

        #  d_i ≤ 1‑h_i
        np.fill_diagonal(A_ub[n:2 * n, :n], 1.0)
        b_ub[n:2 * n] = 1.0 - best_h

        # shift constraints: J d – t ≤ –m
        A_ub[2 * n:, :n] = J
        A_ub[2 * n:, n] = -1.0
        b_ub[2 * n:] = -m

        # equality Σ d_i = 0
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0])

        # objective: minimise t
        c = np.zeros(n + 1, dtype=np.float64)
        c[-1] = 1.0

        # solve the LP (highs is fast for this size)
        res = opt.linprog(c,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=[(None, None)] * (n + 1),
                          method='highs',
                          options={'presolve': True})

        if not res.success:
            break

        d = res.x[:n]
        new_h = best_h + d
        # numerical safety
        np.clip(new_h, 0.0, 1.0, out=new_h)
        new_h = proj_capsimplex(new_h, target_sum)

        new_val = compute_c5(new_h)
        if new_val < best_val - 1e-12:
            best_h, best_val = new_h, new_val
            # continue from the improved point
            continue
        else:
            # no improvement – stop the LP loop
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 10.  Main driver -------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) satisfying the Erdős constraints.
    The driver mixes the original suite of heuristics with a new
    successive‑LP refinement, aiming for a bound strictly below 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 10.1  Discretisation – 800 points (dx ≈ 0.0025)
    n = 800                           # even → target_sum is integer
    dx = 2.0 / n
    target_sum = n / 2.0

    # --------------------------------------------------------------
    # 10.2  Warm start – provided construction (interpolated if needed)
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
    # 10.3  Global search – cheap random starts (≈20 % of the budget)
    time_elapsed = time.time() - start
    remaining = budget_s - time_elapsed
    pre_budget = min(remaining * 0.20, 150.0)          # cap 150 s
    per_start = 0.45                                   # seconds per restart
    max_restarts = int(pre_budget // per_start)

    for _ in range(max_restarts):
        if time.time() - start > budget_s * 0.85:
            break

        if rng.rand() < 0.5:
            idx = rng.choice(n, n // 2, replace=False)
            h0 = np.zeros(n)
            h0[idx] = 1.0
        else:
            h0 = rng.rand(n)
            h0 = proj_capsimplex(h0, target_sum)

        cur_val0 = compute_c5(h0)

        # cheap deterministic pair‑balancing
        bal_time = per_start * 0.55
        h_bal, val_bal = balanced_pair_balancing(h0, cur_val0,
                                                 bal_time, rng)

        # short simulated‑annealing polish
        sa_time = per_start - (time.time() - start) - bal_time
        if sa_time > 0.05:
            h_bal, val_bal = simulated_annealing(h_bal, val_bal,
                                                 sa_time, rng)

        if val_bal < best_c5 - 1e-12:
            best_h, best_c5 = h_bal, val_bal

    # --------------------------------------------------------------
    # 10.4  Refinement – deterministic pipeline + new LP step
    time_elapsed = time.time() - start
    remaining = max(0.0, budget_s - time_elapsed)

    # 10.4.1  Gradient‑pair balancing
    time_bal = remaining * 0.30
    best_h, best_c5 = gradient_pair_balancing(best_h, best_c5,
                                              time_bal, rng)

    # 10.4.2  Gap‑based deterministic pair‑balancing (new)
    time_bal2 = remaining * 0.10
    best_h, best_c5 = balanced_pair_balancing(best_h, best_c5,
                                              time_bal2, rng)

    # 10.4.3  Simulated annealing (exploration)
    time_sa = remaining * 0.15
    best_h, best_c5 = simulated_annealing(best_h, best_c5,
                                          time_sa, rng)

    # 10.4.4  New – successive‑LP refinement
    time_lp = remaining * 0.15
    if time_lp > 2.0:
        best_h, best_c5 = lp_refine_step(best_h, best_c5,
                                         time_lp, rng)

    # 10.4.5  Projected gradient descent on the smooth‑max objective
    time_sgd = remaining * 0.10
    best_h, best_c5 = smooth_gradient_descent(best_h, best_c5,
                                              time_sgd, rng)

    # 10.4.6  Final SLSQP refinement (high‑β log‑sum‑exp)
    time_slsqp = max(0.0,
                     budget_s - (time.time() - start) - 1.0)
    if time_slsqp > 2.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5,
                                          time_slsqp, rng)

    # 10.4.7  Quick perturb‑and‑refine restarts
    time_pert = max(0.0,
                    budget_s - (time.time() - start) - 0.5)
    if time_pert > 0.5:
        best_h, best_c5 = perturb_and_refine(best_h, best_c5,
                                             time_pert, rng)

    # --------------------------------------------------------------
    # 10.5  Guard against tiny numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    return best_h, final_c5, n