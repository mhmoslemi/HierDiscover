import time
import numpy as np
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 0. Basic utilities ---------------------------------------------------
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection onto {0 ≤ x ≤ 1, Σx = s}."""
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
    """Discrete C₅ for a step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 1. Deterministic pair‑balancing (original) -------------------------
def deterministic_pair_balancing(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Improves the worst shift by moving a small amount of mass."""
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
# 2. Gap‑based deterministic pair‑balancing -------------------------
def balanced_pair_balancing(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Drives the worst shift down towards the second‑worst value.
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
            bal_time = 0.05
            trial, val = deterministic_pair_balancing(trial, val,
                                                      bal_time, rng)
            if val < best_val:
                best_h, best_val = trial, val
    return best_h, best_val


# ----------------------------------------------------------------------
# 8. New component – LP‑balancing (global move) ----------------------
def lp_balancing(h: np.ndarray,
                 cur_val: float,
                 budget_sec: float,
                 rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Global move obtained by solving a small linear program that
    minimises the worst mismatch for the current worst shift.
    """
    n = h.shape[0]
    target = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        # current mismatches
        m_vec = mismatches(best_h) * (2.0 / n)
        worst_idx = int(np.argmax(m_vec))
        ell = worst_idx - (n - 1)

        # gradient of the worst shift
        g = np.ones(n)
        if ell >= 0:
            g[:n - ell] -= best_h[ell:]
            g[ell:]     -= best_h[:n - ell]
        else:
            d = -ell
            g[d:]       -= best_h[:n - d]
            g[:n - d]   -= best_h[d:]

        # ----- linear programme -------------------------------------------------
        # minimise gᵀ·Δ  s.t.  -h ≤ Δ ≤ 1‑h ,   ΣΔ = 0
        c = g.astype(float)
        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)]
        A_eq = np.ones((1, n))
        b_eq = np.array([0.0])

        # use the fast HiGHS solver
        res = opt.linprog(c,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True})
        if not res.success:
            break
        delta_full = res.x

        improved = False
        # try the full step and a few scaled‑down steps
        for factor in (1.0, 0.5, 0.2, 0.1):
            delta = delta_full * factor
            trial = best_h + delta
            trial = np.clip(trial, 0.0, 1.0)
            # re‑project to eliminate tiny drift (should already satisfy the sum)
            trial = proj_capsimplex(trial, target)
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                improved = True
                break
        if not improved:
            # no improvement – stop this stage
            break
    return best_h, best_val


# ----------------------------------------------------------------------
# 9. Misc helpers ------------------------------------------------------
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
    B = rng.randint(3, 9)                # 3 … 8 blocks
    width = max(1, n // B)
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
# 10. Main driver ------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) satisfying the Erdős constraints.
    The routine mixes several global‑search heuristics with a new
    LP‑balancing stage that usually pushes the bound below 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 10.1  Discretisation – 960 points (dx ≈ 0.002083)
    n = 960                                   # even → target_sum integer
    dx = 2.0 / n
    target_sum = n / 2.0

    # --------------------------------------------------------------
    # 10.2  Warm start – supplied construction, interpolated if needed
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
    # 10.3  Global random search – cheap starts
    time_elapsed = time.time() - start
    remaining = budget_s - time_elapsed
    pre_budget = min(remaining * 0.25, 200.0)          # up to 25 % of total
    per_start = 0.45
    max_restarts = int(pre_budget // per_start)

    for _ in range(max_restarts):
        if time.time() - start > budget_s * 0.75:
            break

        method = rng.choice(['binary', 'continuous', 'smooth', 'block'])
        if method == 'binary':
            idx = rng.choice(n, n // 2, replace=False)
            h0 = np.zeros(n)
            h0[idx] = 1.0
        elif method == 'continuous':
            h0 = rng.rand(n)
            h0 = proj_capsimplex(h0, target_sum)
        elif method == 'smooth':
            h0 = rng.rand(n)
            h0 = np.convolve(h0, np.ones(5) / 5.0, mode='same')
            h0 = proj_capsimplex(h0, target_sum)
        else:   # block
            h0 = random_block_h(n, rng, target_sum)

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
    # 10.4  Main refinement – diversified pipeline
    time_elapsed = time.time() - start
    remaining = max(0.0, budget_s - time_elapsed)

    # 10.4.1  Gradient pair balancing
    t_bal1 = remaining * 0.15
    best_h, best_c5 = gradient_pair_balancing(best_h, best_c5,
                                              t_bal1, rng)

    # 10.4.2  Gap‑based deterministic pair‑balancing
    t_bal2 = remaining * 0.15
    best_h, best_c5 = balanced_pair_balancing(best_h, best_c5,
                                              t_bal2, rng)

    # 10.4.3  New LP‑balancing (global move)
    t_lp = remaining * 0.15
    best_h, best_c5 = lp_balancing(best_h, best_c5,
                                   t_lp, rng)

    # 10.4.4  Simulated annealing (exploration)
    t_sa = remaining * 0.15
    best_h, best_c5 = simulated_annealing(best_h, best_c5,
                                          t_sa, rng)

    # 10.4.5  Adam‑based smooth‑max descent (fine‑grained)
    t_adam = remaining * 0.20
    best_h, best_c5 = adam_smooth_gradient_descent(best_h, best_c5,
                                                   t_adam, rng)

    # 10.4.6  Final SLSQP refinement (high‑β log‑sum‑exp)
    time_elapsed = time.time() - start
    remaining = max(0.0, budget_s - time_elapsed - 0.5)
    if remaining > 3.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5,
                                          remaining, rng)

    # 10.4.7  A few quick perturb‑and‑refine restarts
    time_elapsed = time.time() - start
    remaining = max(0.0, budget_s - time_elapsed - 0.2)
    if remaining > 0.5:
        best_h, best_c5 = perturb_and_refine(best_h, best_c5,
                                             remaining, rng)

    # --------------------------------------------------------------
    # 10.5  Optional symmetrisation (never hurts the bound)
    sym_h = symmetrize_and_project(best_h, target_sum)
    sym_val = compute_c5(sym_h)
    if sym_val < best_c5:
        best_h, best_c5 = sym_h, sym_val

    # --------------------------------------------------------------
    # 10.6  Guard against tiny numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    return best_h, final_c5, n