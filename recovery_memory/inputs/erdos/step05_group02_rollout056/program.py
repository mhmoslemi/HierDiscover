import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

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
# 1.  Smooth‑max objective (used by gradient descent) ------------------
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ mℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 2.  Projected gradient descent on the smoothed max -------------------
def smooth_gradient_descent(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """Continuation on the smoothing parameter β."""
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    betas = [5., 15., 50., 150., 500., 1500.]
    t0 = time.time()
    for beta in betas:
        step = 0.4
        min_step = 1e-7
        for it in range(2000):
            if time.time() - t0 > budget_sec:
                return best_h, best_val
            m = mismatches(best_h)                         # length 2n‑1
            max_m = np.max(m)
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()
            # kernel K_ℓ = w_{ℓ}+w_{-ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]
            # gradient g = -conv(h, K)
            conv_full = np.convolve(best_h, K, mode="full")
            g = -conv_full[n - 1:n - 1 + n]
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
    betas = [200., 800., 2500., 8000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target,)},)
        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 1200,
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
            bal_time = 0.05
            trial, val = deterministic_pair_balancing(trial, val, bal_time, rng)
            if val < best_val:
                best_h, best_val = trial, val
    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Deterministic pair‑balancing (already present in the reference)-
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
# 6.  Gradient‑based pair balancing ------------------------------------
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
        # worst shift
        m = mismatches(best_h) * (2.0 / n)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # sub‑gradient g_i = 1 - (h_{i+ell}+h_{i-ell})
        g = np.ones(n)
        if ell >= 0:
            g[:n - ell] -= best_h[ell:]
            g[ell:]      -= best_h[:n - ell]
        else:
            d = -ell
            g[d:]       -= best_h[:n - d]
            g[:n - d]   -= best_h[d:]

        pos = np.where(g > eps)[0]   # decreasing h_i reduces the worst m
        neg = np.where(g < -eps)[0]  # increasing h_i reduces the worst m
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

        # if nothing helped, give up this iteration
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

    # start temperature – a small fraction of the current objective
    T0 = max(1e-4, best_val * 0.02)
    T = T0
    decay = 0.9995
    it = 0

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue

        # decide direction of the move randomly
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

        # temperature schedule
        it += 1
        T = T0 * (decay ** it)

    return best_h, best_val


# ----------------------------------------------------------------------
# 8.  New – Sequential linear‑programming refinement -------------------
def sequential_linear_programming(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Iteratively solve a linearised approximation of the max‑mismatch problem.
    For the current h we linearise the quadratic overlap term and minimise a
    linear programme that bounds the worst shift.  The LP respects the box and
    sum constraints.  The process is repeated a few times (or until time runs
    out) and only accepted when the true C5 improves.
    """
    t0 = time.time()
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    max_iters = 8

    for it in range(max_iters):
        if time.time() - t0 > budget_sec:
            break

        # constant term Σ_i h_i h_{i+ℓ} for every shift ℓ
        const = np.correlate(best_h, best_h, mode='full')   # length 2n‑1
        L = const.shape[0]                                 # = 2n‑1

        # Build inequality matrix A_ub·[h;w] ≤ b_ub   where w is the auxiliary max‑value
        A_ub = np.empty((L, n + 1), dtype=np.float64)
        for idx, ell in enumerate(range(-n + 1, n)):
            row = np.ones(n, dtype=np.float64)
            if ell >= 0:
                if ell < n:
                    row[: n - ell] -= best_h[ell:]
                    row[ell:]       -= best_h[: n - ell]
            else:
                d = -ell
                row[d:]      -= best_h[: n - d]
                row[: n - d] -= best_h[d:]
            A_ub[idx, :n] = row
            A_ub[idx, n] = -1.0                # coefficient of the auxiliary variable w

        b_ub = -const

        # Equality constraint Σ h_i = target
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([target], dtype=np.float64)

        # Variable bounds
        bounds = [(0.0, 1.0)] * n + [(0.0, None)]

        # Solve the LP with HiGHS (fast interior‑point method)
        res = opt.linprog(
            c=np.concatenate([np.zeros(n), [1.0]]),      # minimise w
            A_ub=A_ub, b_ub=b_ub,
            A_eq=A_eq, b_eq=b_eq,
            bounds=bounds,
            method='highs',
            options={'presolve': True,
                     'time_limit': max(0.0, budget_sec - (time.time() - t0))}
        )
        if not res.success:
            break

        h_new = res.x[:n]
        # Project back onto the exact simplex to correct tiny numerical drift
        h_new = proj_capsimplex(h_new, target)
        val_new = compute_c5(h_new)

        if val_new < best_val - 1e-12:
            best_h, best_val = h_new, val_new
            # continue iterating from the improved point
        else:
            # No progress – stop early
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 9.  Random simplex initialiser ----------------------------------------
def random_simplex_vector(n: int, target: float, rng: np.random.RandomState) -> np.ndarray:
    """Generate a random point in [0,1]^n with total sum = target."""
    v = rng.rand(n)
    v = np.clip(v, 0.0, 1.0)
    return proj_capsimplex(v, target)


# ----------------------------------------------------------------------
# 10.  Main driver -------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) satisfying the Erdős constraints.
    The routine combines several optimisation stages (local pair‑balancing,
    a sequential LP refinement, random restarts, simulated annealing,
    smooth‑max gradient descent, final SLSQP and a quick perturb‑refine).
    The aim is to push the bound below 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ------------------------------------------------------------------
    # 10.1  Discretisation – 800 points (dx ≈ 0.0025)
    n = 800
    target_sum = n / 2.0

    # ------------------------------------------------------------------
    # 10.2  Warm start – interpolated supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + (2.0 / init.shape[0]) / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + (2.0 / n) / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 10.3  Phase 1 – short gradient‑pair balancing (local tweak)
    time_phase1 = max(0.0, budget_s * 0.15)
    best_h, best_c5 = gradient_pair_balancing(best_h, best_c5,
                                              time_phase1, rng)

    # ------------------------------------------------------------------
    # 10.4  Phase 2 – sequential linear‑programming refinement (global step)
    time_phase2 = max(0.0, budget_s * 0.20)
    best_h, best_c5 = sequential_linear_programming(best_h, best_c5,
                                                    time_phase2, rng)

    # ------------------------------------------------------------------
    # 10.5  Phase 3 – a few random restarts with cheap local improvement
    time_phase3 = max(0.0, budget_s * 0.15)
    n_restarts = 5
    per_restart_budget = time_phase3 / max(1, n_restarts)
    for _ in range(n_restarts):
        if time.time() - start > budget_s * 0.5:
            break
        rnd_h = random_simplex_vector(n, target_sum, rng)
        rnd_val = compute_c5(rnd_h)
        # brief gradient‑pair pass
        rnd_h, rnd_val = gradient_pair_balancing(rnd_h, rnd_val,
                                                 min(2.0, per_restart_budget * 0.2), rng)
        # short LP refinement
        rnd_h, rnd_val = sequential_linear_programming(rnd_h, rnd_val,
                                                       min(5.0, per_restart_budget * 0.3), rng)
        if rnd_val < best_c5:
            best_h, best_c5 = rnd_h, rnd_val

    # ------------------------------------------------------------------
    # 10.6  Phase 4 – simulated annealing (exploration)
    time_phase4 = max(0.0, budget_s * 0.15)
    best_h, best_c5 = simulated_annealing(best_h, best_c5,
                                          time_phase4, rng)

    # ------------------------------------------------------------------
    # 10.7  Phase 5 – smooth‑max projected gradient descent (polishing)
    time_phase5 = max(0.0, budget_s * 0.15)
    best_h, best_c5 = smooth_gradient_descent(best_h, best_c5,
                                              time_phase5, rng)

    # ------------------------------------------------------------------
    # 10.8  Phase 6 – final SLSQP refinement (high‑β log‑sum‑exp)
    time_remaining = max(0.0,
                         budget_s - (time.time() - start) - 1.0)
    if time_remaining > 2.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5,
                                          time_remaining, rng)

    # ------------------------------------------------------------------
    # 10.9  Phase 7 – a few quick perturb‑and‑refine restarts
    time_remaining2 = max(0.0,
                          budget_s - (time.time() - start) - 0.5)
    if time_remaining2 > 0.5:
        best_h, best_c5 = perturb_and_refine(best_h, best_c5,
                                             time_remaining2, rng)

    # ------------------------------------------------------------------
    # 10.10 Guard against numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n