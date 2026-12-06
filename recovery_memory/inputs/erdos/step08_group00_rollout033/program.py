import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1. Euclidean projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto {0≤x≤1, Σx = s} by a simple bisection on λ."""
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) / 2.0
        x = np.clip(v - lam, 0.0, 1.0)
        if x.sum() > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) / 2.0, 0.0, 1.0)

# ----------------------------------------------------------------------
# 2. Correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')

def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discretised step–function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx

# ----------------------------------------------------------------------
# 3. Random binary feasible vector
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    """Return a {0,1}‑vector of length n with exactly target_sum ones."""
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v

# ----------------------------------------------------------------------
# 4. Greedy gradient flow (exact line‑search for a src/dst pair)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    pad_len = n

    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        worst_idx = int(np.argmax(m))
        worst_shift = worst_idx - (n - 1)

        # sub‑gradient of the worst shift
        if worst_shift >= 0:
            h_plus  = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus

        src_mask = (grad > 1e-12) & (cur_h > 1e-12)
        dst_mask = (grad < -1e-12) & (cur_h < 1.0 - 1e-12)

        if not src_mask.any() or not dst_mask.any():
            break

        src_candidates = np.where(src_mask)[0]
        dst_candidates = np.where(dst_mask)[0]

        src = src_candidates[np.argmax(grad[src_candidates])]
        dst = dst_candidates[np.argmin(grad[dst_candidates])]

        max_transfer = min(cur_h[src], 1.0 - cur_h[dst])
        if max_transfer <= 0.0:
            break

        # exact line‑search for (src,dst)
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        src_vec = pad[src + 1 : src + 2 * n]       # h_{src+ℓ}
        dst_vec = pad[dst + 1 : dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]          # h_{src+ℓ}+h_{src‑ℓ}
        dst_sum = dst_vec + dst_vec[::-1]

        slope = src_sum - dst_sum                  # shape (2·n‑1,)

        b_star = m[worst_idx]                     # current worst value
        s_star = slope[worst_idx]                  # its slope (≤0)

        cand = [0.0, max_transfer]

        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]           # negative numbers
            inter = numer / denom
            good = (inter > 0.0) & (inter < max_transfer)
            cand.extend(inter[good].tolist())

        cand = np.unique(np.array(cand))
        new_vals = np.max(m[None, :] + slope[None, :] * cand[:, None], axis=1)
        idx_best = np.argmin(new_vals)
        new_val = new_vals[idx_best]
        delta = cand[idx_best]

        # apply move if it improves
        if new_val < cur_val - 1e-12:
            cur_h[src] -= delta
            cur_h[dst] += delta
            cur_val = new_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
        else:
            # cheap random two‑point tries as fallback
            for _ in range(5):
                i, j = rng.randint(n, size=2)
                if i == j:
                    continue
                max_tr = min(cur_h[i], 1.0 - cur_h[j])
                if max_tr <= 0.0:
                    continue
                d = rng.rand() * max_tr
                trial = cur_h.copy()
                trial[i] -= d
                trial[j] += d
                val = compute_c5(trial)
                if val < cur_val - 1e-12:
                    cur_h, cur_val = trial, val
                    if val < best_val:
                        best_h, best_val = trial.copy(), val
                    break

        if rng.rand() < 0.001:                     # occasional re‑projection
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Simple random two‑point hill‑climb (fine polishing)
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    step = 0.25
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_transfer = min(step, cur_h[i], 1.0 - cur_h[j])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < cur_val - 1e-12:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.4, step * 1.03)
        else:
            step *= 0.97

    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Linear‑programming refinement – linearisation of the max‑overlap
def lp_refine_full(h: np.ndarray,
                   cur_val: float,
                   budget_sec: float,
                   rng: np.random.RandomState,
                   max_iters: int = 5) -> (np.ndarray, float):
    """
    Repeatedly solve a LP that linearises the max‑overlap for **all**
    integer shifts. Stops when no improvement is obtained or the budget is exhausted.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    it = 0
    while time.time() - t0 < budget_sec and it < max_iters:
        it += 1
        m = mismatches(cur_h)                # length 2·n‑1
        # build the LP (one row per shift)
        rows = []
        rhs = []
        for idx in range(2 * n - 1):
            shift = idx - (n - 1)            # ℓ
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n - shift] -= cur_h[shift:]
                g[shift:]     -= cur_h[:n - shift]
            else:
                s = -shift
                g[s:]         -= cur_h[:n - s]
                g[:n - s]     -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])              # g·δ - t ≤ -mℓ
        A_ub = np.vstack(rows)               # (2·n‑1, n+1)
        b_ub = np.array(rhs, dtype=np.float64)

        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))          # t is free

        c = np.concatenate([np.zeros(n), np.array([1.0])])   # minimise t

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True})

        if not res.success:
            break

        delta = res.x[:n]
        new_h = cur_h + delta
        new_h = np.clip(new_h, 0.0, 1.0)
        new_h = proj_capsimplex(new_h, target_sum)
        new_val = compute_c5(new_h)

        if new_val < cur_val - 1e-12:
            cur_h, cur_val = new_h, new_val
            if new_val < best_val:
                best_h, best_val = new_h.copy(), new_val
        else:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 7. Projected smooth‑max descent (log‑sum‑exp approximation of the max)
def smooth_max_descent(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Minimise a smooth approximation β·log‑sum‑exp of the max‑overlap.
    The gradient is computed via two convolutions, then a projected
    gradient step with a simple back‑tracking line‑search is performed.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    # initial step size (chosen empirically)
    step = 0.1
    # schedule for β – start low, finish high
    beta_start = 30.0
    beta_end   = 10000.0

    while time.time() - t0 < budget_sec:
        # linear schedule for β
        elapsed = time.time() - t0
        frac = elapsed / budget_sec
        beta = beta_start * (1.0 - frac) + beta_end * frac

        # ----- compute smooth weights ----------
        m = mismatches(cur_h)                     # length 2·n‑1
        # stable soft‑max on β·m
        mb = np.max(beta * m)
        w_unnorm = np.exp(beta * m - mb)
        w = w_unnorm / w_unnorm.sum()             # Σ w = 1

        # ----- gradient = 1 – (w * h) – (w_rev * h) ----------
        # convolution of w with h
        conv_fwd = np.convolve(w, cur_h, mode='full')
        conv_rev = np.convolve(w[::-1], cur_h, mode='full')
        grad = np.ones(n) - conv_fwd[n - 1:n - 1 + n] - conv_rev[n - 1:n - 1 + n]

        # ----- back‑tracking line search ----------
        step_try = step
        improved = False
        for _ in range(12):
            trial = proj_capsimplex(cur_h - step_try * grad, target_sum)
            trial_val = compute_c5(trial)
            if trial_val < cur_val - 1e-12:
                cur_h, cur_val = trial, trial_val
                if cur_val < best_val:
                    best_h, best_val = cur_h.copy(), cur_val
                improved = True
                break
            step_try *= 0.5
        if not improved:
            step *= 0.8                     # shrink step if we could not improve
        else:
            step = min(step * 1.1, 1.0)        # modest growth after success

        # occasional tiny random jitter to escape flat regions
        if rng.rand() < 0.005:
            jitter = (rng.rand(n) - 0.5) * 0.008
            cur_h = proj_capsimplex(cur_h + jitter, target_sum)
            cur_val = compute_c5(cur_h)
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val

    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Simulated annealing – stochastic uphill moves
def simulated_annealing(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    # initial temperature (chosen experimentally)
    T0 = 0.008

    while time.time() - t0 < budget_sec:
        elapsed = time.time() - t0
        frac = elapsed / budget_sec
        T = T0 * (1.0 - frac)                # linear cooling

        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_tr = min(cur_h[i], 1.0 - cur_h[j])
        if max_tr <= 0.0:
            continue
        delta = rng.rand() * max_tr
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        trial_val = compute_c5(trial)

        if trial_val < cur_val:
            cur_h, cur_val = trial, trial_val
            if trial_val < best_val:
                best_h, best_val = trial.copy(), trial_val
        else:
            # Metropolis acceptance
            if T > 0 and rng.rand() < np.exp((cur_val - trial_val) / T):
                cur_h, cur_val = trial, trial_val

    return best_h, best_val


# ----------------------------------------------------------------------
# 9. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) improves the current
    record C₅ ≤ 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 9.1 discretisation – use a modest size to allow many iterations
    if budget_s > 300:
        n = 500                     # a comfortable size (< 1 k)
    else:
        n = 400
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 9.2 initialise from the supplied construction (if any)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        # linear interpolation to the new grid
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 9.3 short SLSQP warm‑up (smooth max) – keep it very brief
    slsqp_time = min(0.03 * budget_s, 15.0)
    if slsqp_time > 2.0:
        betas = [30.0, 150.0, 800.0, 4000.0]
        for beta in betas:
            if time.time() - start > budget_s - slsqp_time:
                break

            def obj(x, b=beta):
                return sp.logsumexp(b * mismatches(x)) / b

            cons = ({'type': 'eq',
                     'fun': lambda x: np.sum(x) - target_sum},)
            bounds = [(0.0, 1.0)] * n
            opts = {'maxiter': 900, 'ftol': 1e-12, 'disp': False}
            try:
                res = opt.minimize(obj, best_h, method='SLSQP',
                                   bounds=bounds, constraints=cons, options=opts)
            except Exception:
                continue
            if res.success:
                cand = proj_capsimplex(res.x, target_sum)
                cand_val = compute_c5(cand)
                if cand_val < best_c5:
                    best_h, best_c5 = cand, cand_val

    # --------------------------------------------------------------
    # 9.4 random restarts with quick gradient‑flow + LP + smooth descent
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed - 150.0)      # keep some time for the final phase
    if remaining > 30.0:
        n_restart = max(5, int(remaining // 25))
        per_restart = remaining / n_restart
        for _ in range(n_restart):
            # start from a random binary feasible vector
            rnd = random_binary_vector(n, target_sum, rng)
            # 1) short gradient‑flow
            t1 = per_restart * 0.30
            rnd, rnd_val = gradient_flow_optimize(rnd, compute_c5(rnd), t1, rng)
            # 2) full LP refinement (few iterations)
            t2 = per_restart * 0.30
            rnd, rnd_val = lp_refine_full(rnd, rnd_val, t2, rng, max_iters=3)
            # 3) smooth‑max descent
            t3 = per_restart * 0.30
            rnd, rnd_val = smooth_max_descent(rnd, rnd_val, t3, rng)
            if rnd_val < best_c5:
                best_h, best_c5 = rnd, rnd_val

    # --------------------------------------------------------------
    # 9.5 main deterministic gradient‑flow (major chunk of the remaining time)
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed - 80.0)
    if remaining > 20.0:
        best_h, best_c5 = gradient_flow_optimize(best_h, best_c5, remaining, rng)

    # --------------------------------------------------------------
    # 9.6 linear‑programming refinement (full constraints, a few passes)
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed - 40.0)
    if remaining > 5.0:
        # run a few full‑LP passes – each pass is cheap for n≈500
        best_h, best_c5 = lp_refine_full(best_h, best_c5, remaining, rng, max_iters=5)

    # --------------------------------------------------------------
    # 9.7 smooth‑max descent (deeper optimisation)
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed - 20.0)
    if remaining > 5.0:
        best_h, best_c5 = smooth_max_descent(best_h, best_c5, remaining, rng)

    # --------------------------------------------------------------
    # 9.8 simulated‑annealing phase (helps to jump out of local minima)
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed - 10.0)
    if remaining > 5.0:
        best_h, best_c5 = simulated_annealing(best_h, best_c5, remaining, rng)

    # --------------------------------------------------------------
    # 9.9 final fine‑grained random polishing
    elapsed = time.time() - start
    remaining = max(0.0, budget_s - elapsed)
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h,
                                             best_c5,
                                             remaining,
                                             rng)

    # --------------------------------------------------------------
    # 9.10 final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    return best_h, final_c5, n