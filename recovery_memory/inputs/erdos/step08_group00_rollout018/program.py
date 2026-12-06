import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 1.  Euclidean projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto {0≤x≤1, Σx=s}."""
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
# 2.  Discrete correlation and C5 evaluation
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')

def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discretised step–function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx

# ----------------------------------------------------------------------
# 3.  Smooth max – used by the SLSQP warm‑up
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta

# ----------------------------------------------------------------------
# 4.  Exact greedy mass transfer (gradient flow)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """Repeatedly move mass from the point with the largest positive
    sub‑gradient (for the worst shift) to the point with the most
    negative sub‑gradient.  The analytically optimal transfer amount δ
    is found by an exact line‑search."""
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

        # pick the extreme source / destination
        src = np.argmax(grad * src_mask)          # works because mask zeros out the others
        dst = np.argmin(grad * dst_mask)          # similarly

        max_transfer = min(cur_h[src], 1.0 - cur_h[dst])
        if max_transfer <= 0.0:
            break

        # exact line‑search for (src,dst)
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        src_vec = pad[src + 1 : src + 2 * n]       # h_{src+ℓ}
        dst_vec = pad[dst + 1 : dst + 2 * n]       # h_{dst+ℓ}

        src_sum = src_vec + src_vec[::-1]          # h_{src+ℓ}+h_{src‑ℓ}
        dst_sum = dst_vec + dst_vec[::-1]          # h_{dst+ℓ}+h_{dst‑ℓ}

        slope = src_sum - dst_sum                  # effect on every shift
        b_star = m[worst_idx]                     # current worst value
        s_star = slope[worst_idx]                  # its slope (≤ 0)

        cand = [0.0, max_transfer]

        # other shifts that may become the new worst one
        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]            # negative numbers
            inter = numer / denom
            good = (inter > 0.0) & (inter < max_transfer)
            cand.extend(inter[good].tolist())

        cand = np.unique(np.array(cand))
        new_vals = np.max(m[None, :] + slope[None, :] * cand[:, None], axis=1)
        idx_best = np.argmin(new_vals)
        new_val = new_vals[idx_best]
        delta = cand[idx_best]

        if new_val < cur_val - 1e-12:
            cur_h[src] -= delta
            cur_h[dst] += delta
            cur_val = new_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
        else:
            # cheap random two‑point try as a fallback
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

        # occasional re‑projection (to keep rounding errors in check)
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val

# ----------------------------------------------------------------------
# 5.  Simple random two‑point hill‑climb (fine polishing)
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Very simple random move hill‑climb, useful for diversification."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    t0 = time.time()
    step = 0.25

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
# 6.  Random binary feasible vector
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    """Return a {0,1}‑vector of length n with exactly target_sum ones."""
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v

# ----------------------------------------------------------------------
# 7.  Linear‑programming refinement (full set of shift constraints)
def lp_refine_full(h: np.ndarray,
                   cur_val: float,
                   budget_sec: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Solve a tiny LP that linearises *all* shift constraints around the
    current point.  The LP moves many coordinates simultaneously.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)               # length 2·n‑1
        # Build linearised constraints for every shift
        rows = []
        rhs = []
        for idx, mi in enumerate(m):
            shift = idx - (n - 1)
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n-shift] -= cur_h[shift:]
                g[shift:]   -= cur_h[:n-shift]
            else:
                s = -shift
                g[s:]       -= cur_h[:n-s]
                g[:n-s]     -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-mi)                 #  g·δ - t ≤ -mℓ
        A_ub = np.vstack(rows)               # (2·n‑1) × (n+1)
        b_ub = np.array(rhs, dtype=np.float64)

        # Σδ_i = 0
        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        # bounds for δ_i (stay in [0,1]) and free bound for t
        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))           # t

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
            # no improvement → stop
            break

    return best_h, best_val

# ----------------------------------------------------------------------
# 8.  Projected sub‑gradient descent on the *worst* shift
def subgradient_descent_optimize(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Projected sub‑gradient descent using the exact worst‑shift gradient."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    step = 0.2                     # initial step length
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        worst_idx = int(np.argmax(m))
        worst_shift = worst_idx - (n - 1)

        # exact gradient of the worst shift
        grad = np.ones(n, dtype=np.float64)
        if worst_shift >= 0:
            grad[:n-worst_shift] -= cur_h[worst_shift:]
            grad[worst_shift:]   -= cur_h[:n-worst_shift]
        else:
            s = -worst_shift
            grad[s:]       -= cur_h[:n-s]
            grad[:n-s]     -= cur_h[s:]

        direction = -grad                # descent direction

        # feasible step interval respecting the box constraints
        pos = direction > 1e-12
        neg = direction < -1e-12
        if pos.any():
            max_alpha = np.min((1.0 - cur_h[pos]) / direction[pos])
        else:
            max_alpha = np.inf
        if neg.any():
            min_alpha = np.max((-cur_h[neg]) / direction[neg])   # positive number
        else:
            min_alpha = -np.inf

        alpha = min(step, max_alpha) if max_alpha != np.inf else step
        if alpha <= 0.0:
            step *= 0.5
            continue

        trial = cur_h + alpha * direction
        trial = proj_capsimplex(trial, target_sum)
        trial_val = compute_c5(trial)

        if trial_val < cur_val - 1e-12:
            cur_h, cur_val = trial, trial_val
            if trial_val < best_val:
                best_h, best_val = trial.copy(), trial_val
            step = min(step * 1.05, 1.0)      # try to enlarge step
        else:
            step *= 0.7                       # shrink step on failure

    return best_h, best_val

# ----------------------------------------------------------------------
# 9.  Simple symmetrisation step
def symmetrize_and_project(h: np.ndarray, target_sum: int) -> np.ndarray:
    """Replace h by (h + h[::-1])/2 and re‑project onto the feasible set."""
    h_sym = (h + h[::-1]) * 0.5
    return proj_capsimplex(h_sym, target_sum)

# ----------------------------------------------------------------------
# 10.  Main driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) beats the target
    bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # -------------------------------------------------------
    # 10.1 discretisation (keep the vector reasonably sized)
    n = 800 if budget_s > 200 else 500
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # -------------------------------------------------------
    # 10.2 initialise from the supplied construction (if any)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # -------------------------------------------------------
    # 10.3 short SLSQP warm‑up (smooth max)
    slsqp_time = min(0.05 * budget_s, 30.0)
    if slsqp_time > 5.0:
        betas = [50.0, 300.0, 1500.0, 7000.0]
        for beta in betas:
            if time.time() - start > budget_s - slsqp_time:
                break
            def obj(x, b=beta):
                return smooth_max_obj(x, b)
            cons = ({'type': 'eq',
                     'fun': lambda x: np.sum(x) - target_sum},)
            bounds = [(0.0, 1.0)] * n
            opts = {'maxiter': 1500, 'ftol': 1e-12, 'disp': False}
            try:
                res = opt.minimize(obj, best_h, method='SLSQP',
                                   bounds=bounds, constraints=cons,
                                   options=opts)
            except Exception:
                continue
            if res.success:
                cand = proj_capsimplex(res.x, target_sum)
                cand_val = compute_c5(cand)
                if cand_val < best_c5:
                    best_h, best_c5 = cand, cand_val

    # -------------------------------------------------------
    # 10.4 random binary restarts + short gradient flow (diversification)
    remaining = max(0.0, budget_s - (time.time() - start) - 200.0)
    if remaining > 30.0:
        n_restart = max(3, int(remaining // 40))
        per_restart = remaining / n_restart
        for _ in range(n_restart):
            rnd = random_binary_vector(n, target_sum, rng)
            short_budget = min(0.6, per_restart * 0.3)
            rnd, rnd_val = gradient_flow_optimize(rnd,
                                                  compute_c5(rnd),
                                                  short_budget,
                                                  rng)
            if rnd_val < best_c5:
                best_h, best_c5 = rnd, rnd_val

    # -------------------------------------------------------
    # 10.5 main gradient‑flow optimisation (most of the remaining time)
    remaining = max(0.0, budget_s - (time.time() - start) - 100.0)
    if remaining > 30.0:
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 remaining,
                                                 rng)

    # -------------------------------------------------------
    # 10.6 symmetrise after the heavy phase
    best_h = symmetrize_and_project(best_h, target_sum)
    best_c5 = compute_c5(best_h)

    # -------------------------------------------------------
    # 10.7 full‑LP refinement (linearised constraints for *all* shifts)
    remaining = max(0.0, budget_s - (time.time() - start) - 70.0)
    if remaining > 15.0:
        best_h, best_c5 = lp_refine_full(best_h,
                                         best_c5,
                                         remaining,
                                         rng)

    # -------------------------------------------------------
    # 10.8 projected sub‑gradient descent (exact worst‑shift gradient)
    remaining = max(0.0, budget_s - (time.time() - start) - 50.0)
    if remaining > 10.0:
        best_h, best_c5 = subgradient_descent_optimize(best_h,
                                                       best_c5,
                                                       remaining,
                                                       rng)

    # -------------------------------------------------------
    # 10.9 another symmetrisation round
    best_h = symmetrize_and_project(best_h, target_sum)
    best_c5 = compute_c5(best_h)

    # -------------------------------------------------------
    # 10.10 final polishing hill‑climb
    remaining = max(0.0, budget_s - (time.time() - start) - 30.0)
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h,
                                             best_c5,
                                             remaining,
                                             rng)

    # -------------------------------------------------------
    # 10.11 optional last SLSQP pass with a very high β
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 5.0:
        high_betas = [20000.0, 60000.0, 200000.0]
        for beta in high_betas:
            if time.time() - start > budget_s - remaining:
                break
            def obj(x, b=beta):
                return smooth_max_obj(x, b)
            cons = ({'type': 'eq',
                     'fun': lambda x: np.sum(x) - target_sum},)
            bounds = [(0.0, 1.0)] * n
            opts = {'maxiter': 800, 'ftol': 1e-12, 'disp': False}
            try:
                res = opt.minimize(obj, best_h, method='SLSQP',
                                   bounds=bounds, constraints=cons,
                                   options=opts)
            except Exception:
                continue
            if res.success:
                cand = proj_capsimplex(res.x, target_sum)
                cand_val = compute_c5(cand)
                if cand_val < best_c5:
                    best_h, best_c5 = cand, cand_val

    # -------------------------------------------------------
    # 10.12 final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n