import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 1.  Projection on the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """ Euclidean projection of v onto {0≤x≤1, Σx = s}. """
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
# 2.  Correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """ m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1). """
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """ Exact C5 for the discretised step‑function. """
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Smooth approximation of the max (used for a short SLSQP warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """ β·log‑sum‑exp (β>0) approximates maxℓ mℓ ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Greedy gradient flow (exact line‑search for the best src/dst pair)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly move mass from the point with the largest positive
    gradient (for the worst shift) to the point with the most negative
    gradient.  For the selected (src,dst) pair the analytically optimal
    transfer δ is evaluated exactly.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    pad_len = n  # zero‑padding length on each side (used for exact line‑search)

    while time.time() - t0 < budget_sec:
        # current mismatches and the worst shift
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

        src_vec = pad[src + 1 : src + 2 * n]
        dst_vec = pad[dst + 1 : dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]
        dst_sum = dst_vec + dst_vec[::-1]

        slope = src_sum - dst_sum          # shape (2·n‑1,)

        b_star = m[worst_idx]
        s_star = slope[worst_idx]          # ≤ 0

        cand = [0.0, max_transfer]

        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]   # negative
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
            # fallback: a few cheap random two‑point transfers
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

        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Simple random two‑point hill‑climb (fine polishing)
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Very simple random‑move hill‑climb, useful for diversification."""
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
# 6.  Helper – create a random binary feasible vector
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    """Return a {0,1}‑vector of length n with exactly target_sum ones."""
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# ----------------------------------------------------------------------
# 7.  Linear‑programming refinement (local linearisation of max‑overlap)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              k_worst: int = 80) -> (np.ndarray, float):
    """
    Repeatedly solve a small LP that linearises the max‑overlap
    around the current point and moves many coordinates at once.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        worst_idx = np.argsort(-m)[:k_worst]

        rows = np.empty((k_worst, n + 1), dtype=np.float64)
        rhs = np.empty(k_worst, dtype=np.float64)

        for r, idx in enumerate(worst_idx):
            shift = idx - (n - 1)
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n - shift] -= cur_h[shift:]
                g[shift:]     -= cur_h[:n - shift]
            else:
                s = -shift
                g[s:]   -= cur_h[:n - s]
                g[:n - s] -= cur_h[s:]
            rows[r, :n] = g
            rows[r, n] = -1.0          # coefficient of t
            rhs[r] = -m[idx]

        A_ub = rows
        b_ub = rhs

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
# 8.  Smooth projected gradient descent (log‑sum‑exp approximation)
def smooth_gradient_descent_optimize(h: np.ndarray,
                                     cur_val: float,
                                     budget_sec: float,
                                     rng: np.random.RandomState) -> (np.ndarray, float):
    """Projected gradient descent on the smoothed max‑overlap objective."""
    n = h.shape[0]
    target_sum = n // 2
    best_h, best_val = h.copy(), cur_val
    cur_h, cur_val = h.copy(), cur_val

    t0 = time.time()
    betas = [1.0, 5.0, 20.0, 80.0, 200.0, 800.0, 3000.0]
    beta_idx = 0
    step = 0.2

    while time.time() - t0 < budget_sec:
        elapsed = (time.time() - t0) / budget_sec
        if beta_idx < len(betas) - 1 and elapsed > (beta_idx + 1) / len(betas):
            beta_idx += 1
        beta = betas[beta_idx]

        m = mismatches(cur_h)
        max_m = m.max()
        shifted = beta * (m - max_m)          # no overflow
        exps = np.exp(shifted)
        w = exps / exps.sum()                 # soft‑max weights

        # gradient of the smoothed objective
        w_arr = w
        corr1 = np.correlate(w_arr, cur_h, mode='full')
        corr2 = np.correlate(w_arr[::-1], cur_h, mode='full')
        offset = n - 1
        c1 = corr1[offset:offset + n]
        c2 = corr2[offset:offset + n]
        grad = 1.0 - c1 - c2                   # direction of increase

        # back‑tracking line search on the true C5
        step_cur = step
        improved = False
        for _ in range(12):
            trial = cur_h - step_cur * grad
            trial = proj_capsimplex(trial, target_sum)
            trial_val = compute_c5(trial)
            if trial_val < cur_val - 1e-12:
                cur_h, cur_val = trial, trial_val
                if trial_val < best_val:
                    best_h, best_val = trial.copy(), trial_val
                improved = True
                break
            else:
                step_cur *= 0.5

        if not improved:
            i, j = rng.randint(n, size=2)
            if i != j:
                max_tr = min(cur_h[i], 1.0 - cur_h[j])
                if max_tr > 0.0:
                    delta = rng.rand() * max_tr * 0.1
                    trial = cur_h.copy()
                    trial[i] -= delta
                    trial[j] += delta
                    trial = proj_capsimplex(trial, target_sum)
                    val = compute_c5(trial)
                    if val < cur_val:
                        cur_h, cur_val = trial, val
                        if val < best_val:
                            best_h, best_val = trial.copy(), val

        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 9.  Simulated‑annealing refinement (tiny stochastic descent)
def simulated_annealing_optimize(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Very simple SA that moves a random amount of mass between two points."""
    n = h.shape[0]
    target_sum = n // 2
    cur_h = h.copy()
    cur_val = cur_val
    best_h = h.copy()
    best_val = cur_val

    t0 = time.time()
    # start temperature – a few percent of the current objective
    T0 = max(0.001, 0.02 * cur_val)

    while time.time() - t0 < budget_sec:
        elapsed = (time.time() - t0) / budget_sec
        T = T0 * (1.0 - elapsed)                  # linear cooling

        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_tr = min(cur_h[i], 1.0 - cur_h[j])
        if max_tr <= 0.0:
            continue
        # a modest transfer – the annealer works best with small steps
        delta = max_tr * rng.rand()
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        val = compute_c5(trial)
        dobj = val - cur_val
        if dobj < 0.0 or rng.rand() < np.exp(-dobj / (T + 1e-12)):
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val

    return best_h, best_val


# ----------------------------------------------------------------------
# 10.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) beats the target
    bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ----------------------------------------------------------
    # 10.1  discretisation
    n = 800 if budget_s > 200 else 500
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # ----------------------------------------------------------
    # 10.2  initialise from the supplied construction (if any)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 10.3  short SLSQP warm‑up (smooth max)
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
            opts = {'maxiter': 1200, 'ftol': 1e-12, 'disp': False}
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

    # ----------------------------------------------------------
    # 10.4  a quick random‑restart phase (tiny gradient‑flow runs)
    remaining = max(0.0, budget_s - (time.time() - start) - 200.0)
    if remaining > 30.0:
        n_restart = int(max(5, remaining // 30))
        per_restart = remaining / n_restart
        for _ in range(n_restart):
            # binary start
            rnd = random_binary_vector(n, target_sum, rng)
            short_budget = min(0.5, per_restart * 0.3)
            rnd, rnd_val = gradient_flow_optimize(rnd,
                                                  compute_c5(rnd),
                                                  short_budget,
                                                  rng)
            if rnd_val < best_c5:
                best_h, best_c5 = rnd, rnd_val

            # continuous random start
            cont = rng.rand(n)
            cont = proj_capsimplex(cont, target_sum)
            cont, cont_val = gradient_flow_optimize(cont,
                                                    compute_c5(cont),
                                                    short_budget,
                                                    rng)
            if cont_val < best_c5:
                best_h, best_c5 = cont, cont_val

    # ----------------------------------------------------------
    # 10.5  main deterministic gradient‑flow (most of the remaining time)
    remaining = max(0.0, budget_s - (time.time() - start) - 100.0)
    if remaining > 30.0:
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 remaining,
                                                 rng)
    else:
        # guard – use whatever time is left
        remaining = max(0.0, budget_s - (time.time() - start) - 50.0)
        if remaining > 5.0:
            best_h, best_c5 = gradient_flow_optimize(best_h,
                                                     best_c5,
                                                     remaining,
                                                     rng)

    # ----------------------------------------------------------
    # 10.6  full LP refinement (all shifts are taken into account)
    remaining = max(0.0, budget_s - (time.time() - start) - 30.0)
    if remaining > 10.0:
        # use all 2·n‑1 shifts – this is the only place where we
        # increase the scope of the linearisation.
        best_h, best_c5 = lp_refine(best_h,
                                    best_c5,
                                    remaining,
                                    rng,
                                    k_worst=2 * n - 1)

    # ----------------------------------------------------------
    # 10.7  smooth projected gradient descent (may tidy up the result)
    remaining = max(0.0, budget_s - (time.time() - start) - 15.0)
    if remaining > 5.0:
        best_h, best_c5 = smooth_gradient_descent_optimize(best_h,
                                                            best_c5,
                                                            remaining,
                                                            rng)

    # ----------------------------------------------------------
    # 10.8  simulated‑annealing fine‑tuning
    remaining = max(0.0, budget_s - (time.time() - start) - 10.0)
    if remaining > 5.0:
        best_h, best_c5 = simulated_annealing_optimize(best_h,
                                                       best_c5,
                                                       remaining,
                                                       rng)

    # ----------------------------------------------------------
    # 10.9  final fine‑grained random polishing
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h,
                                             best_c5,
                                             remaining,
                                             rng)

    # ----------------------------------------------------------
    # 10.10 final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n