import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt


# ----------------------------------------------------------------------
# 1. Euclidean projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto {0≤x≤1, Σx = s}."""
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
# 2. Correlation and evaluation of the discrete C5
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact discretised C5."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smooth approximation of the max (used by SLSQP)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Greedy exact line‑search flow (the core move)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """Repeatedly move mass from a source point to a destination point,
    choosing the pair that gives the largest exact decrease of the
    worst mismatch."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    pad_len = n

    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)                         # length 2·n‑1
        worst_idx = int(np.argmax(m))                 # index of the worst shift
        worst_shift = worst_idx - (n - 1)

        # sub‑gradient of the worst shift
        if worst_shift >= 0:
            h_plus  = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus                # shape (n,)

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

        # exact line‑search for the chosen pair
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        src_vec = pad[src + 1 : src + 2 * n]   # h_{src+ℓ}
        dst_vec = pad[dst + 1 : dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]      # h_{src+ℓ}+h_{src‑ℓ}
        dst_sum = dst_vec + dst_vec[::-1]

        slope = src_sum - dst_sum              # effect on every shift

        b_star = m[worst_idx]                 # current worst value
        s_star = slope[worst_idx]              # its slope (≤0)

        cand = [0.0, max_transfer]

        # break‑points where another shift overtakes the current worst one
        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]       # negative numbers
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
            # try a few cheap random two‑point moves as fallback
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
# 5. Simple random hill‑climb (fine polishing)
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Very small random moves, kept if they improve the bound."""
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
# 6. Random binary feasible vector (exactly n/2 ones)
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# ----------------------------------------------------------------------
# 7. Linear‑programming refinement (optionally all shifts)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              k_worst=None) -> (np.ndarray, float):
    """
    Solve a local LP that linearises the max‑overlap around the current point.
    If k_worst is None all 2·n‑1 shifts are used; otherwise only the most
    violating k_worst shifts are taken.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)                # length 2·n‑1
        if k_worst is None:
            idxs = np.argsort(-m)            # all shifts, ordered by severity
        else:
            idxs = np.argsort(-m)[:k_worst]  # only the worst k_worst

        rows = []
        rhs = []
        for idx in idxs:
            shift = idx - (n - 1)            # true integer ℓ
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n-shift] -= cur_h[shift:]
                g[shift:]   -= cur_h[:n-shift]
            else:
                s = -shift
                g[s:]       -= cur_h[:n-s]
                g[:n-s]     -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])                # g·δ – t ≤ –mℓ

        A_ub = np.vstack(rows)
        b_ub = np.array(rhs, dtype=np.float64)

        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))            # free variable t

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
# 8. Simulated‑annealing optimiser (global diversification)
def simulated_annealing_optimize(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Temperature‑guided random walk on the feasible polytope."""
    n = h.shape[0]
    cur_h = h.copy()
    cur_c5 = cur_val
    best_h = cur_h.copy()
    best_c5 = cur_c5

    t0 = time.time()
    T0 = 0.015                                          # initial temperature
    while time.time() - t0 < budget_sec:
        elapsed = time.time() - t0
        frac = elapsed / budget_sec
        T = T0 * max(0.0, 1.0 - frac)                    # linear cooling

        i = rng.randint(n)
        j = rng.randint(n)
        if i == j:
            continue

        # always move mass from the larger entry to the smaller one
        if cur_h[i] < cur_h[j]:
            i, j = j, i
        max_transfer = min(cur_h[i], 1.0 - cur_h[j])
        if max_transfer <= 0.0:
            continue

        delta = rng.rand() * max_transfer
        if delta < 1e-12:
            continue

        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta

        trial_c5 = compute_c5(trial)
        dE = trial_c5 - cur_c5
        if dE < 0.0 or rng.rand() < np.exp(-dE / (T + 1e-15)):
            cur_h, cur_c5 = trial, trial_c5
            if cur_c5 < best_c5:
                best_h, best_c5 = cur_h.copy(), cur_c5

        if rng.rand() < 0.001:                          # occasional cleaning
            cur_h = np.clip(cur_h, 0.0, 1.0)

    return best_h, best_c5


# ----------------------------------------------------------------------
# 9. Final high‑β SLSQP polishing
def slsqp_polish(h: np.ndarray,
                 target_sum: int,
                 time_budget: float,
                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Run a few SLSQP refinements with increasingly large β."""
    t0 = time.time()
    cur_h = h.copy()
    cur_val = compute_c5(cur_h)

    # a short schedule of β values – they grow quickly, driving the
    # smooth‑max to the true max.
    betas = [500.0, 3000.0, 15000.0, 60000.0]
    for beta in betas:
        if time.time() - t0 > time_budget:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': lambda x: np.sum(x) - target_sum},)
        bounds = [(0.0, 1.0)] * len(cur_h)
        opts = {'maxiter': 800, 'ftol': 1e-12, 'disp': False}
        try:
            res = opt.minimize(obj, cur_h, method='SLSQP',
                               bounds=bounds, constraints=cons,
                               options=opts)
        except Exception:
            continue

        if res.success:
            cand = proj_capsimplex(res.x, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < cur_val - 1e-12:
                cur_h, cur_val = cand, cand_val

    return cur_h, cur_val


# ----------------------------------------------------------------------
# 10. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) improves the bound.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ------------------------------------------------------------------
    # 10.1 discretisation (800 points is a good trade‑off)
    n = 800 if budget_s > 200 else 500
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # ------------------------------------------------------------------
    # 10.2 initialise from the supplied construction (if any)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 10.3 short SLSQP warm‑up (moderate β)
    warmup = min(0.04 * budget_s, 20.0)                # at most 20 s
    if warmup > 2.0:
        betas = [50.0, 300.0, 1500.0]
        t0 = time.time()
        for beta in betas:
            if time.time() - start > budget_s - warmup:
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

    # ------------------------------------------------------------------
    # 10.4 many cheap random restarts (exploration)
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    restart_budget = min(0.15 * remaining, 60.0)      # ≤ 60 s for restarts
    if restart_budget > 5.0:
        n_restart = max(5, int(restart_budget // 5.0))   # ~5 s per restart
        per_restart = restart_budget / max(1, n_restart)
        for _ in range(n_restart):
            rnd = random_binary_vector(n, target_sum, rng)
            # short gradient flow
            short = per_restart * 0.8
            rnd, rnd_val = gradient_flow_optimize(rnd,
                                                  compute_c5(rnd),
                                                  short,
                                                  rng)
            # a bite of hill‑climb
            hc_time = per_restart * 0.2
            if hc_time > 0.5:
                rnd, rnd_val = generic_hill_climb(rnd, rnd_val,
                                                  hc_time, rng)
            if rnd_val < best_c5:
                best_h, best_c5 = rnd, rnd_val

    # ------------------------------------------------------------------
    # 10.5 main deterministic gradient flow (majority of remaining time)
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    if remaining > 30.0:
        flow_time = remaining * 0.7
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 flow_time,
                                                 rng)

    # ------------------------------------------------------------------
    # 10.6 LP refinement – now using **all** shifts
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    if remaining > 5.0:
        lp_time = remaining * 0.5
        best_h, best_c5 = lp_refine(best_h, best_c5,
                                    lp_time, rng,
                                    k_worst=None)            # all constraints

    # ------------------------------------------------------------------
    # 10.7 simulated‑annealing phase (global diversification)
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    if remaining > 5.0:
        anneal_time = remaining * 0.5
        n_anneal = max(1, int(anneal_time // 30))
        per_start = anneal_time / n_anneal
        for r in range(n_anneal):
            start_vec = best_h if r == 0 else random_binary_vector(n,
                                                                  target_sum,
                                                                  rng).astype(float)
            start_val = compute_c5(start_vec)
            cand_h, cand_val = simulated_annealing_optimize(start_vec,
                                                            start_val,
                                                            per_start * 0.9,
                                                            rng)
            if cand_val < best_c5:
                best_h, best_c5 = cand_h, cand_val

    # ------------------------------------------------------------------
    # 10.8 final high‑β SLSQP polishing
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    if remaining > 5.0:
        best_h, best_c5 = slsqp_polish(best_h, target_sum,
                                      remaining, rng)

    # ------------------------------------------------------------------
    # 10.9 last hill‑climb (very fine adjustments)
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    if remaining > 2.0:
        best_h, best_c5 = generic_hill_climb(best_h,
                                             best_c5,
                                             remaining,
                                             rng)

    # ------------------------------------------------------------------
    # 10.10 clean‑up and final evaluation
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n