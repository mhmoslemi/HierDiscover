import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 1.  Projection on the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx = s}."""
    lo = -np.max(v) - 1.0
    hi = np.max(v) + 1.0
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
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discretised step–function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Gradient‑flow optimisation (exact line‑search)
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

        # sub‑gradient for the worst shift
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

        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])
        src_vec = pad[src + 1: src + 2 * n]
        dst_vec = pad[dst + 1: dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]
        dst_sum = dst_vec + dst_vec[::-1]
        slope = src_sum - dst_sum

        b_star = m[worst_idx]
        s_star = slope[worst_idx]

        cand = [0.0, max_transfer]
        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]          # negative numbers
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
            # occasional cheap random two‑point move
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
# 4.  Random binary vector (exactly target_sum ones)
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# ----------------------------------------------------------------------
# 5.  LP‑refinement (using only the k worst shifts)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              k_worst: int = 80) -> (np.ndarray, float):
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

        rows = []
        rhs = []
        for idx in worst_idx:
            shift = idx - (n - 1)
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n - shift] -= cur_h[shift:]
                g[shift:]   -= cur_h[:n - shift]
            else:
                s = -shift
                g[s:]       -= cur_h[:n - s]
                g[:n - s]   -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])

        A_ub = np.vstack(rows)
        b_ub = np.array(rhs, dtype=np.float64)

        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))                # t free

        c = np.concatenate([np.zeros(n), np.array([1.0])])

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds, method='highs',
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
# 6.  Full‑LP refinement (all shifts at once)
def lp_full_refine(h: np.ndarray,
                   cur_val: float,
                   budget_sec: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Linear programme that simultaneously improves *all* mismatches.
    Variables: δ_i (change of h_i) and τ (new maximal mismatch).
    Constraints:   m_ℓ + ∑_i g_i(ℓ)·δ_i ≤ τ   for every shift ℓ.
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

        rows = []
        rhs = []
        # build a row for each shift
        for idx in range(len(m)):
            shift = idx - (n - 1)
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n - shift] -= cur_h[shift:]
                g[shift:]   -= cur_h[:n - shift]
            else:
                s = -shift
                g[s:]       -= cur_h[:n - s]
                g[:n - s]   -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])

        A_ub = np.vstack(rows)
        b_ub = np.array(rhs, dtype=np.float64)

        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))         # τ free

        c = np.concatenate([np.zeros(n), np.array([1.0])])   # minimise τ

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds, method='highs',
                          options={'presolve': True})

        if not res.success:
            break

        delta = res.x[:n]
        tau   = res.x[-1]

        # accept only if the true maximal mismatch really improves
        if tau < cur_val - 1e-9:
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
        else:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 7.  Smooth projected gradient descent on the log‑sum‑exp max approximation
def smooth_gradient_descent_optimize(h: np.ndarray,
                                     cur_val: float,
                                     budget_sec: float,
                                     rng: np.random.RandomState) -> (np.ndarray, float):
    n = h.shape[0]
    target_sum = n // 2
    best_h, best_val = h.copy(), cur_val
    cur_h, cur_val = h.copy(), cur_val

    t0 = time.time()
    betas = [0.5, 1.0, 2.0, 5.0, 12.0, 30.0, 80.0, 200.0, 500.0, 1500.0,
             4000.0, 8000.0, 20000.0]          # finer schedule
    beta_idx = 0
    step = 0.25

    while time.time() - t0 < budget_sec:
        elapsed = (time.time() - t0) / budget_sec
        if beta_idx < len(betas) - 1 and elapsed > (beta_idx + 1) / len(betas):
            beta_idx += 1
        beta = betas[beta_idx]

        m = mismatches(cur_h)
        max_m = m.max()
        shifted = beta * (m - max_m)
        exps = np.exp(shifted)
        w = exps / exps.sum()

        # correlations needed for the gradient
        corr1 = np.correlate(w, cur_h, mode='full')
        corr2 = np.correlate(w[::-1], cur_h, mode='full')
        offset = n - 1
        c1 = corr1[offset:offset + n]
        c2 = corr2[offset:offset + n]
        grad = 1.0 - c1 - c2                     # direction that *increases* the smooth max

        # back‑tracking line search on the true C5
        step_cur = step
        improved = False
        for _ in range(12):
            trial = cur_h - step_cur * grad
            trial = proj_capsimplex(trial, target_sum)
            val = compute_c5(trial)
            if val < cur_val - 1e-12:
                cur_h, cur_val = trial, val
                if val < best_val:
                    best_h, best_val = trial.copy(), val
                improved = True
                break
            step_cur *= 0.5

        if not improved:
            # tiny random perturbation if we got stuck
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
# 8.  Simple random two‑point hill‑climb (fine polishing)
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
# 9.  Very short simulated‑annealing optimiser
def simulated_annealing_optimize(h: np.ndarray,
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

    # initial temperature – a modest fraction of the current bound
    T0 = max(1e-3, cur_val * 0.1)
    while time.time() - t0 < budget_sec:
        elapsed = (time.time() - t0) / budget_sec
        T = T0 * (0.01 ** elapsed)            # exponential cooling to 1 % of T0

        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_tr = min(cur_h[i], 1.0 - cur_h[j])
        if max_tr <= 0.0:
            continue
        delta = rng.rand() * max_tr
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta                     # sum is preserved, bounds respected
        val = compute_c5(trial)
        dE = val - cur_val
        if dE < 0.0 or rng.rand() < np.exp(-dE / T):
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
    # 10.1  Choose discretisation size – larger n gives a finer search
    if budget_s > 600:
        n = 1200
    elif budget_s > 300:
        n = 1000
    else:
        n = 800
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # ----------------------------------------------------------
    # 10.2  Initialise from the supplied construction (if any)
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
    # 10.3  Phase 1 – gradient‑flow (large chunk of the budget)
    remaining = budget_s - (time.time() - start)
    phase1 = min(remaining * 0.30, remaining - 50.0)   # keep about 50 s for later phases
    if phase1 > 5.0:
        cur_h, cur_val = gradient_flow_optimize(best_h, best_c5, phase1, rng)
        if cur_val < best_c5:
            best_h, best_c5 = cur_h, cur_val

    # ----------------------------------------------------------
    # 10.4  Phase 2 – LP refinement on the *k* worst shifts
    remaining = budget_s - (time.time() - start)
    phase2 = min(remaining * 0.15, remaining - 40.0)
    if phase2 > 5.0:
        cur_h, cur_val = lp_refine(best_h, best_c5, phase2, rng, k_worst=150)
        if cur_val < best_c5:
            best_h, best_c5 = cur_h, cur_val

    # ----------------------------------------------------------
    # 10.5  Phase 3 – Full‑LP refinement (all shifts at once)
    remaining = budget_s - (time.time() - start)
    phase3 = min(remaining * 0.10, remaining - 30.0)
    if phase3 > 5.0:
        cur_h, cur_val = lp_full_refine(best_h, best_c5, phase3, rng)
        if cur_val < best_c5:
            best_h, best_c5 = cur_h, cur_val

    # ----------------------------------------------------------
    # 10.6  Phase 4 – smooth projected gradient descent (log‑sum‑exp)
    remaining = budget_s - (time.time() - start)
    phase4 = min(remaining * 0.25, remaining - 15.0)
    if phase4 > 5.0:
        cur_h, cur_val = smooth_gradient_descent_optimize(best_h, best_c5, phase4, rng)
        if cur_val < best_c5:
            best_h, best_c5 = cur_h, cur_val

    # ----------------------------------------------------------
    # 10.7  Phase 5 – short simulated‑annealing search
    remaining = budget_s - (time.time() - start)
    phase5 = min(remaining * 0.10, remaining - 5.0)
    if phase5 > 5.0:
        cur_h, cur_val = simulated_annealing_optimize(best_h, best_c5, phase5, rng)
        if cur_val < best_c5:
            best_h, best_c5 = cur_h, cur_val

    # ----------------------------------------------------------
    # 10.8  Phase 6 – final fine‑grained hill‑climb with whatever is left
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 2.0:
        cur_h, cur_val = generic_hill_climb(best_h, best_c5, remaining, rng)
        if cur_val < best_c5:
            best_h, best_c5 = cur_h, cur_val

    # ----------------------------------------------------------
    # 10.9  Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n