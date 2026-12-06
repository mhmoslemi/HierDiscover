import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
from scipy.signal import fftconvolve

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto the capped simplex."""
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
# 2. Mismatch (cross‑correlation) and C5 evaluation (FFT version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    # convolution with a reversed partner = cross‑correlation
    return fftconvolve(h, (1.0 - h)[::-1], mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discretised step–function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smooth approximation of the max (used for a short SLSQP warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Gradient flow optimisation (pairwise exact line‑search)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """Repeatedly move mass from a source with positive gradient to a sink
    with negative gradient, solving the exact line‑search for a pair."""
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

        # gradient of the worst shift
        if worst_shift >= 0:
            h_plus  = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus   # size n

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

        src_vec = pad[src + 1 : src + 2 * n]      # h_{src+ℓ}
        dst_vec = pad[dst + 1 : dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]        # h_{src+ℓ}+h_{src‑ℓ}
        dst_sum = dst_vec + dst_vec[::-1]

        slope = src_sum - dst_sum                # contribution of the move to every shift

        b_star = m[worst_idx]
        s_star = slope[worst_idx]

        cand = [0.0, max_transfer]

        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]          # negative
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
            # cheap random two‑point attempts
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
# 5. Random binary feasible vector
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    """Return a {0,1}‑vector of length n with exactly target_sum ones."""
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# ----------------------------------------------------------------------
# 6. Local LP refinement (worst‑shift version – kept for safety)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              k_worst: int = 120) -> (np.ndarray, float):
    """Small LP moving many coordinates at once, using only the k_worst shifts."""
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
                g[:n-shift] -= cur_h[shift:]
                g[shift:]   -= cur_h[:n-shift]
            else:
                s = -shift
                g[s:]      -= cur_h[:n-s]
                g[:n-s]    -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])

        A_ub = np.vstack(rows)
        b_ub = np.array(rhs, dtype=np.float64)

        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)] + [(None, None)]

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
# 7. Simulated annealing (optional polishing)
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
    T0 = 0.015
    while time.time() - t0 < budget_sec:
        elapsed = time.time() - t0
        frac = elapsed / budget_sec
        T = T0 * max(0.0, 1.0 - frac)          # linear cooling

        i = rng.randint(n)
        j = rng.randint(n)
        if i == j:
            continue
        if cur_h[i] < cur_h[j]:
            i, j = j, i
        max_transfer = min(cur_h[i], 1.0 - cur_h[j])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        trial_c5 = compute_c5(trial)
        dE = trial_c5 - cur_c5
        if dE < 0.0 or rng.rand() < np.exp(-dE / (T + 1e-15)):
            cur_h = trial
            cur_c5 = trial_c5
            if cur_c5 < best_c5:
                best_h, best_c5 = cur_h.copy(), cur_c5
        if rng.rand() < 0.001:
            cur_h = np.clip(cur_h, 0.0, 1.0)

    return best_h, best_c5


# ----------------------------------------------------------------------
# 8. Random two‑point hill‑climb (fine polishing)
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Very simple random move hill‑climb, useful for diversification."""
    n = h.shape[0]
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
            trial = proj_capsimplex(trial, n // 2)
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
# 9. Global LP refinement (all shifts)
def global_lp_refine(h: np.ndarray,
                     cur_val: float,
                     budget_sec: float,
                     rng: np.random.RandomState,
                     max_iters: int = 8) -> (np.ndarray, float):
    """Solve a LP that linearises *all* shift constraints simultaneously.
    After each LP we accept the full step if it improves the true C5,
    otherwise we back‑track with a simple binary line‑search."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    start = time.time()
    it = 0
    while time.time() - start < budget_sec and it < max_iters:
        # 1) current mismatches
        m = mismatches(cur_h)                       # length 2·n‑1
        # 2) build the full LP matrix (rows = 2·n‑1)
        rows = np.empty((2 * n - 1, n + 1), dtype=np.float64)
        for idx in range(2 * n - 1):
            shift = idx - (n - 1)
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                sh = shift
                if sh != 0:
                    g[:n - sh] -= cur_h[sh:]
                    g[sh:]      -= cur_h[:n - sh]
                else:                     # sh == 0 ⇒ g = 1‑2h
                    g -= 2.0 * cur_h
            else:
                s = -shift
                g[s:]   -= cur_h[:n - s]
                g[:n - s] -= cur_h[s:]
            rows[idx, :n] = g
            rows[idx, n] = -1.0                # coefficient of the auxiliary variable t
        A_ub = rows
        b_ub = -m.astype(np.float64)

        # 3) equality (sum of deltas = 0)
        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        # 4) variable bounds
        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)] + [(None, None)]

        # 5) objective (minimise t)
        c = np.concatenate([np.zeros(n), np.array([1.0])])

        # 6) solve the LP
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True})
        if not res.success:
            break

        delta = res.x[:n]

        # try the full step first
        trial_h = cur_h + delta
        trial_h = np.clip(trial_h, 0.0, 1.0)
        trial_h = proj_capsimplex(trial_h, target_sum)
        trial_val = compute_c5(trial_h)

        if trial_val < cur_val - 1e-12:
            cur_h, cur_val = trial_h, trial_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
            it += 1
            continue

        # line‑search on the segment 0 … 1·delta
        lam_low = 0.0
        lam_high = 1.0
        best_lam_h = None
        best_lam_val = cur_val
        for _ in range(12):
            lam = (lam_low + lam_high) / 2.0
            trial_h = cur_h + lam * delta
            trial_h = np.clip(trial_h, 0.0, 1.0)
            trial_h = proj_capsimplex(trial_h, target_sum)
            trial_val = compute_c5(trial_h)
            if trial_val < cur_val - 1e-12:
                lam_low = lam
                best_lam_h = trial_h.copy()
                best_lam_val = trial_val
            else:
                lam_high = lam

        if best_lam_h is not None:
            cur_h, cur_val = best_lam_h, best_lam_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
            it += 1
            continue
        # no improvement possible → stop
        break

    return best_h, best_val


# ----------------------------------------------------------------------
# 10. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) beats the target
    bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ----------------------------------------------------------
    # 10.1 discretisation (keep it modest – 800 points works well)
    n = 800 if budget_s > 200 else 500
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 10.3 short SLSQP warm‑up (smooth max)
    slsqp_time = min(0.05 * budget_s, 30.0)
    if slsqp_time > 5.0:
        betas = [50.0, 300.0, 1500.0, 7000.0, 15000.0]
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
                                   bounds=bounds, constraints=cons, options=opts)
            except Exception:
                continue
            if res.success:
                cand = proj_capsimplex(res.x, target_sum)
                cand_val = compute_c5(cand)
                if cand_val < best_c5:
                    best_h, best_c5 = cand, cand_val

    # ----------------------------------------------------------
    # 10.4 broad random search + tiny deterministic refinement
    remaining = max(0.0, budget_s - (time.time() - start) - 200.0)
    if remaining > 30.0:
        n_restart = int(max(5, remaining // 30))
        per_restart = remaining / n_restart
        for _ in range(n_restart):
            rnd = random_binary_vector(n, target_sum, rng)
            short_budget = min(0.5, per_restart * 0.3)
            rnd, rnd_val = gradient_flow_optimize(rnd,
                                                   compute_c5(rnd),
                                                   short_budget,
                                                   rng)
            if rnd_val < best_c5:
                best_h, best_c5 = rnd, rnd_val

    # ----------------------------------------------------------
    # 10.5 main deterministic gradient flow (most of the remaining time)
    remaining = max(0.0, budget_s - (time.time() - start) - 50.0)
    if remaining > 15.0:
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 remaining,
                                                 rng)

    # ----------------------------------------------------------
    # 10.6 **global LP refinement** – new ingredient (all shifts)
    remaining = max(0.0, budget_s - (time.time() - start) - 40.0)
    if remaining > 10.0:
        # give it up to half of the remaining budget, but no more than 80 s
        lp_time = min(remaining * 0.5, 80.0)
        best_h, best_c5 = global_lp_refine(best_h,
                                           best_c5,
                                           lp_time,
                                           rng,
                                           max_iters=6)

    # ----------------------------------------------------------
    # 10.7 local LP refinement (the original, cheap version)
    remaining = max(0.0, budget_s - (time.time() - start) - 30.0)
    if remaining > 5.0:
        best_h, best_c5 = lp_refine(best_h, best_c5, remaining, rng, k_worst=120)

    # ----------------------------------------------------------
    # 10.8 simulated‑annealing phase
    remaining = max(0.0, budget_s - (time.time() - start) - 10.0)
    if remaining > 10.0:
        n_anneal_starts = max(1, int(remaining // 30))
        per_start = remaining / n_anneal_starts
        for r in range(n_anneal_starts):
            start_vec = best_h.copy() if r == 0 else random_binary_vector(n, target_sum, rng).astype(float)
            start_val = compute_c5(start_vec)
            cand_h, cand_val = simulated_annealing_optimize(start_vec,
                                                            start_val,
                                                            per_start * 0.9,
                                                            rng)
            if cand_val < best_c5:
                best_h, best_c5 = cand_h, cand_val

    # ----------------------------------------------------------
    # 10.9 final fine‑grained random polishing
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

    # ----------------------------------------------------------
    return best_h, final_c5, n