import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection on the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx = s}."""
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
    """m[ℓ] = Σ_i h[i]·(1−h[i+ℓ]), ℓ = −(n−1)…+(n−1)."""
    return np.correlate(h, 1.0 - h, mode='full')

def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discretised step–function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx

# ----------------------------------------------------------------------
# 3.  Smooth approximation of the max (used for SLSQP warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta

# ----------------------------------------------------------------------
# 4.  Greedy gradient flow (exact line‑search for the best src/dst pair)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """Move mass from a point with positive gradient to a point with negative gradient.
    Exact line‑search for the chosen pair."""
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

        # build the gradient of the worst shift
        if worst_shift >= 0:
            h_plus = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus = np.concatenate([np.zeros(s), cur_h[:n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus

        src_mask = (grad > 1e-12) & (cur_h > 1e-12)
        dst_mask = (grad < -1e-12) & (cur_h < 1.0 - 1e-12)

        if not src_mask.any() or not dst_mask.any():
            break

        src = np.argmax(grad * src_mask)          # strongest positive gradient
        dst = np.argmin(grad * dst_mask)           # strongest negative gradient

        max_transfer = min(cur_h[src], 1.0 - cur_h[dst])
        if max_transfer <= 0.0:
            break

        # exact line‑search for (src,dst)
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])
        src_vec = pad[src + 1 : src + 2 * n]       # h_{src+ℓ}
        dst_vec = pad[dst + 1 : dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]          # h_{src+ℓ}+h_{src−ℓ}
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
            # fallback: a few random two‑point transfers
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
    """Very simple random move hill‑climb."""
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
# 7.  Linear‑programming refinement (iterative, many worst shifts)
def lp_refine_iterative(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState,
                        k_worst: int = 200,
                        max_iter: int = 20) -> (np.ndarray, float):
    """Repeatedly solve a small LP that linearises the max‑overlap around the
    current point and moves many coordinates at once."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    t0 = time.time()
    it = 0
    while time.time() - t0 < budget_sec and it < max_iter:
        m = mismatches(cur_h)
        # take the k_worst shifts with largest mismatch (or those close to the max)
        sorted_idx = np.argsort(-m)
        worst_idx = sorted_idx[:k_worst]

        rows = []
        rhs = []
        for idx in worst_idx:
            shift = idx - (n - 1)          # ℓ
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n - shift] -= cur_h[shift:]
                g[shift:]     -= cur_h[:n - shift]
            else:
                s = -shift
                g[s:]         -= cur_h[:n - s]
                g[:n - s]     -= cur_h[s:]
            # row = [g , -1]  (t has coeff -1)
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])            # because we need g·δ - t ≤ -mℓ
        A_ub = np.vstack(rows)                     # (k_worst , n+1)
        b_ub = np.array(rhs, dtype=np.float64)

        # equality: Σ δ_i = 0
        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        # bounds for δ_i (stay inside [0,1]) and free for t
        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))

        c = np.concatenate([np.zeros(n), np.array([1.0])])   # minimise t

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds, method='highs',
                          options={'presolve': True})
        if not res.success:
            break

        delta = res.x[:n]

        # maximum feasible scaling factor (stay in [0,1])
        alphas = []
        for i, d in enumerate(delta):
            if d > 1e-12:
                alphas.append((1.0 - cur_h[i]) / d)
            elif d < -1e-12:
                alphas.append(cur_h[i] / (-d))
        alpha_max = min([1.0] + alphas) if alphas else 1.0

        # back‑tracking line search on the true C5
        improved = False
        alpha = alpha_max
        for _ in range(12):
            new_h = cur_h + alpha * delta
            new_h = np.clip(new_h, 0.0, 1.0)
            new_h = proj_capsimplex(new_h, target_sum)
            new_val = compute_c5(new_h)
            if new_val < cur_val - 1e-12:
                cur_h, cur_val = new_h, new_val
                if new_val < best_val:
                    best_h, best_val = new_h.copy(), new_val
                improved = True
                break
            else:
                alpha *= 0.5
        if not improved:
            break
        it += 1
    return best_h, best_val

# ----------------------------------------------------------------------
# 8.  Smooth projected gradient descent on the log‑sum‑exp approximation
def smooth_gradient_descent_optimize(h: np.ndarray,
                                     cur_val: float,
                                     budget_sec: float,
                                     rng: np.random.RandomState) -> (np.ndarray, float):
    """Projected gradient descent on the smoothed objective
    fβ(h) = (1/β)·log Σℓ exp(β·mℓ)."""
    n = h.shape[0]
    target_sum = n // 2
    best_h, best_val = h.copy(), cur_val
    cur_h, cur_val = h.copy(), cur_val

    t0 = time.time()
    betas = [1.0, 5.0, 20.0, 80.0, 200.0, 800.0, 3000.0, 10000.0]
    beta_idx = 0
    step = 0.2

    while time.time() - t0 < budget_sec:
        elapsed = (time.time() - t0) / budget_sec
        if beta_idx < len(betas) - 1 and elapsed > (beta_idx + 1) / len(betas):
            beta_idx += 1
        beta = betas[beta_idx]

        m = mismatches(cur_h)                # length 2·n‑1
        max_m = m.max()
        shifted = beta * (m - max_m)
        exps = np.exp(shifted)                # safe, max ≤ 1
        w = exps / exps.sum()

        # gradient of the smoothed max
        corr1 = np.correlate(w, cur_h, mode='full')
        corr2 = np.correlate(w[::-1], cur_h, mode='full')
        offset = n - 1
        c1 = corr1[offset:offset + n]
        c2 = corr2[offset:offset + n]
        grad = 1.0 - c1 - c2

        # back‑tracking line search (true C5 as merit)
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
            else:
                step_cur *= 0.5
        if not improved:
            # tiny random perturbation to escape potential stagnation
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
# 9.  Simulated annealing (non‑monotone two‑point transfers)
def simulated_annealing_optimize(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Very simple SA: move a small amount from i to j, accept uphill moves
    with probability exp(−Δ/temperature)."""
    n = h.shape[0]
    target_sum = n // 2
    cur_h = h.copy()
    cur_val = cur_val
    best_h, best_val = cur_h.copy(), cur_val

    t0 = time.time()
    # initial temperature – a few percent of the current objective
    temp0 = 0.02 * cur_val if cur_val > 0 else 0.01

    while time.time() - t0 < budget_sec:
        elapsed = (time.time() - t0) / budget_sec
        temp = temp0 * (1.0 - elapsed)   # linear cooling

        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_transfer = min(cur_h[i], 1.0 - cur_h[j])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        diff = val - cur_val
        if diff < -1e-12 or rng.rand() < np.exp(-diff / (temp + 1e-12)):
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val

        # occasional tiny random jitter to keep diversity
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h + rng.randn(n) * 0.005, target_sum)
            cur_h = np.clip(cur_h, 0.0, 1.0)
            cur_val = compute_c5(cur_h)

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
    # Resolution (more points give a finer search)
    if budget_s > 300:
        n = 1000
    else:
        n = 800
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # ----------------------------------------------------------
    # Initialise from the supplied construction (if any)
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
    # Phase 1 – gradient‑flow warm‑up (≈20 % of the budget)
    remaining = budget_s - (time.time() - start)
    if remaining > 5.0:
        phase_time = min(0.2 * budget_s, remaining * 0.2)
        best_h, best_c5 = gradient_flow_optimize(best_h, best_c5, phase_time, rng)

    # ----------------------------------------------------------
    # Phase 2 – random restarts + gradient‑flow polishing
    remaining = budget_s - (time.time() - start)
    if remaining > 30.0:
        n_restart = max(2, int(remaining // 30))
        per_restart = remaining / n_restart
        for _ in range(n_restart):
            # binary start
            rnd = random_binary_vector(n, target_sum, rng)
            rnd, val = gradient_flow_optimize(rnd, compute_c5(rnd),
                                              min(0.5, per_restart * 0.3), rng)
            if val < best_c5:
                best_h, best_c5 = rnd, val

            # continuous random start
            cont = rng.rand(n)
            cont = proj_capsimplex(cont, target_sum)
            cont, val = gradient_flow_optimize(cont, compute_c5(cont),
                                               min(0.5, per_restart * 0.3), rng)
            if val < best_c5:
                best_h, best_c5 = cont, val

    # ----------------------------------------------------------
    # Phase 3 – iterative LP refinement (many worst shifts)
    remaining = budget_s - (time.time() - start)
    if remaining > 10.0:
        # spend most of the remaining time here, keep a bit for later phases
        lp_time = min(remaining * 0.6, remaining - 5.0)
        best_h, best_c5 = lp_refine_iterative(best_h, best_c5, lp_time,
                                              rng, k_worst=200, max_iter=20)

    # ----------------------------------------------------------
    # Phase 4 – smooth projected gradient descent (log‑sum‑exp)
    remaining = budget_s - (time.time() - start)
    if remaining > 5.0:
        best_h, best_c5 = smooth_gradient_descent_optimize(best_h,
                                                            best_c5,
                                                            remaining,
                                                            rng)

    # ----------------------------------------------------------
    # Phase 5 – simulated annealing fine tuning
    remaining = budget_s - (time.time() - start)
    if remaining > 5.0:
        best_h, best_c5 = simulated_annealing_optimize(best_h,
                                                       best_c5,
                                                       remaining,
                                                       rng)

    # ----------------------------------------------------------
    # Phase 6 – final random hill‑climb
    remaining = budget_s - (time.time() - start)
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h,
                                             best_c5,
                                             remaining,
                                             rng)

    # ----------------------------------------------------------
    # Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n