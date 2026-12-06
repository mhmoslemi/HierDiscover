import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection on the capped simplex {0≤x≤1, Σx = s}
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
    """ Exact C5 for the discretised step–function. """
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
    pad_len = n                # length of zero padding on each side

    while time.time() - t0 < budget_sec:
        # ---- current mismatches and the worst shift -----------------
        m = mismatches(cur_h)                     # length 2·n‑1
        worst_idx = int(np.argmax(m))             # index in [0,2·n‑2]
        worst_shift = worst_idx - (n - 1)          # true integer ℓ∗

        # ---- sub‑gradient of the worst shift -----------------------
        if worst_shift >= 0:
            h_plus  = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])   # i+ℓ = i‑s
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])      # i‑ℓ = i+s
        grad = 1.0 - h_plus - h_minus                # shape (n,)

        # ---- candidate source / destination -------------------------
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

        # ---- exact line‑search for (src,dst) -----------------------
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        src_vec = pad[src + 1 : src + 2 * n]       # h_{src+ℓ}
        dst_vec = pad[dst + 1 : dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]          # h_{src+ℓ}+h_{src‑ℓ}
        dst_sum = dst_vec + dst_vec[::-1]

        slope = src_sum - dst_sum                  # shape (2·n‑1,)

        b_star = m[worst_idx]                     # current worst value
        s_star = slope[worst_idx]                  # its slope (≤0)

        cand = [0.0, max_transfer]

        # points where another shift overtakes the current worst one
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

        # ---- apply the move if it improves -------------------------
        if new_val < cur_val - 1e-12:
            cur_h[src] -= delta
            cur_h[dst] += delta
            cur_val = new_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
        else:
            # fallback: try a few random two‑point transfers (cheap)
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

        # occasional re‑projection to keep exact feasibility
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Simple random two‑point hill‑climb (fine polishing)
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """ Very simple random move hill‑climb, useful for diversification. """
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
    """ Return a {0,1}‑vector of length n with exactly target_sum ones. """
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# ----------------------------------------------------------------------
# 7.  Linear‑programming refinement (local linearisation of max‑mismatch)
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

        rows = []
        rhs = []
        for idx in worst_idx:
            shift = idx - (n - 1)          # ℓ  (can be negative)
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n-shift] -= cur_h[shift:]
                g[shift:]   -= cur_h[:n-shift]
            else:
                s = -shift
                g[s:]       -= cur_h[:n-s]
                g[:n-s]     -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])

        A_ub = np.vstack(rows)
        b_ub = np.array(rhs, dtype=np.float64)

        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))                # t

        c = np.concatenate([np.zeros(n), np.array([1.0])])   # minimise t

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
# 8.  Smooth projected gradient descent on the log‑sum‑exp approximation
def smooth_gradient_descent_optimize(h: np.ndarray,
                                     cur_val: float,
                                     budget_sec: float,
                                     rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Projected gradient descent on the smoothed objective
    fβ(h) = (1/β)·log Σℓ exp(β·mℓ), where mℓ are the mismatches.
    A schedule of increasing β drives the solution towards the true
    ℓ∞‑objective.
    """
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

        m = mismatches(cur_h)                     # length 2·n‑1
        max_m = m.max()
        shifted = beta * (m - max_m)               # avoid overflow
        exps = np.exp(shifted)
        w = exps / exps.sum()                      # soft‑max weights

        # gradient of the smoothed objective
        corr1 = np.correlate(w, cur_h, mode='full')
        corr2 = np.correlate(w[::-1], cur_h, mode='full')
        offset = n - 1
        c1 = corr1[offset:offset + n]
        c2 = corr2[offset:offset + n]
        grad = 1.0 - c1 - c2                       # direction that *increases* fβ

        # descent step (projected)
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
# 9.  Main optimisation driver – the improved version
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) beats the target
    bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()
    total_budget = float(budget_s)

    # ------------------------------------------------------------------
    # 9.1  Choose a reasonably fine grid
    if total_budget > 600:
        n = 1000
    elif total_budget > 300:
        n = 800
    else:
        n = 600
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # ------------------------------------------------------------------
    # 9.2  Initialise from the supplied construction (interpolated if needed)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        old_n = init.shape[0]
        old_dx = 2.0 / old_n
        xs_old = np.linspace(0.0, 2.0, old_n, endpoint=False) + old_dx / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    best_h = proj_capsimplex(init, target_sum)
    best_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 9.3  Fast random‑restart phase (the heavy‑lifting part)
    # keep ~30 % of the remaining budget for the final polishing phases
    while True:
        remaining = total_budget - (time.time() - start)
        if remaining < 50.0:                     # leave time for final refinements
            break

        # allocate a modest chunk (≈7 s) to each restart
        chunk = min(7.0, remaining * 0.2)

        # random start – binary with prob 0.5, otherwise continuous
        if rng.rand() < 0.5:
            h0 = random_binary_vector(n, target_sum, rng)
        else:
            h0 = rng.rand(n)
            h0 = proj_capsimplex(h0, target_sum)

        # short gradient‑flow optimisation
        h0, val0 = gradient_flow_optimize(h0,
                                          compute_c5(h0),
                                          chunk * 0.7,
                                          rng)

        # quick LP refinement (helps to escape shallow minima)
        h0, val0 = lp_refine(h0,
                             val0,
                             chunk * 0.3,
                             rng,
                             k_worst=120)

        if val0 < best_c5:
            best_h, best_c5 = h0, val0

    # ------------------------------------------------------------------
    # 9.4  Long gradient‑flow refinement on the best candidate
    remaining = total_budget - (time.time() - start)
    if remaining > 20.0:
        # give roughly half of the remaining time to this phase
        gf_budget = min(remaining * 0.45, remaining - 20.0)
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 gf_budget,
                                                 rng)

    # ------------------------------------------------------------------
    # 9.5  Larger LP refinement (more worst shifts) and a second gradient flow
    remaining = total_budget - (time.time() - start)
    if remaining > 15.0:
        lp_budget = min(remaining * 0.3, remaining - 15.0)
        best_h, best_c5 = lp_refine(best_h,
                                    best_c5,
                                    lp_budget,
                                    rng,
                                    k_worst=min(200, 2 * n - 1))
        # a short gradient‑flow after the LP can harvest the new degrees of freedom
        remaining = total_budget - (time.time() - start)
        if remaining > 5.0:
            best_h, best_c5 = gradient_flow_optimize(best_h,
                                                     best_c5,
                                                     min(remaining * 0.4, remaining - 5.0),
                                                     rng)

    # ------------------------------------------------------------------
    # 9.6  Smooth projected gradient descent (log‑sum‑exp surrogate)
    remaining = total_budget - (time.time() - start)
    if remaining > 8.0:
        best_h, best_c5 = smooth_gradient_descent_optimize(best_h,
                                                            best_c5,
                                                            remaining,
                                                            rng)

    # ------------------------------------------------------------------
    # 9.7  Final fine‑grained random polishing
    remaining = total_budget - (time.time() - start)
    if remaining > 2.0:
        best_h, best_c5 = generic_hill_climb(best_h,
                                             best_c5,
                                             remaining,
                                             rng)

    # ------------------------------------------------------------------
    # 9.8  Final feasibility clean‑up and return
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n