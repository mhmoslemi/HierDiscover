import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt

# --------------------------------------------------------------
# 1. projection on the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s}."""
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


# --------------------------------------------------------------
# 2. correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discretised step–function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# --------------------------------------------------------------
# 3. smooth approximation of the max (used for a short SLSQP warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# --------------------------------------------------------------
# 4. greedy gradient flow (exact line‑search for the best src/dst pair)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly move mass from the point with the largest positive gradient
    (for the worst shift) to the point with the most negative gradient.
    For the selected (src,dst) pair the analytically optimal transfer δ
    is evaluated exactly.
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
            # nothing can be moved – stop
            break

        src_candidates = np.where(src_mask)[0]
        dst_candidates = np.where(dst_mask)[0]

        # most promising source / destination (global extrema)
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


# --------------------------------------------------------------
# 5. simple random two‑point hill‑climb (fine polishing)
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


# --------------------------------------------------------------
# 6. helper – create a random binary feasible vector
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    """Return a {0,1}‑vector of length n with exactly target_sum ones."""
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# --------------------------------------------------------------
# 7. New optimisation stage – linear‑programming move
def lp_iterative_optimize(h: np.ndarray,
                          cur_val: float,
                          budget_sec: float,
                          rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Solve a linear programme that searches for the best simultaneous
    re‑distribution of mass (vector d) that reduces the maximal mismatch.
    The LP is:

        minimise   t
        subject to m + G·d ≤ t
                    Σ d_i = 0
                    -h_i ≤ d_i ≤ 1‑h_i

    where G is the gradient matrix (one row per shift).
    The direction d is applied (full step, or a scaled backtrack) and the
    process repeats while improvement is possible.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        # 1) current mismatches
        m = mismatches(cur_h)               # length L = 2·n‑1
        L = m.shape[0]

        # 2) build the full gradient matrix G (L×n)
        G = np.empty((L, n), dtype=np.float64)
        # shifts = -(n-1)…+(n-1)
        for idx, ell in enumerate(range(-n + 1, n)):
            if ell >= 0:
                h_plus  = np.concatenate([cur_h[ell:], np.zeros(ell)])
                h_minus = np.concatenate([np.zeros(ell), cur_h[:n - ell]])
            else:
                s = -ell
                h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])
                h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
            G[idx, :] = 1.0 - h_plus - h_minus

        # 3) set up the linear programme  minimise t
        #    m + G·d ≤ t   ⇔   G·d - t ≤ -m
        c = np.concatenate([np.zeros(n), [1.0]])                # objective: minimise t
        A_ub = np.hstack([G, -np.ones((L, 1))])
        b_ub = -m
        A_eq = np.concatenate([np.ones((1, n)), np.zeros((1, 1))], axis=1)
        b_eq = np.array([0.0])

        bounds = [( -cur_h[i], 1.0 - cur_h[i]) for i in range(n)] + [(None, None)]

        # use the high‑performance HiGHS interior‑point solver
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                         A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs',
                         options={'presolve': True, 'time_limit': int(budget_sec - (time.time() - t0))})

        if not res.success:
            # could not find a feasible direction – stop
            break

        d_opt = res.x[:n]
        t_opt = res.x[-1]

        # current worst mismatch
        cur_max = m.max()
        # if the linearised optimum does not beat the present worst value – stop
        if t_opt >= cur_max - 1e-9:
            break

        # try the full step suggested by the LP
        trial_h = cur_h + d_opt
        trial_h = np.clip(trial_h, 0.0, 1.0)          # protect against tiny numerical drift
        trial_h = proj_capsimplex(trial_h, target_sum)   # enforce exact feasibility
        trial_val = compute_c5(trial_h)

        if trial_val < cur_val - 1e-12:
            cur_h, cur_val = trial_h, trial_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
            continue

        # otherwise back‑track with a few scaling factors
        improved = False
        for alpha in (0.5, 0.25, 0.125, 0.0625):
            trial_h = cur_h + alpha * d_opt
            trial_h = np.clip(trial_h, 0.0, 1.0)
            trial_h = proj_capsimplex(trial_h, target_sum)
            trial_val = compute_c5(trial_h)
            if trial_val < cur_val - 1e-12:
                cur_h, cur_val = trial_h, trial_val
                if cur_val < best_val:
                    best_h, best_val = cur_h.copy(), cur_val
                improved = True
                break
        if not improved:
            break     # no usable step – exit

    return best_h, best_val


# --------------------------------------------------------------
# 8. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) satisfying the
    Erdős minimum‑overlap constraints and (hopefully) beating the target
    0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ----------------------------------------------------------
    # 8.1  Discretisation – a reasonably fine grid, adapt to the budget
    n = 800 if budget_s > 200 else 500
    if n % 2 == 1:
        n += 1
    target_sum = n // 2          # integer because n is even
    dx = 2.0 / n

    # ----------------------------------------------------------
    # 8.2  Initialise from the supplied construction (if any)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        # linear interpolation onto the new grid
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 8.3  Optional short SLSQP warm‑up (smooth max)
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
    # 8.4  Broad random search + very short gradient refinement
    remaining = max(0.0, budget_s - (time.time() - start) - 200.0)
    if remaining > 30.0:
        n_restart = int(max(5, remaining // 30))
        per_restart = remaining / n_restart
        for _ in range(n_restart):
            rnd = random_binary_vector(n, target_sum, rng)
            short_budget = min(0.5, per_restart * 0.3)
            rnd, rnd_val = gradient_flow_optimize(rnd, compute_c5(rnd), short_budget, rng)
            if rnd_val < best_c5:
                best_h, best_c5 = rnd, rnd_val

    # ----------------------------------------------------------
    # 8.5  LP‑based global mass‑re‑distribution
    remaining = max(0.0, budget_s - (time.time() - start) - 120.0)
    if remaining > 20.0:
        best_h, best_c5 = lp_iterative_optimize(best_h, best_c5, remaining, rng)

    # ----------------------------------------------------------
    # 8.6  Main deterministic gradient flow (most of the remaining time)
    remaining = max(0.0, budget_s - (time.time() - start) - 30.0)
    if remaining > 10.0:
        best_h, best_c5 = gradient_flow_optimize(best_h, best_c5, remaining, rng)

    # ----------------------------------------------------------
    # 8.7  Final fine‑grained random polishing
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h, best_c5, remaining, rng)

    # ----------------------------------------------------------
    # 8.8  Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 8.9  Return the solution
    return best_h, final_c5, n