import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s} by a bisection on λ."""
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


# ----------------------------------------------------------------------
# 2.  Correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])  for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Smooth approximation of the max (used for a short SLSQP warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Light generic hill‑climb (random two‑point transfer)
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
# 5.  Deterministic gradient hill‑climb (extended candidate set)
def optimal_gradient_hill_climb(h: np.ndarray,
                               cur_val: float,
                               budget_sec: float,
                               rng: np.random.RandomState,
                               K_SRC: int = 15,
                               K_DST: int = 15,
                               step_initial: float = 0.30,
                               step_max: float = 0.5) -> (np.ndarray, float):
    """
    Move mass from a “source’’ (positive gradient) to a “destination’’
    (negative gradient).  For each candidate pair an exact line‑search is
    performed (including all intersection points where another shift
    catches up the current worst one).
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    step = step_initial
    eps = 1e-12
    t0 = time.time()
    pad_len = n

    while time.time() - t0 < budget_sec:
        # current mismatches and worst shift
        m = mismatches(cur_h)                     # length 2·n‑1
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
        grad = 1.0 - h_plus - h_minus                # shape (n,)

        # candidate source / target indices
        src_cand = np.where((grad > 1e-8) & (cur_h > 1e-8))[0]
        dst_cand = np.where((grad < -1e-8) & (cur_h < 1.0 - 1e-8))[0]

        if src_cand.size == 0 or dst_cand.size == 0:
            # fall back to a simple random two‑point move
            i, j = rng.randint(n, size=2)
            if i != j:
                max_transfer = min(step, cur_h[i], 1.0 - cur_h[j])
                if max_transfer > 0.0:
                    delta = rng.rand() * max_transfer
                    trial = cur_h.copy()
                    trial[i] -= delta
                    trial[j] += delta
                    val = compute_c5(trial)
                    if val < cur_val - eps:
                        cur_h, cur_val = trial, val
                        if val < best_val:
                            best_h, best_val = trial.copy(), val
                        step = min(step_max, step * 1.05)
                    else:
                        step *= 0.93
            continue

        # keep only the most promising candidates (speed vs quality)
        src_top = src_cand[np.argsort(-grad[src_cand])[:K_SRC]]
        dst_top = dst_cand[np.argsort( grad[dst_cand])[:K_DST]]

        # padded copy of the current vector – used by any pair
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        best_pair_val = cur_val
        best_pair_delta = 0.0
        best_pair_src = -1
        best_pair_dst = -1

        for src in src_top:
            src_vec = pad[src + 1 : src + 2 * n]           # h_{src+ℓ}
            src_sum = src_vec + src_vec[::-1]             # h_{src+ℓ}+h_{src‑ℓ}

            for dst in dst_top:
                if src == dst:
                    continue
                max_transfer = min(step, cur_h[src], 1.0 - cur_h[dst])
                if max_transfer <= 0.0:
                    continue

                dst_vec = pad[dst + 1 : dst + 2 * n]
                dst_sum = dst_vec + dst_vec[::-1]

                # slope of every shift when we move δ from src to dst
                slope = src_sum - dst_sum                      # shape (2·n‑1,)

                # ---- compute the set of candidate δ values (exact line search) ----
                b_star = m[worst_idx]                      # current worst value
                s_star = slope[worst_idx]                  # its slope  (≤ 0)

                cand_ds = [0.0, max_transfer]

                # intersections where another line catches up the worst one
                mask = (slope > s_star) & (m < b_star)
                if np.any(mask):
                    numer = m[mask] - b_star
                    denom = s_star - slope[mask]                # negative numbers
                    inter = numer / denom
                    good = (inter > 0.0) & (inter < max_transfer)
                    cand_ds.extend(inter[good].tolist())

                cand_ds = np.unique(np.array(cand_ds))

                # evaluate new maximal mismatch for every candidate δ
                new_vals = np.max(m[None, :] + slope[None, :] * cand_ds[:, None], axis=1)
                idx_best = np.argmin(new_vals)
                new_val = new_vals[idx_best]
                delta = cand_ds[idx_best]

                if new_val < best_pair_val - eps:
                    best_pair_val = new_val
                    best_pair_delta = delta
                    best_pair_src = src
                    best_pair_dst = dst

        # apply the best pair (if it improves the objective)
        if best_pair_val < cur_val - eps:
            cur_h[best_pair_src] -= best_pair_delta
            cur_h[best_pair_dst] += best_pair_delta
            cur_val = best_pair_val

            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val

            step = min(step_max, step * 1.07)         # become a little bolder
        else:
            step *= 0.90                         # shrink step if no improvement

        # occasional re‑projection to stay exactly feasible
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Linear‑programming refinement step
def lp_refine_step(h: np.ndarray,
                   cur_val: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """
    One LP step: minimise the worst linearised mismatch.
    Returns a possibly‑improved vector and its C5 value.
    """
    n = h.shape[0]
    m = mismatches(h)                     # shape (2*n-1,)
    rows = 2 * n - 1

    # build gradient matrix G where G[j,i] = 1 - h_{i+ℓ} - h_{i-ℓ}
    pad = np.concatenate([np.zeros(n), h, np.zeros(n)])
    G = np.empty((rows, n), dtype=np.float64)
    # shift ℓ runs from -(n-1) … (n-1)
    for shift in range(-(n - 1), n):
        idx = shift + n - 1
        start = n + shift
        end = start + n
        h_plus = pad[start:end]                 # h_{i+ℓ}
        start2 = n - shift
        end2 = start2 + n
        h_minus = pad[start2:end2]              # h_{i-ℓ}
        G[idx, :] = 1.0 - h_plus - h_minus

    # --- linear programme -------------------------------------------------
    # variables: δ_0 … δ_{n-1}, t
    c = np.zeros(n + 1)
    c[-1] = 1.0                                 # minimise t

    # inequality: G·δ - t ≤ -m
    A_ub = np.hstack([G, -np.ones((rows, 1))])
    b_ub = -m

    # equality: Σ δ_i = 0
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([0.0])

    # bounds for δ_i and t
    bounds = [(-h[i], 1.0 - h[i]) for i in range(n)] + [(0.0, None)]

    res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method='highs')

    if not res.success:
        return h, cur_val

    delta = res.x[:n]

    # line‑search on the direction δ (full step, half, quarter …)
    alphas = [1.0, 0.5, 0.25, 0.125, 0.0625]
    best_h = h
    best_val = cur_val
    best_alpha = 0.0
    for a in alphas:
        h_try = h + a * delta
        # bounds are honoured because |a|≤1
        val = compute_c5(h_try)
        if val < best_val - 1e-12:
            best_val = val
            best_h = h_try
            best_alpha = a
    if best_alpha > 0.0:
        return best_h, best_val
    else:
        return h, cur_val


# ----------------------------------------------------------------------
# 7.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) satisfying the
    Erdős minimum‑overlap constraints and (hopefully) beating the target
    0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 7.1  Discretisation – keep a reasonably fine grid (n = 600)
    n = 600                     # even,  dx = 2/n = 0.003333…
    target_sum = n // 2
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 7.2  Initialise from the supplied construction (if any)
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

    # --------------------------------------------------------------
    # 7.3  SLSQP warm‑up (quick, 10 % of budget)
    time_for_slsqp = min(budget_s * 0.10, 60.0)
    betas = [30.0, 100.0, 500.0, 2000.0]
    for beta in betas:
        if time.time() - start_time > budget_s - 200.0:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': lambda x: np.sum(x) - target_sum},)

        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 2000,
                'ftol': 1e-12,
                'disp': False}
        try:
            res = opt.minimize(obj,
                               best_h,
                               method='SLSQP',
                               bounds=bounds,
                               constraints=cons,
                               options=opts)
        except Exception:
            continue

        if res.success:
            cand = proj_capsimplex(res.x, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < best_c5:
                best_h, best_c5 = cand, cand_val

    # --------------------------------------------------------------
    # 7.4  Deterministic gradient hill‑climb (≈40 % of remaining time)
    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed - 30.0)   # keep some slack
    if remaining > 30.0:
        grad_budget = remaining * 0.45
        best_h, best_c5 = optimal_gradient_hill_climb(
            best_h, best_c5, grad_budget, rng,
            K_SRC=30, K_DST=30, step_initial=0.35, step_max=0.5)

    # --------------------------------------------------------------
    # 7.5  Linear‑programming refinement (≈15 % of remaining time)
    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed - 30.0)
    if remaining > 10.0:
        lp_budget = remaining * 0.30
        lp_start = time.time()
        while time.time() - lp_start < lp_budget:
            new_h, new_val = lp_refine_step(best_h, best_c5, rng)
            if new_val < best_c5 - 1e-12:
                best_h, best_c5 = new_h, new_val
            else:
                # no improvement – stop the LP phase
                break

    # --------------------------------------------------------------
    # 7.6  Randomised hill‑climb (≈20 % of the remaining time)
    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed - 10.0)
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(
            best_h, best_c5, remaining, rng)

    # --------------------------------------------------------------
    # 7.7  Short restarts from random feasible points (≈10 % of remaining)
    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed - 5.0)
    if remaining > 5.0:
        n_restart = int(max(1, remaining // 20))
        per_restart = remaining / n_restart
        for _ in range(n_restart):
            rnd = rng.rand(n)
            rnd = proj_capsimplex(rnd, target_sum)
            rc_h, rc_val = optimal_gradient_hill_climb(
                rnd, compute_c5(rnd), per_restart * 0.6, rng,
                K_SRC=20, K_DST=20, step_initial=0.30, step_max=0.5)
            if rc_val < best_c5:
                best_h, best_c5 = rc_h, rc_val

    # --------------------------------------------------------------
    # 7.8  Final polishing with a high‑β SLSQP (≈5 % of the budget)
    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed - 2.0)
    if remaining > 2.0:
        for beta in [5000.0, 20000.0]:
            if time.time() - start_time > budget_s - 2.0:
                break
            try:
                res = opt.minimize(lambda x: smooth_max_obj(x, beta),
                                   best_h,
                                   method='SLSQP',
                                   bounds=[(0.0, 1.0)] * n,
                                   constraints={'type': 'eq',
                                                'fun': lambda x: np.sum(x) - target_sum},
                                   options={'maxiter': 1500,
                                            'ftol': 1e-12,
                                            'disp': False})
            except Exception:
                continue
            if res.success:
                cand = proj_capsimplex(res.x, target_sum)
                cand_val = compute_c5(cand)
                if cand_val < best_c5:
                    best_h, best_c5 = cand, cand_val

    # --------------------------------------------------------------
    # 7.9  Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 7.10 Return the solution
    return best_h, final_c5, n