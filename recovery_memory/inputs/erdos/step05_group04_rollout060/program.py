# --------------------------------------------------------------
#  Imports
# --------------------------------------------------------------
import time
import numpy as np
import scipy.optimize as opt
from scipy.special import logsumexp

# --------------------------------------------------------------
#  Global variables used by the SLSQP callbacks (kept for compatibility)
# --------------------------------------------------------------
_global_target_sum = 0.0   # will be set inside run()
_global_beta = 10.0        # will be updated before each SLSQP stage

# --------------------------------------------------------------
#  1. Projection onto the capped simplex {0≤x≤1, Σx = s}
# --------------------------------------------------------------
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx = s}."""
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

# --------------------------------------------------------------
#  2. Correlation utilities
# --------------------------------------------------------------
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full cross‑correlation   m[ℓ] = Σ_i h_i·(1−h_{i+ℓ})   for ℓ = -(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')

def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C₅ for a step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx

# --------------------------------------------------------------
#  3. Smoothed maximum (log‑sum‑exp) – used by the final SLSQP stage
# --------------------------------------------------------------
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ M_ℓ."""
    m = mismatches(h)
    return logsumexp(beta * m) / beta

def smooth_max_obj_global(x: np.ndarray) -> float:
    """Wrapper required by scipy.optimize – uses the global β."""
    return smooth_max_obj(x, _global_beta)

# --------------------------------------------------------------
#  4. Equality constraint for SLSQP (global – no closure)
# --------------------------------------------------------------
def sum_eq_constraint_global(x: np.ndarray) -> float:
    """∑x - target_sum  – used as an equality constraint."""
    return np.sum(x) - _global_target_sum

# --------------------------------------------------------------
#  5. Deterministic pair‑balancing (sub‑gradient style)
# --------------------------------------------------------------
def deterministic_pair_balancing(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Improves the worst shift by moving mass from an index with a small
    neighbour‑sum to an index with a large neighbour‑sum.
    """
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    step = 0.12            # initial transferred mass
    min_step = 1e-7

    while time.time() - t0 < budget_sec:
        # ---- worst shift -------------------------------------------------
        m_scaled = mismatches(best_h) * (2.0 / n)     # integral values
        worst_idx = int(np.argmax(m_scaled))
        ell = worst_idx - (n - 1)                    # true integer shift

        # ---- neighbour sum a_i = h_{i+ℓ}+h_{i-ℓ} -------------------------
        a = np.zeros(n)
        if ell >= 0:
            a[:n - ell] += best_h[ell:]      # h_{i+ℓ}
            a[ell:]     += best_h[:n - ell]  # h_{i-ℓ}
        else:
            ell_abs = -ell
            a[ell_abs:] += best_h[:n - ell_abs]
            a[:n - ell_abs] += best_h[ell_abs:]

        # ---- choose source (small a) and target (large a) ----------------
        src_candidates = np.where(best_h > 0)[0]
        tgt_candidates = np.where(best_h < 1)[0]

        if src_candidates.size == 0 or tgt_candidates.size == 0:
            break

        src = src_candidates[np.argmin(a[src_candidates])]
        tgt = tgt_candidates[np.argmax(a[tgt_candidates])]

        if src == tgt:
            # fallback: a random admissible pair
            i, j = rng.randint(n, size=2)
            if i == j:
                continue
            if best_h[i] >= best_h[j]:
                src, tgt = i, j
            else:
                src, tgt = j, i

        # ---- amount we can transfer ------------------------------------
        max_transfer = min(step,
                           best_h[src],
                           1.0 - best_h[tgt])
        if max_transfer <= 0.0:
            step = max(step * 0.5, min_step)
            continue

        delta = rng.rand() * max_transfer
        trial = best_h.copy()
        trial[src] -= delta
        trial[tgt] += delta

        val = compute_c5(trial)
        if val < best_val - 1e-12:                 # accept only improvements
            best_h, best_val = trial, val
            step = min(step * 1.08, 0.3)           # become a little more aggressive
        else:
            step = max(step * 0.92, min_step)      # become more cautious

    return best_h, best_val

# --------------------------------------------------------------
#  6. Simple random‑swap hill‑climbing (diversification)
# --------------------------------------------------------------
def hill_climb(h: np.ndarray,
               cur_val: float,
               budget_sec: float,
               rng: np.random.RandomState) -> (np.ndarray, float):
    """Random transfer of a small amount of mass between two coordinates."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    step = 0.15

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        # we will increase i and decrease j
        max_transfer = min(step,
                           1.0 - best_h[i],   # i may increase only to 1
                           best_h[j])         # j may decrease only to 0
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = best_h.copy()
        trial[i] += delta
        trial[j] -= delta
        val = compute_c5(trial)
        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            step = min(0.3, step * 1.06)
        else:
            step *= 0.95
    return best_h, best_val


# --------------------------------------------------------------
#  7. Gradient of the smoothed max (used by projected Adam)
# --------------------------------------------------------------
def smooth_gradient(h: np.ndarray, beta: float) -> np.ndarray:
    """
    Gradient of  β·log‑sum‑exp β·Mℓ  w.r.t. h.
    The formula is  g_i = 1 – Σ_ℓ w_ℓ (h_{i+ℓ}+h_{i-ℓ}),
    where w is the soft‑max over the mismatches.
    """
    n = h.shape[0]
    m = mismatches(h)                     # length 2n‑1, ℓ = -(n‑1)…+(n‑1)
    w = np.exp(beta * m - logsumexp(beta * m))   # soft‑max, Σ w = 1
    # non‑negative shifts (including 0) are stored from centre to the end
    w_pos = w[n - 1:]                     # w_pos[0] → ℓ = 0, w_pos[shift] → ℓ = shift
    g = np.ones(n)

    # ℓ = 0 contributes 2·w0·h_i
    w0 = w_pos[0]
    g -= 2.0 * w0 * h

    # ℓ > 0 contributes wℓ·h_{i+ℓ}  and wℓ·h_{i‑ℓ}
    for shift in range(1, n):
        ws = w_pos[shift]
        if ws == 0.0:
            continue
        # indices where i+shift is inside the array
        g[:n - shift] -= ws * h[shift:]
        # indices where i‑shift is inside the array
        g[shift:] -= ws * h[:n - shift]

    return g


# --------------------------------------------------------------
#  8. Projected Adam optimisation on the smoothed max
# --------------------------------------------------------------
def projected_adam_optimize(h0: np.ndarray,
                           target_sum: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Adam with projection onto the capped simplex.
    The smoothness parameter β is increased gradually; the whole
    routine stops when the allocated time is exhausted.
    """
    h = h0.copy()
    best_h = h.copy()
    best_val = compute_c5(best_h)

    start = time.time()
    # schedule of β – start smooth, finish very close to the true max
    betas = [5., 20., 50., 100., 200., 500., 1000., 2000., 5000.]
    lr0 = 0.2                         # initial step size for Adam
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    m = np.zeros_like(h)
    v = np.zeros_like(h)

    for beta in betas:
        # reset moment estimates for a fresh scale
        m.fill(0.0)
        v.fill(0.0)
        t = 0

        # inner optimisation loop – stop when we run out of the global budget
        while time.time() - start < budget_sec:
            t += 1
            grad = smooth_gradient(h, beta)

            # Adam update
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)

            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)

            step = lr0 / (np.sqrt(v_hat) + eps)
            h = h - step * m_hat

            # projection back onto the feasible set
            h = proj_capsimplex(h, target_sum)

            # evaluate
            cur_val = compute_c5(h)
            if cur_val < best_val - 1e-12:
                best_val = cur_val
                best_h = h.copy()
        # after each β we shrink the learning‑rate a little – this helps
        # when the landscape becomes very steep.
        lr0 *= 0.5

        # break early if the whole budget is already consumed
        if time.time() - start >= budget_sec:
            break

    return best_h, best_val


# --------------------------------------------------------------
#  9. Sequential linear‑programming refinement (new ingredient)
# --------------------------------------------------------------
def lp_refine(h: np.ndarray,
              target_sum: float,
              time_budget: float,
              rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Perform a few cutting‑plane iterations.
    Each iteration builds linear upper bounds (1) for **all** shifts,
    solves the LP   min C   subject to those bounds,
    and keeps the new point only if the true C₅ improves.
    """
    n = h.shape[0]
    best_h = h.copy()
    best_val = compute_c5(best_h)

    start = time.time()
    # at most 5 iterations – they are cheap and usually already improve
    max_iter = 5
    for it in range(max_iter):
        if time.time() - start > time_budget:
            break

        # ----- build the linear constraints for every shift ----------
        #   rows have length n+1, the last column belongs to the variable C
        rows = np.zeros((2 * n - 1, n + 1), dtype=np.float64)
        rhs = np.zeros(2 * n - 1, dtype=np.float64)

        # index in the “full” correlation array:
        row_id = 0
        for ell in range(-(n - 1), n):
            # overlap interval
            if ell >= 0:
                i_start = 0
                i_end = n - ell - 1
            else:
                i_start = -ell
                i_end = n - 1

            if i_end < i_start:
                # no overlap – the constraint is vacuous
                rows[row_id, -1] = -1.0          # -C <= 0   →   C >= 0
                rhs[row_id] = 0.0
                row_id += 1
                continue

            idx = np.arange(i_start, i_end + 1, dtype=np.int64)
            idx_ell = idx + ell

            # positive part  Σ_i h_i
            rows[row_id, idx] += 1.0

            # negative parts  -h_i^{old}·h_{i+ℓ}  and  -h_{i}^{old}·h_{i+ℓ}
            rows[row_id, idx]   -= best_h[idx_ell]
            rows[row_id, idx_ell] -= best_h[idx]

            # constant K = Σ_i h_i^{old}·h_{i+ℓ}^{old}
            K = float(np.dot(best_h[idx], best_h[idx_ell]))

            # coefficient in front of C (last variable)
            rows[row_id, -1] = -1.0

            # right‑hand side = -K
            rhs[row_id] = -K

            row_id += 1

        # keep only filled rows (the loop always fills exactly 2n‑1 rows)
        A_ub = rows
        b_ub = rhs

        # ----- equality constraint Σ h_i = target_sum -----------------
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([target_sum], dtype=np.float64)

        # ----- bounds -------------------------------------------------
        bounds = [(0.0, 1.0)] * n + [(0.0, 1.0)]     # C is also non‑negative

        # ----- objective ( minimise C ) -------------------------------
        c_obj = np.zeros(n + 1, dtype=np.float64)
        c_obj[-1] = 1.0

        # ----- solve the LP -----------------------------------------
        res = opt.linprog(c_obj,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True, 'time_limit': int(time_budget)})

        if not res.success:
            # Something went wrong – give up the LP phase
            break

        h_candidate = res.x[:n]
        C_candidate = res.x[-1]

        # make sure we stay inside the box (numerical noise)
        h_candidate = np.clip(h_candidate, 0.0, 1.0)

        # project onto the capped simplex – this restores the exact sum
        h_candidate = proj_capsimplex(h_candidate, target_sum)

        cand_val = compute_c5(h_candidate)

        if cand_val < best_val - 1e-12:
            best_h, best_val = h_candidate, cand_val
            continue

        # ----- if the raw LP point did not improve, try a convex mix ---
        improved = False
        for alpha in (0.5, 0.25, 0.1):
            mix = (1.0 - alpha) * best_h + alpha * h_candidate
            mix = proj_capsimplex(mix, target_sum)
            mix_val = compute_c5(mix)
            if mix_val < best_val - 1e-12:
                best_h, best_val = mix, mix_val
                improved = True
                break
        if not improved:
            # no progress – stop the LP refinements
            break

    return best_h, best_val


# --------------------------------------------------------------
# 10. Main optimisation driver (modified)
# --------------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) that satisfy the Erdős
    constraints and (hopefully) beat the target bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ----------------------------------------------------------
    # 10.1  Discretisation – 500 points (dx ≈ 0.004)
    # ----------------------------------------------------------
    n = 500                     # even → target_sum = n/2 is integer
    dx = 2.0 / n
    target_sum = n // 2

    # ----------------------------------------------------------
    # 10.2  Warm start: interpolate the supplied construction
    # ----------------------------------------------------------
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
    # 10.3  Time allocation (all fractions of the total budget)
    # ----------------------------------------------------------
    total_budget = float(budget_s)

    time_bal  = total_budget * 0.20          # deterministic pair‑balancing
    time_rand = total_budget * 0.05          # random hill‑climb (cheap)
    time_grad = total_budget * 0.15          # projected Adam (smooth max)
    time_lp   = total_budget * 0.40          # sequential LP refinement
    time_slsqp = total_budget * 0.05         # final SLSQP polishing (tiny)

    # ----------------------------------------------------------
    # 10.4  Quick deterministic polishing
    # ----------------------------------------------------------
    best_h, best_c5 = deterministic_pair_balancing(best_h,
                                                   best_c5,
                                                   time_bal,
                                                   rng)

    # ----------------------------------------------------------
    # 10.5  Light random hill‑climb (diversification)
    # ----------------------------------------------------------
    best_h, best_c5 = hill_climb(best_h,
                                 best_c5,
                                 time_rand,
                                 rng)

    # ----------------------------------------------------------
    # 10.6  Fine‑grained optimisation with projected Adam
    # ----------------------------------------------------------
    best_h, best_c5 = projected_adam_optimize(best_h,
                                              target_sum,
                                              time_grad,
                                              rng)

    # ----------------------------------------------------------
    # 10.7  Sequential linear‑programming refinement (new part)
    # ----------------------------------------------------------
    remaining_lp = max(0.0, total_budget - (time.time() - start) - time_slsqp - 0.5)
    if remaining_lp > 0.2:
        best_h, best_c5 = lp_refine(best_h,
                                    target_sum,
                                    remaining_lp,
                                    rng)

    # ----------------------------------------------------------
    # 10.8  Very small final SLSQP polishing (optional)
    # ----------------------------------------------------------
    global _global_target_sum, _global_beta
    _global_target_sum = target_sum

    remaining = max(0.0,
                    total_budget - (time.time() - start) - 0.1)   # keep a tiny slack
    if remaining > 0.05:
        betas = [100., 300., 1000., 3000., 10000.]
        per_stage = remaining / len(betas)

        for beta in betas:
            if time.time() - start > total_budget - 0.05:
                break
            _global_beta = beta

            bounds = [(0.0, 1.0)] * n
            cons = ({'type': 'eq', 'fun': sum_eq_constraint_global},)

            opts = {'maxiter': 1500,
                    'ftol': 1e-10,
                    'disp': False}

            res = opt.minimize(smooth_max_obj_global,
                               best_h,
                               method='SLSQP',
                               bounds=bounds,
                               constraints=cons,
                               options=opts)

            if res.success:
                cand = proj_capsimplex(res.x, target_sum)
                cand_c5 = compute_c5(cand)
                if cand_c5 < best_c5:
                    best_h, best_c5 = cand, cand_c5

    # ----------------------------------------------------------
    # 10.9  Final clean‑up
    # ----------------------------------------------------------
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 10.10  Return the solution
    # ----------------------------------------------------------
    return best_h, final_c5, n