import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1 , Σx = s}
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


# ----------------------------------------------------------------------
# 2. Correlation / mismatches
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1−h[i+ℓ])   for ℓ = −(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Discrete C₅ for a step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smoothed max (β·log‑sum‑exp) – gradient is used in the descent
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Projected gradient descent on the smoothed max
def smooth_gradient_descent_corrected(h: np.ndarray,
                                      cur_val: float,
                                      budget_sec: float,
                                      rng: np.random.RandomState) -> (np.ndarray, float):
    """Continuation on β with the exact gradient of the smooth‑max."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    betas = [5., 20., 80., 300., 1200., 4000., 15000., 50000.]
    t0 = time.time()
    for beta in betas:
        step = 0.6
        min_step = 1e-7
        it = 0
        while time.time() - t0 < budget_sec:
            it += 1
            m = mismatches(best_h)
            max_m = np.max(m)
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()
            # kernel Kℓ = wℓ + w−ℓ
            K = np.zeros(n)
            K[0] = w[n - 1]                       # ℓ = 0
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]
            conv_full = np.convolve(best_h, K, mode="full")
            conv = conv_full[n - 1:n - 1 + n]
            grad = 1.0 - conv
            trial = best_h - step * grad
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target_sum)
            val = compute_c5(trial)
            if val < best_val - 1e-13:
                best_h, best_val = trial, val
                step = min(step * 1.04, 2.0)
            else:
                step = max(step * 0.88, min_step)
            if it >= 3000:
                break
    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Final SLSQP refinement (high‑β smooth max)
def sum_constraint(x, target):
    return np.sum(x) - target


def final_slsqp_opt(h: np.ndarray,
                    cur_val: float,
                    budget_sec: float,
                    rng: np.random.RandomState) -> (np.ndarray, float):
    """A short SLSQP run on the smooth‑max with increasingly large β."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    betas = [500., 2500., 10000., 40000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target_sum,)},)

        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 1500,
                'ftol': 1e-10,
                'disp': False}
        res = opt.minimize(obj,
                           best_h,
                           method='SLSQP',
                           bounds=bounds,
                           constraints=cons,
                           options=opts)

        if res.success:
            cand = proj_capsimplex(res.x, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < best_val:
                best_h, best_val = cand, cand_val
    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Randomised pair‑balancing with exact line‑search (kept unchanged)
def random_pair_balancing(h: np.ndarray,
                          cur_val: float,
                          budget_sec: float,
                          rng: np.random.RandomState) -> (np.ndarray, float):
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    dx = 2.0 / n
    eps = 1e-12
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        d = np.zeros(n)
        if ell >= 0:
            d[: n - ell] += 1.0 - best_h[ell:]
            d[ell:]       -= best_h[: n - ell]
        else:
            dshift = -ell
            d[dshift:]    += 1.0 - best_h[: n - dshift]
            d[: n - dshift] -= best_h[dshift:]

        src_cand = np.where((d > eps) & (best_h > eps))[0]
        tgt_cand = np.where((d < -eps) & (best_h < 1.0 - eps))[0]
        if src_cand.size == 0 or tgt_cand.size == 0:
            break

        best_move_val = best_val
        best_move = None
        n_trials = 12
        for _ in range(n_trials):
            src = rng.choice(src_cand)
            tgt = rng.choice(tgt_cand)
            delta_max = min(best_h[src], 1.0 - best_h[tgt])
            if delta_max <= eps:
                continue

            d_vec = np.zeros_like(m)
            for shift in range(-n + 1, n):
                idx = shift + n - 1
                val = 0.0
                i1 = src + shift
                if 0 <= i1 < n:
                    val += best_h[i1]
                i2 = src - shift
                if 0 <= i2 < n:
                    val += best_h[i2]
                j1 = tgt + shift
                if 0 <= j1 < n:
                    val -= best_h[j1]
                j2 = tgt - shift
                if 0 <= j2 < n:
                    val -= best_h[j2]
                d_vec[idx] = val

            lo, hi = 0.0, delta_max
            for __ in range(30):
                m1 = lo + (hi - lo) / 3.0
                m2 = hi - (hi - lo) / 3.0
                f1 = np.max(m + m1 * d_vec)
                f2 = np.max(m + m2 * d_vec)
                if f1 < f2:
                    hi = m2
                else:
                    lo = m1
            delta_opt = (lo + hi) / 2.0
            new_val = np.max(m + delta_opt * d_vec) * dx

            if new_val < best_move_val - 1e-13:
                best_move_val = new_val
                best_move = (src, tgt, delta_opt, d_vec)

        if best_move is None:
            break

        src, tgt, delta_opt, _ = best_move
        best_h[src] -= delta_opt
        best_h[tgt] += delta_opt
        best_val = best_move_val

    best_h = proj_capsimplex(best_h, target_sum)
    return best_h, best_val


# ----------------------------------------------------------------------
# 7. Linear‑programming descent (new component)
def compute_d_matrix(h: np.ndarray) -> np.ndarray:
    """
    Build the matrix D where D[ℓ, i] = ∂m_ℓ/∂h_i .
    ℓ runs from -(n‑1) … (n‑1) and is stored at row ℓ+(n‑1).
    """
    n = h.shape[0]
    m = 2 * n - 1
    D = np.ones((m, n), dtype=np.float64)     # the "1" from the sum term

    # ℓ ≥ 0
    for ell in range(0, n):
        row = ell + n - 1
        # subtract h[i+ℓ]  for i = 0 … n‑ell‑1
        D[row, : n - ell] -= h[ell:]
        # subtract h[i‑ℓ] for i = ell … n‑1
        D[row, ell:]       -= h[: n - ell]

    # ℓ < 0
    for ell in range(-n + 1, 0):
        row = ell + n - 1
        shift = -ell
        # subtract h[i+ℓ] = h[i‑shift]  (i ≥ shift)
        D[row, shift:]    -= h[: n - shift]
        # subtract h[i‑ℓ] = h[i+shift] (i < n‑shift)
        D[row, : n - shift] -= h[shift:]

    return D


def lp_descent(h: np.ndarray,
               cur_val: float,
               budget_sec: float,
               rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly solve the linear programme

        min t
        s.t.   mℓ + Dℓ·δ ≤ t               for every shift ℓ
               Σ δ_i = 0
               -h_i ≤ δ_i ≤ 1‑h_i

    and take the best improving move (full step, then ½, ¼,…).
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    max_iters = 200          # safety guard

    while time.time() - t0 < budget_sec and max_iters > 0:
        max_iters -= 1
        m = mismatches(best_h)                 # length 2n‑1
        D = compute_d_matrix(best_h)           # (2n‑1) × n

        M = m.shape[0]                         # = 2n‑1
        # Build A_ub : [ D  | -1 ]
        A_ub = np.hstack([D, -np.ones((M, 1), dtype=np.float64)])
        b_ub = -m

        # Equality Σδ_i = 0
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0])

        # Bounds for δ_i and t
        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)]
        bounds.append((None, None))            # t is free (but will be forced ≥ max)

        # Solve the LP
        res = linprog(c=np.concatenate([np.zeros(n), [1.0]]),
                      A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds,
                      method='highs',
                      options={'presolve': True})
        if not res.success:
            break

        delta = res.x[:n]
        # try the full step first
        cand = best_h + delta
        cand = proj_capsimplex(cand, target_sum)
        cand_val = compute_c5(cand)

        if cand_val < best_val - 1e-13:
            best_h, best_val = cand, cand_val
            continue

        # backtrack if necessary
        improved = False
        alpha = 0.5
        while alpha > 1e-4:
            cand = best_h + alpha * delta
            cand = proj_capsimplex(cand, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < best_val - 1e-13:
                best_h, best_val = cand, cand_val
                improved = True
                break
            alpha *= 0.5

        if not improved:
            # LP gave a direction that does not improve the true max – stop.
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Local optimisation pipeline (gradient → LP → pair‑balancing → SLSQP)
def local_optimize(start_h: np.ndarray,
                   budget_sec: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """Run a small optimisation chain inside the given time budget."""
    cur_h = start_h.copy()
    cur_val = compute_c5(cur_h)

    t0 = time.time()
    # --- smoothed‑gradient descent (quick) ------------------------------
    t_rem = budget_sec - (time.time() - t0)
    if t_rem > 5.0:
        cur_h, cur_val = smooth_gradient_descent_corrected(
            cur_h, cur_val, t_rem * 0.4, rng)

    # --- linear‑programming descent ------------------------------------
    t_rem = budget_sec - (time.time() - t0)
    if t_rem > 5.0:
        cur_h, cur_val = lp_descent(cur_h, cur_val, t_rem * 0.4, rng)

    # --- random pair‑balancing -----------------------------------------
    t_rem = budget_sec - (time.time() - t0)
    if t_rem > 5.0:
        cur_h, cur_val = random_pair_balancing(cur_h, cur_val, t_rem * 0.2, rng)

    # --- final polishing (SLSQP) --------------------------------------
    t_rem = budget_sec - (time.time() - t0)
    if t_rem > 2.0:
        cur_h, cur_val = final_slsqp_opt(cur_h, cur_val, t_rem, rng)

    cur_h = proj_capsimplex(cur_h, cur_h.shape[0] / 2.0)
    cur_val = compute_c5(cur_h)
    return cur_h, cur_val


# ----------------------------------------------------------------------
# 9. Main driver – returns (h, C5, n_points)
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a triple (h_values, c5_bound, n_points) that satisfies the
    Erdős constraints and (hopefully) beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()
    total_budget = float(budget_s)

    # ---------------------------------------------------------
    # 9.1 Discretisation – keep the size from the supplied construction
    n = 800                         # even → target_sum = n/2 is integer
    dx = 2.0 / n
    target_sum = n / 2.0

    # ---------------------------------------------------------
    # 9.2 Warm‑start – interpolate the supplied construction if necessary
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_val = compute_c5(best_h)

    # ---------------------------------------------------------
    # 9.3 Explore a few random starts (each gets a tiny budget)
    t_elapsed = time.time() - start
    remaining = total_budget - t_elapsed
    n_random = 4
    for _ in range(n_random):
        if remaining < 30.0:
            break
        rand_h = rng.rand(n)
        rand_h = proj_capsimplex(rand_h, target_sum)
        # give each random start about 30 s
        sub_budget = min(30.0, remaining * 0.2)
        cand_h, cand_val = local_optimize(rand_h, sub_budget, rng)
        if cand_val < best_val:
            best_h, best_val = cand_h, cand_val
        t_elapsed = time.time() - start
        remaining = total_budget - t_elapsed

    # ---------------------------------------------------------
    # 9.4 Refine the best candidate with the full remaining budget
    t_elapsed = time.time() - start
    remaining = total_budget - t_elapsed
    if remaining > 10.0:
        best_h, best_val = local_optimize(best_h, remaining, rng)

    # ---------------------------------------------------------
    # 9.5 Final projection and exact bound
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ---------------------------------------------------------
    return best_h, final_c5, n