import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx = s}."""
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) * 0.5
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    lam = (lo + hi) * 0.5
    return np.clip(v - lam, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2. Correlation / mismatches
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full linear correlation m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) (ℓ = –n+1 … n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Discrete C₅ for a step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smooth‑max (β·log‑sum‑exp) – for the Adam stage
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


def smooth_max_gradient(h: np.ndarray, beta: float) -> np.ndarray:
    """
    Gradient of β·log‑sum‑exp(β·m) w.r.t. h.
    Uses ∂mℓ/∂h[i] = 1 – h[i+ℓ] – h[i‑ℓ] with zero padding.
    """
    n = h.shape[0]
    m = mismatches(h)
    max_m = m.max()
    w_raw = np.exp(beta * (m - max_m))
    w = w_raw / w_raw.sum()

    mid = n - 1
    K = np.empty(n, dtype=float)
    K[0] = w[mid]
    for ell in range(1, n):
        K[ell] = w[mid + ell] + w[mid - ell]

    conv = np.convolve(h, K, mode='full')
    conv = conv[mid:mid + n]
    grad = 1.0 - conv
    return grad


# ----------------------------------------------------------------------
# 4. Simple sub‑gradient descent directly on the true max.
def subgradient_descent_max(h0: np.ndarray,
                            target_sum: float,
                            time_budget: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Projected sub‑gradient descent on  maxℓ mℓ .
    One worst shift is taken at each iteration.
    """
    n = h0.shape[0]
    h = h0.copy()
    best_h, best_val = h.copy(), compute_c5(h)
    start = time.time()
    it = 0
    while time.time() - start < time_budget:
        m = mismatches(h)
        worst = np.argmax(m)
        ell = worst - (n - 1)                     # shift value

        # gradient of the worst shift
        d = np.ones(n)
        if ell >= 0:
            d[:n - ell] -= h[ell:]
            d[ell:]    -= h[:n - ell]
        else:
            s = -ell
            d[s:]      -= h[:n - s]
            d[:n - s]  -= h[s:]

        # classic diminishing step‑size
        step = 0.2 / np.sqrt(it + 1.0)
        h_new = h - step * d
        h_new = np.clip(h_new, 0.0, 1.0)
        h_new = proj_capsimplex(h_new, target_sum)

        h = h_new
        val = compute_c5(h)
        if val < best_val - 1e-13:
            best_h, best_val = h.copy(), val
        it += 1
    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Adam‑style projected gradient descent on the smooth‑max
def adam_smooth_gd(h0: np.ndarray,
                   target_sum: float,
                   time_budget: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Adam optimisation of the smooth‑max for an increasing schedule of β.
    """
    betas = [5., 20., 80., 300., 1200., 4000., 15000., 50000., 150000., 500000.]
    best_h = h0.copy()
    best_val = compute_c5(best_h)

    n = h0.shape[0]
    # Adam hyper‑parameters
    adam_beta1 = 0.9
    adam_beta2 = 0.999
    adam_eps = 1e-8
    mt = np.zeros_like(best_h)
    vt = np.zeros_like(best_h)
    t_iter = 0

    start = time.time()
    for beta in betas:
        # a modest learning‑rate; Adam scales it automatically
        lr = 0.5
        while time.time() - start < time_budget:
            grad = smooth_max_gradient(best_h, beta)

            # Adam update
            t_iter += 1
            mt = adam_beta1 * mt + (1.0 - adam_beta1) * grad
            vt = adam_beta2 * vt + (1.0 - adam_beta2) * (grad * grad)
            m_hat = mt / (1.0 - adam_beta1 ** t_iter)
            v_hat = vt / (1.0 - adam_beta2 ** t_iter)

            step = lr * m_hat / (np.sqrt(v_hat) + adam_eps)

            trial = best_h - step
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target_sum)

            val = compute_c5(trial)
            if val < best_val - 1e-13:
                best_h, best_val = trial, val
            # occasional check – stop the inner loop early if we are close to the deadline
            if t_iter % 3000 == 0 and time.time() - start > 0.95 * time_budget:
                break
    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Deterministic greedy pair‑balancing (improved version)
def _dvec_for_pair(src: int, tgt: int, h: np.ndarray) -> np.ndarray:
    """Δℓ = change of mismatches for a *unit* transfer from src to tgt."""
    n = h.shape[0]
    dvec = np.empty(2 * n - 1, dtype=float)
    for shift in range(-n + 1, n):
        idx = shift + n - 1
        val = 0.0
        i1 = src + shift
        if 0 <= i1 < n:
            val += h[i1]
        i2 = src - shift
        if 0 <= i2 < n:
            val += h[i2]
        j1 = tgt + shift
        if 0 <= j1 < n:
            val -= h[j1]
        j2 = tgt - shift
        if 0 <= j2 < n:
            val -= h[j2]
        dvec[idx] = val
    return dvec


def greedy_pair_balancing_v2(h: np.ndarray,
                             cur_val: float,
                             budget_sec: float,
                             rng: np.random.RandomState,
                             k_src_max: int = 30,
                             k_tgt_max: int = 30) -> (np.ndarray, float):
    """
    Aggressive deterministic improvement:
    repeatedly move mass from a source index (positive sub‑gradient)
    to a target index (negative sub‑gradient) for the currently worst shift.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    dx = 2.0 / n
    eps = 1e-12

    # current full correlation vector
    m = mismatches(h)
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)                # shift of the worst entry

        # compute the derivative of the worst shift w.r.t each h[i]
        if ell >= 0:
            plus = np.empty_like(best_h)
            plus[:n - ell] = best_h[ell:]
            plus[n - ell:] = 0.0
            minus = np.empty_like(best_h)
            minus[ell:] = best_h[:n - ell]
            minus[:ell] = 0.0
        else:
            s = -ell
            plus = np.empty_like(best_h)
            plus[s:] = best_h[:n - s]
            plus[:s] = 0.0
            minus = np.empty_like(best_h)
            minus[:n - s] = best_h[s:]
            minus[n - s:] = 0.0
        d = 1.0 - (plus + minus)                # ∂m_ℓ / ∂h_i

        src_mask = d > eps
        tgt_mask = d < -eps
        if not src_mask.any() or not tgt_mask.any():
            break

        src_idx = np.where(src_mask)[0]
        tgt_idx = np.where(tgt_mask)[0]

        k_src = min(k_src_max, src_idx.size)
        k_tgt = min(k_tgt_max, tgt_idx.size)

        src_order = np.argsort(-d[src_idx])[:k_src]     # largest positive gradients
        tgt_order = np.argsort(d[tgt_idx])[:k_tgt]      # most negative gradients

        src_cand = src_idx[src_order]
        tgt_cand = tgt_idx[tgt_order]

        best_move_val = best_val
        best_move = None

        # try every combination of the selected candidates
        for src in src_cand:
            for tgt in tgt_cand:
                delta_max = min(best_h[src], 1.0 - best_h[tgt])
                if delta_max <= eps:
                    continue
                d_vec = _dvec_for_pair(src, tgt, best_h)

                # exact line‑search on the convex, piece‑wise‑linear objective
                lo, hi = 0.0, delta_max
                for _ in range(30):
                    m1 = lo + (hi - lo) / 3.0
                    m2 = hi - (hi - lo) / 3.0
                    f1 = np.max(m + m1 * d_vec)
                    f2 = np.max(m + m2 * d_vec)
                    if f1 < f2:
                        hi = m2
                    else:
                        lo = m1
                delta_opt = (lo + hi) * 0.5
                new_val = np.max(m + delta_opt * d_vec) * dx
                if new_val < best_move_val - 1e-13:
                    best_move_val = new_val
                    best_move = (src, tgt, delta_opt, d_vec)

        if best_move is None:                 # no improving move found
            break

        src, tgt, delta_opt, d_vec = best_move
        best_h[src] -= delta_opt
        best_h[tgt] += delta_opt
        m = m + delta_opt * d_vec
        best_val = best_move_val

    # final projection (tiny numerical drift may appear)
    best_h = proj_capsimplex(best_h, target_sum)
    final_val = compute_c5(best_h)
    return best_h, final_val


# ----------------------------------------------------------------------
# 7. Random local search (tiny moves)
def random_local_search(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """Randomly move a small amount of mass between two positions."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12
    while time.time() - t0 < budget_sec:
        src_candidates = np.where(best_h > eps)[0]
        tgt_candidates = np.where(best_h < 1.0 - eps)[0]
        if src_candidates.size == 0 or tgt_candidates.size == 0:
            break
        src = rng.choice(src_candidates)
        tgt = rng.choice(tgt_candidates)
        if src == tgt:
            continue
        delta_max = min(best_h[src], 1.0 - best_h[tgt])
        if delta_max <= eps:
            continue
        delta = rng.uniform(0.0, delta_max)
        new_h = best_h.copy()
        new_h[src] -= delta
        new_h[tgt] += delta
        new_val = compute_c5(new_h)
        if new_val < best_val - 1e-13:
            best_h, best_val = new_h, new_val
    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Final polishing with SLSQP (more β values and more iterations)
def final_slsqp_opt_v2(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Short SLSQP runs on the smooth‑max with a larger β schedule."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    betas = [500., 2500., 10000., 40000., 150000., 500000., 2_000_000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.2:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': lambda x, target=target_sum: np.sum(x) - target},)
        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 5000,
                'ftol': 1e-12,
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
# 9. Linear‑programming refine (first‑order model of the max)
def lp_refine_max(h: np.ndarray,
                  target_sum: float,
                  max_seconds: float = 5.0) -> (np.ndarray, float):
    """
    One LP step based on the linearisation of each shift around the current h.
    Solves
        min  t
        s.t. G·(h_new‑h) + m ≤ t
             0 ≤ h_new ≤ 1
             Σ h_new = target_sum
    where G_ℓ,i = ∂ m_ℓ / ∂ h_i .
    """
    n = h.shape[0]
    m = mismatches(h)

    # Build the gradient matrix G (size (2n‑1)×n)
    G = np.empty((2 * n - 1, n), dtype=float)
    for ell in range(-n + 1, n):
        row = np.ones(n)
        if ell >= 0:
            row[:n - ell] -= h[ell:]
            row[ell:]    -= h[:n - ell]
        else:
            s = -ell
            row[s:]      -= h[:n - s]
            row[:n - s]  -= h[s:]
        G[ell + n - 1] = row

    # Linear programme:
    # minimise   t
    # subject to G·h_new - t ≤ -m + G·h
    c = np.zeros(n + 1)
    c[-1] = 1.0                         # minimise t

    A_ub = np.hstack([G, -np.ones((2 * n - 1, 1))])
    b_ub = -m + G @ h

    A_eq = np.concatenate([np.ones((1, n)), np.zeros((1, 1))], axis=1)
    b_eq = np.array([target_sum])

    bounds = [(0.0, 1.0)] * n + [(0.0, None)]

    # ‘highs’ is fast and reliable for medium‑size LPs
    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds,
                  method='highs',
                  options={'time_limit': max_seconds})

    if not res.success:
        # fall back to the original point
        return h, compute_c5(h)

    h_new = np.clip(res.x[:n], 0.0, 1.0)
    h_new = proj_capsimplex(h_new, target_sum)

    new_val = compute_c5(h_new)
    return h_new, new_val


# ----------------------------------------------------------------------
# 10. Equality constraint used by SLSQP
def sum_constraint(x, target):
    return np.sum(x) - target


# ----------------------------------------------------------------------
# 11. Main driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) that respects the
    constraints and (hopefully) beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ------------------------------------------------------------------
    # 11.1 Discretisation – we keep the original size (800 points)
    n = 800
    dx = 2.0 / n
    target_sum = n / 2.0

    # ------------------------------------------------------------------
    # 11.2 Warm‑start from the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # ------------------------------------------------------------------
    # 11.3 Several starting points
    starts = [init]
    for _ in range(2):
        rnd = rng.rand(n)
        starts.append(proj_capsimplex(rnd, target_sum))

    best_h = None
    best_val = np.inf

    # ------------------------------------------------------------------
    # 11.4 Optimise each start while we still have time
    for h0 in starts:
        elapsed = time.time() - start
        if elapsed >= budget_s - 5.0:            # keep a few seconds for the final guard
            break

        remaining = budget_s - elapsed - 5.0

        # --------------------------------------------------------------
        # Phase 0 – very cheap sub‑gradient descent (5 % of the budget)
        t0 = remaining * 0.05
        h0_sg, v0 = subgradient_descent_max(h0, target_sum, t0, rng)

        # --------------------------------------------------------------
        # Phase 1 – Adam smooth‑max GD (15 % of the remaining budget)
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t1 = remaining * 0.15
        h1, v1 = adam_smooth_gd(h0_sg, target_sum, t1, rng)

        # --------------------------------------------------------------
        # Phase 2 – aggressive deterministic pair‑balancing (55 % of the remaining)
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t2 = remaining * 0.55
        h2, v2 = greedy_pair_balancing_v2(h1, v1, t2, rng,
                                          k_src_max=30, k_tgt_max=30)

        # --------------------------------------------------------------
        # Phase 3 – random local moves (10 % of the remaining)
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t3 = remaining * 0.10
        h3, v3 = random_local_search(h2, v2, t3, rng)

        # --------------------------------------------------------------
        # Phase 4 – final SLSQP polishing (optional, 10 % of the remaining)
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t4 = remaining * 0.10
        if t4 > 0.5:
            h4, v4 = final_slsqp_opt_v2(h3, v3, t4, rng)
        else:
            h4, v4 = h3, compute_c5(h3)

        # --------------------------------------------------------------
        # Phase 5 – LP refinement (use any time that is still left)
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 0.5
        if remaining > 0.2:
            h5, v5 = lp_refine_max(h4, target_sum,
                                   max_seconds=min(remaining, 2.0))
        else:
            h5, v5 = h4, compute_c5(h4)

        # --------------------------------------------------------------
        # Keep the best solution found for this start
        if v5 < best_val:
            best_h, best_val = h5, v5

    # ------------------------------------------------------------------
    # 11.5 Final projection (tiny numerical drift may have appeared)
    if best_h is None:                               # safety net
        best_h = init
        best_val = compute_c5(best_h)
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 11.6 Return the result
    return best_h, final_c5, n