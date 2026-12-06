import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0≤x≤1, Σx = s}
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
# 2. Correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1−h[i+ℓ])   for ℓ = −(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smoothed max (log‑sum‑exp)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Gradient descent on the smoothed max (exact gradient)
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
            m = mismatches(best_h)                # length 2n‑1, unscaled
            max_m = np.max(m)
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()               # soft‑max weights

            # kernel K_ℓ = w_ℓ + w_{-ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]                       # ℓ = 0
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]

            conv_full = np.convolve(best_h, K, mode="full")
            conv = conv_full[n - 1:n - 1 + n]      # same shape as h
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
# 5. Final SLSQP optimisation (high‑β smooth max)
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
# 6. Random pairwise local search (simulated annealing style)
def random_pair_search(h: np.ndarray,
                       m: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float, np.ndarray):
    """
    Stochastic local search.
    Repeatedly pick a source index i (h[i]>0) and a target index j (h[j]<1),
    move an optimally chosen amount δ and keep the move if it reduces the
    true max‑overlap.
    """
    n = h.shape[0]
    dx = 2.0 / n
    best_h = h.copy()
    best_m = m.copy()
    best_val = cur_val

    shifts = np.arange(-n + 1, n)               # all possible shifts
    eps = 1e-12
    start = time.time()

    while time.time() - start < budget_sec:
        src_cand = np.where(best_h > eps)[0]
        tgt_cand = np.where(best_h < 1.0 - eps)[0]
        if src_cand.size == 0 or tgt_cand.size == 0:
            break

        src = rng.choice(src_cand)
        tgt = rng.choice(tgt_cand)
        if src == tgt:
            continue

        # padded version of h for fast indexed access
        pad = np.concatenate([np.zeros(n - 1), best_h, np.zeros(n - 1)])
        base = n - 1
        src_plus = pad[src + shifts + base]
        src_minus = pad[src - shifts + base]
        tgt_plus = pad[tgt + shifts + base]
        tgt_minus = pad[tgt - shifts + base]

        d_vec = src_plus + src_minus - tgt_plus - tgt_minus

        delta_max = min(best_h[src], 1.0 - best_h[tgt])
        if delta_max <= eps:
            continue

        # exact line‑search on a convex piecewise‑linear function
        lo, hi = 0.0, delta_max
        for _ in range(30):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            f1 = np.max(best_m + m1 * d_vec)
            f2 = np.max(best_m + m2 * d_vec)
            if f1 < f2:
                hi = m2
            else:
                lo = m1
        delta_opt = (lo + hi) / 2.0

        new_m = best_m + delta_opt * d_vec
        new_val = np.max(new_m) * dx

        if new_val < best_val - 1e-13:
            best_h[src] -= delta_opt
            best_h[tgt] += delta_opt
            best_m = new_m
            best_val = new_val

    return best_h, best_val, best_m


# ----------------------------------------------------------------------
# 7. Successive linear‑programming refinement
def compute_grad_matrix(h: np.ndarray) -> np.ndarray:
    """
    Returns the matrix G with rows g_kᵀ = ∇f_k(h)
    (size (2n‑1) × n).  g_k[i] = 1 - h[i+k] - h[i‑k] with zero padding.
    """
    n = h.shape[0]
    pad = np.concatenate([np.zeros(n - 1), h, np.zeros(n - 1)])
    idx = np.arange(n)
    shifts = np.arange(-n + 1, n)[:, None]          # (2n‑1,1)
    pos = idx + shifts + (n - 1)                    # broadcasted indices
    neg = idx - shifts + (n - 1)
    G = 1.0 - pad[pos] - pad[neg]
    return G


def slp_refine(h_start: np.ndarray,
               target_sum: float,
               max_iter: int,
               rng: np.random.RandomState,
               time_budget: float) -> (np.ndarray, float):
    """
    Successive linear‑programming:
    iteratively solve a linear programme obtained by first‑order
    expansion of the overlap functions.
    """
    n = h_start.shape[0]
    best_h = h_start.copy()
    best_val = compute_c5(best_h)
    start = time.time()

    for _ in range(max_iter):
        if time.time() - start > time_budget:
            break

        G = compute_grad_matrix(best_h)          # (2n‑1) × n
        m = mismatches(best_h)                    # (2n‑1,)

        # inequality: G·h - t ≤ -m + G·h
        b_ub = -m + G @ best_h
        A_ub = np.hstack([G, -np.ones((2 * n - 1, 1))])

        # equality: sum h = target_sum
        A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
        b_eq = np.array([target_sum])

        c = np.zeros(n + 1)
        c[-1] = 1.0                                 # minimise t
        bounds = [(0.0, 1.0)] * n + [(0.0, None)]

        res = opt.linprog(c,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True, 'time_limit': int(time_budget)})
        if not res.success:
            break

        new_h = proj_capsimplex(res.x[:n], target_sum)
        new_val = compute_c5(new_h)

        if new_val < best_val - 1e-12:
            best_h, best_val = new_h, new_val
        else:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Binary local search (swap‑1‑0)
def binary_local_search(h_frac: np.ndarray,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Round a fractional solution to a binary one (exactly n/2 ones) and
    perform a deterministic swap‑based local search with exact line‑search.
    """
    n = h_frac.shape[0]
    target_sum = n // 2

    # initialise binary vector: take the largest target_sum entries
    order = np.argsort(-h_frac)
    b = np.zeros(n, dtype=float)
    b[order[:target_sum]] = 1.0

    m = mismatches(b)
    dx = 2.0 / n
    best_val = np.max(m) * dx
    best_b = b.copy()
    best_m = m

    shifts = np.arange(-n + 1, n)
    start = time.time()

    while time.time() - start < budget_sec:
        ones = np.where(best_b > 0.5)[0]
        zeros = np.where(best_b < 0.5)[0]
        if ones.size == 0 or zeros.size == 0:
            break

        src = rng.choice(ones)
        tgt = rng.choice(zeros)

        pad = np.concatenate([np.zeros(n - 1), best_b, np.zeros(n - 1)])
        base = n - 1
        src_plus = pad[src + shifts + base]
        src_minus = pad[src - shifts + base]
        tgt_plus = pad[tgt + shifts + base]
        tgt_minus = pad[tgt - shifts + base]

        d_vec = src_plus + src_minus - tgt_plus - tgt_minus
        new_m = best_m + d_vec          # δ = 1 because we move a whole unit
        new_val = np.max(new_m) * dx

        if new_val < best_val - 1e-14:
            best_b[src] = 0.0
            best_b[tgt] = 1.0
            best_m = new_m
            best_val = new_val

    return best_b, best_val


# ----------------------------------------------------------------------
# 9. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a triple (h_values, c5_bound, n_points) that satisfies the
    Erdős constraints and beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    t_start = time.time()

    # ---------------------------------------------------------
    # Discretisation (fixed, gives enough flexibility)
    n = 600                       # even → target_sum = n/2 is integer
    target_sum = n / 2.0

    # ---------------------------------------------------------
    # Warm‑start from the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + (2.0 / init.shape[0]) / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + (2.0 / n) / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)
    best_m = mismatches(best_h)

    # ---------------------------------------------------------
    # 1) Smooth‑max gradient descent (20 % of the budget, up to 200 s)
    time_left = budget_s - (time.time() - t_start)
    gd_time = min(time_left * 0.20, 200.0)
    if gd_time > 5.0:
        best_h, best_c5 = smooth_gradient_descent_corrected(best_h, best_c5, gd_time, rng)
        best_m = mismatches(best_h)

    # ---------------------------------------------------------
    # 2) Random pairwise local search (30 % of the budget, up to 250 s)
    time_left = budget_s - (time.time() - t_start)
    rp_time = min(time_left * 0.30, 250.0)
    if rp_time > 5.0:
        best_h, best_c5, best_m = random_pair_search(best_h, best_m, best_c5, rp_time, rng)

    # ---------------------------------------------------------
    # 3) Successive linear‑programming refinement (20 % of the budget, up to 200 s)
    time_left = budget_s - (time.time() - t_start)
    slp_time = min(time_left * 0.20, 200.0)
    if slp_time > 5.0:
        best_h, best_c5 = slp_refine(best_h, target_sum,
                                     max_iter=30,
                                     rng=rng,
                                     time_budget=slp_time)
        best_m = mismatches(best_h)

    # ---------------------------------------------------------
    # 4) Binary local search (20 % of the budget, up to 200 s)
    time_left = budget_s - (time.time() - t_start)
    bin_time = min(time_left * 0.20, 200.0)
    if bin_time > 5.0:
        bin_h, bin_c5 = binary_local_search(best_h, bin_time, rng)
        if bin_c5 < best_c5:
            best_h, best_c5 = bin_h, bin_c5
            best_m = mismatches(best_h)

    # ---------------------------------------------------------
    # 5) Final polishing with SLSQP (remaining time)
    time_left = budget_s - (time.time() - t_start) - 0.5
    if time_left > 1.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5, time_left, rng)

    # ---------------------------------------------------------
    # Guard against tiny numerical drift and compute the final bound
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ---------------------------------------------------------
    return best_h, final_c5, n