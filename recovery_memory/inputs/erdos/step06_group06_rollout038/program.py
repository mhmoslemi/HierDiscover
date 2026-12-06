import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0≤x≤1, Σx = s}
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
# 3. Smooth‑max (used for the final polishing phases)
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(h)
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
# 6.  Derivative matrix  (one row per shift)
def gradient_matrix(h: np.ndarray) -> np.ndarray:
    """
    Returns G where G[ℓ+ n-1, i] = ∂m_ℓ / ∂h_i.
    ℓ ranges from -(n‑1) … (n‑1).
    """
    n = h.shape[0]
    rows = 2 * n - 1
    G = np.zeros((rows, n), dtype=np.float64)

    for ell in range(-(n - 1), n):
        idx = ell + n - 1
        if ell >= 0:
            # first part: 1‑h[i+ell]   for i = 0 … n‑ell‑1
            G[idx, : n - ell] += 1.0 - h[ell:]
            # second part: -h[i‑ell]   for i = ell … n‑1
            G[idx, ell:] -= h[: n - ell]
        else:
            d = -ell
            # first part: 1‑h[i+ell]=1‑h[i‑d]   for i = d … n‑1
            G[idx, d:] += 1.0 - h[: n - d]
            # second part: -h[i‑ell]=‑h[i+d]   for i = 0 … n‑d‑1
            G[idx, : n - d] -= h[d:]
    return G


# ----------------------------------------------------------------------
# 7.  One LP descent step (first‑order linearisation)
def lp_descent_step(h: np.ndarray, m: np.ndarray) -> (np.ndarray, float):
    """
    Solve
        min t
        s.t.  m + G·Δ ≤ t
              Σ Δ = 0
              -h ≤ Δ ≤ 1‑h
    Return the updated h (if an improvement is obtained) and its C5.
    """
    n = h.shape[0]
    G = gradient_matrix(h)                     # shape (2n‑1, n)
    rows = G.shape[0]

    # Linear programme data -------------------------------------------------
    # variables: Δ_0 … Δ_{n‑1}, t
    c = np.zeros(n + 1)
    c[-1] = 1.0                                 # minimise t

    # A_ub * x ≤ b_ub   ;  A_ub = [ G   -1 ]
    A_ub = np.hstack([G, -np.ones((rows, 1))])
    b_ub = -m                                   # because  m + GΔ ≤ t  ⇔  GΔ – t ≤ –m

    # Equality: Σ Δ = 0
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([0.0])

    # Bounds for Δ_i and t
    bounds = [(-h[i], 1.0 - h[i]) for i in range(n)] + [(None, None)]

    # Solve the LP ---------------------------------------------------------
    res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method='highs')

    if not res.success:
        return None, None

    delta = res.x[:n]                # direction in the feasible box
    # try the full step first, back‑track if necessary
    cur_c5 = compute_c5(h)
    for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
        new_h = h + scale * delta
        new_c5 = compute_c5(new_h)
        if new_c5 + 1e-13 < cur_c5:
            return new_h, new_c5
    # no improvement → signal failure
    return None, None


# ----------------------------------------------------------------------
# 8.  Local optimiser (LP steps + cheap random pair moves)
def improve_local(h_start: np.ndarray,
                  time_budget: float,
                  rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeated LP‑descent steps until no improvement is possible or the
    time budget expires.  If the LP is stuck we try a few random
    pair‑balancing moves.
    """
    h = h_start.copy()
    cur_c5 = compute_c5(h)
    t0 = time.time()
    n = h.shape[0]

    while time.time() - t0 < time_budget:
        m = mismatches(h)

        # ---- LP descent -------------------------------------------------
        new_h, new_c5 = lp_descent_step(h, m)
        if new_h is not None and new_c5 < cur_c5 - 1e-13:
            h, cur_c5 = new_h, new_c5
            continue

        # ---- fallback: random pair move ---------------------------------
        src_candidates = np.where(h > 1e-8)[0]
        tgt_candidates = np.where(h < 1.0 - 1e-8)[0]
        if src_candidates.size == 0 or tgt_candidates.size == 0:
            break
        src = rng.choice(src_candidates)
        tgt = rng.choice(tgt_candidates)
        delta_max = min(h[src], 1.0 - h[tgt])
        if delta_max <= 1e-12:
            break

        # direction for this pair (exact effect on every shift)
        d_vec = np.zeros(2 * n - 1)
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
            d_vec[idx] = val

        # exact line‑search on the piecewise‑linear max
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
        delta_opt = (lo + hi) / 2.0

        cand_h = h.copy()
        cand_h[src] -= delta_opt
        cand_h[tgt] += delta_opt
        cand_c5 = compute_c5(cand_h)

        if cand_c5 + 1e-13 < cur_c5:
            h, cur_c5 = cand_h, cand_c5
            continue

        # nothing improved -> stop
        break

    return h, cur_c5


# ----------------------------------------------------------------------
# 9.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return (h_values, c5_bound, n_points) that satisfies the Erdős
    constraints and (hopefully) beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()
    total_budget = float(budget_s)

    # ---------------------------------------------------------
    # 9.1  Discretisation – a slightly larger grid gives more freedom
    n = 800                                 # even → target_sum is integer
    dx = 2.0 / n
    target_sum = n / 2.0

    # ---------------------------------------------------------
    # 9.2  Warm‑start – interpolate the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # ---------------------------------------------------------
    # 9.3  Keep the best solution found so far
    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ---------------------------------------------------------
    # 9.4  Time‑budget handling
    # reserve ~30 % of the time for the polishing phases at the end
    polishing_budget = total_budget * 0.30
    search_budget = total_budget - polishing_budget
    per_restart = 30.0                     # seconds per random restart
    n_restarts = max(1, int(search_budget // per_restart))

    # ---------------------------------------------------------
    # 9.5  Random‑restart loop (including the warm start as first run)
    for run_id in range(n_restarts):
        time_left = total_budget - (time.time() - start_time)
        if time_left < per_restart + 5.0:
            break

        if run_id == 0:
            h0 = best_h.copy()
        else:
            # binary random start (exactly half ones) – often a good seed
            if rng.rand() < 0.5:
                idx = rng.permutation(n)
                h0 = np.zeros(n)
                h0[idx[:n // 2]] = 1.0
            else:
                h0 = rng.rand(n)
                h0 = proj_capsimplex(h0, target_sum)

        # local improvement
        h_opt, c5_opt = improve_local(h0, per_restart, rng)

        if c5_opt < best_c5 - 1e-13:
            best_h, best_c5 = h_opt, c5_opt

    # ---------------------------------------------------------
    # 9.6  Polishing – smooth gradient descent
    time_left = total_budget - (time.time() - start_time) - 5.0
    if time_left > 1.0:
        best_h, best_c5 = smooth_gradient_descent_corrected(best_h,
                                                            best_c5,
                                                            time_left,
                                                            rng)

    # ---------------------------------------------------------
    # 9.7  Final SLSQP refinement (high‑β smooth max)
    time_left = total_budget - (time.time() - start_time) - 0.5
    if time_left > 1.0:
        best_h, best_c5 = final_slsqp_opt(best_h,
                                          best_c5,
                                          time_left,
                                          rng)

    # ---------------------------------------------------------
    # 9.8  Guard against tiny numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ---------------------------------------------------------
    # 9.9  Return the solution
    return best_h, final_c5, n