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
# 2.  Correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1−h[i+ℓ])   for ℓ = −(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Smoothed max (log‑sum‑exp) – used later for gradient descent
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Optimal deterministic pair‑balancing for the current worst shift
def pair_balancing_optimal(h: np.ndarray,
                           m: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float, np.ndarray):
    """
    Repeatedly improve the worst shift ℓ* by moving mass from a
    source (positive derivative) to a target (negative derivative).
    The amount transferred is chosen *optimally* (exact line search
    on the convex max‑of‑lines function).
    """
    n = h.shape[0]
    best_h = h.copy()
    best_m = m.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        # ---- worst shift -------------------------------------------------
        worst_idx = int(np.argmax(best_m))
        ell = worst_idx - (n - 1)                     # integer shift

        # ---- derivative of that shift w.r.t. each coordinate -----------
        d = np.zeros(n)
        if ell >= 0:
            # term (1 - h[i+ell]) for i < n-ell
            d[: n - ell] += 1.0 - best_h[ell:]
            # term -h[i-ell] for i >= ell
            d[ell:]       -= best_h[: n - ell]
        else:
            dshift = -ell
            # i+ell = i-dshift  (i >= dshift)
            d[dshift:]    += 1.0 - best_h[: n - dshift]
            # i-ell = i+dshift  (i < n-dshift)
            d[: n - dshift] -= best_h[dshift:]

        # ---- choose best source (positive derivative) & target (negative) -----
        src_cand = np.where((d > eps) & (best_h > eps))[0]
        tgt_cand = np.where((d < -eps) & (best_h < 1.0 - eps))[0]

        if src_cand.size == 0 or tgt_cand.size == 0:
            # No improving move for this shift – stop
            break

        src = src_cand[np.argmax(d[src_cand])]
        tgt = tgt_cand[np.argmin(d[tgt_cand])]

        # ---- admissible transfer -----------------------------------------
        delta_max = min(best_h[src], 1.0 - best_h[tgt])
        if delta_max <= eps:
            break

        # ---- vector of the change of every shift per unit δ ---------------
        d_vec = np.zeros_like(best_m)                # length 2n‑1
        # (h[i+ℓ] + h[i‑ℓ]) – (h[j+ℓ] + h[j‑ℓ])  for all ℓ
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

        # ---- exact line‑search (convex piecewise‑linear) ------------------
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
        new_val = np.max(new_m) * (2.0 / n)

        if new_val < best_val - 1e-13:
            # accept the move
            best_h[src] -= delta_opt
            best_h[tgt] += delta_opt
            best_m = new_m
            best_val = new_val
        else:
            # No improvement – stop this phase
            break

    return best_h, best_val, best_m


# ----------------------------------------------------------------------
# 5.  Projected gradient descent on the smoothed max (exact gradient)
def smooth_gradient_descent_corrected(h: np.ndarray,
                                      cur_val: float,
                                      budget_sec: float,
                                      rng: np.random.RandomState) -> (np.ndarray, float):
    """Continuation on β with the exact gradient of the smooth‑max."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val

    # A richer schedule of β, going further into the “hard’’ regime
    betas = [5., 20., 80., 300., 1200., 4000., 15000., 50000., 150000., 500000.]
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

            if it >= 4000:            # a little more iterations than before
                break

    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Final SLSQP optimisation (high‑β smooth max)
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

    betas = [500., 2500., 10000., 40000., 200000.]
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
# 7.  Linear‑programming refinement (first‑order model)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly solve a linear programme that minimises the worst
    shift using the exact first‑order model.
    After each LP a back‑tracking line search guarantees a real
    improvement of the (scaled) C₅ value.
    """
    start = time.time()
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val

    while time.time() - start < budget_sec:
        # current mismatch vector (unscaled)
        m = mismatches(best_h)

        # ------------------------------------------------------------------
        # Build the derivative matrix d_{ℓ,i} = ∂m_ℓ/∂h_i
        dMat = np.ones((2 * n - 1, n), dtype=np.float64)
        for ell in range(-(n - 1), n):
            row = ell + n - 1
            if ell >= 0:
                # subtract h_{i+ell}
                dMat[row, : n - ell] -= best_h[ell:]
                # subtract h_{i-ell}
                dMat[row, ell:] -= best_h[: n - ell]
            else:
                shift = -ell
                # subtract h_{i+ell}
                dMat[row, shift:] -= best_h[: n - shift]
                # subtract h_{i-ell}
                dMat[row, : n - shift] -= best_h[shift:]

        # ------------------------------------------------------------------
        # Linear programme:
        #   minimise   t
        #   subject to dMat·Δ - t ≤ -m
        #              Σ Δ = 0
        #              -h ≤ Δ ≤ 1‑h
        A_ub = np.hstack([dMat, -np.ones((2 * n - 1, 1))])   # (2n‑1)×(n+1)
        b_ub = -m

        A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
        b_eq = np.array([0.0])

        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)]
        bounds.append((None, None))                     # t unrestricted

        # minimise t → objective vector has a 1 only for the last variable
        c = np.concatenate([np.zeros(n), [1.0]])

        # Solve the LP (HiGHS is fast for these moderate sizes)
        res = opt.linprog(c,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'maxiter': 2000})
        if not res.success:
            break

        delta = res.x[:n]
        if np.linalg.norm(delta, ord=1) < 1e-12:
            break          # no useful direction found

        # ------------------------------------------------------------------
        # Back‑tracking line search on the true (scaled) objective
        cand_h = best_h + delta
        cand_h = np.clip(cand_h, 0.0, 1.0)
        cand_val = compute_c5(cand_h)

        if cand_val < best_val - 1e-13:
            best_h, best_val = cand_h, cand_val
            continue

        # try reduced steps
        alpha = 0.5
        improved = False
        while alpha > 1e-6:
            cand_h = best_h + alpha * delta
            cand_h = np.clip(cand_h, 0.0, 1.0)
            cand_val = compute_c5(cand_h)
            if cand_val < best_val - 1e-13:
                best_h, best_val = cand_h, cand_val
                improved = True
                break
            alpha *= 0.5
        if not improved:
            break          # cannot make progress any more

    return best_h, best_val


# ----------------------------------------------------------------------
# 8.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a triple (h_values, c5_bound, n_points) that satisfies the
    Erdős constraints and beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # ---------------------------------------------------------
    # 8.1  Discretisation – a slightly finer grid gives more flexibility
    n = 800                               # even → target_sum = n/2 is integer
    target_sum = n / 2.0

    # ---------------------------------------------------------
    # 8.2  Warm‑start – interpolate the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + (2.0 / init.shape[0]) / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + (2.0 / n) / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # ---------------------------------------------------------
    # 8.3  Keep the best solution found so far
    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ---------------------------------------------------------
    # 8.4  Time‑budget allocation (rough percentages)
    total_budget = float(budget_s)
    safety = 5.0                     # a few seconds kept as a safety margin
    # 30 % → random restarts, 25 % → gradient descent,
    # 20 % → LP refinement, 15 % → final SLSQP
    time_restart = total_budget * 0.30
    time_grad    = total_budget * 0.25
    time_lp      = total_budget * 0.20
    time_slsqp   = total_budget * 0.15

    # ---------------------------------------------------------
    # 8.5  Random‑restart loop (pair‑balancing)
    min_run_time = 15.0                         # seconds per restart
    n_runs = max(1, int(time_restart // min_run_time))

    for run_id in range(n_runs):
        elapsed = time.time() - start_time
        if elapsed + min_run_time + safety > total_budget:
            break

        if run_id == 0:
            h_start = best_h.copy()
        else:
            h_start = rng.rand(n)
            h_start = proj_capsimplex(h_start, target_sum)

        m_start = mismatches(h_start)
        c5_start = np.max(m_start) * (2.0 / n)

        # Deterministic pair‑balancing on the allocated slice
        h_opt, c5_opt, _ = pair_balancing_optimal(
            h_start, m_start, c5_start,
            budget_sec=min_run_time, rng=rng)

        if c5_opt < best_c5:
            best_h, best_c5 = h_opt, c5_opt

    # ---------------------------------------------------------
    # 8.6  Projected gradient descent on the smoothed max
    remaining = total_budget - (time.time() - start_time) - safety - time_lp - time_slsqp
    if remaining > 2.0:
        best_h, best_c5 = smooth_gradient_descent_corrected(
            best_h, best_c5, remaining, rng)

    # ---------------------------------------------------------
    # 8.7  Linear‑programming refinement
    remaining = total_budget - (time.time() - start_time) - safety - time_slsqp
    if remaining > 1.0:
        best_h, best_c5 = lp_refine(best_h, best_c5, remaining, rng)

    # ---------------------------------------------------------
    # 8.8  Final SLSQP refinement (high‑β smooth max)
    remaining = total_budget - (time.time() - start_time) - safety
    if remaining > 0.5:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5, remaining, rng)

    # ---------------------------------------------------------
    # 8.9  Guard against tiny numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ---------------------------------------------------------
    # 8.10  Return the solution
    return best_h, final_c5, n