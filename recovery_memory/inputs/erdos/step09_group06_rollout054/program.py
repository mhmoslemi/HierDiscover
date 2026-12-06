import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp


# ----------------------------------------------------------------------
# 1. Euclidean projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto {0≤x≤1, Σx = s} (Euclidean projection)."""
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
    """Full linear correlation   m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])   (ℓ = –n+1 … n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Discrete C₅ for a step‑function (the value asked for by the judge)."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smooth‑max (β·log‑sum‑exp) – the smooth approximation of the max
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Gradient of the smooth‑max (used by all gradient methods)
def smooth_max_gradient(h: np.ndarray, beta: float) -> np.ndarray:
    """
    Gradient of   β·log‑sum‑exp(beta·m)   w.r.t. h.
    Uses the identity  ∂mℓ/∂h[i] = 1 – h[i+ℓ] – h[i‑ℓ]  (zero padding outside).
    """
    n = h.shape[0]
    m = mismatches(h)
    max_m = m.max()
    w_raw = np.exp(beta * (m - max_m))
    w = w_raw / w_raw.sum()                 # wℓ ≥ 0, Σ wℓ = 1

    # build kernel Kℓ = wℓ + w_{‑ℓ} (ℓ>0) , K₀ = w₀
    mid = n - 1
    K = np.empty(n, dtype=float)
    K[0] = w[mid]
    for ell in range(1, n):
        K[ell] = w[mid + ell] + w[mid - ell]

    conv = np.convolve(h, K, mode='full')
    conv = conv[mid:mid + n]                # the part that aligns with h
    grad = 1.0 - conv
    return grad


# ----------------------------------------------------------------------
# 5. Adam‑style projected gradient descent on the smooth‑max
def adam_smooth_gd(h0: np.ndarray,
                   target_sum: float,
                   time_budget: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Adam optimisation of the smooth‑max for an increasing schedule of β.
    Returns the best pair (h, C5) obtained within the time_budget.
    """
    betas = [5., 20., 80., 300., 1200., 4000., 15000., 50000., 150000.]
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
        lr = 0.6
        while time.time() - start < time_budget:
            m = mismatches(best_h)
            max_m = m.max()
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()
            mid = n - 1
            K = np.empty(n, dtype=float)
            K[0] = w[mid]
            for ell in range(1, n):
                K[ell] = w[mid + ell] + w[mid - ell]
            conv = np.convolve(best_h, K, mode='full')
            conv = conv[mid:mid + n]
            grad = 1.0 - conv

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

            if t_iter % 3000 == 0:
                if time.time() - start > time_budget * 0.95:
                    break
    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Deterministic greedy pair‑balancing (improved version)
def _dvec_for_pair(src: int, tgt: int, h: np.ndarray) -> np.ndarray:
    """
    Return the vector dℓ = change of mismatches for a *unit* transfer
    of mass from index `src` to index `tgt`.
    """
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
                             k_src_max: int = 15,
                             k_tgt_max: int = 15) -> (np.ndarray, float):
    """
    Deterministic improvement:
    repeatedly move mass from a source index (positive sub‑gradient)
    to a target index (negative sub‑gradient) for the currently worst shift.
    The candidate sets are larger than in the reference implementation.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    dx = 2.0 / n
    eps = 1e-12

    m = mismatches(h)
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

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
        d = 1.0 - (plus + minus)

        src_mask = d > eps
        tgt_mask = d < -eps
        if not src_mask.any() or not tgt_mask.any():
            break

        src_idx = np.where(src_mask)[0]
        tgt_idx = np.where(tgt_mask)[0]

        k_src = min(k_src_max, src_idx.size)
        k_tgt = min(k_tgt_max, tgt_idx.size)

        src_order = np.argsort(-d[src_idx])[:k_src]
        tgt_order = np.argsort(d[tgt_idx])[:k_tgt]

        src_cand = src_idx[src_order]
        tgt_cand = tgt_idx[tgt_order]

        best_move_val = best_val
        best_move = None

        for src in src_cand:
            for tgt in tgt_cand:
                delta_max = min(best_h[src], 1.0 - best_h[tgt])
                if delta_max <= eps:
                    continue
                d_vec = _dvec_for_pair(src, tgt, best_h)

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

        if best_move is None:
            break

        src, tgt, delta_opt, d_vec = best_move
        best_h[src] -= delta_opt
        best_h[tgt] += delta_opt
        m = m + delta_opt * d_vec
        best_val = best_move_val

    best_h = proj_capsimplex(best_h, target_sum)
    final_val = compute_c5(best_h)
    return best_h, final_val


# ----------------------------------------------------------------------
# 7. Equality constraint used by SLSQP
def sum_constraint(x, target):
    return np.sum(x) - target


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
    betas = [500., 2500., 10000., 40000., 150000., 500000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target_sum,)},)
        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 3000,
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
# 9. A tiny random local search (helps escape tiny local minima)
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
# 10. Linear‑programming descent direction
def lp_descent_step(h: np.ndarray,
                   m: np.ndarray,
                   k_constraints: int) -> (np.ndarray, float):
    """
    Solve a small LP that finds a direction d (within the box bounds)
    minimising the linearised worst‑shift value.
    Returns an improved h (and its C5) if the step is beneficial,
    otherwise (None, None).
    """
    n = h.shape[0]

    # pick the k_constraints most critical shifts
    if k_constraints >= len(m):
        idxs = np.arange(len(m))
    else:
        idxs = np.argpartition(-m, k_constraints - 1)[:k_constraints]
    shifts = idxs - (n - 1)

    # build the derivative rows D_ℓ,i = 1 - h[i+ℓ] - h[i-ℓ]
    D_sub = np.empty((len(idxs), n), dtype=float)
    for row, shift in enumerate(shifts):
        vec = np.ones(n, dtype=float)
        if shift >= 0:
            vec[:n - shift] -= h[shift:]               # 1 - h[i+ℓ]
            if shift > 0:
                vec[shift:] -= h[:n - shift]           # 1 - h[i-ℓ]
        else:
            s = -shift
            vec[s:] -= h[:n - s]                       # 1 - h[i+ℓ]  (ℓ<0)
            vec[:n - s] -= h[s:]                       # 1 - h[i-ℓ]
        D_sub[row, :] = vec

    # variables: d (n of them) and t (the new max)
    A_ub = np.hstack([D_sub, -np.ones((len(idxs), 1))])
    b_ub = -m[idxs]                # D d + m ≤ t   ⇒   D d - t ≤ -m

    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0              # Σ d_i = 0
    b_eq = np.array([0.0])

    bounds = [(-h[i], 1.0 - h[i]) for i in range(n)] + [(None, None)]  # t free
    c = np.zeros(n + 1)
    c[-1] = 1.0                    # minimise t

    try:
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds, method='highs')
    except Exception:
        return None, None

    if not res.success:
        return None, None

    d = res.x[:n]

    # try a few step‑sizes (full step, 3/4, 1/2, …)
    cur_val = compute_c5(h)
    best_h, best_val = None, cur_val
    for alpha in (1.0, 0.75, 0.5, 0.25, 0.125):
        new_h = h + alpha * d
        new_h = np.clip(new_h, 0.0, 1.0)      # safety
        val = compute_c5(new_h)
        if val < best_val:
            best_val = val
            best_h = new_h

    if best_h is not None and best_val < cur_val - 1e-12:
        target_sum = n / 2.0
        best_h = proj_capsimplex(best_h, target_sum)
        return best_h, best_val
    return None, None


# ----------------------------------------------------------------------
# 11. Simple symmetrisation utility
def symmetrize(h: np.ndarray) -> np.ndarray:
    """Replace h by (h + h[::-1])/2 – the optimisation problem is symmetric."""
    return (h + h[::-1]) / 2.0


# ----------------------------------------------------------------------
# 12. Main driver – returns (h, C₅, n_points)
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) that respects the
    constraints and (hopefully) beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 12.1 Discretisation (800 points – the original size)
    n = 800
    target_sum = n / 2.0

    # --------------------------------------------------------------
    # 12.2 Warm‑start from the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + (2.0 / init.shape[0]) / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + (2.0 / n) / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # also keep a symmetric copy (the optimum is symmetric)
    sym_init = symmetrize(init)
    sym_init = proj_capsimplex(sym_init, target_sum)

    starts = [init, sym_init]
    # a few random symmetric starts as well
    for _ in range(2):
        rnd = rng.rand(n)
        rnd = proj_capsimplex(rnd, target_sum)
        rnd = symmetrize(rnd)
        rnd = proj_capsimplex(rnd, target_sum)
        starts.append(rnd)

    best_h = None
    best_val = np.inf

    # --------------------------------------------------------------
    # 12.3 Optimise each start while we still have time
    for h0 in starts:
        if time.time() - start >= budget_s - 5.0:
            break

        # ----------------------------------------------------------------
        # Phase 1 – Adam on the smooth max
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t_phase1 = remaining * 0.30
        h1, v1 = adam_smooth_gd(h0, target_sum, t_phase1, rng)
        h1 = symmetrize(h1)
        h1 = proj_capsimplex(h1, target_sum)
        v1 = compute_c5(h1)

        if v1 < best_val:
            best_h, best_val = h1, v1

        # ----------------------------------------------------------------
        # Phase 2 – aggressive deterministic pair‑balancing
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t_phase2 = remaining * 0.20
        h2, v2 = greedy_pair_balancing_v2(h1, v1, t_phase2, rng,
                                          k_src_max=30, k_tgt_max=30)
        h2 = symmetrize(h2)
        h2 = proj_capsimplex(h2, target_sum)
        v2 = compute_c5(h2)
        if v2 < best_val:
            best_h, best_val = h2, v2

        # ----------------------------------------------------------------
        # Phase 3 – linear‑programming descent steps
        while True:
            if time.time() - start >= budget_s - 5.0:
                break
            m_cur = mismatches(h2)
            improved = False
            # try a cascade of constraint‑set sizes
            for kc in (30, 60, 120, 240):
                new_h, new_val = lp_descent_step(h2, m_cur, kc)
                if new_h is not None:
                    h2 = new_h
                    v2 = new_val
                    h2 = symmetrize(h2)
                    h2 = proj_capsimplex(h2, target_sum)
                    v2 = compute_c5(h2)
                    if v2 < best_val:
                        best_h, best_val = h2, v2
                    improved = True
                    break
            if not improved:
                break

        # ----------------------------------------------------------------
        # Phase 4 – cheap random local moves
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        if remaining > 0.5:
            t_phase4 = remaining * 0.10
            h4, v4 = random_local_search(h2, v2, t_phase4, rng)
            h4 = symmetrize(h4)
            h4 = proj_capsimplex(h4, target_sum)
            v4 = compute_c5(h4)
            if v4 < best_val:
                best_h, best_val = h4, v4

        # ----------------------------------------------------------------
        # Phase 5 – final SLSQP polishing (smooth max with huge β)
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 0.5
        if remaining > 0.5:
            h5, v5 = final_slsqp_opt_v2(h2, v2, remaining, rng)
            h5 = symmetrize(h5)
            h5 = proj_capsimplex(h5, target_sum)
            v5 = compute_c5(h5)
            if v5 < best_val:
                best_h, best_val = h5, v5

    # --------------------------------------------------------------------
    # 12.4 Final projection (tiny numerical drift may appear)
    if best_h is None:
        best_h = init
        best_val = compute_c5(best_h)
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------------
    # 12.5 Return the result
    return best_h, final_c5, n