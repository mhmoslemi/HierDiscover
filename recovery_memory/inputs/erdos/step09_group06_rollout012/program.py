import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp


# ----------------------------------------------------------------------
# 1.  Euclidean projection onto the capped simplex  {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto {0≤x≤1, Σx = s} (Euclidean projection)."""
    lo = -np.max(v) - 1.0                     # lower bound for the Lagrange multiplier λ
    hi =  np.max(v) + 1.0                     # upper bound for λ
    for _ in range(60):                       # binary search for λ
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
# 2.  Correlation / mismatches
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full linear correlation m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) (ℓ = –n+1 … n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Discrete C₅ for a step‑function (the value asked for by the judge)."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Smooth‑max (β·log‑sum‑exp) – a smooth approximation of the max
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Gradient of the smooth‑max (used by all gradient methods)
def smooth_max_gradient(h: np.ndarray, beta: float) -> np.ndarray:
    """Gradient of   β·log‑sum‑exp(beta·m)   w.r.t. h."""
    n = h.shape[0]
    m = mismatches(h)
    max_m = m.max()
    w_raw = np.exp(beta * (m - max_m))
    w = w_raw / w_raw.sum()                 # wℓ ≥ 0, Σ wℓ = 1

    # Build kernel Kℓ = wℓ + w_{‑ℓ} (ℓ>0) , K₀ = w₀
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
# 5.  Adam‑style projected gradient descent on the smooth‑max
def adam_smooth_gd(h0: np.ndarray,
                   target_sum: float,
                   time_budget: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """Adam optimisation of the smooth‑max for an increasing schedule of β."""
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

            # ----- gradient of the smooth‑max (re‑use w) -----
            mid = n - 1
            K = np.empty(n, dtype=float)
            K[0] = w[mid]
            for ell in range(1, n):
                K[ell] = w[mid + ell] + w[mid - ell]
            conv = np.convolve(best_h, K, mode='full')
            conv = conv[mid:mid + n]
            grad = 1.0 - conv

            # ----- Adam update -----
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

            # occasional stop‑check
            if t_iter % 3000 == 0 and time.time() - start > time_budget * 0.95:
                break
    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Deterministic greedy pair‑balancing (improved version)
def greedy_pair_balancing_v2(h: np.ndarray,
                             cur_val: float,
                             budget_sec: float,
                             rng: np.random.RandomState,
                             k_src_max: int = 30,
                             k_tgt_max: int = 30) -> (np.ndarray, float):
    """
    Repeatedly move mass from a source index (positive sub‑gradient)
    to a target index (negative sub‑gradient) for the currently worst shift.
    Candidate sets are larger than in the reference implementation.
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
        ell = worst_idx - (n - 1)                # shift corresponding to the worst entry

        # compute the derivative of the worst shift w.r.t. every h[i]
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

                # exact line‑search on a convex piece‑wise‑linear function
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

        if best_move is None:                 # no improving move was found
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


# ----------------------------------------------------------------------
# 7.  Random local search (tiny moves)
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
# 8.  Final polishing with SLSQP (smooth‑max with a larger β schedule)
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
                 'fun': lambda x, t=target_sum: np.sum(x) - t},)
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
# 9.  Linear‑programming refinement (new)
def build_J_matrix(h: np.ndarray) -> np.ndarray:
    """
    Build the Jacobian J_{ℓ,i} = ∂m_ℓ / ∂h_i = 1 - (h_{i+ℓ}+h_{i-ℓ})
    with zero padding outside the interval.
    Returns an array of shape (2*n-1, n).
    """
    n = h.shape[0]
    J = np.empty((2 * n - 1, n), dtype=np.float64)
    for ell in range(-n + 1, n):
        row = ell + n - 1
        if ell >= 0:
            # forward shift (i+ell) inside the interval
            plus = np.concatenate((h[ell:], np.zeros(ell, dtype=h.dtype)))
            # backward shift (i-ell)
            minus = np.concatenate((np.zeros(ell, dtype=h.dtype), h[:n - ell]))
        else:
            s = -ell
            plus = np.concatenate((np.zeros(s, dtype=h.dtype), h[:n - s]))
            minus = np.concatenate((h[s:], np.zeros(s, dtype=h.dtype)))
        J[row, :] = 1.0 - (plus + minus)
    return J


def linear_program_refine(h: np.ndarray,
                         cur_val: float,
                         time_budget: float,
                         rng: np.random.RandomState) -> (np.ndarray, float):
    """
    One‑or‑a‑few LP‑steps that lower the linearised maximum.
    Returns the improved function and its true C₅.
    """
    start = time.time()
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    # allow at most a few LP solves – each may be a little costly
    max_iter = 4
    for _ in range(max_iter):
        if time.time() - start > time_budget:
            break
        m = mismatches(best_h)                 # shape (2n‑1,)
        J = build_J_matrix(best_h)             # shape (2n‑1, n)

        # ----- build LP -----
        # variables = [Δh_0 … Δh_{n‑1} , t]
        c = np.zeros(n + 1, dtype=np.float64)
        c[-1] = 1.0                               # minimise t

        A_ub = np.hstack([J, -np.ones((2 * n - 1, 1), dtype=np.float64)])
        b_ub = -m

        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0], dtype=np.float64)

        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)]
        bounds.append((0.0, None))                # t ≥ 0

        # Solve – SciPy’s HiGHS is very fast for these sizes
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True, 'time_limit': max(0.2,
                                                                     time_budget - (time.time() - start) - 0.1)})

        if not res.success:
            break

        delta = res.x[:n]
        t_candidate = res.x[-1]

        # Apply the move and evaluate the true (non‑linear) objective
        new_h = best_h + delta
        new_val = compute_c5(new_h)

        # Accept only genuine improvement
        if new_val < best_val - 1e-12:
            best_h, best_val = new_h, new_val
        else:
            break
    return best_h, best_val


# ----------------------------------------------------------------------
# 10.  Main driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) that respects the
    constraints and (hopefully) beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ------------------------------------------------------------------
    # 10.1  Discretisation – a finer mesh than the original 800 points
    n = 960                     # must be ≤ 1000
    dx = 2.0 / n
    target_sum = n / 2.0

    # ------------------------------------------------------------------
    # 10.2  Warm‑start from the supplied construction (interpolated)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # ------------------------------------------------------------------
    # 10.3  Several starting points (the given one + a few random ones)
    starts = [init]
    # random dense starts
    for _ in range(3):
        rnd = rng.rand(n)
        starts.append(proj_capsimplex(rnd, target_sum))

    best_h = None
    best_val = np.inf

    # ------------------------------------------------------------------
    # 10.4  Optimise each start while we still have time
    for h0 in starts:
        elapsed = time.time() - start
        if elapsed >= budget_s - 5.0:            # keep a few seconds for the final guard
            break

        remaining = budget_s - elapsed - 5.0

        # ----- Phase 1 : Adam smooth‑max GD ------------------------------
        t_phase1 = remaining * 0.30
        h1, v1 = adam_smooth_gd(h0, target_sum, t_phase1, rng)

        # ----- Phase 2 : aggressive deterministic pair‑balancing ---------
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t_phase2 = remaining * 0.35
        h2, v2 = greedy_pair_balancing_v2(h1, v1, t_phase2, rng,
                                          k_src_max=40, k_tgt_max=40)

        # ----- Phase 3 : random tiny moves -------------------------------
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t_phase3 = remaining * 0.05
        h3, v3 = random_local_search(h2, v2, t_phase3, rng)

        # ----- Phase 4 : linear‑programming refinement --------------------
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 5.0
        t_phase4 = remaining * 0.10
        h4, v4 = linear_program_refine(h3, v3, t_phase4, rng)

        # ----- Phase 5 : final SLSQP polishing ---------------------------
        elapsed = time.time() - start
        remaining = budget_s - elapsed - 0.5
        if remaining > 0.5:
            h5, v5 = final_slsqp_opt_v2(h4, v4, remaining, rng)
        else:
            h5, v5 = h4, compute_c5(h4)

        if v5 < best_val:
            best_h, best_val = h5, v5

    # ------------------------------------------------------------------
    # 10.5  Final projection (tiny numerical drift may have appeared)
    if best_h is None:                               # safety net
        best_h = init
        best_val = compute_c5(best_h)
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 10.6  Return
    return best_h, final_c5, n