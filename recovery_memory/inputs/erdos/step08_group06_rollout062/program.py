import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σ x = s}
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
    """Full correlation m[ℓ] = Σ_i h_i·(1−h_{i+ℓ}) for ℓ = −(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode="full")

def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C₅ for a step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx

# ----------------------------------------------------------------------
# 3. Smooth‑max (β·log‑sum‑exp) – exact gradient is used in the descent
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
    """
    Continuation on β with the exact gradient of the smooth‑max.
    """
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
            # kernel K_ℓ = w_ℓ + w_{‑ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]                     # ℓ = 0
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
# 6. Deterministic greedy pair‑balancing (exact line‑search)

def _shift_array(arr: np.ndarray, s: int) -> np.ndarray:
    """Shift arr by s places, zero‑padding.  Positive s → shift left."""
    n = arr.shape[0]
    out = np.empty_like(arr)
    if s >= 0:
        out[:n - s] = arr[s:]
        out[n - s:] = 0.0
    else:
        s = -s
        out[s:] = arr[:n - s]
        out[:s] = 0.0
    return out


def _dvec_for_pair(src: int, tgt: int, h: np.ndarray) -> np.ndarray:
    """
    Return the vector d_ℓ = change of mismatches for a unit transfer
    from src to tgt.
    """
    n = h.shape[0]
    dvec = np.empty(2 * n - 1, dtype=float)
    # loop over all possible shifts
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


def greedy_pair_balancing(h: np.ndarray,
                          cur_val: float,
                          budget_sec: float,
                          rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Deterministic improvement:
    repeatedly move mass from the index with the largest positive
    sub‑gradient to the index with the most negative sub‑gradient.
    The amount of mass is chosen by an exact line‑search that minimises
    the maximum correlation after the move.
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
        # worst shift
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # sub‑gradient of the worst shift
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
        d = 1.0 - (plus + minus)                     # ∂m_ℓ/∂h_i

        # candidate source / target sets
        src_mask = d > eps
        tgt_mask = d < -eps
        if not src_mask.any() or not tgt_mask.any():
            break

        src_idx = np.where(src_mask)[0]
        tgt_idx = np.where(tgt_mask)[0]

        # enlarge the candidate sets (more thorough search)
        k_src = min(20, src_idx.size)
        k_tgt = min(20, tgt_idx.size)

        # sort by magnitude of the gradient
        src_order = np.argsort(-d[src_idx])[:k_src]
        tgt_order = np.argsort(d[tgt_idx])[:k_tgt]   # most negative first

        src_cand = src_idx[src_order]
        tgt_cand = tgt_idx[tgt_order]

        # try every combination of the selected candidates
        best_move_val = best_val
        best_move = None

        for src in src_cand:
            for tgt in tgt_cand:
                delta_max = min(best_h[src], 1.0 - best_h[tgt])
                if delta_max <= eps:
                    continue
                d_vec = _dvec_for_pair(src, tgt, best_h)

                # exact line‑search (convex piece‑wise‑linear)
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

        if best_move is None:               # no improving move found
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
# 7. New optimisation stage – Convex‑Concave Procedure (CCCP)

def _build_lp_constraints(h: np.ndarray):
    """
    For a given h build the linear constraints
        a_ℓ·h + overlap_ℓ ≤ t    (for all ℓ = 0,…,n‑1)
    where a_ℓ = 1 – (h shifted left ℓ  +  h shifted right ℓ)
    and overlap_ℓ = Σ_i h_i·h_{i+ℓ}.
    Returns A_ub (shape (n, n+1)), b_ub (shape (n,)).
    The last column of A_ub corresponds to the variable –t.
    """
    n = h.shape[0]
    A_ub = np.empty((n, n + 1), dtype=np.float64)
    b_ub = np.empty(n, dtype=np.float64)

    for ell in range(n):
        plus = _shift_array(h, ell)      # h_{i+ℓ} (zero‑padded)
        minus = _shift_array(h, -ell)    # h_{i‑ℓ}
        a = 1.0 - (plus + minus)         # coefficient of h_i
        overlap = np.dot(h, plus)        # Σ_i h_i·h_{i+ℓ}

        A_ub[ell, :n] = a
        A_ub[ell, n] = -1.0               # coefficient of –t
        b_ub[ell] = -overlap
    return A_ub, b_ub


def cccp_optimize(h0: np.ndarray,
                  max_iter: int = 15,
                  budget_sec: float = 30.0,
                  rng: np.random.RandomState = None) -> (np.ndarray, float):
    """
    Convex‑Concave Procedure:
    repeat a linearisation of the concave part and solve the resulting LP.
    Returns the best h found and its C₅ value.
    """
    n = h0.shape[0]
    target_sum = n / 2.0
    h = proj_capsimplex(h0, target_sum)
    best_h = h.copy()
    best_val = compute_c5(h)

    t_start = time.time()
    for it in range(max_iter):
        if time.time() - t_start > budget_sec:
            break

        # ----- build LP -----
        A_ub, b_ub = _build_lp_constraints(h)

        # equality – total mass
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([target_sum])

        # bounds for h_i and for t
        bounds = [(0.0, 1.0)] * n + [(0.0, None)]

        # minimise t
        c = np.zeros(n + 1, dtype=np.float64)
        c[-1] = 1.0

        res = opt.linprog(c,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs')

        if not res.success:
            # LP failed – stop the CCCP loop
            break

        x = res.x
        h_new = np.clip(x[:n], 0.0, 1.0)
        h_new = proj_capsimplex(h_new, target_sum)

        val_new = compute_c5(h_new)
        if val_new < best_val - 1e-13:
            best_h, best_val = h_new, val_new

        # prepare next iteration
        h = h_new

    return best_h, best_val

# ----------------------------------------------------------------------
# 8. Helper – binary rounding respecting the exact mass constraint
def binary_round(h: np.ndarray, target_sum: float) -> np.ndarray:
    """Return a 0/1 vector with exactly target_sum ones – the largest entries of h."""
    n = h.shape[0]
    k = int(round(target_sum))
    idx = np.argsort(-h)[:k]
    hb = np.zeros_like(h)
    hb[idx] = 1.0
    return hb

# ----------------------------------------------------------------------
# 9. Main driver – returns (h, C₅, n_points)
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return (h_values, c5_bound, n_points) that satisfies the constraints
    and (hopefully) beats the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()
    n = 800                      # even → target_sum = n/2 is integer
    target_sum = n / 2.0
    dx = 2.0 / n

    # ---- initialise from the supplied construction -------------------------------------------------
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2.0
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2.0
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # ---- first CCCP optimisation (dedicated to lowering the max overlap) -------------------------
    time_for_cccp = budget_s * 0.25
    h_best, val_best = cccp_optimize(init,
                                      max_iter=20,
                                      budget_sec=time_for_cccp,
                                      rng=rng)

    # ---- random binary restarts + short CCCP runs -----------------------------------------------
    while time.time() - start < budget_s * 0.70:
        # create a fresh random binary pattern (exactly 400 ones)
        h_rand = np.zeros(n, dtype=float)
        ones_idx = rng.choice(n, int(target_sum), replace=False)
        h_rand[ones_idx] = 1.0

        # a brief CCCP refinement
        time_left = budget_s - (time.time() - start) - 5.0
        if time_left < 1.0:
            break
        h_cand, val_cand = cccp_optimize(h_rand,
                                          max_iter=12,
                                          budget_sec=time_left * 0.4,
                                          rng=rng)
        if val_cand < val_best:
            h_best, val_best = h_cand, val_cand

    # ---- binary rounding followed by the deterministic greedy balancer -------------------------
    hb = binary_round(h_best, target_sum)
    val_bin = compute_c5(hb)
    if val_bin < val_best:
        h_best, val_best = hb, val_bin

    # a more intensive greedy pair‑balancing (larger candidate sets)
    time_left = budget_s - (time.time() - start) - 0.5
    if time_left > 2.0:
        h_best, val_best = greedy_pair_balancing(h_best,
                                                  val_best,
                                                  time_left * 0.4,
                                                  rng)
        time_left = budget_s - (time.time() - start) - 0.5

    # ---- finish with a short smooth‑max GD and final SLSQP polish -------------------------------
    if time_left > 2.0:
        h_best, val_best = smooth_gradient_descent_corrected(h_best,
                                                             val_best,
                                                             time_left * 0.3,
                                                             rng)
        time_left = budget_s - (time.time() - start) - 0.5
        if time_left > 1.0:
            h_best, val_best = final_slsqp_opt(h_best,
                                               val_best,
                                               time_left,
                                               rng)

    # ---- final guard and return --------------------------------------------------------------------
    h_best = proj_capsimplex(h_best, target_sum)
    final_c5 = compute_c5(h_best)

    return h_best, final_c5, n