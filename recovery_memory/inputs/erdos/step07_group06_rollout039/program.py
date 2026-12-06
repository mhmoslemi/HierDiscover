import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 0.  Projection onto the capped simplex  Σx = s,  0 ≤ x ≤ 1
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto 0≤x≤1, Σx = s."""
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
# 1.  Basic helpers – correlation, C5 evaluation
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full linear cross‑correlation  m[ℓ]=∑_i h[i]·(1‑h[i+ℓ]) ."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 2.  Smooth‑max objective (used by the original code)
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ mℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 3.  Original optimisation phases (unchanged)
def smooth_gradient_descent(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """Continuation on the smoothing parameter β."""
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    betas = [5., 15., 50., 150., 500., 1500., 5000., 15000.]
    t0 = time.time()
    for beta in betas:
        step = 0.4
        min_step = 1e-7
        for it in range(2000):
            if time.time() - t0 > budget_sec:
                return best_h, best_val
            m = mismatches(best_h)                         # length 2n‑1
            max_m = np.max(m)
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()
            # kernel K_ℓ = w_{ℓ}+w_{-ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]
            # gradient g = -conv(h, K)
            conv_full = np.convolve(best_h, K, mode="full")
            g = -conv_full[n - 1:n - 1 + n]
            trial = best_h - step * g
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target)
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                step = min(step * 1.03, 1.0)
            else:
                step = max(step * 0.96, min_step)
    return best_h, best_val


def sum_constraint(x, target):
    return np.sum(x) - target


def final_slsqp_opt(h: np.ndarray,
                    cur_val: float,
                    budget_sec: float,
                    rng: np.random.RandomState) -> (np.ndarray, float):
    """Short SLSQP runs with increasing β."""
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    t0 = time.time()
    betas = [200., 800., 2500., 8000., 20000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target,)},)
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
            cand = proj_capsimplex(res.x, target)
            cand_val = compute_c5(cand)
            if cand_val < best_val:
                best_h, best_val = cand, cand_val
    return best_h, best_val


def deterministic_pair_balancing(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Improves the worst shift by moving mass from a “bad’’ entry to a “good’’ one."""
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    step = 0.15
    min_step = 1e-7

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h) * (2.0 / n)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # contribution S_i = h_{i+ℓ}+h_{i‑ℓ}
        S = np.zeros(n)
        if ell >= 0:
            S[:n - ell] += best_h[ell:]
            S[ell:] += best_h[:n - ell]
        else:
            d = -ell
            S[d:] += best_h[:n - d]
            S[:n - d] += best_h[d:]

        src_candidates = np.where(best_h > 0.0)[0]
        if src_candidates.size == 0:
            break
        src = src_candidates[np.argmax(S[src_candidates])]

        tgt_candidates = np.where(best_h < 1.0)[0]
        if tgt_candidates.size == 0:
            break
        tgt = tgt_candidates[np.argmin(S[tgt_candidates])]

        if src == tgt:
            continue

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
        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            step = min(0.5, step * 1.04)
        else:
            step = max(step * 0.97, min_step)

    return best_h, best_val


def gradient_pair_balancing(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Uses the exact sub‑gradient for the current worst shift.
    Moves mass from a coordinate with positive sub‑gradient to one with
    negative sub‑gradient (the direction that reduces the worst mismatch).
    """
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        # worst shift
        m = mismatches(best_h) * (2.0 / n)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # sub‑gradient g_i = 1 - (h_{i+ell}+h_{i-ell})
        g = np.ones(n)
        if ell >= 0:
            g[:n - ell] -= best_h[ell:]
            g[ell:] -= best_h[:n - ell]
        else:
            d = -ell
            g[d:] -= best_h[:n - d]
            g[:n - d] -= best_h[d:]

        pos = np.where(g > eps)[0]   # decreasing h_i reduces the worst m
        neg = np.where(g < -eps)[0]  # increasing h_i reduces the worst m
        if pos.size == 0 or neg.size == 0:
            break

        src = pos[np.argmax(g[pos])]
        tgt = neg[np.argmin(g[neg])]

        max_transfer = min(best_h[src], 1.0 - best_h[tgt])
        if max_transfer <= eps:
            break

        # try a full transfer first
        trial = best_h.copy()
        trial[src] -= max_transfer
        trial[tgt] += max_transfer
        val = compute_c5(trial)
        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            continue

        # otherwise try a random fraction of the possible transfer
        delta = rng.rand() * max_transfer
        if delta > eps:
            trial = best_h.copy()
            trial[src] -= delta
            trial[tgt] += delta
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                continue

        # if nothing helped, give up this iteration
        break

    return best_h, best_val


def simulated_annealing(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """Simple SA with random mass swaps; respects the sum constraint."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val_local = cur_val
    t0 = time.time()

    T0 = max(1e-4, best_val * 0.02)
    T = T0
    decay = 0.9992          # slower cooling for a richer exploration
    it = 0

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue

        if rng.rand() < 0.5:
            src, tgt = i, j
        else:
            src, tgt = j, i

        max_transfer = min(cur_h[src], 1.0 - cur_h[tgt])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[src] -= delta
        trial[tgt] += delta
        val = compute_c5(trial)

        dE = val - cur_val_local
        if dE < 0 or rng.rand() < np.exp(-dE / max(T, 1e-15)):
            cur_h, cur_val_local = trial, val
            if val < best_val:
                best_h, best_val = trial, val

        it += 1
        T = T0 * (decay ** it)

    return best_h, best_val


def random_binary_h(n: int, rng: np.random.RandomState) -> np.ndarray:
    """Uniform random {0,1} vector with exactly n/2 ones."""
    h = np.zeros(n, dtype=float)
    idx = rng.choice(n, n // 2, replace=False)
    h[idx] = 1.0
    return h


def random_interval_h(n: int,
                     rng: np.random.RandomState,
                     k: int = 5) -> np.ndarray:
    """Create a step‑function with `k` disjoint intervals (total mass = 1)."""
    lengths = rng.rand(k)
    lengths = lengths / lengths.sum()
    gaps = rng.rand(k + 1)
    gaps = gaps / gaps.sum()

    starts = np.empty(k, dtype=float)
    cur = gaps[0]
    for i in range(k):
        starts[i] = cur
        cur += lengths[i] + gaps[i + 1]

    intervals = [(starts[i], starts[i] + lengths[i]) for i in range(k)]

    dx = 2.0 / n
    h = np.zeros(n, dtype=float)

    for a, b in intervals:
        i_start = int(np.floor(a / dx))
        i_end = int(np.floor(b / dx))
        for i in range(max(0, i_start - 1), min(n, i_end + 2)):
            left = i * dx
            right = (i + 1) * dx
            overlap = max(0.0, min(b, right) - max(a, left))
            if overlap > 0.0:
                h[i] += overlap / dx

    h = np.clip(h, 0.0, 1.0)
    target = n / 2.0
    h = proj_capsimplex(h, target)
    return h


def random_fractions_h(n: int, rng: np.random.RandomState) -> np.ndarray:
    """Random vector in [0,1] projected onto the capped simplex."""
    v = rng.rand(n)
    target = n / 2.0
    return proj_capsimplex(v, target)


# ----------------------------------------------------------------------
# 4.  Exact sub‑gradient for the worst shift (new routine)
def subgradient_of_shift(h: np.ndarray, ell: int) -> np.ndarray:
    """
    Sub‑gradient of M_ℓ(h) = Σ_i h_i(1‑h_{i+ℓ}) for a given shift ℓ.
    Out‑of‑range indices are treated as zero.
    """
    n = h.shape[0]
    g = np.ones(n)
    if ell >= 0:
        # (1‑h_{i+ℓ}) part
        g[:n - ell] -= h[ell:]
        # –h_{i‑ℓ} part
        g[ell:] -= h[:n - ell]
    else:
        d = -ell
        # (1‑h_{i‑d}) part
        g[d:] -= h[:n - d]
        # –h_{i+d} part
        g[:n - d] -= h[d:]
    return g


def subgradient_descent(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Projected sub‑gradient descent that always moves along the
    exact sub‑gradient of the *current* worst shift.
    """
    n = h.shape[0]
    target = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    step = 5e-2          # initial step length
    min_step = 1e-8

    while time.time() - t0 < budget_sec:
        # worst shift
        m = mismatches(best_h)
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # sub‑gradient of the worst shift
        g = subgradient_of_shift(best_h, ell)

        # if gradient is numerically zero we are (practically) optimal
        if np.linalg.norm(g) < 1e-12:
            break

        trial = best_h - step * g
        trial = np.clip(trial, 0.0, 1.0)
        trial = proj_capsimplex(trial, target)
        val = compute_c5(trial)

        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            step = min(step * 1.05, 1.0)   # enlarge a little
            continue

        step = max(step * 0.7, min_step)

        # occasional tiny random jitter to escape shallow plateaux
        if rng.rand() < 0.005:
            noise = (rng.rand(n) - 0.5) * 2e-3
            trial2 = best_h + noise
            trial2 = np.clip(trial2, 0.0, 1.0)
            trial2 = proj_capsimplex(trial2, target)
            val2 = compute_c5(trial2)
            if val2 < best_val - 1e-12:
                best_h, best_val = trial2, val2

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  New Linear‑Programming polishing
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Iterated linear‑programming refinement.
    At each iteration we solve the LP that minimises the linearised
    worst‑shift overlap and then take a back‑tracking step along the
    direction found by the LP.
    """
    n = h.shape[0]
    target = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    # coefficient vector for the linear programme: minimise z
    c = np.concatenate([np.zeros(n), np.array([1.0])])

    while time.time() - t0 < budget_sec:
        # current mismatches (without dx)
        m = mismatches(best_h)                 # length 2n‑1
        max_m = np.max(m)

        # ----- build the LP -------------------------------------------------
        nrows = 2 * n - 1
        # A_ub * x <= b_ub
        A_ub = np.zeros((nrows, n + 1), dtype=float)
        b_ub = -m.astype(float)                # -M_ℓ

        # column for the auxiliary variable z
        A_ub[:, n] = -1.0

        # fill the -S_i^ℓ part
        for ell in range(-(n - 1), n):
            row = ell + n - 1
            S = np.zeros(n, dtype=float)
            if ell >= 0:
                ell_int = ell
                S[:n - ell_int] += best_h[ell_int:]
                S[ell_int:] += best_h[:n - ell_int]
            else:
                d = -ell
                S[d:] += best_h[:n - d]
                S[:n - d] += best_h[d:]
            A_ub[row, :n] = -S

        # equality: sum δ_i = 0  (the last variable is z)
        A_eq = np.zeros((1, n + 1), dtype=float)
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0])

        # variable bounds: –h_i ≤ δ_i ≤ 1‑h_i ,   z free
        var_bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)]
        var_bounds.append((None, None))          # bounds for z

        # solve
        res = opt.linprog(c,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=var_bounds,
                          method='highs',
                          options={'presolve': True})
        if not res.success:
            break

        delta = res.x[:n]
        predicted_z = res.x[n]                 # linearised worst mismatch

        # ----- try to apply the move ---------------------------------------
        improved = False
        for lam in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial_h = best_h + lam * delta
            # safety: keep inside the box and the sum constraint
            trial_h = np.clip(trial_h, 0.0, 1.0)
            trial_h = proj_capsimplex(trial_h, target)
            trial_val = compute_c5(trial_h)
            if trial_val < best_val - 1e-12:
                best_h, best_val = trial_h, trial_val
                improved = True
                break
        if not improved:
            # no improvement – stop the LP polishing loop
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Main driver – with a larger LP‑polishing phase
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) satisfying the Erdős constraints.
    The routine follows the original multi‑start pipeline but inserts a
    dedicated linear‑programming polishing step that is capable of
    pushing the bound below 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()
    n = 800                     # default grid (under 1000 as required)
    dx = 2.0 / n
    target_sum = n / 2.0

    # ------------------------------------------------------------------
    # 6.1  Warm start from the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 6.2  Multi‑start stage (≈30 % of the total budget)
    time_ms = max(0.0, budget_s * 0.30)
    candidates = [best_h]                         # keep the warm start
    n_bin = 4                                     # number of random binary seeds
    n_int = 4                                     # number of random interval seeds
    for _ in range(n_bin):
        candidates.append(random_binary_h(n, rng))
    for _ in range(n_int):
        candidates.append(random_interval_h(n, rng, k=5))
    # a few fractional random seeds
    for _ in range(2):
        candidates.append(random_fractions_h(n, rng))

    per_cand_budget = time_ms / max(1, len(candidates))
    for cand in candidates:
        if time.time() - start > budget_s - 10.0:
            break
        cand = proj_capsimplex(cand, target_sum)
        cand_val = compute_c5(cand)

        # short deterministic pair‑balancing
        cand, cand_val = gradient_pair_balancing(cand, cand_val,
                                                 per_cand_budget * 0.35,
                                                 rng)

        # sub‑gradient refinement
        cand, cand_val = subgradient_descent(cand, cand_val,
                                             per_cand_budget * 0.35,
                                             rng)

        # LP polishing (the new ingredient)
        cand, cand_val = lp_refine(cand, cand_val,
                                   per_cand_budget * 0.30,
                                   rng)

        if cand_val < best_c5:
            best_h, best_c5 = cand, cand_val

    # ------------------------------------------------------------------
    # 6.3  Simulated annealing (≈15 % of the remaining budget)
    time_sa = max(0.0, budget_s * 0.15)
    best_h, best_c5 = simulated_annealing(best_h, best_c5, time_sa, rng)

    # ------------------------------------------------------------------
    # 6.4  Smooth‑max gradient descent (≈15 % of the remaining budget)
    time_sgd = max(0.0, budget_s * 0.15)
    best_h, best_c5 = smooth_gradient_descent(best_h, best_c5,
                                              time_sgd, rng)

    # ------------------------------------------------------------------
    # 6.5  Final SLSQP refinement (≈10 % of the remaining budget)
    time_slsqp = max(0.0,
                     budget_s - (time.time() - start) - 2.0)
    if time_slsqp > 2.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5,
                                          time_slsqp, rng)

    # ------------------------------------------------------------------
    # 6.6  Dedicated LP polishing on the final candidate (the remaining time)
    time_lp = max(0.0, budget_s - (time.time() - start) - 1.0)
    if time_lp > 2.0:
        best_h, best_c5 = lp_refine(best_h, best_c5,
                                    time_lp, rng)

    # ------------------------------------------------------------------
    # 6.7  Guard against tiny numerical drift and return the result
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n