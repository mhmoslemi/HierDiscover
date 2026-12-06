import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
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
# 2. Discrete overlap (full cross‑correlation) and C5 evaluation
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1−h[i+ℓ])   for ℓ = −(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smoothed max (log‑sum‑exp) – used by gradient / SLSQP stages
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(h)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Deterministic pair‑balancing hill‑climb
def deterministic_pair_balancing(h: np.ndarray,
                                 cur_val: float,
                                 budget_sec: float,
                                 rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly improve the worst shift ℓ* by moving mass from the entry that
    contributes most to that shift towards the entry that contributes least.
    The move is always admissible (keeps 0≤h≤1 and Σh fixed).
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    step = 0.15          # typical transferred mass
    min_step = 1e-7

    while time.time() - t0 < budget_sec:
        # ---- worst shift -------------------------------------------------
        m = mismatches(best_h) * (2.0 / n)   # scaled to actual integral values
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)           # true integer shift (may be negative)

        # ---- contribution vector S_i = h_{i+ell}+h_{i-ell} -------------
        S = np.zeros(n)
        if ell >= 0:
            S[:n - ell] += best_h[ell:]
            S[ell:] += best_h[:n - ell]
        else:
            d = -ell
            S[d:] += best_h[:n - d]
            S[:n - d] += best_h[d:]

        # ---- choose source (large S) and target (small S) -------------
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

        # ---- maximal admissible transfer ---------------------------------
        max_transfer = min(step,
                           best_h[src],            # src stays ≥0
                           1.0 - best_h[tgt])      # tgt stays ≤1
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
            step = min(0.5, step * 1.04)        # become a bit more aggressive
        else:
            step = max(step * 0.97, min_step)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Simple random‑swap hill‑climbing (kept from the reference code)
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
        max_transfer = min(step,
                           1.0 - best_h[i],     # i may increase only to 1
                           best_h[j])           # j may decrease only to 0
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = best_h.copy()
        trial[i] += delta
        trial[j] -= delta
        val = compute_c5(trial)
        if val < best_val - 1e-10:
            best_h, best_val = trial, val
            step = min(0.3, step * 1.05)
        else:
            step *= 0.96
    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Projected gradient descent on the smooth‑max objective
def smooth_gradient_descent(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Continuation on the smoothing parameter β.
    Each iteration moves h in the negative gradient direction of
    Φ_β(h) and projects back onto the capped simplex.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val

    betas = [5., 20., 80., 300., 1200., 5000., 20000.]
    t0 = time.time()
    for beta in betas:
        step = 0.5           # starting step size for this β
        min_step = 1e-8
        while time.time() - t0 < budget_sec:
            # current mismatches (un‑scaled)
            m = mismatches(best_h)
            max_m = np.max(m)
            # soft‑max weights
            w_raw = np.exp(beta * (m - max_m))
            w = w_raw / w_raw.sum()

            # kernel K_ℓ = w_{ℓ}+w_{-ℓ}
            K = np.zeros(n)
            K[0] = w[n - 1]                     # ℓ = 0
            for ell in range(1, n):
                K[ell] = w[n - 1 + ell] + w[n - 1 - ell]

            # gradient g = -conv(h, K)
            conv_full = np.convolve(best_h, K, mode='full')
            g = -conv_full[n - 1:n - 1 + n]

            trial = best_h - step * g
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target_sum)
            val = compute_c5(trial)

            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                step = min(step * 1.02, 2.0)   # be a little bolder
            else:
                step = max(step * 0.90, min_step)
    return best_h, best_val


# ----------------------------------------------------------------------
# 7. Final SLSQP optimisation on the (high‑β) smooth max
def sum_constraint(x, target):
    return np.sum(x) - target


def final_slsqp_opt(h: np.ndarray,
                    cur_val: float,
                    budget_sec: float,
                    rng: np.random.RandomState) -> (np.ndarray, float):
    """
    A few short SLSQP runs with an increasingly large β.
    The optimiser works on the smooth max; after each successful run we
    project back onto the capped simplex.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    betas = [200., 800., 2500., 8000., 20000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target_sum,)},)

        bounds = [(0.0, 1.0)] * n
        opts = {'maxiter': 1200,
                'ftol': 1e-9,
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
# 8. Small random perturbations + a short deterministic refinement
def perturb_and_refine(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Add a tiny uniform noise, re‑project and run a short deterministic
    pair‑balancing phase.  Used for a few quick restarts.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        noise = (rng.rand(n) - 0.5) * 2e-3    # at most ±0.001 each coordinate
        trial = best_h + noise
        trial = np.clip(trial, 0.0, 1.0)
        trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < best_val:
            # a short deterministic balancing to polish the perturbed point
            bal_time = 0.05                     # 50 ms per restart
            trial, val = deterministic_pair_balancing(trial, val,
                                                      bal_time, rng)
            if val < best_val:
                best_h, best_val = trial, val
    return best_h, best_val


# ----------------------------------------------------------------------
# 9. Linear‑programming refinement (one‑shot optimal redistribution)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Solve a linear programme that minimises the *linearised* max‑overlap.
    The LP gives a feasible redistribution δ; if the true C5 improves we
    accept the step (possibly with a back‑tracking line search).
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    # Pre‑compute the mismatch vector (unscaled)
    m = mismatches(best_h)                     # length 2n‑1, integer shifts
    L = m.shape[0]

    # Build the matrix G where G[ℓ,i] = 1 - h[i+ℓ] - h[i-ℓ]
    G = np.empty((L, n), dtype=float)
    for shift in range(-(n - 1), n):
        idx = shift + n - 1
        if shift >= 0:
            plus = np.concatenate([best_h[shift:], np.zeros(shift)])
            minus = np.concatenate([np.zeros(shift), best_h[:n - shift]])
        else:
            d = -shift
            plus = np.concatenate([np.zeros(d), best_h[:n - d]])
            minus = np.concatenate([best_h[d:], np.zeros(d)])
        G[idx, :] = 1.0 - plus - minus

    # Linear programme:
    # minimise   t
    # subject to G·δ - t ≤ -m
    #            Σ δ = 0
    #            -h_i ≤ δ_i ≤ 1−h_i
    #            t ≥ 0
    c = np.concatenate([np.zeros(n), [1.0]])        # objective: minimise t
    A_ub = np.hstack([G, -np.ones((L, 1))])
    b_ub = -m
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = np.array([0.0])
    bounds = [( -h[i], 1.0 - h[i]) for i in range(n)] + [(0.0, None)]

    # Solve only once – if it improves we keep the move, otherwise we stop.
    while time.time() - t0 < budget_sec:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method='highs',
                      options={'presolve': True, 'time_limit': max(0.0,
                             budget_sec - (time.time() - t0) - 0.1)})
        if not res.success:
            break

        delta = res.x[:n]          # feasible redistribution
        # try the full step first
        trial = best_h + delta
        trial = np.clip(trial, 0.0, 1.0)   # safety
        trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)

        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            # recompute data for a possible second LP pass
            m = mismatches(best_h)
            for shift in range(-(n - 1), n):
                idx = shift + n - 1
                if shift >= 0:
                    plus = np.concatenate([best_h[shift:], np.zeros(shift)])
                    minus = np.concatenate([np.zeros(shift), best_h[:n - shift]])
                else:
                    d = -shift
                    plus = np.concatenate([np.zeros(d), best_h[:n - d]])
                    minus = np.concatenate([best_h[d:], np.zeros(d)])
                G[idx, :] = 1.0 - plus - minus
            # continue trying to improve
            continue

        # No improvement with full step – back‑track
        alpha = 1.0
        improved = False
        while alpha > 1e-4:
            alpha *= 0.5
            trial = best_h + alpha * delta
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target_sum)
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                improved = True
                break
        if not improved:
            break                                 # cannot improve further
    return best_h, best_val


# ----------------------------------------------------------------------
# 10. Optimisation driver for a single start vector
def optimise_one(start_h: np.ndarray,
                 time_budget: float,
                 rng: np.random.RandomState) -> (np.ndarray, float):
    """Run the whole chain (gradient → pair‑balancing → LP …) inside time_budget."""
    n = start_h.shape[0]
    target_sum = n / 2.0
    cur_h = start_h.copy()
    cur_val = compute_c5(cur_h)

    t0 = time.time()
    # 1) Gradient descent on the smooth max (≈30 % of the budget)
    time_grad = 0.30 * time_budget
    cur_h, cur_val = smooth_gradient_descent(cur_h, cur_val, time_grad, rng)

    # 2) Deterministic pair‑balancing (≈30 %)
    time_bal = 0.30 * time_budget
    cur_h, cur_val = deterministic_pair_balancing(cur_h, cur_val,
                                                  time_bal, rng)

    # 3) Random swap hill‑climb (≈10 %)
    time_rand = 0.10 * time_budget
    cur_h, cur_val = hill_climb(cur_h, cur_val, time_rand, rng)

    # 4) LP refinement (≈10 %)
    time_lp = 0.10 * time_budget
    cur_h, cur_val = lp_refine(cur_h, cur_val, time_lp, rng)

    # 5) Final SLSQP refinement (≈5 %)
    time_slsqp = 0.05 * time_budget
    cur_h, cur_val = final_slsqp_opt(cur_h, cur_val, time_slsqp, rng)

    # 6) Tiny perturbations + short deterministic polish (remaining time)
    time_pert = max(0.0, time_budget - (time.time() - t0))
    if time_pert > 0.5:
        cur_h, cur_val = perturb_and_refine(cur_h, cur_val,
                                            time_pert, rng)

    # Guard against numerical drift
    cur_h = proj_capsimplex(cur_h, target_sum)
    cur_val = compute_c5(cur_h)
    return cur_h, cur_val


# ----------------------------------------------------------------------
# 11. Main entry point -------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a tuple (h_values, c5_bound, n_points) that satisfies the
    Erdős constraints and improves on the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 11.1 Discretisation – 800 points (dx ≈ 0.0025)
    n = 800                     # even → target_sum = n/2 is integer
    dx = 2.0 / n
    target_sum = n / 2.0

    # --------------------------------------------------------------
    # 11.2 Build a small set of diverse initial vectors
    init_candidates = []

    # 11.2.1 Interpolated supplied construction
    init0 = np.asarray(initial_h_values, dtype=float)
    if init0.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init0.shape[0], endpoint=False) + 0.5 * (2.0 / init0.shape[0])
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + 0.5 * dx
        init0 = np.interp(xs_new, xs_old, init0)
    init0 = np.clip(init0, 0.0, 1.0)
    init0 = proj_capsimplex(init0, target_sum)
    init_candidates.append(init0)

    # 11.2.2 Two random feasible vectors
    for _ in range(2):
        v = rng.rand(n)
        init_candidates.append(proj_capsimplex(v, target_sum))

    best_h = None
    best_c5 = float('inf')

    # --------------------------------------------------------------
    # 11.3 Distribute the total budget over the candidates
    total_budget = max(0.0, budget_s - 0.5)          # keep a small safety margin
    per_candidate = total_budget / len(init_candidates)

    for cand in init_candidates:
        # Run optimisation for this start point
        h_opt, c5_opt = optimise_one(cand, per_candidate, rng)

        if c5_opt < best_c5:
            best_h, best_c5 = h_opt, c5_opt

        # check remaining global time – if we are close to the limit we stop
        if time.time() - start_time > budget_s - 0.5:
            break

    # --------------------------------------------------------------
    # 11.4 Final safety projection (ensures exact sum)
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 11.5 Return the result
    return best_h, final_c5, n