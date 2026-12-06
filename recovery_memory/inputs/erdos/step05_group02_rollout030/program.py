import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 0.  Basic utilities ---------------------------------------------------
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto 0 ≤ x ≤ 1, Σx = s."""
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


def mismatches(h: np.ndarray) -> np.ndarray:
    """Full linear cross‑correlation  m[ℓ]=∑_i h[i]·(1‑h[i+ℓ]) ."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 1.  Smooth‑max objective (used by the SLSQP stage) -------------------
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


def sum_constraint(x, target):
    """Equality constraint Σx = target."""
    return np.sum(x) - target


# ----------------------------------------------------------------------
# 2.  Gradient‑pair balancing (local improvement) --------------------
def gradient_pair_balancing(h: np.ndarray,
                            cur_val: float,
                            budget_sec: float,
                            rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Uses the exact sub‑gradient for the current worst shift.
    Moves mass from a positive‑gradient coordinate to a negative‑gradient one.
    """
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h) * (2.0 / n)          # scaled to the integral
        worst_idx = int(np.argmax(m))
        ell = worst_idx - (n - 1)

        # sub‑gradient g_i = 1 - (h_{i+ℓ}+h_{i-ℓ})
        g = np.ones(n)
        if ell >= 0:
            g[:n - ell] -= best_h[ell:]
            g[ell:]      -= best_h[:n - ell]
        else:
            d = -ell
            g[d:]        -= best_h[:n - d]
            g[:n - d]    -= best_h[d:]

        pos = np.where(g > eps)[0]
        neg = np.where(g < -eps)[0]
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

        # otherwise try a random fraction
        delta = rng.rand() * max_transfer
        if delta > eps:
            trial = best_h.copy()
            trial[src] -= delta
            trial[tgt] += delta
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                continue

        break

    return best_h, best_val


# ----------------------------------------------------------------------
# 3.  Final SLSQP refinement -------------------------------------------
def final_slsqp_opt(h: np.ndarray,
                    cur_val: float,
                    budget_sec: float,
                    rng: np.random.RandomState) -> (np.ndarray, float):
    """SLSQP runs with increasing β; works as a polishing step."""
    n = h.shape[0]
    target = n / 2.0
    best_h, best_val = h.copy(), cur_val
    t0 = time.time()
    betas = [200., 800., 2500., 8000.]
    for beta in betas:
        if time.time() - t0 > budget_sec - 0.5:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({'type': 'eq',
                 'fun': sum_constraint,
                 'args': (target,)},)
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
            cand = proj_capsimplex(res.x, target)
            cand_val = compute_c5(cand)
            if cand_val < best_val:
                best_h, best_val = cand, cand_val
    return best_h, best_val


# ----------------------------------------------------------------------
# 4.  Successive linear‑programming refinement -------------------------
def lp_successive_refinement(h: np.ndarray,
                             cur_val: float,
                             max_step: float,
                             time_budget: float) -> (np.ndarray, float):
    """
    Iteratively solves a linear programme that linearises the worst‑shift
    constraints.  The step size is limited by ``max_step`` and shrunk if
    the linear model proves too aggressive.
    """
    n = h.shape[0]
    target = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    start = time.time()

    while time.time() - start < time_budget:
        # current mismatches (raw, not multiplied by dx)
        M = mismatches(best_h)               # length 2n‑1
        m = 2 * n - 1

        # Build the LP matrices:
        A_ub = np.empty((m, n + 1), dtype=np.float64)
        b_ub = np.empty(m, dtype=np.float64)

        # each row corresponds to a shift ℓ ∈ [-(n‑1), …, n‑1]
        for row, ell in enumerate(range(-n + 1, n)):
            g = np.ones(n, dtype=np.float64)

            if ell >= 0:
                # term h_{i+ℓ}
                if ell < n:
                    g[:n - ell] -= best_h[ell:]
                    # term h_{i‑ℓ}
                    g[ell:]      -= best_h[:n - ell]
            else:
                d = -ell
                # term h_{i+ℓ}=h_{i‑d}
                g[d:]   -= best_h[:n - d]
                # term h_{i‑ℓ}=h_{i+d}
                g[:n - d] -= best_h[d:]

            A_ub[row, :n] = g
            A_ub[row, n] = -1.0               # coefficient of the auxiliary variable t
            b_ub[row] = -M[row]

        # Equality: total mass does not change
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0])

        # Bounds for the perturbation Δ_i  (trust‑region) and for t≥0
        bounds = [(max(-best_h[i], -max_step), min(1.0 - best_h[i], max_step))
                  for i in range(n)]
        bounds.append((0.0, None))            # t

        # Linear objective: minimise the new worst mismatch t
        c = np.zeros(n + 1, dtype=np.float64)
        c[-1] = 1.0

        # Remaining time for the optimiser (highs is very fast)
        remaining = max(0.0, time_budget - (time.time() - start))
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True,
                                   'time_limit': remaining})

        if not res.success:
            break

        delta = res.x[:n]
        # try the full step, otherwise a damped step
        improved = False
        for scale in (1.0, 0.5, 0.25):
            trial = best_h + scale * delta
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target)   # enforce the exact integral
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                improved = True
                break

        if not improved:
            # linear model was too aggressive – shrink the trust region
            max_step *= 0.5
            if max_step < 1e-5:
                break
    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Main driver -------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) satisfying the Erdős constraints.
    The routine tries to push the bound below 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 5.1  Discretisation – 800 points (dx ≈ 0.0025)
    n = 800                           # even ⇒ target sum is integer
    dx = 2.0 / n
    target_sum = n / 2.0

    # --------------------------------------------------------------
    # 5.2  Warm start – use the supplied construction if present
    if 'initial_h_values' in globals():
        init = np.asarray(initial_h_values, dtype=float)
        if init.shape[0] != n:
            xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
            xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
            init = np.interp(xs_new, xs_old, init)
    else:
        init = np.full(n, 0.5)                     # fallback uniform

    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 5.3  First local polishing (gradient pair‑balancing)
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    t_gp1 = min(0.15 * budget_s, max(0.0, remaining - 10.0))
    best_h, best_c5 = gradient_pair_balancing(best_h, best_c5, t_gp1, rng)

    # --------------------------------------------------------------
    # 5.4  Successive‑LP refinement – the core new ingredient
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    t_lp = min(0.55 * budget_s, max(0.0, remaining - 10.0))
    best_h, best_c5 = lp_successive_refinement(best_h, best_c5,
                                               max_step=0.2,
                                               time_budget=t_lp)

    # --------------------------------------------------------------
    # 5.5  A second short gradient‑pair balancing (polish after LP)
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    t_gp2 = min(0.10 * budget_s, max(0.0, remaining - 5.0))
    best_h, best_c5 = gradient_pair_balancing(best_h, best_c5, t_gp2, rng)

    # --------------------------------------------------------------
    # 5.6  Final SLSQP polishing (if time permits)
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    if remaining > 2.0:
        best_h, best_c5 = final_slsqp_opt(best_h, best_c5,
                                          time_slsqp=remaining,
                                          rng=rng)

    # --------------------------------------------------------------
    # 5.7  Guard against tiny numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    return best_h, final_c5, n