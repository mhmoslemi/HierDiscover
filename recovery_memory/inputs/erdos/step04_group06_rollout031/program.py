# -*- coding: utf-8 -*-
"""
Improved optimisation for the Erdős minimum‑overlap constant C₅.

Main ideas
----------
*  Linear‑programming based directional step that minimises the worst
   mismatch by linearising the objective.
*  Projected gradient / sub‑gradient refinements (as in the original code)
   are kept for final polishing.
*  The whole routine stays well inside the 1000 s budget and works with
   the standard discretisation size n = 600 (≈ 0.00333 step width).

The returned tuple  (h_values, c5_bound, n_points) can be fed directly
to the grader.
"""

import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0≤x≤1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of v onto the set {0 ≤ x ≤ 1, Σ x = s}.
    Uses a simple bisection on the Lagrange multiplier.
    """
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):                     # double precision is enough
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
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for all integer shifts ℓ (full mode)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Discrete C₅ for a step‑function h sampled on n points."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Gradient of a single mismatch m_ℓ with respect to h
def grad_m_ell(h: np.ndarray, ell: int) -> np.ndarray:
    """∂/∂h  Σ_i h[i]·(1‑h[i+ℓ]) (zero padding outside the interval)."""
    n = h.shape[0]
    g = np.zeros_like(h)
    if ell >= 0:
        shift = ell
        # term (1‑h[i+shift]) for i = 0 … n‑shift‑1
        if shift < n:
            idx = np.arange(n - shift)
            g[idx] += (1.0 - h[idx + shift])
        # term –h[i‑shift] for i = shift … n‑1
        if shift > 0:
            idx = np.arange(shift, n)
            g[idx] -= h[idx - shift]
    else:
        shift = -ell
        # ell < 0 : i‑shift ≥ 0  → i = shift … n‑1
        if shift < n:
            idx = np.arange(shift, n)
            g[idx] += (1.0 - h[idx - shift])
        # term –h[i+shift] for i = 0 … n‑shift‑1
        if shift > 0:
            idx = np.arange(n - shift)
            g[idx] -= h[idx + shift]
    return g


# ----------------------------------------------------------------------
# 4.  Linear‑programming direction for the worst lag
def solve_lp_direction(h: np.ndarray, target_sum: float):
    """
    Solve the LP that finds a feasible direction d which (in a linear
    approximation) minimises the maximal mismatch.
    Returns (d, t) where t is the predicted new maximal mismatch.
    If the LP fails, returns (None, None).
    """
    n = h.shape[0]
    m = mismatches(h)                     # length 2n‑1
    L = m.size

    # Build the gradient matrix G (L × n)
    G = np.empty((L, n), dtype=np.float64)
    for idx in range(L):
        ell = idx - (n - 1)
        G[idx, :] = grad_m_ell(h, ell)

    # Linear programme:
    #   minimise   t
    #   subject to G·d - t ≤ -m
    #              Σ d = 0
    #              -h ≤ d ≤ 1‑h
    #              t ≥ 0
    c = np.concatenate([np.zeros(n), [1.0]])          # objective coefficients

    # Equality Σ d_i = 0
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([0.0])

    # Inequalities G·d - t ≤ -m
    A_ub = np.concatenate([G, -np.ones((L, 1))], axis=1)
    b_ub = -m

    # Variable bounds
    bounds = [(-h[i], 1.0 - h[i]) for i in range(n)]
    bounds.append((0.0, None))                       # bound for t

    # Solve with the fast HiGHS interior point method
    res = opt.linprog(c,
                       A_ub=A_ub, b_ub=b_ub,
                       A_eq=A_eq, b_eq=b_eq,
                       bounds=bounds,
                       method='highs',
                       options={'presolve': True, 'time_limit': 5.0})
    if not res.success:
        return None, None
    d = res.x[:n]
    t = res.x[-1]
    return d, t


def lp_improve(h: np.ndarray,
               target_sum: float,
               rng: np.random.RandomState,
               max_scales=5):
    """
    One LP‑based improvement step.
    Returns a tuple (new_h, new_val).  If no improving step is found,
    returns (None, old_val).
    """
    old_val = compute_c5(h)
    d, t_pred = solve_lp_direction(h, target_sum)
    if d is None:
        return None, old_val

    # Try a few scaling factors (full step, then back‑track)
    for scale in [1.0, 0.5, 0.25, 0.125, 0.0625][:max_scales]:
        trial = h + scale * d
        # enforce the box constraints and the sum constraint
        trial = np.clip(trial, 0.0, 1.0)
        trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < old_val - 1e-12:
            return trial, val

    # If the LP direction does not improve, perform a tiny random shake‑up
    for _ in range(3):
        i, j = rng.randint(h.size, size=2)
        if i != j:
            max_transfer = min(h[i], 1.0 - h[j])
            if max_transfer > 0.0:
                delta = max_transfer * rng.rand() * 0.3
                trial = h.copy()
                trial[i] -= delta
                trial[j] += delta
                trial = proj_capsimplex(trial, target_sum)
                val = compute_c5(trial)
                if val < old_val - 1e-12:
                    return trial, val

    return None, old_val


# ----------------------------------------------------------------------
# 5.  Sub‑gradient descent on the worst lag (copied from the reference)
def subgradient_refine(h: np.ndarray,
                       target_sum: float,
                       time_budget: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Iteratively reduce the maximal mismatch by a projected sub‑gradient step."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = compute_c5(best_h)

    start = time.time()
    step_scale = 0.12
    no_improve = 0

    while time.time() - start < time_budget:
        m = mismatches(best_h)
        max_idx = np.argmax(m)
        ell = max_idx - (n - 1)

        g = grad_m_ell(best_h, ell)
        d = -g
        norm = np.linalg.norm(d)
        if norm < 1e-14:
            # tiny random perturbation when stuck
            i, j = rng.randint(n, size=2)
            if i != j and best_h[i] > 1e-12 and best_h[j] < 1 - 1e-12:
                delta = min(best_h[i], 1.0 - best_h[j]) * rng.rand() * 0.02
                trial = best_h.copy()
                trial[i] -= delta
                trial[j] += delta
                trial = proj_capsimplex(trial, target_sum)
                val = compute_c5(trial)
                if val < best_val - 1e-12:
                    best_h, best_val = trial, val
                    no_improve = 0
                else:
                    no_improve += 1
            else:
                no_improve += 1
            if no_improve > 400:
                break
            continue

        step = step_scale / norm
        trial = proj_capsimplex(best_h + step * d, target_sum)
        val = compute_c5(trial)

        if val < best_val - 1e-12:
            best_h, best_val = trial, val
            step_scale = min(step_scale * 1.15, 0.9)
            no_improve = 0
        else:
            step_scale *= 0.55
            no_improve += 1

        if no_improve > 1500:
            # occasional Gaussian shake‑up
            noise = rng.randn(n) * 0.02
            trial = proj_capsimplex(best_h + noise, target_sum)
            val = compute_c5(trial)
            if val < best_val:
                best_h, best_val = trial, val
                step_scale = 0.12
                no_improve = 0
            else:
                no_improve = 0
    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Final polish – targeted hill‑climb (same as reference)
def hill_climb_targeted(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Local optimisation – moves mass between four indices that belong to the
    worst lag.  Kept as a final “polish’’ step.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    eps = 1e-12
    start = time.time()
    proj_every = 800
    it = 0

    while time.time() - start < budget_sec:
        m = mismatches(best_h)
        idx = np.argmax(m)
        ell = idx - (n - 1)

        roll_h = np.roll(best_h, ell)
        s = best_h + roll_h

        inc_mask = (best_h < 1.0 - eps) & (roll_h < 1.0 - eps)
        dec_mask = (best_h > eps)       & (roll_h > eps)

        made_move = False
        if inc_mask.any() and dec_mask.any():
            s_inc = np.where(inc_mask, s, -np.inf)
            i_max = int(np.argmax(s_inc))

            s_dec = np.where(dec_mask, s,  np.inf)
            j_min = int(np.argmin(s_dec))

            if i_max != j_min:
                i2 = (i_max + ell) % n
                j2 = (j_min + ell) % n
                delta_max = min(1.0 - best_h[i_max],
                                1.0 - best_h[i2],
                                best_h[j_min],
                                best_h[j2])
                if delta_max > 0.0:
                    delta = delta_max * rng.rand() * 0.6 + 1e-10
                    trial = best_h.copy()
                    trial[i_max] += delta
                    trial[i2]    += delta
                    trial[j_min] -= delta
                    trial[j2]    -= delta
                    trial = np.clip(trial, 0.0, 1.0)

                    new_val = compute_c5(trial)
                    if new_val < best_val - 1e-12:
                        best_h, best_val = trial, new_val
                        made_move = True

        if not made_move:
            i, j = rng.randint(n, size=2)
            if i != j:
                if best_h[i] < best_h[j]:
                    i, j = j, i
                max_transfer = min(best_h[i], 1.0 - best_h[j])
                if max_transfer > 0.0:
                    delta = max_transfer * rng.rand() * 0.6
                    trial = best_h.copy()
                    trial[i] -= delta
                    trial[j] += delta
                    new_val = compute_c5(trial)
                    if new_val < best_val - 1e-12:
                        best_h, best_val = trial, new_val

        it += 1
        if it % proj_every == 0:
            best_h = proj_capsimplex(best_h, target_sum)
            best_val = compute_c5(best_h)

    return best_h, best_val


# ----------------------------------------------------------------------
# 7.  Main entry point
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points).

    The optimiser proceeds in three phases:
    * a quick initialisation (interpolated previous record + random starts);
    * a sequence of LP‑based directional steps that directly attack the
      current worst lag;
    * a short sub‑gradient refinement followed by a final hill‑climb.

    The whole job stops well before the allotted time limit.
    """
    rng = np.random.RandomState(seed)
    t_start = time.time()

    # ------------------------------------------------------------------
    # 1. Discretisation
    # A slightly finer grid (n = 600) gives the optimiser more freedom
    # while still being cheap to handle.
    n = 600
    target_sum = n / 2.0
    dx = 2.0 / n

    # ------------------------------------------------------------------
    # 2. Build a few feasible starting points
    init_candidates = []

    # a) use the provided construction (interpolated if needed)
    try:
        init = np.asarray(initial_h_values, dtype=float)
        if init.shape[0] == n:
            init_candidates.append(init.copy())
        else:
            # linear interpolation to the current size
            xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
            xs_new = np.linspace(0.0, 2.0, n,         endpoint=False) + dx / 2
            init_interp = np.interp(xs_new, xs_old, init)
            init_candidates.append(init_interp)
    except Exception:               # pragma: no cover
        pass

    # b) deterministic half‑1 / half‑0 pattern
    init_candidates.append(np.concatenate([np.ones(n // 2), np.zeros(n - n // 2)]))

    # c) a handful of random feasible vectors
    for _ in range(5):
        rnd = rng.rand(n)
        rnd = proj_capsimplex(rnd, target_sum)
        init_candidates.append(rnd)

    # ------------------------------------------------------------------
    # 3. Pick the best of the candidates
    best_h = None
    best_c5 = np.inf
    for cand in init_candidates:
        cand = proj_capsimplex(cand, target_sum)
        val = compute_c5(cand)
        if val < best_c5:
            best_c5, best_h = val, cand.copy()

    # ------------------------------------------------------------------
    # 4. LP based improvement loop
    # Allocate the majority of the budget for this phase.
    lp_time_budget = budget_s - (time.time() - t_start) - 30.0   # leave ~30 s for polishing
    lp_iter = 0
    while time.time() - t_start < budget_s - 20.0:
        # Stop if we have spent the allocated LP budget
        if time.time() - t_start > budget_s - 20.0:
            break
        new_h, new_val = lp_improve(best_h, target_sum, rng)
        if new_h is not None and new_val < best_c5 - 1e-12:
            best_h, best_c5 = new_h, new_val
            lp_iter += 1
            # reset a very small safety counter
        else:
            # no progress – give up after a few unsuccessful attempts
            if lp_iter > 0 and (time.time() - t_start) > (budget_s * 0.6):
                break
            # otherwise try a random shake‑up and continue
            noise = rng.randn(n) * 0.01
            trial = proj_capsimplex(best_h + noise, target_sum)
            trial_val = compute_c5(trial)
            if trial_val < best_c5 - 1e-12:
                best_h, best_c5 = trial, trial_val

    # ------------------------------------------------------------------
    # 5. Sub‑gradient refinement on the worst lag
    remaining = max(0.0, budget_s - (time.time() - t_start) - 8.0)
    if remaining > 0.0:
        best_h, best_c5 = subgradient_refine(best_h,
                                             target_sum,
                                             remaining,
                                             rng)

    # ------------------------------------------------------------------
    # 6. Final hill‑climb polish
    remaining = max(0.0, budget_s - (time.time() - t_start) - 2.0)
    if remaining > 0.0:
        best_h, best_c5 = hill_climb_targeted(best_h,
                                              best_c5,
                                              remaining,
                                              rng)

    # ------------------------------------------------------------------
    # 7. Return the solution
    final_c5 = compute_c5(best_h)
    return best_h, final_c5, n