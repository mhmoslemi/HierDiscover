# -*- coding: utf-8 -*-
"""
Improved optimiser for the Erdős minimum–overlap constant C₅.

Main ideas
----------
*   Keep the three‑phase scheme from the reference implementation.
*   Add a convex‑concave (DC) refinement that solves a linear programme
    obtained by first‑order Taylor expansion of the bilinear terms
    h_i·h_{i‑ℓ}.  Each LP is solved with SciPy’s HiGHS backend and
    therefore converges in a few milliseconds.
*   Slightly more aggressive schedules for the sub‑gradient and the
    smooth‑max phases.
*   Keep everything deterministic apart from a few random starts.

The routine obeys all competition rules:
    – No I/O,
    – Only allowed imports,
    – All helpers are top‑level functions,
    – Returns (h_values, c5_bound, n_points).
"""

import time
import math
import numpy as np
from scipy import optimize, interpolate

# ----------------------------------------------------------------------
# 1.  Projection onto the feasible set {0 ≤ h_i ≤ 1, Σ h_i = n/2}
# ----------------------------------------------------------------------
def project_onto_feasible(h):
    """Water‑filling projection onto the simplex with box constraints."""
    n = h.size
    target = n * 0.5

    # box projection
    h = np.clip(h, 0.0, 1.0)

    # iterative correction of the sum (very cheap, converges fast)
    for _ in range(12):
        cur_sum = np.sum(h)
        diff = target - cur_sum
        if abs(diff) < 1e-12:
            break

        free = (h > 1e-12) & (h < 1.0 - 1e-12)
        nfree = np.count_nonzero(free)
        if nfree == 0:
            h += diff / n
        else:
            add = diff / nfree
            h[free] += add

        h = np.clip(h, 0.0, 1.0)

    # final tiny correction (numeric safety)
    cur_sum = np.sum(h)
    diff = target - cur_sum
    if abs(diff) > 1e-12:
        for i in range(n):
            if 1e-12 < h[i] < 1.0 - 1e-12:
                h[i] = min(max(h[i] + diff, 0.0), 1.0)
                break
    return h


# ----------------------------------------------------------------------
# 2.  Exact objective (used for reporting)
# ----------------------------------------------------------------------
def c5_value(h):
    """Exact bound:  C₅ = (2/n)·maxℓ Σ_i h_i·(1 – h_{i‑ℓ})."""
    n = h.size
    conv = np.correlate(h, 1.0 - h, mode='full')
    return np.max(conv) * (2.0 / n)


# ----------------------------------------------------------------------
# 3.  Sub‑gradient descent on the *exact* max‑overlap objective
# ----------------------------------------------------------------------
def subgradient_descent(h, max_iters, init_step, step_decay, deadline):
    """
    Simple sub‑gradient descent that always follows the worst lag.
    Returns the best feasible point encountered.
    """
    step = init_step
    best_h = h.copy()
    best_val = c5_value(h)

    n = h.size
    for _ in range(max_iters):
        if time.time() > deadline:
            break

        # worst lag
        conv = np.correlate(h, 1.0 - h, mode='full')
        max_idx = np.argmax(conv)
        lag = max_idx - (n - 1)

        # sub‑gradient of C_ℓ for the worst lag
        g = np.ones_like(h)
        if lag >= 0:
            g[lag:] -= h[: n - lag]
            g[: n - lag] -= h[lag:]
        else:
            p = -lag
            g[: n - p] -= h[p:]
            g[p:] -= h[: n - p]

        # gradient step + projection
        h_new = h - step * g
        h_new = project_onto_feasible(h_new)

        cur_val = c5_value(h_new)
        if cur_val < best_val:
            best_val = cur_val
            best_h = h_new.copy()

        h = h_new
        step *= step_decay

    return best_h


# ----------------------------------------------------------------------
# 4.  Smooth approximation of the max‑overlap objective
# ----------------------------------------------------------------------
def smooth_obj_and_grad(h, alpha):
    """
    Returns (Fα, ∇Fα) where

        Fα(h) = maxℓ Cℓ(h) + (1/α)·log Σℓ exp(α·(Cℓ – maxC))

    and Cℓ(h)= Σ_i h_i·(1 – h_{i‑ℓ}) .
    """
    n = h.size
    C = np.correlate(h, 1.0 - h, mode='full')
    maxC = np.max(C)

    shifted = C - maxC
    exp_vals = np.exp(alpha * shifted)
    sum_exp = np.sum(exp_vals)
    smooth = maxC + math.log(sum_exp) / alpha

    w = exp_vals / sum_exp  # convex weights

    grad = np.zeros_like(h)
    idx = 0
    for lag in range(-n + 1, n):
        wi = w[idx]
        if wi != 0.0:
            if lag >= 0:
                grad[lag:] += wi * (1.0 - h[: n - lag])
                grad[: n - lag] -= wi * h[lag:]
            else:
                p = -lag
                grad[: n - p] += wi * (1.0 - h[p:])
                grad[p:] -= wi * h[: n - p]
        idx += 1

    return smooth, grad


class SmoothObj:
    """Callable for SciPy’s minimise (smooth max with a fixed α)."""
    def __init__(self, alpha):
        self.alpha = alpha

    def fun(self, h):
        val, _ = smooth_obj_and_grad(h, self.alpha)
        return val

    def jac(self, h):
        _, g = smooth_obj_and_grad(h, self.alpha)
        return g


def smooth_gradient_descent(h, alphas, steps_per_alpha, deadline):
    """
    Projected gradient descent on the smooth‑max objective.
    The smoothing parameter α is increased successively.
    """
    for alpha in alphas:
        # step size that shrinks with α (larger α → sharper landscape)
        step = 0.5 / (np.sqrt(alpha) + 1e-12)
        for _ in range(steps_per_alpha):
            if time.time() > deadline:
                return h
            _, grad = smooth_obj_and_grad(h, alpha)
            h = project_onto_feasible(h - step * grad)
    return h


# ----------------------------------------------------------------------
# 5.  Linearised DC (convex‑concave) refinement via LP
# ----------------------------------------------------------------------
def linearized_lp_refine(h):
    """
    One DC iteration:
        minimise   t
        subject to Σ_i (1‑h_{i‑ℓ}⁰‑h_{i+ℓ}⁰)·h_i + const_ℓ ≤ t   ∀ℓ
        0 ≤ h_i ≤ 1 ,   Σ_i h_i = n/2

    (h⁰ denotes the current point, const_ℓ = Σ_i h_i⁰·h_{i‑ℓ}⁰).
    Returns the (projected) solution of the LP.
    """
    n = h.size
    target = n * 0.5

    # constant term = correlation of the current vector with itself
    consts = np.correlate(h, h, mode='full')          # length 2n‑1

    # coefficients of the linear part (shape: (2n‑1, n))
    coeffs = np.empty((2 * n - 1, n), dtype=np.float64)
    for idx, lag in enumerate(range(-n + 1, n)):
        coeff = np.ones(n)
        if lag >= 0:
            if lag < n:
                coeff[lag:] -= h[: n - lag]          # –h_{i‑ℓ}⁰
                coeff[: n - lag] -= h[lag:]          # –h_{i+ℓ}⁰
        else:
            p = -lag
            coeff[: n - p] -= h[p:]                   # –h_{i‑ℓ}⁰  (ℓ<0)
            coeff[p:] -= h[: n - p]                   # –h_{i+ℓ}⁰  (ℓ<0)
        coeffs[idx] = coeff

    # Linear programme data (variables = [h_0,…,h_{n‑1}, t])
    c = np.zeros(n + 1)
    c[-1] = 1.0                                     # minimise t

    A_ub = np.concatenate([coeffs, -np.ones((2 * n - 1, 1))], axis=1)
    b_ub = -consts                                   # coeff·h - t ≤ –const

    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([target])

    bounds = [(0.0, 1.0)] * n + [(0.0, None)]          # t ≥ 0, unbounded above

    res = optimize.linprog(c,
                           A_ub=A_ub, b_ub=b_ub,
                           A_eq=A_eq, b_eq=b_eq,
                           bounds=bounds,
                           method='highs',
                           options={'presolve': True})
    if not res.success:
        # If the LP fails (should be rare) we simply keep the current point.
        return h

    h_new = res.x[:n]
    h_new = np.clip(h_new, 0.0, 1.0)
    # The equality constraint is satisfied up to numerical precision;
    # a final projection guarantees feasibility.
    return project_onto_feasible(h_new)


# ----------------------------------------------------------------------
# 6.  Final SLSQP refinement (high α values)
# ----------------------------------------------------------------------
def slsqp_refine(h, alphas, deadline):
    """
    Refine with a sequence of SLSQP runs on the smooth objective
    (very large smoothing parameters → true max).
    """
    n = h.size
    cons = ({
        'type': 'eq',
        'fun': lambda hh: np.sum(hh) - n * 0.5,
        'jac': lambda hh: np.ones_like(hh)
    },)
    bounds = [(0.0, 1.0)] * n

    for alpha in alphas:
        if time.time() > deadline:
            break
        obj = SmoothObj(alpha)
        res = optimize.minimize(fun=obj.fun,
                                x0=h,
                                jac=obj.jac,
                                bounds=bounds,
                                constraints=cons,
                                method='SLSQP',
                                options={'maxiter': 500,
                                         'ftol': 1e-12,
                                         'disp': False})
        h = project_onto_feasible(res.x)
    return h


# ----------------------------------------------------------------------
# 7.  Main entry point required by the judging system
# ----------------------------------------------------------------------
def run(seed=42, budget_s=1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) where

        h_values – list of step‑function values on a uniform grid,
        c5_bound – achieved upper bound,
        n_points – number of discretisation points used.
    """
    np.random.seed(seed)
    start_time = time.time()
    total_deadline = start_time + 0.94 * budget_s   # a small safety margin

    # ------------------------------------------------------------------
    # a) discretisation size (even, not too large)
    # ------------------------------------------------------------------
    n = 300
    if n % 2:
        n += 1

    # ------------------------------------------------------------------
    # b) collection of starting points
    # ------------------------------------------------------------------
    starts = []

    # supplied initial_h_values   (interpolated / projected if needed)
    if 'initial_h_values' in globals():
        init = np.asarray(initial_h_values, dtype=float)
        if init.size != n:
            old_x = np.linspace(0.0, 2.0, init.size, endpoint=False)
            new_x = np.linspace(0.0, 2.0, n, endpoint=False)
            f = interpolate.interp1d(old_x, init, kind='linear',
                                     fill_value='extrapolate')
            init = f(new_x)
        init = np.clip(init, 0.0, 1.0)
        init = project_onto_feasible(init)
        starts.append(init)

    # deterministic shapes that historically work well
    x = np.linspace(0.0, 2.0, n, endpoint=False)

    tri = 1.0 - np.abs(x - 1.0)                   # triangular bump
    tri = np.clip(tri, 0.0, 1.0)
    tri = project_onto_feasible(tri)
    starts.append(tri)

    sin2 = np.sin(np.pi * x / 2.0) ** 2         # sin² shape (integral = 1)
    sin2 = np.clip(sin2, 0.0, 1.0)
    sin2 = project_onto_feasible(sin2)
    starts.append(sin2)

    # a few random binary vectors (exactly n/2 ones)
    for _ in range(6):
        h = np.zeros(n, dtype=float)
        h[np.random.choice(n, n // 2, replace=False)] = 1.0
        starts.append(h)

    # a few random continuous vectors, projected onto the feasible set
    for _ in range(4):
        h = np.random.rand(n)
        h = project_onto_feasible(h)
        starts.append(h)

    # ------------------------------------------------------------------
    # c) optimisation parameters
    # ------------------------------------------------------------------
    best_h = None
    best_val = math.inf

    # sub‑gradient phase
    subgrad_iters = 2000
    subgrad_init_step = 0.45
    subgrad_step_decay = 0.9996

    # smooth‑max phase (increasing α, more steps per α)
    smooth_alphas = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    smooth_steps = 30

    # final SLSQP refinement
    slsqp_alphas = [256, 512, 1024, 2048]

    # ------------------------------------------------------------------
    # d) optimisation loop over starts
    # ------------------------------------------------------------------
    for h0 in starts:
        if time.time() > total_deadline:
            break

        h = project_onto_feasible(h0.copy())

        # 1) sub‑gradient descent on the exact max‑overlap
        h = subgradient_descent(h,
                                max_iters=subgrad_iters,
                                init_step=subgrad_init_step,
                                step_decay=subgrad_step_decay,
                                deadline=total_deadline)

        # 2) smooth‑approximation gradient descent (increasing α)
        h = smooth_gradient_descent(h,
                                    alphas=smooth_alphas,
                                    steps_per_alpha=smooth_steps,
                                    deadline=total_deadline)

        # 3) DC‑LP refinement – a handful of linear‑programming updates
        for _ in range(6):
            if time.time() > total_deadline:
                break
            h_new = linearized_lp_refine(h)
            # stop early if the LP makes no noticeable change
            if np.linalg.norm(h_new - h) < 1e-10:
                break
            h = h_new

        # 4) final SLSQP refinement (very large α)
        h = slsqp_refine(h, alphas=slsqp_alphas, deadline=total_deadline)

        # evaluate the exact bound
        val = c5_value(h)
        if val < best_val:
            best_val = val
            best_h = h.copy()

    # ------------------------------------------------------------------
    # e) fallback (should never be needed)
    # ------------------------------------------------------------------
    if best_h is None:
        best_h = np.zeros(n, dtype=float)
        best_h[: n // 2] = 1.0
        best_h = project_onto_feasible(best_h)
        best_val = c5_value(best_h)

    # final safety projection and bound computation
    best_h = project_onto_feasible(best_h)
    final_c5 = c5_value(best_h)

    return best_h.tolist(), final_c5, n