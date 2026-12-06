import time
import math
import numpy as np
from scipy import optimize, interpolate

# ----------------------------------------------------------------------
# 1.  Projection onto the feasible set {0≤h_i≤1, Σh_i = n/2}
# ----------------------------------------------------------------------
def project_onto_feasible(h):
    """
    Water‑filling projection onto the convex box + sum constraint.
    """
    n = h.size
    target = n * 0.5

    # clip first, then fix the sum by moving only the interior coordinates
    h = np.clip(h, 0.0, 1.0)

    for _ in range(12):
        cur_sum = np.sum(h)
        diff = target - cur_sum
        if abs(diff) < 1e-12:
            break
        free = (h > 1e-12) & (h < 1.0 - 1e-12)
        nfree = np.count_nonzero(free)
        if nfree == 0:                     # everything is at a bound
            h += diff / n
        else:
            add = diff / nfree
            h[free] += add
        h = np.clip(h, 0.0, 1.0)

    # tiny correction for any remaining drift
    cur_sum = np.sum(h)
    diff = target - cur_sum
    if abs(diff) > 1e-12:
        for i in range(n):
            if 1e-12 < h[i] < 1.0 - 1e-12:
                h[i] = min(max(h[i] + diff, 0.0), 1.0)
                break
    return h


# ----------------------------------------------------------------------
# 2.  Exact C5 evaluation (the value that the judge uses)
# ----------------------------------------------------------------------
def c5_value(h):
    """
    Exact bound used by the competition framework.
        C5 = Δx * max_ℓ Σ_i h_i (1‑h_{i‑ℓ})
    where Δx = 2 / n.
    """
    n = h.size
    conv = np.correlate(h, 1.0 - h, mode='full')
    return np.max(conv) * (2.0 / n)


# ----------------------------------------------------------------------
# 3.  Smooth objective (used only for a final polishing step)
# ----------------------------------------------------------------------
def smooth_obj_and_grad(h, alpha):
    """
    Smooth approximation of max_ℓ C_ℓ together with its gradient.
    F_α(h) = maxℓ Cℓ + (1/α) log Σℓ exp(α (Cℓ‑maxC))
    """
    n = h.size
    C = np.correlate(h, 1.0 - h, mode='full')
    maxC = np.max(C)

    shifted = C - maxC                     # for stability
    exp_vals = np.exp(alpha * shifted)
    sum_exp = np.sum(exp_vals)
    smooth = maxC + math.log(sum_exp) / alpha

    w = exp_vals / sum_exp                 # soft‑max weights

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
    """Callable wrapper for scipy.optimize – stores the smoothing parameter α."""
    def __init__(self, alpha):
        self.alpha = alpha

    def fun(self, h):
        val, _ = smooth_obj_and_grad(h, self.alpha)
        return val

    def jac(self, h):
        _, g = smooth_obj_and_grad(h, self.alpha)
        return g


# ----------------------------------------------------------------------
# 4.  Parametric family of symmetric step‑functions (flat top + ramps)
# ----------------------------------------------------------------------
def generate_h_from_a(a, n):
    """
    Symmetric shape controlled by a ∈ [0,0.5].
        a = length of zero region at each side,
        w = 1‑2a = length of each ramp,
        L = 2a   = length of the flat top (height 1).
    The construction satisfies ∫h = 1 exactly in the continuous model;
    the discretised version is projected onto the feasible set afterwards.
    """
    a = float(a)
    w = 1.0 - 2.0 * a          # ramp length (may be zero)
    L = 2.0 * a                # flat‑top length
    x = np.linspace(0.0, 2.0, n, endpoint=False)

    h = np.zeros_like(x)

    if w > 1e-12:  # genuine ramps exist
        # rising ramp
        idx_up = (x >= a) & (x < a + w)
        h[idx_up] = (x[idx_up] - a) / w
        # flat top
        idx_flat = (x >= a + w) & (x < a + w + L)
        h[idx_flat] = 1.0
        # falling ramp
        idx_down = (x >= a + w + L) & (x < 2.0 - a)
        h[idx_down] = (2.0 - a - x[idx_down]) / w
        # the remaining part stays zero
    else:          # pure block (w == 0)
        idx_flat = (x >= a) & (x < a + L)
        h[idx_flat] = 1.0

    return h


# ----------------------------------------------------------------------
# 5.  Successive Linear Programming refinement
# ----------------------------------------------------------------------
def refine_with_lp(h0, time_budget):
    """
    Perform a few SLP iterations:
        minimise the linearised max overlap
    The routine stops early if no improvement is obtained or the allocated
    time has elapsed.
    """
    import numpy as np
    from scipy.optimize import linprog

    h = project_onto_feasible(h0.copy())
    n = h.size
    start = time.time()
    max_iter = 12                     # hard limit – typically far fewer are needed

    for it in range(max_iter):
        # time guard
        if time.time() - start > time_budget:
            break

        # current overlaps
        C = np.correlate(h, 1.0 - h, mode='full')
        # build gradient matrix G (rows = lags, columns = coordinates)
        M = 2 * n - 1
        G = np.empty((M, n), dtype=np.float64)
        lag_index = 0
        for lag in range(-n + 1, n):
            if lag >= 0:
                left = np.concatenate((np.zeros(lag), h[:n - lag]))
                right = np.concatenate((h[lag:], np.zeros(lag)))
            else:
                p = -lag
                left = np.concatenate((h[p:], np.zeros(p)))
                right = np.concatenate((np.zeros(p), h[:n - p]))
            G[lag_index, :] = 1.0 - left - right
            lag_index += 1

        # constraints: G d - t ≤ -C
        A_ub = np.hstack((G, -np.ones((M, 1))))
        b_ub = -C

        # equality: Σ d_i = 0
        A_eq = np.hstack((np.ones((1, n)), np.zeros((1, 1))))
        b_eq = np.array([0.0])

        # bounds for d_i and the auxiliary variable t
        bounds = [(-h[i], 1.0 - h[i]) for i in range(n)]
        bounds.append((None, None))               # t is free

        # linear programme (minimise t)
        res = linprog(c=np.concatenate((np.zeros(n), [1.0])),
                      A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds,
                      method='highs',
                      options={'presolve': True})
        if not res.success:
            break

        d = res.x[:n]          # step direction
        # apply the step and re‑project (tiny numerical drift may appear)
        h_new = project_onto_feasible(h + d)

        old_val = c5_value(h)
        new_val = c5_value(h_new)

        if new_val < old_val - 1e-12:
            h = h_new
        else:
            # no improvement → stop
            break

    return h


# ----------------------------------------------------------------------
# 6.  Main entry point
# ----------------------------------------------------------------------
def run(seed=42, budget_s=1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points).
    The algorithm combines a small parametric family, random starts and a
    successive‑linear‑programming polishing phase.
    """
    np.random.seed(seed)
    start_time = time.time()
    max_time = budget_s * 0.94          # a little safety margin

    # --------------------------------------------------------------
    # 6.1  Discretisation size
    # --------------------------------------------------------------
    n = 512                             # good compromise between speed and quality
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 6.2  Build a set of starting points
    # --------------------------------------------------------------
    starts = []

    # a)  Parametric family (21 evenly spaced a‑values)
    for a in np.linspace(0.0, 0.5, 21):
        h = generate_h_from_a(a, n)
        h = np.clip(h, 0.0, 1.0)
        h = project_onto_feasible(h)
        starts.append(h)

    # b)  Previously stored construction, if available
    if 'initial_h_values' in globals():
        old = np.asarray(initial_h_values, dtype=float)
        if old.size != n:
            old_x = np.linspace(0.0, 2.0, old.size, endpoint=False)
            new_x = np.linspace(0.0, 2.0, n, endpoint=False)
            f = interpolate.interp1d(old_x, old, kind='linear',
                                     fill_value='extrapolate')
            old = f(new_x)
        old = np.clip(old, 0.0, 1.0)
        old = project_onto_feasible(old)
        starts.append(old)

    # c)  Some binary vectors (exactly n/2 ones)
    for _ in range(3):
        h = np.zeros(n, dtype=float)
        idx = np.random.choice(n, n // 2, replace=False)
        h[idx] = 1.0
        starts.append(h)

    # d)  Random continuous vectors, projected onto feasibility
    for _ in range(2):
        h = np.random.rand(n)
        h = project_onto_feasible(h)
        starts.append(h)

    best_h = None
    best_val = math.inf

    # --------------------------------------------------------------
    # 6.3  Refine each start with SLP and keep the best one
    # --------------------------------------------------------------
    # we reserve ~80 % of the total budget for this phase
    phase_deadline = start_time + max_time * 0.80
    for h0 in starts:
        if time.time() > phase_deadline:
            break

        # allocate a small slice of time for this particular start
        remaining = phase_deadline - time.time()
        slice_budget = min(2.0, remaining * 0.5)   # at most 2 s per start

        h_refined = refine_with_lp(h0, slice_budget)

        val = c5_value(h_refined)
        if val < best_val:
            best_val = val
            best_h = h_refined.copy()

    # --------------------------------------------------------------
    # 6.4  Final polishing using a very sharp smooth approximation
    # --------------------------------------------------------------
    if best_h is None:
        best_h = np.full(n, 0.5)
        best_val = c5_value(best_h)

    if time.time() < start_time + max_time * 0.95:
        # a short high‑α SLSQP pass – helps to clean tiny numerical artefacts
        cons = ({
            'type': 'eq',
            'fun': lambda h: np.sum(h) - n * 0.5,
            'jac': lambda h: np.ones_like(h)
        },)
        bounds = [(0.0, 1.0)] * n
        obj = SmoothObj(2560.0)          # very sharp (almost exact max)
        res = optimize.minimize(fun=obj.fun,
                                x0=best_h,
                                jac=obj.jac,
                                bounds=bounds,
                                constraints=cons,
                                method='SLSQP',
                                options={'maxiter': 250,
                                         'ftol': 1e-12,
                                         'disp': False})
        best_h = project_onto_feasible(res.x)
        best_val = c5_value(best_h)

    # --------------------------------------------------------------
    # 6.5  Return the result
    # --------------------------------------------------------------
    best_h = project_onto_feasible(best_h)
    final_c5 = c5_value(best_h)

    return best_h.tolist(), final_c5, n