import time
import math
import numpy as np
from scipy import optimize
from scipy.interpolate import interp1d

# ----------------------------------------------------------------------
# Helper functions (top level – no closures or lambdas)
# ----------------------------------------------------------------------


def project_onto_feasible(h):
    """
    Exact projection onto
        { 0 ≤ h_i ≤ 1 ,  Σ h_i = n/2 }.
    """
    n = h.size
    target = n * 0.5
    h = np.clip(h, 0.0, 1.0)

    for _ in range(12):
        cur = np.sum(h)
        diff = target - cur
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

    cur = np.sum(h)
    diff = target - cur
    if abs(diff) > 1e-12:
        for i in range(n):
            if 1e-12 < h[i] < 1.0 - 1e-12:
                h[i] = min(max(h[i] + diff, 0.0), 1.0)
                break
    return h


def c5_value(h):
    """
    Exact discrete C_5 for a step function.
    """
    n = h.size
    conv = np.correlate(h, 1.0 - h, mode='full')
    return np.max(conv) * (2.0 / n)


# ----------------------------------------------------------------------
# Linearisation – data for a given iterate
# ----------------------------------------------------------------------


def linearisation_data(h):
    """
    Returns
        coeffs  – shape (2n‑1, n) where each row contains the linear
                  coefficients of C_k(h) for a fixed shift k,
        consts  – shape (2n‑1,) – the constant term of the same shift.
    The linearised expression reads
        coeffs[k] · h + consts[k]  =  C_k(h)  (exact when h is the point
        about which we linearised).
    """
    n = h.size
    m = 2 * n - 1
    coeffs = np.empty((m, n), dtype=float)
    consts = np.empty(m, dtype=float)

    idx = 0
    for lag in range(-n + 1, n):
        c = np.ones(n, dtype=float)

        if lag >= 0:
            # term –h_i · h_{i‑lag}
            if lag < n:
                c[lag:] -= h[: n - lag]
                c[: n - lag] -= h[lag:]
            const = np.dot(h[lag:], h[: n - lag])
        else:
            p = -lag
            c[: n - p] -= h[p:]
            c[p:] -= h[: n - p]
            const = np.dot(h[: n - p], h[p:])

        coeffs[idx] = c
        consts[idx] = const
        idx += 1

    return coeffs, consts


# ----------------------------------------------------------------------
# LP solver (HiGHS via scipy.optimize.linprog)
# ----------------------------------------------------------------------


def solve_lp(coeffs, consts, sum_target):
    """
    Solve
        minimise   t
        s.t.       coeffs[k]·h + consts[k] ≤ t   (for every shift k)
                   Σ h_i = sum_target
                   0 ≤ h_i ≤ 1 ,   t ≥ 0 .
    Returns (h, t).
    """
    n = coeffs.shape[1]
    m = coeffs.shape[0]

    # objective: minimise t
    c = np.concatenate([np.zeros(n), np.ones(1)])

    # variable bounds: 0 ≤ h_i ≤ 1 , 0 ≤ t (no upper bound)
    bounds = [(0.0, 1.0)] * n + [(0.0, None)]

    # equality Σ h_i = sum_target
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([sum_target])

    # coeffs·h - t ≤ -const    ⇒   [coeffs , -1]·[h,t] ≤ -const
    A_ub = np.hstack([coeffs, -np.ones((m, 1))])
    b_ub = -consts

    result = optimize.linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError("LP failed: " + result.message)

    h_new = result.x[:n]
    t_new = result.x[-1]
    return h_new, t_new


# ----------------------------------------------------------------------
# Majorisation–minimisation iteration
# ----------------------------------------------------------------------


def linearised_minimise(start_h, max_iter=30, max_seconds=1e9):
    """
    Starting from `start_h` (feasible) perform a sequence of LP solves
    based on the linearisation of the bilinear terms.
    Returns the best point found and its exact C_5 value.
    """
    n = start_h.size
    target_sum = n * 0.5
    h = project_onto_feasible(start_h.copy())

    best_h = h.copy()
    best_val = c5_value(best_h)

    start_time = time.time()
    for it in range(max_iter):
        # time‑budget check
        if time.time() - start_time > max_seconds:
            break

        coeffs, consts = linearisation_data(h)

        try:
            h_new, _ = solve_lp(coeffs, consts, target_sum)
        except RuntimeError:
            break

        h_new = np.clip(h_new, 0.0, 1.0)
        h_new = project_onto_feasible(h_new)

        val = c5_value(h_new)

        if val + 1e-12 < best_val:
            best_val = val
            best_h = h_new.copy()

        # accept the new point only if it really improves the true objective
        if val < best_val - 1e-9:
            h = h_new
        else:
            # try a tiny random perturbation to escape a plateau
            noise = np.random.randn(n) * 0.02
            h_candidate = project_onto_feasible(h + noise)
            cand_val = c5_value(h_candidate)
            if cand_val < val:
                h = h_candidate
                if cand_val < best_val - 1e-12:
                    best_val = cand_val
                    best_h = h_candidate.copy()
            else:
                break   # no progress – stop

    return best_h, best_val


# ----------------------------------------------------------------------
# Small random‑swap local search (polishing)
# ----------------------------------------------------------------------


def random_swap_refine(h, max_steps=2000, max_seconds=5.0):
    """
    Simple coordinate‑swap hill‑climbing:
        pick two indices i,j and move a tiny amount of mass from one to the other.
    Keeps the sum exactly constant.
    """
    n = h.size
    best_h = h.copy()
    best_val = c5_value(best_h)

    start = time.time()
    for _ in range(max_steps):
        if time.time() - start > max_seconds:
            break

        i, j = np.random.choice(n, 2, replace=False)
        hi, hj = best_h[i], best_h[j]

        # amount that can be transferred without leaving the box [0,1]
        delta_max = min(1.0 - hi, hj)      # i up, j down
        delta_min = -min(hi, 1.0 - hj)     # i down, j up
        if delta_max < delta_min:
            continue
        delta = np.random.uniform(delta_min, delta_max)

        new_h = best_h.copy()
        new_h[i] = hi + delta
        new_h[j] = hj - delta

        val = c5_value(new_h)
        if val + 1e-12 < best_val:
            best_val = val
            best_h = new_h

    return best_h, best_val


# ----------------------------------------------------------------------
# Final smoothing pass (identical to the previous solution)
# ----------------------------------------------------------------------


def smooth_obj_and_grad(h, alpha, lam=0.0):
    n = h.size
    C = np.correlate(h, 1.0 - h, mode="full")
    maxC = np.max(C)
    shifted = C - maxC
    exp_vals = np.exp(alpha * shifted)
    sum_exp = np.sum(exp_vals)
    smooth = maxC + np.log(sum_exp) / alpha
    w = exp_vals / sum_exp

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

    if lam != 0.0:
        diff = np.sum(h) - n * 0.5
        smooth += lam * diff * diff
        grad += 2.0 * lam * diff
    return smooth, grad


class SmoothObj:
    """Callable required by scipy.optimize; stores α (and λ)."""
    def __init__(self, alpha, lam=0.0):
        self.alpha = alpha
        self.lam = lam

    def fun(self, h):
        val, _ = smooth_obj_and_grad(h, self.alpha, self.lam)
        return val

    def jac(self, h):
        _, g = smooth_obj_and_grad(h, self.alpha, self.lam)
        return g


# ----------------------------------------------------------------------
# Main entry point required by the judging system
# ----------------------------------------------------------------------


def run(seed=42, budget_s=1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points)
    """
    np.random.seed(seed)
    start_total = time.time()

    # --------------------------------------------------------------
    # 1. Discretisation size – a modest 400 points gives enough flexibility
    # --------------------------------------------------------------
    n = 400
    if n % 2:
        n += 1                     # must be even for the sum constraint

    # --------------------------------------------------------------
    # 2. Collection of starting points
    # --------------------------------------------------------------
    starts = []

    # a) random binary vector (exactly n/2 ones)
    def random_binary():
        h = np.zeros(n, dtype=float)
        ones = np.random.choice(n, n // 2, replace=False)
        h[ones] = 1.0
        return h

    starts.append(random_binary())                # binary 1
    starts.append(random_binary())                # binary 2

    # b) random continuous, projected to feasibility
    h_rand = np.random.rand(n)
    starts.append(project_onto_feasible(h_rand))

    # c) constant 0.5 (already satisfies the sum constraint)
    starts.append(np.full(n, 0.5))

    # d) up‑sampled previous best construction, if provided
    if "initial_h_values" in globals():
        init = np.asarray(initial_h_values, dtype=float)
        if init.size != n:
            old_x = np.linspace(0.0, 2.0, init.size, endpoint=False)
            new_x = np.linspace(0.0, 2.0, n, endpoint=False)
            f = interp1d(old_x, init, kind="linear", fill_value="extrapolate")
            init = f(new_x)
        init = np.clip(init, 0.0, 1.0)
        init = project_onto_feasible(init)
        starts.append(init)

    # keep track of the best construction seen so far
    best_h = None
    best_val = math.inf

    # --------------------------------------------------------------
    # 3. Main optimisation loop (majorisation–minimisation + polishing)
    # --------------------------------------------------------------
    for h0 in starts:
        # stop if the overall time budget is almost exhausted
        if time.time() - start_total > budget_s * 0.96:
            break

        # ------- majorisation–minimisation (LP based) -----------------
        remaining = budget_s - (time.time() - start_total)
        # give each start at most ~10 seconds for the LP phase
        max_seconds_lp = min(10.0, remaining * 0.5)

        h_mid, val_mid = linearised_minimise(
            h0, max_iter=30, max_seconds=max_seconds_lp
        )

        # ------- random‑swap polishing --------------------------------
        h_mid, val_mid = random_swap_refine(
            h_mid, max_steps=3000, max_seconds=5.0
        )

        # ------- final SLSQP refinement (smooth‑max) ------------------
        # a short continuation on the smoothing parameter improves the
        # quality of the fractional solution
        h_cur = project_onto_feasible(h_mid.copy())
        alphas = [80, 160, 320, 640, 1280]
        cons = {"type": "eq", "fun": lambda x: np.sum(x) - n / 2}
        bounds = [(0.0, 1.0)] * n
        for alpha in alphas:
            if time.time() - start_total > budget_s * 0.96:
                break
            obj = SmoothObj(alpha, lam=0.0)
            res = optimize.minimize(
                fun=obj.fun,
                x0=h_cur,
                jac=obj.jac,
                method="SLSQP",
                bounds=bounds,
                constraints=[cons],
                options={"maxiter": 2000, "ftol": 1e-12, "disp": False},
            )
            h_cur = np.clip(res.x, 0.0, 1.0)
            h_cur = project_onto_feasible(h_cur)

        final_val = c5_value(h_cur)

        if final_val < best_val:
            best_val = final_val
            best_h = h_cur.copy()

    # --------------------------------------------------------------
    # 4. Final safety check
    # --------------------------------------------------------------
    if best_h is None:                     # fallback (should never happen)
        best_h = project_onto_feasible(random_binary())
        best_val = c5_value(best_h)

    best_h = project_onto_feasible(best_h)
    final_c5 = c5_value(best_h)

    return best_h.tolist(), float(final_c5), n