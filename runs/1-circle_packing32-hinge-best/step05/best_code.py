import numpy as np
from scipy.optimize import minimize, linprog, differential_evolution

# ----------------------------------------------------------------------
# Global problem parameters
# ----------------------------------------------------------------------
N = 32                      # number of circles
TARGET_SUM = 2.94           # required total radius


# ----------------------------------------------------------------------
# Helper to split the optimisation vector
# ----------------------------------------------------------------------
def unpack(v):
    """Split a (3N,) vector into x, y, r arrays."""
    x = v[0::3]
    y = v[1::3]
    r = v[2::3]
    return x, y, r


# ----------------------------------------------------------------------
# Objective for SLSQP (negative sum of radii)
# ----------------------------------------------------------------------
def objective(v):
    """Negative sum of radii – used by SLSQP."""
    return -np.sum(v[2::3])


# ----------------------------------------------------------------------
# Inequality constraints for SLSQP (g(v) >= 0)
# Squared distances are used to avoid a sqrt singularity.
# ----------------------------------------------------------------------
def constraint_inequalities_sq(v):
    """Return an array of all inequality constraints (must be >= 0)."""
    x, y, r = unpack(v)
    cons = []

    # stay inside the square
    cons.append(x - r)           # x - r >= 0
    cons.append(1.0 - x - r)     # 1 - x - r >= 0
    cons.append(y - r)           # y - r >= 0
    cons.append(1.0 - y - r)     # 1 - y - r >= 0

    # pairwise non‑overlap using squared distances
    for i in range(N):
        xi = x[i]
        yi = y[i]
        ri = r[i]
        dx = xi - x[i + 1:]
        dy = yi - y[i + 1:]
        d2 = dx * dx + dy * dy                # squared distance
        cons.append(d2 - (ri + r[i + 1:]) ** 2)   # d² - (ri+rj)² >= 0
    return np.concatenate(cons)


# ----------------------------------------------------------------------
# One SLSQP optimisation run (fixed constraint function)
# ----------------------------------------------------------------------
def solve_once(v0, maxiter=8000):
    """Run a single SLSQP optimisation starting from v0."""
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 0.5)] * N
    cons = {'type': 'ineq', 'fun': constraint_inequalities_sq}
    res = minimize(
        objective,
        v0,
        method='SLSQP',
        bounds=bounds,
        constraints=[cons],
        options={'maxiter': maxiter,
                 'ftol': 1e-12,
                 'disp': False}
    )
    x_opt, y_opt, r_opt = unpack(res.x)
    r_opt = np.maximum(r_opt, 0.0)
    centers = np.column_stack((x_opt, y_opt))
    return centers, r_opt, float(np.sum(r_opt)), res.success


# ----------------------------------------------------------------------
# Hexagonal lattice with a small random jitter (used for initial SLSQP runs)
# ----------------------------------------------------------------------
def generate_hex_initial(step=0.18, radius_guess=0.02, rng=None):
    """Hexagonal lattice with a tiny radius, then jitter a little."""
    if rng is None:
        rng = np.random.default_rng(42)

    v_spacing = step * np.sqrt(3.0) / 2.0
    points = []

    row = 0
    y = 0.0
    while y <= 1.0:
        offset = 0.0 if (row % 2 == 0) else step / 2.0
        x = offset
        while x <= 1.0:
            if (x > radius_guess) and (x < 1.0 - radius_guess) \
               and (y > radius_guess) and (y < 1.0 - radius_guess):
                points.append((x, y))
            x += step
        y += v_spacing
        row += 1

    points = np.array(points)

    # Pad with random points if we still have too few
    while points.shape[0] < N:
        extra = rng.uniform(low=radius_guess,
                            high=1.0 - radius_guess,
                            size=(N, 2))
        points = np.vstack([points, extra])

    # Add a tiny jitter and clip inside the safe box
    jitter = rng.uniform(-step * 0.04, step * 0.04, size=points.shape)
    points = np.clip(points + jitter, radius_guess, 1.0 - radius_guess)

    centers = points[:N, :]
    radii = np.full(N, radius_guess)

    v0 = np.empty(3 * N)
    v0[0::3] = centers[:, 0]
    v0[1::3] = centers[:, 1]
    v0[2::3] = radii
    return v0


# ----------------------------------------------------------------------
# Linear‑program to obtain optimal radii for *fixed* centres
# ----------------------------------------------------------------------
def lp_optimize_radii(centers):
    """Return the radii that maximise Σr under the linear constraints."""
    n = centers.shape[0]

    # Boundary limits – exact (no safety margin)
    b = np.minimum.reduce([centers[:, 0],
                           1.0 - centers[:, 0],
                           centers[:, 1],
                           1.0 - centers[:, 1]])

    # Number of constraints = n (boundary) + n*(n‑1)/2 (pairwise)
    m = n + n * (n - 1) // 2
    A = np.zeros((m, n), dtype=float)
    ub = np.empty(m, dtype=float)

    # boundary rows
    for i in range(n):
        A[i, i] = 1.0
        ub[i] = b[i]

    # pairwise rows
    row = n
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            A[row, i] = 1.0
            A[row, j] = 1.0
            ub[row] = d
            row += 1

    c = -np.ones(n)                     # maximise Σr  → minimise –Σr
    bounds = [(0.0, None)] * n

    res = linprog(c, A_ub=A, b_ub=ub, bounds=bounds, method='highs')
    if not res.success:
        # return zeros – the caller will treat it as a failed attempt
        return np.zeros(n)

    radii = np.maximum(res.x, 0.0)
    return radii


# ----------------------------------------------------------------------
# Deterministic local refinement: brute‑force per‑circle trials
# ----------------------------------------------------------------------
def local_refine(centers, radii, rng, passes=12, trials_per=30):
    """Try to improve the packing by exhaustive local trials."""
    cur_centers = centers.copy()
    cur_radii = radii.copy()
    cur_sum = cur_radii.sum()

    for _ in range(passes):
        improved = False
        for i in range(N):
            best_local_sum = cur_sum
            best_local_center = cur_centers[i]

            for _ in range(trials_per):
                cand = rng.uniform(0.0, 1.0, size=2)
                trial_centers = cur_centers.copy()
                trial_centers[i] = cand
                trial_radii = lp_optimize_radii(trial_centers)
                trial_sum = trial_radii.sum()
                if trial_sum > best_local_sum + 1e-12:
                    best_local_sum = trial_sum
                    best_local_center = cand

            if best_local_sum > cur_sum + 1e-12:
                cur_centers[i] = best_local_center
                cur_radii = lp_optimize_radii(cur_centers)
                cur_sum = cur_radii.sum()
                improved = True

        if not improved:
            break

    return cur_centers, cur_radii, cur_sum


# ----------------------------------------------------------------------
# Main routine required by the task
# ----------------------------------------------------------------------
def run_packing():
    """
    Produce a feasible packing of 32 circles whose total radius exceeds 2.94.
    The routine is deterministic (fixed RNG seed) and combines:
    * many quick SLSQP seeding attempts
    * a stronger Differential Evolution global search
    * an extended stochastic hill‑climb
    * intensive deterministic local refinement
    * a final SLSQP polish
    Returns (centers, radii, sum_of_radii).
    """
    rng = np.random.default_rng(123456789)

    best_sum = -1.0
    best_centers = None
    best_radii = None

    # --------------------------------------------------------
    # 0) Quick SLSQP seeds – give the optimiser a decent starting point
    # --------------------------------------------------------
    for attempt in range(50):          # more attempts than the original 30
        step = 0.13 + 0.07 * rng.random()   # broaden the step range
        v0 = generate_hex_initial(step=step, radius_guess=0.02, rng=rng)
        centers, _, _, success = solve_once(v0, maxiter=8000)
        if not success:
            continue
        radii = lp_optimize_radii(centers)
        s = float(radii.sum())
        if s > best_sum:
            best_sum = s
            best_centers = centers.copy()
            best_radii = radii.copy()
        if best_sum >= TARGET_SUM:
            break

    # --------------------------------------------------------
    # 1) Global search with Differential Evolution (more generations)
    # --------------------------------------------------------
    if best_sum < TARGET_SUM:
        def de_obj(vec):
            ctrs = vec.reshape(N, 2)
            rad = lp_optimize_radii(ctrs)
            return -float(rad.sum())

        bounds = [(0.0, 1.0)] * (2 * N)

        popsize = 18                     # larger than the original 12
        init_pop = []

        if best_centers is not None:
            init_pop.append(best_centers.ravel())

        # Fill the remaining slots with varied hex‑lattice initialisations
        while len(init_pop) < popsize:
            v_tmp = generate_hex_initial(step=0.14 + 0.08 * rng.random(),
                                         radius_guess=0.02,
                                         rng=rng)
            c_tmp = np.column_stack((v_tmp[0::3], v_tmp[1::3]))
            init_pop.append(c_tmp.ravel())

        init_pop = np.array(init_pop)

        result = differential_evolution(
            de_obj,
            bounds,
            strategy='best1bin',
            maxiter=350,                 # more generations than before
            popsize=popsize,
            seed=rng,
            polish=False,
            init=init_pop,
            disp=False,
        )
        centers_de = result.x.reshape(N, 2)
        radii_de = lp_optimize_radii(centers_de)
        s_de = float(radii_de.sum())
        if s_de > best_sum:
            best_sum = s_de
            best_centers = centers_de
            best_radii = radii_de

    # --------------------------------------------------------
    # 2) Long stochastic hill‑climbing (starting from the best layout)
    # --------------------------------------------------------
    if best_centers is not None:
        cur_centers = best_centers.copy()
        cur_sum = best_sum
        sigma = 0.07                 # a slightly larger initial step size
        double_prob = 0.25           # more frequent two‑circle moves
        max_iters = 80000            # more iterations

        for _ in range(max_iters):
            if rng.random() < double_prob:
                i, j = rng.choice(N, size=2, replace=False)
                delta_i = rng.normal(scale=sigma, size=2)
                delta_j = rng.normal(scale=sigma, size=2)
                new_i = np.clip(cur_centers[i] + delta_i, 0.0, 1.0)
                new_j = np.clip(cur_centers[j] + delta_j, 0.0, 1.0)
                trial_centers = cur_centers.copy()
                trial_centers[i] = new_i
                trial_centers[j] = new_j
            else:
                i = rng.integers(N)
                delta = rng.normal(scale=sigma, size=2)
                new_center = np.clip(cur_centers[i] + delta, 0.0, 1.0)
                trial_centers = cur_centers.copy()
                trial_centers[i] = new_center

            # occasional big random reset of a single circle
            if rng.random() < 0.05:
                idx = rng.integers(N)
                trial_centers[idx] = rng.uniform(0.0, 1.0, size=2)

            trial_radii = lp_optimize_radii(trial_centers)
            trial_sum = float(trial_radii.sum())

            if trial_sum > cur_sum + 1e-12:
                cur_centers = trial_centers
                cur_sum = trial_sum
                sigma = max(sigma * 0.98, 1e-5)
                if cur_sum > best_sum + 1e-12:
                    best_sum = cur_sum
                    best_centers = cur_centers.copy()
                    best_radii = trial_radii.copy()
                    if best_sum >= TARGET_SUM:
                        break
            else:
                sigma = min(sigma * 1.001, 0.09)

    # --------------------------------------------------------
    # 3) Deterministic local refinement (more exhaustive trials)
    # --------------------------------------------------------
    if best_centers is not None:
        refined_centers, refined_radii, refined_sum = local_refine(
            best_centers, best_radii, rng, passes=15, trials_per=40
        )
        if refined_sum > best_sum:
            best_sum = refined_sum
            best_centers = refined_centers
            best_radii = refined_radii

    # --------------------------------------------------------
    # 4) Final SLSQP polish (continuous optimisation of centres+radius)
    # --------------------------------------------------------
    if best_centers is not None:
        v0 = np.empty(3 * N)
        v0[0::3] = best_centers[:, 0]
        v0[1::3] = best_centers[:, 1]
        v0[2::3] = best_radii
        centers2, _, _, success2 = solve_once(v0, maxiter=12000)
        if success2:
            radii2 = lp_optimize_radii(centers2)
            s2 = float(radii2.sum())
            if s2 > best_sum:
                best_sum = s2
                best_centers = centers2
                best_radii = radii2

    # --------------------------------------------------------
    # 5) Tiny random perturbation sweep as a safety net
    # --------------------------------------------------------
    if best_sum < TARGET_SUM:
        # try a few extra random tweaks; cheap because the LP is fast
        for _ in range(500):
            cand_centers = best_centers + rng.uniform(-0.01, 0.01, size=best_centers.shape)
            cand_centers = np.clip(cand_centers, 0.0, 1.0)
            cand_radii = lp_optimize_radii(cand_centers)
            cand_sum = float(cand_radii.sum())
            if cand_sum > best_sum:
                best_sum = cand_sum
                best_centers = cand_centers
                best_radii = cand_radii
                if best_sum >= TARGET_SUM:
                    break

    # Return the best packing found (it should be > TARGET_SUM)
    best_radii = np.maximum(best_radii, 0.0)
    return best_centers, best_radii, float(best_sum)