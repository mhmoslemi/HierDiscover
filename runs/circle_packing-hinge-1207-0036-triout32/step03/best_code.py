import numpy as np
from scipy.optimize import minimize, linprog

# ----------------------------------------------------------------------
# Global constants
# ----------------------------------------------------------------------
N = 32                     # number of circles
TARGET_SUM = 2.94          # required total radius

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
# Objective: maximise sum of radii (minimise its negative)
# ----------------------------------------------------------------------
def objective(v):
    """Negative sum of radii – used by SLSQP."""
    return -np.sum(v[2::3])


# ----------------------------------------------------------------------
# Inequality constraints for SLSQP (g(v) >= 0)
# We use squared distances to avoid the sqrt‐singularity.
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
def solve_once(v0, maxiter=6000):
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
# Initial layouts – hexagonal lattice (with a small random jitter)
# ----------------------------------------------------------------------
def generate_hex_initial(step=0.18, radius_guess=0.02, rng=None):
    """
    Hexagonal lattice with a tiny radius, then jitter a little.
    """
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

    # If the lattice yields too few points, pad with random ones
    while points.shape[0] < N:
        extra = rng.uniform(low=radius_guess,
                            high=1.0 - radius_guess,
                            size=(N, 2))
        points = np.vstack([points, extra])

    # Add a small jitter and keep points inside the safe box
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
# Random feasible start (tiny radii)
# ----------------------------------------------------------------------
def random_initial(r_margin=0.07, rng=None):
    """Completely random feasible start (tiny radii)."""
    if rng is None:
        rng = np.random.default_rng()
    while True:
        centers = rng.uniform(low=r_margin,
                              high=1.0 - r_margin,
                              size=(N, 2))
        radii = np.full(N, 0.02)

        dx = centers[:, None, 0] - centers[None, :, 0]
        dy = centers[:, None, 1] - centers[None, :, 1]
        d2 = dx * dx + dy * dy
        np.fill_diagonal(d2, np.inf)
        if np.all(np.sqrt(d2) > 0.05):
            break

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

    # Boundary limits (exact, no safety margin)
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
        return np.zeros(n)
    radii = np.maximum(res.x, 0.0)
    return radii


# ----------------------------------------------------------------------
# Local refinement: try a few random placements for each circle
# ----------------------------------------------------------------------
def local_refine(centers, radii, rng, passes=4, trials_per=12):
    """Attempt to improve the packing by brute‑force local trials."""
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
def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Produce a feasible packing of 32 circles that exceeds the target sum
    of radii (2.94).  The routine uses several SLSQP starts, a long
    stochastic hill‑climb, a deterministic local refinement and a final
    SLSQP polish.
    """
    rng = np.random.default_rng(123456789)

    best_sum = -1.0
    best_centers = None
    best_radii = None

    # --------------------------------------------------------
    # 1) Several SLSQP attempts with diverse starts
    # --------------------------------------------------------
    max_attempts = 80
    for attempt in range(max_attempts):
        # a slightly different lattice spacing each time
        step = 0.155 + 0.025 * rng.random()
        v0 = generate_hex_initial(step=step, radius_guess=0.02, rng=rng)

        centers, _, _, success = solve_once(v0)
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
    # 2) Long stochastic hill‑climbing on the best centre set
    # --------------------------------------------------------
    if best_centers is not None:
        cur_centers = best_centers.copy()
        cur_sum = best_sum
        sigma = 0.05                     # initial step size
        double_prob = 0.18               # probability of moving two circles
        max_iters = 60000                # many iterations to squeeze the last bits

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

            # occasional big reset of a single circle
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
                sigma = min(sigma * 1.001, 0.07)

    # --------------------------------------------------------
    # 3) Deterministic local refinement (few exhaustive trials)
    # --------------------------------------------------------
    if best_centers is not None:
        refined_centers, refined_radii, refined_sum = local_refine(
            best_centers, best_radii, rng, passes=5, trials_per=15
        )
        if refined_sum > best_sum:
            best_sum = refined_sum
            best_centers = refined_centers
            best_radii = refined_radii

    # --------------------------------------------------------
    # 4) Final SLSQP polish (seeded by the best layout)
    # --------------------------------------------------------
    if best_centers is not None:
        v0 = np.empty(3 * N)
        v0[0::3] = best_centers[:, 0]
        v0[1::3] = best_centers[:, 1]
        v0[2::3] = best_radii
        centers2, _, _, success2 = solve_once(v0)
        if success2:
            radii2 = lp_optimize_radii(centers2)
            s2 = float(radii2.sum())
            if s2 > best_sum:
                best_sum = s2
                best_centers = centers2
                best_radii = radii2

    # --------------------------------------------------------
    # 5) Return the final packing
    # --------------------------------------------------------
    return best_centers, best_radii, float(best_sum)