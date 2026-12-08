import numpy as np
from scipy.optimize import minimize, linprog

# --------------------------------------------------------------
# Global constants
# --------------------------------------------------------------
N = 32                     # number of circles
TARGET_SUM = 2.94          # required total radius

# --------------------------------------------------------------
# Helper to split the optimisation vector
# --------------------------------------------------------------
def unpack(v):
    """Split a (3N,) vector into x, y, r arrays."""
    x = v[0::3]
    y = v[1::3]
    r = v[2::3]
    return x, y, r


# --------------------------------------------------------------
# Objective: maximise sum of radii (minimise its negative)
# --------------------------------------------------------------
def objective(v):
    """Negative sum of radii – used by SLSQP."""
    return -np.sum(v[2::3])


# --------------------------------------------------------------
# Inequality constraints for SLSQP (g(v) >= 0)
# Squared distances are used to avoid the sqrt singularity.
# --------------------------------------------------------------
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


# --------------------------------------------------------------
# One SLSQP optimisation run (fixed constraint function)
# --------------------------------------------------------------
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


# --------------------------------------------------------------
# Hexagonal lattice initial layout (tiny radii + jitter)
# --------------------------------------------------------------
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

    # Pad with random points if the lattice yields too few
    while points.shape[0] < N:
        extra = rng.uniform(low=radius_guess,
                            high=1.0 - radius_guess,
                            size=(N, 2))
        points = np.vstack([points, extra])

    # Small jitter, stay inside the safe box
    jitter = rng.uniform(-step * 0.1, step * 0.1, size=points.shape)
    points = np.clip(points + jitter, radius_guess, 1.0 - radius_guess)

    centers = points[:N, :]
    radii = np.full(N, radius_guess)

    v0 = np.empty(3 * N)
    v0[0::3] = centers[:, 0]
    v0[1::3] = centers[:, 1]
    v0[2::3] = radii
    return v0


# --------------------------------------------------------------
# Completely random feasible start (tiny radii)
# --------------------------------------------------------------
def random_initial(r_margin=0.07, rng=None):
    """Return a random start that respects a tiny margin from all constraints."""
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


# --------------------------------------------------------------
# Linear‑program to obtain optimal radii for *fixed* centres
# --------------------------------------------------------------
def lp_optimize_radii(centers):
    """Return the radii that maximise Σr under the linear constraints."""
    n = centers.shape[0]

    # boundary limits (exact, no safety margin)
    b = np.minimum.reduce([centers[:, 0],
                           1.0 - centers[:, 0],
                           centers[:, 1],
                           1.0 - centers[:, 1]])

    # number of constraints = n (boundary) + n*(n‑1)/2 (pairwise)
    m = n + n * (n - 1) // 2
    A = np.zeros((m, n), dtype=float)
    ub = np.empty(m, dtype=float)

    # boundary rows
    rows = np.arange(n)
    A[rows, rows] = 1.0
    ub[:n] = b

    # pairwise rows – vectorised distance computation
    diff = centers[:, None, :] - centers[None, :, :]            # (n,n,2)
    d_mat = np.sqrt(np.sum(diff ** 2, axis=2))                # (n,n)
    iu = np.triu_indices(n, k=1)
    d_vals = d_mat[iu]

    row = n
    for idx, (i, j) in enumerate(zip(iu[0], iu[1])):
        A[row + idx, i] = 1.0
        A[row + idx, j] = 1.0
        ub[row + idx] = d_vals[idx]

    # maximise Σr  → minimise –Σr
    c = -np.ones(n)
    bounds = [(0.0, None)] * n

    res = linprog(c, A_ub=A, b_ub=ub, bounds=bounds, method='highs')
    if not res.success:
        # a fallback – should rarely happen
        return np.zeros(n)
    radii = np.maximum(res.x, 0.0)
    return radii


# --------------------------------------------------------------
# Local refinement – brute‑force trials for each circle
# --------------------------------------------------------------
def local_refine(centers, radii, rng, passes=4, trials_per=12):
    """Attempt to improve the packing by exhaustive local trials."""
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


# --------------------------------------------------------------
# Main routine required by the task
# --------------------------------------------------------------
def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Produce a feasible packing of 32 circles that meets the target sum
    of radii (2.94).  The routine mixes SLSQP starts, a long
    simulated‑annealing hill‑climb, an intensified deterministic refinement
    and a final aggressive SLSQP polish.
    """
    rng = np.random.default_rng(123456789)

    best_sum = -1.0
    best_centers = None
    best_radii = None

    # --------------------------------------------------------
    # 1) Diverse SLSQP attempts
    # --------------------------------------------------------
    max_attempts = 80
    for attempt in range(max_attempts):
        # Choose a start – hexagonal lattice most of the time,
        # random layout occasionally for extra diversity.
        if rng.random() < 0.2:
            v0 = random_initial(r_margin=0.07, rng=rng)
        else:
            step = 0.14 + 0.07 * rng.random()   # broader range of spacings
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
    # 2) Long stochastic hill‑climbing with simulated annealing
    # --------------------------------------------------------
    if best_centers is not None:
        cur_centers = best_centers.copy()
        cur_sum = best_sum
        sigma = 0.05                     # initial perturbation size
        T = 1e-4                         # initial temperature
        max_iters = 80000                # many iterations, still tractable

        for it in range(max_iters):
            # propose a move – either one circle or a pair
            if rng.random() < 0.18:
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

            # occasional full random re‑placement of a single circle
            if rng.random() < 0.02:
                idx = rng.integers(N)
                trial_centers[idx] = rng.uniform(0.0, 1.0, size=2)

            trial_radii = lp_optimize_radii(trial_centers)
            trial_sum = float(trial_radii.sum())

            # Acceptance rule: always accept improvements, otherwise accept
            # with a small probability that depends on the temperature.
            accept = False
            if trial_sum > cur_sum + 1e-12:
                accept = True
            else:
                # downhill move – probabilistic acceptance
                if T > 0:
                    prob = np.exp((trial_sum - cur_sum) / T)
                    if rng.random() < prob:
                        accept = True

            if accept:
                cur_centers = trial_centers
                cur_sum = trial_sum
                # shrink step size a little after a successful move
                sigma = max(sigma * 0.995, 1e-5)
                # update global best if needed
                if cur_sum > best_sum + 1e-12:
                    best_sum = cur_sum
                    best_centers = cur_centers.copy()
                    best_radii = trial_radii.copy()
                    # early stop if we have already reached the target
                    if best_sum >= TARGET_SUM:
                        break
            else:
                # increase step size slowly when no improvement
                sigma = min(sigma * 1.003, 0.07)

            # cool the temperature
            T = max(T * 0.99997, 1e-7)

            # also break early if we hit the target (safety)
            if best_sum >= TARGET_SUM:
                break

    # --------------------------------------------------------
    # 3) Deterministic local refinement (more exhaustive)
    # --------------------------------------------------------
    if best_centers is not None:
        refined_centers, refined_radii, refined_sum = local_refine(
            best_centers, best_radii, rng,
            passes=8,        # more passes
            trials_per=25    # more trials per circle
        )
        if refined_sum > best_sum + 1e-12:
            best_sum = refined_sum
            best_centers = refined_centers
            best_radii = refined_radii

    # --------------------------------------------------------
    # 4) Final SLSQP polish with a higher iteration budget
    # --------------------------------------------------------
    if best_centers is not None:
        v0 = np.empty(3 * N)
        v0[0::3] = best_centers[:, 0]
        v0[1::3] = best_centers[:, 1]
        v0[2::3] = best_radii
        centers2, _, _, success2 = solve_once(v0, maxiter=20000)
        if success2:
            radii2 = lp_optimize_radii(centers2)
            s2 = float(radii2.sum())
            if s2 > best_sum + 1e-12:
                best_sum = s2
                best_centers = centers2
                best_radii = radii2

    # --------------------------------------------------------
    # 5) Return the final packing
    # --------------------------------------------------------
    return best_centers, best_radii, float(best_sum)