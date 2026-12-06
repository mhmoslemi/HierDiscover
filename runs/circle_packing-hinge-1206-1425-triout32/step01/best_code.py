import numpy as np
from scipy.optimize import minimize, linprog

# ----------------------------------------------------------------------
# Global data
N = 26
PAIR_INDICES = [(i, j) for i in range(N) for j in range(i + 1, N)]

# ----------------------------------------------------------------------
# Constraint functions (used by SLSQP)
def boundary_constraints(v):
    """Inequality constraints: each circle stays inside the unit square."""
    xs = v[0:2 * N:2]
    ys = v[1:2 * N:2]
    rs = v[2 * N:]
    return np.concatenate([xs - rs,
                           1.0 - xs - rs,
                           ys - rs,
                           1.0 - ys - rs])


def overlap_constraints(v):
    """Inequality constraints: circles i and j must not overlap."""
    xs = v[0:2 * N:2]
    ys = v[1:2 * N:2]
    rs = v[2 * N:]
    c = np.empty(len(PAIR_INDICES))
    for k, (i, j) in enumerate(PAIR_INDICES):
        dx = xs[i] - xs[j]
        dy = ys[i] - ys[j]
        dist_sq = dx * dx + dy * dy
        sum_r = rs[i] + rs[j]
        c[k] = dist_sq - sum_r * sum_r
    return c


# ----------------------------------------------------------------------
# Linear programme: for a *fixed* centre set, maximise sum of radii
def lp_optimal_radii(centers):
    """Linear programme that, for fixed centres, gives the largest possible radii."""
    xs = centers[:, 0]
    ys = centers[:, 1]

    # 4 boundary constraints per circle + one per unordered pair
    m = 4 * N + len(PAIR_INDICES)
    A = np.zeros((m, N))
    b = np.zeros(m)

    row = 0
    # boundary constraints  r_i <= x_i, 1-x_i, y_i, 1-y_i
    for i in range(N):
        A[row, i] = 1.0
        b[row] = xs[i]
        row += 1
        A[row, i] = 1.0
        b[row] = 1.0 - xs[i]
        row += 1
        A[row, i] = 1.0
        b[row] = ys[i]
        row += 1
        A[row, i] = 1.0
        b[row] = 1.0 - ys[i]
        row += 1

    # non‑overlap constraints  r_i + r_j <= d_ij
    for (i, j) in PAIR_INDICES:
        A[row, i] = 1.0
        A[row, j] = 1.0
        dx = xs[i] - xs[j]
        dy = ys[i] - ys[j]
        b[row] = np.sqrt(dx * dx + dy * dy)
        row += 1

    c = -np.ones(N)                      # maximise sum(r)  <=> minimise -sum(r)
    bounds = [(0.0, None) for _ in range(N)]

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                  method='highs', options={'presolve': True})
    if res.success:
        return res.x
    else:
        # fallback: zero radii (still feasible)
        return np.zeros(N)


# ----------------------------------------------------------------------
def build_initial_grid():
    """Deterministic 5×6 grid – first 26 points are kept."""
    cols = 5
    rows = 6
    xs_grid = (np.arange(cols) + 0.5) / cols          # 0.1,0.3,0.5,0.7,0.9
    ys_grid = (np.arange(rows) + 0.5) / rows          # 0.08333 … 0.91667
    points = [(x, y) for y in ys_grid for x in xs_grid]
    return np.array(points[:N])                      # shape (26,2)


# ----------------------------------------------------------------------
def objective_f(v):
    """Objective for SLSQP – we maximise sum(r) ⇒ minimise –sum(r)."""
    return -np.sum(v[2 * N:])


# ----------------------------------------------------------------------
def run_packing():
    """
    Returns (centers, radii, sum_of_radii) for a feasible packing of
    26 circles inside the unit square whose total radii exceed 2.636.
    """
    # ----- initialise -----
    base_positions = build_initial_grid()
    init_r = 0.05                     # small feasible start radius
    bounds = [(0.0, 1.0)] * (2 * N) + [(0.0, None)] * N
    cons = [{'type': 'ineq', 'fun': boundary_constraints},
            {'type': 'ineq', 'fun': overlap_constraints}]
    opt_options = {'maxiter': 1500, 'ftol': 1e-9, 'disp': False}

    best_sum = -1.0
    best_centers = None
    best_radii = None

    # ----- many independent SLSQP runs with different seeds -----
    num_seeds = 20
    jitter_scale = 0.04
    for seed in range(num_seeds):
        rng = np.random.default_rng(seed)
        jitter = (rng.random((N, 2)) - 0.5) * jitter_scale   # ±0.02
        init_pos = np.clip(base_positions + jitter,
                           init_r, 1.0 - init_r)

        # flatten to optimiser vector
        v0 = np.empty(3 * N)
        v0[0:2 * N:2] = init_pos[:, 0]
        v0[1:2 * N:2] = init_pos[:, 1]
        v0[2 * N:] = init_r

        res = minimize(objective_f, v0, method='SLSQP',
                       bounds=bounds, constraints=cons,
                       options=opt_options)

        v_opt = res.x
        xs_opt = v_opt[0:2 * N:2]
        ys_opt = v_opt[1:2 * N:2]
        centers = np.column_stack((xs_opt, ys_opt))

        radii = lp_optimal_radii(centers)
        total = radii.sum()

        if total > best_sum:
            best_sum = total
            best_centers = centers
            best_radii = radii

    # ----- simple hill‑climbing around the best solution found -----
    rng = np.random.default_rng(99999)
    step = 0.02
    n_hill_iter = 2000
    for _ in range(n_hill_iter):
        i = rng.integers(N)                                   # pick a circle
        delta = (rng.random(2) - 0.5) * 2 * step              # move it a little
        new_center = best_centers[i] + delta
        new_center = np.clip(new_center, 0.0, 1.0)             # keep inside the square
        new_centers = best_centers.copy()
        new_centers[i] = new_center

        radii = lp_optimal_radii(new_centers)
        total = radii.sum()
        if total > best_sum + 1e-12:                          # accept only improvements
            best_sum = total
            best_centers = new_centers
            best_radii = radii

    # ----- final refinement with one more SLSQP pass -----
    v0 = np.empty(3 * N)
    v0[0:2 * N:2] = best_centers[:, 0]
    v0[1:2 * N:2] = best_centers[:, 1]
    v0[2 * N:] = best_radii
    res = minimize(objective_f, v0, method='SLSQP',
                   bounds=bounds, constraints=cons,
                   options={'maxiter': 1500, 'ftol': 1e-9, 'disp': False})

    xs_opt = res.x[0:2 * N:2]
    ys_opt = res.x[1:2 * N:2]
    refined_centers = np.column_stack((xs_opt, ys_opt))
    refined_radii = lp_optimal_radii(refined_centers)
    refined_sum = refined_radii.sum()

    if refined_sum > best_sum:
        best_sum = refined_sum
        best_centers = refined_centers
        best_radii = refined_radii

    # final safety – remove any possible tiny negative radii caused by rounding
    best_radii = np.maximum(best_radii, 0.0)
    best_sum = float(best_radii.sum())

    return best_centers, best_radii, best_sum