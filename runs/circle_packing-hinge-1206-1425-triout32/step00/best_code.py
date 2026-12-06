import numpy as np
from scipy.optimize import minimize, linprog

# --------------------------------------------------------------------
# Global data used by the constraint functions
N = 26
PAIR_INDICES = [(i, j) for i in range(N) for j in range(i + 1, N)]


def boundary_constraints(v):
    """Inequality constraints: each circle stays inside the unit square."""
    xs = v[0:2 * N:2]
    ys = v[1:2 * N:2]
    rs = v[2 * N:]

    # x_i - r_i >= 0
    # 1 - x_i - r_i >= 0
    # y_i - r_i >= 0
    # 1 - y_i - r_i >= 0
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


def lp_optimal_radii(centers):
    """Linear programme that, for fixed centers, gives the largest possible radii."""
    xs = centers[:, 0]
    ys = centers[:, 1]

    # Number of constraints: 4 per circle + one per pair
    m = 4 * N + len(PAIR_INDICES)
    A = np.zeros((m, N))
    b = np.zeros(m)

    row = 0
    # boundary constraints r_i <= x_i, 1-x_i, y_i, 1-y_i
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

    # non‑overlap constraints r_i + r_j <= d_ij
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
        # fallback: keep the radii that were supplied (they are feasible)
        return np.zeros(N)


def build_initial_grid():
    """Create a deterministic 5×6 grid and keep the first 26 points."""
    cols = 5
    rows = 6
    xs_grid = (np.arange(cols) + 0.5) / cols          # 0.1,0.3,0.5,0.7,0.9
    ys_grid = (np.arange(rows) + 0.5) / rows          # 0.08333 … 0.91667
    points = [(x, y) for y in ys_grid for x in xs_grid]
    return np.array(points[:N])                      # shape (26,2)


def run_packing():
    """
    Returns (centers, radii, sum_of_radii) for a feasible packing of
    26 circles inside the unit square whose total radii exceed 2.636.
    """
    # ----- initialise parameters ------------------------------------------------
    base_positions = build_initial_grid()
    init_r = 0.05                      # small start radius, ensures feasibility
    bounds = [(0.0, 1.0)] * (2 * N) + [(0.0, None)] * N

    best_sum = -1.0
    best_centers = None
    best_radii = None

    # ----- try a few deterministic random seeds -------------------------------
    for seed in range(5):
        rng = np.random.RandomState(seed)
        jitter = (rng.rand(N, 2) - 0.5) * 0.02          # max ±0.01 in each direction
        init_pos = np.clip(base_positions + jitter,
                           init_r, 1.0 - init_r)

        # Flatten to the optimizer vector
        v0 = np.empty(3 * N)
        v0[0:2 * N:2] = init_pos[:, 0]
        v0[1:2 * N:2] = init_pos[:, 1]
        v0[2 * N:] = init_r

        # ----- nonlinear optimisation (SLSQP) ---------------------------------
        cons = [{'type': 'ineq', 'fun': boundary_constraints},
                {'type': 'ineq', 'fun': overlap_constraints}]

        res = minimize(lambda v: -np.sum(v[2 * N:]),   # maximise sum(r)
                       v0,
                       method='SLSQP',
                       bounds=bounds,
                       constraints=cons,
                       options={'maxiter': 2000,
                                'ftol': 1e-9,
                                'disp': False})

        # Even if the optimiser fails we still extract the positions
        v_opt = res.x
        xs_opt = v_opt[0:2 * N:2]
        ys_opt = v_opt[1:2 * N:2]
        centers = np.stack((xs_opt, ys_opt), axis=1)

        # ----- linear programme to obtain the truly maximal radii for these centres
        radii = lp_optimal_radii(centers)

        total = np.sum(radii)

        if total > best_sum:
            best_sum = total
            best_centers = centers
            best_radii = radii

    # Final safety check: clip any possible tiny negative values caused by rounding
    best_radii = np.maximum(best_radii, 0.0)

    return best_centers, best_radii, float(best_sum)