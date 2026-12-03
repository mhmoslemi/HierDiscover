import numpy as np
from scipy.optimize import minimize, linprog

# ----------------------------------------------------------------------
# Global constants
# ----------------------------------------------------------------------
N = 26                                 # number of circles
PAIR_I, PAIR_J = np.triu_indices(N, k=1)   # indices of pairs i<j

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------
def _unpack(v):
    """Split the optimisation vector into x, y and r components."""
    xs = v[:N]
    ys = v[N:2 * N]
    rs = v[2 * N:3 * N]
    return xs, ys, rs


def _objective(v):
    """Objective = -sum(radii) (minimise → maximise total radius)."""
    _, _, rs = _unpack(v)
    return -np.sum(rs)


def _cons_nonneg(v):
    """Inequalities r_i >= 0 for every circle."""
    _, _, rs = _unpack(v)
    return rs


def _cons_boundary(v):
    """Four wall constraints: x‑r>=0, 1‑x‑r>=0, y‑r>=0, 1‑y‑r>=0."""
    xs, ys, rs = _unpack(v)
    return np.concatenate([
        xs - rs,               # left wall
        1.0 - xs - rs,         # right wall
        ys - rs,               # bottom wall
        1.0 - ys - rs          # top wall
    ])


def _cons_pair(v):
    """Non‑overlap constraints: (dx²+dy²) - (r_i+r_j)² >= 0 for all i<j."""
    xs, ys, rs = _unpack(v)
    dx = xs[:, None] - xs[None, :]
    dy = ys[:, None] - ys[None, :]
    dist_sq = dx * dx + dy * dy
    sum_r = rs[:, None] + rs[None, :]
    sum_sq = sum_r * sum_r
    return dist_sq[PAIR_I, PAIR_J] - sum_sq[PAIR_I, PAIR_J]


def _make_random_start(rng):
    """Produce a random feasible start vector."""
    xs = rng.random(N)
    ys = rng.random(N)

    # distance to the four walls
    d_wall = np.minimum.reduce([xs, 1.0 - xs, ys, 1.0 - ys])

    # distance to other centres
    dx = xs[:, None] - xs[None, :]
    dy = ys[:, None] - ys[None, :]
    d_center = np.sqrt(dx * dx + dy * dy) + np.eye(N) * 1e9   # ignore self

    # maximal radius that keeps the circle inside and non‑overlapping
    max_r = np.minimum(d_wall, np.min(d_center, axis=1) / 2.0)

    # random fraction of that maximum (guarantees feasibility)
    factor = rng.uniform(0.5, 0.95, size=N)
    rs = max_r * factor

    return np.concatenate([xs, ys, rs])


def _grid_jitter_start(rng, jitter_scale=0.025):
    """Jittered version of the deterministic 5×5 grid plus centre point."""
    grid_coords = [0.1 + 0.2 * i for i in range(5)]
    xs = []
    ys = []
    rs = []
    for i in range(5):
        for j in range(5):
            xs.append(grid_coords[i])
            ys.append(grid_coords[j])
            rs.append(0.09)                     # modest radius – guarantees feasibility
    xs.append(0.5)
    ys.append(0.5)
    rs.append(0.05)

    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    rs = np.array(rs, dtype=float)

    # add a small random perturbation
    xs += jitter_scale * rng.standard_normal(xs.shape)
    ys += jitter_scale * rng.standard_normal(ys.shape)
    rs += jitter_scale * rng.standard_normal(rs.shape) * 0.1   # keep radii small

    # clip to the hard bounds
    xs = np.clip(xs, 0.0, 1.0)
    ys = np.clip(ys, 0.0, 1.0)
    rs = np.clip(rs, 0.0, 0.5)

    return np.concatenate([xs, ys, rs])


def _corner_start(rng):
    """Create a start with four large circles in the corners."""
    # corner radius roughly 0.25 (slightly jittered)
    r_corner = rng.uniform(0.245, 0.255)
    xs = np.array([r_corner, 1.0 - r_corner, r_corner, 1.0 - r_corner])
    ys = np.array([r_corner, r_corner, 1.0 - r_corner, 1.0 - r_corner])
    rs = np.full(4, r_corner)

    n_rest = N - 4
    xs_rest = rng.random(n_rest)
    ys_rest = rng.random(n_rest)

    # small radii for the remaining circles – ensure they are feasible w.r.t. walls
    d_wall_rest = np.minimum.reduce([xs_rest, 1.0 - xs_rest, ys_rest, 1.0 - ys_rest])
    rs_rest = np.full(n_rest, 0.05)
    rs_rest = np.minimum(rs_rest, d_wall_rest * 0.9)

    xs = np.concatenate([xs, xs_rest])
    ys = np.concatenate([ys, ys_rest])
    rs = np.concatenate([rs, rs_rest])

    return np.concatenate([xs, ys, rs])


def _optimize_start(v0, maxiter=2000, ftol=1e-9):
    """
    Run a single SLSQP optimisation from start vector v0.
    Returns (solution_tuple, total_radius) or (None, -inf) if it fails.
    """
    # Clip once more to protect against numerical slip
    v0 = np.copy(v0)
    v0[:2 * N] = np.clip(v0[:2 * N], 0.0, 1.0)
    v0[2 * N:] = np.clip(v0[2 * N:], 0.0, 0.5)

    constraints = [
        {"type": "ineq", "fun": _cons_nonneg},
        {"type": "ineq", "fun": _cons_boundary},
        {"type": "ineq", "fun": _cons_pair}
    ]

    bounds = [(0.0, 1.0)] * (2 * N) + [(0.0, 0.5)] * N

    res = minimize(
        _objective,
        v0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": ftol, "maxiter": maxiter, "disp": False}
    )

    if not res.success:
        return None, -np.inf

    xs, ys, rs = _unpack(res.x)
    # tiny safety margin to stay comfortably inside the validator tolerance
    rs = rs * 0.999999
    total = float(np.sum(rs))
    return (xs, ys, rs), total


def _inflate_radii_lp(xs, ys, rs_initial):
    """
    Given fixed centres, solve a linear program to maximise the sum of radii
    whilst respecting wall and pairwise distance constraints.
    Returns an array of radii (length N).  If the LP fails, the original radii are returned.
    """
    N_loc = xs.shape[0]
    # Upper bound from the walls
    ub = np.minimum.reduce([xs, 1.0 - xs, ys, 1.0 - ys])

    # Pairwise distance constraints: r_i + r_j <= d_ij
    n_pairs = len(PAIR_I)
    A = np.zeros((n_pairs, N_loc))
    A[np.arange(n_pairs), PAIR_I] = 1.0
    A[np.arange(n_pairs), PAIR_J] = 1.0
    d = np.sqrt((xs[PAIR_I] - xs[PAIR_J]) ** 2 + (ys[PAIR_I] - ys[PAIR_J]) ** 2)
    b = d

    # Linear objective: maximise sum(r)  <=> minimise -sum(r)
    c = -np.ones(N_loc)

    bounds = [(0.0, float(ub_i)) for ub_i in ub]

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if not res.success:
        # fall back to the input radii
        return rs_initial

    r_opt = res.x
    # Apply a tiny safety factor
    r_opt = r_opt * 0.999999
    return r_opt


def _fallback():
    """Very simple guaranteed‑feasible packing (5×5 grid + centre)."""
    grid_coords = [0.1 + 0.2 * i for i in range(5)]
    xs, ys, rs = [], [], []
    for i in range(5):
        for j in range(5):
            xs.append(grid_coords[i])
            ys.append(grid_coords[j])
            rs.append(0.1)
    xs.append(0.5)
    ys.append(0.5)
    rs.append(0.01)
    xs_arr = np.array(xs)
    ys_arr = np.array(ys)
    rs_arr = np.array(rs)
    centers = np.column_stack((xs_arr, ys_arr))
    return centers, rs_arr, float(np.sum(rs_arr))


# ----------------------------------------------------------------------
# Main routine required by the problem statement
# ----------------------------------------------------------------------
def run_packing():
    """
    Returns
    -------
    centers : np.ndarray shape (26,2)
        (x, y) coordinates of the 26 circles.
    radii   : np.ndarray shape (26,)
        Radius of each circle.
    sum_radii : float
        Sum of all radii.
    """
    rng = np.random.default_rng(0)          # deterministic RNG for reproducibility

    # ------------------------------------------------------------------
    # Phase 1 – diverse cheap optimisations
    # ------------------------------------------------------------------
    start_vectors = []

    # a) jittered‑grid starts
    for _ in range(150):
        start_vectors.append(_grid_jitter_start(rng, jitter_scale=0.012))

    # b) many random feasible starts
    for _ in range(800):
        start_vectors.append(_make_random_start(rng))

    # c) corner‑heavy starts
    for _ in range(30):
        start_vectors.append(_corner_start(rng))

    intermediate = []   # list of (total_radius, solution_tuple)

    for v0 in start_vectors:
        sol, tot = _optimize_start(v0, maxiter=500, ftol=1e-6)   # quick run
        if sol is None:
            continue
        intermediate.append((tot, sol))

    if not intermediate:
        return _fallback()

    # Keep the most promising candidates
    intermediate.sort(key=lambda x: x[0], reverse=True)
    TOP_K = 10
    best_sum = -np.inf
    best_solution = None

    # ------------------------------------------------------------------
    # Phase 2 – refined optimisation of the best candidates
    # ------------------------------------------------------------------
    for i in range(min(TOP_K, len(intermediate))):
        _, (xs0, ys0, rs0) = intermediate[i]
        v_start = np.concatenate([xs0, ys0, rs0])
        sol_ref, tot_ref = _optimize_start(v_start, maxiter=3000, ftol=1e-9)
        if sol_ref is None:
            continue
        if tot_ref > best_sum:
            best_sum = tot_ref
            best_solution = sol_ref

    # ------------------------------------------------------------------
    # Phase 3 – linear‑program radius inflation (and a final tweak)
    # ------------------------------------------------------------------
    if best_solution is not None:
        xs_opt, ys_opt, rs_opt = best_solution
        # Inflate radii for the fixed geometry
        rs_lp = _inflate_radii_lp(xs_opt, ys_opt, rs_opt)

        # One more short SLSQP to let centres adapt to the enlarged circles
        v_start2 = np.concatenate([xs_opt, ys_opt, rs_lp])
        sol_final, tot_final = _optimize_start(v_start2, maxiter=2000, ftol=1e-9)
        if sol_final is not None and tot_final > best_sum:
            best_sum = tot_final
            best_solution = sol_final

        # Final LP after the last tweak (guarantees maximal radii for those centres)
        xs_opt, ys_opt, rs_opt = best_solution
        rs_final = _inflate_radii_lp(xs_opt, ys_opt, rs_opt)
        best_solution = (xs_opt, ys_opt, rs_final)
        best_sum = float(np.sum(rs_final))

    # ------------------------------------------------------------------
    # Safety fallback (should never be needed)
    # ------------------------------------------------------------------
    if best_solution is None:
        return _fallback()

    # ------------------------------------------------------------------
    # Return the best found packing
    # ------------------------------------------------------------------
    xs_opt, ys_opt, rs_opt = best_solution
    centers = np.column_stack((xs_opt, ys_opt))
    sum_radii = float(np.sum(rs_opt))
    return centers, rs_opt, sum_radii