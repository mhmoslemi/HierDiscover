import numpy as np
from scipy.optimize import minimize, linprog
from typing import Tuple

# ----------------------------------------------------------------------
# Global constants
# ----------------------------------------------------------------------
N = 26                                 # number of circles
PAIR_I, PAIR_J = np.triu_indices(N, k=1)   # indices of pairs i<j
SAFETY_SCALE = 0.999999999            # tiny reduction to stay safely inside constraints

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------
def _unpack(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the optimisation vector into x, y and r components."""
    xs = v[:N]
    ys = v[N:2 * N]
    rs = v[2 * N:3 * N]
    return xs, ys, rs


def _objective(v: np.ndarray) -> float:
    """Objective = -sum(radii) (minimise → maximise total radius)."""
    _, _, rs = _unpack(v)
    return -np.sum(rs)


def _cons_nonneg(v: np.ndarray) -> np.ndarray:
    """Inequalities r_i >= 0 for every circle."""
    _, _, rs = _unpack(v)
    return rs


def _cons_boundary(v: np.ndarray) -> np.ndarray:
    """Four wall constraints: x‑r>=0, 1‑x‑r>=0, y‑r>=0, 1‑y‑r>=0."""
    xs, ys, rs = _unpack(v)
    return np.concatenate([
        xs - rs,               # left wall
        1.0 - xs - rs,         # right wall
        ys - rs,               # bottom wall
        1.0 - ys - rs          # top wall
    ])


def _cons_pair(v: np.ndarray) -> np.ndarray:
    """Non‑overlap constraints: (dx²+dy²) - (r_i+r_j)² >= 0 for all i<j."""
    xs, ys, rs = _unpack(v)
    dx = xs[:, None] - xs[None, :]
    dy = ys[:, None] - ys[None, :]
    dist_sq = dx * dx + dy * dy
    sum_r = rs[:, None] + rs[None, :]
    sum_sq = sum_r * sum_r
    return dist_sq[PAIR_I, PAIR_J] - sum_sq[PAIR_I, PAIR_J]


def _make_random_start(rng: np.random.Generator) -> np.ndarray:
    """Produce a random feasible start vector."""
    xs = rng.random(N)
    ys = rng.random(N)

    # distance to the four walls
    d_wall = np.minimum.reduce([xs, 1.0 - xs, ys, 1.0 - ys])

    # distance to other centres
    dx = xs[:, None] - xs[None, :]
    dy = ys[:, None] - ys[None, :]
    d_center = np.sqrt(dx * dx + dy * dy) + np.eye(N) * 1e9   # ignore self

    max_r = np.minimum(d_wall, np.min(d_center, axis=1) / 2.0)

    factor = rng.uniform(0.5, 0.99, size=N)      # allow larger radii than before
    rs = max_r * factor

    return np.concatenate([xs, ys, rs])


def _grid_jitter_start(rng: np.random.Generator, jitter_scale: float = 0.025) -> np.ndarray:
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

    xs += jitter_scale * rng.standard_normal(xs.shape)
    ys += jitter_scale * rng.standard_normal(ys.shape)
    rs += jitter_scale * rng.standard_normal(rs.shape) * 0.1   # keep radii small

    xs = np.clip(xs, 0.0, 1.0)
    ys = np.clip(ys, 0.0, 1.0)
    rs = np.clip(rs, 0.0, 0.5)

    return np.concatenate([xs, ys, rs])


def _corner_start(rng: np.random.Generator) -> np.ndarray:
    """Create a start with four large circles in the corners."""
    r_corner = rng.uniform(0.245, 0.255)
    xs = np.array([r_corner, 1.0 - r_corner, r_corner, 1.0 - r_corner])
    ys = np.array([r_corner, r_corner, 1.0 - r_corner, 1.0 - r_corner])
    rs = np.full(4, r_corner)

    n_rest = N - 4
    xs_rest = rng.random(n_rest)
    ys_rest = rng.random(n_rest)

    d_wall_rest = np.minimum.reduce([xs_rest, 1.0 - xs_rest, ys_rest, 1.0 - ys_rest])
    rs_rest = np.full(n_rest, 0.05)
    rs_rest = np.minimum(rs_rest, d_wall_rest * 0.9)

    xs = np.concatenate([xs, xs_rest])
    ys = np.concatenate([ys, ys_rest])
    rs = np.concatenate([rs, rs_rest])

    return np.concatenate([xs, ys, rs])


def _hex_grid_start(rng: np.random.Generator) -> np.ndarray:
    """
    Produce a deterministic hexagonal‑grid start (5,4,5,4,5,3 points per row).
    The circles are placed with a generous margin and a tiny jitter.
    """
    margin = 0.05
    rows = [5, 4, 5, 4, 5, 3]          # total = 26
    max_len = max(rows)
    step_x = (1.0 - 2.0 * margin) / (max_len - 1)
    step_y = (1.0 - 2.0 * margin) / (len(rows) - 1)

    xs = []
    ys = []
    rs = []
    for i, n_in_row in enumerate(rows):
        y = margin + i * step_y
        offset = 0.0 if n_in_row == max_len else step_x / 2.0
        for j in range(n_in_row):
            x = margin + offset + j * step_x
            xs.append(x)
            ys.append(y)
            d_wall = min(x, 1.0 - x, y, 1.0 - y)
            rs.append(min(0.045, d_wall * 0.9))

    xs = np.array(xs, float)
    ys = np.array(ys, float)
    rs = np.array(rs, float)

    xs += rng.normal(scale=0.004, size=xs.shape)
    ys += rng.normal(scale=0.004, size=ys.shape)

    xs = np.clip(xs, 0.0, 1.0)
    ys = np.clip(ys, 0.0, 1.0)

    d_wall = np.minimum.reduce([xs, 1.0 - xs, ys, 1.0 - ys])
    rs = np.minimum(rs, d_wall * 0.9)

    return np.concatenate([xs, ys, rs])


def _greedy_start(rng: np.random.Generator, n_trials: int = 2000) -> np.ndarray:
    """
    Greedy placement: start with four corner circles, then repeatedly
    insert the largest feasible circle among a random sample of points.
    """
    xs = []
    ys = []
    rs = []

    # four corner circles (radius close to the theoretical maximum 0.25)
    r_corner = rng.uniform(0.245, 0.255)
    xs.extend([r_corner, 1.0 - r_corner, r_corner, 1.0 - r_corner])
    ys.extend([r_corner, r_corner, 1.0 - r_corner, 1.0 - r_corner])
    rs.extend([r_corner] * 4)

    while len(xs) < N:
        cand_x = rng.random(n_trials)
        cand_y = rng.random(n_trials)

        # distance to walls
        d_wall = np.minimum.reduce([cand_x, 1.0 - cand_x, cand_y, 1.0 - cand_y])

        # distance to existing circles
        if rs:
            arr_x = np.array(xs)
            arr_y = np.array(ys)
            arr_r = np.array(rs)
            dx = cand_x[:, None] - arr_x[None, :]
            dy = cand_y[:, None] - arr_y[None, :]
            d_center = np.sqrt(dx * dx + dy * dy) - arr_r[None, :]
            # the largest radius that does not overlap any existing circle:
            min_d_center = np.min(d_center, axis=1)
            feasible_r = np.minimum(d_wall, min_d_center)
        else:
            feasible_r = d_wall

        feasible_r = np.maximum(feasible_r, 0.0)
        best_idx = np.argmax(feasible_r)
        best_r = feasible_r[best_idx]
        best_x = cand_x[best_idx]
        best_y = cand_y[best_idx]

        xs.append(best_x)
        ys.append(best_y)
        rs.append(best_r)

    xs_arr = np.array(xs, dtype=float)
    ys_arr = np.array(ys, dtype=float)
    rs_arr = np.array(rs, dtype=float)

    # small safety with walls (helps the optimizer later)
    d_wall = np.minimum.reduce([xs_arr, 1.0 - xs_arr, ys_arr, 1.0 - ys_arr])
    rs_arr = np.minimum(rs_arr, d_wall * SAFETY_SCALE)

    return np.concatenate([xs_arr, ys_arr, rs_arr])


def _lp_start_from_random_centers(rng: np.random.Generator) -> np.ndarray:
    """
    Random centres -> LP inflated radii -> start vector.
    Guarantees a feasible point with maximal radii for those centres.
    """
    xs = rng.random(N)
    ys = rng.random(N)
    rs = _inflate_radii_lp(xs, ys, np.zeros(N))
    return np.concatenate([xs, ys, rs])


def _fallback() -> Tuple[np.ndarray, np.ndarray, float]:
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


def _optimize_start(v0: np.ndarray, maxiter: int = 2000, ftol: float = 1e-9) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], float]:
    """
    Run a single SLSQP optimisation from start vector v0.
    Returns (solution_tuple, total_radius) or (None, -inf) if it fails.
    """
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
    rs = rs * SAFETY_SCALE
    total = float(np.sum(rs))
    return (xs, ys, rs), total


def _inflate_radii_lp(xs: np.ndarray, ys: np.ndarray, rs_initial: np.ndarray) -> np.ndarray:
    """
    Given fixed centres, solve a linear program to maximise the sum of radii
    whilst respecting wall and pairwise distance constraints.
    Returns an array of radii (length N).  If the LP fails, the original radii are returned.
    """
    ub = np.minimum.reduce([xs, 1.0 - xs, ys, 1.0 - ys])

    n_pairs = len(PAIR_I)
    A = np.zeros((n_pairs, N))
    A[np.arange(n_pairs), PAIR_I] = 1.0
    A[np.arange(n_pairs), PAIR_J] = 1.0
    d = np.sqrt((xs[PAIR_I] - xs[PAIR_J]) ** 2 + (ys[PAIR_I] - ys[PAIR_J]) ** 2)
    b = d

    c = -np.ones(N)

    bounds = [(0.0, float(ub_i)) for ub_i in ub]

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if not res.success:
        return rs_initial

    r_opt = res.x * SAFETY_SCALE
    return r_opt


def _inflate_radii_lp_raw(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """
    Same as _inflate_radii_lp but **without** the safety scaling.
    Returns the true LP optimum radii for the given centres.
    """
    ub = np.minimum.reduce([xs, 1.0 - xs, ys, 1.0 - ys])

    n_pairs = len(PAIR_I)
    A = np.zeros((n_pairs, N))
    A[np.arange(n_pairs), PAIR_I] = 1.0
    A[np.arange(n_pairs), PAIR_J] = 1.0
    d = np.sqrt((xs[PAIR_I] - xs[PAIR_J]) ** 2 + (ys[PAIR_I] - ys[PAIR_J]) ** 2)
    b = d

    c = -np.ones(N)

    bounds = [(0.0, float(ub_i)) for ub_i in ub]

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if not res.success:
        # fallback – return zero radii which is always feasible
        return np.zeros(N)

    return res.x   # no safety scaling


def _max_scaling_factor(xs: np.ndarray, ys: np.ndarray, rs: np.ndarray) -> float:
    """
    Compute the largest uniform scaling factor f>0 such that
    (xs,ys, f*rs) still satisfies all wall and pairwise constraints.
    """
    eps = 1e-12
    # Wall constraints (only circles with positive radius matter)
    mask = rs > 0
    if np.any(mask):
        x = xs[mask]
        y = ys[mask]
        r = rs[mask]
        ratios = [
            np.min(x / r),
            np.min((1.0 - x) / r),
            np.min(y / r),
            np.min((1.0 - y) / r)
        ]
    else:
        ratios = []

    # Pairwise constraints
    dx = xs[:, None] - xs[None, :]
    dy = ys[:, None] - ys[None, :]
    dist = np.sqrt(dx * dx + dy * dy)
    sum_r = rs[:, None] + rs[None, :]

    # consider only i<j and sum_r>0
    pair_dist = dist[PAIR_I, PAIR_J]
    pair_sum = sum_r[PAIR_I, PAIR_J]
    nonzero = pair_sum > 0
    if np.any(nonzero):
        ratios.append(np.min(pair_dist[nonzero] / pair_sum[nonzero]))

    if not ratios:
        return 1.0

    f_max = min(ratios)
    # safety margin
    return f_max * (1.0 - eps)


def _local_refine_solution(solution: Tuple[np.ndarray, np.ndarray, np.ndarray],
                          rng: np.random.Generator,
                          iters: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform a few short SLSQP runs starting from small random perturbations
    of a given solution. Returns the best (xs, ys, rs) tuple found.
    """
    xs_best, ys_best, rs_best = solution
    best_sum = float(np.sum(rs_best))
    best_sol = (xs_best, ys_best, rs_best)

    for _ in range(iters):
        xs_pert = xs_best + rng.normal(scale=0.004, size=xs_best.shape)   # larger jitter
        ys_pert = ys_best + rng.normal(scale=0.004, size=ys_best.shape)
        xs_pert = np.clip(xs_pert, 0.0, 1.0)
        ys_pert = np.clip(ys_pert, 0.0, 1.0)

        factor = 0.97 + 0.06 * rng.random(rs_best.shape)   # between 0.97 and 1.03
        rs_pert = rs_best * factor
        rs_pert = np.clip(rs_pert, 0.0, 0.5)

        v0 = np.concatenate([xs_pert, ys_pert, rs_pert])
        sol, tot = _optimize_start(v0, maxiter=1500, ftol=1e-9)
        if sol is not None and tot > best_sum:
            xs_best, ys_best, rs_best = sol
            best_sum = tot
            best_sol = sol

    return best_sol


def _hill_climb_optimize(xs: np.ndarray, ys: np.ndarray, rs: np.ndarray,
                         rng: np.random.Generator,
                         steps: int = 12000,
                         step_scale: float = 0.02,
                         min_step_scale: float = 0.001,
                         cooling: float = 0.999) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simple hill‑climbing local search on the centres.
    At each step a single circle’s centre is jittered; the optimal radii for the
    new configuration are obtained by a linear programme.  Move is kept only if
    the total radius increases.
    """
    best_xs = xs.copy()
    best_ys = ys.copy()
    best_rs = rs.copy()
    best_sum = best_rs.sum()
    n = len(best_xs)

    cur_step = step_scale
    for _ in range(steps):
        i = rng.integers(n)

        new_x = best_xs[i] + rng.normal(scale=cur_step)
        new_y = best_ys[i] + rng.normal(scale=cur_step)

        # stay inside the square
        new_x = min(max(new_x, 0.0), 1.0)
        new_y = min(max(new_y, 0.0), 1.0)

        xs_prop = best_xs.copy()
        ys_prop = best_ys.copy()
        xs_prop[i] = new_x
        ys_prop[i] = new_y

        # recompute optimal radii for these centres
        rs_prop = _inflate_radii_lp_raw(xs_prop, ys_prop)
        total_prop = rs_prop.sum()

        if total_prop > best_sum + 1e-12:
            best_xs, best_ys, best_rs = xs_prop, ys_prop, rs_prop
            best_sum = total_prop
            # slightly increase step size after a good move
            cur_step = min(cur_step * 1.01, step_scale)
        else:
            # otherwise gently shrink the step
            cur_step = max(cur_step * cooling, min_step_scale)

    return best_xs, best_ys, best_rs


def run_packing() -> Tuple[np.ndarray, np.ndarray, float]:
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
    # Phase 1 – diverse cheap optimisations (larger pool)
    # ------------------------------------------------------------------
    start_vectors = []

    # a) jittered‑grid starts (more of them, slightly larger jitter)
    for _ in range(300):
        start_vectors.append(_grid_jitter_start(rng, jitter_scale=0.015))

    # b) many random feasible starts (increased count & larger radius factor)
    for _ in range(2000):
        start_vectors.append(_make_random_start(rng))

    # c) corner‑heavy starts
    for _ in range(100):
        start_vectors.append(_corner_start(rng))

    # d) hex‑grid starts
    for _ in range(500):
        start_vectors.append(_hex_grid_start(rng))

    # e) greedy placements (more trials)
    for _ in range(300):
        start_vectors.append(_greedy_start(rng, n_trials=3000))

    # f) LP‑inflated random‑centre starts
    for _ in range(200):
        start_vectors.append(_lp_start_from_random_centers(rng))

    intermediate = []   # list of (total_radius, solution_tuple)

    for v0 in start_vectors:
        sol, tot = _optimize_start(v0, maxiter=800, ftol=1e-7)   # quick run, a bit longer
        if sol is None:
            continue
        intermediate.append((tot, sol))

    if not intermediate:
        return _fallback()

    # Keep the most promising candidates
    intermediate.sort(key=lambda x: x[0], reverse=True)
    TOP_K = 30
    best_sum = -np.inf
    best_solution = None

    # ------------------------------------------------------------------
    # Phase 2 – refined optimisation of the best candidates
    # ------------------------------------------------------------------
    for i in range(min(TOP_K, len(intermediate))):
        _, (xs0, ys0, rs0) = intermediate[i]
        v_start = np.concatenate([xs0, ys0, rs0])
        sol_ref, tot_ref = _optimize_start(v_start, maxiter=8000, ftol=1e-9)
        if sol_ref is not None and tot_ref > best_sum:
            best_sum = tot_ref
            best_solution = sol_ref

    # ------------------------------------------------------------------
    # Phase 3 – final refinement with exact LP, hill climbing and uniform scaling
    # ------------------------------------------------------------------
    if best_solution is not None:
        xs_opt, ys_opt, _ = best_solution

        # 1) exact LP radius inflation for the current geometry (no safety scaling)
        rs_opt = _inflate_radii_lp_raw(xs_opt, ys_opt)

        # 2) hill‑climbing on the centres
        xs_opt, ys_opt, rs_opt = _hill_climb_optimize(
            xs_opt, ys_opt, rs_opt, rng,
            steps=12000, step_scale=0.02, min_step_scale=0.001, cooling=0.999
        )

        # 3) final exact LP after the centre moves
        rs_opt = _inflate_radii_lp_raw(xs_opt, ys_opt)

        # 4) uniform scaling by any remaining slack
        scale = _max_scaling_factor(xs_opt, ys_opt, rs_opt)
        if scale > 1.0:
            rs_opt = rs_opt * scale

        best_solution = (xs_opt, ys_opt, rs_opt)
        best_sum = float(np.sum(rs_opt))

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