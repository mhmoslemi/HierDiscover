import numpy as np
import functools
from scipy.optimize import linprog, minimize, Bounds

# ----------------------------------------------------------------------
# 1. Linear programme: maximal radii for a fixed centre set
# ----------------------------------------------------------------------
def _solve_lp_radii(centers: np.ndarray):
    """
    Solve the LP  max Σ r_i  subject to
        r_i >= 0,
        r_i <= distance to the nearest side,
        r_i + r_j <= distance(centers_i, centers_j).
    Returns (radii, sum_radii).
    """
    n = centers.shape[0]

    # maximal possible radius for each centre limited by the four sides
    side_bound = np.minimum.reduce(
        [centers[:, 0],
         1.0 - centers[:, 0],
         centers[:, 1],
         1.0 - centers[:, 1]]
    )
    bounds = [(0.0, b) for b in side_bound]

    # pairwise constraints  r_i + r_j <= d_ij
    pair_rows = []
    pair_rhs = []
    for i in range(n):
        for j in range(i + 1, n):
            row = np.zeros(n)
            row[i] = 1.0
            row[j] = 1.0
            pair_rows.append(row)
            pair_rhs.append(np.linalg.norm(centers[i] - centers[j]))

    if pair_rows:
        A_ub = np.vstack(pair_rows)
        b_ub = np.array(pair_rhs)
    else:  # n == 1
        A_ub = None
        b_ub = None

    # maximise Σ r_i  → minimise -Σ r_i
    c = -np.ones(n)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if not res.success:
        radii = np.zeros(n)
        return radii, 0.0

    radii = np.maximum(res.x, 0.0)          # clip tiny negatives
    return radii, float(radii.sum())

# ----------------------------------------------------------------------
# 2. Greedy far‑point construction (used for many seeds)
# ----------------------------------------------------------------------
def _farthest_point_positions(n: int, seed: int) -> np.ndarray:
    """
    Greedy algorithm: each new point is the candidate that maximises
    the feasible radius it could obtain (distance to nearest existing
    centre divided by two, also limited by the sides).
    """
    rng = np.random.default_rng(seed)
    points = [np.array([0.5, 0.5])]

    while len(points) < n:
        candidates = rng.random((4000, 2))
        min_dist = np.full(candidates.shape[0], np.inf)
        for p in points:
            d = np.linalg.norm(candidates - p, axis=1)
            min_dist = np.minimum(min_dist, d)

        side_dist = np.minimum.reduce(
            [candidates[:, 0],
             1.0 - candidates[:, 0],
             candidates[:, 1],
             1.0 - candidates[:, 1]]
        )
        feasible = np.minimum(side_dist, min_dist / 2.0)
        best_idx = np.argmax(feasible)
        points.append(candidates[best_idx])

    return np.stack(points)

# ----------------------------------------------------------------------
# 3. Non‑linear SLSQP refinement (centres + radii)
# ----------------------------------------------------------------------
def _objective_sum(v: np.ndarray, n: int) -> float:
    """Objective for SLSQP: - Σ r_i (maximise Σ r_i)."""
    return -np.sum(v[2 * n:])

def _ineq_constraints(v: np.ndarray, n: int) -> np.ndarray:
    """All inequality constraints g(v) >= 0."""
    x = v[:n]
    y = v[n:2 * n]
    r = v[2 * n:]

    # side constraints: x - r >= 0, 1 - x - r >= 0, same for y
    side = np.concatenate([x - r,
                           1.0 - x - r,
                           y - r,
                           1.0 - y - r])

    # pairwise non‑overlap: (dx^2+dy^2) - (r_i+r_j)^2 >= 0
    pair = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            pair.append(dx * dx + dy * dy - (r[i] + r[j]) ** 2)

    return np.concatenate([side, np.array(pair)])

def _slsqp_refine(centers: np.ndarray, radii_start: np.ndarray):
    """
    Run a short SLSQP optimisation on (x,y,r) variables,
    starting from a feasible configuration obtained by the LP.
    """
    n = centers.shape[0]
    x0 = np.concatenate([centers[:, 0], centers[:, 1], radii_start])

    bounds = Bounds([0.0] * (2 * n) + [0.0] * n,
                    [1.0] * (2 * n) + [0.5] * n)

    obj = functools.partial(_objective_sum, n=n)
    cons_fun = functools.partial(_ineq_constraints, n=n)
    cons = [{'type': 'ineq', 'fun': cons_fun}]

    # give SLSQP a little more breathing room than the original version
    res = minimize(fun=obj,
                   x0=x0,
                   method='SLSQP',
                   bounds=bounds,
                   constraints=cons,
                   options={'maxiter': 4000,
                            'ftol': 1e-9,
                            'disp': False})

    if not res.success:
        return centers, radii_start, float(radii_start.sum())

    v_opt = res.x
    new_centers = np.column_stack((v_opt[:n], v_opt[n:2 * n]))
    new_radii = np.maximum(v_opt[2 * n:], 0.0)
    return new_centers, new_radii, float(new_radii.sum())

# ----------------------------------------------------------------------
# 4. Additional seed generators
# ----------------------------------------------------------------------
def _hex_lattice_positions(n: int) -> np.ndarray:
    """
    Produce a triangular (hexagonal) lattice inside the unit square.
    The spacing is chosen so that we have at least n points.
    """
    dx = 0.15
    dy = np.sqrt(3) / 2 * dx
    points = []
    row = 0
    y = dy / 2.0
    while y < 1.0:
        offset = 0.0 if row % 2 == 0 else dx / 2.0
        x = offset
        while x < 1.0:
            points.append([x, y])
            x += dx
        row += 1
        y += dy
    pts = np.array(points)
    if pts.shape[0] < n:
        rng = np.random.default_rng(987654)
        extra = rng.random((n - pts.shape[0], 2))
        pts = np.vstack([pts, extra])
    return pts[:n]

def _grid_positions(n: int) -> np.ndarray:
    """
    Simple rectangular grid (squared spacing) truncated to n points.
    """
    m = int(np.ceil(np.sqrt(n)))
    xs = np.linspace(0.0, 1.0, m)
    ys = np.linspace(0.0, 1.0, m)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    return pts[:n]

# ----------------------------------------------------------------------
# 5. Main routine – wide multi‑start + deep stochastic hill‑climb
# ----------------------------------------------------------------------
def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Returns (centers, radii, sum_radii) for 26 circles inside the unit square.
    The algorithm:
      * generate a diversified pool of centre configurations,
      * solve the LP and run an extended SLSQP polish,
      * run a long stochastic hill‑climb with annealing, occasional pair moves
        and a stagnation‑restart, and finally
      * a short local fine‑tuning followed by a final polish.
    """
    N = 26
    best_sum = -1.0
    best_centers = None
    best_radii = None

    rng_global = np.random.default_rng(424242)

    # ------------------------------------------------------------------
    # 1. Build a varied collection of initial centre sets
    # ------------------------------------------------------------------
    seed_sets = []

    # a) far‑point seeds (different RNG seeds)
    for seed in range(10):
        seed_sets.append(_farthest_point_positions(N, seed))

    # b) pure random seeds
    for _ in range(20):
        seed_sets.append(rng_global.random((N, 2)))

    # c) a hexagonal lattice
    seed_sets.append(_hex_lattice_positions(N))

    # d) a simple grid
    seed_sets.append(_grid_positions(N))

    # e) edge‑biased layout (as in the original script)
    for _ in range(6):
        centres = np.empty((N, 2))
        edge_offset = 0.02
        centres[0] = np.array([edge_offset, 0.5])
        centres[1] = np.array([1.0 - edge_offset, 0.5])
        centres[2] = np.array([0.5, edge_offset])
        centres[3] = np.array([0.5, 1.0 - edge_offset])
        centres[4:] = rng_global.random((N - 4, 2))
        seed_sets.append(centres)

    # ------------------------------------------------------------------
    # 2. Evaluate every seed (LP + extended SLSQP polish)
    # ------------------------------------------------------------------
    for centres in seed_sets:
        radii, s = _solve_lp_radii(centres)
        if s > best_sum:
            best_sum = s
            best_centers = centres.copy()
            best_radii = radii.copy()

        centres_ref, radii_ref, s_ref = _slsqp_refine(centres, radii)
        if s_ref > best_sum:
            best_sum = s_ref
            best_centers = centres_ref.copy()
            best_radii = radii_ref.copy()

    # ------------------------------------------------------------------
    # 3. Long stochastic hill‑climb with annealing and pair moves
    # ------------------------------------------------------------------
    rng_hc = np.random.default_rng(7777)

    max_iters = 12000
    no_improve = 0

    for it in range(max_iters):
        # step size schedule: large → medium → small
        if it < 3000:
            step = 0.12
        elif it < 8000:
            step = 0.06
        else:
            step = 0.025

        # with a small probability move two circles simultaneously
        if rng_hc.random() < 0.10:
            i, j = rng_hc.choice(N, size=2, replace=False)
            new_i = np.clip(best_centers[i] + rng_hc.uniform(-step, step, size=2), 0.0, 1.0)
            new_j = np.clip(best_centers[j] + rng_hc.uniform(-step, step, size=2), 0.0, 1.0)
            cand_centers = best_centers.copy()
            cand_centers[i] = new_i
            cand_centers[j] = new_j
        else:
            i = rng_hc.integers(N)
            new_i = np.clip(best_centers[i] + rng_hc.uniform(-step, step, size=2), 0.0, 1.0)
            cand_centers = best_centers.copy()
            cand_centers[i] = new_i

        cand_radii, cand_sum = _solve_lp_radii(cand_centers)

        # deterministic improvement acceptance
        if cand_sum > best_sum + 1e-12:
            best_sum = cand_sum
            best_centers = cand_centers
            best_radii = cand_radii
            # a quick SLSQP polish after every genuine improvement
            best_centers, best_radii, refined = _slsqp_refine(best_centers, best_radii)
            if refined > best_sum + 1e-12:
                best_sum = refined
                best_radii = best_radii
                best_centers = best_centers
            no_improve = 0
            continue

        # simulated‑annealing style acceptance of a worsening move
        temperature = max(0.001, 0.04 * (1.0 - it / max_iters))
        if rng_hc.random() < np.exp((cand_sum - best_sum) / temperature):
            best_sum = cand_sum
            best_centers = cand_centers
            best_radii = cand_radii
            no_improve = 0
        else:
            no_improve += 1

        # if we have been stuck for a while, reshuffle the worst circles
        if no_improve >= 2000:
            low_idx = np.argsort(best_radii)[:max(1, N // 5)]
            best_centers[low_idx] = rng_hc.random((low_idx.size, 2))
            best_radii, best_sum = _solve_lp_radii(best_centers)
            best_centers, best_radii, refined = _slsqp_refine(best_centers, best_radii)
            best_sum = refined
            no_improve = 0

    # ------------------------------------------------------------------
    # 4. Local fine‑tuning (tiny nudges of each circle)
    # ------------------------------------------------------------------
    tiny_step = 0.008
    improved = True
    while improved:
        improved = False
        for i in range(N):
            local_best_sum = best_sum
            local_best_center = best_centers[i].copy()
            for dx, dy in [(tiny_step, 0), (-tiny_step, 0),
                           (0, tiny_step), (0, -tiny_step),
                           (tiny_step, tiny_step), (tiny_step, -tiny_step),
                           (-tiny_step, tiny_step), (-tiny_step, -tiny_step)]:
                cand = np.clip(best_centers[i] + np.array([dx, dy]), 0.0, 1.0)
                cand_centers = best_centers.copy()
                cand_centers[i] = cand
                cand_radii, cand_sum = _solve_lp_radii(cand_centers)
                if cand_sum > local_best_sum + 1e-12:
                    local_best_sum = cand_sum
                    local_best_center = cand

            if local_best_sum > best_sum + 1e-12:
                best_centers[i] = local_best_center
                best_radii, best_sum = _solve_lp_radii(best_centers)
                # short polish to capture any coupled improvement
                best_centers, best_radii, refined = _slsqp_refine(best_centers, best_radii)
                best_sum = refined
                improved = True

    # ------------------------------------------------------------------
    # 5. Final global polish
    # ------------------------------------------------------------------
    best_centers, best_radii, final_sum = _slsqp_refine(best_centers, best_radii)
    if final_sum > best_sum:
        best_sum = final_sum

    # ------------------------------------------------------------------
    # 6. Safety epsilon – keep the validator happy
    # ------------------------------------------------------------------
    eps = 1e-12
    for i in range(N):
        max_allowed = min(best_centers[i, 0],
                          1.0 - best_centers[i, 0],
                          best_centers[i, 1],
                          1.0 - best_centers[i, 1])
        if best_radii[i] > max_allowed:
            best_radii[i] = max(max_allowed - eps, 0.0)

    return best_centers, best_radii, float(best_radii.sum())