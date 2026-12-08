import numpy as np
from scipy.optimize import linprog, minimize, NonlinearConstraint

# ----------------------------------------------------------------------
# Linear programme for a fixed set of centres
# ----------------------------------------------------------------------
def solve_lp(centers):
    """
    Solve the LP that maximises the sum of radii for a fixed set of centres.
    Returns (radii, sum_of_radii).
    """
    n = centers.shape[0]
    rows = []
    b = []

    # boundary constraints: r_i ≤ x_i, 1‑x_i, y_i, 1‑y_i
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        rows.append(e); b.append(centers[i, 0])          # r_i ≤ x_i
        rows.append(e); b.append(1.0 - centers[i, 0])    # r_i ≤ 1‑x_i
        rows.append(e); b.append(centers[i, 1])          # r_i ≤ y_i
        rows.append(e); b.append(1.0 - centers[i, 1])    # r_i ≤ 1‑y_i

    # pairwise non‑overlap constraints: r_i + r_j ≤ distance(i, j)
    for i in range(n):
        for j in range(i + 1, n):
            e = np.zeros(n)
            e[i] = 1.0
            e[j] = 1.0
            d = np.linalg.norm(centers[i] - centers[j])
            rows.append(e)
            b.append(d)

    A_ub = np.vstack(rows)
    b_ub = np.array(b, dtype=float)

    # maximise Σ r_i  → minimise -Σ r_i
    c = -np.ones(n)
    bounds = [(0.0, None)] * n

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if not res.success:
        radii = np.zeros(n, dtype=float)
    else:
        # Numerical eps is removed by clipping to zero
        radii = np.maximum(res.x, 0.0)
    return radii, float(np.sum(radii))


# ----------------------------------------------------------------------
# Fast lower‑bound estimator used for quick decision making
# ----------------------------------------------------------------------
def heuristic_sum(centers):
    """
    Quick lower bound: r_i = min( distance to a side,
                                 0.5 * distance to nearest neighbour ).
    """
    side = np.minimum(np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
                      np.minimum(centers[:, 1], 1.0 - centers[:, 1]))

    diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
    d = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(d, np.inf)
    half_min = np.min(d / 2.0, axis=1)

    radii = np.minimum(side, half_min)
    return float(np.sum(radii))


# ----------------------------------------------------------------------
# Poisson‑disk‑style point generator (simple)
# ----------------------------------------------------------------------
def generate_spread_points(n, min_dist, max_trials=20000):
    pts = []
    trials = 0
    while len(pts) < n and trials < max_trials:
        pt = np.random.rand(2)
        if pts:
            d = np.linalg.norm(np.array(pts) - pt, axis=1)
            if np.min(d) < min_dist:
                trials += 1
                continue
        pts.append(pt)
    while len(pts) < n:
        pts.append(np.random.rand(2))
    return np.array(pts)


# ----------------------------------------------------------------------
# Hexagonal lattice (interior points only)
# ----------------------------------------------------------------------
def hex_lattice(step=0.18):
    margin = step / 2.0
    vy = np.sqrt(3.0) / 2.0 * step
    pts = []
    y = margin
    row = 0
    while y <= 1.0 - margin + 1e-12:
        if row % 2 == 0:
            xs = margin + np.arange(5) * step
        else:
            xs = margin + step / 2.0 + np.arange(5) * step
        xs = xs[(xs >= margin - 1e-12) & (xs <= 1.0 - margin + 1e-12)]
        for x in xs:
            pts.append([x, y])
        y += vy
        row += 1
    return np.array(pts)


# ----------------------------------------------------------------------
# Add extra points while keeping a minimal distance from existing ones
# ----------------------------------------------------------------------
def add_extra_points(base, n_extra, min_dist=0.15, max_trials=20000):
    pts = base.tolist()
    trials = 0
    while len(pts) < base.shape[0] + n_extra and trials < max_trials:
        pt = np.random.rand(2)
        d = np.linalg.norm(np.array(pts) - pt, axis=1)
        if np.min(d) >= min_dist:
            pts.append(pt.tolist())
        else:
            trials += 1
    while len(pts) < base.shape[0] + n_extra:
        pts.append(np.random.rand(2).tolist())
    return np.array(pts)


# ----------------------------------------------------------------------
# Inequality constraint functor required for SLSQP
# ----------------------------------------------------------------------
class InequalityConstraintFunctor:
    """
    Returns an array of constraint violations (must be ≥ 0):
        - distance to each side minus radius
        - (dx²+dy²) - (ri+rj)² for each pair i<j
    """
    def __init__(self, n):
        self.n = n

    def __call__(self, x):
        n = self.n
        centers = x[:2 * n].reshape((n, 2))
        radii = x[2 * n:]

        left   = centers[:, 0] - radii
        right  = 1.0 - centers[:, 0] - radii
        bottom = centers[:, 1] - radii
        top    = 1.0 - centers[:, 1] - radii

        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]   # (n,n,2)
        d2   = np.sum(diff ** 2, axis=2)                             # (n,n)
        rsum = radii[:, np.newaxis] + radii[np.newaxis, :]           # (n,n)
        pair = d2 - rsum ** 2                                        # (n,n)

        iu = np.triu_indices(n, k=1)
        pair_vals = pair[iu]

        return np.concatenate([left, right, bottom, top, pair_vals])


# ----------------------------------------------------------------------
# Deterministic non‑linear refinement of centres (SLSQP)
# ----------------------------------------------------------------------
def refine_solution(centers, radii):
    """
    Jointly optimise centres (radii are fixed during SLSQP) while respecting
    all geometric constraints, then recompute the optimal radii with the LP.
    """
    n = centers.shape[0]
    x0 = np.concatenate([centers.ravel(), radii])

    bounds = [(0.0, 1.0)] * (2 * n) + [(0.0, None)] * n

    nl_con = NonlinearConstraint(InequalityConstraintFunctor(n),
                                 0.0, np.inf)

    def objective(x):
        return -np.sum(x[2 * n:])   # maximise sum of radii

    res = minimize(objective, x0, method='SLSQP',
                   bounds=bounds,
                   constraints=[nl_con],
                   options={'maxiter': 2000,
                            'ftol': 1e-10,
                            'disp': False})
    if not res.success:
        refined_centers = centers
    else:
        refined_centers = res.x[:2 * n].reshape((n, 2))

    final_radii, _ = solve_lp(refined_centers)
    return refined_centers, final_radii


# ----------------------------------------------------------------------
# Stochastic hill‑climb that mainly uses the cheap heuristic,
# but invokes the exact LP when promising.
# ----------------------------------------------------------------------
def hill_climb_heuristic(initial_centers,
                         iterations=300000,
                         step_initial=0.18,
                         temp_initial=0.03,
                         step_decay=0.9999,
                         temp_decay=0.9999,
                         eval_every=2000,
                         lp_delta_threshold=0.005):
    """
    Simulated‑annealing style search.
    Returns best centres, radii and sum found.
    """
    n = initial_centers.shape[0]
    cur_centers = initial_centers.copy()
    cur_heur = heuristic_sum(cur_centers)
    _, cur_lp_sum = solve_lp(cur_centers)

    best_centers = cur_centers.copy()
    best_sum = cur_lp_sum
    best_radii, _ = solve_lp(best_centers)

    cur_step = step_initial
    cur_temp = temp_initial

    for it in range(iterations):
        i = np.random.randint(n)
        new_center = cur_centers[i] + np.random.normal(scale=cur_step, size=2)
        new_center = np.clip(new_center, 0.0, 1.0)

        cand_centers = cur_centers.copy()
        cand_centers[i] = new_center
        cand_heur = heuristic_sum(cand_centers)

        delta_h = cand_heur - cur_heur
        accept = False
        if delta_h > 0:
            accept = True
        else:
            if cur_temp > 0:
                prob = np.exp(delta_h / cur_temp)
                if np.random.rand() < prob:
                    accept = True

        if accept:
            cur_centers = cand_centers
            cur_heur = cand_heur

            if delta_h > lp_delta_threshold:
                _, lp_sum = solve_lp(cur_centers)
                if lp_sum > best_sum:
                    best_sum = lp_sum
                    best_centers = cur_centers.copy()
                    best_radii, _ = solve_lp(best_centers)

        if (it + 1) % eval_every == 0:
            _, lp_sum = solve_lp(cur_centers)
            if lp_sum > best_sum:
                best_sum = lp_sum
                best_centers = cur_centers.copy()
                best_radii, _ = solve_lp(best_centers)

        cur_step = max(cur_step * step_decay, 0.001)
        cur_temp = max(cur_temp * temp_decay, 1e-9)

    # final exact evaluation
    _, final_lp = solve_lp(cur_centers)
    if final_lp > best_sum:
        best_sum = final_lp
        best_centers = cur_centers.copy()
        best_radii, _ = solve_lp(best_centers)

    return best_centers, best_radii, best_sum


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def run_packing():
    """
    Produce a packing of 32 circles inside the unit square.
    Returns centers (32,2), radii (32,), sum_of_radii (float).
    """
    # deterministic randomness
    np.random.seed(0)

    N = 32
    TARGET = 2.94
    TOP_K = 20

    # --------------------------------------------------------------
    # 1) Build a large pool of candidate point sets (seeds)
    # --------------------------------------------------------------
    seeds = []

    # a) Hexagonal lattices with a few step sizes and jitter
    for step in np.arange(0.155, 0.197 + 1e-12, 0.006):
        base = hex_lattice(step=step)
        if base.shape[0] > N:
            idx = np.random.choice(base.shape[0], N, replace=False)
            base = base[idx]
        if base.shape[0] < N:
            base = add_extra_points(base, N - base.shape[0],
                                    min_dist=step * 0.6)

        # plain lattice
        seeds.append(base)

        # two jittered copies
        for jitter_factor in (0.5, 1.0):
            jitter = np.random.normal(scale=step * jitter_factor * 0.09,
                                      size=base.shape)
            jseed = np.clip(base + jitter, 0.0, 1.0)
            if jseed.shape[0] < N:
                jseed = add_extra_points(jseed, N - jseed.shape[0],
                                         min_dist=step * 0.6)
            seeds.append(jseed)

    # b) Poisson‑disk‑like generators with several minimal distances
    for md in [0.12, 0.13, 0.14, 0.15]:
        for _ in range(6):
            seeds.append(generate_spread_points(N, min_dist=md))

    # c) Pure random point sets
    for _ in range(50):
        seeds.append(np.random.rand(N, 2))

    # --------------------------------------------------------------
    # 2) Exact LP evaluation of all seeds, keep the best TOP_K
    # --------------------------------------------------------------
    evaluated = []
    for s in seeds:
        radii, ssum = solve_lp(s)
        evaluated.append((ssum, s, radii))

    evaluated.sort(key=lambda x: x[0], reverse=True)
    top_seeds = evaluated[:TOP_K]

    # --------------------------------------------------------------
    # 3) Deterministic refinement (SLSQP) on the top seeds
    # --------------------------------------------------------------
    best_sum = -1.0
    best_centers = None
    best_radii = None

    for lp_sum, centres0, radii0 in top_seeds:
        refined_c, refined_r = refine_solution(centres0, radii0)
        refined_sum = float(np.sum(refined_r))
        if refined_sum > best_sum:
            best_sum = refined_sum
            best_centers = refined_c
            best_radii = refined_r
        if best_sum >= TARGET:
            break

    # --------------------------------------------------------------
    # 4) Aggressive stochastic hill‑climb from each of the few best starts
    # --------------------------------------------------------------
    if best_sum < TARGET:
        # we will start from the current best and the next 4 good seeds
        extra_starts = [best_centers] + [c for _, c, _ in top_seeds[1:5]]
        for start in extra_starts:
            opt_c, opt_r, opt_sum = hill_climb_heuristic(
                start,
                iterations=350000,
                step_initial=0.20,
                temp_initial=0.04,
                step_decay=0.99995,
                temp_decay=0.99995,
                eval_every=2500,
                lp_delta_threshold=0.004
            )
            # polish with SLSQP once more
            polished_c, polished_r = refine_solution(opt_c, opt_r)
            polished_sum = float(np.sum(polished_r))
            if polished_sum > best_sum:
                best_sum = polished_sum
                best_centers = polished_c
                best_radii = polished_r
            if best_sum >= TARGET:
                break

    # --------------------------------------------------------------
    # 5) Small jitter + re‑refinement fallback (if still shy of target)
    # --------------------------------------------------------------
    attempts = 0
    while best_sum < TARGET and attempts < 6:
        jitter_scale = 0.015 * (attempts + 1)
        jittered_c = np.clip(best_centers + np.random.normal(scale=jitter_scale,
                                                             size=best_centers.shape),
                             0.0, 1.0)
        # recompute radii for jittered configuration
        jittered_r, _ = solve_lp(jittered_c)
        refined_c, refined_r = refine_solution(jittered_c, jittered_r)
        refined_sum = float(np.sum(refined_r))
        if refined_sum > best_sum:
            best_sum = refined_sum
            best_centers = refined_c
            best_radii = refined_r
        attempts += 1

    # --------------------------------------------------------------
    # 6) Final safety: enforce non‑negative radii and recompute sum
    # --------------------------------------------------------------
    final_radii = np.maximum(best_radii, 0.0)
    final_sum = float(np.sum(final_radii))

    # Return the result
    return best_centers, final_radii, final_sum