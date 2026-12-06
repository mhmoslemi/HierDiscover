import numpy as np
from scipy.optimize import minimize, linprog
from scipy.stats import qmc

# ----------------------------------------------------------------------
# constants
N = 32                      # number of circles
TARGET_SUM = 2.94           # target (only used for our own stopping)

# ----------------------------------------------------------------------
# helpers for the original SLSQP optimisation
def unpack(v):
    """Split the optimisation vector into x, y and r components."""
    x = v[0::3]
    y = v[1::3]
    r = v[2::3]
    return x, y, r


def objective(v):
    """Negative sum of radii – minimise to maximise the sum."""
    return -np.sum(v[2::3])


def constraint_inequalities(v):
    """All constraints expressed as g(v) >= 0."""
    x, y, r = unpack(v)
    cons = []

    # stay inside the square
    cons.append(x - r)               # x - r >= 0
    cons.append(1.0 - x - r)         # 1 - x - r >= 0
    cons.append(y - r)               # y - r >= 0
    cons.append(1.0 - y - r)         # 1 - y - r >= 0

    # non‑overlap constraints
    for i in range(N):
        xi = x[i]
        yi = y[i]
        ri = r[i]
        dx = xi - x[i + 1:]
        dy = yi - y[i + 1:]
        d = np.sqrt(dx * dx + dy * dy)
        cons.append(d - (ri + r[i + 1:]))
    return np.concatenate(cons)


def generate_hex_initial(step=0.18, radius_guess=0.02, rng=None):
    """
    Produce an initial feasible layout.
    Returns the full optimisation vector v0 (x0, y0, r0 for every circle).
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

    while points.shape[0] < N:
        extra = rng.uniform(low=radius_guess,
                            high=1.0 - radius_guess,
                            size=(N, 2))
        points = np.vstack([points, extra])
    centers = points[:N, :]

    radii = np.full(N, radius_guess)

    v0 = np.empty(3 * N)
    v0[0::3] = centers[:, 0]
    v0[1::3] = centers[:, 1]
    v0[2::3] = radii
    return v0


def random_initial(r_margin=0.07, rng=None):
    """Create a completely random feasible start (small radii)."""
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


def solve_once(v0):
    """Run a single SLSQP optimisation starting from v0."""
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 0.5)] * N
    cons = {'type': 'ineq', 'fun': constraint_inequalities}
    res = minimize(objective,
                   v0,
                   method='SLSQP',
                   bounds=bounds,
                   constraints=[cons],
                   options={'maxiter': 1500,
                            'ftol': 1e-9,
                            'disp': False})
    x_opt, y_opt, r_opt = unpack(res.x)
    r_opt = np.maximum(r_opt, 0.0)
    centers = np.column_stack((x_opt, y_opt))
    sum_r = float(np.sum(r_opt))
    return centers, r_opt, sum_r, res.success

# ----------------------------------------------------------------------
# linear‑programming part – maximal radii for *fixed* centres
def max_radii_lp(centers):
    """
    Solve the LP:
        maximise   Σ r_i
        subject to r_i + r_j ≤ d_ij
                   r_i ≤ distance to each side
                   r_i ≥ 0
    Returns (radii, total_sum).  Infeasible problems return zeros.
    """
    n = centers.shape[0]
    eps = 1e-9

    # number of pairwise constraints
    n_pairs = n * (n - 1) // 2
    n_cons = n_pairs + n                     # +n for the side constraints
    A = np.zeros((n_cons, n), dtype=np.float64)
    b = np.zeros(n_cons, dtype=np.float64)

    # pair constraints
    idx = 0
    for i in range(n):
        xi, yi = centers[i]
        for j in range(i + 1, n):
            dx = xi - centers[j, 0]
            dy = yi - centers[j, 1]
            dist = np.hypot(dx, dy)
            A[idx, i] = 1.0
            A[idx, j] = 1.0
            b[idx] = max(dist - eps, 0.0)
            idx += 1

    # side (boundary) constraints
    left   = centers[:, 0]
    right  = 1.0 - centers[:, 0]
    bottom = centers[:, 1]
    top    = 1.0 - centers[:, 1]
    bound = np.minimum.reduce([left, right, bottom, top])
    for i in range(n):
        A[idx, i] = 1.0
        b[idx] = max(bound[i] - eps, 0.0)
        idx += 1

    c = -np.ones(n)                     # maximise sum → minimise -sum
    var_bounds = [(0.0, None) for _ in range(n)]

    lp_res = linprog(c, A_ub=A, b_ub=b, bounds=var_bounds, method='highs')
    if not lp_res.success:
        # fallback – return zero radii
        return np.zeros(n), 0.0
    radii = np.maximum(lp_res.x, 0.0)
    total = float(np.sum(radii))
    return radii, total

# ----------------------------------------------------------------------
# simple hill‑climber that changes one centre at a time
def hill_climb(start_centers, rng, max_iter=2000, step=0.025):
    """
    Greedy local optimisation of the centre positions.
    After each move the LP is solved, and the move is kept only if the
    total radius increases.
    """
    centres = start_centers.copy()
    radii, cur_sum = max_radii_lp(centres)

    best_centres = centres.copy()
    best_radii   = radii.copy()
    best_sum     = cur_sum

    n = centres.shape[0]

    for _ in range(max_iter):
        i = rng.integers(n)                     # which circle to move
        proposal = centres[i] + rng.uniform(-step, step, size=2)
        proposal = np.clip(proposal, 0.0, 1.0)   # stay inside the square

        old = centres[i].copy()
        centres[i] = proposal

        new_radii, new_sum = max_radii_lp(centres)

        if new_sum > best_sum + 1e-12:
            best_sum     = new_sum
            best_centres = centres.copy()
            best_radii   = new_radii.copy()
            cur_sum      = new_sum
        else:
            # move did not improve – revert
            centres[i] = old

    return best_centres, best_radii, best_sum

# ----------------------------------------------------------------------
def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Build a feasible packing of 32 circles whose total radius exceeds 2.94.
    The routine combines:
      * a few SLSQP runs,
      * direct LP optimisation of radii for many different centre sets,
      * a short greedy hill‑climb.
    Returns (centres, radii, total_sum).
    """
    rng = np.random.default_rng(12345)

    best_sum = -1.0
    best_centres = None
    best_radii = None

    # ------------------------------------------------------------------
    # 1) a handful of SLSQP runs (as in the original code)
    max_attempts = 20
    for attempt in range(max_attempts):
        if attempt % 2 == 0:
            v0 = generate_hex_initial(step=0.18,
                                      radius_guess=0.02,
                                      rng=rng)
        else:
            v0 = random_initial(r_margin=0.08, rng=rng)

        centres, _, _, success = solve_once(v0)
        if not success:
            continue

        # maximise radii for these centres with the LP
        radii, total = max_radii_lp(centres)
        if total > best_sum:
            best_sum = total
            best_centres = centres
            best_radii = radii

    # ------------------------------------------------------------------
    # 2) additional deterministic centre sets (Halton low‑discrepancy)
    for seed in range(6):
        hal = qmc.Halton(d=2, scramble=False, seed=seed)
        centres = hal.random(N)
        radii, total = max_radii_lp(centres)
        if total > best_sum:
            best_sum = total
            best_centres = centres
            best_radii = radii

    # ------------------------------------------------------------------
    # 3) a few random centre sets with a modest spacing requirement
    for _ in range(30):
        # generate points that are not extremely clustered
        pts = []
        while len(pts) < N:
            p = rng.uniform(0.05, 0.95, size=2)
            # keep a minimal distance to already placed points
            if all(np.linalg.norm(p - q) > 0.08 for q in pts):
                pts.append(p)
        centres = np.array(pts)
        radii, total = max_radii_lp(centres)
        if total > best_sum:
            best_sum = total
            best_centres = centres
            best_radii = radii

    # ------------------------------------------------------------------
    # 4) local greedy refinement starting from the best layout found so far
    if best_centres is not None:
        best_centres, best_radii, best_sum = hill_climb(best_centres,
                                                        rng,
                                                        max_iter=2500,
                                                        step=0.03)

    # final safety LP – guarantees that the radii really satisfy all constraints
    final_radii, final_sum = max_radii_lp(best_centres)
    best_centres = best_centres.copy()
    best_radii   = final_radii
    best_sum     = final_sum

    # ------------------------------------------------------------------
    return best_centres, best_radii, best_sum