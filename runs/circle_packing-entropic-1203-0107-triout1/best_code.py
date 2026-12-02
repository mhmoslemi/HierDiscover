import numpy as np
from scipy.optimize import minimize, Bounds, linprog

# --------------------------------------------------------------
# Global constants
# --------------------------------------------------------------
N = 26                     # number of circles
DIM = 3 * N                # variables: (x, y, r) for each circle

# --------------------------------------------------------------
# Helper utilities
# --------------------------------------------------------------
def unpack_vars(v: np.ndarray):
    """Split the flat variable vector into three arrays (x, y, r)."""
    v = v.reshape(N, 3)
    return v[:, 0], v[:, 1], v[:, 2]

def boundary_constraints(v: np.ndarray):
    """Four linear inequality constraints per circle to stay inside the unit square."""
    x, y, r = unpack_vars(v)
    c1 = x - r            # left side  :  x - r ≥ 0
    c2 = 1.0 - x - r      # right side : 1 - x - r ≥ 0
    c3 = y - r            # bottom     :  y - r ≥ 0
    c4 = 1.0 - y - r      # top        : 1 - y - r ≥ 0
    return np.concatenate([c1, c2, c3, c4])

def pairwise_constraints(v: np.ndarray):
    """Non‑overlap constraints (x_i‑x_j)²+(y_i‑y_j)²-(r_i+r_j)² ≥ 0."""
    x, y, r = unpack_vars(v)
    out = np.empty(N * (N - 1) // 2, dtype=np.float64)
    idx = 0
    for i in range(N - 1):
        xi, yi, ri = x[i], y[i], r[i]
        dx = xi - x[i + 1 :]
        dy = yi - y[i + 1 :]
        dr = ri + r[i + 1 :]
        out[idx: idx + N - i - 1] = dx * dx + dy * dy - dr * dr
        idx += N - i - 1
    return out

def objective(v: np.ndarray) -> float:
    """Negative sum of radii – the quantity we minimise."""
    _, _, r = unpack_vars(v)
    return -np.sum(r)

def make_initial_guess(jitter: float = 0.01, radius: float = 0.08) -> np.ndarray:
    """
    Produce a feasible start for the SLSQP routine.
    25 circles on a 5×5 grid (spacing 0.20) + 1 circle near the centre.
    """
    rng = np.random.default_rng()
    v = np.empty(DIM, dtype=np.float64)

    idx = 0
    for j in range(5):
        for i in range(5):
            if idx >= N - 1:
                break
            x = 0.1 + 0.2 * i
            y = 0.1 + 0.2 * j
            x += rng.uniform(-jitter, jitter)
            y += rng.uniform(-jitter, jitter)
            x = np.clip(x, radius, 1.0 - radius)
            y = np.clip(y, radius, 1.0 - radius)
            v[3 * idx] = x
            v[3 * idx + 1] = y
            v[3 * idx + 2] = radius
            idx += 1

    # centre circle
    centre_idx = N - 1
    v[3 * centre_idx] = 0.5 + rng.uniform(-jitter, jitter)
    v[3 * centre_idx + 1] = 0.5 + rng.uniform(-jitter, jitter)
    v[3 * centre_idx + 2] = radius
    v[3 * centre_idx] = np.clip(v[3 * centre_idx], radius, 1.0 - radius)
    v[3 * centre_idx + 1] = np.clip(v[3 * centre_idx + 1], radius, 1.0 - radius)

    return v

# --------------------------------------------------------------
# Linear programme – optimal radii for a *fixed* set of centres
# --------------------------------------------------------------
def optimal_radii_from_centres(centres: np.ndarray):
    """Solve the LP: maximise sum r_i  subject to linear boundary / pairwise constraints."""
    # pairwise distances between centres
    diff = centres[:, None, :] - centres[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))

    n_constraints = 4 * N + N * (N - 1) // 2
    A = np.zeros((n_constraints, N), dtype=np.float64)
    b = np.zeros(n_constraints, dtype=np.float64)

    idx = 0
    # boundary constraints
    for i in range(N):
        # r_i ≤ x_i
        A[idx, i] = 1.0
        b[idx] = centres[i, 0]
        idx += 1
        # r_i ≤ 1‑x_i
        A[idx, i] = 1.0
        b[idx] = 1.0 - centres[i, 0]
        idx += 1
        # r_i ≤ y_i
        A[idx, i] = 1.0
        b[idx] = centres[i, 1]
        idx += 1
        # r_i ≤ 1‑y_i
        A[idx, i] = 1.0
        b[idx] = 1.0 - centres[i, 1]
        idx += 1

    # pairwise constraints r_i + r_j ≤ dist_ij
    for i in range(N):
        for j in range(i + 1, N):
            A[idx, i] = 1.0
            A[idx, j] = 1.0
            b[idx] = dists[i, j]
            idx += 1

    # maximise sum r_i  → minimise -sum r_i
    c = -np.ones(N, dtype=np.float64)
    bounds = [(0.0, 0.5) for _ in range(N)]

    # use HiGHS (fast, robust)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if not res.success:
        # fall back to interior‑point if HiGHS fails
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds)
    if not res.success:
        # should never happen – return zeros
        return np.zeros(N, dtype=np.float64), 0.0
    radii = res.x
    total = float(np.sum(radii))
    return radii, total

# --------------------------------------------------------------
# SLSQP multi‑start – gives a good initial arrangement of centres
# --------------------------------------------------------------
def slsqp_initial_centres(trials: int = 30, maxiter: int = 3000):
    """Run several SLSQP attempts and keep the best feasible centre set."""
    lower = np.zeros(DIM, dtype=np.float64)
    upper = np.ones(DIM, dtype=np.float64)
    upper[2::3] = 0.5                 # radii ≤ 0.5
    var_bounds = Bounds(lower, upper)

    cons = [
        {"type": "ineq", "fun": boundary_constraints},
        {"type": "ineq", "fun": pairwise_constraints},
    ]

    best_sum = -np.inf
    best_centres = None

    for t in range(trials):
        # a slightly larger starting radius helps SLSQP to explore more space
        init = make_initial_guess(jitter=0.012 * (t + 1), radius=0.09)

        res = minimize(
            fun=objective,
            x0=init,
            method="SLSQP",
            bounds=var_bounds,
            constraints=cons,
            options={"maxiter": maxiter, "ftol": 1e-9, "disp": False},
        )
        x_opt, y_opt, r_opt = unpack_vars(res.x)

        # strict feasibility test (identical to the validator but tighter)
        if np.any(r_opt < -1e-12):
            continue
        if np.any(x_opt - r_opt < -1e-12) or np.any(x_opt + r_opt > 1.0 + 1e-12):
            continue
        if np.any(y_opt - r_opt < -1e-12) or np.any(y_opt + r_opt > 1.0 + 1e-12):
            continue
        dx = x_opt[:, None] - x_opt[None, :]
        dy = y_opt[:, None] - y_opt[None, :]
        dist_sq = dx * dx + dy * dy
        rad_sum = r_opt[:, None] + r_opt[None, :]
        mask = np.triu(np.ones_like(dist_sq, dtype=bool), k=1)
        if np.any(dist_sq[mask] < (rad_sum[mask] - 1e-12) ** 2):
            continue

        centres = np.column_stack((x_opt, y_opt))
        _, total = optimal_radii_from_centres(centres)

        if total > best_sum:
            best_sum = total
            best_centres = centres.copy()

    # deterministic fallback (never used unless all SLSQP runs fail)
    if best_centres is None:
        centres = np.empty((N, 2), dtype=np.float64)
        idx = 0
        for j in range(5):
            for i in range(5):
                if idx >= N - 1:
                    break
                centres[idx, 0] = 0.1 + 0.2 * i
                centres[idx, 1] = 0.1 + 0.2 * j
                idx += 1
        centres[N - 1] = np.array([0.5, 0.5])
        best_centres = centres
        best_sum = float(np.sum(optimal_radii_from_centres(best_centres)[0]))

    return best_centres, best_sum

# --------------------------------------------------------------
# Greedy local search – stronger version
# --------------------------------------------------------------
def hill_climb(initial_centres: np.ndarray, iterations: int = 20000):
    """
    Hill‑climbing with occasional large perturbations.
    Returns the best centre set, its radii and the associated sum of radii.
    """
    rng = np.random.default_rng()
    best_centres = initial_centres.copy()
    best_radii, best_sum = optimal_radii_from_centres(best_centres)

    step = 0.12          # initial maximal displacement
    decay = 0.9995       # slowly shrink the step
    prob_two = 0.15      # probability of attempting a simultaneous two‑circle move

    for it in range(iterations):
        # ----- single‑circle move -----
        i = rng.integers(N)
        delta = rng.uniform(-step, step, size=2)
        new_c = best_centres[i] + delta
        new_c = np.clip(new_c, 0.0, 1.0)
        cand = best_centres.copy()
        cand[i] = new_c

        cand_radii, cand_sum = optimal_radii_from_centres(cand)
        if cand_sum > best_sum + 1e-12:
            best_centres = cand
            best_radii = cand_radii
            best_sum = cand_sum

        # ----- two‑circle move -----
        if rng.random() < prob_two:
            j = rng.integers(N)
            if j != i:
                delta2 = rng.uniform(-step, step, size=2)
                new_c2 = best_centres[j] + delta2
                new_c2 = np.clip(new_c2, 0.0, 1.0)
                cand2 = best_centres.copy()
                cand2[i] = new_c
                cand2[j] = new_c2
                cand2_radii, cand2_sum = optimal_radii_from_centres(cand2)
                if cand2_sum > best_sum + 1e-12:
                    best_centres = cand2
                    best_radii = cand2_radii
                    best_sum = cand2_sum

        # ----- occasional larger perturbation of a few circles -----
        if (it + 1) % 2500 == 0:
            k = rng.integers(1, 4)                     # move 1‑3 circles
            idxs = rng.choice(N, size=k, replace=False)
            cand = best_centres.copy()
            cand[idxs] = rng.uniform(0.0, 1.0, size=(k, 2))
            cand_radii, cand_sum = optimal_radii_from_centres(cand)
            if cand_sum > best_sum + 1e-12:
                best_centres = cand
                best_radii = cand_radii
                best_sum = cand_sum

        # step size schedule
        step *= decay
        if step < 5e-5:
            step = 0.12

    return best_centres, best_radii, best_sum

# --------------------------------------------------------------
# Main entry point required by the task
# --------------------------------------------------------------
def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute a packing of 26 circles inside the unit square that
    maximises the sum of the radii.
    Returns (centres, radii, sum_of_radii).
    """
    # 1. Obtain a good set of centres via an enhanced SLSQP phase
    slsqp_centres, _ = slsqp_initial_centres(trials=30, maxiter=3000)

    # 2. Refine the centre set with the stronger hill‑climber
    best_centres, best_radii, best_sum = hill_climb(slsqp_centres, iterations=20000)

    # 3. Additional random restarts – cheap but increase robustness
    for extra in range(6):
        jitter = 0.03 + 0.01 * extra
        v = make_initial_guess(jitter=jitter, radius=0.08)
        x0, y0, _ = unpack_vars(v)
        random_start = np.column_stack((x0, y0))
        rc, rr, rs = hill_climb(random_start, iterations=10000)
        if rs > best_sum:
            best_centres, best_radii, best_sum = rc, rr, rs

    # 4. A brief pure‑random sampling phase (sometimes uncovers a better basin)
    rng = np.random.default_rng()
    for _ in range(800):
        cand_centres = rng.random((N, 2))
        cand_radii, cand_sum = optimal_radii_from_centres(cand_centres)
        if cand_sum > best_sum:
            # polish this random candidate
            rc, rr, rs = hill_climb(cand_centres, iterations=5000)
            if rs > best_sum:
                best_centres, best_radii, best_sum = rc, rr, rs

    # 5. Final LP recomputation – ensures radii are truly optimal for the final centres
    final_radii, final_sum = optimal_radii_from_centres(best_centres)

    # 6. Tiny shrink to stay safely inside the validator tolerances
    eps = 1e-8
    final_radii = np.maximum(final_radii - eps, 0.0)
    total = float(np.sum(final_radii))

    return best_centres, final_radii, total