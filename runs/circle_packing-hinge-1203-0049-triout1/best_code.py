import numpy as np
from scipy.optimize import linprog, minimize

# ----------------------------------------------------------------------
# Global constants
# ----------------------------------------------------------------------
N_CIRCLES = 26                     # number of circles
PAIR_I, PAIR_J = np.triu_indices(N_CIRCLES, k=1)   # unordered pair indices
EPS = 1e-10                        # safety margin (tiny)

# ----------------------------------------------------------------------
# Linear programme – maximal radii for a fixed centre set
# ----------------------------------------------------------------------
def _max_radii(centers: np.ndarray) -> np.ndarray:
    """Return the optimal radii (maximise Σ r) for the given centres."""
    n = centers.shape[0]

    # pairwise Euclidean distances
    diff = centers[:, None, :] - centers[None, :, :]
    d = np.sqrt(np.sum(diff ** 2, axis=2))

    # number of constraints
    m_pair = n * (n - 1) // 2          # one for each unordered pair
    m_wall = 4 * n                     # four wall constraints per circle
    m = m_pair + m_wall

    A = np.zeros((m, n), dtype=np.float64)
    b = np.zeros(m, dtype=np.float64)

    row = 0
    # r_i + r_j ≤ d_ij
    for i in range(n):
        for j in range(i + 1, n):
            A[row, i] = 1.0
            A[row, j] = 1.0
            b[row] = d[i, j]
            row += 1

    # wall constraints: r_i ≤ distance to each side
    for i in range(n):
        x, y = centers[i]
        # left
        A[row, i] = 1.0
        b[row] = x
        row += 1
        # right
        A[row, i] = 1.0
        b[row] = 1.0 - x
        row += 1
        # bottom
        A[row, i] = 1.0
        b[row] = y
        row += 1
        # top
        A[row, i] = 1.0
        b[row] = 1.0 - y
        row += 1

    # maximise Σ r_i  -> minimise – Σ r_i
    c = -np.ones(n, dtype=np.float64)
    bounds = [(0.0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if not res.success:
        # fallback – should rarely happen
        return np.zeros(n, dtype=np.float64)
    return res.x


# ----------------------------------------------------------------------
# SLSQP helpers (full optimisation over centres and radii)
# ----------------------------------------------------------------------
def _objective(v: np.ndarray) -> float:
    """Linear objective: – Σ r_i."""
    return -np.sum(v[2 * N_CIRCLES :])

def _objective_jac(v: np.ndarray) -> np.ndarray:
    """Jacobian of the linear objective."""
    grad = np.zeros_like(v)
    grad[2 * N_CIRCLES :] = -1.0
    return grad

def _ineq_constraints(v: np.ndarray) -> np.ndarray:
    """
    Vector of all inequality constraints (must be >= 0).
    Order:
        0…N-1          :  x_i - r_i               (left wall)
        N…2N-1         :  1 - x_i - r_i           (right wall)
        2N…3N-1        :  y_i - r_i               (bottom wall)
        3N…4N-1        :  1 - y_i - r_i           (top wall)
        4N … end       :  √((x_i-x_j)²+(y_i-y_j)²) - r_i - r_j   (pairwise)
    """
    n = N_CIRCLES
    x = v[:n]
    y = v[n : 2 * n]
    r = v[2 * n :]

    m = 4 * n + len(PAIR_I)
    c = np.empty(m, dtype=np.float64)

    # wall constraints
    c[0:n] = x - r                     # left
    c[n : 2 * n] = 1.0 - x - r         # right
    c[2 * n : 3 * n] = y - r           # bottom
    c[3 * n : 4 * n] = 1.0 - y - r     # top

    # pairwise distances
    dx = x[PAIR_I] - x[PAIR_J]
    dy = y[PAIR_I] - y[PAIR_J]
    d = np.sqrt(dx * dx + dy * dy)
    c[4 * n :] = d - r[PAIR_I] - r[PAIR_J]

    return c

def _optimize_from_start(start_centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run the SLSQP optimiser from a given centre set."""
    start_radii = _max_radii(start_centres)

    v0 = np.concatenate([start_centres[:, 0], start_centres[:, 1], start_radii])

    bounds = [(0.0, 1.0)] * (2 * N_CIRCLES) + [(0.0, None)] * N_CIRCLES
    constraints = {"type": "ineq", "fun": _ineq_constraints}

    res = minimize(
        fun=_objective,
        x0=v0,
        jac=_objective_jac,
        method="SLSQP",
        bounds=bounds,
        constraints=[constraints],
        options={"maxiter": 4000, "ftol": 1e-12, "disp": False},
    )

    if not res.success:
        # fall back to the feasible LP solution
        return start_centres, start_radii

    v_opt = res.x
    x_opt = v_opt[:N_CIRCLES]
    y_opt = v_opt[N_CIRCLES : 2 * N_CIRCLES]
    r_opt = v_opt[2 * N_CIRCLES :]

    r_opt = np.maximum(r_opt, 0.0)
    centres_opt = np.column_stack((x_opt, y_opt))
    return centres_opt, r_opt


# ----------------------------------------------------------------------
# Deterministic baseline configurations
# ----------------------------------------------------------------------
def _initial_grid() -> np.ndarray:
    """5×5 regular grid (25 circles) + one extra circle in the lower‑left free cell."""
    step = 0.2
    base = 0.1
    coords = []
    for i in range(5):
        for j in range(5):
            coords.append([base + i * step, base + j * step])
    coords.append([0.2, 0.2])          # extra circle
    return np.array(coords, dtype=np.float64)


def _hex_grid() -> np.ndarray:
    """Hexagonal‑like lattice (spacing ≈0.2) – truncated / padded to 26 points."""
    step = 0.2
    dx = step
    dy = step * np.sqrt(3.0) / 2.0
    points = []
    irow = 0
    y = 0.1
    while y <= 0.9:
        offset = 0.0 if (irow % 2 == 0) else dx / 2.0
        x_vals = np.arange(0.1 + offset, 0.9 + 1e-12, dx)
        for x in x_vals:
            points.append([x, y])
        irow += 1
        y += dy
    pts = np.array(points, dtype=np.float64)
    if pts.shape[0] >= N_CIRCLES:
        return pts[:N_CIRCLES]
    # pad with random points if needed
    rng = np.random.default_rng(123456)
    extra = rng.uniform(0.0, 1.0, size=(N_CIRCLES - pts.shape[0], 2))
    return np.vstack([pts, extra])


def _farthest_point_sampling(rng: np.random.Generator,
                             n_points: int = N_CIRCLES,
                             pool_size: int = 5000) -> np.ndarray:
    """
    Greedy farthest‑point sampling: generate a pool of random points,
    then repeatedly pick the point farthest from the already selected set.
    """
    pool = rng.uniform(0.0, 1.0, size=(pool_size, 2))
    idx0 = rng.integers(pool_size)
    selected = [pool[idx0]]
    mask = np.ones(pool_size, dtype=bool)
    mask[idx0] = False
    remaining = pool[mask]

    for _ in range(1, n_points):
        # distance squared to the nearest selected point
        d2 = np.full(remaining.shape[0], np.inf)
        for s in selected:
            diff = remaining - s
            d2 = np.minimum(d2, np.einsum('ij,ij->i', diff, diff))
        best_idx = np.argmax(d2)
        selected.append(remaining[best_idx])
        keep = np.ones(remaining.shape[0], dtype=bool)
        keep[best_idx] = False
        remaining = remaining[keep]
    return np.array(selected, dtype=np.float64)


def _random_start(rng: np.random.Generator) -> np.ndarray:
    """Uniform random centres."""
    return rng.uniform(0.0, 1.0, size=(N_CIRCLES, 2))


# ----------------------------------------------------------------------
# Global simulated‑annealing (move all centres)
# ----------------------------------------------------------------------
def _anneal(best_c: np.ndarray,
            best_sum: float,
            rng: np.random.Generator,
            max_iter: int = 25000,
            sigma_start: float = 0.04,
            sigma_end: float = 0.0005,
            T_start: float = 5e-3,
            T_end: float = 1e-6,
            patience: int = 8000) -> tuple[np.ndarray, float]:
    """
    Simulated annealing that perturbs *all* centres.
    Returns the best configuration discovered.
    """
    cur_c = best_c.copy()
    cur_r = _max_radii(cur_c)
    cur_sum = cur_r.sum()

    best_c_local = best_c.copy()
    best_sum_local = best_sum

    no_imp = 0

    for it in range(max_iter):
        t = it / max_iter
        sigma = sigma_start * (sigma_end / sigma_start) ** t
        T = T_start * (T_end / T_start) ** t

        cand_c = cur_c + rng.normal(scale=sigma, size=cur_c.shape)
        cand_c = np.clip(cand_c, 0.0, 1.0)

        cand_r = _max_radii(cand_c)
        cand_sum = cand_r.sum()

        delta = cand_sum - cur_sum
        accept = False
        if delta > 0:
            accept = True
        else:
            prob = np.exp(delta / max(T, 1e-12))
            if rng.random() < prob:
                accept = True

        if accept:
            cur_c = cand_c
            cur_r = cand_r
            cur_sum = cand_sum
            if cur_sum > best_sum_local:
                best_sum_local = cur_sum
                best_c_local = cur_c.copy()
                no_imp = 0
            else:
                no_imp += 1
        else:
            no_imp += 1

        if no_imp >= patience:
            break

    return best_c_local, best_sum_local


# ----------------------------------------------------------------------
# Fine‑grained annealing (move a single circle per step)
# ----------------------------------------------------------------------
def _single_move_anneal(start_c: np.ndarray,
                        start_sum: float,
                        rng: np.random.Generator,
                        max_iter: int = 12000,
                        sigma_start: float = 0.02,
                        sigma_end: float = 0.0002,
                        T_start: float = 2e-3,
                        T_end: float = 1e-7,
                        patience: int = 4000) -> tuple[np.ndarray, float]:
    """
    Simulated annealing that perturbs *one* centre at a time.
    Returns the best configuration discovered.
    """
    cur_c = start_c.copy()
    cur_r = _max_radii(cur_c)
    cur_sum = cur_r.sum()

    best_c = cur_c.copy()
    best_sum = cur_sum

    no_imp = 0
    n = N_CIRCLES

    for it in range(max_iter):
        t = it / max_iter
        sigma = sigma_start * (sigma_end / sigma_start) ** t
        T = T_start * (T_end / T_start) ** t

        idx = rng.integers(n)
        cand_c = cur_c.copy()
        cand_c[idx] += rng.normal(scale=sigma, size=2)
        cand_c[idx] = np.clip(cand_c[idx], 0.0, 1.0)

        cand_r = _max_radii(cand_c)
        cand_sum = cand_r.sum()

        delta = cand_sum - cur_sum
        accept = False
        if delta > 0:
            accept = True
        else:
            prob = np.exp(delta / max(T, 1e-12))
            if rng.random() < prob:
                accept = True

        if accept:
            cur_c = cand_c
            cur_r = cand_r
            cur_sum = cand_sum
            if cur_sum > best_sum:
                best_sum = cur_sum
                best_c = cur_c.copy()
                no_imp = 0
            else:
                no_imp += 1
        else:
            no_imp += 1

        if no_imp >= patience:
            break

    return best_c, best_sum


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Search for a 26‑circle packing inside the unit square that maximises the
    total sum of radii. Returns centres, radii and the summed radius.
    """
    rng = np.random.default_rng(20231128)   # deterministic seed

    # ------------------------------------------------------------------
    # Build a rich collection of start configurations
    # ------------------------------------------------------------------
    starts = []

    # 1. deterministic 5×5 grid + extra circle
    starts.append(_initial_grid())

    # 2. jittered version of the grid
    grid = _initial_grid()
    jitter = rng.uniform(-0.03, 0.03, size=grid.shape)
    starts.append(np.clip(grid + jitter, 0.0, 1.0))

    # 3. hexagonal lattice
    starts.append(_hex_grid())

    # 4. jittered hex lattice
    hex_grid = _hex_grid()
    jitter_hex = rng.uniform(-0.03, 0.03, size=hex_grid.shape)
    starts.append(np.clip(hex_grid + jitter_hex, 0.0, 1.0))

    # 5‑14. a batch of completely random configurations
    for _ in range(10):
        starts.append(rng.uniform(0.0, 1.0, size=(N_CIRCLES, 2)))

    # 15‑19. farthest‑point samples (different random seeds)
    for _ in range(5):
        starts.append(_farthest_point_sampling(np.random.default_rng(rng.integers(1_000_000))))

    # 20‑39. extra random starts to increase diversity
    for _ in range(20):
        starts.append(_random_start(rng))

    # ------------------------------------------------------------------
    # Cheap LP pre‑filter: keep the K best configurations
    # ------------------------------------------------------------------
    lp_sums = []
    lp_radii = []
    for s in starts:
        rad = _max_radii(s)
        lp_sums.append(rad.sum())
        lp_radii.append(rad)

    lp_sums = np.array(lp_sums)

    K = min(30, len(starts))
    top_idx = np.argpartition(lp_sums, -K)[-K:]

    best_sum = -np.inf
    best_centres = None
    best_radii = None

    # ------------------------------------------------------------------
    # Refine the top candidates with the full SLSQP optimiser
    # ------------------------------------------------------------------
    for idx in top_idx:
        start_c = starts[idx]
        centres_opt, radii_opt = _optimize_from_start(start_c)
        total = radii_opt.sum()
        if total > best_sum:
            best_sum = total
            best_centres = centres_opt
            best_radii = radii_opt

    # ------------------------------------------------------------------
    # Global simulated‑annealing hill‑climbing around the current best
    # ------------------------------------------------------------------
    best_c, best_s = _anneal(best_centres, best_sum, rng,
                             max_iter=25000,
                             sigma_start=0.04,
                             sigma_end=0.0005,
                             T_start=5e-3,
                             T_end=1e-6,
                             patience=8000)

    # ------------------------------------------------------------------
    # Fine‑grained single‑circle annealing
    # ------------------------------------------------------------------
    best_c2, best_s2 = _single_move_anneal(best_c, best_s, rng,
                                           max_iter=12000,
                                           sigma_start=0.02,
                                           sigma_end=0.0002,
                                           T_start=2e-3,
                                           T_end=1e-7,
                                           patience=4000)

    # ------------------------------------------------------------------
    # One final SLSQP pass from the annealed configuration
    # ------------------------------------------------------------------
    final_c, final_r = _optimize_from_start(best_c2)

    # Re‑compute the exact optimal radii for those final centres (LP)
    final_r_lp = _max_radii(final_c)
    if final_r_lp.sum() > final_r.sum():
        final_r = final_r_lp

    # ------------------------------------------------------------------
    # Safety margin (tiny, to keep validator happy)
    # ------------------------------------------------------------------
    final_r = np.maximum(final_r - EPS, 0.0)
    total = float(final_r.sum())

    return final_c, final_r, total