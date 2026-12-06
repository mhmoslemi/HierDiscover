import time
import numpy as np
from scipy.optimize import linprog
from scipy.optimize import minimize  # kept for possible future extensions


# ----------------------------------------------------------------------
# 0.  Basic utilities ---------------------------------------------------
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of v onto the capped simplex
        { x | 0 ≤ x_i ≤ 1 , Σ x_i = s } .
    """
    lo = -np.max(v) - 1.0
    hi = np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) / 2.0
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) / 2.0, 0.0, 1.0)


def mismatches(h: np.ndarray) -> np.ndarray:
    """Full linear cross‑correlation  m[ℓ]=∑_i h[i]·(1‑h[i+ℓ]) ."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 1.  LP‑based local improvement ----------------------------------------
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly solves a linear programme that lowers the worst overlap.
    Returns the best vector found within the allocated time.
    """
    n = h.shape[0]
    target = n / 2.0               # Σh = n/2  (exact)
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    max_iters = 200                # safety bound

    for _ in range(max_iters):
        if time.time() - t0 > budget_sec:
            break

        # ----- 1) exact mismatches (counts) --------------------------------
        m_counts = mismatches(best_h)                # length 2n‑1

        # ----- 2) build gradient matrix G[ℓ,i] -----------------------------
        L = 2 * n - 1
        G = np.empty((L, n), dtype=np.float64)
        # shift ℓ runs from -(n‑1) … (n‑1)
        for ell in range(-(n - 1), n):
            row = ell + n - 1
            g = np.ones(n, dtype=np.float64)
            if ell >= 0:
                # positions where i+ℓ exists
                if ell < n:
                    g[:n - ell] -= best_h[ell:]
                    g[ell:]   -= best_h[:n - ell]
            else:
                d = -ell
                g[d:]   -= best_h[:n - d]
                g[:n - d] -= best_h[d:]
            G[row, :] = g

        # ----- 3) linear programme -----------------------------------------
        # variables: delta_0 … delta_{n-1},   t
        c = np.zeros(n + 1, dtype=np.float64)
        c[-1] = 1.0                                   # minimise t

        # inequality G·delta - t ≤ -m
        A_ub = np.hstack([G, -np.ones((L, 1), dtype=np.float64)])
        b_ub = -m_counts.astype(np.float64)

        # equality Σ delta = 0
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0], dtype=np.float64)

        # variable bounds  -h_i ≤ delta_i ≤ 1‑h_i ,   t ≥ 0
        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)]
        bounds.append((0.0, None))                   # bound for t

        # solve
        res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds,
                      method='highs')
        if not res.success:
            break

        delta = res.x[:n]
        t_new = res.x[-1]
        cur_worst = np.max(m_counts)

        # ----- 4) stop if linearisation cannot improve --------------------
        if t_new >= cur_worst - 1e-12:
            break

        # ----- 5) line search (back‑tracking) -----------------------------
        alpha = 1.0
        improved = False
        while alpha > 1e-6:
            trial = best_h + alpha * delta
            # tiny numerical drift – enforce box and sum
            trial = np.clip(trial, 0.0, 1.0)
            trial = proj_capsimplex(trial, target)
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h, best_val = trial, val
                improved = True
                break
            alpha *= 0.5

        if not improved:
            # could not turn the linear improvement into a real one
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 2.  Small simulated‑annealing polishing (optional) --------------------
def simulated_annealing(h: np.ndarray,
                        cur_val: float,
                        budget_sec: float,
                        rng: np.random.RandomState) -> (np.ndarray, float):
    """Very light SA that respects the sum constraint."""
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val_local = cur_val
    t0 = time.time()

    T0 = max(1e-4, best_val * 0.02)
    T = T0
    decay = 0.9995
    it = 0

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue

        # pick direction randomly
        if rng.rand() < 0.5:
            src, tgt = i, j
        else:
            src, tgt = j, i

        max_transfer = min(cur_h[src], 1.0 - cur_h[tgt])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[src] -= delta
        trial[tgt] += delta
        val = compute_c5(trial)

        dE = val - cur_val_local
        if dE < 0 or rng.rand() < np.exp(-dE / max(T, 1e-15)):
            cur_h, cur_val_local = trial, val
            if val < best_val:
                best_h, best_val = trial, val

        it += 1
        T = T0 * (decay ** it)

    return best_h, best_val


# ----------------------------------------------------------------------
# 3.  Main driver -------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) satisfying the Erdős constraints.
    The routine combines many random starts, a strong LP‑based local optimiser
    and a short simulated‑annealing polish.
    The aim is to beat the target 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 3.1  Discretisation – 800 points (dx ≈ 0.0025)
    n = 800
    dx = 2.0 / n
    target_sum = n / 2.0

    # --------------------------------------------------------------
    # 3.2  Warm start – given construction, interpolated if needed
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 3.3  Global search – a handful of random binary starts
    time_elapsed = time.time() - start
    remaining = max(0.0, budget_s - time_elapsed)
    # allocate 10 % of the remaining budget for the diversification phase
    diversify_budget = remaining * 0.10
    per_restart = 2.0                     # seconds per binary start
    n_restart = int(max(1, diversify_budget // per_restart))

    for _ in range(n_restart):
        if time.time() - start > budget_s * 0.8:
            break

        # binary random start (exactly half the entries are 1)
        idx = rng.choice(n, n // 2, replace=False)
        h0 = np.zeros(n, dtype=float)
        h0[idx] = 1.0
        val0 = compute_c5(h0)

        # LP‑based refinement
        h_ref, val_ref = lp_refine(h0, val0, per_restart, rng)

        if val_ref < best_c5:
            best_h, best_c5 = h_ref, val_ref

    # --------------------------------------------------------------
    # 3.4  Intensive LP refinement of the best candidate found so far
    time_elapsed = time.time() - start
    remaining = max(0.0, budget_s - time_elapsed)

    # use almost the whole remaining budget for LP refinement
    best_h, best_c5 = lp_refine(best_h, best_c5, remaining, rng)

    # --------------------------------------------------------------
    # 3.5  Optional short simulated‑annealing polish (if any time left)
    time_elapsed = time.time() - start
    remaining = max(0.0, budget_s - time_elapsed)
    if remaining > 2.0:
        best_h, best_c5 = simulated_annealing(best_h, best_c5,
                                              remaining, rng)

    # --------------------------------------------------------------
    # 3.6  Guard against numerical drift
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    return best_h, final_c5, n