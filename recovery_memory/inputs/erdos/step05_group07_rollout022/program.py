import time
import numpy as np
from typing import Tuple
from scipy.optimize import linprog

# ------------------------------------------------------------
# 1.  Projection on the capped simplex {0≤x≤1, Σx = s}
# ------------------------------------------------------------
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of a vector v onto the set
        { x : 0 ≤ x_i ≤ 1 ,  Σ_i x_i = s } .
    The algorithm is a short bisection on the Lagrange multiplier.
    """
    lo = -np.max(v) - 1.0                # definitely too low
    hi =  np.max(v) + 1.0                # definitely too high
    for _ in range(60):
        lam = (lo + hi) * 0.5
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    # final projection
    return np.clip(v - (lo + hi) * 0.5, 0.0, 1.0)


# ------------------------------------------------------------
# 2.  Correlation / mismatches
# ------------------------------------------------------------
def mismatches(h: np.ndarray) -> np.ndarray:
    """
    Full correlation of h with (1‑h) :
        m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])     for ℓ = -(n‑1)…(n‑1)
    The result length is 2·n‑1 (the same ordering as numpy.correlate).
    """
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C₅ for a step‑function h on [0,2]."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ------------------------------------------------------------
# 3.  Generic hill‑climbing (random 2‑point transfers)
# ------------------------------------------------------------
def generic_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, float]:
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    t0 = time.time()
    step = 0.25                     # initial transfer amount
    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_transfer = min(
            step,
            cur_h[i],              # i can only give what it has
            1.0 - cur_h[j]         # j can receive at most 1
        )
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        # occasional re‑projection to keep numerical drift away from the simplex
        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < cur_val - 1e-14:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.4, step * 1.03)   # become a bit more aggressive
        else:
            step *= 0.97
    return best_h, best_val


# ------------------------------------------------------------
# 4.  Targeted hill‑climbing – attack the worst shift directly
# ------------------------------------------------------------
def targeted_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, float]:
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    t0 = time.time()
    step = 0.10
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        idx = int(np.argmax(m))
        shift = idx - (n - 1)                 # true integer shift ℓ

        # choose a feasible ordered pair (src , tgt = src+ℓ)
        if shift >= 0:
            max_i = n - shift
            if max_i <= 0:
                continue
            src = rng.randint(max_i)          # src ∈ [0, n‑ℓ‑1]
            tgt = src + shift
        else:
            s = -shift
            src = rng.randint(s, n)           # src ∈ [s, n‑1]
            tgt = src - s

        max_transfer = min(
            step,
            cur_h[src],          # src must stay ≥0
            1.0 - cur_h[tgt]     # tgt must stay ≤1
        )
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[src] -= delta
        trial[tgt] += delta
        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < cur_val - 1e-14:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.3, step * 1.07)
        else:
            step *= 0.94
    return best_h, best_val


# ------------------------------------------------------------
# 5.  Linear‑programming descent (successive LP)
# ------------------------------------------------------------
def _grad_matrix(h: np.ndarray) -> np.ndarray:
    """
    Build the full gradient matrix G of shape (2*n-1, n),
    where G[ℓ, i] = ∂/∂h[i]  Σ_j h[j]·(1‑h[j+ℓ]) .
    """
    n = h.shape[0]
    L = 2 * n - 1
    G = np.empty((L, n), dtype=np.float64)
    for idx in range(L):
        shift = idx - (n - 1)
        g = np.ones(n, dtype=np.float64)
        if shift >= 0:
            s = shift
            if s < n:
                g[: n - s] -= h[s:]
                g[s:] -= h[: n - s]
        else:
            s = -shift
            if s < n:
                g[s:] -= h[: n - s]
                g[: n - s] -= h[s:]
        G[idx] = g
    return G


def _lp_step(h: np.ndarray, M: np.ndarray, G: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Solve the LP :

        minimise   t
        s.t.       M + G·d ≤ t
                   sum(d) = 0
                  -h ≤ d ≤ 1‑h

    Returns (d, t)  or (None, None) if the solver fails.
    """
    n = h.shape[0]
    L = M.shape[0]

    # Linear objective: minimise t (the last variable)
    c = np.zeros(n + 1, dtype=np.float64)
    c[-1] = 1.0                      # coefficient of t

    # Inequalities: G·d - t ≤ -M
    A_ub = np.hstack([G, -np.ones((L, 1), dtype=np.float64)])
    b_ub = -M

    # Equality: sum(d) = 0
    A_eq = np.zeros((1, n + 1), dtype=np.float64)
    A_eq[0, :n] = 1.0
    b_eq = np.array([0.0], dtype=np.float64)

    # Bounds on d and t
    bounds = [(-h[i], 1.0 - h[i]) for i in range(n)] + [(0.0, None)]

    # Use HiGHS (fast interior‑point/simplex implementation)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs', options={'presolve': True})

    if res.success:
        d = res.x[:n]
        t = res.x[-1]
        return d, t
    return None, None


def lp_descent(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, float]:
    """
    Repeated successive‑LP steps.
    Only moves that actually improve the true (non‑linear) C5 are kept.
    """
    t0 = time.time()
    cur_h = h.copy()
    cur_val = cur_val
    best_h = cur_h.copy()
    best_val = cur_val

    # a modest trust‑region – we never allow a step larger than 0.4
    max_step = 0.4

    while time.time() - t0 < budget_sec:
        M = mismatches(cur_h)                 # shape (2n‑1,)
        G = _grad_matrix(cur_h)               # shape (2n‑1, n)

        d, t_est = _lp_step(cur_h, M, G)
        if d is None:
            # LP failed – give up this phase
            break

        # clip the step to the trust‑region (optional, stabilises the linearisation)
        step_norm = np.linalg.norm(d)
        if step_norm > max_step:
            d = d * (max_step / step_norm)

        trial = cur_h + d
        # small numerical drift – re‑project onto the capped simplex
        trial = proj_capsimplex(trial, len(trial) / 2.0)

        val = compute_c5(trial)

        if val < cur_val - 1e-12:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            # successful move – we may enlarge the allowed step a little
            max_step = min(0.5, max_step * 1.05)
        else:
            # move was not useful – shrink the trust‑region
            max_step = max(0.01, max_step * 0.7)

        # if the step becomes vanishingly small we stop
        if max_step < 1e-4:
            break

    return best_h, best_val


# ------------------------------------------------------------
# 6.  Main optimisation driver
# ------------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs) -> Tuple[np.ndarray, float, int]:
    """
    Return (h_values, c5_bound, n_points) with the smallest C₅ found.
    The routine uses a mixture of LP‑descent, hill‑climbing and random
    restarts.  It respects the 1000 s time budget.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # ------------------------------------------------------------------
    # 6.1  Working discretisation – start with 400 points.
    # ------------------------------------------------------------------
    n = 400                       # even,  dx = 0.005
    target_sum = n / 2.0
    dx = 2.0 / n

    # ------------------------------------------------------------------
    # 6.2  Warm start – interpolated version of the supplied construction.
    # ------------------------------------------------------------------
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 6.3  An initial LP‑descent phase (a few seconds) to leave the
    #       starting corner quickly.
    # ------------------------------------------------------------------
    init_budget = min(budget_s * 0.05, 30.0)
    best_h, best_c5 = lp_descent(best_h, best_c5, init_budget, rng)

    # ------------------------------------------------------------------
    # 6.4  Random‑restart optimisation loop.
    # ------------------------------------------------------------------
    while time.time() - start_time < budget_s - 12.0:
        remaining = budget_s - (time.time() - start_time)
        # each restart gets at most ~8 s (adjusted to remaining time)
        restart_budget = min(8.0, remaining * 0.55)

        # ----- a random feasible start ---------------------------------
        start_h = proj_capsimplex(rng.rand(n), target_sum)

        cur_h = start_h
        cur_c5 = compute_c5(cur_h)

        # ----- LP‑descent phase (≈60 % of the slice) -----------------
        lp_budget = restart_budget * 0.60
        cur_h, cur_c5 = lp_descent(cur_h, cur_c5, lp_budget, rng)

        # ----- targeted hill‑climb (the remaining time) -------------
        hill_budget = restart_budget - (time.time() - start_time) - 0.3
        if hill_budget > 2.0:
            cur_h, cur_c5 = targeted_hill_climb(cur_h, cur_c5, hill_budget, rng)

        # ----- keep the best overall -----------------------------------
        if cur_c5 < best_c5:
            best_h, best_c5 = cur_h.copy(), cur_c5

        # ----- a very short generic hill‑climb that may polish things --
        extra = min(2.5, budget_s - (time.time() - start_time) - 2.0)
        if extra > 0.5:
            best_h, best_c5 = generic_hill_climb(best_h, best_c5, extra, rng)

    # ------------------------------------------------------------------
    # 6.5  Optional refinement on a finer grid (800 points) if time permits.
    # ------------------------------------------------------------------
    if time.time() - start_time < budget_s - 6.0:
        n2 = 800
        target_sum2 = n2 / 2.0
        xs_old = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n2, endpoint=False) + (2.0 / n2) / 2
        h2 = np.interp(xs_new, xs_old, best_h)
        h2 = np.clip(h2, 0.0, 1.0)
        h2 = proj_capsimplex(h2, target_sum2)

        # a brief LP‑descent phase on the finer grid
        remaining2 = budget_s - (time.time() - start_time) - 2.0
        if remaining2 > 3.0:
            lp_budget2 = remaining2 * 0.55
            h2, c5_2 = lp_descent(h2, compute_c5(h2), lp_budget2, rng)

            # finish with a short generic hill‑climb
            hill_budget2 = remaining2 - lp_budget2 - 1.0
            if hill_budget2 > 1.0:
                h2, c5_2 = generic_hill_climb(h2, c5_2, hill_budget2, rng)

            if c5_2 < best_c5:
                best_h, best_c5, n = h2, c5_2, n2

    # ------------------------------------------------------------------
    # 6.6  Final feasibility projection and bound computation.
    # ------------------------------------------------------------------
    best_h = proj_capsimplex(best_h, n / 2.0)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n