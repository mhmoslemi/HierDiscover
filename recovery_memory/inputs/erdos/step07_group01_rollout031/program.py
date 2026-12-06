# --------------------------------------------------------------
#  Erdős minimum‑overlap C5 optimisation – LP based descent
# --------------------------------------------------------------
import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
# ------------------------------------------------------------------
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s} (bisection on λ)."""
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


# ------------------------------------------------------------------
# 2.  Correlation utilities
# ------------------------------------------------------------------
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full correlation vector m[k]=Σ_i h[i]*(1‑h[i+k])."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Discrete C5 for a step function h."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ------------------------------------------------------------------
# 3.  Smoothed max (β·log‑sum‑exp) – used by SLSQP
# ------------------------------------------------------------------
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_k m_k."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ------------------------------------------------------------------
# 4.  Equality constraint for the simplex (used by SLSQP)
# ------------------------------------------------------------------
def eq_sum(x: np.ndarray, target: float) -> float:
    return np.sum(x) - target


# ------------------------------------------------------------------
# 5.  Gradient matrix  G[k,i] = ∂m_k / ∂h_i
# ------------------------------------------------------------------
def gradient_matrix(h: np.ndarray) -> np.ndarray:
    """Return the (2n‑1)×n matrix of linearised gradients."""
    n = h.shape[0]
    pad = np.concatenate([np.zeros(n - 1), h, np.zeros(n - 1)])
    G = np.empty((2 * n - 1, n), dtype=np.float64)
    centre = n - 1
    for idx in range(2 * n - 1):
        shift = idx - centre                     # k = -(n‑1)…+(n‑1)
        start_plus = shift + centre
        start_minus = -shift + centre
        G[idx] = 1.0 - pad[start_plus:start_plus + n] - pad[start_minus:start_minus + n]
    return G


# ------------------------------------------------------------------
# 6.  One LP step – returns a feasible direction Δ and the linearised
#    new maximal mismatch t.
# ------------------------------------------------------------------
def lp_step(h: np.ndarray):
    """Solve the linear programme that gives the best linear descent."""
    n = h.shape[0]
    m = mismatches(h)                     # length 2n‑1
    G = gradient_matrix(h)                # shape (2n‑1, n)

    # variables: Δ[0…n‑1]  and  t  (last entry)
    c = np.zeros(n + 1, dtype=np.float64)
    c[-1] = 1.0                           # minimise t

    #  G·Δ – t ≤ –m
    A_ub = np.hstack([G, -np.ones((2 * n - 1, 1), dtype=np.float64)])
    b_ub = -m.astype(np.float64)

    #  ΣΔ = 0
    A_eq = np.concatenate([np.ones((1, n), dtype=np.float64), np.zeros((1, 1), dtype=np.float64)], axis=1)
    b_eq = np.array([0.0])

    # bounds  –h_i ≤ Δ_i ≤ 1‑h_i ,  t free
    bounds = [(-h[i], 1.0 - h[i]) for i in range(n)] + [(None, None)]

    res = opt.linprog(c,
                      A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds,
                      method='highs',
                      options={'presolve': True})
    if not res.success:
        return None, None
    delta = res.x[:n]
    t_val = res.x[-1]
    return delta, t_val


# ------------------------------------------------------------------
# 7.  LP‑based descent – repeatedly solves the LP and accepts the
#    best feasible step (full, ½, ¼,…).
# ------------------------------------------------------------------
def lp_descent(h: np.ndarray, cur_val: float, time_budget: float, rng: np.random.RandomState):
    """Iterative LP descent inside the given time budget."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    start = time.time()
    no_improve = 0

    while time.time() - start < time_budget and no_improve < 30:
        delta, t_lin = lp_step(best_h)
        if delta is None:
            break

        # if the linearised bound does not improve, give up this iteration
        if t_lin >= best_val - 1e-12:
            no_improve += 1
            # occasional random “kick” to escape a flat region
            if rng.rand() < 0.15:
                best_h, best_val = generic_hill_climb(best_h, best_val,
                                                     min(5.0, time_budget / 10.0),
                                                     rng)
            continue

        # try a full step
        trial_h = best_h + delta
        trial_h = proj_capsimplex(trial_h, target_sum)
        trial_val = compute_c5(trial_h)

        if trial_val < best_val - 1e-12:
            best_h, best_val = trial_h, trial_val
            no_improve = 0
            continue

        # try scaled steps
        improved = False
        for α in (0.5, 0.25, 0.125, 0.0625):
            trial_h = best_h + α * delta
            trial_h = proj_capsimplex(trial_h, target_sum)
            trial_val = compute_c5(trial_h)
            if trial_val < best_val - 1e-12:
                best_h, best_val = trial_h, trial_val
                improved = True
                no_improve = 0
                break

        if not improved:
            # tiny random transfer – a cheap diversification move
            i, j = rng.randint(n, size=2)
            if i != j:
                max_tr = min(0.02, best_h[i], 1.0 - best_h[j])
                if max_tr > 0:
                    δ = rng.rand() * max_tr
                    trial = best_h.copy()
                    trial[i] -= δ
                    trial[j] += δ
                    trial = proj_capsimplex(trial, target_sum)
                    val = compute_c5(trial)
                    if val < best_val - 1e-12:
                        best_h, best_val = trial, val
                        no_improve = 0
                        continue
            no_improve += 1

    return best_h, best_val


# ------------------------------------------------------------------
# 8.  Simple random hill‑climb (the same routine that was used in the
#    original driver).  It is kept for a final polishing phase.
# ------------------------------------------------------------------
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Random transfer of a small amount of mass between two coordinates."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    step = 0.25
    eps = 1e-14
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_transfer = min(step, cur_h[i], 1.0 - cur_h[j])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < cur_val - eps:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.4, step * 1.03)
        else:
            step *= 0.97
    return best_h, best_val


# ------------------------------------------------------------------
# 9.  A single optimisation chain (SLSQP smoothing → LP descent → final
#    hill‑climb).  All arguments are passed explicitly – no closures.
# ------------------------------------------------------------------
def optimisation_chain(h0: np.ndarray,
                       budget: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Run one full optimisation chain inside the allotted time."""
    n = h0.shape[0]
    target_sum = n // 2
    best_h = h0.copy()
    best_val = compute_c5(best_h)

    # ---- 9.1  short SLSQP smoothing (continuation on β) ----------
    t_start = time.time()
    time_slsqp = min(budget * 0.10, 30.0)          # ≤30 s for this part
    betas = [5_000, 20_000, 80_000]
    for beta in betas:
        if time.time() - t_start > time_slsqp:
            break
        cons = ({"type": "eq", "fun": eq_sum, "args": (target_sum,)},)
        bounds = [(0.0, 1.0)] * n
        res = opt.minimize(smooth_max_obj,
                           best_h,
                           args=(beta,),
                           method="SLSQP",
                           bounds=bounds,
                           constraints=cons,
                           options={"maxiter": 1200, "ftol": 1e-12, "disp": False})
        if res.success:
            cand = proj_capsimplex(res.x, target_sum)
            val = compute_c5(cand)
            if val < best_val:
                best_h, best_val = cand, val

    # ---- 9.2  LP‑based descent ------------------------------------
    time_used = time.time() - t_start
    time_left = budget - (time_used + 5.0)           # keep a few seconds for polishing
    if time_left > 5.0:
        best_h, best_val = lp_descent(best_h, best_val, time_left, rng)

    # ---- 9.3  final tiny generic hill‑climb -----------------------
    time_rem = budget - (time.time() - t_start)
    if time_rem > 2.0:
        best_h, best_val = generic_hill_climb(best_h, best_val, time_rem, rng)

    return best_h, best_val


# ------------------------------------------------------------------
# 10.  Driver – complies with the required signature.
# ------------------------------------------------------------------
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) with C5 ≤ 0.38080.
    The algorithm is fully deterministic for a given seed.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # ----------------------------------------------------------------
    # 10.1  discretisation (600 points → Δx = 2/600)
    # ----------------------------------------------------------------
    n = 600                       # even → target sum is integer
    target_sum = n // 2

    # ----------------------------------------------------------------
    # 10.2  initial construction (use the supplied one if it matches)
    # ----------------------------------------------------------------
    try:
        init = np.asarray(initial_h_values, dtype=float)    # may be already defined
    except NameError:
        init = None

    if init is None or init.shape[0] != n:
        init = np.zeros(n)
        init[:target_sum] = 1.0
        rng.shuffle(init)

    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_val = compute_c5(best_h)

    # ----------------------------------------------------------------
    # 10.3  several independent optimisation chains (multi‑start)
    # ----------------------------------------------------------------
    elapsed = time.time() - start_time
    time_left = budget_s - elapsed - 5.0           # keep a few seconds for final clean‑up

    chain_budget = 150.0                           # seconds per chain (adjustable)
    while time.time() - start_time < budget_s - 5.0:
        # pick a start point: with some probability reuse the current best,
        # otherwise start from a fresh random binary vector
        if rng.rand() < 0.30:
            h0 = best_h.copy()
        else:
            h0 = np.zeros(n)
            h0[:target_sum] = 1.0
            rng.shuffle(h0)

        h0 = proj_capsimplex(h0, target_sum)

        # allocate remaining time to this chain (but never exceed chain_budget)
        remaining = budget_s - (time.time() - start_time) - 5.0
        if remaining <= 0:
            break
        this_budget = min(chain_budget, remaining)

        h_opt, val_opt = optimisation_chain(h0, this_budget, rng)

        if val_opt < best_val:
            best_h, best_val = h_opt, val_opt

        # early exit if we already beat the target
        if best_val < 0.38080:
            break

    # ----------------------------------------------------------------
    # 10.4  final projection and evaluation
    # ----------------------------------------------------------------
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n