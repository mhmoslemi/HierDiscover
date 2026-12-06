import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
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


# ----------------------------------------------------------------------
# 2.  Correlation and C5 evaluation
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full correlation vector m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C5 for the step‑function h."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Smooth approximation of the max (used for an SLSQP warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Light generic hill‑climb (final polishing)
def generic_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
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


# ----------------------------------------------------------------------
# 5.  Linear‑programming improvement step
def lp_improve(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Repeatedly solves a tiny LP that maximises the minimum auto‑correlation.
    Each LP yields a feasible direction d; an exact line‑search (ternary) is
    performed to obtain the best step length α∈[0,1].
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        # current mismatch vector
        m = mismatches(best_h)                     # length 2n‑1

        # ----- build the gradient matrix G : G[ℓ,i] = 1‑h_{i+ℓ}‑h_{i‑ℓ} (zero padding) -----
        L = 2 * n - 1
        G = np.empty((L, n), dtype=np.float64)
        # shifts from -(n‑1) … (n‑1)
        for idx, shift in enumerate(range(-n + 1, n)):
            if shift >= 0:
                # forward = h_{i+shift} , backward = h_{i‑shift}
                forward = np.concatenate([best_h[shift:], np.zeros(shift)])
                backward = np.concatenate([np.zeros(shift), best_h[: n - shift]])
            else:
                s = -shift
                forward = np.concatenate([np.zeros(s), best_h[: n - s]])   # h_{i+shift}
                backward = np.concatenate([best_h[s:], np.zeros(s)])      # h_{i‑shift}
            G[idx] = 1.0 - forward - backward

        # ----- linear programme -------------------------------------------------
        # variables: d (size n) and t (scalar) – we minimise t
        c = np.append(np.zeros(n), 1.0)                     # minimise t
        # inequality: G·d - t ≤ -m   →   [G  -1]·[d;t] ≤ -m
        A_ub = np.hstack([G, -np.ones((L, 1), dtype=np.float64)])
        b_ub = -m
        # equality: Σ d_i = 0
        A_eq = np.append(np.ones(n), 0.0).reshape(1, -1)
        b_eq = np.array([0.0])
        # bounds for each component of d
        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)] + [(None, None)]

        res = opt.linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            break

        d = res.x[:n]                     # feasible direction
        # linearised change of every shift: a = G·d
        # we compute it efficiently via correlation:
        conv = np.correlate(d, best_h, mode="full")          # Σ_i d_i h_{i+ℓ}
        a = -(conv + conv[::-1])                           # G·d = -(conv+conv_rev)

        # ----- exact line‑search (convex ternary) -------------------------------
        lo, hi = 0.0, 1.0
        for _ in range(30):
            a1 = lo + (hi - lo) / 3.0
            a2 = hi - (hi - lo) / 3.0
            f1 = np.max(m + a1 * a)
            f2 = np.max(m + a2 * a)
            if f1 < f2:
                hi = a2
            else:
                lo = a1
        alpha = (lo + hi) / 2.0

        new_m_max = np.max(m + alpha * a)
        new_val = new_m_max * (2.0 / n)

        if new_val < best_val - eps:
            # accept the move
            best_h = best_h + alpha * d
            # numerical clean‑up
            best_h = np.clip(best_h, 0.0, 1.0)
            best_h = proj_capsimplex(best_h, target_sum)
            best_val = new_val
        else:
            # no improvement – stop
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) for the Erdős C5 problem.
    The routine respects the 2‑second budget and uses only the allowed libraries.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # ------------------------------------------------------------------
    # 6.1 Discretisation – keep the original resolution (600 points)
    n = 600
    if n % 2 != 0:
        n += 1
    target_sum = n // 2  # Σ h[i] must equal this (because dx = 2/n)
    dx = 2.0 / n

    # ------------------------------------------------------------------
    # 6.2 Warm start – initialise from the supplied construction
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        # linear interpolation onto the new grid
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 6.3 Short SLSQP smoothing stage (≈10 % of the total budget)
    time_for_slsqp = min(budget_s * 0.10, 80.0)
    betas = [30.0, 100.0, 500.0, 2000.0, 8000.0, 20000.0]
    t0 = time.time()
    for beta in betas:
        if time.time() - start_time > budget_s - 200.0:
            break

        def obj(x, b=beta):
            return smooth_max_obj(x, b)

        cons = ({"type": "eq", "fun": lambda x: np.sum(x) - target_sum},)
        bounds = [(0.0, 1.0)] * n
        opts = {"maxiter": 5000, "ftol": 1e-13, "disp": False}
        try:
            res = opt.minimize(
                obj,
                best_h,
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options=opts,
            )
        except Exception:
            continue

        if res.success:
            cand = proj_capsimplex(res.x, target_sum)
            cand_val = compute_c5(cand)
            if cand_val < best_c5:
                best_h, best_c5 = cand, cand_val

    # ------------------------------------------------------------------
    # 6.4 Linear‑programming improvement (the main work horse)
    elapsed = time.time() - start_time
    time_left = budget_s - elapsed - 30.0   # keep a little for polishing
    if time_left > 10.0:
        # we perform a few independent runs (first from the current best,
        # the others from fresh random starts)
        n_runs = max(1, int(time_left // 30))
        per_run = time_left / n_runs
        for r in range(n_runs):
            if r == 0:
                cur_h, cur_val = best_h.copy(), best_c5
            else:
                # fresh random start
                rand_vec = rng.rand(n)
                cur_h = proj_capsimplex(rand_vec, target_sum)
                cur_val = compute_c5(cur_h)

            h_opt, val_opt = lp_improve(cur_h, cur_val, per_run, rng)
            if val_opt < best_c5:
                best_h, best_c5 = h_opt.copy(), val_opt

    # ------------------------------------------------------------------
    # 6.5 Light final polishing (random hill‑climb)
    elapsed = time.time() - start_time
    leftover = max(0.0, budget_s - elapsed - 2.0)
    if leftover > 2.0:
        best_h, best_c5 = generic_hill_climb(best_h, best_c5, leftover, rng)

    # ------------------------------------------------------------------
    # 6.6 Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 6.7 Return the solution
    return best_h, final_c5, n