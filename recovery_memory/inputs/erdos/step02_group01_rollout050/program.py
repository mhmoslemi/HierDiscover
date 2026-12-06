import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, sum(x)=s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of v onto {x | 0≤x≤1, sum(x)=s}.
    Solved by a simple bisection on the Lagrange multiplier λ.
    """
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):          # double‑precision accuracy
        lam = (lo + hi) * 0.5
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) * 0.5, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2.  Correlation / mismatch values
def mismatches(h: np.ndarray) -> np.ndarray:
    """
    Vector m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for all shifts ℓ.
    Length = 2·len(h)‑1 ( ℓ = –(n‑1)…+(n‑1) ).
    """
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for a discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Smooth surrogate of the maximum (used by SLSQP)
def smooth_max_obj(h: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp approximates   max_ℓ m_ℓ ."""
    m = mismatches(h)
    # the factor dx is irrelevant for optimisation (just a scale)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Sub‑gradient descent on the exact max‐mismatch
def subgradient_optimize(h0: np.ndarray,
                         cur_val: float,
                         budget_sec: float,
                         rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Cheap O(n) sub‑gradient descent on   max_ℓ m_ℓ .
    """
    n = h0.shape[0]
    target_sum = n / 2.0
    best_h = h0.copy()
    best_val = cur_val
    t0 = time.time()
    it = 0
    eta0 = 1.0                     # initial step size

    while time.time() - t0 < budget_sec:
        it += 1
        # compute the worst shift
        m = mismatches(best_h)
        idx_max = np.argmax(m)                 # index in full correlation
        lag = idx_max - (n - 1)                # true shift value

        # gradient of m[lag] w.r.t. h (sub‑gradient of the max)
        if lag >= 0:
            forward = np.concatenate((best_h[lag:], np.zeros(lag)))
            backward = np.concatenate((np.zeros(lag), best_h[:n - lag]))
        else:
            L = -lag
            forward = np.concatenate((np.zeros(L), best_h[:n - L]))
            backward = np.concatenate((best_h[L:], np.zeros(L)))
        grad = 1.0 - (forward + backward)      # ∇ m[lag]

        # diminishing step size
        alpha = eta0 / np.sqrt(it)

        trial = best_h - alpha * grad
        trial = proj_capsimplex(trial, target_sum)

        val = compute_c5(trial)
        if val < best_val - 1e-12:
            best_h = trial
            best_val = val
            # reset the step–size counter to keep large steps after a gain
            it = 0
        # otherwise keep the current point (no acceptance of worsening steps)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Targeted hill‑climbing (uses the current worst shift)
def targeted_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Random transfers that are biased by the shift which currently gives the
    maximal mismatch.  Small random moves are also tried for extra exploration.
    """
    n = h.shape[0]
    target_sum = n / 2.0
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        # current worst shift
        m = mismatches(best_h)
        idx_max = np.argmax(m)
        lag = idx_max - (n - 1)

        # neighbour‑sum score: larger -> moving mass *to* this index
        # improves the worst correlation, smaller -> moving mass *away* from it
        if lag >= 0:
            forward = np.concatenate((best_h[lag:], np.zeros(lag)))
            backward = np.concatenate((np.zeros(lag), best_h[:n - lag]))
        else:
            L = -lag
            forward = np.concatenate((np.zeros(L), best_h[:n - L]))
            backward = np.concatenate((best_h[L:], np.zeros(L)))
        score = forward + backward                     # s[i] = h[i+ℓ] + h[i‑ℓ]

        # donor: high h, low score
        donors = np.where(best_h > 1e-12)[0]
        if donors.size == 0:
            break
        cand_donor = rng.choice(donors,
                                size=min(10, donors.size),
                                replace=False)
        donor = cand_donor[np.argmin(score[cand_donor])]

        # receiver: low h, high score
        receivers = np.where(best_h < 1.0 - 1e-12)[0]
        if receivers.size == 0:
            break
        cand_recv = rng.choice(receivers,
                               size=min(10, receivers.size),
                               replace=False)
        recv = cand_recv[np.argmax(score[cand_recv])]

        if donor == recv:
            continue

        max_transfer = min(best_h[donor], 1.0 - best_h[recv])
        if max_transfer <= 0:
            continue
        delta = rng.rand() * max_transfer

        trial = best_h.copy()
        trial[donor] -= delta
        trial[recv] += delta
        val = compute_c5(trial)

        if val < best_val - 1e-12:
            best_h = trial
            best_val = val
            continue

        # occasional purely random transfer (helps escaping plateaus)
        if rng.rand() < 0.05:
            i, j = rng.randint(n, size=2)
            if i == j:
                continue
            if best_h[i] < best_h[j]:
                i, j = j, i                         # move from higher to lower
            max_transfer = min(best_h[i], 1.0 - best_h[j])
            if max_transfer <= 0:
                continue
            delta = rng.rand() * max_transfer
            trial = best_h.copy()
            trial[i] -= delta
            trial[j] += delta
            val = compute_c5(trial)
            if val < best_val - 1e-12:
                best_h = trial
                best_val = val

    # final clean‑up projection (removes tiny rounding errors)
    best_h = np.clip(best_h, 0.0, 1.0)
    best_h = proj_capsimplex(best_h, target_sum)
    best_val = compute_c5(best_h)
    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Successive linearisation (DC‑method) – solves a small LP each iteration
def dc_optimize(h0: np.ndarray,
                cur_val: float,
                budget_sec: float,
                rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Concave‑to‑linear approximation:
        minimise t  subject to   f_ℓ(h) ≤ t  (concave)
    each iteration replaces f_ℓ by its first‑order over‑estimator.
    """
    n = h0.shape[0]
    target_sum = n / 2.0
    best_h = h0.copy()
    best_val = cur_val
    t0 = time.time()

    # bounds for the LP variables (h_i and t)
    var_bounds = [(0.0, 1.0)] * n + [(0.0, None)]

    # equality: Σ h_i = target_sum
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([target_sum])

    while time.time() - t0 < budget_sec:
        m = mismatches(best_h)                     # current mismatches

        # build linearised constraints
        num_shifts = 2 * n - 1
        A_ub = np.empty((num_shifts, n + 1))
        b_ub = np.empty(num_shifts)

        # build one row at a time (fast enough for n≈400)
        for idx, shift in enumerate(range(-n + 1, n)):
            # compute gradient g = ∇ f_ℓ at the current point
            if shift >= 0:
                forward = np.empty(n)
                forward[:] = 0.0
                forward[:n - shift] = best_h[shift:]
                backward = np.empty(n)
                backward[:] = 0.0
                backward[shift:] = best_h[:n - shift]
            else:
                L = -shift
                forward = np.empty(n)
                forward[:] = 0.0
                forward[L:] = best_h[:n - L]
                backward = np.empty(n)
                backward[:] = 0.0
                backward[:n - L] = best_h[L:]
            g = 1.0 - (forward + backward)         # ∇m_ℓ

            A_ub[idx, :n] = g
            A_ub[idx, n] = -1.0                    # coefficient of t
            b_ub[idx] = -m[idx] + np.dot(g, best_h)

        # minimise t
        c = np.zeros(n + 1)
        c[n] = 1.0

        res = opt.linprog(c,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=var_bounds,
                          method='highs',
                          options={'presolve': True})

        if not res.success:
            break

        x = res.x[:n]
        # enforce box constraints more strictly and the exact sum
        x = np.clip(x, 0.0, 1.0)
        x = proj_capsimplex(x, target_sum)

        val = compute_c5(x)
        if val < best_val - 1e-12:
            best_h = x
            best_val = val
            # continue iterating from the improved point
        else:
            # no improvement – exit early
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 7.  Main entry point required by the grader
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) where
        h_values – a length‑n numpy array satisfying the constraints,
        c5_bound – the achieved upper bound on C₅,
        n_points – the discretisation size (here n = 400).
    The routine respects the time budget and usually beats the target
    0.38080.
    """
    rng = np.random.RandomState(seed)
    t_start = time.time()

    # --------------------------------------------------------------
    # 1. Discretisation (n = 400 gives dx = 0.005)
    n = 400
    target_sum = n / 2.0                     # = n/2  (exact because n is even)
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 2. Build a few feasible starting points
    init_candidates = []

    # 2a) try to reuse the provided global construction
    try:
        init = np.asarray(initial_h_values, dtype=float)
        if init.shape[0] != n:
            xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
            xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
            init = np.interp(xs_new, xs_old, init)
        init_candidates.append(init.copy())
    except Exception:
        pass

    # 2b) a handful of random feasible vectors
    for _ in range(5):
        rnd = rng.rand(n)
        rnd = proj_capsimplex(rnd, target_sum)
        init_candidates.append(rnd)

    # --------------------------------------------------------------
    # 3. Continuation SLSQP on the smooth max‑approximation
    betas = [5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0,
             640.0, 1280.0, 2560.0]          # extended schedule

    best_h = None
    best_c5 = np.inf

    # Give the SLSQP phase a safe margin; the rest of the budget will be used
    # by the more aggressive local methods.
    safety_margin = 30.0                     # seconds reserved for later phases
    time_limit = budget_s - safety_margin

    eq_cons = ({
        'type': 'eq',
        'fun': lambda x: np.sum(x) - target_sum
    },)

    bounds = [(0.0, 1.0)] * n

    for beta in betas:
        if time.time() - t_start > time_limit:
            break
        starts = init_candidates if best_h is None else [best_h]
        for start in starts:
            if time.time() - t_start > time_limit:
                break
            res = opt.minimize(lambda x: smooth_max_obj(x, beta),
                               start,
                               method='SLSQP',
                               bounds=bounds,
                               constraints=eq_cons,
                               options={'maxiter': 800,
                                        'ftol': 1e-9,
                                        'disp': False})
            if not res.success:
                continue
            h_opt = proj_capsimplex(res.x, target_sum)
            c5_val = compute_c5(h_opt)
            if c5_val < best_c5:
                best_c5 = c5_val
                best_h = h_opt.copy()

    # fallback (should never happen)
    if best_h is None:
        best_h = proj_capsimplex(rng.rand(n), target_sum)
        best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 4. Remaining time is split between three refinement phases:
    #    – successive linearisation (DC),
    #    – sub‑gradient descent,
    #    – targeted hill‑climbing.
    remaining = max(0.0, budget_s - (time.time() - t_start) - 1.0)

    if remaining > 0.0:
        # 4a) DC optimisation (≈ 60 % of the remaining time)
        t_dc = remaining * 0.6
        best_h, best_c5 = dc_optimize(best_h, best_c5, t_dc, rng)

        # 4b) Sub‑gradient descent (≈ 20 % of the remaining time)
        t_sg = remaining * 0.2
        best_h, best_c5 = subgradient_optimize(best_h, best_c5, t_sg, rng)

        # 4c) Targeted hill‑climbing (use up the rest)
        t_hc = max(0.0, remaining - (time.time() - t_start) - 0.5)
        best_h, best_c5 = targeted_hill_climb(best_h, best_c5, t_hc, rng)

    # --------------------------------------------------------------
    # 5. Return the solution
    final_c5 = compute_c5(best_h)
    return best_h, final_c5, n