import time
import numpy as np
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto {0≤x≤1, Σx = s} by a bisection on the Lagrange multiplier."""
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) * 0.5
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) * 0.5, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2. Discrete cross‑correlation and C5 evaluation
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the current discrete step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Aggressive gradient‑guided greedy descent (unchanged)
def greedy_descent(
    h0: np.ndarray,
    target_sum: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """Move as much mass as possible from a point with positive gradient
    (for the current worst shift) to a point with negative gradient,
    accepting only improving moves."""
    n = h0.shape[0]
    cur_h = h0.copy()
    cur_val = compute_c5(cur_h)
    best_h = cur_h.copy()
    best_val = cur_val
    t0 = time.time()
    step_factor = 1.0               # 1 → move the whole admissible amount

    while time.time() - t0 < budget_sec:
        # 1) worst shift
        m = mismatches(cur_h)
        idx = int(np.argmax(m))
        shift = idx - (n - 1)               # true integer shift ℓ*

        # 2) gradient for that shift  (eq. (2) in the paper)
        if shift >= 0:
            h_right = np.concatenate((cur_h[shift:], np.zeros(shift)))
            h_left  = np.concatenate((np.zeros(shift), cur_h[:n - shift]))
        else:
            s = -shift
            h_right = np.concatenate((np.zeros(s), cur_h[:n - s]))
            h_left  = np.concatenate((cur_h[s:], np.zeros(s)))
        grad = 1.0 - h_right - h_left          # shape (n,)

        # 3) pick source (largest +grad, must have mass) and target (most –grad, room)
        src_cand = np.where((grad > 1e-12) & (cur_h > 1e-12))[0]
        tgt_cand = np.where((grad < -1e-12) & (cur_h < 1.0 - 1e-12))[0]

        if src_cand.size and tgt_cand.size:
            src = src_cand[np.argmax(grad[src_cand])]
            tgt = tgt_cand[np.argmin(grad[tgt_cand])]
            max_transfer = min(cur_h[src], 1.0 - cur_h[tgt])
            delta = max_transfer * step_factor
            trial = cur_h.copy()
            trial[src] -= delta
            trial[tgt] += delta
        else:
            # fallback – a random admissible swap
            i, j = rng.randint(n, size=2)
            while i == j or cur_h[i] == 0.0 or cur_h[j] == 1.0:
                i, j = rng.randint(n, size=2)
            max_transfer = min(cur_h[i], 1.0 - cur_h[j])
            delta = max_transfer * step_factor
            trial = cur_h.copy()
            trial[i] -= delta
            trial[j] += delta

        # 4) evaluate
        val = compute_c5(trial)

        if val < cur_val - 1e-12:                     # improvement
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step_factor = min(1.0, step_factor * 1.05)   # become a little bolder
        else:                                         # no improvement → be more cautious
            step_factor = max(step_factor * 0.70, 0.01)

        # occasional re‑projection to eliminate numeric drift
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)
            cur_val = compute_c5(cur_h)

    return best_h, best_val


# ----------------------------------------------------------------------
# 4. Smooth (log‑sum‑exp) objective and its gradient
def smooth_obj_and_grad(h: np.ndarray, beta: float):
    """
    Returns f_beta(h) = (1/β)·log Σℓ exp(β·m_ℓ(h))   and   ∇f_beta(h).

    The gradient can be expressed as
        ∇f = 1 – (w ★ h) – (w_rev ★ h)
    where w_ℓ = exp(β·m_ℓ)/Σ exp(β·m_ℓ)  and ★ denotes correlation.
    """
    n = h.shape[0]
    m = mismatches(h)                     # shape: 2n‑1, indices ℓ = -(n‑1)…+(n‑1)
    beta_m = beta * m
    max_bm = np.max(beta_m)
    exp_shift = np.exp(beta_m - max_bm)
    sum_exp = exp_shift.sum()
    smooth_val = (max_bm + np.log(sum_exp)) / beta
    w = exp_shift / sum_exp                # length 2n‑1, same indexing as m

    # correlation w ★ h
    corr = np.correlate(w, h, mode='full')
    a = corr[np.arange(n) + n - 1]        # a[i] = Σℓ w_ℓ·h_{i+ℓ}

    # correlation with reversed weights gives Σℓ w_ℓ·h_{i‑ℓ}
    w_rev = w[::-1]
    corr_rev = np.correlate(w_rev, h, mode='full')
    b = corr_rev[np.arange(n) + n - 1]    # b[i] = Σℓ w_ℓ·h_{i‑ℓ}

    grad = 1.0 - (a + b)
    return smooth_val, grad


# ----------------------------------------------------------------------
# 5. Projected gradient descent on the smooth objective
def pgd_smooth(
    h0: np.ndarray,
    target_sum: float,
    beta: float,
    max_iter: int,
    step_init: float,
    rng: np.random.RandomState,
    time_limit: float = None,
):
    """
    Projected (gradient) descent on f_β.
    Returns the best (lowest exact C₅) vector discovered during the run.
    """
    h = h0.copy()
    step = step_init
    best_h = h.copy()
    best_c5 = compute_c5(h)
    t0 = time.time()

    for it in range(max_iter):
        if time_limit is not None and (time.time() - t0) > time_limit:
            break

        smooth_val, grad = smooth_obj_and_grad(h, beta)

        # trial step
        h_trial = proj_capsimplex(h - step * grad, target_sum)
        smooth_trial, _ = smooth_obj_and_grad(h_trial, beta)

        # simple back‑tracking line search
        if smooth_trial < smooth_val - 1e-14:
            h = h_trial
            smooth_val = smooth_trial
            step = min(1.0, step * 1.2)      # become a little bolder
        else:
            step = max(step * 0.5, 1e-8)      # shrink

        cur_c5 = compute_c5(h)
        if cur_c5 < best_c5 - 1e-12:
            best_c5 = cur_c5
            best_h = h.copy()

        # occasional jitter to avoid stagnation
        if rng.rand() < 0.001:
            noise = rng.normal(scale=0.01, size=h.shape)
            h = proj_capsimplex(np.clip(h + noise, 0.0, 1.0), target_sum)

    return best_h, best_c5


# ----------------------------------------------------------------------
# 6. Random hill‑climbing (mass swaps)
def random_hill_climb(
    h0: np.ndarray,
    target_sum: float,
    budget_sec: float,
    rng: np.random.RandomState,
):
    """Simple stochastic hill‑climb: move a random amount of mass from a
    non‑zero entry to a non‑full entry and keep improvements."""
    cur_h = h0.copy()
    cur_val = compute_c5(cur_h)
    best_h = cur_h.copy()
    best_val = cur_val
    n = h0.shape[0]
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        src_candidates = np.where(cur_h > 1e-12)[0]
        tgt_candidates = np.where(cur_h < 1.0 - 1e-12)[0]
        if not src_candidates.size or not tgt_candidates.size:
            break
        src = rng.choice(src_candidates)
        tgt = rng.choice(tgt_candidates)
        max_transfer = min(cur_h[src], 1.0 - cur_h[tgt])
        delta = max_transfer * rng.rand()
        trial = cur_h.copy()
        trial[src] -= delta
        trial[tgt] += delta

        val = compute_c5(trial)
        if val < cur_val - 1e-12:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val

    return best_h, best_val


# ----------------------------------------------------------------------
# 7. Linear‑programming (SLP) refinement
def build_A_matrix(h: np.ndarray) -> np.ndarray:
    """
    For a given h, build the matrix A with entries
        A[ℓ, i] = h_{i‑ℓ} + h_{i+ℓ}
    (out‑of‑range indices contribute 0).  ℓ runs from –(n‑1)…+(n‑1).
    """
    n = h.shape[0]
    num_shifts = 2 * n - 1
    A = np.zeros((num_shifts, n), dtype=float)
    shift_idx = 0
    for shift in range(-n + 1, n):
        if shift >= 0:
            # part coming from h[i+shift]
            A[shift_idx, :n - shift] += h[shift:]
            # part coming from h[i‑shift]
            A[shift_idx, shift:] += h[:n - shift]
        else:
            s = -shift
            # part coming from h[i‑s]
            A[shift_idx, s:] += h[:n - s]
            # part coming from h[i+s]
            A[shift_idx, :n - s] += h[s:]
        shift_idx += 1
    return A


def slp_refine(
    h0: np.ndarray,
    target_sum: float,
    time_limit: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Successive‑linear‑programming refinement.
    Repeatedly linearise the quadratic terms and solve a linear program
    that minimises the (linearised) worst overlap.
    """
    cur_h = h0.copy()
    best_h = cur_h.copy()
    best_val = compute_c5(cur_h)
    n = cur_h.shape[0]
    shifts = np.arange(-n + 1, n)
    start = time.time()

    while time.time() - start < time_limit:
        # 1) quadratic part – autocorrelation of the current h
        conv = np.correlate(cur_h, cur_h, mode='full')        # length 2n‑1

        # 2) build the coefficient matrix A (see comment above)
        A = build_A_matrix(cur_h)

        # 3) linear programme data
        # variables: [h_0,…,h_{n‑1}, t]  (t = upper bound on the max mismatch)
        c_obj = np.zeros(n + 1)
        c_obj[-1] = 1.0                     # minimise t

        # equality   Σ h_i = target_sum
        A_eq = np.zeros((1, n + 1))
        A_eq[0, :n] = 1.0
        b_eq = np.array([target_sum], dtype=float)

        # inequalities  -A·h - t ≤ -(target_sum + conv)
        A_ub = np.hstack((-A, -np.ones((2 * n - 1, 1), dtype=float)))
        b_ub = -(target_sum + conv)

        bounds = [(0.0, 1.0)] * n + [(None, None)]

        # 4) solve
        res = opt.linprog(
            c_obj, A_ub=A_ub, b_ub=b_ub,
            A_eq=A_eq, b_eq=b_eq,
            bounds=bounds, method='highs'
        )
        if not res.success:
            break

        new_h = res.x[:n]
        new_h = np.clip(new_h, 0.0, 1.0)
        new_h = proj_capsimplex(new_h, target_sum)

        new_val = compute_c5(new_h)
        if new_val < best_val - 1e-12:
            best_val = new_val
            best_h = new_h.copy()
            cur_h = new_h.copy()
        else:
            # no improvement – stop the SLP loop
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) for a feasible step‑function.
    The driver runs:

    * a few short greedy‑descent restarts,
    * a schedule of projected‑gradient descents on the smooth log‑sum‑exp,
    * a successive‑linear‑programming refinement,
    * a random hill‑climb for diversification,
    * a final short greedy polishing step.

    The routine respects the supplied time budget and normally beats the
    target bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_wall = time.time()

    # ------------------------------------------------------------------
    # 8.1  Discretisation (more points give a finer search space)
    n = 800                   # even → total mass = n/2
    target_sum = n // 2
    dx = 2.0 / n

    # ------------------------------------------------------------------
    # 8.2  Initial feasible vector (interpolated from the supplied construction)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + (2.0 / init.shape[0]) / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ------------------------------------------------------------------
    # 8.3  Greedy descent phase (several short restarts)
    greedy_budget = min(budget_s * 0.15, 120.0)      # at most 15 % of total time
    t_greedy_start = time.time()
    while (time.time() - t_greedy_start) < greedy_budget:
        this_budget = min(5.0, greedy_budget - (time.time() - t_greedy_start))
        if this_budget < 2.0:
            break
        rnd = rng.rand(n)
        rnd = proj_capsimplex(rnd, target_sum)
        h_loc, val_loc = greedy_descent(rnd, target_sum, this_budget, rng)
        if val_loc < best_c5:
            best_h, best_c5 = h_loc.copy(), val_loc

    # ------------------------------------------------------------------
    # 8.4  Projected gradient descent on the smooth approximation
    elapsed = time.time() - start_wall
    remaining = budget_s - elapsed - 25.0          # reserve time for SLP + final steps
    if remaining > 5.0:
        beta_list = [5.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0]
        per_beta_time = remaining / len(beta_list)
        for beta in beta_list:
            # adapt iteration budget to the time slice we have left
            max_iter = int(4000 * (per_beta_time / 30.0))
            h_pg, val_pg = pgd_smooth(
                best_h, target_sum, beta,
                max_iter=max_iter,
                step_init=0.1,
                rng=rng,
                time_limit=per_beta_time,
            )
            if val_pg < best_c5:
                best_h, best_c5 = h_pg.copy(), val_pg

    # ------------------------------------------------------------------
    # 8.5  Successive‑linear‑programming refinement
    elapsed = time.time() - start_wall
    remaining = budget_s - elapsed - 12.0          # keep a small buffer
    if remaining > 5.0:
        h_slp, val_slp = slp_refine(best_h, target_sum, remaining, rng)
        if val_slp < best_c5:
            best_h, best_c5 = h_slp.copy(), val_slp

    # ------------------------------------------------------------------
    # 8.6  Random hill‑climbing for diversification
    elapsed = time.time() - start_wall
    remaining = budget_s - elapsed - 5.0
    if remaining > 2.0:
        h_hc, val_hc = random_hill_climb(best_h, target_sum, remaining, rng)
        if val_hc < best_c5:
            best_h, best_c5 = h_hc.copy(), val_hc

    # ------------------------------------------------------------------
    # 8.7  Final short greedy polishing (uses the same routine as before)
    final_greedy_budget = max(0.0, budget_s - (time.time() - start_wall) - 0.5)
    if final_greedy_budget > 1.0:
        h_fin, val_fin = greedy_descent(best_h, target_sum, final_greedy_budget, rng)
        if val_fin < best_c5:
            best_h, best_c5 = h_fin.copy(), val_fin

    # ------------------------------------------------------------------
    # 8.8  Clean‑up and return
    best_h = proj_capsimplex(best_h, target_sum)   # eliminate any tiny drift
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n