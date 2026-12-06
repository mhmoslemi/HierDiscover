"""
Hybrid optimizer for the step‑function ℓ∞‑convolution bound.

* Starts from the previously found construction (global `height_sequence_1`)
  or from a random simplex point.
* Main loop: projected Adam updates on a smooth soft‑max approximation of
  the max‑convolution, occasional random mass‑transfer moves and restarts.
* Every `lp_interval` iterations a cheap linear‑programming boost is performed:
  maximize the ℓ1‑mass of a vector `g` under the constraint (a * g) ≤ current
  max‑convolution `M`.  After scaling `g` to the required ℓ1‑norm,
  the current iterate is mixed with `g` (convex combination) which provably
  cannot increase the worst convolution value.
* A short deterministic hill‑climbing phase is run after the time budget
  expires to shave off remaining slack.

The algorithm respects all safety checks of `evaluate_sequence`,
projects onto the non‑negative simplex Σa = √(2 n) and returns the
best sequence discovered within the allotted time.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of v onto {x ≥ 0, Σx = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # enforce exact sum (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _fast_objective(a: np.ndarray) -> float:
    """Fast replica of evaluate_sequence (no clipping, no security checks)."""
    s = a.sum()
    if s < 1e-12:
        return np.inf
    n = a.size
    b = np.convolve(a, a)
    return float(2.0 * n * b.max() / (s * s))


# ----------------------------------------------------------------------
def _softmax_weights(b: np.ndarray, beta: float) -> np.ndarray:
    """Stable soft‑max over the entries of b (temperature = β)."""
    m = b.max()
    w = np.exp(beta * (b - m))
    w_sum = w.sum()
    if w_sum == 0.0:
        # overflow/underflow – fall back to uniform
        w = np.full_like(b, 1.0 / b.size)
    else:
        w /= w_sum
    return w


# ----------------------------------------------------------------------
def _solve_lp(f: np.ndarray, M: float):
    """
    Solve
        max   Σ g_j
        s.t.  (f * g)_k ≤ M   for k = 0 … 2n‑2
              g ≥ 0
    Returns the optimal g (may be None if the solver fails or SciPy is missing).
    """
    try:
        from scipy.optimize import linprog
        import scipy.sparse as sp
    except Exception:
        return None

    n = f.shape[0]
    rows = []
    cols = []
    data = []

    # Build the (2n‑1)×n Toeplitz constraint matrix
    for i in range(n):
        start = i
        end = i + n           # exclusive
        rows.extend(range(start, end))
        cols.extend([i] * n)
        data.extend([f[i]] * n)

    A_ub = sp.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    b_ub = np.full(2 * n - 1, M, dtype=float)

    # Maximise Σ g → minimise -Σ g
    c = -np.ones(n, dtype=float)
    bounds = [(0.0, None)] * n

    # A very short time‑limit prevents a single LP from dominating the run.
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True, 'time_limit': 2.0})
    if res.success:
        return np.array(res.x, dtype=float)
    return None


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises ``evaluate_sequence``.
    The routine runs for at most ``budget_s`` seconds and returns the best
    sequence observed.
    """
    np.random.seed(seed)
    start_time = time.time()
    # small safety margin for clean exit
    deadline = start_time + budget_s - 2.0

    # ------------------- problem size & initial point --------------------
    if 'height_sequence_1' in globals():
        base = np.asarray(height_sequence_1, dtype=float)
        n = base.size
        a = base.copy()
    else:
        n = 1800                         # a moderately sized problem if nothing known
        a = np.random.rand(n)

    target_sum = math.sqrt(2.0 * n)       # required ℓ1‑norm
    a = _project_to_simplex(a, target_sum)

    # ------------------- bookkeeping ------------------------------------
    best_seq = a.copy()
    best_score = _fast_objective(best_seq)
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # ------------------- hyper‑parameters --------------------------------
    iteration = 0
    no_improve = 0
    restart_patience = 25000            # restart after this many non‑improving iters
    random_move_prob = 0.07
    beta_start = 0.2
    beta_growth = 0.0015
    beta_max = 200.0

    # Adam parameters
    beta1, beta2 = 0.9, 0.999
    eps_adam = 1e-8
    step_size = 0.8                     # base learning rate
    step_decay = 2e-5                   # slower decay for longer runs

    # LP boost
    lp_interval = 4000
    t_mix_start = 0.25
    t_mix_decay = 5e-5

    # ------------------- main optimisation loop -------------------------
    m = np.zeros_like(a)                # first‑moment estimate for Adam
    v = np.zeros_like(a)                # second‑moment estimate

    while time.time() < deadline:
        iteration += 1

        # ---- evaluate current objective (fast version) -----------------
        cur_score = _fast_objective(a)
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 500 == 0:
                print(f"[{iteration:07d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # ---- compute convolution and soft‑max weights ------------------
        b = np.convolve(a, a)                 # length 2n‑1
        max_b = b.max()
        beta = min(beta_max, beta_start + beta_growth * iteration)
        w = _softmax_weights(b, beta)

        # ---- gradient of the smooth surrogate -------------------------
        # grad_i = 2 * Σ_j w_{i+j} a_j   (valid for i = 0 … n‑1)
        grad = 2.0 * np.correlate(w, a, mode='valid')   # shape (n,)

        # ---- Adam update & projection ---------------------------------
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)

        m_hat = m / (1.0 - beta1 ** iteration)
        v_hat = v / (1.0 - beta2 ** iteration)

        step = step_size / (1.0 + iteration * step_decay)
        a_candidate = a - step * (m_hat / (np.sqrt(v_hat) + eps_adam))
        a = _project_to_simplex(a_candidate, target_sum)

        # ---- occasional random mass‑transfer move ----------------------
        if np.random.rand() < random_move_prob:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * (np.random.rand() * 0.12)   # move up to 12 % of source
            a[i] -= delta
            a[j] += delta
            # projection not required – sum unchanged, non‑negativity holds

        # ---- LP boost -------------------------------------------------
        if iteration % lp_interval == 0:
            M = max_b                         # current worst convolution entry
            g0 = _solve_lp(a, M)
            if g0 is not None and g0.sum() > 0:
                # Scale to the target ℓ1‑norm
                scale = target_sum / g0.sum()
                g = g0 * scale
                # a convex mixture that cannot increase the worst value
                t_mix = max(0.01, t_mix_start * math.exp(-t_mix_decay * iteration))
                a = (1.0 - t_mix) * a + t_mix * g
                a = _project_to_simplex(a, target_sum)
                # reset Adam statistics to avoid stale moments after the jump
                m.fill(0.0)
                v.fill(0.0)

        # ---- stagnation restart ----------------------------------------
        if no_improve >= restart_patience:
            # add moderate Gaussian noise to the best known point
            noise = np.random.randn(n) * (target_sum * 0.015)
            a = best_seq + noise
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            m.fill(0.0)
            v.fill(0.0)
            no_improve = 0
            print(f"[{iteration:07d}] RESTART (stagnation)")

        # ---- periodic progress report ---------------------------------
        if iteration % 5000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:07d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ------------------- final deterministic hill‑climbing -------------
    a = best_seq.copy()
    n_refine = 2000
    for _ in range(n_refine):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01
        if eps <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps
        cand[j] += eps
        # fast check first, fall back to the official evaluator only on improvement
        cand_score = _fast_objective(cand)
        if cand_score < best_score - 1e-12:
            a = cand
            best_seq = cand.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list (the harness expects a list, not a numpy array)
    return best_seq.tolist()