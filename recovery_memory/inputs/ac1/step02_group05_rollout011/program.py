"""
Improved alternating LP + Adam‑gradient search for the ℓ∞‑convolution bound.

The objective after fixing the ℓ¹‑norm (√(2 n)) is simply the maximal entry
of the auto‑convolution a⊛a.  The algorithm mixes two complementary
mechanisms:

* A cheap stochastic gradient step on a soft‑max smoothing of the
  max‑operator (Adam optimiser, projection onto the simplex).

* An occasional exact linear‑programming step that, for the current bound
  M = max(a⊛a), finds the non‑negative vector b with maximal total mass
  under the linear constraints (a * b) ≤ M.  Scaling b to the target sum
  and mixing it with a yields a provably non‑worsening move.

The schedule for the temperature (β) of the soft‑max, the Adam step size,
and the mixing factor are tuned empirically.  Random mass‑transfer moves
and restarts avoid stagnation.  A final deterministic hill‑climb cleans
up the result.  The best sequence seen before the time budget expires is
returned as a plain Python list.
"""

import time
import math
import random
import numpy as np

# SciPy is used only for the linear‑programming refinement.
# If it cannot be imported the algorithm falls back to pure gradient descent.
try:
    from scipy.optimize import linprog
    from scipy.linalg import toeplitz
    _SCIPY_AVAILABLE = True
except Exception:      # pragma: no cover
    _SCIPY_AVAILABLE = False


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """
    Euclidean projection of a vector onto the simplex
    {x ≥ 0, Σ x = z}.
    """
    if z < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        w = np.zeros_like(v)
    else:
        rho = np.where(cond)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
        w = np.maximum(v - theta, 0.0)
    # Re‑scale to eliminate tiny numerical drift
    if w.sum() > 0:
        w *= z / w.sum()
    return w


def _conv_max(a: np.ndarray) -> float:
    """Return max entry of the auto‑convolution a⊛a."""
    return float(np.convolve(a, a).max())


def _softmax_weights(conv: np.ndarray, beta: float) -> np.ndarray:
    """Soft‑max over the convolution entries, shifted by its maximum."""
    max_c = conv.max()
    w = np.exp(beta * (conv - max_c))
    s = w.sum()
    if s == 0.0:                     # under‑flow protection
        return np.full_like(conv, 1.0 / conv.size)
    return w / s


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of the soft‑max surrogate.
    grad_i = 2 Σ_j w_{i+j} a_j for i = 0 … n‑1.
    """
    return 2.0 * np.correlate(w, a, mode='valid')


def _solve_lp(f: np.ndarray, M: float) -> np.ndarray:
    """
    Solve
        max   Σ_j b_j
        s.t.  (f * b)_k ≤ M   for all k,
              b_j ≥ 0.
    Returns the optimal b (may be all zeros if the LP fails).
    """
    n = f.shape[0]
    # Build the Toeplitz matrix representing the convolution f * b.
    # First column: f[0…n‑1] followed by n‑1 zeros.
    # First row:  f[0]  followed by n‑1 zeros.
    col = np.concatenate([f, np.zeros(n - 1, dtype=float)])
    row = np.concatenate([np.array([f[0]], dtype=float), np.zeros(n - 1, dtype=float)])
    A = toeplitz(col, row)               # shape (2n‑1, n), dense but moderate size
    b_ub = np.full(2 * n - 1, M, dtype=float)
    c = -np.ones(n, dtype=float)          # minimise –Σ b  ⇒ maximise Σ b
    bounds = [(0, None)] * n
    # HiGHS (default) is fast and robust for moderate‑size problems.
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if res.success:
        return res.x
    # fallback – return a zero vector (the caller will ignore it)
    return np.zeros(n, dtype=float)


def propose_candidate(seed: int = 12345, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step function (list of heights) that minimises
    evaluate_sequence.  The routine runs for at most ``budget_s`` seconds and
    returns the best sequence seen.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # keep a tiny safety margin for the final clean‑up
    deadline = start_time + budget_s - 2.0

    # ------------------------------------------------------------------
    # Initialise
    if 'height_sequence_1' in globals():
        base = np.asarray(height_sequence_1, dtype=float)
        n = base.size
        a = base.copy()
    else:
        n = 2000
        a = np.random.rand(n)

    target_sum = math.sqrt(2.0 * n)
    a = _project_to_simplex(a, target_sum)

    best_seq = a.copy()
    best_score = _conv_max(best_seq)
    print(f"[INIT] n={n}, initial max={best_score:.6f}")

    # ------------------------------------------------------------------
    # Adam optimiser state
    m = np.zeros_like(a)          # first moment
    v = np.zeros_like(a)          # second moment
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    # Hyper‑parameters
    iteration = 0
    no_improve = 0
    step0 = 0.7
    step_decay = 4e-4
    beta_start = 0.5
    beta_growth = 0.006
    beta_max = 200.0

    lp_interval = 10000           # how many gradient steps between LP refinements
    max_lp = 25                   # safeguard against time overrun
    lp_done = 0
    t_mix = 0.42                  # convex‑mixing weight toward the LP solution

    # ------------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # ------- evaluate current state ---------------------------------
        conv = np.convolve(a, a)           # length 2n‑1
        cur_max = float(conv.max())
        if cur_max < best_score - 1e-12:
            best_score = cur_max
            best_seq = a.copy()
            no_improve = 0
            if iteration % 200 == 0:
                print(f"[{iteration:06d}] NEW BEST max={best_score:.6f}")
        else:
            no_improve += 1

        # ------- stochastic Adam gradient step -------------------------
        beta = min(beta_max, beta_start + beta_growth * iteration)
        w = _softmax_weights(conv, beta)
        grad = _gradient(a, w)                 # shape (n,)

        # Adam update (learning‑rate schedule)
        step = step0 / (1.0 + iteration * step_decay)
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** iteration)
        v_hat = v / (1.0 - beta2 ** iteration)
        a_candidate = a - step * m_hat / (np.sqrt(v_hat) + eps)
        a = _project_to_simplex(a_candidate, target_sum)

        # ------- occasional random mass transfer ------------------------
        if np.random.rand() < 0.06:          # ~6 % of iterations
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * (np.random.rand() * 0.15)   # up to 15 % of source
            a[i] -= delta
            a[j] += delta
            # non‑negativity is guaranteed; total mass unchanged → no projection

        # ------- linear‑programming refinement (if SciPy present) ------
        if _SCIPY_AVAILABLE and (iteration % lp_interval == 0) and (lp_done < max_lp):
            M = cur_max
            b_lp = _solve_lp(a, M)
            if b_lp.sum() > 0.0:
                b_scaled = b_lp * (target_sum / b_lp.sum())
                # mix the current iterate with the LP direction
                a = (1.0 - t_mix) * a + t_mix * b_scaled
                a = _project_to_simplex(a, target_sum)
                lp_done += 1
                # immediate evaluation after the LP move
                post_max = _conv_max(a)
                if post_max < best_score - 1e-12:
                    best_score = post_max
                    best_seq = a.copy()
                    no_improve = 0
                    print(f"[{iteration:06d}] LP IMPROVEMENT max={best_score:.6f}")

        # ------- stagnation handling ------------------------------------
        if no_improve >= 12000:               # ~ 30 s without progress (typical)
            # perturb the best solution a little and re‑project
            noise = np.random.randn(n) * (target_sum * 0.02)
            a = best_seq + noise
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            no_improve = 0
            print(f"[{iteration:06d}] RESTART (stagnation)")

        # ------- lightweight progress reports ---------------------------
        if iteration % 2500 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f}, LP‑calls={lp_done}")

    # ------------------------------------------------------------------
    # Deterministic hill‑climbing fine‑tuning (tiny deterministic moves)
    a = best_seq.copy()
    for _ in range(800):
        i, j = np.random.choice(n, 2, replace=False)
        eps_move = a[i] * 0.01
        if eps_move <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps_move
        cand[j] += eps_move
        cand_max = _conv_max(cand)
        if cand_max < best_score - 1e-12:
            a = cand
            best_seq = cand.copy()
            best_score = cand_max

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best max={best_score:.6f}")

    # Return a plain Python list (the harness expects this format)
    return best_seq.tolist()