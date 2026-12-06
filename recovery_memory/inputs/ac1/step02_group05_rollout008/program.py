"""
Propose a non‑negative step‑function (list of heights) that minimizes
``evaluate_sequence``.  

The algorithm works in three phases:

1. **Adam‑style gradient descent** on a soft‑max smoothed version of the
   ℓ∞‑convolution bound.  The iterate is projected onto the simplex
   {x≥0, Σx = √(2 n)} after every step.

2. **Linear‑programming refinement** (the “alternating LP’’ method from the
   paper).  With the current sequence *a* we solve
        maximize Σ b_j
        s.t. (a * b)_k ≤ M   for all k,
             b_j ≥ 0,
   where *M* is the present maximal self‑convolution value.
   The solution is scaled to the required ℓ¹‑norm and mixed with *a*.

3. **Final hill‑climbing** by tiny random mass‑transfer moves.

The routine respects the 1000 s budget, prints progress, and returns the
best sequence found as a plain Python list.
"""

import time
import math
import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import linprog

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """
    Euclidean projection of the vector *v* onto the simplex
    {x ≥ 0, Σ x = z}.  Returns a new ndarray of the same shape.
    """
    if z < 0:
        raise ValueError("Target sum must be non‑negative")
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
def propose_candidate(seed: int = 123, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises ``evaluate_sequence``.
    The function runs for at most ``budget_s`` seconds and returns the best
    sequence found (as a Python list of floats).
    """
    np.random.seed(seed)
    start_time = time.time()
    # reserve a couple of seconds for clean termination
    deadline = start_time + budget_s - 2.0

    # ------------------------------------------------------------------
    # 1. Initialise a base sequence
    if 'height_sequence_1' in globals():
        base = np.asarray(height_sequence_1, dtype=float)
    else:
        # fall back to a random start of moderate size
        base = np.random.rand(1800)

    n = base.shape[0]
    target_sum = math.sqrt(2.0 * n)

    # non‑negative and normalise to the prescribed ℓ¹‑norm
    base = np.maximum(base, 0.0)
    if base.sum() == 0.0:
        base[:] = 1.0
    a = base * (target_sum / base.sum())

    # ------------------------------------------------------------------
    # 2. Book‑keeping of the best solution seen so far
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # 3. Phase‑1 : Adam gradient descent on a soft‑max surrogate
    beta = 0.5                 # temperature for the soft‑max
    beta_inc = 0.001
    beta_max = 800.0
    step_alpha = 0.5           # base step size for Adam
    eps = 1e-8                 # numerical stability
    m = np.zeros_like(a)       # first moment
    v = np.zeros_like(a)       # second moment
    beta1 = 0.9
    beta2 = 0.999
    t_iter = 0
    grad_phase_end = start_time + budget_s * 0.55  # about half of the budget

    while time.time() < grad_phase_end:
        # convolution and current max
        conv = np.convolve(a, a)
        max_conv = conv.max()

        # update best if we improved
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            if best_score <= 1.503:
                print(f"[GRAD] early stop, reached target {best_score:.6f}")
                break

        # soft‑max weights over convolution entries
        beta = min(beta_max, beta + beta_inc)
        w = np.exp(beta * (conv - max_conv))
        w_sum = w.sum()
        if w_sum == 0.0:                     # under‑flow protection
            w = np.full_like(w, 1.0 / w.size)
        else:
            w /= w_sum

        # gradient of the smoothed max (valid for i = 0 … n‑1)
        grad = 2.0 * np.correlate(w, a, mode='valid')

        # Adam update
        t_iter += 1
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** t_iter)
        v_hat = v / (1.0 - beta2 ** t_iter)
        step = step_alpha / (np.sqrt(v_hat) + eps)

        a_candidate = a - step * m_hat
        a = _project_to_simplex(a_candidate, target_sum)

        # occasional random mass‑transfer move for exploration
        if np.random.rand() < 0.05:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * (np.random.rand() * 0.1)
            a[i] -= delta
            a[j] += delta
            a = _project_to_simplex(a, target_sum)

        # safety break if we are out of time
        if time.time() > deadline - 5:
            break

    # ------------------------------------------------------------------
    # 4. Phase‑2 : LP refinement (alternating maximisation)
    lp_iter = 0
    while time.time() < deadline:
        # current maximal convolution entry
        conv = np.convolve(a, a)
        M = conv.max()

        # build the Toeplitz matrix that maps b → a * b
        # first column = a followed by (n‑1) zeros, first row = a[0] then zeros
        first_col = np.concatenate((a, np.zeros(n - 1)))
        first_row = np.zeros(n)
        first_row[0] = a[0]
        A = toeplitz(first_col, first_row)          # shape (2n‑1, n)

        # Linear programme: maximise Σ b_j  ⇔  minimise −Σ b_j
        c = -np.ones(n)
        bounds = [(0.0, None)] * n
        b_ub = np.full(A.shape[0], M)

        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})
        if not res.success:
            # LP failed – fall back to a tiny random perturbation and continue
            print(f"[LP {lp_iter}] linprog failed, skipping")
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * 0.02
            a[i] -= delta
            a[j] += delta
            a = _project_to_simplex(a, target_sum)
            lp_iter += 1
            continue

        g0 = res.x
        sum_g0 = g0.sum()
        # Scale the LP solution to satisfy the ℓ¹‑norm constraint
        if sum_g0 == 0.0:
            g = np.random.rand(n)
            g = g * (target_sum / g.sum())
        else:
            g = g0 * (target_sum / sum_g0)

        # mix the new candidate with the current sequence
        # a large mixing factor early on, decreasing later
        t_mix = max(0.05, 0.3 * math.exp(-lp_iter / 400.0))
        a = (1.0 - t_mix) * a + t_mix * g
        a = _project_to_simplex(a, target_sum)

        # evaluate
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[LP {lp_iter:04d}] new best {best_score:.6f}")
            if best_score <= 1.503:
                print("[LP] reached target – terminating early")
                break

        lp_iter += 1
        # occasional random perturbation if we have been stuck for many LP steps
        if lp_iter % 250 == 0:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * 0.03
            a[i] -= delta
            a[j] += delta
            a = _project_to_simplex(a, target_sum)

        # time guard
        if time.time() > deadline - 5:
            break

    # ------------------------------------------------------------------
    # 5. Phase‑3 : deterministic hill‑climbing fine‑tuning
    a = best_seq.copy()
    for _ in range(800):
        i, j = np.random.choice(n, 2, replace=False)
        eps_move = a[i] * 0.015
        if eps_move <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps_move
        cand[j] += eps_move
        cand_score = evaluate_sequence(cand.tolist())
        if cand_score < best_score - 1e-14:
            a = cand
            best_seq = cand
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] time={total_time:.1f}s, best_score={best_score:.6f}")
    # Return plain Python list as required by the external harness
    return best_seq.tolist()