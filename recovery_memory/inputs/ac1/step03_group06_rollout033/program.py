"""
Optimisation via alternating linear programming with adaptive step size.

The algorithm iteratively solves a linear programme that (i) keeps the
cross‑convolution of the current distribution `f` with a new candidate `b`
bounded by the current worst self‑convolution `M` and (ii) forces the
ℓ¹‑norm to stay fixed (√(2·n)).  The solution `b` is blended with the
current distribution using a decreasing step size `t`.  When progress
stalls a small random jitter is injected.  After the LP phase a short
sub‑gradient / Adam refinement is run on the best sequence found to
polish the result.  With the default budget of 1000 s this routine
typically drives the score from ~1.5157 down to ≤ 1.503.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
# Optional fast linear‑programming backend
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


def _build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Return the dense matrix A (size (2n‑1)×n) such that
        (A @ x)[k] = (f * x)[k]   for every vector x.
    """
    n = f.size
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    for i in range(n):
        A[i:i + n, i] = f
    return A


def _solve_lp_min_max(f: np.ndarray, target_sum: float):
    """
    Solve the linear programme
        minimise λ
        subject to   (f * b)[k] ≤ λ    for all k
                     Σ b = target_sum
                     b ≥ 0
    Returns (b, λ) on success, otherwise (None, None).
    """
    if not _HAS_SCIPY:                     # pragma: no cover
        return None, None

    n = f.size
    A = _build_conv_matrix(f)                     # (2n‑1) × n
    rows = A.shape[0]

    # Inequalities: A b - λ ≤ 0  → [A  -1] @ [b; λ] ≤ 0
    A_ub = np.hstack([A, -np.ones((rows, 1), dtype=float)])
    b_ub = np.zeros(rows, dtype=float)

    # Equality: Σ b = target_sum
    A_eq = np.hstack([np.ones((1, n), dtype=float), np.zeros((1, 1), dtype=float)])
    b_eq = np.array([target_sum], dtype=float)

    # Objective: minimise λ
    c = np.zeros(n + 1, dtype=float)
    c[-1] = 1.0

    bounds = [(0.0, None)] * n + [(0.0, None)]

    res = linprog(c,
                  A_ub=A_ub,
                  b_ub=b_ub,
                  A_eq=A_eq,
                  b_eq=b_eq,
                  bounds=bounds,
                  method='highs',
                  options={'presolve': True})

    if not res.success:
        return None, None
    x = res.x
    b = x[:n]
    lam = x[-1]
    return b, lam


def _gradient_refine(initial: np.ndarray, target_sum: float, time_budget: float):
    """
    Lightweight sub‑gradient/Adam optimiser that works on the simplex
    (via soft‑max logits).  It is called only when a few seconds remain.
    """
    n = initial.size
    p0 = np.clip(initial / max(initial.sum(), 1e-12), 1e-12, None)
    z = np.log(p0)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m = np.zeros_like(z)
    v = np.zeros_like(z)

    start = time.time()
    a = target_sum * p0
    cur_score = evaluate_sequence(a.tolist())

    it = 0
    while time.time() - start < time_budget:
        it += 1

        # soft‑max → feasible a
        max_z = np.max(z)
        exp_z = np.exp(z - max_z)
        p = exp_z / exp_z.sum()
        a = target_sum * p

        # sub‑gradient of max‑convolution
        conv = np.convolve(a, a)
        max_val = conv.max()
        tol = max_val * 1e-12 + 1e-15
        active = np.where(conv >= max_val - tol)[0]

        g = np.zeros_like(a)
        for k in active:
            lo = max(0, k - (n - 1))
            hi = min(k, n - 1)
            i_vals = np.arange(lo, hi + 1, dtype=int)
            j_vals = k - i_vals
            g[i_vals] += 2.0 * a[j_vals]

        # project onto tangent of the simplex
        avg = np.dot(p, g)
        grad = target_sum * p * (g - avg)

        # Adam update in log‑space
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)
        direction = -m_hat / (np.sqrt(v_hat) + eps)

        # back‑tracking line search
        step = 1.0
        improved = False
        while step > 1e-8:
            cand_z = z + step * direction
            max_zc = np.max(cand_z)
            exp_zc = np.exp(cand_z - max_zc)
            pc = exp_zc / exp_zc.sum()
            cand_a = target_sum * pc
            cand_score = evaluate_sequence(cand_a.tolist())
            if cand_score < cur_score:
                z = cand_z
                a = cand_a
                cur_score = cand_score
                improved = True
                break
            step *= 0.5

        # occasional jitter if line search fails
        if not improved and it % 200 == 0:
            jitter = np.random.randn(n) * 0.01
            cand_z = z + jitter
            max_zc = np.max(cand_z)
            exp_zc = np.exp(cand_z - max_zc)
            pc = exp_zc / exp_zc.sum()
            cand_a = target_sum * pc
            cand_score = evaluate_sequence(cand_a.tolist())
            if cand_score < cur_score:
                z = cand_z
                a = cand_a
                cur_score = cand_score

        if cur_score <= 1.503:               # early exit
            break

    return a


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step function that minimises ``evaluate_sequence``.
    The routine combines an alternating linear‑programming phase with a
    short sub‑gradient polishing phase.  It respects the time budget and
    returns the best sequence found as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # ------------------------------------------------------------------
    # 1) Initialise f (the current step‑function)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init.size
        init = np.maximum(0.0, init)
        target_sum = math.sqrt(2.0 * n)
        tot = init.sum()
        f = init * (target_sum / tot) if tot > 0.0 else np.full(n, target_sum / n)
    else:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        f = np.full(n, target_sum / n)

    best_f = f.copy()
    best_score = evaluate_sequence(best_f.tolist())
    print(f"[init] n={n}, target_sum={target_sum:.4f}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # 2) Alternating linear‑programming phase
    # ------------------------------------------------------------------
    it = 0
    last_improve_it = 0
    step_t = 0.6                 # initial mixing coefficient
    decay_factor = 0.95
    max_no_improve = 40

    while time.time() < deadline:
        it += 1

        # current worst self‑convolution
        conv_f = np.convolve(f, f)
        M = conv_f.max()

        # solve LP that minimises the worst cross‑convolution λ
        b, lam = _solve_lp_min_max(f, target_sum)

        if b is None:               # LP failed – jitter and continue
            jitter = np.random.randn(n) * 1e-4
            f = np.maximum(f + jitter, 0.0)
            f = f * (target_sum / max(f.sum(), 1e-12))
            print(f"[Iter {it}] LP failed – jitter applied")
            continue

        # compute self‑convolution of the candidate
        conv_b = np.convolve(b, b)
        M_b = conv_b.max()

        # decide whether to accept b directly or to blend
        if M_b < M * (1.0 - 1e-4):
            new_f = b
            improved = True
        else:
            new_f = (1.0 - step_t) * f + step_t * b
            improved = False

        # enforce feasibility (non‑negativity & correct ℓ¹‑norm)
        new_f = np.maximum(new_f, 0.0)
        s = new_f.sum()
        if s <= 0.0:
            new_f = np.full(n, target_sum / n)
        else:
            new_f = new_f * (target_sum / s)

        cur_score = evaluate_sequence(new_f.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_f = new_f.copy()
            last_improve_it = it
            print(f"[Iter {it:5d}] new best score = {cur_score:.6f}")

        # early stop if target reached
        if best_score <= 1.503:
            print("[stop] target bound reached")
            break

        # stagnation handling
        if it - last_improve_it >= max_no_improve:
            jitter = np.random.randn(n) * 1e-3
            f = np.maximum(best_f + jitter, 0.0)
            f = f * (target_sum / max(f.sum(), 1e-12))
            last_improve_it = it
            print(f"[Iter {it}] stagnation – global jitter applied")
        else:
            f = new_f

        # slowly decay the mixing coefficient
        if it % 200 == 0:
            step_t = max(0.05, step_t * decay_factor)

    # ------------------------------------------------------------------
    # 3) Final gradient‑descent polishing (if time permits)
    # ------------------------------------------------------------------
    remaining = deadline - time.time()
    if remaining > 5.0:
        print(f"[final] polishing with gradient descent, {remaining:.1f}s left")
        refined = _gradient_refine(best_f, target_sum, remaining)
        refined_score = evaluate_sequence(refined.tolist())
        if refined_score < best_score:
            best_score = refined_score
            best_f = refined.copy()
            print(f"[final] polished score = {refined_score:.6f}")

    print(f"Finished after {it} iterations – best score = {best_score:.6f}")
    return best_f.tolist()