"""
Hybrid optimizer for the step‑function problem.

The routine mixes three ideas:

1. **Projection onto the ℓ¹‑simplex** – we keep the total mass fixed
   at √(2 n) (the normalisation used by the evaluator).  All coordinates
   are kept non‑negative.

2. **Linear‑programming refinement** – given a current shape ``a`` we
   solve a small LP that *minimises* the maximal cross‑convolution
   ``(a * g)`` while keeping the ℓ¹‑norm of ``g`` equal to the target.
   The optimal ``g`` frequently lowers the true self‑convolution peak,
   so the current best sequence is replaced by that solution.

3. **Fast simulated‑annealing / gradient moves** – when the LP stops
   making progress we spend the remaining time performing cheap random
   mass‑transfer moves and a simple projected‑gradient step that pushes
   mass away from the current convolution peak.

All heavy work (FFT‑based convolution, simplex projection, LP building)
is written at top level; the main entry point is ``propose_candidate``.
A mixture of deterministic hill‑climbing at the end gives a final polish.
"""

import time
import math
import numpy as np
import scipy.linalg
import scipy.optimize

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x) = z}."""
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
    # enforce exact sum (tiny numerical errors)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full (zero‑padded) self‑convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _score(a: np.ndarray) -> float:
    """Fast surrogate for `evaluate_sequence`: 2·n·max(conv)/sum²."""
    total = a.sum()
    if total < 1e-12:
        return float('inf')
    conv = _max_convolution(a)
    m = conv.max()
    n = a.shape[0]
    return 2.0 * n * m / (total * total)


# ----------------------------------------------------------------------
def _solve_min_max_convolution(a: np.ndarray, target_sum: float):
    """
    Linear programme:
        minimise   M
        subject to A·g - M ≤ 0               (A is the a‑*‑g convolution matrix)
                    sum(g) = target_sum
                    g ≥ 0 , M ≥ 0
    Returns (g, M_opt) or (None, None) if the LP fails.
    """
    n = a.shape[0]
    # Build the convolution matrix A (shape (2n‑1, n))
    # Toeplitz with first column a padded by zeros and first row a[0] followed by zeros.
    c = np.concatenate([a, np.zeros(n - 1, dtype=np.float64)])
    r = np.concatenate([a[:1], np.zeros(n - 1, dtype=np.float64)])
    A = scipy.linalg.toeplitz(c, r)          # dense (2n‑1)×n matrix

    m_rows = 2 * n - 1

    # Append the variable M with coefficient –1 in every inequality.
    A_ub = np.hstack([A, -np.ones((m_rows, 1), dtype=np.float64)])
    b_ub = np.zeros(m_rows, dtype=np.float64)

    # Equality: sum(g) = target_sum
    A_eq = np.hstack([np.ones((1, n), dtype=np.float64), np.zeros((1, 1), dtype=np.float64)])
    b_eq = np.array([target_sum], dtype=np.float64)

    # Bounds: g_i ≥ 0, M ≥ 0
    bounds = [(0.0, None)] * n + [(0.0, None)]

    # Objective: minimise M  →  coefficients are 0 for g, 1 for M
    c_obj = np.zeros(n + 1, dtype=np.float64)
    c_obj[-1] = 1.0

    res = scipy.optimize.linprog(
        c=c_obj,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method='highs',
        options={'presolve': True, 'time_limit': 30.0}
    )
    if not res.success:
        return None, None
    g = res.x[:n]
    M_opt = res.x[-1]
    # Numerical drift – re‑project onto the simplex to keep the sum exact.
    g = _project_to_simplex(g, target_sum)
    return g, M_opt


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    The algorithm starts from the known best construction (if available), then
    repeatedly solves a linear programme that minimises the maximal cross‑convolution
    with the current iterate.  Whenever this yields an improvement in the true
    objective we replace the current point.  After the LP phase we spend the remaining
    time performing cheap simulated‑annealing / projected‑gradient moves and a final
    deterministic hill‑climb.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # keep a small safety margin

    # --------------------------------------------------------------
    # Problem size and initial point
    if 'height_sequence_1' in globals():
        a = np.asarray(height_sequence_1, dtype=float)
        n = a.size
        # perturb a bit to avoid exact stagnation
        a += np.random.randn(n) * (np.sqrt(2.0 * n) * 0.001)
        a = np.maximum(a, 0.0)
    else:
        n = 1800
        a = np.random.rand(n)

    target_sum = math.sqrt(2.0 * n)          # the normalising ℓ¹‑norm
    a = _project_to_simplex(a, target_sum)

    best_seq = a.copy()
    best_score = _score(a)
    print(f"[INIT] n={n}, initial_score={best_score:.6f}")

    # --------------------------------------------------------------
    # Phase 1 – linear‑programming refinement (fast, very few seconds)
    lp_iter = 0
    while time.time() < deadline - 8.0:      # reserve ~8 s for later phases
        g, M_opt = _solve_min_max_convolution(a, target_sum)
        if g is None:
            print("[LP] solver failed – exiting LP phase.")
            break
        cand_score = _score(g)
        lp_iter += 1
        print(f"[LP{lp_iter:03d}]  score={cand_score:.6f}   M_opt={M_opt:.6f}")

        if cand_score < best_score - 1e-12:
            best_seq = g.copy()
            best_score = cand_score
            a = g.copy()                     # continue from the improved point
        else:
            # No further improvement from the LP – stop this phase.
            break

        # A couple of tiny projected‑gradient steps to “smooth” the new point.
        for _ in range(3):
            conv = _max_convolution(a)
            k_max = int(np.argmax(conv))
            lo = max(0, k_max - (n - 1))
            hi = min(n - 1, k_max)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad = np.zeros_like(a)
            grad[idx] = 2.0 * a[k_max - idx]
            step = 0.02
            a_tmp = a - step * grad
            a_tmp = _project_to_simplex(a_tmp, target_sum)
            sc = _score(a_tmp)
            if sc < best_score:
                a = a_tmp
                best_seq = a_tmp.copy()
                best_score = sc
                print(f"   [GRAD] improved to {best_score:.6f}")

    # --------------------------------------------------------------
    # Phase 2 – cheap simulated‑annealing / random mass transfers
    iter_sa = 0
    while time.time() < deadline - 4.0:
        iter_sa += 1
        # simple temperature schedule (linear decay)
        T = max(0.01, 1.0 - iter_sa / 200_000.0)

        # ---- random mass‑transfer move ----
        i, j = np.random.choice(n, 2, replace=False)
        max_transfer = a[i] * min(0.4, T)    # bigger moves early, smaller later
        if max_transfer > 0.0:
            delta = np.random.rand() * max_transfer
            cand = a.copy()
            cand[i] -= delta
            cand[j] += delta
            cand_score = _score(cand)

            # Metropolis acceptance
            if cand_score < best_score:
                a = cand
                best_seq = cand.copy()
                best_score = cand_score
                print(f"[SA{iter_sa:06d}] new_best={best_score:.6f}")
            else:
                prob = math.exp((best_score - cand_score) / (T + 1e-12))
                if np.random.rand() < prob:
                    a = cand

        # ---- occasional projected‑gradient move ----
        if np.random.rand() < 0.25:
            conv = _max_convolution(a)
            k_max = int(np.argmax(conv))
            lo = max(0, k_max - (n - 1))
            hi = min(n - 1, k_max)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad = np.zeros_like(a)
            grad[idx] = 2.0 * a[k_max - idx]
            step = 0.005 * (1.0 - iter_sa / 200_000.0)
            a_tmp = a - step * grad
            a_tmp = _project_to_simplex(a_tmp, target_sum)
            sc = _score(a_tmp)
            if sc < best_score:
                a = a_tmp
                best_seq = a_tmp.copy()
                best_score = sc
                print(f"[GRAD{iter_sa:06d}] improved to {best_score:.6f}")

        # light progress report
        if iter_sa % 5000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iter_sa:06d}] elapsed={elapsed:.1f}s  cur={_score(a):.6f}  best={best_score:.6f}")

    # --------------------------------------------------------------
    # Phase 3 – deterministic hill‑climb (tiny transfers)
    for _ in range(3000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.003
        if eps <= 0.0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = _project_to_simplex(cand, target_sum)
        sc = _score(cand)
        if sc < best_score:
            best_seq = cand
            best_score = sc

    # --------------------------------------------------------------
    # Final verification with the official (clipping) evaluator
    final_score = evaluate_sequence(best_seq.tolist())
    total_time = time.time() - start_time
    print(f"[DONE] time={total_time:.1f}s  best_score={best_score:.6f}  final_score={final_score:.6f}")

    # Return a plain Python list (the harness expects this)
    return best_seq.tolist()