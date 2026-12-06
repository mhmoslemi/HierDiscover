"""
Optimisation via an alternating linear‑program (LP) step and a projected
sub‑gradient refinement.  For a fixed length we repeatedly
  1. compute M = max(conv(a,a))
  2. solve max 1ᵀb  s.t. b ≥ 0 , conv(a,b) ≤ M
  3. move a towards the normalised solution b (convex combination)
     while the maximal convolution does not increase.
  4. after a limited number of LP steps run a cheap projected sub‑gradient
     descent to polish the result.
The algorithm works on the probability simplex (sum = 1) – the evaluation
function is scale‑invariant – and is applied to several
lengths.  The best sequence found before the time limit is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v):
    """Project vector v onto {x | x_i ≥ 0, sum x_i = 1}."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # descending
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    rho = np.where(u - cssv / ind > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast evaluation of the objective for a probability vector
# ----------------------------------------------------------------------
def _score_of(a):
    """Return the evaluation score for a (sum assumed > 0)."""
    a = np.clip(a, 0.0, 1000.0)
    s = a.sum()
    if s < 0.01:
        return float('inf')
    M = np.convolve(a, a).max()
    return float(2.0 * len(a) * M / (s * s))


# ----------------------------------------------------------------------
# One LP move: maximise sum(b) under the current bound M
# ----------------------------------------------------------------------
def _lp_step(a, M):
    """Solve max sum(b) s.t. b ≥ 0, conv(a,b) ≤ M."""
    n = len(a)
    rows = 2 * n - 1
    # build matrix A where (A @ b)_k = (a * b)_k
    A = np.zeros((rows, n), dtype=np.float64)
    for i in range(n):
        A[i:i + n, i] = a
    c = -np.ones(n)                     # minimise -sum(b)
    b_ub = np.full(rows, M, dtype=np.float64)
    bounds = [(0, None)] * n
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
# Phase 1 – LP driven descent
# ----------------------------------------------------------------------
def _lp_improve(a, deadline, max_iters=120):
    """Repeated LP moves that never increase the maximal convolution."""
    n = len(a)
    best_a = a.copy()
    best_score = _score_of(best_a)
    it = 0
    while time.time() < deadline and it < max_iters:
        M = np.convolve(a, a).max()
        b_opt = _lp_step(a, M)
        if b_opt is None:
            break
        sum_b = b_opt.sum()
        if sum_b <= 0:
            break
        g = b_opt / sum_b                      # normalised feasible direction
        # try a convex combination, shrinking the step if needed
        t = 0.5
        accepted = False
        for _ in range(10):
            a_new = (1.0 - t) * a + t * g
            new_score = _score_of(a_new)
            if new_score <= best_score * 1.000001:
                a = a_new
                accepted = True
                break
            t *= 0.5
        if not accepted:
            # direct move to g if it improves the score
            new_score = _score_of(g)
            if new_score < best_score:
                a = g
                accepted = True
            else:
                # random perturbation to get out of a flat region
                delta = 0.01 * (np.random.rand(n) - 0.5)
                a = a + delta
                a = np.maximum(a, 0.0)
                a = a / a.sum()
                accepted = True
        cur_score = _score_of(a)
        if cur_score < best_score:
            best_score = cur_score
            best_a = a.copy()
            print(f"[LP] n={n} it={it:3d} new best={best_score:.6f}")
        it += 1
    return best_a, best_score


# ----------------------------------------------------------------------
# Phase 2 – cheap projected sub‑gradient descent (polishing)
# ----------------------------------------------------------------------
def _subgradient_descent(a, deadline, max_iters=50000, eta0=0.5):
    """Projected sub‑gradient descent on max(conv(a,a))."""
    n = len(a)
    cur_score = _score_of(a)
    best_a = a.copy()
    best_score = cur_score
    no_improve = 0
    it = 0
    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))
        # sub‑gradient of the worst entry
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]
        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * g
        a_next = _simplex_projection(a_next)
        score = _score_of(a_next)
        if score < best_score:
            best_score = score
            best_a = a_next.copy()
            no_improve = 0
            print(f"[SG] n={n} it={it:5d} new best={best_score:.6f}")
        else:
            no_improve += 1
        a = a_next
        it += 1
        if no_improve >= 300:
            delta = 0.02 * (np.random.rand(n) - 0.5)
            a = a + delta
            a = np.maximum(a, 0.0)
            a = a / a.sum()
            no_improve = 0
    return best_a, best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """Search for a low‑score non‑negative step function."""
    np.random.seed(seed)
    start = time.time()
    deadline = start + float(budget_s) - 0.5      # safety margin
    overall_best_seq = None
    overall_best_score = float('inf')

    # lengths we try – 2000 is already good, larger sizes give a little more freedom
    lengths = [2000, 2500, 3000]

    for n in lengths:
        if time.time() >= deadline:
            break
        # initial vector – reuse the previously discovered construction if available
        if n == 2000 and 'height_sequence_1' in globals():
            a0 = np.array(height_sequence_1, dtype=float)
            if a0.size != n:
                if a0.size > n:
                    a0 = a0[:n]
                else:
                    a0 = np.pad(a0, (0, n - a0.size), mode='constant')
            a0 = a0 / a0.sum()
        else:
            a0 = np.random.rand(n)
            a0 = a0 / a0.sum()
        print(f"--- Optimising length {n} ---")

        # ---- Phase 1 : LP based improvement ---------------------------------
        phase1_deadline = deadline - 5.0   # keep a few seconds for polishing
        a_lp, score_lp = _lp_improve(a0, phase1_deadline, max_iters=120)
        if score_lp < overall_best_score:
            overall_best_score = score_lp
            overall_best_seq = a_lp.copy()
            print(f"LP phase best for n={n}: {score_lp:.6f}")

        # ---- Phase 2 : sub‑gradient polishing -------------------------------
        if time.time() < deadline:
            a_sg, score_sg = _subgradient_descent(
                a_lp, deadline, max_iters=20000, eta0=0.4
            )
            if score_sg < overall_best_score:
                overall_best_score = score_sg
                overall_best_seq = a_sg.copy()
                print(f"Sub‑gradient phase best for n={n}: {score_sg:.6f}")

        # early exit if we reach the target bound
        if overall_best_score < 1.503:
            print(f"Target reached: {overall_best_score:.6f}")
            break

    # fallback – should never happen
    if overall_best_seq is None:
        n = 2000
        overall_best_seq = np.full(n, 1.0 / n)
        overall_best_score = _score_of(overall_best_seq)

    print(f"Overall best score: {overall_best_score:.6f} "
          f"(length {len(overall_best_seq)})")
    return overall_best_seq.tolist()