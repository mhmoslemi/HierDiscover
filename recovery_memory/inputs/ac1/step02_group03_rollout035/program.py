"""
Propose a step‑function using a deterministic LP “boost” followed by a light
gradient‑based hill‑climb.

The algorithm works with the standard evaluation:
    score = 2·n·max(conv) / (sum(a)^2)      (conv = a * a)

Because we keep the ℓ₁‑norm ∑a = √(2 n), the score is exactly the maximal
convolution entry.  The goal is therefore to lower the peak of the
self‑convolution.

1.  Initialise a feasible a on the simplex (use the public
    ``height_sequence_1`` if it exists, otherwise a random point).

2.  Repeatedly solve a linear program:

        maximise    Σ b_j
        subject to  (a * b)_k ≤ M   for all k = 0 … 2 n‑2
                    b_j ≥ 0
                    b_j ≤ √(2 n)     (safety bound)

    where M = max(a * a).  The LP tells how much total mass can be added
    while keeping the *mixed* convolution a * b below the current peak.
    If the optimum sum Σb exceeds the current ℓ₁‑norm, we can shrink the
    peak: scale b to the original ℓ₁‑norm (factor α = S/Σb) and replace a
    by a convex combination (1‑t) a + t αb.  This strictly reduces the
    maximal convolution as long as Σb > S.

    The LP is solved with SciPy’s HiGHS interior‑point method; a dense
    constraint matrix of size (2 n‑1) × n is built from a at each step.
    Only a handful of LP calls are needed (usually < 10).

3.  After the LP phase we perform a cheap gradient hill‑climb.
    For the current peak index kₘₐₓ we compute the sub‑gradient
    ∂(a*a)ₖₘₐₓ/∂a = 2·a_{kₘₐₓ‑i} (restricted to valid i) and move a a
    small step opposite to it, projecting back onto the simplex.
    Accepted moves must lower the fast surrogate score
        σ(a) = max(conv(a)) .
    A few thousand such moves clean up residual irregularities.

The whole procedure respects the 1000 s budget, never returns a
non‑numeric or negative entry, and prints progress for monitoring.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, Σx = z}."""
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
    # tiny numerical correction
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _peak_score(a: np.ndarray) -> float:
    """Fast surrogate: the maximal convolution entry."""
    return float(_max_convolution(a).max())


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    Returns the best sequence found as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0           # a safety margin

    # ------------------------------------------------------------------
    # Problem size and initial feasible point
    if 'height_sequence_1' in globals():
        a = np.asarray(height_sequence_1, dtype=float)
        n = a.size
    else:
        n = 1926                     # fall‑back size used in the previous run
        a = np.random.rand(n)

    target_sum = math.sqrt(2.0 * n)
    a = _project_to_simplex(a, target_sum)

    cur_score = _peak_score(a)
    best_seq = a.copy()
    best_score = cur_score

    print(f"[START] n={n}, initial score={cur_score:.6f}")

    # ------------------------------------------------------------------
    # LP boosting phase (typically a few iterations are enough)
    max_lp_iters = 12
    mixing = 0.5                     # convex combination weight for new g

    for lp_it in range(1, max_lp_iters + 1):
        if time.time() > deadline:
            break

        # current peak value M = max(a*a)
        M = cur_score

        # Build dense A_ub where row k (0≤k<2n‑1) has a_i in column j if i+j=k
        rows = 2 * n - 1
        cols = n
        A = np.zeros((rows, cols), dtype=np.float64)
        for i in range(n):
            A[i:i + n, i] = a[i]          # a[i] contributes to rows i … i+n‑1

        b_ub = np.full(rows, M, dtype=np.float64)

        # Objective: maximise Σ b_j  (linprog minimises, so use -1)
        c = -np.ones(cols, dtype=np.float64)

        # Small upper bound prevents unbounded columns when a[i]==0
        ub = target_sum
        bounds = [(0.0, ub) for _ in range(cols)]

        # Solve the LP
        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})

        if res.status != 0:
            print(f"[LP {lp_it}] LP failed (status {res.status}), aborting LP phase.")
            break

        b_vec = res.x
        sum_b = b_vec.sum()

        # No possibility to increase total mass → stop the LP phase
        if sum_b <= target_sum * (1.0 + 1e-8):
            print(f"[LP {lp_it}] No improvement in ℓ₁‑norm (sum_b≈{sum_b:.6f}), stop.")
            break

        # Scale b back to the required ℓ₁‑norm
        scale = target_sum / sum_b
        g = b_vec * scale

        # New candidate by convex combination
        a_new = (1.0 - mixing) * a + mixing * g
        a_new = _project_to_simplex(a_new, target_sum)

        new_score = _peak_score(a_new)

        print(f"[LP {lp_it:02d}] sum_b={sum_b:.6f}, scale={scale:.6f}, "
              f"new_score={new_score:.6f}")

        # Accept if we made progress
        if new_score < cur_score - 1e-10:
            a = a_new
            cur_score = new_score
            if new_score < best_score:
                best_score = new_score
                best_seq = a.copy()
                print(f"[LP {lp_it:02d}]  *** NEW BEST (score={best_score:.6f}) ***")
        else:
            # If the convex step does not improve, fall back to using g directly
            a = g
            cur_score = _peak_score(a)
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.copy()
                print(f"[LP {lp_it:02d}]  *** NEW BEST VIA g (score={best_score:.6f}) ***")
        # occasional progress print
        elapsed = time.time() - start_time
        print(f"[LP {lp_it:02d}] elapsed={elapsed:.1f}s, cur_score={cur_score:.6f}")

    # ------------------------------------------------------------------
    # Light gradient‑based hill‑climb to clean up residual peaks
    grad_iters = 0
    max_grad_iters = 200_000
    temp0 = 0.8                # initial step scale
    while time.time() < deadline and grad_iters < max_grad_iters:
        grad_iters += 1
        # Temperature‑like decay
        t = temp0 * (1.0 - grad_iters / max_grad_iters)

        conv = _max_convolution(a)
        k_max = int(np.argmax(conv))

        # Sub‑gradient of the peak entry (ordered pair contribution)
        grad = np.zeros_like(a)
        lo = max(0, k_max - (n - 1))
        hi = min(n - 1, k_max)
        idx = np.arange(lo, hi + 1, dtype=int)
        grad[idx] = 2.0 * a[k_max - idx]        # derivative w.r.t. a[idx]

        step = t * 0.5
        a_candidate = a - step * grad
        a_candidate = _project_to_simplex(a_candidate, target_sum)

        cand_score = _peak_score(a_candidate)

        # Accept only if we improve (no Metropolis here – we already have a good point)
        if cand_score < cur_score - 1e-12:
            a = a_candidate
            cur_score = cand_score
            if cand_score < best_score:
                best_score = cand_score
                best_seq = a.copy()
                print(f"[GRAD {grad_iters:06d}] NEW BEST score={best_score:.6f}")

        # Light progress output
        if grad_iters % 20_000 == 0:
            elapsed = time.time() - start_time
            print(f"[GRAD {grad_iters:06d}] elapsed={elapsed:.1f}s, cur={cur_score:.6f}, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final verification with the official evaluator
    total_time = time.time() - start_time
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] time={total_time:.1f}s, best_score={best_score:.6f}, final_score={final_score:.6f}")

    return best_seq.tolist()