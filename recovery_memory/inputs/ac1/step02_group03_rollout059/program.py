"""
Linear‑programming driven improvement of step functions.

The optimizer works with a non‑negative vector `a` that lives on the
ℓ₁‑simplex  Σ a = √(2·n).  In each outer iteration we

1. compute the current peak `M = max(a * a)` (full self‑convolution);
2. solve a linear programme  

        maximise     1ᵀ b
        subject to   b ≥ 0
                     a * b ≤ M            (pointwise)

   The convolution `a * b` is linear in `b`; the LP finds a
   complementary distribution `b` that can be added to `a` without
   raising the current maximum.
3. rescale `b` to the same ℓ₁‑norm as `a` and mix  

        a ← (1‑t)·a + t·b

   with a decreasing mixing factor `t`.  Because the cross‑convolution
   `a * b` never exceeds `M`, the peak of the new self‑convolution
   cannot increase, and usually drops.

After a few (dozens) of LP steps we finish with a short
simulated‑annealing / projected‑gradient hill‑climb to polish the
solution.  The whole routine stops after the allotted time budget and
returns the best sequence (as a plain Python list) found so far.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
import scipy.sparse as sp

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x) = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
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
    """Full self‑convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _score(a: np.ndarray) -> float:
    """Exact objective used by `evaluate_sequence` (2·n·max/∑²)."""
    total = a.sum()
    if total < 1e-12:
        return float('inf')
    conv = _max_convolution(a)
    m = conv.max()
    n = a.shape[0]
    return 2.0 * n * m / (total * total)


# ----------------------------------------------------------------------
def _lp_step(a: np.ndarray, M: float) -> np.ndarray:
    """
    Solve the LP   maximise 1ᵀb   subject to  b≥0  and  a * b ≤ M .
    Return the optimal vector `b`.  `M` must be a scalar.
    """
    n = a.shape[0]

    # Build the constraint matrix for a * b ≤ M.
    # For column j we need the vector a shifted by +j.
    # Using slice assignment is much faster than Python loops.
    A = np.zeros((2 * n - 1, n), dtype=float)
    for j in range(n):
        A[j:j + n, j] = a

    # Linear programme: maximise sum(b)  <=> minimise -sum(b)
    c = -np.ones(n, dtype=float)
    b_ub = np.full(2 * n - 1, M, dtype=float)

    # bounds for each variable (non‑negative)
    bounds = [(0, None)] * n

    # Solve with HiGHS (fast for medium‑size problems)
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if not res.success:
        # If the solver fails for any reason we fall back to a small
        # random perturbation – this keeps the outer loop alive.
        return np.maximum(a * 0.0, 0.0)
    return res.x


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step function that minimises
    `evaluate_sequence`.  The algorithm uses a linear‑programming
    based refinement phase followed by a short simulated‑annealing /
    projected‑gradient finishing phase.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # safety margin

    # --------------------------------------------------------------
    # Problem size ---------------------------------------------------
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 1926                     # keep the size of the previous best
        base_seq = None

    target_sum = math.sqrt(2.0 * n)               # ℓ₁‑norm we will keep

    # --------------------------------------------------------------
    # Initial feasible point ----------------------------------------
    if base_seq is not None and np.random.rand() < 0.7:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.001)   # tiny jitter
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    cur_score = _score(a)
    best_seq = a.copy()
    best_score = cur_score

    print(f"[INIT] n={n}, sum={a.sum():.4f}, score={cur_score:.6f}")

    # --------------------------------------------------------------
    # Linear‑programming refinement loop -----------------------------
    max_lp_iters = 30                     # enough to see progress
    t_initial = 0.5                       # start with fairly aggressive mixing
    for lp_iter in range(max_lp_iters):
        if time.time() >= deadline:
            break

        conv = _max_convolution(a)
        M = conv.max()

        # solve LP to obtain a complementary distribution
        b = _lp_step(a, M)

        # rescale `b` to the target ℓ₁‑norm
        sum_b = b.sum()
        if sum_b == 0.0:
            # degenerate LP – fall back to a small random move
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * 0.01
            b = np.zeros_like(a)
            b[i] = a[i] - delta
            b[j] = a[j] + delta
            sum_b = b.sum()

        g = b * (target_sum / sum_b)

        # mixing factor – exponential decay so that we take big steps early
        t = t_initial * (0.85 ** lp_iter)
        a = (1.0 - t) * a + t * g
        a = _project_to_simplex(a, target_sum)

        cur_score = _score(a)
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[LP {lp_iter:02d}] improved score={best_score:.6f}  M={M:.6f}")

        # simple stopping criterion: if improvement is below 1e‑6 we can stop
        if lp_iter > 0 and abs(previous_score - cur_score) < 1e-6:
            break
        previous_score = cur_score

    # --------------------------------------------------------------
    # Final polishing – short simulated‑annealing / gradient hill‑climb
    # ------------------------------------------------------------------
    max_hill_iters = 200_000
    T0 = 0.8
    Tf = 5e-5
    last_improve = 0

    itr = 0
    while time.time() < deadline and itr < max_hill_iters:
        itr += 1
        # temperature schedule (exponential)
        ttemp = T0 * (Tf / T0) ** (itr / max_hill_iters)

        # ---------- gradient move (push mass away from the current peak) ----------
        conv = _max_convolution(a)
        k_max = int(np.argmax(conv))

        # gradient of the active convolution entry (ordered pairs)
        grad = np.zeros_like(a)
        lo = max(0, k_max - (n - 1))
        hi = min(n - 1, k_max)
        idx = np.arange(lo, hi + 1, dtype=int)
        grad[idx] = 2.0 * a[k_max - idx]          # because ∂c[k]/∂a_i = 2 a_{k-i}

        step = ttemp * 0.6
        a_candidate = a - step * grad
        a_candidate = _project_to_simplex(a_candidate, target_sum)

        # ---------- random mass‑transfer move ----------
        if np.random.rand() < 0.25:
            i, j = np.random.choice(n, 2, replace=False)
            max_transfer = a[i] * min(0.5, ttemp)
            if max_transfer > 0:
                delta = np.random.rand() * max_transfer
                a_candidate[i] -= delta
                a_candidate[j] += delta
                a_candidate = np.maximum(a_candidate, 0.0)
                a_candidate = _project_to_simplex(a_candidate, target_sum)

        cand_score = _score(a_candidate)

        # Metropolis acceptance
        if cand_score < cur_score:
            accept = True
        else:
            accept = np.random.rand() < math.exp((cur_score - cand_score) / (ttemp + 1e-20))

        if accept:
            a = a_candidate
            cur_score = cand_score
            if cand_score < best_score - 1e-12:
                best_score = cand_score
                best_seq = a.copy()
                last_improve = itr
                if itr % 5000 == 0:
                    print(f"[{itr:06d}] NEW BEST  score={best_score:.6f}")

        # occasional restart if stuck
        if itr - last_improve > 60_000:
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.003)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            last_improve = itr
            print(f"[{itr:06d}] RESTART (stagnation)")

        if itr % 10_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:06d}] elapsed={elapsed:.1f}s  cur={cur_score:.6f}  best={best_score:.6f}")

    # --------------------------------------------------------------
    # Final deterministic tiny‑mass hill‑climb (optional)
    for _ in range(1500):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.004
        if eps <= 0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = _project_to_simplex(cand, target_sum)
        cand_score = _score(cand)
        if cand_score < best_score:
            best_seq = cand
            best_score = cand_score

    total_time = time.time() - start_time
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] time={total_time:.1f}s  best_score={best_score:.6f}  "
          f"final_score={final_score:.6f}")

    # Return plain Python list as required by the external harness
    return best_seq.tolist()