"""
Multi‑stage search for a non‑negative step function that minimises
`evaluate_sequence`.  The algorithm mixes three complementary ideas:

1.  A long simulated‑annealing / projected‑gradient walk that
    preferentially moves mass out of the region which creates the current
    convolution peak (the most critical constraint).

2.  Every few‑tens‑of‑thousands of iterations an exact linear‑programming
    sub‑problem is solved:
        maximise Σ b   s.t.   b ≥ 0  and  f * b ≤ M,
    where M is the current maximal self‑convolution of f.
    The optimal partner `b` (scaled to the ℓ₁‑norm √(2 n)) is mixed back
    into the current point, which provably reduces the peak value.

3.  After the time budget expires a short deterministic hill‑climb
    polishing finishes the search.

All iterates stay on the simplex {x ≥ 0, Σx = √(2 n)}; the final
sequence is returned as a plain Python list.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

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
    # re‑normalise to eliminate tiny numerical drift
    s = w.sum()
    if s > 0:
        w *= z / s
    else:
        w[:] = z / n
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """
    Full self‑convolution a*a using a power‑of‑two FFT.
    Returns a 1‑D array of length 2*len(a)-1.
    """
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _score(a: np.ndarray) -> float:
    """Fast surrogate of `evaluate_sequence`: with the ℓ₁‑norm fixed it is just max(conv)."""
    total = a.sum()
    if total < 1e-12:
        return float('inf')
    return float(_max_convolution(a).max())


# ----------------------------------------------------------------------
def _lp_find_g(f: np.ndarray, M: float, target_sum: float):
    """
    Linear program: maximise Σ b  (i.e. minimise –Σ b)
    subject to b_i ≥ 0 and (f * b)[k] ≤ M for all k.
    The returned vector is already scaled to have ℓ₁‑norm = target_sum.
    Returns None if the LP fails.
    """
    n = f.shape[0]

    # Build a sparse Toeplitz‑like matrix that encodes the convolution constraints.
    rows, cols, data = [], [], []
    for k in range(2 * n - 1):
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        for i in range(lo, hi + 1):
            rows.append(k)
            cols.append(i)
            data.append(f[i])
    A_ub = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    b_ub = np.full(2 * n - 1, M, dtype=float)

    c = -np.ones(n)                     # minimise –sum(b)
    bounds = [(0, None)] * n

    # HiGHS is the default solver for SciPy ≥1.6; we give a modest time limit.
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True, 'time_limit': 8})
    except Exception:  # pragma: no cover
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                      method='highs')
    if not res.success:
        return None

    b = res.x
    s = b.sum()
    if s <= 0:
        return None
    scale = target_sum / s
    return b * scale


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.

    The algorithm consists of a long annealing walk with three kinds of
    moves (projected gradient, targeted mass‑transfer, random SA), periodic
    linear‑programming updates, and a final deterministic hill‑climb.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0      # safety margin

    # ------------------------------------------------------------------
    # Dimension (use previous construction if present)
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    target_sum = math.sqrt(2.0 * n)             # ℓ₁‑norm required by the evaluator

    # ------------------------------------------------------------------
    # Initialise a feasible point on the simplex
    if base_seq is not None and np.random.rand() < 0.8:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.001)   # tiny jitter
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    cur_score = _score(a)
    best_seq = a.copy()
    best_score = cur_score

    # ------------------------------------------------------------------
    # Simulated‑annealing schedule & move probabilities
    max_iters = 2_500_000
    T0 = 1.0
    Tf = 1e-6
    prob_grad = 0.35          # gradient step
    prob_target = 0.35        # targeted transfer
    # remaining probability → plain random mass‑transfer
    lp_interval = 150_000     # how often we solve the LP sub‑problem
    last_improve = 0
    itr = 0

    while time.time() < deadline and itr < max_iters:
        itr += 1
        # exponential temperature decay
        t = T0 * (Tf / T0) ** (itr / max_iters)

        # ------------------------------------------------------------------
        # Choose a move type
        r = np.random.rand()
        if r < prob_grad:
            # ---- projected gradient move ---------------------------------
            conv = _max_convolution(a)
            k_max = int(np.argmax(conv))

            grad = np.zeros_like(a)
            lo = max(0, k_max - (n - 1))
            hi = min(n - 1, k_max)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad[idx] = 2.0 * a[k_max - idx]

            step = t * 0.45
            a_candidate = a - step * grad
            a_candidate = _project_to_simplex(a_candidate, target_sum)

        elif r < prob_grad + prob_target:
            # ---- targeted mass transfer away from the active convolution ----
            conv = _max_convolution(a)
            k_max = int(np.argmax(conv))
            lo = max(0, k_max - (n - 1))
            hi = min(n - 1, k_max)
            region = np.arange(lo, hi + 1, dtype=int)

            # donor i inside the active region, weighted by its mass
            region_weights = a[region]
            if region_weights.sum() > 0:
                prob = region_weights / region_weights.sum()
                i = np.random.choice(region, p=prob)
            else:
                i = np.random.choice(region)

            # receiver j outside the region – prefer places with little mass
            outside = np.setdiff1d(np.arange(n), region, assume_unique=True)
            if outside.size == 0:
                continue
            recv_weights = 1.0 / (a[outside] + 1e-6)
            recv_weights /= recv_weights.sum()
            j = np.random.choice(outside, p=recv_weights)

            max_transfer = a[i] * min(0.5, t)
            if max_transfer <= 0:
                continue
            delta = max_transfer * np.random.rand()
            a_candidate = a.copy()
            a_candidate[i] -= delta
            a_candidate[j] += delta
            a_candidate = _project_to_simplex(a_candidate, target_sum)

        else:
            # ---- classic random mass‑transfer (SA) ----------------------
            i, j = np.random.choice(n, 2, replace=False)
            max_transfer = a[i] * min(0.5, t)
            if max_transfer <= 0:
                continue
            delta = np.random.rand() * max_transfer
            a_candidate = a.copy()
            a_candidate[i] -= delta
            a_candidate[j] += delta
            a_candidate = _project_to_simplex(a_candidate, target_sum)

        # ------------------------------------------------------------------
        cand_score = _score(a_candidate)

        # ---- Metropolis acceptance -----------------------------------------
        if cand_score < cur_score:
            accept = True
        else:
            accept = np.random.rand() < math.exp((cur_score - cand_score) / (t + 1e-20))

        if accept:
            a = a_candidate
            cur_score = cand_score
            if cand_score < best_score - 1e-12:
                best_score = cand_score
                best_seq = a.copy()
                last_improve = itr
                if itr % 5000 == 0:
                    print(f"[{itr:07d}] NEW BEST  score={best_score:.6f}")

        # ------------------------------------------------------------------
        # Periodic LP update (global improvement)
        if itr % lp_interval == 0:
            M = _max_convolution(a).max()
            g = _lp_find_g(a, M, target_sum)
            if g is not None:
                mix = 0.5
                a = (1 - mix) * a + mix * g
                a = _project_to_simplex(a, target_sum)
                cur_score = _score(a)
                if cur_score < best_score - 1e-12:
                    best_score = cur_score
                    best_seq = a.copy()
                    last_improve = itr
                    print(f"[{itr:07d}] LP UPDATE  score={best_score:.6f}")

        # ------------------------------------------------------------------
        # Stagnation handling
        if itr - last_improve > 200_000:
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.002)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            last_improve = itr
            print(f"[{itr:07d}] RESTART (stagnation)  cur={cur_score:.6f}")

        # Light progress output
        if itr % 10_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:07d}] elapsed={elapsed:.1f}s  cur={cur_score:.6f}  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final deterministic hill‑climb (tiny mass transfers)
    for _ in range(5_000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.005
        if eps <= 0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = _project_to_simplex(cand, target_sum)
        cand_score = _score(cand)
        if cand_score < best_score:
            best_seq = cand
            best_score = cand_score

    total_time = time.time() - start_time
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] iterations={itr} time={total_time:.1f}s "
          f"best_score={best_score:.6f} final_score={final_score:.6f}")

    # Return a plain Python list as required by the harness
    return best_seq.tolist()