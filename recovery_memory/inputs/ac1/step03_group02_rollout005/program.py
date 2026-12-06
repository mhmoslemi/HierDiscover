"""
Hybrid linear‑programming + simulated‑annealing optimizer.

The algorithm keeps a non‑negative vector `a` on the ℓ₁‑simplex
(∑a = √(2 n)).  Each outer iteration consists of:

1. Evaluate the self‑convolution `c = a*a` (FFT) and the current
   peak `M = max(c)`.
2. Build a *small* LP that maximises the ℓ₁‑norm of a new vector `b`
   under the active convolution constraints `(a*b)_k ≤ M`.  Only
   rows with `c_k` within a tiny tolerance of the peak are kept,
   so the LP is tiny (≈ 10–30 constraints) even for n ≈ 4000.
3. Rescale `b` to the required ℓ₁‑norm and move the current point
   towards it: `a ← (1‑t)·a + t·b`.  The mixing coefficient `t`
   follows an exponential schedule from 0.3 down to 0.01.
4. Occasionally perform a classic SA transfer move (move a random
   amount of mass from one index to another) to escape flat regions.

If no improvement is seen for many iterations a restart around the
best solution found so far is performed.  After the time budget a
short deterministic hill‑climb finishes the search.

The resulting sequence is returned as a plain Python list, ready for
`evaluate_sequence`.
"""

import time
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linprog


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, sum(x) = z}."""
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
    # Force exact sum (tiny numerical errors)
    w *= z / (w.sum() + 1e-20)
    return w


def _max_convolution(a: np.ndarray) -> np.ndarray:
    """
    Full self‑convolution a*a using a power‑of‑two FFT.
    Returns a 1‑D array of length 2*len(a)-1.
    """
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


def _build_active_matrix(a: np.ndarray, active_rows: np.ndarray) -> csr_matrix:
    """
    Construct the sparse matrix A for the constraints (a * b)_k ≤ M
    but only for the rows listed in `active_rows`.
    Each row k corresponds to a shifted copy of `a`.
    """
    n = a.shape[0]
    m = active_rows.size
    data = []
    rows = []
    cols = []
    for idx, k in enumerate(active_rows):
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        # columns j = lo … hi
        js = np.arange(lo, hi + 1, dtype=int)
        vals = a[k - js]                     # a_{k-j}
        data.extend(vals.tolist())
        rows.extend([idx] * len(js))
        cols.extend(js.tolist())
    return csr_matrix((data, (rows, cols)), shape=(m, n))


def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs):
    """
    Search for a non‑negative step function that minimizes
    `evaluate_sequence` within the given time budget.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a few seconds margin for final evaluation / printing
    deadline = start_time + budget_s - 5.0

    # ------------------------------------------------------------------
    # Determine problem size and initial point
    base_seq = globals().get("height_sequence_1")
    if base_seq is not None:
        base_seq = np.asarray(base_seq, dtype=float)
        n = base_seq.size
        a = base_seq.copy()
    else:
        n = 3000
        a = np.random.rand(n)

    target_sum = math.sqrt(2.0 * n)
    a = _project_to_simplex(a, target_sum)

    # ------------------------------------------------------------------
    # Initial bookkeeping
    conv = _max_convolution(a)
    cur_M = conv.max()
    best_seq = a.copy()
    best_M = cur_M
    last_improve = 0
    itr = 0

    # Scheduling parameters
    t_start = 0.30          # mixing weight at the beginning
    t_end = 0.01            # final mixing weight
    temp_start = 1.0
    temp_end = 1e-4
    max_no_improve = 250_000

    # ------------------------------------------------------------------
    while time.time() < deadline:
        itr += 1

        # --------------------------------------------------------------
        # Update temperature and mixing factor (both exponential)
        elapsed = time.time() - start_time
        fraction = elapsed / (deadline - start_time)
        T = temp_start * (temp_end / temp_start) ** fraction
        t_mix = t_start * (t_end / t_start) ** fraction

        # --------------------------------------------------------------
        # Re‑evaluate convolution and peak (fast enough to do each loop)
        conv = _max_convolution(a)
        cur_M = conv.max()

        # Record best solution
        if cur_M < best_M - 1e-12:
            best_M = cur_M
            best_seq = a.copy()
            last_improve = itr
            if itr % 2000 == 0:
                print(f"[{itr:07d}] New best M={best_M:.6f}")

        # --------------------------------------------------------------
        # Choose move type
        if np.random.rand() < 0.65:
            # ---------- Linear‑programming move ----------
            # Active set: rows whose value is within 0.5 % of the peak
            tol = max(1e-9, cur_M * 5e-3)
            active = np.where(conv >= cur_M - tol)[0]
            if active.size == 0:        # safeguard
                active = np.array([np.argmax(conv)], dtype=int)

            A = _build_active_matrix(a, active)
            b_ub = np.full(active.size, cur_M)

            c = -np.ones(n)            # maximise sum(b)  →  minimise -sum(b)
            bounds = [(0.0, None)] * n

            # Solve LP (HiGHS, with a modest per‑solve time limit)
            try:
                res = linprog(c, A_ub=A, b_ub=b_ub,
                              bounds=bounds,
                              method='highs',
                              options={'presolve': True,
                                       'time_limit': 0.45})
            except Exception:
                res = None

            if res is not None and res.success:
                b = res.x
                s = b.sum()
                if s > 0.0:
                    b = b * (target_sum / s)          # rescale to correct ℓ₁‑norm
                    cand = (1.0 - t_mix) * a + t_mix * b
                    # enforce simplex exactly (tiny numerical drift)
                    cand = _project_to_simplex(cand, target_sum)

                    # evaluate candidate
                    conv_cand = _max_convolution(cand)
                    new_M = conv_cand.max()

                    # Metropolis acceptance
                    accept = False
                    if new_M < cur_M:
                        accept = True
                    else:
                        prob = math.exp((cur_M - new_M) / (T + 1e-20))
                        if np.random.rand() < prob:
                            accept = True

                    if accept:
                        a = cand
                        conv = conv_cand
                        cur_M = new_M
        else:
            # ---------- Classic SA transfer ----------
            i, j = np.random.choice(n, 2, replace=False)
            if a[i] <= 0.0:
                continue
            # Transfer amount - up to 20 % of the mass at i, scaled by temperature
            max_transfer = a[i] * min(0.2, T)
            if max_transfer <= 0.0:
                continue
            delta = np.random.rand() * max_transfer

            # Incremental convolution update (copy‑on‑write)
            conv_cand = conv.copy()
            conv_cand[i:i + n] -= 2.0 * delta * a
            conv_cand[j:j + n] += 2.0 * delta * a
            conv_cand[2 * i] += delta * delta
            conv_cand[2 * j] += delta * delta
            conv_cand[i + j] -= 2.0 * delta * delta

            new_M = conv_cand.max()

            # Metropolis acceptance
            if new_M < cur_M or np.random.rand() < math.exp((cur_M - new_M) / (T + 1e-20)):
                a[i] -= delta
                a[j] += delta
                conv = conv_cand
                cur_M = new_M

        # --------------------------------------------------------------
        # Stagnation handling
        if itr - last_improve > max_no_improve:
            # Restart around the best solution so far
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.001)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            conv = _max_convolution(a)
            cur_M = conv.max()
            last_improve = itr
            print(f"[{itr:07d}] RESTART (no improvement) cur_M={cur_M:.6f}")

        # Light progress reports
        if itr % 5000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:07d}] elapsed={elapsed:.1f}s cur_M={cur_M:.6f} best_M={best_M:.6f}")

    # ------------------------------------------------------------------
    # Final deterministic hill‑climbing (tiny transfers)
    a = best_seq.copy()
    conv = _max_convolution(a)
    cur_M = conv.max()
    for _ in range(4000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.005
        if eps <= 0.0:
            continue
        conv_cand = conv.copy()
        conv_cand[i:i + n] -= 2.0 * eps * a
        conv_cand[j:j + n] += 2.0 * eps * a
        conv_cand[2 * i] += eps * eps
        conv_cand[2 * j] += eps * eps
        conv_cand[i + j] -= 2.0 * eps * eps
        new_M = conv_cand.max()
        if new_M < cur_M:
            a[i] -= eps
            a[j] += eps
            conv = conv_cand
            cur_M = new_M

    total_time = time.time() - start_time
    final_score = evaluate_sequence(a.tolist())
    print(f"[DONE] total_time={total_time:.1f}s best_M={best_M:.6f} final_score={final_score:.6f}")

    # Return a plain Python list as required by the evaluator
    return a.tolist()