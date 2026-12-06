"""
Frank‑Wolfe style optimisation of the L∞ norm of a self‑convolution.

The routine starts from the global variable ``height_sequence_1`` (if it
exists) or from a uniform distribution of length 1200.  At each iteration
it solves a linear programme

    maximise   Σ b_j
    subject to   a * b ≤ M          (component‑wise)
                 b ≥ 0

where ``a`` is the current step‑function, ``M`` is the current maximal
auto‑convolution value and “*’’ denotes ordinary convolution.
The solution ``b`` is rescaled to the required ℓ¹‑norm
√(2 n).  A simple line‑search over the mixing parameter α∈[0,1] then
updates the current function

    a ← (1−α)·a + α·g ,

with ``g`` the rescaled LP solution.  If no improvement is found,
small random jitter is tried; after many stagnant steps a random restart
is performed.  The best sequence seen before the time budget expires is
returned as a plain Python list.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog


def _max_convolution(seq: np.ndarray) -> float:
    """Maximum entry of the (full) self‑convolution of ``seq``."""
    n = seq.shape[0]
    # length of full convolution = 2*n‑1; choose a power‑of‑2 FFT length.
    m = 1 << ((2 * n - 1).bit_length())
    ft = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(ft * ft, n=m)[: 2 * n - 1]
    return float(conv.max())


def _convolution_matrix(seq: np.ndarray) -> np.ndarray:
    """
    Dense matrix A (shape (2*n‑1, n)) with
        A[k, j] = seq[k‑j]   if 0 ≤ k‑j < n,
                 0           otherwise.
    Then (seq * b)_k = (A @ b)_k.
    """
    n = seq.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    # each column j contributes a shifted copy of ``seq``.
    for j in range(n):
        A[j : j + n, j] = seq
    return A


def propose_candidate(seed: int = 42, budget_s: float = 1000.0):
    """
    Frank‑Wolfe optimisation of the L∞ norm of the auto‑convolution.
    Returns the best non‑negative sequence (list of floats) found within
    the allotted time budget.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5      # safety margin

    # ------------------------------------------------------------------
    # Initialise length and a feasible starting point.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init.size
    else:
        n = 1200
        init = np.ones(n, dtype=float)

    target_sum = math.sqrt(2.0 * n)            # the normalisation used by the scorer
    total = init.sum()
    if total <= 0.0:
        a = np.full(n, target_sum / n, dtype=float)
    else:
        a = init * (target_sum / total)

    a = np.clip(a, 0.0, 1000.0)                # respect the scorer's hard caps

    best_seq = a.copy()
    best_M = _max_convolution(a)
    print(f"[init] n={n}, initial max‑conv = {best_M:.6f}")

    # ------------------------------------------------------------------
    # Main optimisation loop.
    # ------------------------------------------------------------------
    it = 0
    stagnation = 0
    while time.time() < deadline:
        it += 1

        # current maximal convolution value
        M = _max_convolution(a)

        # update the global best if needed
        if M < best_M - 1e-12:
            best_M = M
            best_seq = a.copy()
            print(f"[Iter {it:5d}] new best max‑conv = {best_M:.6f}")

        # early exit if we already passed the target
        if best_M <= 1.503:
            print("[stop] target bound reached")
            break

        # --------------------------------------------------------------
        # 1) Build the LP: maximise Σ b_j  s.t. (a * b)_k ≤ M,  b ≥ 0
        # --------------------------------------------------------------
        A = _convolution_matrix(a)          # shape (2*n-1, n)
        rows = A.shape[0]

        c = -np.ones(n, dtype=np.float64)   # minimise –Σb  ⇔ maximise Σb
        b_ub = np.full(rows, M, dtype=np.float64)
        bounds = [(0.0, None)] * n

        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})

        if not res.success:
            print(f"[Iter {it}] LP failed ({res.message}); terminating.")
            break

        b = res.x
        sum_b = b.sum()
        if sum_b <= 1e-12:                  # safeguard – fallback to uniform
            b = np.full(n, target_sum / n, dtype=float)
            sum_b = b.sum()

        # --------------------------------------------------------------
        # 2) Rescale to satisfy the ℓ¹‑norm constraint.
        # --------------------------------------------------------------
        scale = target_sum / sum_b
        g = b * scale                         # feasible direction for the next step

        # --------------------------------------------------------------
        # 3) Line‑search on the mixing weight α ∈ [0,1].
        # --------------------------------------------------------------
        improved = False
        cand_alpha = None
        cand_seq = None
        cand_M = None

        for alpha in (1.0, 0.75, 0.5, 0.25, 0.1, 0.05, 0.02):
            candidate = (1.0 - alpha) * a + alpha * g
            candidate_M = _max_convolution(candidate)
            if candidate_M < M - 1e-12:
                improved = True
                cand_alpha = alpha
                cand_seq = candidate
                cand_M = candidate_M
                break

        # --------------------------------------------------------------
        # 4) If no improvement, try a tiny random jitter.
        # --------------------------------------------------------------
        if not improved and it % 30 == 0:
            jitter = np.random.randn(n) * (target_sum / (20.0 * n))
            candidate = a + jitter
            candidate = np.clip(candidate, 0.0, None)
            s = candidate.sum()
            if s > 0.0:
                candidate = candidate * (target_sum / s)
                candidate_M = _max_convolution(candidate)
                if candidate_M < M - 1e-12:
                    improved = True
                    cand_alpha = 0.0       # pure jitter, no blending with g
                    cand_seq = candidate
                    cand_M = candidate_M
                    print(f"[Iter {it}] jitter improvement, max‑conv={cand_M:.6f}")

        # --------------------------------------------------------------
        # 5) Handle stagnation.
        # --------------------------------------------------------------
        if not improved:
            stagnation += 1
            if stagnation >= 200:
                # random restart to escape a flat region
                a = np.abs(np.random.randn(n))
                a = a / a.sum() * target_sum
                stagnation = 0
                print(f"[Iter {it}] restart with random point")
            continue
        else:
            stagnation = 0
            a = cand_seq
            # update global best if this candidate beats it
            if cand_M < best_M - 1e-12:
                best_M = cand_M
                best_seq = cand_seq.copy()
                print(f"[Iter {it}] new global best (α={cand_alpha:.2f}), max‑conv={best_M:.6f}")

    print(f"Finished after {it} iterations – best max‑conv = {best_M:.6f}")

    # Final sanitisation: clip to allowed range and re‑normalise exactly.
    best_seq = np.clip(best_seq, 0.0, 1000.0)
    total = best_seq.sum()
    if total > 0.0:
        best_seq = best_seq * (target_sum / total)

    return best_seq.tolist()