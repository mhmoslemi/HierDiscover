"""
Propose a non‑negative step‑function sequence that (hopefully) beats the
previous best bound (≈ 1.507).  The algorithm has three stages:

1. **Initialisation** – reuse a previously found sequence (`height_sequence_1`)
   if available, otherwise start from a random spectral seed and normalise
   the ℓ¹‑norm to √(2 n).

2. **Alternating linear‑program update** – fix the current vector `a`,
   compute its self‑convolution max `M`, then solve the LP

        maximise   Σ_j  g_j
        subject to  (a  * g)_k ≤ M   for all k,
                    g_j ≥ 0,
                    g_j ≤ √(2 n).

   The LP is inexpensive (≈ O(n²) sparsity) and is solved with HiGHS.
   The optimiser `g` is rescaled to the target ℓ¹‑norm and mixed with the
   current vector `(1‑t)·a + t·g`.  The step size `t` is adapted
   automatically.  Repeating this step monotonically reduces the
   convolution maximum.

3. **Fine‑grained mirror‑descent** – starting from the best vector obtained
   in phase 2, run an exponentiated‑gradient (mirror) descent on the exact
   max‑convolution objective, followed by a short hill‑climber.

All work respects the global time budget (default 1000 s).  The routine
returns a list of floats ready for `evaluate_sequence`.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
import scipy.optimize
import scipy.sparse as sp

# ----------------------------------------------------------------------
# FFT‑based full convolution utilities (real, length 2·n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using a real FFT (length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution a * b using a real FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Euclidean projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project `v` onto the simplex of non‑negative vectors with sum `s`."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Random spectral seed (approximately flat magnitude)
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Generate a non‑negative vector with roughly flat spectrum."""
    spec_len = n // 2 + 1
    phases = np.exp(1j * np.random.uniform(0.0, 2.0 * np.pi, size=spec_len - 2))
    spec = np.empty(spec_len, dtype=complex)
    spec[0] = 0.0
    spec[1:-1] = phases
    if n % 2 == 0:
        spec[-1] = np.random.uniform(-1.0, 1.0)
    else:
        spec[-1] = 0.0
    seq = np.fft.irfft(spec, n=n)
    seq -= seq.min()
    seq = np.maximum(seq, 0.0)
    if seq.sum() == 0.0:
        seq = np.full(n, 1.0)
    return seq


# ----------------------------------------------------------------------
# Sub‑gradient of the max‑convolution (active constraints)
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Compute a sub‑gradient of max(conv) w.r.t. `a`."""
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    g = np.zeros_like(a)
    for k in active:
        if k < n:
            g[:k + 1] += 2.0 * a[k::-1]
        else:
            start = k - (n - 1)
            length = 2 * n - 1 - k
            g[start:] += 2.0 * a[:length][::-1]
    return g


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def exponentiated_gradient_descent(a: np.ndarray,
                                  target_sum: float,
                                  deadline: float) -> np.ndarray:
    """Mirror‑descent style optimiser on the simplex."""
    best_a = a.copy()
    best_max = linear_convolution(best_a).max()
    eta = 0.3
    it = 0
    while time.time() < deadline:
        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = a.copy()
            print(f"[EG] iter {it} new best max={best_max:.6f}")

        grad = max_conv_subgradient(a, conv)
        a_candidate = a * np.exp(-eta * grad)
        a_candidate = simplex_projection(a_candidate, target_sum)
        new_max = linear_convolution(a_candidate).max()

        if new_max < cur_max:
            a = a_candidate
            eta = min(eta * 1.05, 2.0)
        else:
            eta *= 0.5
            if eta < 1e-6:
                a = a + 1e-4 * np.random.randn(len(a))
                a = np.maximum(a, 0.0)
                a = a * (target_sum / a.sum())
                eta = 0.3
        it += 1
    return best_a


# ----------------------------------------------------------------------
# Very small hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
    """Fine local optimisation by moving a tiny ε from one index to another."""
    n = seq.shape[0]
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Build the Toeplitz‑style matrix A where (A·g)_k = (a * g)_k
# ----------------------------------------------------------------------
def build_constraint_matrix(a: np.ndarray) -> sp.csr_matrix:
    """
    Return a sparse matrix A of shape (2·n‑1, n) such that
    (A @ g) == np.convolve(a, g, mode='full')
    for any non‑negative vector g.
    """
    n = a.shape[0]
    # each diagonal offset d (0 … n‑1) is constant a[d]
    # build a dense (n, n) array where row d contains a[d] repeated n times
    diag_vals = np.broadcast_to(a[:, np.newaxis], (n, n))
    offsets = np.arange(n)                     # 0,1,…,n‑1
    A = sp.diags(diag_vals, offsets, shape=(2 * n - 1, n), format='csr')
    return A


# ----------------------------------------------------------------------
# Main entry point – respects the overall time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: float = 1000.0,
                     **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimizes
    ``evaluate_sequence``.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.15   # safety margin

    # ------------------------------------------------------------------
    # Problem size – reuse a previously found sequence if present
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        a = np.asarray(prev, dtype=float)
    else:
        n = 1500                 # moderate size (good trade‑off)
        a = random_spectral_seq(n)

    # Normalise to the standard ℓ¹‑norm Σa = √(2·n)
    target_sum = math.sqrt(2.0 * n)
    a = np.maximum(a, 0.0)
    a *= target_sum / a.sum()

    best_seq = a.copy()
    best_max = linear_convolution(best_seq).max()
    print(f"[Init] n={n}, initial max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – alternating LP + convex mixing
    # ------------------------------------------------------------------
    t = 0.5                     # initial mixing weight
    lp_iter = 0

    while time.time() < deadline - 30.0:
        # compute current convolution max
        conv_a = linear_convolution(a)
        M = conv_a.max()

        # LP: maximise Σ g_j   s.t. (a * g) ≤ M  (componentwise), 0 ≤ g ≤ target_sum
        A = build_constraint_matrix(a)                     # (2n‑1) × n sparse
        b = np.full(2 * n - 1, M, dtype=float)

        c = -np.ones(n)                                    # minimise -Σg
        bounds = [(0, target_sum) for _ in range(n)]

        # give linprog a modest time budget per call
        remaining = max(0.0, deadline - time.time() - 10.0)
        linopt = scipy.optimize.linprog(c,
                                        A_ub=A,
                                        b_ub=b,
                                        bounds=bounds,
                                        method='highs',
                                        options={'time_limit': remaining,
                                                 'presolve': True})
        if not linopt.success:
            print(f"[LP {lp_iter}] failed: {linopt.message}")
            break

        g = linopt.x
        sum_g = g.sum()
        if sum_g <= 1e-12:
            print(f"[LP {lp_iter}] zero‑sum solution, stop.")
            break

        # Rescale g to have the target ℓ¹‑norm (preserves the mixing sum)
        g = g * (target_sum / sum_g)

        # Convex update
        a_new = (1 - t) * a + t * g
        new_max = linear_convolution(a_new).max()

        # Accept if improvement, otherwise shrink mixing weight
        if new_max < best_max - 1e-12:
            best_max = new_max
            best_seq = a_new.copy()
            print(f"[LP {lp_iter}] improved max={best_max:.6f} (t={t:.3f})")
            a = a_new
            # increase step size modestly to accelerate when moving downhill
            t = min(t * 1.15, 0.9)
        else:
            # no improvement → be more conservative
            t = max(t * 0.6, 0.05)
            # occasional random jitter to escape stagnation
            if t < 0.07:
                a = random_spectral_seq(n)
                a = np.maximum(a, 0.0)
                a *= target_sum / a.sum()
                t = 0.5
                print(f"[LP {lp_iter}] jitter/restart")
        lp_iter += 1

    # ------------------------------------------------------------------
    # Phase 2 – exponentiated‑gradient descent on the exact objective
    # ------------------------------------------------------------------
    if time.time() < deadline - 10.0:
        a = simplex_projection(best_seq, target_sum)
        a = exponentiated_gradient_descent(a, target_sum, deadline)
        cur_max = linear_convolution(a).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[EG final] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – tiny hill‑climber for final polishing
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        a = simplex_projection(best_seq, target_sum)
        a = hill_climb(a, target_sum, deadline)
        cur_max = linear_convolution(a).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[HC final] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Final sanity check and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # equals `final_max`
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={len(best_seq)}")
    return best_seq.tolist()