"""
search for a step‑function that minimises evaluate_sequence.

We use three optimisation stages:

1. **LP‑based improvement** – given the current sequence `f`,
   we solve the linear program
        max  Σ g_i
        s.t.  (f * g)_k ≤ M   for all k,
              g_i ≥ 0,
   where `M = max(f*f)`.  The solution `g₀` is scaled to the required
   ℓ¹‑norm and mixed with `f`.  The mixing coefficient is chosen by a
   cheap 1‑D search on the convex combination that yields the smallest
   new self‑convolution peak.  This step is repeated while time permits.

2. **Simulated annealing (mass transfer)** – a fast O(n) move set that
   transfers a little mass from a donor index to a receiver index,
   accepting uphill moves with a temperature schedule.

3. **Tiny hill‑climber** – final polishing by moving a tiny ε between
   two positions whenever the peak decreases.

All steps respect the constraints (non‑negative coefficients, Σa = √(2n))
and keep track of the best sequence found so far.  The routine stops
just before the global 1000 s budget expires and returns the best
sequence.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog, minimize
from scipy.linalg import toeplitz


# ----------------------------------------------------------------------
# Linear convolution (full) using real FFT – O(n log n)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full linear convolution a * b (real FFT)."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Euclidean projection onto the simplex Σx = s, x ≥ 0
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, Σx = s}."""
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
# Build the convolution matrix T such that (f * g) = T @ g
# ----------------------------------------------------------------------
def conv_matrix(f: np.ndarray) -> sp.csr_matrix:
    """Return a sparse matrix T (size (2n‑1)×n) with (Tg)_k = (f*g)_k."""
    n = f.shape[0]
    # each diagonal offset k (0 ≤ k < n) carries the constant f[k]
    data = [np.full(n, f[k], dtype=np.float64) for k in range(n)]
    offsets = np.arange(0, n)
    T = sp.diags(data, offsets, shape=(2 * n - 1, n), format="csc")
    return T.tocsr()


# ----------------------------------------------------------------------
# Simulated annealing with O(n) convolution updates (mass‑transfer)
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray, target_sum: float,
                       deadline: float) -> np.ndarray:
    """Targeted SA that transfers a little mass from a donor to a receiver."""
    n = start_seq.shape[0]
    a = start_seq.copy()
    conv = linear_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[SA] new best max={best_max:.6f}")

        if a.sum() == 0:
            break
        # donor proportional to its current mass
        i = np.random.choice(n, p=a / target_sum)
        j = np.random.randint(0, n)
        if i == j or a[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), a[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        # incremental update of the full convolution
        new_conv = conv.copy()
        new_conv[i : i + n] += 2.0 * delta * a
        new_conv[j : j + n] -= 2.0 * delta * a

        two_delta2 = 2.0 * delta * delta
        if 2 * i < new_conv.size:
            new_conv[2 * i] += delta * delta
        if 2 * j < new_conv.size:
            new_conv[2 * j] += delta * delta
        if i + j < new_conv.size:
            new_conv[i + j] -= two_delta2

        new_conv[new_conv < 0] = 0.0
        new_max = new_conv.max()

        accept = False
        if new_max < cur_max:
            accept = True
        else:
            prob = math.exp(-(new_max - cur_max) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            a[i] -= delta
            a[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float,
               deadline: float) -> np.ndarray:
    """Final cheap local optimisation – moves a tiny ε from one index to another."""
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
# Main entry point – searches for a good sequence within the time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0,
                     **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3             # small safety margin

    # ------------------------------------------------------------------
    # Problem size – use the previous construction if available.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2000, prev.size)          # keep at least 2000 entries
    else:
        prev = None
        n = 2000

    # keep the size modest (≈2000) – large enough to beat the target,
    # small enough for the LP stage to stay fast.
    target_sum = math.sqrt(2.0 * n)       # required ℓ¹‑norm (Σa = √(2·n))

    # ------------------------------------------------------------------
    # Initialise a good starting point.
    # ------------------------------------------------------------------
    if prev is not None:
        # resample the previous solution onto the new size
        old_n = prev.size
        x_new = np.interp(np.linspace(0, old_n - 1, n),
                          np.arange(old_n), prev)
        init = x_new
    else:
        # a smooth V‑shape is usually a solid baseline
        idx = np.arange(n)
        dist = np.minimum(idx, n - 1 - idx)
        init = 1.0 / (1.0 + 0.005 * dist)

    init = np.maximum(init, 0.0)
    if init.sum() == 0:
        init = np.full(n, 1.0)
    init = init * (target_sum / init.sum())
    f = init.copy()

    # ------------------------------------------------------------------
    # Helper for evaluating the peak of the self‑convolution.
    # ------------------------------------------------------------------
    def peak_of_self_conv(a: np.ndarray) -> float:
        return linear_convolution(a).max()

    best_seq = f.copy()
    best_max = peak_of_self_conv(f)
    print(f"[INIT] n={n}, initial max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Stage 1 – LP‑based iterative improvement.
    # ------------------------------------------------------------------
    iteration = 0
    while time.time() < deadline - 30.0:   # reserve ~30 s for SA+HC
        cur_max = peak_of_self_conv(f)
        # Build convolution matrix T such that (f * g) = T @ g
        T = conv_matrix(f)                     # sparse (2n‑1)×n

        # Linear programme: maximise Σ g_i  subject to T g ≤ cur_max, g ≥ 0
        c = -np.ones(n)                        # minimise -Σg_i  → maximise Σg_i
        b_ub = np.full(2 * n - 1, cur_max)

        # Solve LP – using HiGHS (fast for moderate sizes)
        lp_res = linprog(c, A_ub=T, b_ub=b_ub,
                         bounds=[(0, None)] * n,
                         method="highs")

        if not lp_res.success:
            print(f"[LP] iteration {iteration} – LP failed ({lp_res.message})")
            break

        g0 = np.maximum(lp_res.x, 0.0)
        sum_g0 = g0.sum()
        if sum_g0 < 1e-12:
            print("[LP] empty g – terminating")
            break

        # Scale g0 to meet the ℓ¹‑norm requirement
        scale = target_sum / sum_g0
        g = g0 * scale

        # Pre‑compute the three convolutions needed for the convex‑combination search
        conv_f_f = linear_convolution(f)
        conv_g_g = linear_convolution(g)
        conv_f_g = fft_convolve(f, g)

        # Evaluate a few mixing coefficients and keep the best one.
        t_candidates = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        best_local_max = cur_max
        best_t = 0.0
        for t in t_candidates:
            h = (1.0 - t) * f + t * g
            # convexity of convolution: (f+g)*(f+g) = f*f + 2 f*g + g*g
            conv_h = (1 - t) ** 2 * conv_f_f + 2 * t * (1 - t) * conv_f_g + t ** 2 * conv_g_g
            local_max = conv_h.max()
            if local_max < best_local_max:
                best_local_max = local_max
                best_t = t

        # Form the new iterate
        f_new = (1.0 - best_t) * f + best_t * g
        f_new = simplex_projection(f_new, target_sum)

        new_max = peak_of_self_conv(f_new)

        # Accept the new iterate if it improves (or keep the old one otherwise)
        if new_max < best_max - 1e-9:
            best_max = new_max
            best_seq = f_new.copy()
            print(f"[LP iter {iteration}] new best max={best_max:.6f} (t={best_t})")
        if new_max < cur_max:
            f = f_new
        else:
            # stagnation – we still replace to explore new region
            f = f_new

        iteration += 1
        if iteration >= 15:      # limit the number of LP cycles to stay within budget
            break

    # ------------------------------------------------------------------
    # Stage 2 – Simulated annealing (mass transfer)
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = simulated_annealing(best_seq, target_sum, deadline)
        max_sa = peak_of_self_conv(best_seq)
        if max_sa < best_max:
            best_max = max_sa
            print(f"[SA] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Stage 3 – Tiny hill‑climber refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final normalisation and reporting
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = peak_of_self_conv(best_seq)
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # should equal final_max
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={n}")

    # expose the sequence under the expected global name for possible reuse
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()