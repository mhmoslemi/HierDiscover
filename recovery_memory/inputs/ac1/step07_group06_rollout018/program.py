"""
Propose a non‑negative step‑function sequence that minimizes the
`evaluate_sequence` score.

Algorithm
---------

1. **Seed generation** – a diverse collection of analytic families,
   random draws and the previously best known sequence (if any).
   Each seed is normalised to the required ℓ¹‑norm Σa = √(2 n) and its
   true convolution maximum is recorded.

2. **Re‑ordering heuristics** – the current best multiset of values is
   rearranged (folded and interleaved) to separate large entries as far
   as possible in the index‑sum domain.  If a better ordering appears it
   becomes the new incumbent.

3. **Linear‑programming refinement** – given the incumbent f,
   solve the LP

        max  Σ b_j
        s.t. b_j ≥ 0,
             (f * b)_k ≤ M   for all k = 0…2n‑2

   where M = max(f*f).  The optimal b maximises the ℓ¹‑mass that can be
   placed without raising any convolution entry above M.  After scaling
   b to the target ℓ¹‑norm we take a convex combination
   f←(1‑t)f + t b (t ∈ {0.5,0.3,0.2,0.1}) – this strictly reduces the
   maximal convolution value (proved in the statement).  The LP step is
   repeated until no improvement is obtained or time runs out.

4. **Exact sub‑gradient descent** – a mirror‑descent on the simplex
   (exponentiated‑gradient) uses the true max‑convolution sub‑gradient
   to polish the solution.

5. **Fine hill‑climbing** – tiny ε‑mass transfers between indices are
   performed while time permits.

All phases respect the overall 1000 s budget.  The routine returns the
best sequence (as a list of floats).  Print statements report progress.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Convolution utilities (full linear convolution via FFT)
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
# Evaluation of a raw candidate (normalises to the required ℓ¹‑norm)
# ----------------------------------------------------------------------
def evaluate_candidate_raw(cand_raw: np.ndarray, target_sum: float):
    """Return a non‑negative, normalised sequence and its convolution maximum."""
    cand = np.maximum(cand_raw, 0.0)
    tot = cand.sum()
    if tot <= 0.0:
        return None, np.inf
    cand = cand * (target_sum / tot)
    cur_max = linear_convolution(cand).max()
    return cand, cur_max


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
# Exponentiated‑gradient descent on the exact max‑convolution
# ----------------------------------------------------------------------
def exponentiated_gradient_descent(a: np.ndarray, target_sum: float,
                                  deadline: float) -> np.ndarray:
    """Mirror‑descent style optimisation on the simplex."""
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
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float,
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
# Re‑ordering heuristics to separate large entries
# ----------------------------------------------------------------------
def fold_reorder(seq: np.ndarray) -> np.ndarray:
    """Place largest values alternately at the two ends (folded order)."""
    vals = np.sort(seq)[::-1]
    n = vals.shape[0]
    out = np.empty(n, dtype=vals.dtype)
    left, right = 0, n - 1
    toggle = True
    for v in vals:
        if toggle:
            out[left] = v
            left += 1
        else:
            out[right] = v
            right -= 1
        toggle = not toggle
    return out


def interleave_reorder(seq: np.ndarray) -> np.ndarray:
    """Largest, smallest, second‑largest, second‑smallest, … pattern."""
    vals = np.sort(seq)
    n = vals.shape[0]
    out = np.empty(n, dtype=vals.dtype)
    l, r = 0, n - 1
    idx = 0
    while l <= r:
        out[idx] = vals[r]
        idx += 1
        r -= 1
        if l <= r:
            out[idx] = vals[l]
            idx += 1
            l += 1
    return out


# ----------------------------------------------------------------------
# Main entry point – respects the overall time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine respects the given time budget
    and returns the best sequence found (as a list of floats).
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # safety margin

    # --------------------------------------------------------------
    # Problem size – reuse a previously found sequence if present
    # --------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        init_global = np.asarray(prev, dtype=float)
    else:
        n = 2000                      # default size
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # Σa = √(2·n)

    best_seq = None
    best_max = np.inf

    # --------------------------------------------------------------
    # 0 – Seed generation (analytic families + random draws)
    # --------------------------------------------------------------
    seeds = []

    # uniform
    seeds.append(np.full(n, 1.0))

    # V‑shapes
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 12):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            seeds.append(cand)

    # piecewise edges
    for outer_frac in [0.02, 0.04, 0.06]:
        outer_sz = max(1, int(round(outer_frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for outer_mass in [0.6, 0.7, 0.8]:
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            seeds.append(cand)

    # sinusoid
    seeds.append(np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1)

    # logistic
    scale = n / 10.0
    seeds.append(1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale)))

    # exponential decay
    for rate in [0.001, 0.002, 0.004, 0.008]:
        seeds.append(np.exp(-rate * np.arange(n)))

    # random Gamma draws
    for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
        seeds.append(np.random.gamma(alpha, size=n))

    # pure uniform random
    for _ in range(3):
        seeds.append(np.random.rand(n))

    # spectral seeds
    for _ in range(2):
        seeds.append(random_spectral_seq(n))

    # previous best (if known)
    if init_global is not None:
        seeds.append(init_global)

    # --------------------------------------------------------------
    # Evaluate all seeds
    # --------------------------------------------------------------
    for s in seeds:
        cand, cur_max = evaluate_candidate_raw(np.asarray(s, dtype=float), target_sum)
        if cand is None:
            continue
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[seed] new best max={best_max:.6f}")

    # --------------------------------------------------------------
    # 1 – Re‑ordering heuristics on the current multiset of values
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 5:
        for reorder_fn, label in [(fold_reorder, "fold"),
                                  (interleave_reorder, "interleave")]:
            cand = reorder_fn(best_seq)
            cand, cur_max = evaluate_candidate_raw(cand, target_sum)
            if cur_max < best_max - 1e-12:
                best_max = cur_max
                best_seq = cand.copy()
                print(f"[{label}] new best max={best_max:.6f}")

    # --------------------------------------------------------------
    # 2 – Linear‑programming refinement (active‑set LP)
    # --------------------------------------------------------------
    lp_iter = 0
    max_lp_iters = 20
    while time.time() < deadline - 5 and best_seq is not None and lp_iter < max_lp_iters:
        n = best_seq.shape[0]
        conv = linear_convolution(best_seq)
        M = conv.max()

        # Build constraint matrix A_ub where (f * b)_k ≤ M
        # A_ub shape: (2n‑1) × n, each column i contains f placed from row i … i+n‑1
        rows = 2 * n - 1
        A_ub = np.zeros((rows, n), dtype=np.float64)
        for i in range(n):
            A_ub[i:i + n, i] = best_seq

        b_ub = np.full(rows, M, dtype=np.float64)
        c = -np.ones(n, dtype=np.float64)   # maximise sum(b)  <=>  minimise -sum(b)

        res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                      bounds=[(0, None)] * n, method='highs')
        # free memory for the next iteration
        del A_ub, b_ub, c

        if not res.success:
            print("[LP] linprog failed – terminating LP phase")
            break

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 <= 0.0:
            print("[LP] zero‑mass solution – terminating LP phase")
            break
        # Scale to the target ℓ¹‑norm
        g = g0 * (target_sum / sum_g0)

        # Try several convex‑combination weights
        improved = False
        for t in (0.5, 0.3, 0.2, 0.1):
            cand = (1.0 - t) * best_seq + t * g
            cand = simplex_projection(cand, target_sum)
            cand_max = linear_convolution(cand).max()
            if cand_max < best_max - 1e-12:
                best_seq = cand
                best_max = cand_max
                print(f"[LP] iter {lp_iter} t={t:.2f} new best max={best_max:.6f}")
                improved = True
                break
        lp_iter += 1
        if not improved:
            # No improvement for any t – stop LP iterations
            break

    # --------------------------------------------------------------
    # 3 – Exponentiated‑gradient exact sub‑gradient descent
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 5:
        best_seq = exponentiated_gradient_descent(best_seq, target_sum, deadline)
        cur = linear_convolution(best_seq).max()
        if cur < best_max - 1e-12:
            best_max = cur
            print(f"[EG] post‑LP new best max={best_max:.6f}")

    # --------------------------------------------------------------
    # 4 – Tiny hill‑climber for final polishing
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 1:
        best_seq = hill_climb(best_seq, target_sum, deadline)
        cur = linear_convolution(best_seq).max()
        if cur < best_max - 1e-12:
            best_max = cur
            print(f"[HC] final new best max={best_max:.6f}")

    # --------------------------------------------------------------
    # Final sanity checks and return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # equals `final_max`
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={len(best_seq)}")
    return best_seq.tolist()