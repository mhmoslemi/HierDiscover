"""
Propose a candidate step‑function sequence that minimizes
`evaluate_sequence`.  Core ideas

1.  Generate a small diverse set of seed sequences (uniform,
    random, spectral, sparse, and the previous best if known).

2.  For each seed run a *linear‑programming descent*:
    - Let `M = max(conv(f,f))`.
    - Solve   maximise   Σ g_j
      subject to   f * g ≤ M  (pointwise, linear constraints)
                 g ≥ 0
                 Σ g_j ≤ S   (S = sqrt(2·n) – bounds the LP)
      The LP is a simple “feasibility with maximal mass’’ problem.
    - Mix the current vector `f` with the LP solution `g` by a
      line‑search over convex weights `t ∈ {0.2,0.4,0.6,0.8,1.0}`.
    - Repeat a few times – each iteration strictly reduces the
      maximum convolution value.

3.  Refine the best result with exponentiated‑gradient descent
    on the exact max‑convolution (sub‑gradient) and a tiny hill‑climber.

All optimisation respects the simplex `Σ a = √(2·n)` (scale‑invariant
for the evaluation function), keeps the sequence non‑negative and
fits comfortably into the 1000‑second budget.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
import scipy.optimize
import scipy.sparse


# ----------------------------------------------------------------------
# Convolution utilities (FFT based, O(n log n))
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using a real FFT."""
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
# Simplex projection (onto {x ≥ 0, Σx = s})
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
# Seed generation helpers
# ----------------------------------------------------------------------
def random_spectral_seq(n: int) -> np.ndarray:
    """Generate a non‑negative vector with a roughly flat spectrum."""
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


def random_sparse_seq(n: int, k: int, target_sum: float) -> np.ndarray:
    """Create `k` equal‑mass non‑zero entries (k may be ≤ n)."""
    if k <= 0:
        return np.full(n, target_sum / n)
    idx = np.random.choice(n, size=min(k, n), replace=False)
    seq = np.zeros(n)
    seq[idx] = target_sum / len(idx)
    return seq


# ----------------------------------------------------------------------
# Sub‑gradient of the max‑convolution (active constraints)
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Sub‑gradient of max(conv) w.r.t. `a` (ordered‑pair counting)."""
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    g = np.zeros_like(a)
    for k in active:
        if k < n:
            g[: k + 1] += 2.0 * a[k::-1]
        else:
            start = k - (n - 1)
            length = 2 * n - 1 - k
            g[start:] += 2.0 * a[:length][::-1]
    return g


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the exact max‑convolution
# ----------------------------------------------------------------------
def exponentiated_gradient_descent(
    a: np.ndarray, target_sum: float, deadline: float
) -> np.ndarray:
    """Mirror‑descent style optimisation on the simplex."""
    best_a = a.copy()
    best_max = linear_convolution(best_a).max()
    eta = 0.25
    stagnation = 0
    it = 0
    while time.time() < deadline:
        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = a.copy()
            stagnation = 0
            print(f"[EG] iter {it} new best max={best_max:.6f}")
        else:
            stagnation += 1

        grad = max_conv_subgradient(a, conv)
        a_candidate = a * np.exp(-eta * grad)
        a_candidate = simplex_projection(a_candidate, target_sum)
        new_max = linear_convolution(a_candidate).max()

        if new_max < cur_max:
            a = a_candidate
            eta = min(eta * 1.08, 2.0)
        else:
            eta *= 0.6
            if eta < 5e-6 or stagnation > 2500:
                a = best_a + 5e-4 * np.random.randn(len(a))
                a = np.maximum(a, 0.0)
                a = a * (target_sum / a.sum())
                eta = 0.25
                stagnation = 0
        it += 1
    return best_a


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Fine‑grained local optimisation by moving tiny ε mass."""
    n = seq.shape[0]
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps_small = 0.001 * target_sum / n
    eps_big = 0.02 * target_sum / n
    while time.time() < deadline:
        eps = eps_big if random.random() < 0.07 else eps_small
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
# Build the convolution matrix A where (A g)_k = (f * g)_k
# ----------------------------------------------------------------------
def build_convolution_matrix(f: np.ndarray) -> scipy.sparse.csr_matrix:
    """Return a (2n‑1) × n sparse matrix representing convolution with `f`."""
    n = f.shape[0]
    i = np.arange(n, dtype=np.int32)
    j = np.arange(n, dtype=np.int32)
    rows = (i[:, None] + j[None, :]).ravel()            # shape n*n
    cols = np.tile(j, n)                               # shape n*n
    data = np.repeat(f, n)                             # shape n*n
    return scipy.sparse.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))


# ----------------------------------------------------------------------
# Linear‑programming descent step
# ----------------------------------------------------------------------
def lp_descent(
    a: np.ndarray,
    target_sum: float,
    max_iter: int,
    deadline: float,
) -> np.ndarray:
    """
    Perform a few iterations of LP‑descent:
    - maximise Σ g_j  subject to  f*g ≤ M, g ≥ 0, Σ g ≤ target_sum.
    - after each solve mix f with g using a simple line‑search.
    """
    n = len(a)
    for it in range(max_iter):
        if time.time() > deadline:
            break
        conv = linear_convolution(a)
        M = conv.max()

        # Build A for constraints f * g ≤ M
        A = build_convolution_matrix(a)

        # Extra row for Σ g ≤ target_sum
        ones_row = scipy.sparse.csr_matrix(np.ones((1, n)))
        A_ub = scipy.sparse.vstack([A, ones_row])
        b_ub = np.concatenate([np.full(2 * n - 1, M), np.array([target_sum])])

        # Objective: maximise Σ g → minimise -Σ g
        c = -np.ones(n)

        res = scipy.optimize.linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=[(0, None)] * n,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            # If LP fails for any reason, abort this descent.
            break
        g = res.x
        sum_g = g.sum()
        if sum_g <= 0:
            break
        # Scale g to have the exact target sum (invariant for the objective)
        g = g * (target_sum / sum_g)

        # Line‑search over a handful of mixing parameters.
        best_t = 0.0
        best_M = M
        for t in (0.2, 0.4, 0.6, 0.8, 1.0):
            new_a = (1.0 - t) * a + t * g
            new_M = linear_convolution(new_a).max()
            if new_M < best_M - 1e-12:
                best_M = new_M
                best_t = t
        if best_t == 0.0:
            # No improvement possible – stop iterating.
            break
        a = (1.0 - best_t) * a + best_t * g
    return a


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The method builds a diverse set of seeds,
    applies a few LP‑descent iterations to each, refines the best
    with exponentiated‑gradient descent and a tiny hill‑climber,
    and returns the best sequence found before the time budget expires.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # ------------------------------------------------------------------
    # Problem size
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        init_global = np.asarray(prev, dtype=float)
    else:
        n = 2000                     # reasonable default
        init_global = None
    target_sum = math.sqrt(2.0 * n)  # ℓ¹‑norm (scale‑invariant)

    best_seq: np.ndarray | None = None
    best_val = np.inf

    # ------------------------------------------------------------------
    # Helper to consider a candidate and possibly update the global best
    # ------------------------------------------------------------------
    def consider(candidate: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_val
        cand = np.maximum(candidate, 0.0)
        # Normalise to the target sum for stability (not required for score)
        cand = cand * (target_sum / cand.sum())
        cur_max = linear_convolution(cand).max()
        if cur_max < best_val - 1e-12:
            best_val = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new global best max={best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – generate seeds
    # ------------------------------------------------------------------
    seeds: List[np.ndarray] = []

    # Uniform seed
    seeds.append(np.full(n, target_sum / n))

    # Previous best (if any)
    if init_global is not None:
        s = init_global.copy()
        s = s * (target_sum / s.sum())
        seeds.append(s)

    # Random uniform seeds
    for _ in range(3):
        s = np.random.rand(n)
        s = s * (target_sum / s.sum())
        seeds.append(s)

    # Random spectral seeds
    for _ in range(2):
        s = random_spectral_seq(n)
        s = s * (target_sum / s.sum())
        seeds.append(s)

    # Sparse seeds with various densities
    for k_frac in (0.02, 0.05, 0.1):
        k = max(1, int(k_frac * n))
        s = random_sparse_seq(n, k, target_sum)
        seeds.append(s)

    # Evaluate all raw seeds
    for idx, s in enumerate(seeds):
        consider(s, f"seed{idx}")

    # ------------------------------------------------------------------
    # Phase 1 – LP descent on each seed (short budget per seed)
    # ------------------------------------------------------------------
    per_seed_time = 30.0   # seconds allocated for a full LP‑descent run
    for idx, s in enumerate(seeds):
        if time.time() > deadline - 2.0:
            break
        seed_deadline = min(deadline, time.time() + per_seed_time)
        a = s.copy()
        a = lp_descent(a, target_sum, max_iter=12, deadline=seed_deadline)
        consider(a, f"lp{idx}")

    # ------------------------------------------------------------------
    # Phase 2 – Exponentiated‑gradient refinement on the current best
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 2.0:
        best_seq = exponentiated_gradient_descent(
            best_seq, target_sum, deadline - 2.0
        )
        consider(best_seq, "EG‑final")

    # ------------------------------------------------------------------
    # Phase 3 – Tiny hill‑climber for final polishing
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 1.0:
        best_seq = hill_climb(best_seq, target_sum, deadline - 1.0)
        consider(best_seq, "HC‑final")

    # ------------------------------------------------------------------
    # Fallback – should never happen, but keep a safe default
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    # Final projection to the simplex (exact sum = target_sum)
    best_seq = simplex_projection(best_seq, target_sum)

    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # equals final_max
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={len(best_seq)}")
    return best_seq.tolist()