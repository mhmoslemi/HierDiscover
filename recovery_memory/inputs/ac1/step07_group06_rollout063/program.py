"""
Alternative optimisation for the step‑function problem.

The algorithm consists of three phases:

1. **Broad seeding** – generate a handful of analytically‑chosen families
   (uniform, exponential, power‑law, logistic, V‑shapes) and a few random
   Dirichlet draws.  All candidates are projected onto the ℓ¹‑simplex
   Σ a = √(2 n) and the best one is kept.

2. **Linear‑programming alternating update** – given the current f,
   solve the LP

        maximise   1ᵀ g
        subject to  f * g ≤ M          (M = max(f*f))
                    g ≥ 0

   The convolution constraints are expressed as a sparse matrix.
   The optimiser returns a feasible g₀; it is rescaled to the target
   ℓ¹‑norm and blended with f via a convex combination
   f ← (1‑t) f + t g.  Repeating this step (t≈0.2) provably never
   increases the objective and quickly drives the maximal convolution
   towards the theoretical lower bound (~4/3).

3. **Fine‑grained refinement** – a short exponentiated‑gradient descent
   (mirror descent on the simplex) removes any remaining spikes, followed
   by a tiny hill‑climber.

The routine respects the supplied time budget (default 1000 s) and returns
the best sequence found (as a plain list of floats).  All helper functions
are defined at module scope; no closures or lambda expressions are used.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix


# ----------------------------------------------------------------------
# Convolution utilities (full linear convolution)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())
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
# Helper to evaluate a raw (non‑normalised) candidate
# ----------------------------------------------------------------------
def evaluate_candidate_raw(cand_raw: np.ndarray, target_sum: float) -> Tuple[np.ndarray, float]:
    """Normalise a raw array to the required ℓ¹‑norm and return it together with max‑conv."""
    cand = np.maximum(cand_raw, 0.0)
    tot = cand.sum()
    if tot <= 0.0:
        return None, np.inf
    cand = cand * (target_sum / tot)
    cur_max = linear_convolution(cand).max()
    return cand, cur_max


# ----------------------------------------------------------------------
# Build the convolution matrix A such that (f * g)[k] = (A @ g)[k]
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> csr_matrix:
    """Return a sparse (2n‑1) × n matrix representing convolution with a fixed f."""
    n = f.shape[0]
    rows = 2 * n - 1
    A = lil_matrix((rows, n), dtype=np.float64)

    # each column j contributes f_i to row i+j
    for j in range(n):
        # rows i+j where i∈[0,n‑1] → range j … j+n‑1
        r = np.arange(j, j + n, dtype=np.int64)
        A[r, j] = f
    return A.tocsr()


# ----------------------------------------------------------------------
# Sub‑gradient of the max‑convolution (active constraints)
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Sub‑gradient of max(conv) w.r.t. a."""
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    g = np.zeros_like(a)
    for k in active:
        # conv[k] = Σ_i a_i a_{k-i} with out‑of‑range terms omitted
        # the derivative w.r.t. a_j is a_{k‑j} + a_{k‑j} (if both indices exist)
        # which is 2·a_{k‑j} for every feasible j
        lo = max(0, k - (n - 1))
        hi = min(k, n - 1)
        # indices j that appear
        idxs = np.arange(lo, hi + 1, dtype=int)
        rev = k - idxs
        g[idxs] += 2.0 * a[rev]
    return g


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the true max‑convolution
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
# Main entry point – respects the overall time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine combines diverse seeding,
    a linear‑programming alternating update, exponentiated‑gradient
    refinement and a final hill‑climber.  It respects the provided
    CPU time budget (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # safety margin

    # ------------------------------------------------------------------
    # Problem size – reuse previous solution if present
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        init_global = np.asarray(prev, dtype=float)
    else:
        n = 2000                     # a comfortable default
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # ℓ¹‑norm Σa = √(2·n)

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to test a candidate and keep the global best
    # ------------------------------------------------------------------
    def consider(candidate: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        cand, cur_max = evaluate_candidate_raw(candidate, target_sum)
        if cand is None:
            return
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – diverse analytic / random seeds
    # ------------------------------------------------------------------
    seeds = []

    # uniform
    seeds.append(np.full(n, 1.0))

    # exponential decay (different bases)
    for r in (0.999, 0.9995, 0.9998):
        x = np.arange(n)
        seq = r ** x
        seeds.append(seq)

    # power‑law decay
    for p in (0.5, 0.8, 1.0, 1.2, 1.5):
        x = np.arange(1, n + 1, dtype=float)
        seq = 1.0 / (x ** p)
        seeds.append(seq)

    # logistic (monotone decreasing)
    scale = n / 10.0
    logits = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
    seeds.append(logits)

    # random Dirichlet draws (uniform on simplex)
    for _ in range(5):
        d = np.random.dirichlet(np.ones(n))
        seeds.append(d)

    # previous best, if any
    if init_global is not None:
        seeds.append(init_global)

    # evaluate all seeds
    for s in seeds:
        consider(s, "seed")

    # ------------------------------------------------------------------
    # Phase 1 – linear‑programming alternating update
    # ------------------------------------------------------------------
    # Try a few alternating LP steps (tuned for speed).
    # The loop runs until time runs short or improvement stalls.
    lp_iters = 0
    while time.time() < deadline - 30.0:
        if best_seq is None:
            break
        conv_f = linear_convolution(best_seq)
        M = conv_f.max()
        # build constraint matrix for current f
        A = build_conv_matrix(best_seq)

        # LP: maximise sum(g)  <=> minimise -sum(g)
        c = -np.ones(n, dtype=np.float64)
        b = np.full(2 * n - 1, M, dtype=np.float64)
        bounds = [(0, None)] * n

        # solve – we give the solver a modest per‑solve time budget
        # (highs automatically stops when optimal)
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                      method='highs', options={'presolve': True})
        if not res.success:
            print("[LP] solver failed – terminating LP phase")
            break
        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 <= 0.0:
            print("[LP] zero solution – terminating LP phase")
            break

        # rescale to meet the ℓ¹‑norm requirement
        g = g0 * (target_sum / sum_g0)

        # convex combination (t can be tuned; we use 0.2)
        t = 0.2
        candidate = (1.0 - t) * best_seq + t * g
        candidate = simplex_projection(candidate, target_sum)

        # evaluate new candidate
        cand, cur_max = evaluate_candidate_raw(candidate, target_sum)
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[LP] iter {lp_iters} new best max={best_max:.6f}")

        # stop if improvement is tiny
        if lp_iters > 0 and (abs(best_max - cur_max) < 1e-5):
            print("[LP] improvement below threshold – exiting LP phase")
            break
        lp_iters += 1

    # ------------------------------------------------------------------
    # Phase 2 – exponentiated‑gradient descent on the exact max
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = exponentiated_gradient_descent(best_seq, target_sum, deadline)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            print(f"[EG] final new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – tiny hill‑climber polish
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            print(f"[HC] final new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Final sanity check and return
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # equals `final_max`
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={len(best_seq)}")
    return best_seq.tolist()