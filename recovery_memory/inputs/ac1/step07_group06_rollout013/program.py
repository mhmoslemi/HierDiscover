"""Step‑function optimisation for minimise max(self‑convolution).

The algorithm combines:
  • diverse analytic/random seeds,
  • a linear‑programming step that maximises total mass while keeping
    the current max convolution bound,
  • a line‑search on the convex combination with the LP‑direction,
  • exponentiated‑gradient descent on the true max‑convolution,
  • a tiny hill‑climber for final polishing.

It respects the supplied time budget (default 1000 s) and returns the
best sequence found.
"""

import math
import random
import time
from typing import List

import numpy as np
import scipy.sparse
from scipy.optimize import linprog, minimize

# ----------------------------------------------------------------------
# Convolution utilities (FFT based, full linear convolution)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using a real FFT."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution a*b using a real FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]

# ----------------------------------------------------------------------
# Projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project a vector onto the simplex of non‑negative vectors with sum s."""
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
# Exponentiated‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Sub‑gradient of max(conv) w.r.t. a (active shifts only)."""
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


def exponentiated_gradient_descent(
    a: np.ndarray, target_sum: float, deadline: float
) -> np.ndarray:
    """Mirror‑descent on the simplex using the exact max‑convolution."""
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
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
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
# Build the sparse convolution matrix of a fixed vector f
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> scipy.sparse.csr_matrix:
    """Return a sparse matrix A such that A @ b = f * b (full linear conv)."""
    n = f.shape[0]
    rows = []
    cols = []
    data = []
    for k in range(2 * n - 1):
        j_start = max(0, k - (n - 1))
        j_end = min(n - 1, k)
        for j in range(j_start, j_end + 1):
            rows.append(k)
            cols.append(j)
            data.append(f[k - j])            # i = k - j
    return scipy.sparse.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))


# ----------------------------------------------------------------------
# Linear‑programming step (maximise Σb subject to f*b ≤ M)
# ----------------------------------------------------------------------
def lp_optimize(f: np.ndarray, M: float, target_sum: float) -> np.ndarray | None:
    """Solve the LP described in the text and return the scaled vector g."""
    n = f.shape[0]
    A = build_conv_matrix(f)               # (2n‑1) × n
    b_ub = np.full(2 * n - 1, M)           # (f * b) ≤ M
    c = -np.ones(n)                        # maximise Σb  → minimise -Σb
    bounds = [(0, None)] * n

    res = linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if not res.success or res.x is None:
        return None
    b = res.x
    sum_b = b.sum()
    if sum_b <= 0:
        return None
    # scale to the required ℓ¹‑norm
    g = b * (target_sum / sum_b)
    return g


# ----------------------------------------------------------------------
# Iterative LP‑based improvement of a candidate vector
# ----------------------------------------------------------------------
def improve_by_lp(
    f: np.ndarray, target_sum: float, deadline: float
) -> tuple[np.ndarray, float]:
    """Repeatedly apply the LP step and a line‑search on t∈{0.2,…,1.0}."""
    cur_max = linear_convolution(f).max()
    while time.time() < deadline:
        g = lp_optimize(f, cur_max, target_sum)
        if g is None:
            break

        improved = False
        best_local_f = f
        best_local_max = cur_max

        # try several convex‑combination weights
        for t in (0.2, 0.4, 0.6, 0.8, 1.0):
            cand = (1.0 - t) * f + t * g
            cand_max = linear_convolution(cand).max()
            if cand_max < best_local_max - 1e-12:
                best_local_max = cand_max
                best_local_f = cand
                improved = True

        if not improved:
            break          # no further progress
        f = best_local_f
        cur_max = best_local_max
        print(f"[LP] new max={cur_max:.6f}")

    return f, cur_max


# ----------------------------------------------------------------------
# Main entry point -----------------------------------------------------
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """Search for a non‑negative step‑function that minimises `evaluate_sequence`."""
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3        # safety margin

    # ------------------------------------------------------------------
    # Determine problem sizes to try (including the length of the previous best)
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    candidate_ns = [1024, 1500, 1926]            # three different lengths
    if prev is not None and len(prev) not in candidate_ns:
        candidate_ns.append(len(prev))

    best_seq = None
    best_score = np.inf

    for n in candidate_ns:
        if time.time() >= deadline:
            break
        target_sum = math.sqrt(2.0 * n)

        # ------------------------------------------------------------------
        # Seed generation for this length
        # ------------------------------------------------------------------
        if prev is not None and len(prev) == n:
            f = np.asarray(prev, dtype=float)
        elif prev is not None:
            # interpolate previous best to the new length
            x_old = np.arange(len(prev))
            x_new = np.linspace(0, len(prev) - 1, n)
            f = np.interp(x_new, x_old, np.asarray(prev, dtype=float))
        else:
            # a simple V‑shape seed (1/(1+β·dist)^p)
            idx = np.arange(n)
            dist = np.minimum(idx, n - 1 - idx)
            beta = 0.3
            p = 1.2
            f = 1.0 / ((1.0 + beta * dist) ** p)

        # ensure feasibility
        f = np.maximum(f, 0.0)
        f = f * (target_sum / f.sum())
        cur_max = linear_convolution(f).max()
        print(f"[seed n={n}] initial max={cur_max:.6f}")

        # ------------------------------------------------------------------
        # Phase 1 – LP refinement (majority of the budget)
        # ------------------------------------------------------------------
        if time.time() < deadline - 70.0:            # keep ~1 min for later phases
            f, cur_max = improve_by_lp(f, target_sum, deadline - 20.0)
            print(f"[LP finished n={n}] max={cur_max:.6f}")

        # ------------------------------------------------------------------
        # Phase 2 – exponentiated‑gradient polishing
        # ------------------------------------------------------------------
        if time.time() < deadline - 15.0:
            f = simplex_projection(f, target_sum)
            f = exponentiated_gradient_descent(f, target_sum, deadline)
            cur_max = linear_convolution(f).max()
            print(f"[EG polished n={n}] max={cur_max:.6f}")

        # ------------------------------------------------------------------
        # Phase 3 – tiny hill‑climber
        # ------------------------------------------------------------------
        if time.time() < deadline - 5.0:
            f = simplex_projection(f, target_sum)
            f = hill_climb(f, target_sum, deadline)
            cur_max = linear_convolution(f).max()
            print(f"[HC final n={n}] max={cur_max:.6f}")

        # ------------------------------------------------------------------
        # Record global best
        # ------------------------------------------------------------------
        if cur_max < best_score - 1e-12:
            best_score = cur_max
            best_seq = f.copy()
            print(f"[global] new best max={best_score:.6f} (len={n})")

    # ------------------------------------------------------------------
    # Final sanity check and return
    # ------------------------------------------------------------------
    if best_seq is None:
        # fallback – uniform distribution of moderate length
        n = 1024
        target_sum = math.sqrt(2.0 * n)
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, math.sqrt(2.0 * len(best_seq)))
    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max={final_max:.6f}, length={len(best_seq)}")
    return best_seq.tolist()