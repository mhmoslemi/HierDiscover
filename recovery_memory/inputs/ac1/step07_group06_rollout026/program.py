"""
search_proposal.py

A deterministic search for a non‑negative step‑function (a list of heights)
that minimizes ``evaluate_sequence``.

The algorithm consists of four stages:

1️⃣ **Initialisation** –  take the previously best known sequence (if any)
   or a uniform start and normalise it so that Σa = √(2 n).  This makes the
   evaluation score equal to ``max(conv(a,a))``.

2️⃣ **Linear‑programming “flattening” loop** –  given the current a and its
   convolution maximum M, solve a linear program

        maximise   Σ b_j
        subject to  (a * b)_k ≤ M   for all k
                    b_j ≥ 0

   The matrix of the constraints is the linear convolution matrix of a.
   The optimal b is scaled back to the required ℓ¹‑norm and mixed with a
   (convex combination).  Repeating this step drives the convolution
   towards a flat profile, reducing the maximum value.

3️⃣ **Exponentiated‑gradient descent** –  a mirror‑descent step on the true
   max‑convolution (sub‑gradient taken from the active constraints) gives
   a fast local improvement on the simplex.

4️⃣ **Tiny hill‑climber** –  final polishing by moving tiny ε‑masses
   between two indices.

All phases respect the overall time budget (default 1000 s) and keep the
best sequence seen so far.  The returned list is ready for
``evaluate_sequence``.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Convolution utilities
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution of x with itself (length 2·n‑1)."""
    return np.convolve(x, x)


# ----------------------------------------------------------------------
# Euclidean projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector ``v`` onto the simplex of non‑negative vectors with sum ``s``."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.where(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Sub‑gradient of the max‑convolution (active shifts)
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """
    Sub‑gradient of ``max(conv)`` w.r.t. the vector ``a``.
    Works directly from the definition of the convolution.
    """
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    g = np.zeros_like(a)

    for k in active:
        if k < n:
            # indices 0 … k
            # contribution: 2 * a[k], a[k‑1], … , a[0]
            g[: k + 1] += 2.0 * a[k :: -1]
        else:
            # indices k‑(n‑1) … n‑1
            start = k - (n - 1)                  # first column that participates
            length = 2 * n - 1 - k               # how many terms are involved
            # reversed slice of a of length `length`
            g[start:] += 2.0 * a[n - 1 : n - length - 1 : -1]

    return g


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def exponentiated_gradient_descent(
    a: np.ndarray, target_sum: float, deadline: float
) -> np.ndarray:
    """Mirror‑descent on the simplex using the exact max‑convolution sub‑gradient."""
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
            print(f"[EG] iter {it:3d} new best max={best_max:.6f}")

        grad = max_conv_subgradient(a, conv)

        a_candidate = a * np.exp(-eta * grad)
        a_candidate = simplex_projection(a_candidate, target_sum)
        new_max = linear_convolution(a_candidate).max()

        if new_max < cur_max:
            a = a_candidate
            eta = min(eta * 1.05, 2.0)   # slowly increase step size
        else:
            eta *= 0.5
            if eta < 1e-6:
                # jitter to escape a plateau
                a = a + 1e-4 * np.random.randn(len(a))
                a = np.maximum(a, 0.0)
                a = simplex_projection(a, target_sum)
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
# Build the full linear‑convolution matrix of a (dense, shape (2n‑1, n))
# ----------------------------------------------------------------------
def build_conv_matrix(a: np.ndarray) -> np.ndarray:
    """Return the matrix M such that M @ b == conv(a, b) for any b."""
    n = a.shape[0]
    m = 2 * n - 1
    M = np.zeros((m, n), dtype=np.float64)
    for i in range(n):
        M[i : i + n, i] = a
    return M


# ----------------------------------------------------------------------
# Phase‑1: LP‑based flattening step
# ----------------------------------------------------------------------
def lp_flatten_step(
    a: np.ndarray, target_sum: float, deadline: float
) -> np.ndarray:
    """
    One iteration of the LP‑based “flattening”:
    * compute current max M,
    * solve maximise Σb   s.t. conv(a, b) ≤ M,
    * scale b to the required ℓ¹‑norm,
    * return a convex combination (t = 0.5) of a and the scaled b.
    """
    n = a.shape[0]
    conv_a = linear_convolution(a)
    M = conv_a.max()
    # Build constraint matrix
    A = build_conv_matrix(a)

    # Right‑hand side (M for every shift)
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)

    # Objective: maximise Σb → minimise −Σb
    c = -np.ones(n, dtype=np.float64)

    # Bounds: b_j ≥ 0
    bounds = [(0.0, None) for _ in range(n)]

    # Solve the LP (HiGHS – fast for these dimensions)
    res = linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )

    if not res.success:
        # If the LP fails, simply return the input unchanged.
        print("[LP] failed:", res.message)
        return a

    b_raw = res.x
    sum_b = b_raw.sum()
    if sum_b <= 0.0:
        return a

    # Scale to the required ℓ¹‑norm
    b_scaled = b_raw * (target_sum / sum_b)

    # Try a few mixing parameters and keep the best one.
    best_candidate = a
    best_max = M
    for t in (0.2, 0.5, 0.8):
        cand = (1.0 - t) * a + t * b_scaled
        cand = np.maximum(cand, 0.0)
        cand = simplex_projection(cand, target_sum)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_candidate = cand
    return best_candidate


# ----------------------------------------------------------------------
# Main entry point – respects the overall time budget
# ----------------------------------------------------------------------
def propose_candidate(
    seed: int = 42, budget_s: float = 1000.0, **kwargs
) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence``.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.15  # tiny safety margin

    # ------------------------------------------------------------------
    # Determine problem size (reuse a previously found sequence if present)
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        a = np.asarray(prev, dtype=np.float64)
        a = np.maximum(a, 0.0)
    else:
        n = 2000
        a = np.full(n, 1.0, dtype=np.float64)

    target_sum = math.sqrt(2.0 * n)          # Σa = √(2 n)
    a = a * (target_sum / a.sum())           # normalise
    best_a = a.copy()
    best_max = linear_convolution(best_a).max()
    print(f"[INIT] n={n}, initial max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Helper to keep the global best
    # ------------------------------------------------------------------
    def consider(candidate: np.ndarray, label: str = "") -> None:
        nonlocal best_a, best_max
        cur_max = linear_convolution(candidate).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = candidate.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – quick sanity seeds (uniform, random, previous best)
    # ------------------------------------------------------------------
    seeds = []

    # uniform
    seeds.append(np.full(n, target_sum / n))

    # a few random draws (ensure positivity)
    for _ in range(3):
        rand = np.random.rand(n)
        rand = rand * (target_sum / rand.sum())
        seeds.append(rand)

    # prior best (if any)
    if prev is not None:
        seeds.append(best_a)

    for s in seeds:
        consider(s, "seed")

    # ------------------------------------------------------------------
    # Phase 1 – LP based flattening loop
    # ------------------------------------------------------------------
    while time.time() < deadline - 30.0:  # keep ~30 s for later phases
        remaining = deadline - time.time()
        if remaining < 2.0:
            break
        a = lp_flatten_step(a, target_sum, deadline)
        consider(a, "LP")
        # occasional jitter to avoid being stuck
        if random.random() < 0.05:
            eps = 0.01 * target_sum / n
            a = a + eps * np.random.randn(n)
            a = np.maximum(a, 0.0)
            a = simplex_projection(a, target_sum)
            consider(a, "jit")

    # ------------------------------------------------------------------
    # Phase 2 – exponentiated‑gradient descent on the true max‑convolution
    # ------------------------------------------------------------------
    if time.time() < deadline - 20.0:
        a = exponentiated_gradient_descent(best_a, target_sum, deadline - 10.0)
        consider(a, "EG")

    # ------------------------------------------------------------------
    # Phase 3 – tiny hill‑climber refinement
    # ------------------------------------------------------------------
    if time.time() < deadline - 5.0:
        a = hill_climb(best_a, target_sum, deadline)
        consider(a, "HC")

    # ------------------------------------------------------------------
    # Final sanity checks and return
    # ------------------------------------------------------------------
    final_seq = simplex_projection(best_a, target_sum)
    final_max = linear_convolution(final_seq).max()
    # The official score would be 2·n·final_max / (target_sum**2) which equals final_max.
    print(
        f"Search finished – best max={final_max:.6f}, score={final_max:.6f}, length={len(final_seq)}"
    )
    return final_seq.tolist()