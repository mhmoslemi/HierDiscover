"""
Propose a step‑height sequence that minimizes ``evaluate_sequence``.
The objective is 2·n·max(conv(a,a))/sum(a)^2.  Since the algorithm
is homogeneous we may normalise the L1‑norm to √(2·n) and directly
minimise the infinity‑norm of the self‑convolution.

The optimiser proceeds in three stages:

1. **Linear‑programming (LP) refinement** – for a fixed sequence f we
   solve a linear programme that finds a non‑negative vector g of
   maximal L1‑norm under the *linear* constraints (f∗g)_k ≤ M,
   where M = max(f∗f).  After scaling g to the required norm we
   move partially towards g (convex combination).  Repeating this
   step monotonically reduces the peak of the convolution.

2. **Smooth surrogate gradient descent (Adam)** – after the LP stage
   the sequence is refined by minimising a log‑sum‑exp surrogate of
   the max‑convolution.  The surrogate becomes tighter as the
   temperature β is annealed to a large value; Adam adapts the step‑size.

3. **Local hill‑climbing** – tiny mass transfers between two positions
   are performed while staying on the simplex; any improvement is kept.

All updates respect the simplex {x ≥ 0, Σx = √(2·n)}.
The routine observes the supplied time budget (default 1000 s) and
returns the best sequence discovered.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    rho = np.where(u - cssv / np.arange(1, n + 1) > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast linear convolution via FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient of the log‑sum‑exp smooth max of a*a
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Gradient of (1/β)·log Σ_i exp(β·(a*a)_i) w.r.t. a.
    Returns a vector of length len(a).
    """
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        # all under‑flow → gradient from the exact max entry
        w = np.zeros_like(w_raw)
        w[conv.argmax()] = 1.0
    else:
        w = w_raw / w_sum
    rev = a[::-1]
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Adam optimiser on the smooth surrogate
# ----------------------------------------------------------------------
def adam_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 30000,
    beta_start: float = 5.0,
    beta_end: float = 3000.0,
    alpha: float = 0.5,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
):
    """
    Projected Adam on the log‑sum‑exp surrogate of max(a*a).
    Returns (best_seq, best_max_conv).
    """
    n = init_seq.shape[0]
    a = simplex_projection(init_seq, target_sum)
    m = np.zeros_like(a)
    v = np.zeros_like(a)

    best_seq = a.copy()
    best_val = linear_convolution(a).max()

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(a)
        cur_val = conv.max()
        if cur_val < best_val - 1e-12:
            best_val = cur_val
            best_seq = a.copy()

        # anneal β linearly
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = surrogate_gradient(a, beta, conv)

        # Adam update (zero‑mean step to keep sum unchanged)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)

        m_hat = m / (1 - beta1 ** it)
        v_hat = v / (1 - beta2 ** it)

        step = alpha / (np.sqrt(v_hat) + eps)
        a_new = a - step * m_hat

        # enforce non‑negativity and the simplex
        a_new = np.maximum(a_new, 0.0)
        a = simplex_projection(a_new, target_sum)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Simple hill‑climber (mass transfer) – stays on the simplex
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Tiny mass transfers between two positions while staying feasible."""
    n = seq.shape[0]
    best = seq.copy()
    best_val = linear_convolution(best).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_val:
            best_val = cur
            best = cand
    return best


# ----------------------------------------------------------------------
# Build the convolution matrix A where (A @ g) = linear_convolution(f, g)
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """Return dense matrix A of shape (2n‑1,n) such that A@g = f∗g."""
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    # each column i contributes f to rows i … i+n‑1
    for i in range(n):
        A[i : i + n, i] = f
    return A


# ----------------------------------------------------------------------
# Single LP refinement step (maximise L1 of g under (f∗g)≤M)
# ----------------------------------------------------------------------
def lp_refine(f: np.ndarray, target_sum: float, M: float, t: float = 0.5):
    """
    Solve   max Σ g_j   s.t. (f∗g)_k ≤ M, g ≥ 0.
    Return the updated sequence f' = (1‑t)·f + t·g_scaled,
    where g_scaled is rescaled to the required L1‑norm.
    """
    n = f.shape[0]
    A = build_conv_matrix(f)
    b = np.full(A.shape[0], M, dtype=np.float64)
    c = -np.ones(n)                     # minimise –Σ g  → maximise Σ g
    bounds = [(0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs", options={"presolve": True})
    if not res.success:
        return f, M, False

    g = res.x
    sum_g = g.sum()
    if sum_g == 0.0:
        return f, M, False

    # scale to the target L1‑norm
    g = g * (target_sum / sum_g)

    # convex combination
    f_new = (1.0 - t) * f + t * g
    f_new = simplex_projection(f_new, target_sum)

    new_M = linear_convolution(f_new).max()
    improved = new_M < M - 1e-12
    return f_new, new_M, improved


# ----------------------------------------------------------------------
# Main optimisation entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises the
    ``evaluate_sequence`` score.  The routine respects the supplied time
    budget (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # keep a short safety margin for the final return
    deadline = start_time + budget_s - 0.4

    # ------------------------------------------------------------
    # Problem size – keep it modest for the LP stage
    # ------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 1500                     # a comfortable size for dense LPs
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # required L¹‑norm

    # ------------------------------------------------------------
    # Phase 1 – initialise with a simple edge‑heavy shape
    # ------------------------------------------------------------
    # V‑shape (large mass near the ends, small in the centre)
    i = np.arange(n)
    dist = np.abs(i - (n - 1) / 2)                     # distance to centre
    vshape = 1.0 / (1.0 + 5.0 * dist) ** 2            # β≈5, p≈2
    cand = vshape / vshape.sum() * target_sum
    best_seq = cand.copy()
    best_score = linear_convolution(best_seq).max()
    print(f"[init] start score = {best_score:.6f}")

    # ------------------------------------------------------------
    # Phase 2 – LP driven refinement (repeat while time permits)
    # ------------------------------------------------------------
    f = best_seq.copy()
    cur_M = best_score
    lp_iters = 0
    while time.time() < deadline - 30.0:      # reserve time for GD & HC
        f, new_M, improved = lp_refine(f, target_sum, cur_M, t=0.5)
        lp_iters += 1
        if improved:
            cur_M = new_M
            if cur_M < best_score:
                best_score = cur_M
                best_seq = f.copy()
                print(f"[LP {lp_iters}] improved score = {best_score:.6f}")
        else:
            # no further progress – break the LP loop
            break

    # ------------------------------------------------------------
    # Phase 3 – Adam gradient descent on a smooth max surrogate
    # ------------------------------------------------------------
    gd_start = time.time()
    while time.time() < deadline - 15.0:
        # random warm‑start: perturb current best a little
        start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        start = np.maximum(start, 0.0)
        start = simplex_projection(start, target_sum)

        slice_dead = time.time() + min(20.0, deadline - time.time() - 5.0)
        local_seq, local_score = adam_descent(
            start,
            target_sum,
            slice_dead,
            max_iters=25000,
            beta_start=5.0,
            beta_end=3000.0,
            alpha=0.6,
        )
        if local_score < best_score:
            best_score = local_score
            best_seq = local_seq.copy()
            print(f"[GD] new global best = {best_score:.6f}")

        # also check the monotone decreasing rearrangement (often improves)
        sorted_desc = np.sort(local_seq)[::-1]
        s_desc = linear_convolution(sorted_desc).max()
        if s_desc < best_score:
            best_score = s_desc
            best_seq = sorted_desc.copy()
            print(f"[GD‑sorted] improved global best = {best_score:.6f}")

    # ------------------------------------------------------------
    # Phase 4 – final cheap hill climbing
    # ------------------------------------------------------------
    final_seq = hill_climb(best_seq, target_sum, deadline)
    final_score = linear_convolution(final_seq).max()
    if final_score < best_score:
        best_score = final_score
        best_seq = final_seq

    # ------------------------------------------------------------
    # Return the best sequence (plain Python list)
    # ------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)   # eliminate drift
    print(f"Search finished – best score = {best_score:.6f} – length = {len(best_seq)}")
    return best_seq.tolist()