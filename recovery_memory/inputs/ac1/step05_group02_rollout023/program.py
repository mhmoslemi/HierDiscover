"""
Hybrid search for a non‑negative step‑height sequence that minimizes
evaluate_sequence (i.e. the maximal entry of the self‑convolution).

The pipeline:

1.  Build a collection of analytic seeds (uniform, beta‑shaped,
    exponential, cosine‑power, random, previous best).
2.  For each seed run an *alternating LP refinement*:
        – given the current f, compute M = max(f*f).
        – solve a linear program   maximize  Σ g_i
                                   s.t.      (f * g)_k ≤ M   for all k,
                                             g_i ≥ 0.
        – scale g to the required L¹‑norm and replace
          f ← (1‑t)·f + t·g (t shrinks with the iteration count).
        – keep the best f seen.
   This implements the “f‑g alternating” scheme from the literature,
   but all LP work is done explicitly with SciPy’s HiGHS solver.
3.  After the LP stage, a short projected‑gradient descent on a smooth
    log‑sum‑exp surrogate (and a few sub‑gradient iterations) polish the
    result.
4.  Finally a cheap hill‑climber performs tiny mass transfers.
   The whole routine respects the supplied time budget (default 1000 s)
   and returns the best sequence found.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Simplex projection (onto {x ≥ 0, Σx = s})
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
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
# Fast full linear convolution via real FFT (O(n log n))
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient for log‑sum‑exp approximation of max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) )."""
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[conv.argmax()] = 1.0
    else:
        w = w_raw / w_sum
    rev = a[::-1]
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected (momentum) gradient descent on the smooth surrogate.
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20000,
    beta_start: float = 5.0,
    beta_end: float = 1000.0,
    alpha0: float = 0.5,
    mu: float = 0.9,
) -> Tuple[np.ndarray, float]:
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()          # stay on the simplex tangent
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        if it % 500 == 0:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient descent on the exact max‑convolution (non‑smooth).
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 5000,
    alpha0: float = 0.3,
) -> Tuple[np.ndarray, float]:
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()

        mask = (conv >= max_c - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = seq[::-1]
        tmp = np.convolve(rev, w, mode="full")
        grad = 2.0 * tmp[n - 1 : n - 1 + n]

        direction = -grad
        direction -= direction.mean()
        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * direction
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Tiny hill‑climber (mass‑swap moves).
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming refinement (the “f‑g alternating” step).
# ----------------------------------------------------------------------
def lp_refine_one_step(f: np.ndarray, M: float) -> np.ndarray:
    """
    Solve   max Σ g_i   s.t.   (f * g)_k ≤ M  (for all k),  g_i ≥ 0.
    Returns the optimal g (unscaled).
    """
    n = f.shape[0]
    rows = 2 * n - 1

    # Build dense constraint matrix A where A[k, j] = f_{k-j} if in range.
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j : j + n, j] = f

    b = np.full(rows, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)  # maximise sum(g)  → minimise -sum(g)

    # SciPy HiGHS linear programme
    res = linprog(
        c,
        A_ub=A,
        b_ub=b,
        bounds=[(0, None)] * n,
        method="highs",
        options={"presolve": True},
    )
    if not res.success:
        raise RuntimeError("LP failed: " + res.message)
    return res.x


def refine_sequence_lp(seq: np.ndarray, deadline: float) -> Tuple[np.ndarray, float]:
    """
    Repeated alternating LP + optional sub‑gradient refinement.
    Returns the best sequence discovered and its max‑convolution value.
    """
    n = seq.shape[0]
    target_sum = math.sqrt(2.0 * n)

    seq = simplex_projection(seq, target_sum)
    best_seq = seq.copy()
    best_val = linear_convolution(seq).max()

    it = 0
    while time.time() < deadline:
        it += 1
        conv = linear_convolution(seq)
        M = conv.max()

        # ---- solve LP for g ----
        try:
            g_raw = lp_refine_one_step(seq, M)
        except RuntimeError:
            break

        sum_g = g_raw.sum()
        if sum_g <= 0:
            break

        # Scale to the required L1‑norm
        scale = target_sum / sum_g
        g = g_raw * scale

        # Diminishing convex‑combination step
        t = 0.5 / math.sqrt(it)
        if t > 0.5:
            t = 0.5
        seq = (1.0 - t) * seq + t * g
        seq = simplex_projection(seq, target_sum)

        cur_val = linear_convolution(seq).max()
        if cur_val < best_val - 1e-12:
            best_val = cur_val
            best_seq = seq.copy()
            print(f"[LP] iter {it} new best max={best_val:.8f}")

        # occasional brief sub‑gradient polishing
        if it % 5 == 0:
            sub_dl = time.time() + min(0.5, deadline - time.time())
            seq_sub, sub_val = subgradient_refine(
                seq, target_sum, sub_dl, max_iters=200, alpha0=0.4
            )
            if sub_val < best_val:
                best_val = sub_val
                best_seq = seq_sub.copy()
                seq = seq_sub
                print(f"[LP+Sub] iter {it} new best max={best_val:.8f}")

        # stop early if we are running out of time
        if deadline - time.time() < 2.0:
            break

    return best_seq, best_val


# ----------------------------------------------------------------------
# Main entry point required by the grader.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimizes
    evaluate_sequence (i.e. the maximal auto‑convolution entry).
    The routine respects the supplied time budget and returns the best
    sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # safety margin

    # --------------------------------------------------------------
    # Problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, prev.size)
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)

    best_seq = None
    best_max = np.inf

    def record_candidate(cand_raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_sum / total)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 0 – Analytic families (quick cheap seeds)
    # --------------------------------------------------------------
    record_candidate(np.full(n, target_sum / n), "uniform")

    xs = np.arange(n, dtype=float) + 0.5
    for alpha in np.linspace(0.2, 3.0, 8):
        for beta in np.linspace(0.2, 3.0, 8):
            cand = (xs ** alpha) * ((n + 0.5 - xs) ** beta)
            record_candidate(cand, f"beta a={alpha:.2f} b={beta:.2f}")

    for gamma in np.linspace(5e-4, 2e-2, 10):
        dist = np.abs(np.arange(n) - (n - 1) / 2)
        cand = np.exp(-gamma * dist)
        record_candidate(cand, f"exp g={gamma:.5f}")

    for p in np.linspace(0.5, 3.0, 8):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** p
        record_candidate(cand, f"cos p={p:.2f}")

    for a in [0.2, 0.5, 1.0, 2.0]:
        cand = np.random.gamma(a, size=n)
        record_candidate(cand, f"gamma a={a}")

    for i in range(4):
        cand = np.random.rand(n)
        record_candidate(cand, f"rand{i}")

    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0, 1, prev.size)
            xs_new = np.linspace(0, 1, n)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev
        record_candidate(cand, "prev_best")

    if best_seq is not None:
        record_candidate(np.sort(best_seq)[::-1], "sorted_desc")

    # --------------------------------------------------------------
    # Phase 1 – Alternating LP refinement
    # --------------------------------------------------------------
    init_pool = []
    if best_seq is not None:
        init_pool.append(best_seq.copy())
    # add a few random starting points
    for _ in range(3):
        init_pool.append(np.random.rand(n))

    for idx, init in enumerate(init_pool):
        remaining = deadline - time.time()
        if remaining < 30.0:
            break
        # allocate a slice of the remaining budget (up to ~3 min per run)
        slice_deadline = time.time() + min(180.0, remaining - 5.0)
        seq_refined, val = refine_sequence_lp(init, slice_deadline)
        if val < best_max:
            best_max = val
            best_seq = seq_refined.copy()
            print(f"[LP_refine {idx}] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 2 – Gradient‑descent polishing (smooth surrogate)
    # --------------------------------------------------------------
    if best_seq is not None:
        remaining = deadline - time.time()
        if remaining > 15.0:
            gd_deadline = time.time() + min(40.0, remaining - 5.0)
            seq_gd, max_gd = gradient_descent(
                best_seq,
                target_sum,
                gd_deadline,
                max_iters=60000,
                beta_start=5.0,
                beta_end=5000.0,
                alpha0=0.5,
                mu=0.95,
            )
            if max_gd < best_max:
                best_max = max_gd
                best_seq = seq_gd.copy()
                print(f"[GD] new best max={best_max:.8f}")

            # short sub‑gradient refinement
            sub_deadline = time.time() + min(30.0, deadline - time.time())
            seq_sub, max_sub = subgradient_refine(
                best_seq, target_sum, sub_deadline, max_iters=8000, alpha0=0.3
            )
            if max_sub < best_max:
                best_max = max_sub
                best_seq = seq_sub.copy()
                print(f"[SubG] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 3 – Final cheap hill‑climber
    # --------------------------------------------------------------
    if best_seq is not None:
        remaining = deadline - time.time()
        if remaining > 5.0:
            seq_hc = hill_climb(best_seq, target_sum, time.time() + remaining)
            val_hc = linear_convolution(seq_hc).max()
            if val_hc < best_max:
                best_max = val_hc
                best_seq = seq_hc.copy()
                print(f"[HC] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    if best_seq is None:
        raise RuntimeError("No feasible candidate generated")

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max={final_max:.8f}, length={len(best_seq)}")
    return best_seq.tolist()