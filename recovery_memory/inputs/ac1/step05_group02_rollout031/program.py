"""
Hybrid optimizer for minimizing the maximal entry of a self‑convolution
under a fixed ℓ₁ norm.  The method consists of several stages:

0.   Generate a diverse pool of analytic and random seeds and keep the
     best (by exact max‑convolution).

1.   Iterative Linear‑Program (LP) refinement:  for the current
     sequence f with maximal convolution M, solve
         max Σ g_j   s.t.  f * g ≤ M ,  g ≥ 0 ,  g_j ≤ Σf .
     The LP gives a direction g that moves mass away from the indices
     responsible for the current maximum.  Full replacements and
     convex mixtures with g are accepted when they reduce the max.

2.   Large‑scale projected gradient descent on a smooth log‑sum‑exp
     surrogate of the max (high β, momentum) – many iterations.

3.   Sub‑gradient descent on the exact max (non‑smooth).

4.   Targeted simulated annealing that transfers mass from “hot”
     positions to cooler ones, updating the convolution in O(n).

5.   Final cheap hill‑climbing mass transfers.

All updates keep the vector on the simplex
{ x ≥ 0 , Σ x = √(2 n) }.  The routine respects a time budget
(default 1000 s) and returns the best sequence found.
"""

import math
import random
import time
from typing import List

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
# Fast linear convolution (full, length 2n‑1) via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def max_convolution(seq: np.ndarray) -> float:
    """Return max entry of the full self‑convolution of seq."""
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Surrogate gradient for the log‑sum‑exp approximation of max(conv)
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
# Projected (momentum) gradient descent on the surrogate.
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
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = max_convolution(seq)

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        # schedule β
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        # project gradient to the tangent of the simplex
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter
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
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = max_convolution(seq)

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()

        # uniform weighting over all maximal indices (sub‑gradient)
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

        cur_max = max_convolution(seq)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Targeted simulated‑annealing with exact O(n) convolution updates.
# ----------------------------------------------------------------------
def targeted_simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer SA that preferentially removes mass from indices that
    contribute most to the current maximal convolution entry."""
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    # initialise temperature (a fraction of the excess above 1)
    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9997
    base_eps = target_sum / n * 0.03  # typical transfer size

    while time.time() < deadline:
        # record best
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[TSA] new best max={best_max:.6f}")

        # locate (one of) the maximal indices
        max_val = cur_max
        max_idxs = np.where(conv >= max_val - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # compute contribution weights for donor selection
        start_i = max(0, k - (n - 1))
        end_i = min(n - 1, k)
        idx_range = np.arange(start_i, end_i + 1, dtype=int)
        contrib = seq[idx_range] * seq[k - idx_range]
        total_c = contrib.sum()
        if total_c > 0:
            probs = contrib / total_c
            i = int(np.random.choice(idx_range, p=probs))
        else:
            i = int(random.randrange(n))

        # choose a receiver uniformly (different from i)
        j = int(random.randrange(n - 1))
        if j >= i:
            j += 1

        if seq[i] <= 0:
            continue

        # transfer amount Δ
        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0:
            continue

        # ---------- exact convolution update (O(n)) ----------
        new_conv = conv.copy()

        # cross‑term 2·Δ·a (added at offset i, subtracted at offset j)
        new_conv[i : i + n] += 2.0 * delta * seq
        new_conv[j : j + n] -= 2.0 * delta * seq

        # quadratic term Δ²
        two_delta2 = 2.0 * delta * delta
        if 2 * i < new_conv.size:
            new_conv[2 * i] += delta * delta
        if 2 * j < new_conv.size:
            new_conv[2 * j] += delta * delta
        if i + j < new_conv.size:
            new_conv[i + j] -= two_delta2

        # numerical safety
        new_conv[new_conv < 0] = 0.0

        new_max = new_conv.max()

        # Metropolis acceptance
        accept = False
        if new_max < cur_max:
            accept = True
        else:
            prob = math.exp(-(new_max - cur_max) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            seq[i] -= delta
            seq[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = max_convolution(best_seq)
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = max_convolution(cand)
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming step: given f and current bound M, produce a partner g.
# ----------------------------------------------------------------------
def solve_lp_step(f: np.ndarray, M: float, target_sum: float) -> np.ndarray | None:
    """
    Solve
        max Σ g_j
        s.t.   (f * g)_k ≤ M   (for all k)
              0 ≤ g_j ≤ target_sum
    and return a normalized g (Σ g = target_sum).  Returns None on failure.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    # Build the constraint matrix A_ub where A_ub[k, j] = f_{k-j} if 0≤k-j<n else 0.
    A = np.empty((rows, n), dtype=np.float64)
    for k in range(rows):
        i_start = max(0, k - (n - 1))
        i_end = min(n, k + 1)
        length = i_end - i_start
        if length > 0:
            A[k, (k - i_end + 1) : (k - i_start + 1)] = f[i_start:i_end][::-1]
        else:
            A[k, :] = 0.0
    b = np.full(rows, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)  # maximise Σ g  → minimise −Σ g
    bounds = [(0, target_sum) for _ in range(n)]

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success:
        return None
    g0 = res.x
    sum_g0 = g0.sum()
    if sum_g0 <= 0:
        return None
    # Scale to the required ℓ₁ norm and project (just in case)
    g = g0 * (target_sum / sum_g0)
    g = np.maximum(g, 0.0)
    g = simplex_projection(g, target_sum)
    return g


# ----------------------------------------------------------------------
# Iterative LP refinement
# ----------------------------------------------------------------------
def lp_iterate(start_seq: np.ndarray, target_sum: float, deadline: float):
    """
    Repeatedly solve the LP defined in ``solve_lp_step`` starting from
    ``start_seq`` and accept any convex combination that lowers the
    max‑convolution.
    """
    eps = 1e-12
    seq = np.maximum(start_seq, eps)
    seq = simplex_projection(seq, target_sum)
    best_seq = seq.copy()
    best_max = max_convolution(best_seq)
    it = 0

    while time.time() < deadline - 5.0:
        it += 1
        f = best_seq
        M = best_max

        # solve LP for a partner g
        g = solve_lp_step(f, M, target_sum)
        if g is None:
            print("[LP] infeasible at iteration", it)
            break

        improved = False

        # 1) try full replacement
        cand = g
        cand_max = max_convolution(cand)
        if cand_max < best_max - 1e-12:
            best_seq, best_max = cand, cand_max
            improved = True
            print(f"[LP iter {it}] full replace improved max={best_max:.8f}")

        # 2) try a few convex mixtures
        for t in (0.75, 0.5, 0.25):
            cand = (1 - t) * f + t * g
            cand = simplex_projection(cand, target_sum)
            cand_max = max_convolution(cand)
            if cand_max < best_max - 1e-12:
                best_seq, best_max = cand, cand_max
                improved = True
                print(f"[LP iter {it}] mix t={t:.2f} improved max={best_max:.8f}")

        if not improved:
            print(f"[LP iter {it}] no improvement, ending LP phase")
            break

    return best_seq, best_max


# ----------------------------------------------------------------------
# Small helper to test a raw candidate and keep the global best.
# ----------------------------------------------------------------------
def try_candidate(cand_raw: np.ndarray, target_sum: float, best: dict, label: str = ""):
    total = cand_raw.sum()
    if total <= 0:
        return
    cand = cand_raw * (target_sum / total)
    cur_max = max_convolution(cand)
    if cur_max < best["max"]:
        best["max"] = cur_max
        best["seq"] = cand.copy()
        print(f"[{label}] new best max={cur_max:.8f}")


# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence``.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # safety margin

    # --------------------------------------------------------------
    # Fixed problem size (larger sizes increase LP cost dramatically)
    # --------------------------------------------------------------
    n = 2500
    target_sum = math.sqrt(2.0 * n)  # required ℓ₁ norm

    best = {"seq": None, "max": np.inf}

    # --------------------------------------------------------------
    # Phase 0 – diverse analytic and random seeds
    # --------------------------------------------------------------
    try_candidate(np.full(n, target_sum / n), target_sum, best, "uniform")

    x = np.arange(n, dtype=float) + 0.5
    for α in np.linspace(0.2, 3.0, 12):
        for β in np.linspace(0.2, 3.0, 12):
            cand = (x ** α) * ((n + 0.5 - x) ** β)
            try_candidate(cand, target_sum, best, f"beta α={α:.2f} β={β:.2f}")

    for γ in np.linspace(5e-4, 2e-2, 15):
        dist = np.abs(np.arange(n) - (n - 1) / 2)
        cand = np.exp(-γ * dist)
        try_candidate(cand, target_sum, best, f"exp γ={γ:.5f}")

    for p in np.linspace(0.5, 3.0, 10):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** p
        try_candidate(cand, target_sum, best, f"cos^p p={p:.2f}")

    for a in [0.2, 0.5, 1.0, 2.0, 5.0]:
        cand = np.random.gamma(a, size=n)
        try_candidate(cand, target_sum, best, f"gamma a={a}")

    for i in range(8):
        cand = np.random.rand(n)
        try_candidate(cand, target_sum, best, f"rand{i}")

    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0, 1, prev.size)
            xs_new = np.linspace(0, 1, n)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev.copy()
        try_candidate(cand, target_sum, best, "prev_best")

    if best["seq"] is not None:
        try_candidate(np.sort(best["seq"])[::-1], target_sum, best, "sorted_desc")

    # --------------------------------------------------------------
    # Phase 1 – LP based refinement
    # --------------------------------------------------------------
    if best["seq"] is not None:
        seq_lp, max_lp = lp_iterate(best["seq"], target_sum, deadline)
        if max_lp < best["max"]:
            best["seq"], best["max"] = seq_lp, max_lp
            print(f"[LP] overall best max after LP={max_lp:.8f}")

    # --------------------------------------------------------------
    # Phase 2 – Projected gradient descent + sub‑gradient refinement
    # --------------------------------------------------------------
    while time.time() < deadline - 30.0:
        remaining = deadline - time.time()
        if best["seq"] is not None and random.random() < 0.4:
            start = best["seq"] + 0.03 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.1, 0.3, 0.6, 1.0, 2.0])
            start = np.random.gamma(shape, size=n)

        slice_deadline = time.time() + min(40.0, remaining - 5.0)

        # gradient descent on the smooth surrogate
        seq_gd, max_gd = gradient_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=60000,
            beta_start=2.0,
            beta_end=5000.0,
            alpha0=0.6,
            mu=0.98,
        )
        if max_gd < best["max"]:
            best["seq"], best["max"] = seq_gd, max_gd
            print(f"[GD] improved max={max_gd:.8f}")

        # sub‑gradient refinement
        seq_sub, max_sub = subgradient_refine(
            seq_gd,
            target_sum,
            slice_deadline,
            max_iters=12000,
            alpha0=0.4,
        )
        if max_sub < best["max"]:
            best["seq"], best["max"] = seq_sub, max_sub
            print(f"[SubG] improved max={max_sub:.8f}")

    # --------------------------------------------------------------
    # Phase 3 – Targeted simulated annealing
    # --------------------------------------------------------------
    if best["seq"] is not None and time.time() < deadline - 10.0:
        seq_sa = targeted_simulated_annealing(best["seq"], target_sum, deadline)
        max_sa = max_convolution(seq_sa)
        if max_sa < best["max"]:
            best["seq"], best["max"] = seq_sa, max_sa
            print(f"[TSA] improved max={max_sa:.8f}")

    # --------------------------------------------------------------
    # Phase 4 – cheap hill‑climbing refinement
    # --------------------------------------------------------------
    if best["seq"] is not None and time.time() < deadline - 2.0:
        best_seq_proj = simplex_projection(best["seq"], target_sum)
        final_seq = hill_climb(best_seq_proj, target_sum, deadline)
        final_max = max_convolution(final_seq)
        if final_max < best["max"]:
            best["seq"], best["max"] = final_seq, final_max
            print(f"[HC] improved max={final_max:.8f}")

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    best_seq = simplex_projection(best["seq"], target_sum)
    final_max = max_convolution(best_seq)
    print(
        f"Search finished – best max={final_max:.8f}, "
        f"length={len(best_seq)}"
    )
    return best_seq.tolist()