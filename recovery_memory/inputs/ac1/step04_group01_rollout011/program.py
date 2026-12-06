"""
Propose a low‑score step‑function.

Algorithm outline
-----------------
1.   Basic analytic families (uniform, V‑shape, blocks, sinusoid,
     logistic, random Gamma) give a quick first bound.
2.   Projected gradient descent on a smooth log‑sum‑exp surrogate of
     the convolution max, followed by a short sub‑gradient descent,
     further lowers the bound.
3.   **Frank–Wolfe LP step** – solve a linear programme that finds a
     vector `g` with the largest ℓ₁‑norm under the current
     convolution cap `M`.  The convex combination `f←(1‑t)f+t g`
     (with a back‑tracking line search) strictly reduces the
     maximum convolution.  This step is the main novelty over the
     prior solution.
4.   Targeted simulated‑annealing with exact O(n) convolution updates
     refines the result.
5.   A cheap hill‑climber finishes the search.

All updates keep the vector on the simplex
    {x ≥ 0, Σ x = √(2 n)}.
The routine respects the 1000 s time budget and returns the best
sequence found.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σ x = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                # descending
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


# ----------------------------------------------------------------------
# Surrogate gradient of the log‑sum‑exp approximation of max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    ∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ).
    Uses one convolution (via np.convolve) on a reversed copy.
    """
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
    max_iters: int = 30000,
    beta_start: float = 3.0,
    beta_end: float = 2000.0,
    alpha0: float = 0.7,
    mu: float = 0.95,
):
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
            print(f"[GD] iter {it} new best max={best_max:.6f}")

        # schedule for beta (smoothness)
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = surrogate_gradient(seq, beta, conv)

        # direction that keeps the sum unchanged
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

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
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()

        # uniform weighting over all indices achieving the maximum
        mask = (conv >= max_c - 1e-12).astype(float)
        cnt = mask.sum()
        if cnt == 0:
            w = np.zeros_like(conv)
        else:
            w = mask / cnt

        rev = seq[::-1]
        tmp = np.convolve(rev, w, mode="full")
        grad = 2.0 * tmp[n - 1 : n - 1 + n]

        direction = -grad
        direction -= direction.mean()
        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * direction
        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SubG] iter {it} new best max={best_max:.6f}")

    return best_seq, best_max


# ----------------------------------------------------------------------
# Frank–Wolfe style LP improvement.
# ----------------------------------------------------------------------
def frank_wolfe_optimize(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20,
) -> (np.ndarray, float):
    """
    Perform a few Frank–Wolfe iterations:
    solve   max Σ b_j   s.t. b ≥ 0, (f * b) ≤ M,
    then move towards the solution with a line search.
    """
    seq = simplex_projection(init_seq, target_sum)
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        conv = linear_convolution(seq)
        cur_max = conv.max()

        # Build the convolution matrix A where A @ b = f * b
        # Column j of A is seq placed from row j to j+n-1
        rows = 2 * n - 1
        A = np.zeros((rows, n), dtype=np.float64)
        for j in range(n):
            A[j : j + n, j] = seq

        # Linear programme: maximise Σ b_j  (i.e. minimise –Σ b_j)
        c = -np.ones(n, dtype=np.float64)
        b_ub = np.full(rows, cur_max, dtype=np.float64)
        bounds = [(0.0, None)] * n

        # HiGHS is fast for medium sized dense LPs
        options = {"presolve": True, "time_limit": max(0.5, deadline - time.time())}
        res = linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options=options,
        )
        if not res.success:
            print(f"[FW] LP failed at iteration {it} – {res.message}")
            break

        b0 = res.x
        sum_b = b0.sum()
        if sum_b <= 0:
            break
        # Scale to the required ℓ₁‑norm
        g = b0 * (target_sum / sum_b)

        # Try a few convex‑combination parameters and keep the best
        best_local_seq = seq
        best_local_max = cur_max
        # aggressive to conservative t's
        for t in (1.0, 0.75, 0.5, 0.25, 0.125):
            cand = (1.0 - t) * seq + t * g
            cand_max = linear_convolution(cand).max()
            if cand_max < best_local_max - 1e-12:
                best_local_max = cand_max
                best_local_seq = cand
                # early exit if we reach a good reduction
                if t == 1.0:
                    break

        if best_local_max < best_max - 1e-12:
            best_max = best_local_max
            best_seq = best_local_seq.copy()
            print(f"[FW] iter {it} new best max={best_max:.6f}")

        seq = best_local_seq

    return best_seq, best_max


# ----------------------------------------------------------------------
# Targeted simulated‑annealing with exact O(n) convolution updates.
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    # temperature based on gap to the trivial lower bound 1.0
    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.04   # a bit larger than before

    while time.time() < deadline:
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.6f}")

        # donor proportional to its mass, receiver uniform
        if seq.sum() == 0:
            break
        i = np.random.choice(n, p=seq / target_sum)
        j = np.random.randint(0, n)
        if i == j or seq[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        # O(n) exact update of the convolution
        new_conv = conv.copy()

        # add 2·Δ·a at offset i, subtract at offset j
        new_conv[i : i + n] += 2.0 * delta * seq
        new_conv[j : j + n] -= 2.0 * delta * seq

        # quadratic terms
        two_delta2 = 2.0 * delta * delta
        if 2 * i < new_conv.size:
            new_conv[2 * i] += delta * delta
        if 2 * j < new_conv.size:
            new_conv[2 * j] += delta * delta
        if i + j < new_conv.size:
            new_conv[i + j] -= two_delta2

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
# Simple hill‑climber (tiny mass transfers).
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
        if cur < best_max - 1e-12:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # safety margin

    # ------------------------------------------------------------------
    # Problem size – reuse previous construction if present, else 2000.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2000
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # required ℓ¹‑norm

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to test a raw candidate (scales to target sum and records)
    # ------------------------------------------------------------------
    def try_candidate(cand_raw: np.ndarray, label: str = ""):
        nonlocal best_seq, best_max
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_sum / total)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – cheap analytic families
    # ------------------------------------------------------------------
    # 1. Uniform
    try_candidate(np.full(n, target_sum / n), "uniform")

    # 2. V‑shapes
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 20):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            try_candidate(cand, f"Vshape p={p} β={beta:.4f}")

    # 3. Piecewise constant blocks
    for outer_frac in [0.02, 0.04, 0.06, 0.08, 0.10]:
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
            try_candidate(cand, f"piecewise outer={outer_sz} mass={outer_mass:.2f}")

    # 4. Sinusoidal (always positive)
    cand = np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1
    try_candidate(cand, "sinusoid")

    # 5. Logistic (smooth step)
    scale = n / 10.0
    cand = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
    try_candidate(cand, "logistic")

    # 6. Random Gamma draws
    for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
        raw = np.random.gamma(alpha, size=n)
        try_candidate(raw, f"gamma α={alpha}")

    # 7. Pure random vectors
    for i in range(6):
        try_candidate(np.random.rand(n), f"rand{i}")

    # 8. Global previous best (if any)
    if init_global is not None:
        try_candidate(init_global, "prev_best")

    # 9. Sorted descending version of current best (may help LP)
    if best_seq is not None:
        try_candidate(np.sort(best_seq)[::-1], "sorted_desc")

    # ------------------------------------------------------------------
    # Phase 1 – multi‑start projected gradient descent (log‑sum‑exp)
    # ------------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 20.0:          # leave time for later phases
            break

        if best_seq is not None and random.random() < 0.35:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.1, 0.4, 0.8, 1.2, 2.0])
            start = np.random.gamma(shape, size=n)

        slice_deadline = time.time() + min(30.0, remaining - 5.0)

        seq_gd, max_gd = gradient_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=40000,
            beta_start=3.0,
            beta_end=2000.0,
            alpha0=0.7,
            mu=0.95,
        )
        if max_gd < best_max - 1e-12:
            best_max = max_gd
            best_seq = seq_gd.copy()
            print(f"[GD] global best max={best_max:.6f}")

        # short sub‑gradient refinement
        seq_sub, max_sub = subgradient_refine(seq_gd, target_sum, slice_deadline, max_iters=8000)
        if max_sub < best_max - 1e-12:
            best_max = max_sub
            best_seq = seq_sub.copy()
            print(f"[SubG] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – Frank–Wolfe LP improvement
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_fw, max_fw = frank_wolfe_optimize(best_seq, target_sum, deadline, max_iters=12)
        if max_fw < best_max - 1e-12:
            best_max = max_fw
            best_seq = seq_fw.copy()
            print(f"[FW] after LP new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – targeted simulated annealing (mass transfers)
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_sa = best_seq.copy()
        seq_sa = simplex_projection(seq_sa, target_sum)
        seq_sa = simulated_annealing(seq_sa, target_sum, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_max - 1e-12:
            best_max = max_sa
            best_seq = seq_sa.copy()
            print(f"[SA] final best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – cheap hill‑climbing refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final projection and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # should equal final_max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()