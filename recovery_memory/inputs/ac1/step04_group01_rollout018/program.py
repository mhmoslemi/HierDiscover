"""
Propose a low‑score step‑function.

Algorithm (≈ 30 s per LP iteration):
1. Build an initial candidate from several analytic families
   (uniform, V‑shapes, piecewise constant, sinusoid, random Gamma).
2. Repeatedly solve a linear program
        max   Σ g_j
        s.t.  f * g ≤ M            (elementwise)
              g ≥ 0
   where f is the current sequence and M = max(f*f).
   The solution g puts mass where f is small.  After scaling g to the
   required L¹‑norm we mix f←(1‑t)f + t·g (t decreasing) and keep the
   improvement.  This is the “alternating LP” idea from the reference.
3. With the best sequence found, run a few iterations of the smooth
   log‑sum‑exp gradient descent (already supplied) to polish the shape.
4. Finish with a cheap hill‑climber that makes tiny mass‑transfer
   moves.

All updates keep the vector on the simplex {x ≥ 0, Σx = √(2n)}.
The routine respects the time budget (default 1000 s) and returns the
best sequence found.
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
# Fast full linear convolution via FFT (exact for our lengths)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Build dense convolution matrix A such that A @ g = f * g
# (f is fixed, g is variable).  Shape: (2n‑1) × n.
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    # each column i contributes f[i] to rows i .. i+n‑1
    for i in range(n):
        A[i : i + n, i] = f[i]
    return A


# ----------------------------------------------------------------------
# Simple gradient descent on a log‑sum‑exp surrogate (for polishing)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇ ( (1/β)·log Σ exp(β·(a*a)_i) )."""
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


def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 15000,
    beta_start: float = 5.0,
    beta_end: float = 1500.0,
    alpha0: float = 0.7,
    mu: float = 0.95,
):
    """Projected momentum GD on the smooth surrogate."""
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
        direction -= direction.mean()        # keep sum unchanged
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
# Very cheap hill‑climber (tiny mass transfers)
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
            print(f"[HC] new best max={best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Alternating linear‑program improvement (core of this submission)
# ----------------------------------------------------------------------
def lp_refine(
    start_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_outer_iters: int = 30,
    mixing_initial: float = 0.5,
) -> np.ndarray:
    """
    Repeatedly:
        solve   max Σ g   s.t.   f * g ≤ M , g ≥ 0
        scale g to the target L¹‑norm
        mix f ← (1‑t) f + t g   with decreasing t
    until no improvement or time runs out.
    """
    f = start_seq.copy()
    n = f.shape[0]
    best_max = linear_convolution(f).max()
    best_seq = f.copy()

    it = 0
    while time.time() < deadline and it < max_outer_iters:
        it += 1
        M = best_max

        # build convolution matrix for current f
        A = build_conv_matrix(f)

        # linear program: maximise sum(g)  → minimise -sum(g)
        c = -np.ones(n)
        b_ub = np.full(2 * n - 1, M)

        res = linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=(0, None),
            method="highs",
            options={"presolve": True, "time_limit": max(0.0, deadline - time.time())},
        )
        if not res.success:
            print("[LP] linprog failed; exiting LP loop")
            break

        g = res.x
        sum_g = g.sum()
        if sum_g <= 1e-12:
            print("[LP] trivial solution, stop")
            break

        # scale g to the required L¹‑norm
        g = g * (target_sum / sum_g)

        # mixing step size (decrease slowly)
        t = mixing_initial / (it + 1)
        new_f = (1.0 - t) * f + t * g
        new_f = simplex_projection(new_f, target_sum)

        new_max = linear_convolution(new_f).max()
        if new_max < best_max - 1e-9:
            best_max = new_max
            f = new_f
            best_seq = f.copy()
            print(f"[LP] iter {it:2d} improved max={best_max:.6f}")
        else:
            # no progress – stop early
            print("[LP] no improvement, terminating LP phase")
            break

    return best_seq


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑function that minimises evaluate_sequence.
    The routine respects the supplied time budget and returns the best sequence.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # safety margin

    # ------------------------------------------------------------------
    # Problem size (use existing construction if available)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2500
        init_global = None

    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Phase 0 – cheap analytic families (store the best so far)
    # ------------------------------------------------------------------
    best_seq = None
    best_max = np.inf

    def try_candidate(cand_raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_sum / total)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # 1. Uniform
    try_candidate(np.full(n, target_sum / n), "uniform")

    # 2. V‑shapes (power‑law decay)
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

    # 6. Random Gamma draws (several shapes)
    for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
        raw = np.random.gamma(alpha, size=n)
        try_candidate(raw, f"gamma α={alpha}")

    # 7. Pure random vectors
    for i in range(6):
        try_candidate(np.random.rand(n), f"rand{i}")

    # 8. Global previous best (if any)
    if init_global is not None:
        try_candidate(init_global, "prev_best")

    # 9. Sorted descending version of the current best (might help LP)
    if best_seq is not None:
        try_candidate(np.sort(best_seq)[::-1], "sorted_desc")

    # ------------------------------------------------------------------
    # Phase 1 – alternating linear‑program refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        remaining = deadline - time.time()
        # allocate roughly half the remaining budget to LP, the rest to polishing
        lp_deadline = time.time() + max(5.0, remaining * 0.5)

        best_seq = lp_refine(best_seq, target_sum, lp_deadline, max_outer_iters=30)

        best_max = linear_convolution(best_seq).max()
        print(f"[LP‑final] best max after LP = {best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – smooth surrogate gradient descent (polishing)
    # ------------------------------------------------------------------
    if best_seq is not None:
        remaining = deadline - time.time()
        if remaining > 10.0:
            gd_deadline = time.time() + remaining * 0.6
            seq_gd, max_gd = gradient_descent(
                best_seq,
                target_sum,
                gd_deadline,
                max_iters=25000,
                beta_start=3.0,
                beta_end=2000.0,
                alpha0=0.6,
                mu=0.95,
            )
            if max_gd < best_max:
                best_max = max_gd
                best_seq = seq_gd.copy()
                print(f"[GD‑polish] improved max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – cheap hill‑climbing refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        remaining = deadline - time.time()
        if remaining > 2.0:
            best_seq = simplex_projection(best_seq, target_sum)
            best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final projection and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)

    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # = final_max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()