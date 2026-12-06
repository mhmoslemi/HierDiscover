"""
Hybrid search for a step‑function that minimises the peak of its self‑convolution.
The algorithm consists of four phases:

1. Analytic families – a rich set of parametrised shapes (uniform,
   beta‑shaped, monotone power, left‑exponential, inverse power, ramps,
   logistic, random draws, previous best).  Each candidate is renormalised
   to the required ℓ¹‑norm and its peak convolution is measured.

2. Projected gradient / sub‑gradient refinement – smooth log‑sum‑exp
   surrogate descent followed by exact max‑convolution sub‑gradient
   steps.  Several multi‑starts are performed while respecting the time
   budget.

3. Alternating linear‑programming – two LP refinements are applied:
   (a) maximise Σb subject to (f∗b)≤M (as in the reference code) and
   (b) minimise the bound M directly (min‑M LP).  After each LP the new
   vector is mixed with the current one and a short sub‑gradient polish
   is executed.

4. Simulated‑annealing polish – a long SA loop that repeatedly transfers
   a small amount of mass between two positions, accepting improvements
   and occasional uphill moves.  This explores the neighbourhood of the
   best solution and typically pushes the peak a little lower.

All updates keep the sequence on the simplex {x≥0, Σx = √(2 n)}.
The routine respects the supplied time budget (default 1000 s) and
returns the best sequence found.
"""

import math
import random
import time
from typing import List

import numpy as np


# ----------------------------------------------------------------------
# Simplex projection {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex of non‑negative vectors with sum s."""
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
# Linear convolution via FFT (full length 2n‑1)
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
# Projected gradient descent on the log‑sum‑exp surrogate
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
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new
    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient descent on the exact max‑convolution (non‑smooth)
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
# Linear‑program: maximise Σb  s.t. (f * b)_k ≤ M  (original LP)
# ----------------------------------------------------------------------
def solve_lp_max_sum(f: np.ndarray, M: float):
    from scipy.optimize import linprog

    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    for i in range(n):
        A[i : i + n, i] = f
    b_ub = np.full(rows, M, dtype=np.float64)
    c = -np.ones(n)  # maximise Σb  ⇔ minimise −Σb

    res = linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=[(0, None)] * n,
        method="highs",
        options={"presolve": True},
    )
    return res


# ----------------------------------------------------------------------
# Linear‑program: minimise M   s.t. (f * b)_k ≤ M,  Σb = √(2n)
# ----------------------------------------------------------------------
def solve_lp_min_max(f: np.ndarray, target_sum: float):
    from scipy.optimize import linprog

    n = f.shape[0]
    rows = 2 * n - 1
    # A matrix for (f * b)_k ≤ M  ->  A_b * b - M ≤ 0
    A = np.zeros((rows, n + 1), dtype=np.float64)
    for i in range(n):
        A[i : i + n, i] = f
    A[:, -1] = -1.0                     # coefficient of M
    b_ub = np.zeros(rows)               # RHS = 0

    # Equality Σb = target_sum
    A_eq = np.zeros((1, n + 1), dtype=np.float64)
    A_eq[0, :n] = 1.0
    b_eq = np.array([target_sum], dtype=np.float64)

    # Variable bounds: b_j ≥ 0, M ≥ 0
    bounds = [(0, None)] * n + [(0, None)]

    c = np.concatenate([np.zeros(n), np.array([1.0])])  # minimise M

    res = linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    return res


# ----------------------------------------------------------------------
# Simulated annealing polish (tiny mass transfers)
# ----------------------------------------------------------------------
def simulated_annealing(seq: np.ndarray, target_sum: float, deadline: float):
    n = seq.shape[0]
    cur_seq = seq.copy()
    cur_max = linear_convolution(cur_seq).max()
    best_seq = cur_seq.copy()
    best_max = cur_max

    eps_base = target_sum / n * 5.0          # initial transfer size
    T = cur_max * 0.1 + 1e-3                # initial temperature
    decay = 0.9995
    it = 0

    while time.time() < deadline:
        it += 1
        i, j = np.random.randint(0, n, size=2)
        if i == j:
            continue
        max_transfer = min(cur_seq[i], eps_base)
        if max_transfer <= 0.0:
            continue
        amount = np.random.rand() * max_transfer
        cand = cur_seq.copy()
        cand[i] -= amount
        cand[j] += amount

        cand_max = linear_convolution(cand).max()
        if cand_max < cur_max:
            cur_seq, cur_max = cand, cand_max
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cand.copy()
        else:
            prob = math.exp(-(cand_max - cur_max) / max(T, 1e-12))
            if np.random.rand() < prob:
                cur_seq, cur_max = cand, cand_max

        T *= decay
        if it % 5000 == 0:
            eps_base *= 0.9
            eps_base = max(eps_base, target_sum / n * 0.1)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence (i.e. the peak of the self‑convolution).
    Returns the best sequence found before the time budget expires.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # --------------------------------------------------------------
    # Problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, prev.size)
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)        # required ℓ¹‑norm

    best_seq = None
    best_max = np.inf

    # convenience helper
    def try_candidate(cand_raw: np.ndarray, label: str = ""):
        nonlocal best_seq, best_max
        cand_raw = np.maximum(cand_raw, 0.0)
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_sum / total)          # renormalise
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 0 – huge variety of analytic families
    # --------------------------------------------------------------
    # 0. Uniform
    try_candidate(np.full(n, target_sum / n), "uniform")

    # 1. Beta‑shaped (including very small exponents)
    x = np.arange(n, dtype=float) + 0.5
    for a in np.linspace(0.2, 3.0, 8):
        for b in np.linspace(0.2, 3.0, 8):
            cand = (x ** a) * ((n + 0.5 - x) ** b)
            try_candidate(cand, f"beta a={a:.2f} b={b:.2f}")

    # 2. Monotone power (decreasing from left to right)
    for p in np.linspace(0.5, 5.0, 10):
        cand = (1.0 - np.arange(n) / (n - 1)) ** p
        try_candidate(cand, f"mono_pow p={p:.2f}")

    # 3. Left‑exponential
    for gamma in np.linspace(1e-4, 5e-3, 12):
        cand = np.exp(-gamma * np.arange(n))
        try_candidate(cand, f"exp_left γ={gamma:.6f}")

    # 4. Inverse power
    for p in np.linspace(0.5, 3.0, 8):
        cand = 1.0 / ((np.arange(n) + 1) ** p)
        try_candidate(cand, f"inverse p={p:.2f}")

    # 5. Linear ramp (first fraction L non‑zero, then zeros)
    for frac in [0.2, 0.4, 0.6, 0.8]:
        L = int(frac * n)
        ramp = np.concatenate([np.linspace(1.0, 0.0, L), np.zeros(n - L)])
        try_candidate(ramp, f"ramp frac={frac:.1f}")

    # 6. Logistic‑S‑shape
    for k in np.linspace(2.0, 20.0, 5):
        for c in np.linspace(0.2, 0.8, 4):
            cand = 1.0 / (1.0 + np.exp(k * (np.arange(n) / (n - 1) - c)))
            try_candidate(cand, f"logistic k={k:.1f} c={c:.2f}")

    # 7. Quadratic‑type decay (to increase flexibility)
    for p in np.linspace(0.5, 3.0, 6):
        cand = (1.0 - (np.arange(n) / (n - 1)) ** 2) ** p
        try_candidate(cand, f"quad_pow p={p:.2f}")

    # 8. Random gamma draws
    for a in [0.2, 0.5, 1.0, 2.0, 5.0]:
        try_candidate(np.random.gamma(a, size=n), f"gamma a={a}")

    # 9. Pure random vectors
    for i in range(5):
        try_candidate(np.random.rand(n), f"rand{i}")

    # 10. Previous best (if any)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0, 1, prev.size)
            xs_new = np.linspace(0, 1, n)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev
        try_candidate(cand, "prev_best")

    # ------------------------------------------------------------------
    # Phase 1 – multi‑start GD + sub‑gradient
    # ------------------------------------------------------------------
    while time.time() < deadline - 200.0:          # keep ~200 s for later phases
        remaining = deadline - time.time()
        if remaining < 40.0:
            break

        # pick a start point
        if best_seq is not None and random.random() < 0.5:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.2, 0.5, 1.0, 2.0, 5.0])
            start = np.random.gamma(shape, size=n)

        slice_dead = time.time() + min(38.0, remaining - 5.0)

        # gradient descent (smooth surrogate)
        seq_gd, max_gd = gradient_descent(
            start,
            target_sum,
            slice_dead,
            max_iters=40000,
            beta_start=3.0,
            beta_end=8000.0,
            alpha0=0.5,
            mu=0.99,
        )
        if max_gd < best_max:
            best_max = max_gd
            best_seq = seq_gd.copy()
            print(f"[GD] new best max={best_max:.8f}")

        # sub‑gradient polishing
        seq_sub, max_sub = subgradient_refine(
            seq_gd,
            target_sum,
            slice_dead,
            max_iters=8000,
            alpha0=0.4,
        )
        if max_sub < best_max:
            best_max = max_sub
            best_seq = seq_sub.copy()
            print(f"[SubG] new best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 2 – alternating LP refinements (both flavours)
    # ------------------------------------------------------------------
    try:
        from scipy.optimize import linprog  # noqa: F401
        have_scipy = True
    except Exception:
        have_scipy = False
        print("[LP] SciPy not available – skipping LP refinement.")

    if have_scipy and best_seq is not None:
        epsilon = 1e-9
        lp_iter = 0
        max_lp_iters = 5
        while time.time() < deadline - 100.0 and lp_iter < max_lp_iters:
            f = best_seq.copy()
            f = np.maximum(f, epsilon)
            f = simplex_projection(f, target_sum)

            conv_f = linear_convolution(f)
            M = conv_f.max()

            # ----- (a) maximise Σb under current bound M -----
            res_sum = solve_lp_max_sum(f, M)
            if res_sum.status == 0:
                b_opt = res_sum.x
                scaling = target_sum / b_opt.sum()
                g = b_opt * scaling
                t = 0.2
                new_f = (1 - t) * f + t * g
                new_f = simplex_projection(new_f, target_sum)
                new_max = linear_convolution(new_f).max()
                if new_max < best_max:
                    best_max = new_max
                    best_seq = new_f.copy()
                    print(f"[LP_sum] iter {lp_iter} improved max={new_max:.8f}")

                # quick sub‑gradient polish
                seq_ref, max_ref = subgradient_refine(
                    new_f,
                    target_sum,
                    min(deadline, time.time() + 12.0),
                    max_iters=3000,
                    alpha0=0.2,
                )
                if max_ref < best_max:
                    best_max = max_ref
                    best_seq = seq_ref.copy()
                    print(f"[LP_sum_sub] new best max={best_max:.8f}")

            # ----- (b) minimise bound M directly -----
            res_min = solve_lp_min_max(f, target_sum)
            if res_min.status == 0:
                b_opt = res_min.x[:-1]
                M_opt = res_min.x[-1]  # the achieved bound (not used directly)
                scaling = target_sum / b_opt.sum()
                g = b_opt * scaling
                t = 0.2
                new_f = (1 - t) * f + t * g
                new_f = simplex_projection(new_f, target_sum)
                new_max = linear_convolution(new_f).max()
                if new_max < best_max:
                    best_max = new_max
                    best_seq = new_f.copy()
                    print(f"[LP_minM] iter {lp_iter} improved max={new_max:.8f}")

                # quick sub‑gradient polish
                seq_ref, max_ref = subgradient_refine(
                    new_f,
                    target_sum,
                    min(deadline, time.time() + 12.0),
                    max_iters=3000,
                    alpha0=0.2,
                )
                if max_ref < best_max:
                    best_max = max_ref
                    best_seq = seq_ref.copy()
                    print(f"[LP_minM_sub] new best max={best_max:.8f}")

            else:
                print(f"[LP_minM] solver status {res_min.status}")

            lp_iter += 1
            # early stop if nothing improved
            if new_max >= M - 1e-6:
                break

    # ------------------------------------------------------------------
    # Phase 3 – simulated‑annealing polish (long run)
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        sa_seq, sa_max = simulated_annealing(best_seq, target_sum, deadline)
        if sa_max < best_max:
            best_max = sa_max
            best_seq = sa_seq.copy()
            print(f"[SA] new best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Final projection & return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    print(
        f"Search finished – best max={final_max:.8f}, length={len(best_seq)}"
    )
    return best_seq.tolist()