"""
Propose a step‑function minimizing `evaluate_sequence`.

Algorithm (≈ 1000 s budget)

1. **Problem size** – use the length of the previous best sequence if
   available, otherwise a comfortable 2500.  All vectors are projected onto
   the simplex {x≥0, Σx = √(2 n)}.

2. **Phase 0 – analytic families** – generate a rich collection of
   candidates (uniform, V‑shapes, piecewise constant, sinusoid,
   logistic, Gamma draws, random).  Keep the best.

3. **Phase 1 – smooth surrogate gradient descent** – repeated
   multi‑start projected gradient descent on the log‑sum‑exp surrogate of
   the max‑convolution, followed by a short sub‑gradient descent on the
   true max‑convolution.

4. **Phase 2 – LP refinement** – given a current vector `a`, solve the
   linear program

        maximize   Σ b_i
        subject to a * b ≤ M          (convolution bound)
                   b_i ≥ 0

   where `M` is the current max‑convolution value.
   The LP is solved with `scipy.optimize.linprog` (sparse matrix).  The
   optimal `b` is rescaled to the simplex and blended with `a`
   (convex combination).  Several LP steps are performed.

5. **Phase 3 – targeted simulated annealing** – O(n) mass‑transfer moves
   that exactly update the convolution, accepting downhill moves and
   occasional uphill moves.

6. **Phase 4 – cheap hill‑climbing** – tiny deterministic transfers.

7. **Return** the best sequence seen (projected onto the simplex).

All helpers are top‑level; no closures or file/network I/O.  The code
respects the time budget and prints progress.
"""

import math
import random
import time
from typing import List

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Simplex projection (onto {x ≥ 0, Σx = s})
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x>=0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # descending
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
# Fast linear convolution (full) via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.ifft(fx * fx).real
    return conv[: 2 * n - 1]


def conv_max(a: np.ndarray) -> float:
    """Return max entry of the full self‑convolution of a."""
    return linear_convolution(a).max()


# ----------------------------------------------------------------------
# Log‑sum‑exp surrogate gradient of max(a*a)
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
# Projected gradient descent on the surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 30000,
    beta_start: float = 5.0,
    beta_end: float = 2000.0,
    alpha0: float = 0.7,
    mu: float = 0.95,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = conv_max(seq)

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

        if it % 500 == 0:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient descent on the true max‑convolution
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
    best_max = conv_max(seq)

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

        cur_max = conv_max(seq)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Build the sparse convolution matrix A such that A @ b = a * b
# ----------------------------------------------------------------------
def build_conv_matrix_sparse(a: np.ndarray) -> sp.csr_matrix:
    n = a.shape[0]
    # each diagonal offset d (0 … n‑1) has constant value a[d]
    diags = [np.full(n, val, dtype=np.float64) for val in a]
    offsets = np.arange(n)               # 0 … n‑1
    A = sp.diags(diags, offsets, shape=(2 * n - 1, n), format="csr")
    return A


# ----------------------------------------------------------------------
# LP‑based refinement (convex combination with LP solution)
# ----------------------------------------------------------------------
def lp_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_steps: int = 12,
    t0: float = 0.3,
):
    """
    Iteratively improve `init_seq` by solving
        max Σ b_i  s.t. a * b ≤ M,  b ≥ 0
    where a is the current sequence and M its max‑convolution.
    The LP solution is rescaled to the simplex and blended with a.
    """
    a = simplex_projection(init_seq, target_sum)
    M = conv_max(a)
    best_seq = a.copy()
    best_M = M
    t = t0
    step = 0
    while time.time() < deadline and step < max_steps:
        step += 1
        A = build_conv_matrix_sparse(a)
        b_ub = np.full(2 * len(a) - 1, M, dtype=np.float64)
        c = -np.ones(len(a), dtype=np.float64)          # maximize Σb
        bounds = [(0, None)] * len(a)

        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            # Infeasibility => our bound M is too low; stop refining.
            break
        b = res.x
        total = b.sum()
        if total <= 0:
            break
        g = b * (target_sum / total)          # rescale to simplex

        # convex combination
        a_new = (1.0 - t) * a + t * g
        M_new = conv_max(a_new)

        if M_new < best_M - 1e-12:
            best_M = M_new
            best_seq = a_new.copy()
            print(f"[LP] step {step}, improved max={best_M:.6f}")
            a = a_new
            M = M_new
            # slowly increase step size to accelerate when progress is good
            t = min(0.9, t * 1.1)
        else:
            # no improvement → shrink step size
            t = max(0.05, t * 0.7)
    return best_seq, best_M


# ----------------------------------------------------------------------
# Targeted simulated annealing (O(n) exact convolution updates)
# ----------------------------------------------------------------------
def simulated_annealing(
    start_seq: np.ndarray,
    target_sum: float,
    deadline: float,
) -> np.ndarray:
    n = len(start_seq)
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    # temperature based on excess over the trivial lower bound (≈1)
    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.6f}")

        # pick donor proportional to its mass, receiver uniformly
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

        # ----- exact O(n) update of convolution -----
        new_conv = conv.copy()
        # cross‑term 2·Δ·a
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

        # Metropolis criterion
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
# Tiny deterministic hill‑climber
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = len(seq)
    best_seq = seq.copy()
    best_max = conv_max(best_seq)
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = conv_max(cand)
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimizes the
    evaluation function (i.e. the max self‑convolution value).
    The routine respects the given time budget (default 1000 s) and
    returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # safety margin

    # ------------------------------------------------------------------
    # Determine problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2500
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # required L1‑norm

    # ------------------------------------------------------------------
    # Phase 0 – cheap analytic families
    # ------------------------------------------------------------------
    best_seq = None
    best_max = np.inf

    def register_candidate(raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        if raw.sum() == 0:
            return
        cand = raw * (target_sum / raw.sum())
        cur = conv_max(cand)
        if cur < best_max:
            best_max = cur
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # 1. Uniform
    register_candidate(np.full(n, target_sum / n), "uniform")

    # 2. V‑shape families (high mass at the ends)
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)               # distance from nearest end
    for p in (0.5, 1.0, 1.5, 2.0, 3.0):
        for beta in np.logspace(-4, 2.0, 30):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            register_candidate(cand, f"Vshape p={p} β={beta:.4g}")

    # 3. Multi‑block piecewise constant
    for outer_frac in [0.01, 0.02, 0.04, 0.06, 0.08]:
        outer_sz = max(1, int(round(outer_frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz <= 0:
            continue
        for outer_mass in [0.5, 0.6, 0.7, 0.8]:
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            register_candidate(cand, f"piecewise outer={outer_sz} mass={outer_mass:.2f}")

    # 4. Sinusoid (always positive)
    cand = np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1
    register_candidate(cand, "sinusoid")

    # 5. Logistic decreasing step
    scale = n / 10.0
    cand = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
    register_candidate(cand, "logistic")

    # 6. Random Gamma draws
    for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
        raw = np.random.gamma(alpha, size=n)
        register_candidate(raw, f"gamma α={alpha}")

    # 7. Pure random vectors
    for i in range(6):
        register_candidate(np.random.rand(n), f"rand{i}")

    # 8. Global previous best (if any)
    if init_global is not None:
        register_candidate(init_global, "prev_best")

    # 9. Sorted descending version of the current best (break symmetry)
    if best_seq is not None:
        register_candidate(np.sort(best_seq)[::-1], "sorted_desc")

    # ------------------------------------------------------------------
    # Phase 1 – multi‑start projected gradient descent + sub‑gradient
    # ------------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 30.0:
            break

        # pick start point
        if best_seq is not None and random.random() < 0.4:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.1, 0.4, 0.8, 1.2, 2.0])
            start = np.random.gamma(shape, size=n)

        slice_deadline = time.time() + min(25.0, remaining - 5.0)

        seq_gd, max_gd = gradient_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=40000,
            beta_start=3.0,
            beta_end=3000.0,
            alpha0=0.8,
            mu=0.95,
        )
        if max_gd < best_max:
            best_max = max_gd
            best_seq = seq_gd.copy()
            print(f"[GD] global best max={best_max:.6f}")

        # short sub‑gradient refinement
        seq_sub, max_sub = subgradient_refine(seq_gd, target_sum, slice_deadline, max_iters=6000)
        if max_sub < best_max:
            best_max = max_sub
            best_seq = seq_sub.copy()
            print(f"[SubG] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – LP‑based refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_lp, max_lp = lp_refine(best_seq, target_sum, deadline, max_steps=12, t0=0.3)
        if max_lp < best_max:
            best_max = max_lp
            best_seq = seq_lp.copy()
            print(f"[LP] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – targeted simulated annealing
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_sa = simulated_annealing(best_seq, target_sum, deadline)
        max_sa = conv_max(seq_sa)
        if max_sa < best_max:
            best_max = max_sa
            best_seq = seq_sa.copy()
            print(f"[SA] final best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – cheap hill‑climbing
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final projection and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = conv_max(best_seq)
    final_score = final_max                     # the evaluation function reduces to max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()