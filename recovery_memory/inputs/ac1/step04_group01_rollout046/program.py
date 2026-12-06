"""
Propose a low‑score step‑function.

Method
------
1. Try a wide collection of analytic families (uniform, V‑shapes,
   piecewise blocks, sinusoid, logistic, random Gamma) on a few
   problem sizes.  Keep the best candidate seen.

2. For each size run several multi‑start projected gradient descents
   on the smooth log‑sum‑exp surrogate of the max‑convolution.
   The surrogate gets increasingly sharp (β from 2 → 5000) and the
   schedule uses Nesterov‑style momentum.

3. Refine the best candidate with exact sub‑gradient descent and with
   a cheap simulated‑annealing mass‑transfer move that updates the
   convolution in O(n).

4. **Linear‑programming boost** – given the current f, solve
   `max Σ g_j` subject to `f * g ≤ M` (M = max(f*f)) and `g ≥ 0`.
   Scale g to the required ℓ¹‑norm and mix it with f
   (mixing factor tried from 0.2 to 0.8).  Do a few LP iterations;
   each solves a dense (2n‑1)×n LP with SciPy‐HiGHS.

5. Final cheap hill‑climbing.

All updates keep the vector on the simplex {x≥0, Σx = √(2n)}.
The routine respects a 1000 s deadline and returns the best sequence
found.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.linalg import toeplitz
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


# ----------------------------------------------------------------------
# Gradient of the log‑sum‑exp surrogate of max(a*a)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    ∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ).
    Uses one convolution with a reversed copy.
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
# Projected Nesterov‑style gradient descent on the surrogate.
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

        # schedule for β – smoothness → sharpness
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = surrogate_gradient(seq, beta, conv)

        # Nesterov momentum step (zero‑mean to stay on simplex)
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

    # final evaluation
    final_max = linear_convolution(seq).max()
    if final_max < best_max:
        best_max = final_max
        best_seq = seq.copy()
    return best_seq, best_max


# ----------------------------------------------------------------------
# Exact sub‑gradient descent on the true max‑convolution.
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
        seq = simplex_projection(seq_new, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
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

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    eps0 = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.6f}")

        if seq.sum() == 0:
            break

        # donor (proportional to mass) and receiver (uniform)
        i = np.random.choice(n, p=seq / target_sum)
        j = np.random.randint(0, n)
        if i == j or seq[i] <= 0:
            continue

        eps = min(eps0 * (T / T0), seq[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        new_conv = conv.copy()

        # update terms that involve the moved mass
        new_conv[i : i + n] += 2.0 * delta * seq
        new_conv[j : j + n] -= 2.0 * delta * seq

        # quadratic correction
        two_delta2 = 2.0 * delta * delta
        if 2 * i < new_conv.size:
            new_conv[2 * i] += delta * delta
        if 2 * j < new_conv.size:
            new_conv[2 * j] += delta * delta
        if i + j < new_conv.size:
            new_conv[i + j] -= two_delta2

        new_conv[new_conv < 0] = 0.0
        new_max = new_conv.max()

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
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming boost (f * g ≤ M, maximise Σ g).
# ----------------------------------------------------------------------
def lp_improve(f: np.ndarray, target_sum: float, M: float) -> np.ndarray | None:
    """
    Solve   max Σ g_j   s.t.   f * g ≤ M , g ≥ 0 .
    Return the scaled solution g (ℓ¹‑norm = target_sum) or None on failure.
    """
    n = f.shape[0]
    # Build dense convolution matrix A where A @ g = f * g  (full linear conv)
    col = np.concatenate([f, np.zeros(n - 1)])
    row = np.concatenate([f[:1], np.zeros(n - 1)])
    A = toeplitz(col, row)[: 2 * n - 1, :n]  # shape (2n‑1, n)

    c = -np.ones(n)                     # minimise –Σ g_j  ⇔ maximise Σ g_j
    b_ub = np.full(2 * n - 1, M)
    bounds = [(0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None
    g0 = res.x
    s = g0.sum()
    if s <= 0:
        return None
    g = g0 * (target_sum / s)
    return g


# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence().  The routine respects the given budget (default 1000 s)
    and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # ------------------------------------------------------------------
    # Problem sizes to explore (feel free to adjust depending on remaining time)
    # ------------------------------------------------------------------
    sizes = [1500, 1926, 2500, 3000, 3500]
    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to normalise a raw candidate onto the simplex
    # ------------------------------------------------------------------
    def normalise(cand: np.ndarray) -> np.ndarray:
        total = cand.sum()
        if total <= 0:
            return None
        return cand * (math.sqrt(2.0 * cand.shape[0]) / total)

    # ------------------------------------------------------------------
    for n in sizes:
        if time.time() >= deadline:
            break
        target_sum = math.sqrt(2.0 * n)
        print(f"\n=== Exploring size n={n} (target sum {target_sum:.4f}) ===")

        # --------------------------------------------------------------
        # Phase 0 – cheap analytic families
        # --------------------------------------------------------------
        cand_list = []

        # uniform
        cand_list.append(np.full(n, target_sum / n))

        # V‑shapes (wide exponent / beta sweep)
        idx = np.arange(n)
        dist = np.minimum(idx, n - 1 - idx)
        for p in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            for beta in np.logspace(-4, 1.5, 30):
                cand = 1.0 / np.power(1.0 + beta * dist, p)
                cand_list.append(cand)

        # piecewise constant blocks
        for outer_frac in [0.02, 0.04, 0.06, 0.08, 0.10]:
            outer_sz = max(1, int(round(outer_frac * n)))
            if 2 * outer_sz >= n:
                continue
            inner_sz = n - 2 * outer_sz
            for outer_mass in [0.5, 0.6, 0.7, 0.8]:
                outer_val = outer_mass * target_sum / (2 * outer_sz)
                inner_val = (1.0 - outer_mass) * target_sum / inner_sz
                cand = np.full(n, inner_val)
                cand[:outer_sz] = outer_val
                cand[-outer_sz:] = outer_val
                cand_list.append(cand)

        # sinusoid (always positive)
        cand_list.append(np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1)

        # logistic step
        scale = n / 10.0
        cand_list.append(1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale)))

        # random Gamma draws
        for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
            cand_list.append(np.random.gamma(alpha, size=n))

        # pure random uniform
        for _ in range(5):
            cand_list.append(np.random.rand(n))

        # include any previously known best (global variable)
        if "height_sequence_1" in globals():
            cand_list.append(np.asarray(globals()["height_sequence_1"], dtype=float))

        # evaluate all analytic candidates
        for raw in cand_list:
            cand = normalise(raw)
            if cand is None:
                continue
            cur_max = linear_convolution(cand).max()
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cand.copy()
                print(f"[analytic] new best max={best_max:.6f}")

        # --------------------------------------------------------------
        # Phase 1 – multi‑start projected gradient descent (log‑sum‑exp)
        # --------------------------------------------------------------
        runs = 4
        for run in range(runs):
            if time.time() >= deadline - 30:
                break
            # start point: either perturbed best or fresh random Gamma
            if best_seq is not None and random.random() < 0.5:
                start = best_seq + 0.05 * np.random.randn(n) * target_sum / n
            else:
                shape = random.choice([0.2, 0.5, 1.0, 2.0])
                start = np.random.gamma(shape, size=n)

            slice_dead = time.time() + min(30.0, deadline - time.time() - 5.0)

            seq_gd, max_gd = gradient_descent(
                start,
                target_sum,
                slice_dead,
                max_iters=35000,
                beta_start=2.0,
                beta_end=5000.0,
                alpha0=0.8,
                mu=0.95,
            )
            if max_gd < best_max:
                best_max = max_gd
                best_seq = seq_gd.copy()
                print(f"[GD run {run}] new best max={best_max:.6f}")

            # exact sub‑gradient refinement
            seq_sub, max_sub = subgradient_refine(seq_gd, target_sum, slice_dead, max_iters=8000)
            if max_sub < best_max:
                best_max = max_sub
                best_seq = seq_sub.copy()
                print(f"[SubG run {run}] new best max={best_max:.6f}")

            # ----------------------------------------------------------
            # Phase 2 – LP boost (few iterations)
            # ----------------------------------------------------------
            lp_iters = 2
            for lp_it in range(lp_iters):
                if time.time() >= deadline - 10:
                    break
                f_curr = best_seq.copy()
                M = linear_convolution(f_curr).max()
                g = lp_improve(f_curr, target_sum, M)
                if g is None:
                    break
                # try a few mixing coefficients
                improved = False
                for t in (0.2, 0.4, 0.6, 0.8):
                    f_new = (1 - t) * f_curr + t * g
                    f_new = simplex_projection(f_new, target_sum)
                    cur_max = linear_convolution(f_new).max()
                    if cur_max < best_max - 1e-12:
                        best_max = cur_max
                        best_seq = f_new.copy()
                        improved = True
                        print(f"[LP it {lp_it}] new best max={best_max:.6f}")
                if not improved:
                    break   # stop LP steps if no improvement

        # --------------------------------------------------------------
        # Phase 3 – targeted simulated annealing
        # --------------------------------------------------------------
        if best_seq is not None:
            seq_sa = best_seq.copy()
            seq_sa = simplex_projection(seq_sa, target_sum)
            seq_sa = simulated_annealing(seq_sa, target_sum, deadline)
            max_sa = linear_convolution(seq_sa).max()
            if max_sa < best_max:
                best_max = max_sa
                best_seq = seq_sa.copy()
                print(f"[SA] new best max={best_max:.6f}")

        # --------------------------------------------------------------
        # Phase 4 – final cheap hill‑climbing
        # --------------------------------------------------------------
        if best_seq is not None:
            best_seq = simplex_projection(best_seq, target_sum)
            best_seq = hill_climb(best_seq, target_sum, deadline)
            cur_max = linear_convolution(best_seq).max()
            if cur_max < best_max:
                best_max = cur_max
                print(f"[HC] final new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Final projection and report
    # ------------------------------------------------------------------
    if best_seq is None:
        raise RuntimeError("Failed to produce any candidate sequence.")
    best_seq = simplex_projection(best_seq, math.sqrt(2.0 * len(best_seq)))
    final_max = linear_convolution(best_seq).max()
    print(f"\nSearch finished – best max={final_max:.6f}, length={len(best_seq)}")
    return best_seq.tolist()