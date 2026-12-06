"""
Propose a low‑score step function.

Algorithm
---------
1. Initialise a candidate on the simplex Σa_i = √(2n) using
   - the previous best (`height_sequence_1`) if available,
   - a uniform vector,
   - a few random Gamma draws.
2. Iteratively improve the candidate by solving a linear programme:
   maximise Σ g_i  subject to  g_i ≥ 0 and (a * g)_k ≤ M (k = 0…2n‑2),
   where M = max_k (a * a)_k.
   The LP finds a direction that spreads mass to positions where the
   convolution with the current candidate is small.
   The solution g is scaled to the required ℓ¹‑norm and mixed with a:
        a ← (1‑t)·a + t·g   (t decays each iteration).
   The best vector seen so far (lowest max‑convolution) is stored.
3. After the LP phase, if time permits, run a short projected‑gradient
   descent on a smooth log‑sum‑exp surrogate of the max, followed by a
   sub‑gradient refinement and a cheap hill‑climber, each respecting the
   simplex constraint.
4. Return the best vector found (projected onto the simplex).

The objective ∑a_i = √(2n) makes the evaluation function equal to the
maximum entry of the convolution, so the algorithm directly minimises
that quantity.
"""

import time
import math
import random
from typing import List

import numpy as np
import scipy.linalg
import scipy.optimize
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector `v` onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # descending order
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
# Fast full linear convolution via real FFT (length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x (real FFT, length 2n‑1)."""
    n = x.shape[0]
    m = 2 * n                     # zero‑padding length
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient of log‑sum‑exp of the convolution (used later)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Gradient of  (1/β)·log Σ_i exp(β·(a*a)_i).
    """
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    # stabilised softmax weights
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
# Projected gradient descent on the surrogate (optional final refinement)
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

        # schedule for β
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        # zero‑mean direction to stay on the simplex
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
# Simple hill‑climber (tiny mass transfers)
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
# Main optimisation entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The function respects a time budget (default 1000 s)
    and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # ------------------- problem size ---------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2200          # generous dimension with manageable O(n²) cost
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # required ℓ¹‑norm

    # ------------------- bookkeeping ---------------------------------
    best_seq = None
    best_max = np.inf

    def update_best(cand: np.ndarray):
        nonlocal best_seq, best_max
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[Best] new best max={best_max:.6f}")
        return cur_max

    # ------------------- cheap analytic starters -----------------------
    uniform = np.full(n, target_sum / n)
    update_best(uniform)

    if init_global is not None:
        cand = init_global * (target_sum / init_global.sum())
        update_best(cand)

    # a handful of random Gamma seeds
    for a in (0.3, 0.6, 1.0, 2.0):
        raw = np.random.gamma(shape=a, size=n)
        cand = raw * (target_sum / raw.sum())
        update_best(cand)

    # ------------------- main LP refinement loop -----------------------
    # start from the currently best vector
    a = best_seq if best_seq is not None else uniform
    a = a * (target_sum / a.sum())          # enforce exact sum

    # mixing weight schedule
    t = 0.5
    min_t = 0.02
    decay_t = 0.96
    last_improve_iter = 0
    iter_count = 0

    while time.time() < deadline:
        remaining = deadline - time.time()
        if remaining < 5.0:
            break

        conv_a = linear_convolution(a)
        M = conv_a.max()

        # Build the dense convolution matrix A (shape (2n‑1, n))
        # A_{k,i} = a_{k-i} if 0 ≤ k-i < n otherwise 0
        c_col = np.concatenate([a, np.zeros(n - 1)])
        c_row = np.concatenate([a[:1], np.zeros(n - 1)])
        A = scipy.linalg.toeplitz(c_col, c_row)   # dense float64 matrix

        # Linear programme: maximise Σ g_i    ⇔ minimise -Σ g_i
        c_obj = -np.ones(n)
        b_ub = np.full(2 * n - 1, M + 1e-12)      # slight slack for numerics
        bounds = [(0, None)] * n

        # Solve with HiGHS (fast dense LP solver)
        res = scipy.optimize.linprog(
            c_obj, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs"
        )
        if not res.success:
            print("[LP] failed, exiting loop")
            break

        g = res.x
        sum_g = g.sum()
        if sum_g <= 1e-12:
            print("[LP] trivial solution, exiting")
            break

        # Scale to required ℓ¹‑norm and mix
        scale = target_sum / sum_g
        g_scaled = g * scale
        a_new = (1.0 - t) * a + t * g_scaled
        a_new = simplex_projection(a_new, target_sum)

        new_max = linear_convolution(a_new).max()
        iter_count += 1

        if new_max < best_max - 1e-12:
            best_max = new_max
            best_seq = a_new.copy()
            print(f"[Iter {iter_count}] improved max={best_max:.6f}, t={t:.4f}")
            last_improve_iter = iter_count

        # Accept the move if it does not increase the max (or very slightly)
        if new_max <= M + 1e-9:
            a = a_new
        # otherwise keep previous a (conservative)

        # decay mixing weight
        t = max(min_t, t * decay_t)

        # occasional random perturbation if stagnation detected
        if iter_count - last_improve_iter > 30:
            jitter = (target_sum / n) * 0.05 * np.random.randn(n)
            a = simplex_projection(a + jitter, target_sum)
            print("[Perturb] injected jitter")
            last_improve_iter = iter_count

    # ------------------- optional final refinements -------------------
    remaining = deadline - time.time()
    if best_seq is not None and remaining > 30.0:
        # Gradient descent on smooth surrogate
        gd_deadline = time.time() + min(15.0, remaining / 2)
        seq_gd, max_gd = gradient_descent(
            best_seq,
            target_sum,
            gd_deadline,
            max_iters=20000,
            beta_start=3.0,
            beta_end=1500.0,
            alpha0=0.6,
            mu=0.9,
        )
        if max_gd < best_max:
            best_max = max_gd
            best_seq = seq_gd.copy()
            print(f"[Post‑GD] improved max={best_max:.6f}")

        remaining = deadline - time.time()
        if remaining > 15.0:
            # Sub‑gradient refinement
            sub_deadline = time.time() + min(10.0, remaining / 2)
            seq_sub, max_sub = subgradient_refine(
                best_seq, target_sum, sub_deadline, max_iters=4000
            )
            if max_sub < best_max:
                best_max = max_sub
                best_seq = seq_sub.copy()
                print(f"[Post‑SubG] improved max={best_max:.6f}")

        # final cheap hill climbing
        remaining = deadline - time.time()
        if remaining > 5.0:
            best_seq = simplex_projection(best_seq, target_sum)
            best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final projection and reporting
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = final_max   # because denominator = 2n after normalisation
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()