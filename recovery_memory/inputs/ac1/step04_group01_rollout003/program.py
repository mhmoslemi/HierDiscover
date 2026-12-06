"""
Propose a step‑function by alternating a linear‑program “mass‑reallocation” step
with simple gradient / hill‑climbing refinements.

The main idea
---------------
* The score returned by `evaluate_sequence` (under the usual normalization
  Σa = √(2n)) equals the maximal entry of the auto‑convolution a∗a.
* For a fixed bound M = max(a∗a) the problem
      max Σ g_i   s.t.   a∗g ≤ M , g ≥ 0
  is a linear program.  Its optimal solution g uses the whole “budget” M in a
  different shape; after scaling g to the required ℓ¹‑norm and mixing a little
  with the current a we obtain a new candidate with a strictly smaller max‑
  convolution.
* Repeating the LP step a few dozen times rapidly drives the bound down.
* A short projected‑gradient descent on a smooth log‑sum‑exp surrogate and a
  tiny hill‑climber finish the job.

The routine respects the given time budget (default 1000 s) and returns the
best sequence found.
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
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
    n = v.shape[0]
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    # Sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast (full) linear convolution via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using a real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Evaluate only the maximal convolution entry (avoids the extra work of
# evaluate_sequence, which ultimately returns 2*n*max/(sum^2)).
# ----------------------------------------------------------------------
def max_convolution(seq: np.ndarray) -> float:
    """Return max_i (seq * seq)[i] (full linear convolution)."""
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Linear‑program step: given current a and its max M, solve
#   max Σ g_i   s.t.   a∗g ≤ M , g ≥ 0 .
# Returns the optimal g (unscaled) and its sum.
# ----------------------------------------------------------------------
def solve_lp(a: np.ndarray, M: float) -> (np.ndarray, float):
    """Solve the LP described above (returns g_opt, sum(g_opt))."""
    n = a.shape[0]
    # Build convolution matrix A such that A @ g = a∗g (full, length 2n‑1)
    col = np.r_[a, np.zeros(n - 1)]
    row = np.r_[a[0], np.zeros(n - 1)]
    A = toeplitz(col, row)                     # shape (2n‑1, n), dense
    # Objective: maximise Σ g_i   →  minimise  -Σ g_i
    c_obj = -np.ones(n)
    b_ub = np.full(2 * n - 1, M)
    bounds = [(0.0, None)] * n
    # Highs is fast and supports dense matrices
    res = linprog(c=c_obj, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method="highs", options={"presolve": True, "time_limit": 30})
    if not res.success:
        return None, None
    g_opt = res.x
    return g_opt, g_opt.sum()


# ----------------------------------------------------------------------
# Simple projected gradient descent on the smooth log‑sum‑exp surrogate.
# This is used only for a short polishing pass after the LP loop.
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a  (1/β)·log Σ_i exp(β·(a*a)_i)."""
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    # stable softmax
    max_c = conv.max()
    w_raw = np.exp(beta * (conv - max_c))
    w = w_raw / w_raw.sum()
    rev = a[::-1]
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


def gradient_descent_on_surrogate(init_seq: np.ndarray,
                                 target_sum: float,
                                 deadline: float,
                                 max_iters: int = 15000,
                                 beta_start: float = 5.0,
                                 beta_end: float = 800.0,
                                 alpha0: float = 0.7,
                                 mu: float = 0.95):
    """Projected gradient descent on the LSE surrogate (returns best seq)."""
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
        # schedule beta
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)
        # keep on simplex: zero‑mean direction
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
# Tiny hill‑climber (mass transfer of a very small ε).
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = max_convolution(best_seq)
    eps = 1e-4 * target_sum / n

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
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑function that minimises `evaluate_sequence`.
    The method consists of:
      1. Initialise from a previous best or a uniform vector.
      2. Repeatedly:
            – compute the current max‑convolution M,
            – solve the LP max Σ g  s.t. a∗g ≤ M,
            – rescale g to the required ℓ¹‑norm and mix a←(1‑t)a + t g.
         This monotone scheme lowers the max‑convolution.
      3. A brief projected gradient descent on a smooth surrogate.
      4. Final hill‑climbing refinement.
    The loop respects the given time budget.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # ------------------------------------------------------------------
    # Choose problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.shape[0]
    else:
        n = 2500
        init_global = None

    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Phase 0 – initialise a feasible sequence (strictly positive)
    # ------------------------------------------------------------------
    if init_global is not None:
        a = init_global.copy()
        a = a * (target_sum / a.sum())
    else:
        a = np.full(n, target_sum / n)   # uniform start

    # enforce a tiny positive floor to keep LP bounded
    floor = 1e-9 * target_sum / n
    a = np.maximum(a, floor)
    a = simplex_projection(a, target_sum)

    best_seq = a.copy()
    best_max = max_convolution(best_seq)
    print(f"[Init] max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – alternating LP + mixing
    # ------------------------------------------------------------------
    lp_iter = 0
    mixing_t0 = 0.6          # initial mixing weight
    while time.time() < deadline - 10.0:   # leave a few seconds for polishing
        lp_iter += 1
        cur_M = max_convolution(a)
        # Solve LP
        g_opt, sum_g = solve_lp(a, cur_M)
        if g_opt is None or sum_g is None or sum_g <= 0:
            print("[LP] failed – breaking")
            break

        # Scale g to the required ℓ¹‑norm
        scale = target_sum / sum_g
        g_scaled = g_opt * scale

        # mixing weight decays slowly
        t = mixing_t0 * (0.95 ** (lp_iter - 1))
        t = max(t, 0.05)            # never go below 5 %
        # Mix and re‑project
        a = (1.0 - t) * a + t * g_scaled
        # keep positivity and exact sum
        a = np.maximum(a, floor)
        a = simplex_projection(a, target_sum)

        cur_max = max_convolution(a)
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[LP {lp_iter}] new best max={best_max:.6f}")

        # occasional jitter to avoid stagnation
        if lp_iter % 7 == 0:
            eps = 2e-4 * target_sum / n
            jitter = np.random.randn(n) * eps
            a = np.maximum(a + jitter, floor)
            a = simplex_projection(a, target_sum)

    # ------------------------------------------------------------------
    # Phase 2 – short projected gradient descent on smooth surrogate
    # ------------------------------------------------------------------
    remaining = deadline - time.time()
    if remaining > 30.0:
        gd_deadline = time.time() + remaining - 10.0
        a_gd, max_gd = gradient_descent_on_surrogate(best_seq,
                                                     target_sum,
                                                     gd_deadline,
                                                     max_iters=25000,
                                                     beta_start=3.0,
                                                     beta_end=1500.0,
                                                     alpha0=0.6,
                                                     mu=0.93)
        if max_gd < best_max:
            best_max = max_gd
            best_seq = a_gd.copy()
            print(f"[GD] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – cheap hill‑climbing refinement
    # ------------------------------------------------------------------
    if time.time() < deadline:
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final projection (numerical safety) and reporting
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = max_convolution(best_seq)
    final_score = 2.0 * n * final_max / (target_sum ** 2)
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, n={n}")

    # Return as plain Python list (as required by the evaluator)
    return best_seq.tolist()