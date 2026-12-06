"""Propose a non‑negative step‑function that minimizes `evaluate_sequence`.

Algorithm
---------
* Phase 0 – generate a small diverse set of analytic / random seeds and
  keep the best (by the exact max‑convolution).
* Phase 1 – *conditional‑gradient* (Frank‑Wolfe) loop:
    – With the current sequence `a` compute its convolution maximum `M`.
    – Build the Toeplitz matrix that represents the linear map
      `b → a * b` (convolution with `a`).
    – Solve a linear program that maximizes Σb under the linear
      constraints `a * b ≤ M` and `b ≥ 0`.  This finds a direction
      `g` that spreads the mass to positions where `a` is small.
    – Mix `a` and the rescaled LP solution `g` with a line‑search over
      a few step sizes and keep the best improvement.
* Phase 2 – exponentiated‑gradient (mirror descent) on the true
  max‑convolution to polish the solution.
* Phase 3 – tiny hill‑climber (single‑mass transfers) for final
  refinement.

All phases respect the global time budget and keep the best sequence
found.  The final sequence is returned as a plain list of floats.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz


# ----------------------------------------------------------------------
# Convolution utilities (full linear convolution via FFT)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full convolution x * x using a real FFT (length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution a * b using a real FFT."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Simplex projection (ℓ¹‑norm = s, non‑negative)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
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
# Sub‑gradient of max‑convolution (used by exponentiated gradient)
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Compute a sub‑gradient of max(conv) w.r.t. a."""
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    g = np.zeros_like(a)
    for k in active:
        if k < n:
            g[: k + 1] += 2.0 * a[k :: -1]
        else:
            start = k - (n - 1)
            length = 2 * n - 1 - k
            g[start:] += 2.0 * a[:length][::-1]
    return g


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the exact max‑convolution
# ----------------------------------------------------------------------
def exponentiated_gradient_descent(a: np.ndarray, target_sum: float,
                                  deadline: float) -> np.ndarray:
    """Mirror‑descent style optimisation on the simplex."""
    best_a = a.copy()
    best_max = linear_convolution(best_a).max()
    eta = 0.3                     # initial step size
    it = 0

    while time.time() < deadline:
        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = a.copy()
            print(f"[EG] iter {it} new best max={best_max:.6f}")

        # sub‑gradient of the active max‑convolution entry(ies)
        grad = max_conv_subgradient(a, conv)

        # multiplicative update (mirror descent on the simplex)
        a_candidate = a * np.exp(-eta * grad)
        a_candidate = simplex_projection(a_candidate, target_sum)
        new_max = linear_convolution(a_candidate).max()

        if new_max < cur_max:
            a = a_candidate
            eta = min(eta * 1.05, 2.0)      # slowly increase step size
        else:
            eta *= 0.5
            if eta < 1e-6:
                # jitter to escape possible stall
                a = a + 1e-4 * np.random.randn(len(a))
                a = np.maximum(a, 0.0)
                a = a * (target_sum / a.sum())
                eta = 0.3
        it += 1

    return best_a


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float,
               deadline: float) -> np.ndarray:
    """Fine local optimisation by moving a tiny ε from one index to another."""
    n = seq.shape[0]
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Helper: evaluate a raw candidate and return normalised version + its max‑conv
# ----------------------------------------------------------------------
def evaluate_candidate_raw(cand_raw: np.ndarray, target_sum: float) -> Tuple[np.ndarray, float]:
    """Return a non‑negative, normalised sequence and its convolution maximum."""
    cand = np.maximum(cand_raw, 0.0)
    tot = cand.sum()
    if tot <= 0.0:
        return None, np.inf
    cand = cand * (target_sum / tot)
    cur_max = linear_convolution(cand).max()
    return cand, cur_max


# ----------------------------------------------------------------------
# Phase 1: Conditional‑gradient (Frank‑Wolfe) iteration
# ----------------------------------------------------------------------
def frank_wolfe_step(a: np.ndarray, target_sum: float,
                     deadline: float) -> Tuple[np.ndarray, float]:
    """
    Perform a single Frank‑Wolfe step:
      * solve LP max Σb s.t. a * b ≤ M, b ≥ 0, b ≤ target_sum,
      * rescale the solution to have ℓ¹‑norm = target_sum,
      * mix with the current a (line‑search over a few η),
    returning the new a and its max‑convolution.
    """
    n = a.shape[0]

    # 1. current bound
    conv_a = linear_convolution(a)
    M = conv_a.max()

    # 2. build Toeplitz matrix representing convolution a * b
    first_col = np.concatenate([a, np.zeros(n - 1, dtype=a.dtype)])
    first_row = np.concatenate([[a[0]], np.zeros(n - 1, dtype=a.dtype)])
    F = toeplitz(first_col, first_row)          # shape (2n‑1, n)

    # 3. linear programme: maximize Σb  (=> minimise –Σb)
    c = -np.ones(n, dtype=float)                # minimize c·b = –Σb
    A_ub = F
    b_ub = np.full(2 * n - 1, M, dtype=float)
    bounds = [(0.0, target_sum) for _ in range(n)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method="highs", options={"presolve": True})
    if not res.success:
        # fallback – return the unchanged a
        return a, M

    b = res.x
    sum_b = b.sum()
    if sum_b <= 0.0:
        return a, M

    # 4. rescale to the required ℓ¹‑norm
    g = b * (target_sum / sum_b)

    # 5. line search over step sizes η
    best_a = a
    best_max = M
    # try a handful of η values, larger ones first
    for eta in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01):
        cand = (1.0 - eta) * a + eta * g
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = cand
            # keep going – maybe even larger η works later
    return best_a, best_max


# ----------------------------------------------------------------------
# Main entry point – respects the overall time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine respects a time budget (default 1000 s)
    and returns the best sequence found (as a list of floats).
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.15   # a tiny safety margin

    # ------------------------------------------------------------------
    # Problem size – reuse a previously found sequence if present
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        init_global = np.asarray(prev, dtype=float)
    else:
        n = 2000                     # default size, comfortable for LP
        init_global = None

    target_sum = math.sqrt(2.0 * n)   # ℓ¹‑norm constraint Σa = √(2·n)

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to update the global best
    # ------------------------------------------------------------------
    def consider(candidate: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        cand, cur_max = evaluate_candidate_raw(candidate, target_sum)
        if cand is None:
            return
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – generate a modest collection of analytic / random seeds
    # ------------------------------------------------------------------
    seeds = []

    # uniform
    seeds.append(np.full(n, 1.0))

    # simple V‑shape (power‑law fall‑off)
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.8, 1.0, 1.2):
        cand = 1.0 / np.power(1.0 + 0.02 * dist, p)
        seeds.append(cand)

    # piecewise constant – heavy edges, light centre
    for outer_frac in [0.02, 0.04, 0.06]:
        outer_sz = max(1, int(round(outer_frac * n)))
        inner_sz = n - 2 * outer_sz
        for outer_mass in [0.6, 0.7, 0.8]:
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            seeds.append(cand)

    # sinusoidal
    seeds.append(np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1)

    # exponential decay
    for rate in [0.001, 0.002, 0.004]:
        seeds.append(np.exp(-rate * np.arange(n)))

    # random draws
    for _ in range(4):
        seeds.append(np.random.rand(n))

    # previous best (if known)
    if init_global is not None:
        seeds.append(init_global)

    # evaluate all seeds
    for s in seeds:
        consider(s, "seed")

    # ------------------------------------------------------------------
    # Phase 1 – Frank‑Wolfe (conditional gradient) loop
    # ------------------------------------------------------------------
    it_fw = 0
    while time.time() < deadline - 30.0:   # keep 30 s for polishing phases
        if best_seq is None:
            # should not happen, but guard against it
            a_cur = np.full(n, target_sum / n)
        else:
            a_cur = best_seq.copy()

        a_new, max_new = frank_wolfe_step(a_cur, target_sum, deadline)
        if max_new < best_max - 1e-12:
            best_max = max_new
            best_seq = a_new.copy()
            print(f"[FW {it_fw}] new best max={best_max:.6f}")

        # if no improvement for a few iterations, break early
        it_fw += 1
        if it_fw >= 30:     # cap the number of FW steps (empirical)
            break

    # ------------------------------------------------------------------
    # Phase 2 – exponentiated‑gradient descent on the true max‑conv
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = exponentiated_gradient_descent(best_seq, target_sum, deadline)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            print(f"[EG final] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – tiny hill‑climber refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            print(f"[HC final] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Final sanity checks and return
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # equals `final_max`
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={len(best_seq)}")
    return best_seq.tolist()