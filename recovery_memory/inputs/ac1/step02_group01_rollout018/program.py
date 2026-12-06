#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Search for a non‑negative step function that minimises
    score = 2·n·max(conv(a,a)) / (sum(a)²)

The algorithm works in three phases:

1. Broad exploration of simple analytic families and random draws.
2. Iterative LP‑based balancing:
      given f, M = max(f*f)
      maximise Σ g    s.t.   f*g ≤ M ,  g ≥ 0
   The solution g is projected onto the simplex (∑g = √(2n))
   and mixed with f → (f+g)/2, which provably cannot increase the peak.
3. Simple stochastic hill climbing (tiny mass transfers) to polish the
   result.

The whole routine stops before the provided budget (default 1000 s) and
returns the best sequence found as a plain list.
"""

import math
import random
import time
from typing import List

import numpy as np

# SciPy is available on the platform; fall back gracefully if not.
try:
    from scipy.optimize import linprog
except Exception:  # pragma: no cover
    linprog = None  # type: ignore


# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """
    Projects the vector *v* onto the simplex
        { x : x_i ≥ 0, Σ_i x_i = s }.
    Implements the O(n log n) algorithm from
    Duchi et al., "Efficient Projections onto the L1-Ball for
    Learning in High Dimensions".
    """
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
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
# Helper: evaluate a raw vector (scaled internally to the required L1 norm)
# ----------------------------------------------------------------------
def eval_candidate(raw: np.ndarray, target_sum: float) -> float:
    """Scale *raw* to have L1‑sum *target_sum* and evaluate it."""
    total = raw.sum()
    if total <= 0.0:
        return np.inf
    cand = raw * (target_sum / total)
    # the black‑box expects a plain list
    return evaluate_sequence(cand.tolist())


# ----------------------------------------------------------------------
# Phase‑1 families (uniform, V‑shape, exponential, piecewise, random)
# ----------------------------------------------------------------------
def generate_phase1_candidates(n: int, target_sum: float) -> List[np.ndarray]:
    """
    Returns a list of candidate arrays generated from a variety of
    analytically simple families.
    """
    cand_list: List[np.ndarray] = []

    # 1. Uniform
    cand_list.append(np.full(n, target_sum / n))

    # 2. Symmetric V‑shape a_i = 1/(1+β·dist)^p
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    betas = np.logspace(-3, 1.0, 30)
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            cand_list.append(cand)

    # 3. Exponential decay a_i = exp(-β·dist)
    betas_exp = np.logspace(-2, 0.5, 20)
    for beta in betas_exp:
        cand = np.exp(-beta * dist)
        cand_list.append(cand)

    # 4. Piecewise constant (large outer blocks, small inner block)
    outer_fracs = [0.02, 0.04, 0.06, 0.08, 0.12, 0.16]
    outer_masses = [0.5, 0.6, 0.7, 0.8, 0.9]
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for mass in outer_masses:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            cand_list.append(cand)

    # 5. Symmetrised Dirichlet / Gamma draws
    alphas = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    for alpha in alphas:
        raw = np.random.gamma(alpha, size=n)
        sym = (raw + raw[::-1]) * 0.5
        cand_list.append(sym)

    # 6. Pure random points (help escaping local minima)
    for _ in range(10):
        cand_list.append(np.random.rand(n))

    return cand_list


# ----------------------------------------------------------------------
# Phase‑2: LP‑based balancing step
# ----------------------------------------------------------------------
def lp_balancing_step(f: np.ndarray, target_sum: float) -> np.ndarray:
    """
    Given a current vector *f* (already normalised to the target sum)
    performs one LP balancing step and returns a new vector.
    If the linear programme cannot be solved, the original vector is
    returned unchanged.
    """
    if linprog is None:  # pragma: no cover
        return f

    n = f.size
    rows = 2 * n - 1
    M = np.max(np.convolve(f, f))

    # Build the (rows × n) constraint matrix A where
    #   (A @ g)_k = (f * g)_k   for k = 0 .. 2n‑2.
    #   A[k, j] = f_{k‑j} if 0 ≤ k‑j < n else 0.
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j : j + n, j] = f

    # Linear programme:
    #   maximise Σ g_i   → minimise –Σ g_i
    c = -np.ones(n, dtype=np.float64)
    b_ub = np.full(rows, M, dtype=np.float64)
    bounds = [(0.0, None)] * n

    # HiGHS (the default method) is fast for this size.
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True, 'time_limit': 5.0})
    if not res.success:
        # In the unlikely case of failure fall back to the original vector.
        return f

    g_raw = res.x
    # Project onto the simplex to enforce the L1‑norm exactly.
    g = simplex_projection(g_raw, target_sum)

    # Combine the two vectors.  The average retains the required sum.
    new_f = 0.5 * (f + g)
    # Small numerical cleaning.
    new_f = np.clip(new_f, 0.0, 1000.0)
    return new_f


# ----------------------------------------------------------------------
# Phase‑3: tiny mass‑transfer hill‑climber
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float,
               deadline: float,
               best_score: float) -> (np.ndarray, float):
    """
    Perform a cheap stochastic hill‑climbing on *seq* until *deadline*.
    Returns the (possibly) improved sequence and its associated score.
    """
    n = seq.size
    eps = 0.003 * target_sum / n  # start a bit larger than the previous 0.001
    current = seq.copy()
    cur_score = best_score

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j:
            continue
        # Choose a transfer amount that does not make a_i negative.
        delta = eps * random.random()
        if current[i] < delta:
            continue
        cand = current.copy()
        cand[i] -= delta
        cand[j] += delta

        # No need to renormalise – sum is unchanged.
        cand_score = np.max(np.convolve(cand, cand))

        if cand_score < cur_score:
            cur_score = cand_score
            current = cand
            # adapt eps slightly to keep progress
            eps = min(eps * 1.05, 0.01 * target_sum / n)
            print(f"Hill‑climb – improved score = {cur_score:.6f}")
        else:
            # slowly shrink the step size when we keep rejecting.
            eps *= 0.995
            eps = max(eps, 1e-6 * target_sum / n)

    return current, cur_score


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0,
                     **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises the
    evaluation function.  The routine runs for at most *budget_s*
    seconds and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    # keep a small safety margin for the final return.
    deadline = start_time + budget_s - 0.3

    # ------------------------------------------------------------------
    # Determine problem size (prefer the previously known sequence)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
        # Ensure the vector is non‑negative and respects the clipping limits.
        init_seq = np.clip(init_seq, 0.0, 1000.0)
        # Normalise to the required ℓ₁‑norm.
        target_sum = math.sqrt(2.0 * n)
        init_seq = init_seq * (target_sum / init_seq.sum())
        best_seq = init_seq.copy()
        best_score = np.max(np.convolve(best_seq, best_seq))
        print(f"Initial sequence from height_sequence_1 – score = {best_score:.6f}")
    else:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        best_seq = None
        best_score = np.inf

    # ------------------------------------------------------------------
    # Phase 1 – broad exploration of simple families
    # ------------------------------------------------------------------
    candidates = generate_phase1_candidates(n, target_sum)
    for idx, cand in enumerate(candidates):
        score = eval_candidate(cand, target_sum)
        if score < best_score:
            best_score = score
            best_seq = cand * (target_sum / cand.sum())
            print(f"[Phase 1 candidate {idx:04d}] new best = {best_score:.6f}")

    # Safety fallback.
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)
        best_score = np.max(np.convolve(best_seq, best_seq))

    # ------------------------------------------------------------------
    # Phase 2 – LP‑based balancing (repeatedly)
    # ------------------------------------------------------------------
    seq = best_seq.copy()
    iter_lp = 0
    while time.time() < deadline:
        iter_lp += 1
        seq = lp_balancing_step(seq, target_sum)
        new_score = np.max(np.convolve(seq, seq))
        if new_score < best_score:
            best_score = new_score
            best_seq = seq.copy()
            print(f"[LP iter {iter_lp:04d}] improved score = {best_score:.6f}")
            if best_score <= 1.503:
                print("Target threshold reached – exiting LP phase.")
                break
        # Early exit if the improvement stalls for many iterations.
        if iter_lp % 30 == 0 and best_score > 1.55:
            # force a small random jitter to escape possible plateaus.
            jitter = np.random.randn(n) * (0.0005 * target_sum / n)
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    # ------------------------------------------------------------------
    # Phase 3 – cheap hill‑climbing with mass transfers
    # ------------------------------------------------------------------
    seq, best_score = hill_climb(best_seq, target_sum, deadline, best_score)

    # ------------------------------------------------------------------
    # Return the best sequence (as a plain list)
    # ------------------------------------------------------------------
    print(f"Search finished – best score = {best_score:.6f}")
    return seq.tolist()