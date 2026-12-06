"""
Step‑function optimizer using a Frank‑Wolfe LP update,
followed by simulated‑annealing and hill‑climbing.
The LP maximises the ℓ¹‑norm of a direction g under the current
self‑convolution bound, then a convex combination of the old and the
scaled direction is taken.  The resulting sequence is refined with a
fast mass‑transfer SA and a tiny hill‑climber.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Basic building blocks
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution of x with itself (C implementation)."""
    return np.convolve(x, x)          # length = 2·len(x)‑1


def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection onto {x≥0, Σx = s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    v = np.asarray(v, dtype=float)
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
# LP utilities
# ----------------------------------------------------------------------
def build_convolution_matrix_active(f: np.ndarray, active_idx: np.ndarray) -> np.ndarray:
    """
    Return a matrix A where (A @ g)[row] = (f * g)[k]   for each k in active_idx.
    Only the rows for indices in active_idx are built.
    """
    n = f.shape[0]
    m = active_idx.size
    A = np.zeros((m, n), dtype=np.float64)

    for r, k in enumerate(active_idx):
        j_start = max(0, k - (n - 1))
        j_end = min(n - 1, k)
        j = np.arange(j_start, j_end + 1, dtype=int)
        A[r, j] = f[k - j]           # f shifted
    return A


def solve_lp_max_sum(f: np.ndarray, M: float, rel_tol: float = 0.02) -> np.ndarray | None:
    """
    Solve   maximise Σ g_j   subject to   g_j ≥ 0  and   (f*g)[k] ≤ M  for all k.
    Only constraints with (f*f)[k] ≥ (1‑rel_tol)·M are kept (active set).
    Returns the optimal g (or None on failure).
    """
    conv_f = linear_convolution(f)
    # keep constraints that are “almost” active
    threshold = M * (1.0 - rel_tol)
    active = np.where(conv_f >= threshold)[0]
    if active.size < 5:          # safety fallback
        active = np.arange(conv_f.shape[0])

    A = build_convolution_matrix_active(f, active)
    b = np.full(A.shape[0], M, dtype=np.float64)
    c = -np.ones(f.shape[0], dtype=np.float64)   # maximise Σg  → minimise –Σg
    bounds = [(0, None)] * f.shape[0]

    # hi‑gHS solver – works fast for moderate sized problems
    try:
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    except Exception:           # older SciPy versions may lack 'highs'
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds)

    if not res.success:
        return None
    g = res.x
    g[g < 0] = 0.0                # numeric safety
    return g


# ----------------------------------------------------------------------
# Simulated annealing – cheap mass‑transfer updates
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer SA that keeps the ℓ¹‑norm exactly target_sum."""
    n = start_seq.shape[0]
    a = start_seq.copy()
    conv = linear_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9997
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[SA] new best max={best_max:.6f}")

        if a.sum() == 0:
            break
        # donor chosen proportionally to its mass
        i = np.random.choice(n, p=a / target_sum)
        j = np.random.randint(0, n)
        if i == j or a[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), a[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        new_conv = conv.copy()
        # update convolution efficiently (see original source)
        new_conv[i : i + n] += 2.0 * delta * a
        new_conv[j : j + n] -= 2.0 * delta * a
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
            a[i] -= delta
            a[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay
    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single ε moves)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Final local optimiser – moves a tiny ε from one entry to another."""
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
# Main entry point – respects the global time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Optimises a non‑negative step‑function for the evaluate_sequence metric.
    Starts from the current best (or a uniform seed), performs a
    Frank‑Wolfe style LP update, and finishes with simulated‑annealing
    and a short hill‑climb.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5      # tiny safety margin

    # ------------------------------------------------------------------
    # Determine problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 2000
        init_seq = np.full(n, 1.0)

    target_sum = math.sqrt(2.0 * n)

    # normalise initial sequence to the required ℓ¹‑norm
    init_seq = np.maximum(init_seq, 0.0)
    s = init_seq.sum()
    if s == 0.0:
        init_seq = np.full(n, target_sum / n)
    else:
        init_seq = init_seq * (target_sum / s)

    best_seq = init_seq.copy()
    best_max = linear_convolution(best_seq).max()
    print(f"[init] n={n}, max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – Frank‑Wolfe style LP updates
    # ------------------------------------------------------------------
    iter_cnt = 0
    while time.time() < deadline - 30.0 and iter_cnt < 25:
        iter_cnt += 1
        conv = linear_convolution(best_seq)
        M = conv.max()

        g = solve_lp_max_sum(best_seq, M, rel_tol=0.02)
        if g is None:
            print(f"[LP] iteration {iter_cnt} failed, aborting LP phase")
            break

        sum_g = g.sum()
        if sum_g == 0.0:
            print("[LP] zero‑mass direction, aborting LP phase")
            break

        g_scaled = g * (target_sum / sum_g)

        # convex combination: larger step only in the very first iteration
        t = 0.5 if iter_cnt == 1 else 0.2
        cand = (1.0 - t) * best_seq + t * g_scaled
        cand = np.maximum(cand, 0.0)
        cand = cand * (target_sum / cand.sum())      # enforce exact ℓ¹‑norm

        cand_max = linear_convolution(cand).max()
        print(f"[LP] iter {iter_cnt}, cand max={cand_max:.6f}")

        if cand_max < best_max - 1e-9:
            best_seq = cand
            best_max = cand_max
            print(f"[LP] new best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – simulated annealing refinement
    # ------------------------------------------------------------------
    if time.time() < deadline - 10.0:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = simulated_annealing(best_seq, target_sum, deadline)
        best_max = linear_convolution(best_seq).max()
        print(f"[SA] post‑refine max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – tiny hill‑climber
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final projection & reporting
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # with our normalisation this equals final_max
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()