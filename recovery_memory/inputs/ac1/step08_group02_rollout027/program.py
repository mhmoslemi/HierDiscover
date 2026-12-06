"""
LP‑based step‑function optimiser
================================

The evaluation function is

    score = 2 * n * max(conv(a,a)) / (sum(a)**2)

If we fix the L¹‑norm to  √(2 n) the denominator becomes 2 n and the
objective reduces to the maximum entry of the *full* self‑convolution.
For a fixed length `n` we therefore minimise

    max_k ( (f * b)_k )      with   b ≥ 0 ,  Σ b = √(2 n)

where `f` is the current candidate.  For a *given* `f` the constraints
are linear in the unknown `b` and the maximal convolution value
`M` can be introduced as an additional variable.  The following linear
program exactly solves the sub‑problem

    minimise   M
    subject to   A(f)·b ≤ M      (all convolution positions)
                Σ b = √(2 n)
                b ≥ 0

`A(f)` is the (2 n‑1)×n Toeplitz matrix that performs the linear
convolution of `f` with a vector `b`.  By repeatedly solving this LP
and replacing the current sequence with the LP optimum we obtain a
monotonically decreasing objective.  After each LP we run a tiny
hill‑climber (pairwise mass transfers) to polish the result and try
a few cheap post‑processes (sorting, symmetrisation, smoothing,
power‑transforms).

The driver runs several restarts with different random initialisations
and tries a few lengths (≈ 2000) within the 1000 s budget.  The best
sequence (projected onto the feasible simplex and clipped to the
allowed range) is finally evaluated with `evaluate_sequence` and
returned.

The code only relies on NumPy, SciPy and the provided `evaluate_sequence`.
"""

import math
import random
import time

import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import linprog
from numpy.fft import rfft, irfft


# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project `v` onto the simplex {x ≥ 0, sum(x)=s}."""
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
# Fast convolution (full linear) using real FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution `x * x` via real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast evaluation: maximal entry of the self‑convolution
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max entry of the full self‑convolution of `seq`."""
    if seq.size == 0:
        return np.inf
    s = seq.sum()
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Solve the linear programme that minimises the maximal convolution
# ----------------------------------------------------------------------
def lp_min_maxconv(f: np.ndarray, target_sum: float):
    """
    Given a current sequence `f`, solve

        minimise   M
        subject to A(f)·b ≤ M,
                   Σ b = target_sum,
                   b ≥ 0.

    Returns (b_opt, M_opt) or (None, None) on failure.
    """
    n = f.shape[0]

    # Build the Toeplitz matrix that represents convolution with f.
    # First column: f followed by (n‑1) zeros, first row: f[0] then zeros.
    c = np.concatenate([f, np.zeros(n - 1)])
    r = np.concatenate([f[:1], np.zeros(n - 1)])
    A = toeplitz(c, r)                     # shape (2n‑1, n)

    # Inequalities: A·b - M ≤ 0   →   [A, -1]·[b;M] ≤ 0
    A_ub = np.hstack([A, -np.ones((2 * n - 1, 1))])
    b_ub = np.zeros(2 * n - 1)

    # Equality: Σ b = target_sum
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = np.array([target_sum])

    # Objective: minimise M
    c_obj = np.zeros(n + 1)
    c_obj[-1] = 1.0

    # Variable bounds: 0 ≤ b_i ≤ 1000 (the evaluate_sequence caps at 1000)
    bounds = [(0.0, 1000.0)] * n + [(0.0, None)]

    res = linprog(
        c=c_obj,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if not res.success:
        return None, None
    b_opt = res.x[:n]
    M_opt = res.x[-1]
    # Numerical noise may push a few entries slightly negative:
    b_opt = np.maximum(b_opt, 0.0)
    return b_opt, M_opt


# ----------------------------------------------------------------------
# Tiny hill‑climber (pairwise mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Simple stochastic hill‑climber that moves tiny mass between two positions."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_val = fast_score(best_seq)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue

        # step size: a small fraction of the total mass per coordinate
        base = 0.003 * target_sum / n
        eps = min(base, 0.5 * best_seq[i])
        if random.random() < 0.3:
            eps = min(0.01 * target_sum / n, 0.5 * best_seq[i])

        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = simplex_projection(cand, target_sum)

        cur = fast_score(cand)
        if cur < best_val:
            best_val = cur
            best_seq = cand
            print(f"[HC] new best max = {best_val:.6f}")

    return best_seq


# ----------------------------------------------------------------------
# Smoothing helper (3‑point kernel, with reprojection)
# ----------------------------------------------------------------------
def smooth_sequence(seq: np.ndarray, target_sum: float, times: int = 2) -> np.ndarray:
    """Apply a 3‑point smoothing kernel a few times, re‑project each pass."""
    kernel = np.array([0.25, 0.5, 0.25])
    cur = seq.copy()
    for _ in range(times):
        cur = np.convolve(cur, kernel, mode="same")
        cur = simplex_projection(cur, target_sum)
    return cur


# ----------------------------------------------------------------------
# Main optimisation driver for a single length
# ----------------------------------------------------------------------
def optimise_length(
    n: int,
    init_seq: np.ndarray | None,
    deadline: float,
) -> tuple[np.ndarray, float]:
    """
    Optimise a sequence of length ``n`` until ``deadline``.
    Returns the best sequence found and its maximal convolution value.
    """
    target_sum = math.sqrt(2.0 * n)
    best_seq = None
    best_val = np.inf

    # Warm start if available
    if init_seq is not None:
        cur = simplex_projection(np.asarray(init_seq, dtype=float), target_sum)
        cur = np.clip(cur, 0.0, 1000.0)
        best_seq = cur.copy()
        best_val = fast_score(cur)

    # -------------------- iterative LP + hill‑climb --------------------
    while time.time() < deadline - 2.0:
        # 1) Solve the LP that reduces the maximal convolution
        b_opt, M_opt = lp_min_maxconv(best_seq, target_sum)
        if b_opt is None:
            print("[LP] infeasible – terminating this length")
            break

        # Ensure feasibility after tiny numeric drift
        b_opt = simplex_projection(b_opt, target_sum)

        new_val = fast_score(b_opt)
        if new_val + 1e-12 < best_val:
            best_seq = b_opt
            best_val = new_val
            print(f"[LP] improvement – new max = {best_val:.6f}")

            # 2) Polishing hill‑climb (short, uses remaining slice time)
            hc_dead = time.time() + min(4.0, deadline - time.time() - 0.5)
            best_seq = hill_climb(best_seq, target_sum, hc_dead)
            best_val = fast_score(best_seq)

        else:
            # No improvement – break out of the LP loop
            break

        # 3) Cheap post‑processes (try a few deterministic transforms)
        candidates = [best_seq]
        candidates.append(np.sort(best_seq)[::-1])                      # descending
        candidates.append((best_seq + best_seq[::-1]) / 2.0)           # symmetrise
        candidates.append(smooth_sequence(best_seq, target_sum, times=2))
        for p in [0.5, 1.5, 2.0]:
            trans = np.power(best_seq, p)
            trans = simplex_projection(trans, target_sum)
            candidates.append(trans)

        for cand in candidates:
            val = fast_score(cand)
            if val + 1e-12 < best_val:
                best_val = val
                best_seq = cand.copy()
                print(f"[Post] improved max = {best_val:.6f}")

    return best_seq, best_val


# ----------------------------------------------------------------------
# Global entry point required by the evaluation platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence`` within the allotted time budget.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # safety margin

    # Choose a few lengths to explore (adjustable depending on remaining time)
    lengths = [1800, 2000, 2200, 2400]
    best_overall_seq = None
    best_overall_val = np.inf
    best_n = None

    for n in lengths:
        if time.time() >= deadline - 5.0:
            break
        print(f"\n=== Optimising length n = {n} ===")
        target_sum = math.sqrt(2.0 * n)

        # Warm start from the global variable if it matches the length
        if "height_sequence_1" in globals():
            prev = np.asarray(globals()["height_sequence_1"], dtype=float)
            if prev.size == n:
                init = prev
            else:
                # truncate or pad with zeros to the right size
                if prev.size > n:
                    init = prev[:n]
                else:
                    init = np.concatenate([prev, np.zeros(n - prev.size)])
        else:
            # random positive start
            init = np.random.gamma(0.5, size=n)

        # Run the optimiser for the current length
        seq_best, val_best = optimise_length(n, init, deadline)

        # Keep the best across different lengths
        if val_best < best_overall_val:
            best_overall_val = val_best
            best_overall_seq = seq_best.copy()
            best_n = n
            print(f"*** New global best (n={n}) max = {best_overall_val:.6f}")

        # If we still have a generous chunk of time, perform an extra
        # random restart for the same length.
        if time.time() < deadline - 20.0:
            extra_init = np.random.gamma(0.5, size=n)
            seq_extra, val_extra = optimise_length(n, extra_init, deadline)
            if val_extra < best_overall_val:
                best_overall_val = val_extra
                best_overall_seq = seq_extra.copy()
                best_n = n
                print(f"*** New global best after restart (n={n}) max = {best_overall_val:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection & clipping
    # ------------------------------------------------------------------
    if best_overall_seq is None:
        # extremely unlikely – fall back to a uniform sequence
        best_n = 2000
        target_sum = math.sqrt(2.0 * best_n)
        best_overall_seq = np.full(best_n, target_sum / best_n)
    else:
        target_sum = math.sqrt(2.0 * best_n)

    best_overall_seq = simplex_projection(best_overall_seq, target_sum)
    best_overall_seq = np.clip(best_overall_seq, 0.0, 1000.0)

    # ------------------------------------------------------------------
    # Final true evaluation
    # ------------------------------------------------------------------
    try:
        true_score = evaluate_sequence(best_overall_seq.tolist())
    except Exception as e:        # pragma: no cover
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", e)

    print(
        f"\nSearch finished – best fast score = {best_overall_val:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {best_n}"
    )

    # Export for possible reuse in later runs
    globals()["height_sequence_1"] = best_overall_seq.tolist()
    return best_overall_seq.tolist()