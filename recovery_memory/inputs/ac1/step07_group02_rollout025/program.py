"""
LP‑based iterative refinement for the step‑height problem.

The algorithm works as follows:

1. Choose a moderate length `n` (default ≈2500) and a monotone
   non‑increasing seed (exponential decay, optionally warm‑started from a
   previously found sequence).  The seed is scaled so that its ℓ¹‑norm
   equals the target value `S = sqrt(2·n)`.  With this normalization the
   evaluation function reduces to `max(conv(a,a))`.

2. **LP refinement** – Repeatedly solve a linear programme that, for the
   current vector `f`, finds a new monotone vector `g` with the largest
   possible ℓ¹‑norm under the constraint `‖f∗g‖∞ ≤ M`,
   where `M = max(conv(f,f))`.  The LP is

        maximise   1ᵀ g
        subject to  A_conv·g ≤ M·1       (convolution constraints)
                    -g_i + g_{i+1} ≤ 0  (monotonicity)
                    g_i ≥ 0

   `A_conv` is the (2n‑1)×n matrix that maps a vector to its
   convolution with the fixed `f`.  After solving we scale `g` to the
   target ℓ¹‑norm and move a fraction `t` towards it:
   `f ← (1‑t)·f + t·g`.  The fraction slowly decreases with the
   iteration count, guaranteeing stability.  Each LP iteration can only
   lower the maximal convolution value, so the bound monotonically
   improves.

3. **Polishing** – When the allotted time is almost exhausted we apply
   a short simulated‑annealing hill‑climber followed by a deterministic
   tiny‑transfer hill‑climber.  Both respect the ℓ¹‑norm and the
   non‑negativity constraints.

The whole routine respects the 1000 s budget, prints progress
information, stores the best vector under the global name
`height_sequence_1`, and finally returns it as a plain ``list[float]``.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Convolution helpers (FFT based – fast for evaluation)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution of x with itself (FFT, length 2·len(x)‑1)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Simple monotone (non‑increasing) projection – pool‑adjacent‑violators
# ----------------------------------------------------------------------
def monotone_decreasing_projection(v: np.ndarray) -> np.ndarray:
    """Isotonic regression onto the cone {x₀ ≥ x₁ ≥ … ≥ x_{n‑1}}."""
    n = len(v)
    # work on a copy
    x = v.astype(np.float64)
    # PAVA – maintain a list of (value, weight)
    weight = np.ones(n, dtype=np.float64)
    i = 0
    while i < n - 1:
        if x[i] < x[i + 1] - 1e-12:
            # merge blocks i and i+1
            tot_w = weight[i] + weight[i + 1]
            avg = (x[i] * weight[i] + x[i + 1] * weight[i + 1]) / tot_w
            x[i] = avg
            weight[i] = tot_w
            # delete i+1 entry
            x = np.delete(x, i + 1)
            weight = np.delete(weight, i + 1)
            n -= 1
            # move back if possible
            i = max(i - 1, 0)
        else:
            i += 1
    # expand the blocks back to original size
    out = np.empty(len(v), dtype=np.float64)
    pos = 0
    for val, w in zip(x, weight):
        out[pos : pos + int(w)] = val
        pos += int(w)
    return out


# ----------------------------------------------------------------------
# Build the (2n‑1)×n convolution matrix for a fixed vector a:
#   (A·b)[k] = Σ_i a_i * b_{k‑i}
# ----------------------------------------------------------------------
def build_convolution_matrix(a: np.ndarray) -> np.ndarray:
    n = a.shape[0]
    rows = 2 * n - 1
    A = np.empty((rows, n), dtype=np.float64)
    # each column j receives a shifted copy of a
    for j in range(n):
        A[j : j + n, j] = a
    return A


# ----------------------------------------------------------------------
# LP refinement step – given `f`, compute a monotone `g` with maximal
# ℓ¹‑norm under ‖f∗g‖∞ ≤ M, then move a fraction towards `g`.
# ----------------------------------------------------------------------
def lp_refinement(
    f: np.ndarray,
    target_sum: float,
    deadline: float,
    t_initial: float = 0.5,
) -> (np.ndarray, float):
    """
    Perform a series of LP refinements until the deadline is reached.
    Returns the best vector seen and its maximal convolution value.
    """
    n = f.shape[0]
    rows = 2 * n - 1

    # monotonicity matrix (n‑1 constraints)
    A_mon = np.zeros((n - 1, n), dtype=np.float64)
    idx = np.arange(n - 1)
    A_mon[idx, idx] = -1.0
    A_mon[idx, idx + 1] = 1.0
    b_mon = np.zeros(n - 1, dtype=np.float64)

    best_vec = f.copy()
    best_val = linear_convolution(f).max()
    iteration = 0

    while time.time() < deadline - 5.0:
        iteration += 1
        # --- current bound M ------------------------------------------------
        conv_f = linear_convolution(f)
        M = conv_f.max()

        # --- construct convolution matrix for current f --------------------
        A_conv = build_convolution_matrix(f)

        # --- assemble LP matrices -------------------------------------------
        A_ub = np.vstack([A_conv, A_mon])
        b_ub = np.concatenate([np.full(rows, M, dtype=np.float64), b_mon])

        # objective: maximise sum(g)  <=> minimise -1ᵀg
        c = -np.ones(n, dtype=np.float64)

        # solve LP (Highs interior‑point method; dense matrix is fine for n≈2500)
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=[(0, None)] * n,
            method="highs",
            options={"presolve": True, "time_limit": max(0.0, deadline - time.time())},
        )
        if not res.success:
            # Should rarely happen – abort refinements
            print(f"[LP] iteration {iteration}: solver failed – {res.message}")
            break

        g_raw = res.x
        # Enforce monotonicity (numerical noise may violate it slightly)
        g_raw = monotone_decreasing_projection(g_raw)

        sum_g = g_raw.sum()
        if sum_g <= 0:
            break
        # Scale to the target ℓ¹‑norm
        g = g_raw * (target_sum / sum_g)

        # --- convex combination ------------------------------------------------
        t = t_initial / math.sqrt(iteration)          # decreasing step size
        t = max(min(t, 0.5), 0.02)                    # stay in [0.02,0.5]
        f = (1.0 - t) * f + t * g

        # --- evaluate ---------------------------------------------------------
        cur_val = linear_convolution(f).max()
        if cur_val < best_val - 1e-12:
            best_val = cur_val
            best_vec = f.copy()
            print(f"[LP] iter {iteration:3d} → new best max = {best_val:.8f}")

    return best_vec, best_val


# ----------------------------------------------------------------------
# Deterministic tiny‑transfer hill‑climber (polishing)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = 0.0005 * target_sum / n          # very small mass transfer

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
            print(f"[HC] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Simulated‑annealing hill‑climber (allows uphill moves)
# ----------------------------------------------------------------------
def annealing_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = seq.shape[0]
    cur_seq = seq.copy()
    cur_max = linear_convolution(cur_seq).max()
    best_seq = cur_seq.copy()
    best_max = cur_max

    start = time.time()
    total = deadline - start

    while time.time() < deadline:
        elapsed = time.time() - start
        T = max(1e-7, 0.03 * (1.0 - elapsed / total))   # linear cooling

        i, j = np.random.randint(0, n, size=2)
        if i == j:
            continue
        eps = target_sum / n * (0.002 + 0.018 * random.random())
        if cur_seq[i] < eps:
            continue

        cand = cur_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = cand * (target_sum / cand.sum())          # re‑normalise

        val = linear_convolution(cand).max()
        delta = val - cur_max
        if delta < 0 or random.random() < math.exp(-delta / T):
            cur_seq = cand
            cur_max = val
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cand.copy()
                print(f"[Anneal] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Main entry point required by the grading harness
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence`` (i.e. the maximum of the self‑convolution).
    The routine runs for at most ``budget_s`` seconds and returns the best
    sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # --------------------------------------------------------------
    # Choose problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(int(prev.size * 1.1), prev.size, 2500)  # a little bigger than before
        # re‑interpolate the previous best onto the new grid (warm start)
        xs_old = np.linspace(0.0, 1.0, prev.size)
        xs_new = np.linspace(0.0, 1.0, n)
        warm_start = np.interp(xs_new, xs_old, prev)
        warm_start = np.maximum(warm_start, 0.0)
        warm_start = monotone_decreasing_projection(warm_start)
        warm_start = warm_start * (math.sqrt(2.0 * n) / warm_start.sum())
    else:
        n = 2500
        warm_start = None

    target_sum = math.sqrt(2.0 * n)        # ℓ¹‑norm we enforce

    # --------------------------------------------------------------
    # Phase 0 – quick analytic baselines
    # --------------------------------------------------------------
    def try_candidate(arr: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        total = arr.sum()
        if total == 0:
            return
        cand = arr * (target_sum / total)   # normalise
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    best_seq = None
    best_max = np.inf

    # a few generic families (much fewer than the huge list used before)
    x = np.arange(n, dtype=float) + 0.5
    # exponential decay
    for gamma in (0.001, 0.003, 0.008):
        try_candidate(np.exp(-gamma * np.arange(n)), f"exp_{gamma}")

    # power‑law decay
    for p in (0.5, 1.0, 1.5, 2.0):
        try_candidate(1.0 / (np.arange(n) + 1) ** p, f"pow_{p}")

    # cosine‑power
    for pw in (0.8, 1.5, 2.5):
        try_candidate((np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** pw, f"cos_{pw}")

    if warm_start is not None:
        try_candidate(warm_start, "warm_start")

    # --------------------------------------------------------------
    # Phase 1 – LP refinement (the core of the new method)
    # --------------------------------------------------------------
    # If we still have no feasible vector (should not happen) fall back to a simple exponential.
    if best_seq is None:
        best_seq = np.exp(-0.002 * np.arange(n))
        best_seq = best_seq * (target_sum / best_seq.sum())

    # Main LP loop – keep some reserve time for final polishing
    while time.time() < deadline - 30.0:
        remaining = deadline - time.time()
        # allocate about half of the remaining time to the LP phase,
        # the rest will be used for hill‑climbing.
        lp_deadline = time.time() + min(20.0, remaining * 0.5)

        best_seq, _ = lp_refinement(best_seq, target_sum, lp_deadline, t_initial=0.4)

    # --------------------------------------------------------------
    # Phase 2 – annealing + deterministic hill‑climber for polishing
    # --------------------------------------------------------------
    if time.time() < deadline - 5.0:
        anneal_dead = deadline - 5.0
        best_seq = annealing_climb(best_seq, target_sum, anneal_dead)

    # final tiny‑step hill‑climber
    best_seq = hill_climb(best_seq, target_sum, deadline)

    # final projection onto the ℓ¹‑simplex (numerical drift may have occurred)
    best_seq = best_seq * (target_sum / best_seq.sum())
    best_seq = np.maximum(best_seq, 0.0)

    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max = {final_max:.8f}, length = {len(best_seq)}")

    # expose the sequence for possible warm‑starts in later runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()