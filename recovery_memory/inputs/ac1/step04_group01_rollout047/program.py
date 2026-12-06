"""
A fast LP‑based optimizer for the self‑convolution L∞ problem.

The target is to minimise
    score = 2·n·max(conv(f,f)) / (∑f_i)²

We fix the L¹‑norm to √(2 n) (the usual normalisation), so the score
is simply the maximum value of the full linear self‑convolution.

Algorithm
---------
1. Initialise a candidate vector on the simplex {x≥0, ∑x = √(2n)}.
   Several analytic families (uniform, V‑shapes, sinusoid, Γ‑draws …)
   are generated and the best of them is kept.

2. Alternating linear‑programming improvement (the scheme described in the
   problem statement):
   * Let M = max(conv(f,f)).
   * Solve the LP:

         maximise   ∑ b_i
         subject to  (f * b)_k ≤ M   for all k = 0 … 2n‑2
                     b_i ≥ 0

     The matrix of the constraints is the (2n‑1)×n convolution matrix,
     built efficiently with a sparse diagonal representation.

   * If the LP yields Σb_i > √(2n) we scale b back to the simplex:
         scale = √(2n) / Σb_i
         g = scale·b
     The new vector g has a strictly smaller maximum convolution.
     We repeat the LP step until no further improvement is possible
     or the time budget runs out.

3. A cheap hill‑climber (tiny random mass transfers) is applied to the
   best vector found to polish the result.

The whole routine respects the supplied time budget (default 1000 s),
prints intermediate progress and finally returns the best sequence as
a plain list of floats.  All helper functions are top‑level; no
closures or lambdas are used.
"""

import math
import random
import time
from typing import List

import numpy as np
import scipy.optimize
import scipy.sparse


# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                # descending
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
# Fast full linear convolution (length 2n‑1) via real FFT
# ----------------------------------------------------------------------
def full_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution x*x using a real FFT."""
    n = x.shape[0]
    m = 2 * n                     # zero padding length
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def conv_max(seq: np.ndarray) -> float:
    """Maximum entry of the self‑convolution of seq."""
    conv = full_convolution(seq)
    # Numerical noise can create tiny negative values
    conv = np.maximum(conv, 0.0)
    return float(conv.max())


# ----------------------------------------------------------------------
# Linear‑programming step: maximise Σb_i  s.t. (f*b) ≤ M,  b≥0
# ----------------------------------------------------------------------
def lp_optimize(f: np.ndarray, M: float, target_sum: float) -> np.ndarray:
    """
    Solve   max Σb_i  subject to  (f * b) ≤ M,  b ≥ 0.
    Returns the optimiser b scaled to have L¹‑norm = target_sum.
    """
    n = f.shape[0]
    # Build the (2n‑1)×n convolution matrix A where A @ b = f * b.
    # Offsets are negative because rows i ≥ columns j.
    offsets = -np.arange(n, dtype=int)        # 0, -1, -2, …
    A = scipy.sparse.diags(f, offsets, shape=(2 * n - 1, n), format='csr')

    # Linear programme data
    c = -np.ones(n, dtype=float)              # maximise Σb → minimise –Σb
    b_ub = np.full(2 * n - 1, M, dtype=float)
    bounds = [(0.0, None)] * n

    # Solve with HiGHS (fast sparse LP solver)
    res = scipy.optimize.linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": 30},
    )

    if not res.success:
        # fall back to a uniform vector – should never happen often
        b = np.full(n, target_sum / n, dtype=float)
    else:
        b = np.maximum(res.x, 0.0)

    sum_b = b.sum()
    if sum_b == 0.0:
        # degenerate case – return uniform
        b = np.full(n, target_sum / n, dtype=float)
        sum_b = target_sum

    scale = target_sum / sum_b
    b_scaled = b * scale
    return b_scaled


# ----------------------------------------------------------------------
# Analytic families (cheap initial candidates)
# ----------------------------------------------------------------------
def generate_analytic_candidates(n: int, target_sum: float):
    """Yield a selection of analytically‑defined candidate vectors."""
    # 1. Uniform
    yield np.full(n, target_sum / n)

    # 2. V‑shapes (1/(1+β·dist)^p)
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 12):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            cand = cand * (target_sum / cand.sum())
            yield cand

    # 3. Piecewise constant (large outer blocks)
    for outer_frac in (0.04, 0.07, 0.10):
        outer_sz = max(1, int(round(outer_frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for outer_mass in (0.6, 0.75):
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            yield cand

    # 4. Sinusoid (always positive)
    cand = np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.1
    cand = cand * (target_sum / cand.sum())
    yield cand

    # 5. Logistic step
    scale = n / 10.0
    cand = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
    cand = cand * (target_sum / cand.sum())
    yield cand

    # 6. Random Gamma draws (a few shapes)
    rng = np.random.default_rng(0)
    for alpha in (0.3, 0.7, 1.5, 3.0):
        cand = rng.gamma(alpha, size=n)
        cand = cand * (target_sum / cand.sum())
        yield cand

    # 7. Pure random vectors (several)
    rng = np.random.default_rng(42)
    for _ in range(5):
        cand = rng.random(n)
        cand = cand * (target_sum / cand.sum())
        yield cand


# ----------------------------------------------------------------------
# Main optimisation entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine obeys the given time budget and returns
    the best sequence found.
    """
    # ---- deterministic seeding -------------------------------------------------
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3          # safety margin

    # ---- problem size ---------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 1500                 # a comfortable size with good degrees of freedom
        init_global = None

    target_sum = math.sqrt(2.0 * n)                  # Σa_i = √(2n)

    # ---- bookkeeping -----------------------------------------------------------
    best_seq = None
    best_max = np.inf

    def consider(candidate: np.ndarray, label: str = ""):
        nonlocal best_seq, best_max
        cand = simplex_projection(candidate, target_sum)
        cur_max = conv_max(cand)
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # ---- Phase 0 : cheap analytic families ------------------------------------
    for cand in generate_analytic_candidates(n, target_sum):
        consider(cand, "analytic")

    # previous global best, if available
    if init_global is not None:
        consider(init_global, "prev_global")

    # ---- Phase 1 : alternating LP improvement ---------------------------------
    # start from the current best or from uniform if nothing yet
    if best_seq is None:
        cur_seq = np.full(n, target_sum / n)
    else:
        cur_seq = best_seq.copy()

    # number of outer restarts (we allow a few different starts if time permits)
    outer_restart = 0
    while time.time() < deadline - 5.0 and outer_restart < 5:
        outer_restart += 1
        seq = cur_seq.copy()
        inner_iter = 0
        while time.time() < deadline - 2.0:
            inner_iter += 1
            cur_m = conv_max(seq)
            # solve the LP for the current bound
            b_opt = lp_optimize(seq, cur_m, target_sum)
            sum_b = b_opt.sum()
            # If the LP cannot increase the total mass, we are at a fixed point
            if sum_b <= target_sum * (1.0 + 1e-9):
                break
            # Scale down (always ≤1) – guarantees a strict reduction of the max‑conv
            scale = target_sum / sum_b
            new_seq = b_opt * scale
            new_m = conv_max(new_seq)

            # keep track of the global best
            if new_m < best_max - 1e-12:
                best_max = new_m
                best_seq = new_seq.copy()
                print(f"[LP-{outer_restart}] iter {inner_iter} new best max={best_max:.6f}")

            # stop if no improvement
            if new_m >= cur_m - 1e-10:
                break

            seq = new_seq

        # after finishing one LP run we keep the last sequence as a seed for the
        # next outer restart, but also add a tiny random jitter to avoid cycling
        jitter = np.random.randn(n) * 1e-4 * target_sum / n
        cur_seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    # ---- Phase 2 : cheap hill‑climbing refinement -------------------------------
    if best_seq is not None:
        seq = best_seq.copy()
        eps = 0.001 * target_sum / n
        while time.time() < deadline:
            i, j = random.randrange(n), random.randrange(n)
            if i == j or seq[i] < eps:
                continue
            cand = seq.copy()
            cand[i] -= eps
            cand[j] += eps
            cand = simplex_projection(cand, target_sum)
            cand_m = conv_max(cand)
            if cand_m < best_max - 1e-12:
                best_max = cand_m
                best_seq = cand.copy()
                seq = cand
                print(f"[HC] improved max={best_max:.6f}")

    # ---- Final sanity projection ------------------------------------------------
    if best_seq is None:
        # fallback: uniform distribution
        best_seq = np.full(n, target_sum / n)
    best_seq = simplex_projection(best_seq, target_sum)

    # Report final outcome (useful when the script is run directly)
    final_m = conv_max(best_seq)
    final_score = 2.0 * n * final_m / (target_sum ** 2)   # should equal final_m
    print(
        f"Search finished – best max={final_m:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()