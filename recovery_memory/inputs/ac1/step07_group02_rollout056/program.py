"""
Hybrid optimizer for the step‑height (min‑max autocorrelation) problem.

The routine consists of four phases:

1️⃣  Quick analytic families (uniform, power‑law, exponential, cosine‑power …)
    – each candidate is rescaled to the ℓ¹‑norm √(2 n) and its max‑convolution
    is evaluated.  The best of these seeds the later stages.

2️⃣  A linear‑programming (LP) refinement inspired by the “alternating LP”
    method from the problem statement.  For the current sequence f we
    solve

        max   Σ g_i
        s.t.  (f * g)[k] ≤ M   ∀k   (M = maxₖ (f*f)[k])
              g_i ≥ 0

    The LP has n variables and (2 n‑1) linear constraints and can be
    solved with SciPy's HiGHS interior‑point solver.  The optimal g
    (scaled back to the target ℓ¹‑norm) is mixed into f with a small
    step‑size t.  This step strictly does not increase the current
    max‑convolution and quickly drives the objective down.

3️⃣  A strong exact sub‑gradient descent on the true max‑convolution,
    followed by a short simulated‑annealing hill‑climber for global
    polishing.

4️⃣  A final deterministic hill‑climber (tiny mass transfers) for
    polishing.  The best sequence obtained is projected onto the simplex
    {x≥0, Σx = √(2 n)} and returned.

All phases respect the global time budget (default 1000 s).  The code
uses only NumPy, SciPy and the supplied ``evaluate_sequence`` for final
scoring.
"""

import math
import random
import time
from typing import List

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Simplex projection {x ≥ 0, Σx = s}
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
# Linear convolution via FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution of x with itself (FFT implementation)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Analytic families (quick baselines)
# ----------------------------------------------------------------------
def generate_analytic_candidates(n: int) -> List[np.ndarray]:
    """Generate a modest collection of hand‑crafted shapes."""
    candidates = []

    # 1. Uniform
    candidates.append(np.full(n, 1.0))

    # 2. Beta‑shaped (x**α (L‑x)**β), L = n+0.5
    x = np.arange(n, dtype=float) + 0.5
    for α in np.linspace(0.2, 3.0, 7):
        for β in np.linspace(0.2, 3.0, 7):
            cand = (x ** α) * ((n + 0.5 - x) ** β)
            candidates.append(cand)

    # 3. Symmetric cosine‑power
    for p in np.linspace(0.5, 3.0, 8):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** p
        candidates.append(cand)

    # 4. Monotone exponential decay from the left end
    for γ in np.linspace(5e-4, 2e-2, 12):
        cand = np.exp(-γ * np.arange(n))
        candidates.append(cand)

    # 5. Power‑law decay
    for α in np.linspace(0.2, 3.0, 9):
        cand = 1.0 / (np.arange(n) + 1) ** α
        candidates.append(cand)

    # 6. Linear decreasing with a cutoff
    for frac in np.linspace(0.3, 0.9, 7):
        cut = int(frac * n)
        lin = np.concatenate([np.linspace(1.0, 0.0, cut), np.zeros(n - cut)])
        candidates.append(lin)

    # 7. Random smooth shapes (Gaussian smoothing)
    sigma_vals = [2, 4, 8]
    rng = np.random.default_rng(0)
    for sigma in sigma_vals:
        raw = rng.random(n)
        xl = np.arange(-3 * sigma, 3 * sigma + 1)
        kern = np.exp(-0.5 * (xl / sigma) ** 2)
        kern /= kern.sum()
        smooth = np.convolve(raw, kern, mode="same")
        candidates.append(np.maximum(smooth, 0.0))

    # 8. Mixture of exponential and uniform
    for γ in [0.001, 0.005, 0.01]:
        exp_vec = np.exp(-γ * np.arange(n))
        for w in [0.3, 0.5, 0.7]:
            cand = w * exp_vec + (1 - w) * np.ones(n)
            candidates.append(cand)

    return candidates


# ----------------------------------------------------------------------
# LP utilities – convolution constraint matrix for a given f
# ----------------------------------------------------------------------
def conv_constraint_matrix(f: np.ndarray) -> sp.csc_matrix:
    """
    Return the (2n‑1)×n matrix A such that A @ g = f * g (full linear convolution).
    The matrix is built from constant diagonals:  A_{k,j} = f_{k‑j} for k≥j,
    otherwise 0.
    """
    n = f.shape[0]
    # each diagonal offset d (0 … n‑1) has constant value f[d] of length n
    data = np.tile(f[:, None], (1, n))      # shape (n, n), row i = f[i] repeated
    offsets = np.arange(n)                 # 0…n‑1
    A = sp.diags(data, offsets, shape=(2 * n - 1, n), format="csc")
    return A


def solve_lp_under_max(f: np.ndarray, M: float) -> np.ndarray:
    """
    Solve   max Σ g_i   s.t.   (f * g)[k] ≤ M  ∀k,   g_i ≥ 0.
    Returns the optimal g (may be all zeros if the LP fails).
    """
    n = f.shape[0]
    A = conv_constraint_matrix(f)               # (2n‑1)×n sparse
    b = np.full(2 * n - 1, M)                  # RHS of each inequality
    c = -np.ones(n)                            # minimize –Σg_i  → maximize Σg_i
    bounds = [(0, None)] * n

    # HiGHS interior‑point solver handles sparse A efficiently
    res = opt.linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                      method="highs", options={"disp": False})
    if res.success:
        return res.x
    # fallback: return zeros (feasible)
    return np.zeros_like(f)


# ----------------------------------------------------------------------
# Exact sub‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20000,
    alpha0: float = 0.35,
) -> (np.ndarray, float):
    """
    Exact sub‑gradient descent on max(conv) with simplex projection.
    Returns (best_sequence, best_max).
    """
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()

        # sub‑gradient of max: uniform weight on all active entries
        mask = (conv >= max_c - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = seq[::-1]
        tmp = np.convolve(rev, w, mode="full")
        grad = 2.0 * tmp[n - 1 : n - 1 + n]

        direction = -grad
        direction -= direction.mean()                 # stay on the simplex hyperplane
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
# Simulated annealing hill‑climber
# ----------------------------------------------------------------------
def annealing_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """
    Annealing hill‑climber that moves small mass packets while occasionally
    accepting uphill moves.
    """
    n = seq.shape[0]
    cur_seq = seq.copy()
    cur_max = linear_convolution(cur_seq).max()
    best_seq = cur_seq.copy()
    best_max = cur_max

    start = time.time()
    total = deadline - start
    while time.time() < deadline:
        elapsed = time.time() - start
        T = max(1e-9, 0.02 * (1.0 - elapsed / total))

        i, j = np.random.randint(0, n, size=2)
        if i == j or cur_seq[i] < 1e-12:
            continue

        eps = target_sum / n * (0.003 + 0.017 * random.random())
        if cur_seq[i] < eps:
            continue

        cand = cur_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = simplex_projection(cand, target_sum)

        val = linear_convolution(cand).max()
        delta = val - cur_max
        if delta < 0.0 or random.random() < math.exp(-delta / T):
            cur_seq = cand
            cur_max = val
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cand.copy()
                print(f"[Anneal] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Deterministic hill‑climber (tiny transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """
    Deterministic hill‑climber that performs tiny mass transfers.
    """
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    # a modest transfer size – larger than the original 0.001·target_sum/n
    eps = 0.005 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = simplex_projection(cand, target_sum)
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimizes
    ``evaluate_sequence``.  The routine runs for at most ``budget_s`` seconds
    and returns the best sequence found (as a plain Python list).
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3      # safety margin

    # --------------------------------------------------------------
    # Determine problem size (use previous solution if available)
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(int(prev.size * 1.2), prev.size, 2500)
        xs_old = np.linspace(0.0, 1.0, prev.size)
        xs_new = np.linspace(0.0, 1.0, n)
        warm_start = np.interp(xs_new, xs_old, prev)
    else:
        n = 3000
        warm_start = None

    target_sum = math.sqrt(2.0 * n)       # ℓ¹‑norm we enforce (scaling invariance)

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to evaluate a raw candidate and possibly update the best
    # ------------------------------------------------------------------
    def try_candidate(cand_raw: np.ndarray, label: str = ""):
        nonlocal best_seq, best_max
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_sum / total)    # renormalise to target ℓ¹‑norm
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 0 – analytic families (quick baselines)
    # --------------------------------------------------------------
    for cand in generate_analytic_candidates(n):
        try_candidate(cand, "analytic")

    # Warm start from previous best if we have it
    if warm_start is not None:
        try_candidate(warm_start, "warm_start")

    # --------------------------------------------------------------
    # Phase 1 – LP‑based refinement (the core new ingredient)
    # --------------------------------------------------------------
    # Ensure we have a starting point
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    iteration = 0
    # Keep a modest amount of time for the later stochastic polishing
    while time.time() < deadline - 15.0:
        iteration += 1
        cur_conv = linear_convolution(best_seq)
        M = cur_conv.max()

        # Solve the LP: maximise Σ g_i subject to (best_seq * g) ≤ M
        g0 = solve_lp_under_max(best_seq, M)
        sum_g0 = g0.sum()
        if sum_g0 <= 1e-12:
            # LP could not produce a useful direction – exit early
            break

        # Rescale to the target ℓ¹‑norm
        g = g0 * (target_sum / sum_g0)

        # Mixing parameter – start relatively aggressive and decay
        t = max(0.05, 0.25 * (0.9 ** (iteration - 1)))

        # Convex combination and projection back onto the simplex
        new_seq = (1.0 - t) * best_seq + t * g
        new_seq = simplex_projection(new_seq, target_sum)

        new_max = linear_convolution(new_seq).max()
        if new_max < best_max - 1e-12:
            best_max = new_max
            best_seq = new_seq.copy()
            print(f"[LP {iteration}] new best max={best_max:.8f}")

        # Optional cheap sub‑gradient refinement after each LP step
        # (only a few iterations to keep the time budget in check)
        sub_dead = time.time() + 2.0
        seq_sub, max_sub = subgradient_refine(
            new_seq, target_sum, sub_dead, max_iters=3000, alpha0=0.30
        )
        if max_sub < best_max:
            best_max = max_sub
            best_seq = seq_sub.copy()
            print(f"[LP‑Sub {iteration}] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 2 – global stochastic polishing (annealing + hill‑climb)
    # --------------------------------------------------------------
    if best_seq is not None:
        anneal_dead = deadline - 5.0
        if anneal_dead - time.time() > 5.0:
            best_seq = annealing_climb(best_seq, target_sum, anneal_dead)
            best_max = linear_convolution(best_seq).max()
            print(f"[Anneal] post‑anneal best max={best_max:.8f}")

    # Final deterministic hill‑climber
    if best_seq is not None:
        final_dead = deadline
        best_seq = hill_climb(best_seq, target_sum, final_dead)
        best_max = linear_convolution(best_seq).max()

    # --------------------------------------------------------------
    # Final projection & return
    # --------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max={final_max:.8f}, length={len(best_seq)}")

    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()