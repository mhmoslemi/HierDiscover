"""
Propose a non‑negative step‑function that minimizes
`evaluate_sequence`.  The algorithm implements the “alternating
mix‑LP” scheme from the paper sketch:

* keep a feasible sequence f (ℓ¹–norm = √(2 n));
* solve a linear programme max ∑b  s.t. f∗b ≤ M (current max‑conv);
* scale the LP solution to the required ℓ¹–norm → g;
* compute the optimal convex combination (1‑t) f + t g by a 1‑D
  line‑search on the exact max‑convolution (the convolution of a
  convex combination is a quadratic form);
* replace f with the new mixture; repeat until the bound stops
  improving or the time budget is exhausted;
* optionally finish with a few steps of exponentiated‑gradient descent
  and a tiny hill‑climber for polishing.

All helpers are top‑level; the routine respects the overall 1000 s
budget and returns the best sequence found.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog, minimize_scalar

# ----------------------------------------------------------------------
# FFT‑based full linear convolution (fast, real)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using a real FFT (length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def full_convolution(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full linear convolution a * b (real, dense)."""
    return np.convolve(a, b)


# ----------------------------------------------------------------------
# Euclidean projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project `v` onto the simplex of non‑negative vectors with sum `s`."""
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
# Sub‑gradient of max‑convolution (active constraints)
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Compute a sub‑gradient of max(conv) w.r.t. `a`."""
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    g = np.zeros_like(a)
    for k in active:
        if k < n:
            g[: k + 1] += 2.0 * a[k::-1]
        else:
            start = k - (n - 1)
            length = 2 * n - 1 - k
            g[start:] += 2.0 * a[:length][::-1]
    return g


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on true max‑convolution (optional polishing)
# ----------------------------------------------------------------------
def exponentiated_gradient_descent(a: np.ndarray, target_sum: float,
                                  deadline: float) -> np.ndarray:
    """Mirror‑descent style optimisation on the simplex."""
    best_a = a.copy()
    best_max = linear_convolution(best_a).max()
    eta = 0.3
    it = 0
    while time.time() < deadline:
        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = a.copy()
            print(f"[EG] iter {it} new best max={best_max:.6f}")

        grad = max_conv_subgradient(a, conv)
        a_candidate = a * np.exp(-eta * grad)
        a_candidate = simplex_projection(a_candidate, target_sum)
        new_max = linear_convolution(a_candidate).max()

        if new_max < cur_max:
            a = a_candidate
            eta = min(eta * 1.05, 2.0)
        else:
            eta *= 0.5
            if eta < 1e-6:
                a = a + 1e-4 * np.random.randn(len(a))
                a = np.maximum(a, 0.0)
                a = a * (target_sum / a.sum())
                eta = 0.3
        it += 1
    return best_a


# ----------------------------------------------------------------------
# Tiny hill‑climber (final polish)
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
# LP to obtain a partner sequence g (maximising ℓ¹‑norm under a
# convolution bound)
# ----------------------------------------------------------------------
def solve_lp_partner(f: np.ndarray, M: float, target_sum: float,
                     time_limit: float) -> np.ndarray | None:
    """Given f and a bound M, solve max ∑b  s.t. f∗b ≤ M.  Return the scaled partner."""
    n = f.shape[0]
    L = 2 * n - 1

    # Build constraint matrix A where (A @ b)[k] = (f∗b)[k]
    A = np.zeros((L, n), dtype=float)
    for i in range(n):
        A[i:i + n, i] = f

    # Right‑hand side (allow a tiny slack for numerical safety)
    b_ub = np.full(L, M + 1e-12)

    # Objective: maximise sum(b)  →  minimise -sum(b)
    c = -np.ones(n)

    bounds = [(0.0, None) for _ in range(n)]

    # HiGHS respects a `time_limit` option (seconds)
    opts = {"presolve": True, "time_limit": max(0.0, time_limit)}
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method="highs", options=opts)

    if not res.success or res.x is None:
        return None

    b = res.x
    s = b.sum()
    if s <= 0.0:
        return None
    # Scale to the required ℓ¹‑norm
    g = b * (target_sum / s)
    return g


# ----------------------------------------------------------------------
# Optimal mixing factor t for convex combination (1‑t) f + t g
# ----------------------------------------------------------------------
def optimal_mixing_t(f: np.ndarray, g: np.ndarray) -> float:
    """Return t∈[0,1] minimising max((1‑t)f + t g)∗((1‑t)f + t g)."""
    conv_ff = full_convolution(f, f)
    conv_gg = full_convolution(g, g)
    conv_fg = full_convolution(f, g)

    def max_at_t(t: float) -> float:
        # quadratic combination of the three convolutions
        h = (1.0 - t) * (1.0 - t) * conv_ff + t * t * conv_gg + 2.0 * t * (1.0 - t) * conv_fg
        return h.max()

    # scalar bounded minimisation (convex in t)
    res = minimize_scalar(max_at_t, bounds=(0.0, 1.0), method="bounded",
                          options={"xatol": 1e-6, "maxiter": 50})
    return res.x if res.success else 0.0


# ----------------------------------------------------------------------
# Main entry point – respects a 1000 s budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found (as a list of
    floats).
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # safety margin

    # --------------------------------------------------------------
    # Initialise from a known construction if available, otherwise random.
    # --------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        f = np.asarray(prev, dtype=float)
    else:
        n = 1800                     # a reasonable size for the LP
        f = np.random.rand(n)
    target_sum = math.sqrt(2.0 * n)

    # Normalise to the required ℓ¹‑norm
    f = np.maximum(f, 0.0)
    f = f * (target_sum / f.sum())

    best_seq = f.copy()
    best_M = linear_convolution(best_seq).max()
    print(f"[init] n={n}, initial max={best_M:.6f}")

    iter_cnt = 0
    # --------------------------------------------------------------
    # Main alternating LP‑mix loop
    # --------------------------------------------------------------
    while time.time() < deadline - 10.0:          # keep slack for polishing
        # rebuild LP constraints with the current f and its current max
        M = best_M
        remaining = deadline - time.time()
        # give the LP at most half of the remaining time (or 5 s)
        lp_time = min(5.0, max(0.5, remaining * 0.5))

        g = solve_lp_partner(f, M, target_sum, lp_time)
        if g is None:
            print("[LP] failed or infeasible – terminating mix loop")
            break

        # Find the best convex mixing proportion
        t_opt = optimal_mixing_t(f, g)
        new_f = (1.0 - t_opt) * f + t_opt * g
        new_f = np.maximum(new_f, 0.0)
        new_f = new_f * (target_sum / new_f.sum())
        new_M = linear_convolution(new_f).max()

        print(f"[mix {iter_cnt}] t={t_opt:.4f}, max={new_M:.6f}")

        if new_M < best_M - 1e-7:
            best_M = new_M
            best_seq = new_f.copy()
            f = new_f
        else:
            # No improvement – try a tiny random jitter to escape possible stall
            jitter = 1e-4 * target_sum / n
            f = f + jitter * np.random.randn(n)
            f = np.maximum(f, 0.0)
            f = f * (target_sum / f.sum())
        iter_cnt += 1

        # early stop if we have already reached the target bound
        if best_M <= 1.503 + 1e-6:
            break

    # --------------------------------------------------------------
    # Optional polishing phases (exponentiated‑gradient + hill‑climber)
    # --------------------------------------------------------------
    time_left = deadline - time.time()
    if time_left > 5.0:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = exponentiated_gradient_descent(best_seq, target_sum,
                                                  deadline - 2.0)
        cur = linear_convolution(best_seq).max()
        if cur < best_M - 1e-12:
            best_M = cur
            print(f"[EG final] new best max={best_M:.6f}")

    time_left = deadline - time.time()
    if time_left > 5.0:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline - 1.0)
        cur = linear_convolution(best_seq).max()
        if cur < best_M - 1e-12:
            best_M = cur
            print(f"[HC final] new best max={best_M:.6f}")

    # --------------------------------------------------------------
    # Final sanity checks and return
    # --------------------------------------------------------------
    best_seq = np.maximum(best_seq, 0.0)
    best_seq = best_seq * (target_sum / best_seq.sum())
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # equals `final_max`
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={len(best_seq)}")
    try:
        # sanity evaluation (will be the same as `final_max` if no clipping occurs)
        ev = evaluate_sequence(best_seq.tolist())
        print(f"evaluate_sequence returns: {ev:.6f}")
    except Exception as exc:  # pragma: no cover
        print(f"evaluate_sequence raised an exception: {exc}")

    return best_seq.tolist()