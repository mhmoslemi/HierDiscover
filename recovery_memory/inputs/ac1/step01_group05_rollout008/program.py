"""
Propose a candidate sequence of non‑negative heights that (hopefully) beats the
previous best bound (≈1.564).  The algorithm alternates two complementary
phases:

1. **LP boost** – given the current vector `f`, solve a linear program that
   maximises the total mass `sum(g)` under the constraint
   `(f * g)(x) ≤ M`, where `M` is the current peak of the self‑convolution
   `f*f`.  The solution `g` is scaled back to the simplex and mixed into `f`
   with a diminishing step size.  This is the “active‑set” idea described in
   the reference paper and gives a rapid reduction of the maximal convolution.

2. **Projected sub‑gradient refinement** – start from the boosted vector and
   run a classic sub‑gradient descent on the peak entry of the self‑convolution.
   Convolution is performed with an FFT for speed, and after every gradient step
   the vector is projected back onto the probability simplex (non‑negative,
   sum = 1).

Multiple random restarts with different lengths (800‑1500) are performed until
the 1000 s time budget expires.  The best sequence seen (as a plain Python
list) is returned.  The score is computed internally as
`2·n·max(conv(f,f))`, which matches `evaluate_sequence` when the vector is
normalised to sum = 1.
"""

import time
import numpy as np
import scipy.linalg
import scipy.optimize

# --------------------------------------------------------------------------- #
# Helper functions (all top‑level, no closures)
# --------------------------------------------------------------------------- #

def _project_onto_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x≥0, sum(x)=z}."""
    n = v.shape[0]
    if z < 0:
        raise ValueError("z must be non‑negative")
    # sort v in decreasing order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # all entries become zero
        return np.maximum(v, 0.0)
    rho = ind[cond][-1]                 # 1‑based index of the last positive entry
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    return w


def _conv_self_fft(a: np.ndarray) -> np.ndarray:
    """
    Full convolution a*a using a real FFT.
    Returns a vector of length 2·len(a)‑1.
    """
    n = a.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fa = np.fft.rfft(a, n=m)
    conv = np.fft.irfft(fa * fa, n=m)
    return conv[: 2 * n - 1]


def _score_from_seq(a: np.ndarray) -> float:
    """
    Fast evaluation of the given sequence (assumed to have positive total mass).
    Returns the exact value that `evaluate_sequence` would give.
    """
    s = np.sum(a)
    if s < 1e-12:
        return float("inf")
    # normalise to sum = 1 – the score is homogeneous, so this is safe
    a_norm = a / s
    conv = _conv_self_fft(a_norm)
    max_b = conv.max()
    n = a.shape[0]
    return float(2.0 * n * max_b)      # because denominator (sum)^2 cancels out


def _solve_lp_max_sum(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   max sum(g)   s.t.   conv(f, g) ≤ M,   g ≥ 0.
    Returns the optimal g (same length as f) or None on failure.
    """
    n = f.shape[0]
    # Toeplitz matrix that implements conv(f, g) = A @ g
    col = np.concatenate([f, np.zeros(n - 1, dtype=f.dtype)])
    row = np.concatenate([np.array([f[0]], dtype=f.dtype), np.zeros(n - 1, dtype=f.dtype)])
    A = scipy.linalg.toeplitz(col, row)        # shape (2n‑1) × n

    ub = np.full(2 * n - 1, M, dtype=np.float64)   # A @ g ≤ M
    c = -np.ones(n, dtype=np.float64)              # maximise sum(g) → minimise -sum(g)
    bounds = [(0.0, None)] * n

    # Use the HiGHS interior‑point solver (fast for dense medium‑size LPs)
    res = scipy.optimize.linprog(c, A_ub=A, b_ub=ub, bounds=bounds,
                                 method='highs', options={'presolve': True})
    if not res.success:
        return None
    return res.x


def _refine_subgradient(a: np.ndarray,
                        max_iters: int,
                        deadline: float) -> np.ndarray:
    """
    Projected sub‑gradient descent on the peak entry of a*a.
    The vector is kept on the simplex (non‑negative, sum = 1).
    """
    n = a.shape[0]
    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        # 1) compute full self‑convolution (FFT) and locate the peak index
        conv = _conv_self_fft(a)
        k = int(np.argmax(conv))

        # 2) sub‑gradient of the quadratic form at the peak
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        idx = np.arange(lo, hi + 1)
        g = np.zeros_like(a)
        g[idx] = 2.0 * a[k - idx]                     # ∂(a*a)[k]/∂a_i

        # 3) take a step and project back onto the simplex
        eta = 0.5 / np.sqrt(it)                       # simple diminishing step size
        a_new = a - eta * g
        a = _project_onto_simplex(a_new, z=1.0)

        # 4) occasional tiny jitter to avoid tiny plateaux
        if it % 500 == 0:
            a += np.random.randn(n) * 0.001
            a = np.maximum(a, 0.0)
            a = _project_onto_simplex(a, z=1.0)

    return a


# --------------------------------------------------------------------------- #
# Main entry point required by the grader
# --------------------------------------------------------------------------- #

def propose_candidate(seed: int = 0, budget_s: int = 1000):
    """
    Search for a low‑peak autocorrelation sequence.
    Multiple random restarts are performed until the time budget expires.
    Each restart consists of a few LP‑boost steps followed by a sub‑gradient
    refinement.  The best sequence encountered is returned as a plain list.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 1.0   # keep a 1 s safety margin

    best_score = float("inf")
    best_seq = None
    total_restarts = 0
    total_lp_solves = 0
    total_sub_iters = 0

    while time.time() < deadline:
        # ------------ choose problem size and random start ---------------- #
        n = np.random.randint(800, 1500)          # dense LPs are still cheap here
        a = np.random.rand(n)
        a = _project_onto_simplex(a, z=1.0)        # ensure sum = 1

        # ------------ LP boosting phase --------------------------------- #
        lp_steps = np.random.randint(5, 12)        # a handful of LP updates per restart
        for lp_it in range(lp_steps):
            if time.time() >= deadline:
                break

            # current peak of the self‑convolution
            conv_self = _conv_self_fft(a)
            M = conv_self.max()

            # solve the linear programme
            g = _solve_lp_max_sum(a, M)
            total_lp_solves += 1
            if g is None:
                # if the solver failed, abort the current restart
                break

            # rescale g to keep the total mass equal to 1 (simplex)
            sum_g = np.sum(g)
            if sum_g == 0:
                continue
            g = g / sum_g

            # convex combination with a diminishing mixing parameter
            tau = 0.4 / (1.0 + lp_it)               # start ~0.4, then shrink
            a = (1.0 - tau) * a + tau * g
            a = _project_onto_simplex(a, z=1.0)

        # ------------ sub‑gradient refinement --------------------------- #
        max_refine_iters = 2000
        a = _refine_subgradient(a, max_refine_iters, deadline)
        total_sub_iters += max_refine_iters

        # ------------ evaluate candidate -------------------------------- #
        curr_score = _score_from_seq(a)
        if np.isnan(curr_score) or np.isinf(curr_score):
            curr_score = float("inf")

        if curr_score < best_score:
            best_score = curr_score
            best_seq = a.tolist()
            print(f"[restart {total_restarts}] new best = {best_score:.6f} (n={n})")

        total_restarts += 1

    # ------------ fallback (should never be needed) -------------------- #
    if best_seq is None:
        n = 1000
        uniform = np.sqrt(2.0 * n) / n
        best_seq = [float(uniform)] * n
        best_score = evaluate_sequence(best_seq)
        print("Fallback used; score =", best_score)

    print(f"Search finished – best score {best_score:.6f} after "
          f"{total_restarts} restarts (LP solves: {total_lp_solves}, "
          f"sub‑gradient iters: {total_sub_iters})")
    return best_seq