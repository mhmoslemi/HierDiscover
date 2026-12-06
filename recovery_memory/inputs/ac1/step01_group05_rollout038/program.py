"""
Search for a non‑negative step‑function sequence that minimises the given
evaluation function.

The algorithm works in two stages:

1. **LP improvement** – For a current vector `a` (with fixed sum
   √(2 n)), we solve a linear program that finds a vector `g` with the
   largest possible ℓ₁‑norm while keeping the convolution `a*g`
   bounded by the current peak `M = max(a*a)`.  After rescaling `g` to the
   same total mass we mix it with `a`.  This convex‑LP step quickly
   reduces the peak of the autocorrelation.

2. **Sub‑gradient refinement** – Using a multi‑peak sub‑gradient method
   with simple momentum we further lower the maximal convolution entry.
   The gradient is the sum of the sub‑gradients of all (almost) active
   constraints, which gives a smoother descent direction than using a
   single peak.

The search runs many independent restarts within the supplied time budget,
keeps the best sequence seen, and returns it at the end.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz


def _project_onto_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Euclidean projection of `v` onto the simplex {x ≥ 0, sum(x) = z}."""
    if z < 0:
        raise ValueError("z must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # sorted in decreasing order
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.maximum(v, 0.0)
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    return w


def _lp_improvement_step(a: np.ndarray, total_sum: float, M: float) -> np.ndarray:
    """
    One convex‑LP improvement step.

    Solve   maximise  Σ g_j
    s.t.    a * g ≤ M   (convolution bound)
            g ≥ 0
    Then rescale `g` to the prescribed total mass and mix it with `a`.
    """
    n = a.shape[0]

    # Build the convolution matrix of `a` (size (2n‑1) × n).
    col = np.concatenate([a, np.zeros(n - 1, dtype=np.float64)])
    row = np.concatenate(([a[0]], np.zeros(n - 1, dtype=np.float64)))
    A = toeplitz(col, row)                     # dense matrix

    # Linear program: maximise Σ g ⇒ minimise -Σ g
    c = -np.ones(n, dtype=np.float64)
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)
    bounds = [(0.0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        # If the LP fails we fall back to the current vector.
        return a

    g0 = res.x
    sum_g0 = np.sum(g0)
    if sum_g0 <= 0.0:
        return a

    # Rescale `g` to the required total mass.
    g = g0 * (total_sum / sum_g0)

    # Convex combination – the mixing factor `t` can be tuned.
    t = 0.2
    a_next = (1.0 - t) * a + t * g

    # Project onto the simplex to wipe out numerical drift.
    a_next = np.maximum(a_next, 0.0)
    a_next = a_next * (total_sum / np.sum(a_next))
    return a_next


def _subgradient_refine(a: np.ndarray, total_sum: float, max_iters: int,
                        deadline: float, best_score: float, best_seq: list,
                        n: int):
    """
    Refine `a` by a multi‑peak sub‑gradient descent with momentum.
    Returns the possibly improved vector together with updated best score
    and best sequence.
    """
    v = np.zeros_like(a)  # momentum buffer
    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = np.convolve(a, a)
        max_val = np.max(conv)

        # Active set: entries within 0.1 % of the current maximum.
        tol = 1e-3
        active = np.where(conv >= max_val * (1.0 - tol))[0]

        # Accumulate sub‑gradients from all active indices.
        g = np.zeros_like(a)
        for k in active:
            lo = max(0, k - (n - 1))
            hi = min(n - 1, k)
            idx = np.arange(lo, hi + 1, dtype=int)
            g[idx] += 2.0 * a[k - idx]

        # Momentum and a diminishing step size.
        mu = 0.9
        eta = 0.3 / np.sqrt(it)
        v = mu * v + eta * g
        a_new = a - v
        a = _project_onto_simplex(a_new, z=total_sum)

        # Periodic evaluation.
        if it % 200 == 0 or it == max_iters:
            cur_score = float(2.0 * n *
                              np.max(np.convolve(a, a)) /
                              (total_sum * total_sum))
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.tolist()
                print(f"[{time.time():.2f}] new best after sub‑grad {best_score:.6f} "
                      f"(n={n}, it={it})")
                if best_score < 1.503:
                    # target reached – keep searching for possible further gains
                    pass
    return a, best_score, best_seq


def propose_candidate(seed: int = 0, budget_s: int = 1000):
    """
    Main entry point for the grader.

    Runs many restarts of the LP + sub‑gradient scheme within the time
    budget and returns the best height sequence found.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 1.0   # safety margin

    best_seq = None
    best_score = float("inf")
    restart_counter = 0

    # --------------------------------------------------------------------- #
    # Restart loop – each iteration gets its own random problem size.
    # --------------------------------------------------------------------- #
    while time.time() < deadline:
        restart_counter += 1
        n = np.random.randint(1300, 1800)               # moderate dimension
        total_sum = np.sqrt(2.0 * n)                     # fixes the scaling

        # Initialise `a`.  If we already have a best of the same length,
        # reuse it as a warm‑start.
        if best_seq is not None and len(best_seq) == n:
            a = np.array(best_seq, dtype=np.float64)
            a = np.maximum(a, 0.0)
            a = a * (total_sum / np.sum(a))
        else:
            a = np.random.rand(n)
            a = a / np.sum(a) * total_sum

        # -------------------- LP improvement phase ----------------------- #
        max_outer = 12
        for outer in range(max_outer):
            if time.time() >= deadline:
                break

            conv = np.convolve(a, a)
            M = np.max(conv)

            # Current objective value (identical to the peak because of the
            # normalisation `sum = sqrt(2 n)`).
            cur_score = float(2.0 * n * M / (total_sum * total_sum))
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.tolist()
                print(f"[{time.time():.2f}] new best LP phase {best_score:.6f} "
                      f"(n={n}, outer={outer}, restart={restart_counter})")
                if best_score < 1.45:                # early exit if already excellent
                    print("Excellent bound reached – returning early.")
                    return best_seq

            # Perform one LP update.
            a = _lp_improvement_step(a, total_sum, M)

            # Small jitter every few outer steps to avoid tiny cycles.
            if outer % 4 == 0:
                a += np.random.randn(n) * 0.002
                a = np.maximum(a, 0.0)
                a = a * (total_sum / np.sum(a))

        # ------------------- Sub‑gradient refinement -------------------- #
        a, best_score, best_seq = _subgradient_refine(
            a, total_sum, max_iters=3000,
            deadline=deadline, best_score=best_score,
            best_seq=best_seq, n=n
        )

    # --------------------------------------------------------------------- #
    # Fallback – uniform distribution (should never be needed).
    # --------------------------------------------------------------------- #
    if best_seq is None:
        n = 1500
        total_sum = np.sqrt(2.0 * n)
        uniform_val = total_sum / n
        best_seq = [uniform_val] * n
        best_score = float(evaluate_sequence(best_seq))
        print("Fallback uniform sequence used; score =", best_score)

    print("Search finished – best score achieved:", best_score)
    return best_seq