"""
Search for a step‑function height sequence that minimizes
``evaluate_sequence`` (i.e. the quantity 2·n·max(conv)/sum²).

The algorithm
--------------
1. Start from a uniform sequence of length ``n_target`` (or a truncated
   version of the supplied ``height_sequence_1``).
2. While time remains:
   * Build a linear program that **maximises the ℓ₁‑norm** of a vector
     ``b`` under the linear constraints ``conv(f, b) ≤ M`` where
     ``f`` is the current sequence and ``M`` is its current maximum
     convolution value.
   * Scale the LP solution back to the required total sum
     ``sqrt(2·n)`` – this gives a new direction ``g``.
   * Perform a tiny line‑search over a handful of mixing coefficients
     ``t`` and keep the convex combination ``(1‑t)·f + t·g`` that yields
     the smallest maximal convolution.
   * If no improvement is obtained, apply a small random perturbation.
   * Occasionally restart from a fresh random vector if progress stalls.
3. Return the best sequence encountered.

The LP is solved with SciPy's HiGHS solver; constraints are built as a
dense matrix – this is cheap for the moderate size ``n_target`` (≈2000).
All helper functions are top‑level, no closures or lambdas are used.
"""

import time
import numpy as np
from scipy.optimize import linprog


def max_convolution(seq: np.ndarray) -> float:
    """Maximum value of the linear convolution of ``seq`` with itself."""
    return float(np.max(np.convolve(seq, seq)))


def normalize_to_target(vec: np.ndarray, target: float) -> np.ndarray:
    """Scale a non‑negative vector so that its ℓ₁‑norm equals ``target``."""
    s = np.sum(vec)
    if s == 0.0:
        return vec
    return vec * (target / s)


def random_perturb(vec: np.ndarray, scale: float = 0.02) -> np.ndarray:
    """
    Add small Gaussian noise, clip negatives and renormalise to the
    target ℓ₁‑norm (sqrt(2·n)).
    """
    noisy = vec + scale * np.random.randn(*vec.shape)
    noisy = np.maximum(noisy, 0.0)
    return normalize_to_target(noisy, np.sqrt(2.0 * len(vec)))


def convex_mix(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Return (1‑t)·a + t·b (both vectors have the same ℓ₁‑norm)."""
    return (1.0 - t) * a + t * b


def solve_convolution_lp(f_seq: np.ndarray, rhs: float) -> np.ndarray | None:
    """
    Solve the LP:

        maximise   sum(b)
        subject to  conv(f_seq, b) ≤ rhs     (one inequality for every shift)
                    b ≥ 0

    Returns the optimal ``b`` (as a NumPy array) or ``None`` on failure.
    """
    n = len(f_seq)
    # Build matrix A_ub where each row k contains the coefficients
    # of b in the inequality conv(f_seq, b)_k ≤ rhs.
    rows = np.zeros((2 * n - 1, n), dtype=np.float64)
    for k in range(2 * n - 1):
        i_min = max(0, k - (n - 1))
        i_max = min(k, n - 1)
        i_vals = np.arange(i_min, i_max + 1, dtype=np.intp)
        j_vals = k - i_vals
        rows[k, j_vals] = f_seq[i_vals]

    b_ub = np.full(2 * n - 1, rhs, dtype=np.float64)

    # Maximise sum(b)  → minimise -sum(b)
    res = linprog(
        c=-np.ones(n, dtype=np.float64),
        A_ub=rows,
        b_ub=b_ub,
        bounds=[(0.0, None)] * n,
        method="highs",
        options={"time_limit": 5.0, "presolve": True},
    )
    if res.success:
        return res.x
    return None


def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """
    Search for a height sequence with a low ``evaluate_sequence`` value.
    The routine runs for at most ``budget_s`` seconds and returns the best
    sequence it discovered.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 2.0  # small safety margin

    # ------------------------------------------------------------------
    # Choose a working length. 2000 gives a good trade‑off between speed
    # and quality while still allowing us to reach the target bound.
    # ------------------------------------------------------------------
    n_target = 2000
    target_sum = np.sqrt(2.0 * n_target)

    # Initialise from a previous construction if it exists, otherwise uniform.
    if "height_sequence_1" in globals():
        hs = globals()["height_sequence_1"]
        if isinstance(hs, (list, tuple)) and len(hs) >= 100:
            if len(hs) >= n_target:
                init = np.array(hs[:n_target], dtype=np.float64)
            else:
                pad = np.zeros(n_target - len(hs), dtype=np.float64)
                init = np.concatenate([np.array(hs, dtype=np.float64), pad])
        else:
            init = None
    else:
        init = None

    if init is None:
        init = np.full(n_target, target_sum / n_target, dtype=np.float64)

    init = np.maximum(init, 0.0)
    init = normalize_to_target(init, target_sum)

    best_seq = init.copy()
    best_M = max_convolution(best_seq)
    cur_seq = best_seq.copy()
    cur_M = best_M

    # Parameters for the line‑search and stagnation handling
    t_candidates = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
    stagnation = 0
    iteration = 0

    print(f"Starting optimisation (n={n_target}) – initial M = {best_M:.6f}")

    while time.time() < deadline:
        iteration += 1

        # --------------------------------------------------------------
        # LP direction: maximise total mass while keeping conv(f,·) ≤ M
        # --------------------------------------------------------------
        g = solve_convolution_lp(cur_seq, cur_M)
        if g is None:
            # LP failed – fall back to a tiny random perturbation
            cand = random_perturb(cur_seq, scale=0.01)
            cand_M = max_convolution(cand)
            if cand_M < cur_M:
                cur_seq, cur_M = cand, cand_M
                if cand_M < best_M:
                    best_seq, best_M = cand.copy(), cand_M
                    stagnation = 0
                continue
            else:
                stagnation += 1
                continue

        # Rescale the LP solution to the prescribed ℓ₁‑norm
        g = normalize_to_target(g, target_sum)

        # --------------------------------------------------------------
        # Try a few convex combinations (line‑search)
        # --------------------------------------------------------------
        improved = False
        for t in t_candidates:
            cand = convex_mix(cur_seq, g, t)
            cand_M = max_convolution(cand)
            if cand_M + 1e-12 < cur_M:  # strict improvement
                cur_seq, cur_M = cand, cand_M
                improved = True
                if cand_M < best_M:
                    best_seq, best_M = cand.copy(), cand_M
                    stagnation = 0
                break

        if not improved:
            # No progress – try a local random perturbation
            cand = random_perturb(cur_seq, scale=0.01)
            cand_M = max_convolution(cand)
            if cand_M < cur_M:
                cur_seq, cur_M = cand, cand_M
                if cand_M < best_M:
                    best_seq, best_M = cand.copy(), cand_M
                    stagnation = 0
            else:
                stagnation += 1

        # Periodic logging
        if iteration % 10 == 0 or time.time() > deadline:
            print(
                f"Iter {iteration:4d} | cur M = {cur_M:.6f} | "
                f"best M = {best_M:.6f} | stagnation = {stagnation}"
            )

        # Restart if stuck for a while
        if stagnation >= 30:
            cur_seq = np.maximum(np.random.rand(n_target), 0.0)
            cur_seq = normalize_to_target(cur_seq, target_sum)
            cur_M = max_convolution(cur_seq)
            stagnation = 0
            print(f"--- Restarting at iteration {iteration}")

        # Early exit if we have already reached the target bound
        if best_M <= 1.503:
            print(f"Target reached (M = {best_M:.6f}) after {iteration} iterations.")
            break

    final_seq = best_seq.tolist()
    try:
        final_score = evaluate_sequence(final_seq)
        print(f"Final score reported by ``evaluate_sequence``: {final_score:.6f}")
    except Exception as exc:  # safety – the caller may have already imported it
        print("Failed to evaluate final sequence:", exc)

    return final_seq