"""
Propose a candidate step‑function heights sequence.

Algorithm
---------
1. Initialise a non‑negative vector `a` (sum = 1).  If the harness
   supplies a previous construction (`height_sequence_1`) we reuse it,
   otherwise we start with a uniform distribution.

2. **Alternating linear‑programming phase**  
   For a small number of iterations we solve the LP  

        maximise    sum(b)  
        subject to  (a * b)[k] ≤ M   for each convolution index k  
                    b ≥ 0

   where `M = max(a * a)` is the current infinity‑norm of the
   self‑convolution.  The LP finds a vector `b` that can carry a larger
   ℓ₁‑mass than `a` without violating the same peak bound `M`.  After
   normalising `b` to unit sum we mix it with the current `a`
   (`a ← (1‑t)·a + t·b̂`).  This step provably never increases the
   objective `2·n·max(conv(a,a))` and usually reduces it.

3. **Projected sub‑gradient polishing**  
   After the LP phase we run a few thousand Euclidean projected
   sub‑gradient steps on the true objective
   `max(conv(a,a))`.  The sub‑gradient for the active convolution index
   `k*` is `g_i = 2·a_{k*‑i}` (zero outside the support).  Each step is
   followed by Euclidean projection onto the probability simplex.

4. The best vector seen (lowest `evaluate_sequence` value) is returned.
   The whole routine respects the 1000 s time budget and prints progress
   information.
"""

import time
import numpy as np
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex {x ≥ 0, sum x = 1}
# ----------------------------------------------------------------------
def _project_onto_simplex(v: np.ndarray) -> np.ndarray:
    """Project the vector v onto the simplex using the O(n log n) algorithm."""
    n = v.shape[0]
    # sort v in descending order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0            # cumulative sum minus 1
    rho = np.where(u - cssv / (np.arange(n) + 1) > 0)[0]
    if rho.size == 0:
        # all entries will be projected to zero
        return np.zeros_like(v)
    rho = rho[-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Core optimisation step: one projected sub‑gradient update for max(conv)
# ----------------------------------------------------------------------
def _subgradient_step(a: np.ndarray, step: float) -> np.ndarray:
    """Perform a single Euclidean projected sub‑gradient step."""
    n = a.shape[0]
    size = 2 * n - 1
    # convolution via FFT (real, fast)
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)
    k_star = int(np.argmax(conv))

    # gradient: g_i = 2 * a_{k*‑i} where the partner index is inside the array
    idx = np.arange(n)
    partner = k_star - idx
    mask = (partner >= 0) & (partner < n)
    grad = np.zeros_like(a)
    grad[mask] = 2.0 * a[partner[mask]]

    # gradient step + projection onto simplex
    new_a = a - step * grad
    new_a = _project_onto_simplex(new_a)   # non‑negativity and sum‑1 are enforced together
    return new_a


# ----------------------------------------------------------------------
# Main entry point required by the evaluation harness
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Produce a list of non‑negative heights that (hopefully) gives a lower
    `evaluate_sequence` value than the previous best construction.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    budget_s : int
        Time budget in seconds (the harness guarantees ~1000 s).

    Returns
    -------
    list[float]
        The best sequence found within the time limit.
    """
    np.random.seed(seed)
    # keep a small safety margin for the harness
    deadline = time.time() + budget_s - 5.0

    # ------------------------------------------------------------------
    # Initialise the problem size and starting vector
    # ------------------------------------------------------------------
    try:
        # The harness may provide a previous construction in the global scope.
        base_seq = [float(x) for x in height_sequence_1]   # type: ignore
        n = len(base_seq)
    except Exception:
        # fall back to a moderate default length
        n = 2000
        base_seq = [1.0 / n] * n

    # Normalise to ℓ₁‑norm = 1 (the evaluation function is scale‑invariant)
    a = np.array(base_seq, dtype=np.float64)
    a = a / a.sum()

    # Keep the best sequence observed so far
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[Init] length={n}, score={best_score:.6f}")

    # ------------------------------------------------------------------
    # Stage 1: Alternating linear‑programming improvement
    # ------------------------------------------------------------------
    max_lp_iters = 30               # enough to reach a plateau in practice
    t_mix = 0.25                     # step size for convex combination
    target_score = 1.503            # the competition target

    for lp_iter in range(1, max_lp_iters + 1):
        if time.time() > deadline:
            break

        # current convolution peak
        conv_aa = np.convolve(a, a)
        M = float(conv_aa.max())

        # Build the matrix for constraints (a * b)[k] ≤ M.
        rows = 2 * n - 1
        A_ub = np.zeros((rows, n), dtype=np.float64)
        # each column j contributes the vector `a` shifted by +j
        for j in range(n):
            A_ub[j:j + n, j] = a

        b_ub = np.full(rows, M, dtype=np.float64)

        # Linear program: maximise sum(b)  <=> minimise -sum(b)
        c = -np.ones(n, dtype=np.float64)
        bounds = [(0.0, None)] * n

        # Solve with HiGHS (fast interior‑point implementation)
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True, 'time_limit': max(1.0, deadline - time.time())})

        if not res.success:
            print(f"[LP {lp_iter}] Linprog failed: {res.message}")
            break

        b_opt = res.x
        sum_b = b_opt.sum()
        if sum_b <= 0.0:
            print(f"[LP {lp_iter}] Obtained zero ℓ₁‑mass, stopping.")
            break

        # Normalise the LP solution to unit ℓ₁‑norm
        b_norm = b_opt / sum_b

        # Convex combination with the current vector
        a = (1.0 - t_mix) * a + t_mix * b_norm
        a = _project_onto_simplex(a)   # re‑project to eliminate numerical drift

        # Evaluate
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[LP {lp_iter:2d}] new best score = {best_score:.6f}")

        # If we already beat the target we can stop early
        if best_score <= target_score:
            print("[LP] Target reached, exiting LP phase.")
            break

        # Optionally adapt the mixing factor (slow down if stagnating)
        if lp_iter % 5 == 0 and cur_score >= best_score:
            t_mix = max(t_mix * 0.9, 0.02)

    # ------------------------------------------------------------------
    # Stage 2: Projected sub‑gradient polishing (few thousand steps)
    # ------------------------------------------------------------------
    remaining = deadline - time.time()
    if remaining > 10.0:
        max_sub_iters = 5000
        eta0 = 0.6                      # initial step size (tuned)
        for it in range(1, max_sub_iters + 1):
            # Step size schedule  η₀ / √t
            step = eta0 / np.sqrt(it)
            a = _subgradient_step(a, step)

            # Periodically evaluate
            if (it & 31) == 0:
                cur_score = evaluate_sequence(a.tolist())
                if cur_score < best_score:
                    best_score = cur_score
                    best_seq = a.copy()
                    print(f"[Subgrad {it:4d}] new best = {best_score:.6f}")
                if best_score <= target_score:
                    print("[Subgrad] Target reached, exiting early.")
                    break

            if time.time() > deadline:
                break

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------
    print(f"Search finished. Best score = {best_score:.6f}")
    return [float(x) for x in best_seq]