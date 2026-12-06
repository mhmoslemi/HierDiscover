"""
Hybrid optimiser for the step‑function problem.

The goal is to minimise 2·n·max(conv(a,a)) / (sum(a)**2).
When the ℓ₁‑norm of `a` is fixed to √(2 n) the objective reduces to
`max(conv(a,a))`.  The algorithm works on the simplex
{ a ≥ 0 , Σa = √(2 n) } and consists of three complementary parts:

1. **Projected active‑set sub‑gradient descent** – the gradient is the sum of
   the shifts of `a` belonging to all (almost) active convolution constraints.
   After each step we project back onto the simplex.

2. **Occasional linear‑programming boost** – for the current vector `a`
   we solve the LP                maximise Σb  s.t.  a∗b ≤ M,  b ≥ 0,
   where `M` is the current peak of `a∗a`.  The LP tries to add as much ℓ₁‑mass
   as possible without raising the peak.  The LP solution `g` is normalised to
   the target ℓ₁‑norm and mixed with `a` (several mixing coefficients are tried)
   – the best mixed vector is kept.

3. **Random mass‑transfer moves** – a simple exploratory perturbation that
   transfers a fraction of the mass from one index to another while preserving
   the ℓ₁‑norm.

The three moves are chosen probabilistically.  When no improvement is seen
for a while the algorithm restarts from a fresh random point.  After the time
budget is exhausted a short hill‑climbing refinement is performed.

All heavy work (convolution) is performed with an FFT based O(n log n)
implementation.  The LP uses `scipy.optimize.linprog` (method “highs”).  If
SciPy is unavailable the optimiser simply skips the LP step.

The function returns the best sequence found within the allocated time.
"""
import time
import math
import numpy as np

# ----------------------------------------------------------------------
# Optional SciPy imports – the LP step is used only when available.
try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    _SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    _SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """
    Project the vector `v` onto the simplex { x ≥ 0 , Σx = z }.
    Implements the algorithm of Duchi et al. (2008).
    """
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # enforce exact sum (numerical safety)
    w_sum = w.sum()
    if w_sum > 0:
        w *= z / w_sum
    else:  # should not happen except for pathological inputs
        w = np.full_like(w, z / n)
    return w


# ----------------------------------------------------------------------
def _next_pow2(x: int) -> int:
    """Return the smallest power of two ≥ x."""
    return 1 << (x - 1).bit_length()


# ----------------------------------------------------------------------
def _full_convolution_fft(a: np.ndarray) -> np.ndarray:
    """
    Return the linear convolution a∗a (full length) using FFT.
    Length of the result is 2·len(a)‑1.
    """
    n = a.shape[0]
    size = _next_pow2(2 * n - 1)
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> float:
    """Maximum entry of the self‑convolution of `a`."""
    return _full_convolution_fft(a).max()


# ----------------------------------------------------------------------
def _active_gradient(a: np.ndarray, eps_rel: float = 1e-8):
    """
    Compute a sub‑gradient of the current peak of conv(a,a).
    All indices where the convolution is within `eps_rel` relative of the
    maximum are treated as active constraints.
    Returns (grad, max_val, active_indices).
    """
    n = a.shape[0]
    conv = _full_convolution_fft(a)
    M = conv.max()
    # treat entries that are extremely close to the maximum as active
    eps = max(1e-12, M * eps_rel)
    active = np.where(conv >= M - eps)[0]

    grad = np.zeros_like(a)
    for k in active:
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        idx_i = np.arange(lo, hi + 1)
        idx_j = k - idx_i
        grad[idx_i] += 2.0 * a[idx_j]
    return grad, M, active


# ----------------------------------------------------------------------
def _solve_lp_max_sum(a: np.ndarray, M: float):
    """
    Solve   maximise Σb   s.t.   a∗b ≤ M  (all 2n‑1 entries),   b ≥ 0.
    Returns the optimal `b` (may be all zeros if the solver fails).
    """
    if not _SCIPY_AVAILABLE:
        # No LP capability – return the current vector unchanged.
        return a.copy()

    n = a.shape[0]
    # Build the dense constraint matrix A (shape (2n‑1, n)):
    # Row k contains a_{k‑j} for column j whenever the index is valid.
    A = np.zeros((2 * n - 1, n), dtype=np.float64)
    for j in range(n):
        A[j : j + n, j] = a  # a_i contributes to rows j+i

    b_ub = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)      # minimise -sum(b)  →  maximise sum(b)
    bounds = [(0, None)] * n

    # `highs` is fast and robust for moderate sized LPs.
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        # fallback – keep the current vector
        return a.copy()
    return res.x


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function (list of floats) that minimises the
    provided `evaluate_sequence` function.  The search runs for at most
    `budget_s` seconds and returns the best sequence found.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0  # spare a few seconds for cleanup

    # --------------------------------------------------------------
    # Determine the problem size.
    base_seq = globals().get("height_sequence_1", None)
    if base_seq is not None:
        base_seq = np.asarray(base_seq, dtype=float)
        n = base_seq.shape[0]
    else:
        # If no reference sequence is available, pick a moderately large n.
        n = 2500
        base_seq = None

    target_sum = math.sqrt(2.0 * n)  # ℓ₁‑norm that makes the objective = max(conv)

    # --------------------------------------------------------------
    # Initialise a feasible point on the simplex.
    if base_seq is not None and np.random.rand() < 0.5:
        a = base_seq.copy()
        s = a.sum()
        if s == 0:
            a = np.full(n, target_sum / n)
        else:
            a = a * (target_sum / s)
        a = _project_to_simplex(a, target_sum)
    else:
        rand = np.random.rand(n)
        a = _project_to_simplex(rand, target_sum)

    # Track the best solution seen.
    best_seq = a.copy()
    best_score = _max_convolution(best_seq)
    print(f"[INIT] n={n}, initial_score={best_score:.6f}")

    # --------------------------------------------------------------
    # Parameters controlling the search.
    iteration = 0
    no_improve = 0
    step_factor = 0.8          # base factor for step size
    decay = 5e-4               # decay of the step factor
    prob_random = 0.15         # probability of a pure random move
    prob_lp = 0.02             # probability of invoking the LP boost
    restart_limit = 4000       # iterations without improvement before restart
    eps_rel_active = 1e-7      # tolerance for determining the active set
    max_mix_candidates = (0.2, 0.4, 0.6, 0.8, 1.0)  # mixing coefficients for LP step

    # --------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # ---------------------------------------------------------- # 1. LP boost (occasionally)
        if np.random.rand() < prob_lp and _SCIPY_AVAILABLE:
            # Ensure enough time for at least one evaluation after the LP.
            if time.time() + 5.0 < deadline:
                # Current peak M
                cur_M = _max_convolution(a)

                # Solve the LP to get a direction that can increase the ℓ₁‑mass.
                g_raw = _solve_lp_max_sum(a, cur_M)

                # Normalise `g` to the target ℓ₁‑norm.
                g_sum = g_raw.sum()
                if g_sum > 0:
                    g = g_raw * (target_sum / g_sum)
                else:
                    g = a.copy()

                # Try several convex mixtures of a and g and pick the best.
                best_mix = a
                best_mix_score = best_score
                for t in max_mix_candidates:
                    cand = (1.0 - t) * a + t * g
                    cand = _project_to_simplex(cand, target_sum)   # tiny numerical drift
                    cand_score = _max_convolution(cand)
                    if cand_score < best_mix_score:
                        best_mix_score = cand_score
                        best_mix = cand
                a_candidate = best_mix
            else:
                # Not enough time – fall back to a simpler move.
                a_candidate = a.copy()
        # ---------------------------------------------------------- # 2. Random mass‑transfer move
        elif np.random.rand() < prob_random:
            i, j = np.random.choice(n, 2, replace=False)
            # Transfer up to ±15 % of the source entry.
            max_transfer = a[i] * 0.15
            delta = (np.random.rand() * 2 - 1) * max_transfer
            if delta > 0:
                delta = min(delta, a[i])
                a[i] -= delta
                a[j] += delta
            else:
                delta = min(-delta, a[j])
                a[j] -= delta
                a[i] += delta
            a_candidate = a  # mass‑transfer keeps the ℓ₁‑norm exact
        # ---------------------------------------------------------- # 3. Projected active‑set sub‑gradient step
        else:
            grad, cur_M, _ = _active_gradient(a, eps_rel=eps_rel_active)

            # Adaptive step size: larger when the gradient is small, smaller otherwise.
            grad_norm = np.linalg.norm(grad) + 1e-12
            eta = step_factor * cur_M / grad_norm
            a_candidate = a - eta * grad
            a_candidate = _project_to_simplex(a_candidate, target_sum)

        # --------------------------------------------------------------
        # Evaluate the candidate (fast self‑convolution).
        cur_score = _max_convolution(a_candidate)

        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a_candidate.copy()
            a = a_candidate.copy()
            no_improve = 0
            if iteration % 200 == 0:
                print(f"[{iteration:06d}] NEW BEST  score={best_score:.6f}")
        else:
            # Keep the candidate as the new current point (it may still be useful for
            # further moves) but do not update the best.
            a = a_candidate.copy()
            no_improve += 1

        # --------------------------------------------------------------
        # Restart if stuck for a long time.
        if no_improve >= restart_limit:
            a = _project_to_simplex(np.random.rand(n), target_sum)
            no_improve = 0
            step_factor = 0.8
            print(f"[{iteration:06d}] RESTART (no improvement)")

        # Occasionally shrink the step factor to fine‑tune later.
        if iteration % 5000 == 0:
            step_factor *= 0.85
            print(f"[{iteration:06d}] step_factor -> {step_factor:.4f}")

        # Light progress output.
        if iteration % 2000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s, best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final local refinement – cheap hill climbing with very small transfers.
    a = best_seq.copy()
    refine_iters = 3000
    for _ in range(refine_iters):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01  # move 1 % of the source entry
        if eps == 0:
            continue
        cand = a.copy()
        cand[i] -= eps
        cand[j] += eps
        # No projection needed – ℓ₁‑norm is unchanged and all entries stay ≥0
        cand_score = _max_convolution(cand)
        if cand_score < best_score - 1e-12:
            best_score = cand_score
            best_seq = cand.copy()
            a = cand.copy()

    total_time = time.time() - start_time
    print(f"[DONE] time={total_time:.1f}s, iterations={iteration}, best_score={best_score:.6f}")

    # Return a plain Python list, as required by the external harness.
    return best_seq.tolist()