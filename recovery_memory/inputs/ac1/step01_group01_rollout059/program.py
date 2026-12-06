"""
Hybrid optimisation for the non‑negative step‑function problem.

1. Gradient‑descent on the L∞‑norm of the self‑convolution.
   The convolution and its maximal entry are obtained by an FFT
   (O(n log n)).  The sub‑gradient of the peak is computed from the
   active indices and a projected gradient step keeps the vector on
   the simplex {x≥0, Σx = √(2 n)}.

2. After a quick descent phase we apply a few Frank‑Wolfe / LP
   refinements:  for the current sequence f we solve

        maximise   Σ g_j
        subject to  (f * g)_k ≤ M   (for all k)
                    g_j ≥ 0

   where M = max(f*f).  The linear constraints are built as a
   Toeplitz matrix (sparse).  The optimal g is scaled back to the
   required ℓ₁‑norm and, if it reduces the peak, replaces the current
   sequence.  A handful of such LP steps dramatically lowers the
   objective.

3. A final cheap hill‑climbing pass with tiny random mass transfers
   cleans up any remaining noise.

The whole routine respects a 1000 s wall‑time budget and returns the
best sequence found as a plain Python list.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x≥0, sum(x)=z}."""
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
    # Numerical safety: enforce exact sum
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> float:
    """Return max_{k} (a * a)_k using an FFT (fast for n≈2000)."""
    n = a.shape[0]
    # length of the FFT – next power of two ≥ 2n‑1
    N = 1 << ((2 * n - 1).bit_length())
    A = np.fft.rfft(a, n=N)
    conv = np.fft.irfft(A * A, n=N)[: 2 * n - 1]
    conv = np.maximum(conv, 0.0)          # eliminate tiny negatives
    return float(conv.max())


# ----------------------------------------------------------------------
def _full_convolution(a: np.ndarray) -> np.ndarray:
    """Full linear convolution a*a (length 2n‑1) using an FFT."""
    n = a.shape[0]
    N = 1 << ((2 * n - 1).bit_length())
    A = np.fft.rfft(a, n=N)
    conv = np.fft.irfft(A * A, n=N)[: 2 * n - 1]
    return np.maximum(conv, 0.0)


# ----------------------------------------------------------------------
def _build_constraint_matrix(f: np.ndarray):
    """Build the sparse matrix A such that (A @ g)_k = (f * g)_k."""
    try:
        from scipy.sparse import diags
    except Exception as exc:          # pragma: no cover – SciPy absent
        raise RuntimeError("SciPy is required for the LP refinement") from exc

    n = f.shape[0]
    # each diagonal k (0 ≤ k < n) contains the vector f
    data = [f] * n                # reuse the same array – diags copies it
    offsets = np.arange(n)
    A = diags(data, offsets, shape=(2 * n - 1, n), format="csc")
    return A


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """Search for a non‑negative step‑function minimising evaluate_sequence."""
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # safety margin for cleanup

    # ------------------------------------------------------------------
    # problem size ------------------------------------------------------
    if "height_sequence_1" in globals():
        n = len(height_sequence_1)
    else:
        n = 2000                # reasonable default

    sqrt2n = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # initialise with a uniform distribution (already ℓ₁‑normalised)
    a = np.full(n, sqrt2n / n, dtype=float)
    a = _project_to_simplex(a, sqrt2n)

    best_seq = a.copy()
    best_score = _max_convolution(best_seq)
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # ----------- gradient‑descent phase --------------------------------
    step_factor = 0.9          # initial step‑size multiplier
    decay = 5e-4               # decay of step size
    it = 0
    no_improve = 0
    max_iters = 300_000        # safety upper bound – will stop earlier by time

    while time.time() < deadline - 30.0 and it < max_iters:
        it += 1

        # full convolution and the current maximal entry
        conv = _full_convolution(a)
        M = float(conv.max())

        # active set (indices where the peak is attained)
        active = np.where(conv >= M - 1e-12)[0]

        # sub‑gradient of the max‑convolution (2·shifted a summed over all active indices)
        grad = np.zeros_like(a)
        for idx in active:
            lo = max(0, idx - (n - 1))
            hi = min(idx, n - 1)
            positions = np.arange(lo, hi + 1, dtype=int)
            grad[positions] += 2.0 * a[idx - positions]

        # projected gradient step
        eta = step_factor / (1.0 + it * decay)
        cand = a - eta * grad
        a = _project_to_simplex(cand, sqrt2n)

        # occasional random mass‑transfer for better exploration
        if np.random.rand() < 0.07:
            i, j = np.random.choice(n, 2, replace=False)
            # move up to 5 % of the source entry
            move = a[i] * np.random.rand() * 0.05
            a[i] -= move
            a[j] += move

        cur_score = _max_convolution(a)
        if cur_score < best_score - 1e-9:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if it % 1000 == 0:
                print(f"[{it:06d}] NEW BEST (grad) score={best_score:.6f}")
        else:
            no_improve += 1

        # simple restart mechanism
        if no_improve >= 8_000:
            a = _project_to_simplex(np.random.rand(n), sqrt2n)
            no_improve = 0
            print(f"[{it:06d}] RESTART (stagnation)")

        # slowly shrink the step factor
        if it % 5_000 == 0:
            step_factor *= 0.85
            print(f"[{it:06d}] step_factor → {step_factor:.4f}")

    # ------------------------------------------------------------------
    # ----------- linear‑programming refinement (if SciPy is present) ---
    try:
        from scipy.optimize import linprog
        have_lp = True
    except Exception:  # pragma: no cover
        have_lp = False

    if have_lp and time.time() < deadline - 5.0:
        a = best_seq.copy()
        lp_iter = 0
        while time.time() < deadline - 5.0:
            lp_iter += 1
            M = _max_convolution(a)

            # Build constraint matrix A (sparse Toeplitz)
            A = _build_constraint_matrix(a)

            # Linear program: maximise Σ g_j  <=> minimise –Σ g_j
            c = -np.ones(n, dtype=float)
            bounds = [(0, None)] * n
            b_ub = np.full(2 * n - 1, M, dtype=float)

            res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                          method="highs", options={"presolve": True})
            if not res.success:
                print(f"[LP] linprog failed: {res.message}")
                break

            g = res.x
            sum_g = g.sum()
            if sum_g == 0:
                break

            # Scale g to satisfy the ℓ₁‑norm required by the problem
            scale = sqrt2n / sum_g
            g_scaled = g * scale

            new_score = _max_convolution(g_scaled)

            if new_score < best_score - 1e-7:
                best_score = new_score
                best_seq = g_scaled.copy()
                print(f"[LP {lp_iter}] improvement → {best_score:.6f}")

            # Stop when the LP does not bring any improvement
            if new_score >= M - 1e-8:
                break

            a = g_scaled  # continue from the improved point

    # ------------------------------------------------------------------
    # ----------- final tiny‑mass hill climbing -------------------------
    a = best_seq.copy()
    refine_iters = 2_000
    for _ in range(refine_iters):
        if time.time() > deadline:
            break
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.02                     # transfer 2 % of source entry
        if eps == 0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps
        cand_score = _max_convolution(a_candidate)
        if cand_score < best_score - 1e-12:
            a = a_candidate
            best_seq = a_candidate.copy()
            best_score = cand_score

    total = time.time() - start_time
    print(f"[DONE] time={total:.1f}s, best_score={best_score:.6f}")

    return best_seq.tolist()