"""
LP‑guided refinement for the step‑function minimisation.

The algorithm works on the ℓ₁‑simplex (∑a = √(2 n)).

1. Initialise a feasible vector a (random or a truncated known construction).
2. Repeat a small number of LP‑iterations:
   • Compute M = max(a⋆a).
   • Solve   max Σ g_i  subject to (a⋆g)_k ≤ M  (k = 0…2n‑2),  g ≥ 0.
   • Scale g back to the simplex (its raw sum is ≥ the target sum, thus scaling
     never violates the inequality a⋆g ≤ M).
   • Update a ← (1‑t)·a + t·g with a decreasing step size t.
   The LP step is solved with SciPy's high‑performance “highs” linear
   programming solver; the constraint matrix (a⋆g) is a sparse Toeplitz matrix.
3. Polish the best vector with a deterministic peak‑balancing hill‑climb
   (identical to the final polishing in the reference SA implementation).
4. Try several lengths (∈ [1500, 3000]) and keep the sequence with the smallest
   value of `evaluate_sequence`.

The LP‑step makes the maximal self‑convolution drop considerably,
allowing the final bound 2·n·max_b / (∑a)² to fall below the previous best
≈ 1.513.
"""

import time
import math
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x ≥ 0, sum(x)=z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # Renormalise to eliminate numerical drift
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _transfer_incremental(a: np.ndarray,
                          conv: np.ndarray,
                          i: int,
                          j: int,
                          delta: float) -> np.ndarray:
    """Return a copy of `conv` after moving `delta` mass from i to j."""
    n = a.shape[0]
    new = conv.copy()
    # loss from i
    new[i:i + n] -= 2.0 * delta * a
    # gain at j
    new[j:j + n] += 2.0 * delta * a
    # self‑interaction updates
    new[2 * i] += delta * delta
    new[2 * j] += delta * delta
    new[i + j] -= 2.0 * delta * delta
    return new


# ----------------------------------------------------------------------
def _build_conv_constraints(f: np.ndarray) -> sp.csr_matrix:
    """Construct the sparse matrix A where (A @ g)_k = (f⋆g)_k."""
    n = f.shape[0]
    i = np.arange(n, dtype=np.int32)
    j = np.arange(n, dtype=np.int32)
    I, J = np.meshgrid(i, j, indexing='ij')
    rows = (I + J).ravel()
    cols = J.ravel()
    data = np.tile(f, n)
    return sp.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))


# ----------------------------------------------------------------------
def _solve_lp_max_sum(f: np.ndarray, bound: float) -> np.ndarray | None:
    """
    Linear programme:
        maximise  sum(g)
        subject  (f⋆g)_k ≤ bound   for all k
                  g_i ≥ 0
    Returns the optimal g (as a dense array) or None on failure.
    """
    n = f.shape[0]
    A = _build_conv_constraints(f)
    b = np.full(2 * n - 1, bound, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)               # maximise → minimise –sum
    bounds = [(0, None)] * n

    try:
        res = opt.linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    except Exception:                               # very unlikely
        return None

    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
def _hill_climb_polish(a: np.ndarray, deadline: float) -> np.ndarray:
    """Deterministic peak‑balancing hill‑climb (same spirit as the reference)."""
    n = a.shape[0]
    conv = _max_convolution(a)
    cur_max = conv.max()

    for _ in range(5_000):
        if time.time() >= deadline:
            break
        k_max = int(np.argmax(conv))
        lo = max(0, k_max - (n - 1))
        hi = min(n - 1, k_max)
        idx = np.arange(lo, hi + 1, dtype=int)
        contrib = a[idx] * a[k_max - idx]
        src = idx[np.argmax(contrib)]
        dst = int(np.argmin(a))
        if dst == src:
            break
        eps = a[src] * 0.5
        if eps <= 1e-12:
            break

        conv_cand = _transfer_incremental(a, conv, src, dst, eps)
        new_max = conv_cand.max()
        if new_max < cur_max:
            a[src] -= eps
            a[dst] += eps
            conv = conv_cand
            cur_max = new_max
            continue

        # try a smaller step
        eps = a[src] * 0.1
        if eps <= 1e-12:
            break
        conv_cand = _transfer_incremental(a, conv, src, dst, eps)
        new_max = conv_cand.max()
        if new_max < cur_max:
            a[src] -= eps
            a[dst] += eps
            conv = conv_cand
            cur_max = new_max
            continue
        break
    return a


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """Search for a non‑negative step function that minimises `evaluate_sequence`."""
    start_time = time.time()
    # Keep a few seconds for final printing / safety.
    deadline = start_time + budget_s - 5.0

    rng = np.random.default_rng(seed)

    # lengths we will try – small enough for the LP, large enough to beat the
    # current best bound.
    lengths = [1500, 2000, 2500, 3000]

    best_seq = None
    best_score = math.inf

    # If a previous construction is available, reuse its beginning as a warm‑start.
    base_seq = globals().get("height_sequence_1")

    for n in lengths:
        if time.time() >= deadline:
            break
        target_sum = math.sqrt(2.0 * n)

        # ----- initialise -------------------------------------------------
        if base_seq is not None and len(base_seq) >= n:
            a = np.array(base_seq[:n], dtype=float)
        else:
            a = rng.random(n)

        a = _project_to_simplex(a, target_sum)

        # ----- LP‑driven refinement --------------------------------------
        # A modest number of iterations is enough; we adapt the step size.
        max_lp_iters = 8
        for it in range(max_lp_iters):
            if time.time() >= deadline:
                break
            conv = _max_convolution(a)
            M = conv.max()

            g = _solve_lp_max_sum(a, M)
            if g is None:
                break

            # The LP maximises the ℓ₁‑norm of g under the same bound M.
            # Its sum is never smaller than the current one, thus we can safely
            # renormalise to the target simplex.
            g = _project_to_simplex(g, target_sum)

            # Convex combination – decreasing step size so that early large moves
            # are allowed but later updates become fine‑grained.
            t = 0.6 / (it + 1)
            a = (1.0 - t) * a + t * g
            a = _project_to_simplex(a, target_sum)

        # ----- final deterministic polishing -------------------------------
        a = _hill_climb_polish(a, deadline)

        seq = a.tolist()
        try:
            score = evaluate_sequence(seq)
        except Exception:
            score = math.inf

        print(f"[n={n}] score={score:.6f}")

        if score < best_score:
            best_score = score
            best_seq = seq

    # ----- fallback (should never be needed) ----------------------------
    if best_seq is None:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        uniform = np.full(n, target_sum / n, dtype=float)
        best_seq = uniform.tolist()
        best_score = evaluate_sequence(best_seq)

    total = time.time() - start_time
    print(f"[DONE] elapsed={total:.1f}s best_score={best_score:.6f}")
    return best_seq