"""
Frank‑Wolfe‑style LP optimiser for the max‑convolution problem.

The routine works in three phases for each chosen length `n`:

1. **Initial families** – a handful of hand‑crafted step shapes
   (uniform, exponentials, power‑laws, outer heavy blocks, U‑shapes,
   random draws).  The best of these seeds the optimiser.

2. **Frank‑Wolfe updates** – repeatedly solve a linear programme that
   finds a direction `g` with maximal ℓ₁‑mass while keeping the
   convolution `f*g` below the current bound `M`.  Replace the current
   step function by a convex combination `(1‑t)·f + t·g` and repeat.
   The LP is solved with SciPy’s HiGHS solver using a sparse Toeplitz
   constraint matrix.

3. **Tiny‑mass hill‑climbing** – a cheap final refinement that moves a
   small amount of mass between two positions whenever it improves the
   maximal convolution value.

All vectors are projected onto the simplex `{x ≥ 0, Σx = √(2 n)}` after
each operation, so the objective value returned by `evaluate_sequence`
is simply the maximal convolution (`max (f*f)`).  The whole search
respects the 1000 s time budget and stores the best sequence found in
the global variable `height_sequence_1` for reuse across runs.
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import math
import random
import time
import numpy as np
from numpy.fft import rfft, irfft

# SciPy is optional – the LP stage is only used when available.
try:
    import scipy.optimize
    import scipy.sparse
    _SCIPY_OK = True
except Exception:  # pragma: no cover
    _SCIPY_OK = False

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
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
# Fast linear convolution via real FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]

# ----------------------------------------------------------------------
# Fast score (maximum of the convolution) – the quantity we minimise.
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max convolution value (the sum is assumed normalised)."""
    if seq.size == 0:
        return np.inf
    s = np.sum(seq)
    if s <= 0.0:
        return np.inf
    return linear_convolution(seq).max()

# ----------------------------------------------------------------------
# Build the sparse Toeplitz constraint matrix A for (f*g)_k ≤ M.
# ----------------------------------------------------------------------
def build_A_ub(f: np.ndarray):
    """
    Return a CSR matrix A of shape (2n‑1, n) such that
    (A @ g)[k] = (f * g)_k  for all k.
    """
    n = f.shape[0]
    i = np.arange(n, dtype=np.int32)                     # column indices
    rows = (i[:, None] + np.arange(n, dtype=np.int32)).ravel()
    cols = np.repeat(i, n)
    data = np.repeat(f, n)
    from scipy.sparse import coo_matrix
    A = coo_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    return A.tocsr()

# ----------------------------------------------------------------------
# One Frank‑Wolfe (LP) step: find a direction g and combine.
# ----------------------------------------------------------------------
def frank_wolfe_step(f: np.ndarray, target_sum: float,
                     M: float, t: float):
    """
    Solve   max Σ g_i   s.t.   g_i ≥ 0,  (f * g)_k ≤ M  ∀k.
    Rescale g to the required sum and return the convex update.
    """
    n = f.shape[0]
    if not _SCIPY_OK:
        return f, M, False

    # Build constraints A_ub @ g ≤ M
    A = build_A_ub(f)
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)

    # Objective: maximise Σ g_i  → minimise –Σ g_i
    c = -np.ones(n, dtype=np.float64)
    bounds = [(0, None)] * n

    # HiGHS (available in recent SciPy) solves large sparse LPs efficiently.
    res = scipy.optimize.linprog(c, A_ub=A, b_ub=b_ub,
                                bounds=bounds,
                                method='highs',
                                options={'presolve': True})
    if not res.success:
        return f, M, False

    g_raw = res.x
    sum_g = g_raw.sum()
    if sum_g <= 0.0:
        return f, M, False

    # Scale to the required ℓ₁‑sum.
    g = g_raw * (target_sum / sum_g)

    # Convex combination and projection back onto the simplex.
    new_f = (1.0 - t) * f + t * g
    new_f = np.maximum(new_f, 0.0)
    new_f = simplex_projection(new_f, target_sum)
    new_M = fast_score(new_f)

    return new_f, new_M, True

# ----------------------------------------------------------------------
# Iterative Frank‑Wolfe optimiser (stops when time expires).
# ----------------------------------------------------------------------
def iterative_optimize(f0: np.ndarray, target_sum: float,
                       deadline: float) -> tuple[np.ndarray, float]:
    """
    Repeatedly apply `frank_wolfe_step` while there is time left.
    Returns the best sequence seen and its maximal convolution.
    """
    f = f0.copy()
    best_f = f.copy()
    best_M = fast_score(f)
    t = 0.2                      # initial step size
    it = 0
    while time.time() < deadline - 2.0:
        M_cur = fast_score(f)
        new_f, new_M, ok = frank_wolfe_step(f, target_sum, M_cur, t)
        if not ok:
            break
        it += 1
        if new_M < best_M - 1e-12:
            best_M = new_M
            best_f = new_f.copy()
            print(f"[FW iter {it:04d}] improved best max = {best_M:.6f}")

        # Simple schedule for the convex‑combination weight.
        if new_M >= M_cur - 1e-6:
            t = max(t * 0.7, 0.02)        # shrink when no progress
        else:
            t = min(t * 1.1, 0.4)         # grow a little when improving
        f = new_f
    return best_f, best_M

# ----------------------------------------------------------------------
# Tiny‑mass hill‑climbing (monotone improvement).
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """
    Randomly move a tiny amount of mass between two positions.
    Accept only improvements – this is a simple monotone hill‑climber.
    """
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = fast_score(best_seq)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue
        eps = min(0.002 * target_sum / n, 0.5 * best_seq[i])
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_max = fast_score(cand)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq

# ----------------------------------------------------------------------
# Small collection of analytically‑motivated initial candidates.
# ----------------------------------------------------------------------
def generate_initial_candidates(n: int, target_sum: float):
    """Yield a few diverse starting sequences."""
    cand = []

    # 1. Uniform
    cand.append(np.full(n, target_sum / n))

    # 2. Exponential decreasing / increasing
    r = 0.7
    cand.append(np.power(r, np.arange(n)))               # dec
    cand.append(np.power(r, np.arange(n)[::-1]))         # inc

    # 3. Power‑law decreasing
    p = 1.5
    cand.append(1.0 / np.power(np.arange(1, n + 1), p))

    # 4. Symmetric outer heavy block
    outer_frac = 0.08
    outer_sz = max(1, int(round(outer_frac * n)))
    inner_sz = n - 2 * outer_sz
    mass = 0.7
    outer_val = mass * target_sum / (2 * outer_sz)
    inner_val = (1.0 - mass) * target_sum / max(1, inner_sz)
    block = np.full(n, inner_val)
    block[:outer_sz] = outer_val
    block[-outer_sz:] = outer_val
    cand.append(block)

    # 5. U‑shaped distance power
    mid = (n - 1) / 2.0
    dist = np.abs(np.arange(n) - mid)
    cand.append((dist + 1e-9) ** 1.0)

    # 6. Random draws
    cand.append(np.random.rand(n))
    cand.append(np.random.gamma(0.5, 1.0, size=n))

    # Normalise all candidates onto the simplex.
    normalized = [simplex_projection(np.maximum(c, 0.0), target_sum) for c in cand]
    return normalized

# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5    # tiny safety margin

    # ------------------------------------------------------------------
    # Choose a handful of lengths to explore.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        base_n = len(globals()["height_sequence_1"])
        lengths = [base_n, base_n + 200, base_n + 500]
    else:
        lengths = [1800, 2000, 2500]

    lengths = [int(x) for x in lengths if x > 0]
    # Keep order and drop duplicates.
    lengths = list(dict.fromkeys(lengths))

    best_global_seq = None
    best_global_val = np.inf

    for n in lengths:
        if time.time() >= deadline - 5.0:
            break
        print(f"\n=== Optimising length n = {n} ===")
        target_sum = math.sqrt(2.0 * n)

        # ------------------------------------------------------------------
        # Phase 1 – pick the best analytic seed.
        # ------------------------------------------------------------------
        seeds = generate_initial_candidates(n, target_sum)
        # Re‑use the previous global best if it has the right size.
        if "height_sequence_1" in globals():
            prev = np.asarray(globals()["height_sequence_1"], dtype=float)
            if prev.shape[0] == n:
                seeds.append(simplex_projection(prev, target_sum))

        best_seed = None
        best_seed_val = np.inf
        for cand in seeds:
            if time.time() >= deadline - 5.0:
                break
            val = fast_score(cand)
            if val < best_seed_val:
                best_seed_val = val
                best_seed = cand.copy()
        if best_seed is None:
            continue
        print(f"[Phase 1] best seed max = {best_seed_val:.6f}")

        # ------------------------------------------------------------------
        # Phase 2 – Frank‑Wolfe LP optimisation.
        # ------------------------------------------------------------------
        seq_fw, val_fw = iterative_optimize(best_seed, target_sum, deadline)
        print(f"[Phase 2] Frank‑Wolfe best max = {val_fw:.6f}")

        # ------------------------------------------------------------------
        # Phase 3 – final tiny‑mass hill climbing.
        # ------------------------------------------------------------------
        if time.time() < deadline - 2.0:
            seq_hc = hill_climb(seq_fw, target_sum, deadline)
            val_hc = fast_score(seq_hc)
            print(f"[Phase 3] hill‑climb best max = {val_hc:.6f}")
            if val_hc < val_fw:
                seq_fw, val_fw = seq_hc, val_hc

        # ------------------------------------------------------------------
        # Record global best.
        # ------------------------------------------------------------------
        if val_fw < best_global_val:
            best_global_val = val_fw
            best_global_seq = seq_fw.copy()
            print(f"[GLOBAL] new overall best max = {best_global_val:.6f}")

    # ------------------------------------------------------------------
    # Safety fallback if nothing was found.
    # ------------------------------------------------------------------
    if best_global_seq is None:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        best_global_seq = np.full(n, target_sum / n)

    # Final clipping to respect the evaluator's caps.
    best_global_seq = np.clip(best_global_seq, 0.0, 1000.0)

    # Evaluate with the provided (security‑hardened) function for logging.
    try:
        true_score = evaluate_sequence(best_global_seq.tolist())
    except Exception as e:                      # pragma: no cover
        true_score = None
        print("Evaluation error:", e)

    print(
        f"\nSearch finished – best fast score = {best_global_val:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {best_global_seq.shape[0]}"
    )

    # Store for potential reuse in later runs.
    globals()["height_sequence_1"] = best_global_seq.tolist()
    return best_global_seq.tolist()