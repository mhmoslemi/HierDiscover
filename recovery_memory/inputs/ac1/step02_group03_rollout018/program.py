"""
Hybrid LP‑refinement for the max‑autocorrelation (∞‑norm) problem.

The evaluator’s objective simplifies (for a normalised ℓ¹‑norm) to the
maximum entry of the self‑convolution  a*a .  The algorithm therefore
works directly with that quantity.

1.  Initialise a feasible vector a on the simplex
    Σ a = √(2 n) (the scale does not affect the objective but guarantees
    the evaluator’s “sum > 0.01” guard).

2.  Repeatedly solve a linear programme
        maximise   Σ b_j
        subject to 0 ≤ b,     (a * b)[k] ≤ M   ∀k
    where M = max(a * a).  The constraints are linear in b because a is
    fixed.  The solution b carries the largest possible ℓ¹‑mass that can
    be added without raising the current convolution peak.

    After the LP we rescale b to the required ℓ¹‑norm and either replace
    a by this scaled vector (if it already lowers the peak) or mix the
    two vectors with a convex coefficient t ∈ (0,1).  A projection onto
    the simplex restores the exact ℓ¹‑norm.

3.  When the time budget is exhausted a cheap random hill‑climb with
    tiny mass transfers finishes the optimisation.

All steps respect the security checks of `evaluate_sequence`.  The
function returns a plain Python list ready for the outer harness.
"""

import time
import math
import numpy as np
import scipy.optimize
import scipy.sparse


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a non‑negative vector onto the simplex {x ≥ 0, Σx = z}."""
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
    # re‑normalise to counter tiny numeric drift
    w *= z / (w.sum() + 1e-20)
    return w


def _max_convolution(a: np.ndarray) -> np.ndarray:
    """
    Full self‑convolution a*a using a power‑of‑two FFT.
    Returns an array of length 2*len(a)-1.
    """
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())  # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step sequence that minimises `evaluate_sequence`.

    The routine works in three phases:
        * initialise from the global `height_sequence_1` if present,
        * LP‑based refinement that never raises the current convolution peak,
        * a brief stochastic hill‑climb for polishing.
    The best sequence found before the deadline is returned as a plain
    Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a small safety margin for the final evaluation call
    deadline = start_time + budget_s - 5.0

    # -------------------------------------------------------------
    # Problem size and normalisation
    if "height_sequence_1" in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        base_seq = None
        n = 2000  # reasonable default if no prior construction is supplied

    target_sum = math.sqrt(2.0 * n)   # Σa = √(2 n) makes the objective = max(conv)

    # -------------------------------------------------------------
    # Initialise a feasible point on the ℓ¹‑simplex
    if base_seq is not None and np.random.rand() < 0.8:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.001)   # tiny jitter
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    # keep the best seen vector
    best_seq = a.copy()
    best_score = _max_convolution(a).max()   # this equals evaluate_sequence’s value
    print(f"[INIT] n={n}, initial max‑conv = {best_score:.6f}")

    # -------------------------------------------------------------
    # Pre‑compute the fixed sparsity pattern of the convolution constraints:
    # (a * b)[k] = Σ_i a_i * b_{k-i}
    # For a fixed n the pattern of non‑zero entries in the matrix A (A·b ≤ M)
    # does not depend on the values of a, only on positions.
    nnz = n * n
    row_idx = np.empty(nnz, dtype=np.int32)
    col_idx = np.empty(nnz, dtype=np.int32)
    pos = 0
    for j in range(n):
        row_idx[pos:pos + n] = np.arange(j, j + n, dtype=np.int32)
        col_idx[pos:pos + n] = j
        pos += n
    # a CSR matrix with an uninitialised data array – we will fill `.data` each LP step
    A_template = scipy.sparse.csr_matrix((np.empty(nnz), (row_idx, col_idx)),
                                         shape=(2 * n - 1, n))

    # -------------------------------------------------------------
    # Main LP refinement loop
    max_lp_iters = 200          # hard cap – we will also stop when time runs out
    lp_iter = 0
    while time.time() < deadline and lp_iter < max_lp_iters:
        lp_iter += 1

        # current convolution peak
        conv = _max_convolution(a)
        M = conv.max()
        cur_score = M

        # bookkeeping
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[LP {lp_iter:03d}] NEW BEST max‑conv = {best_score:.6f}")

        # ---------------------------------------------------------
        # Build the linear programme: maximise Σ b_j  s.t. 0 ≤ b,
        #                         (a * b)[k] ≤ M  for all k.
        # The matrix A depends linearly on a; we fill the data array with
        # the tiled version of a (each column receives the whole a vector).
        A = A_template.copy()
        A.data = np.tile(a, n)   # length = n*n

        c = -np.ones(n, dtype=np.float64)                     # maximise Σ b_j  → minimise -Σ b_j
        b_ub = np.full(2 * n - 1, M, dtype=np.float64)       # right‑hand side: current peak
        bounds = [(0.0, None) for _ in range(n)]

        # solve the LP – HiGHS is fast for dense‑ish problems
        res = scipy.optimize.linprog(c, A_ub=A, b_ub=b_ub,
                                    bounds=bounds, method='highs',
                                    options={'presolve': True})

        if not res.success:
            # if the LP fails, fall back to a cheap random move
            # (this should rarely happen)
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * min(0.3, 0.1) * np.random.rand()
            a_candidate = a.copy()
            a_candidate[i] -= delta
            a_candidate[j] += delta
            a = _project_to_simplex(a_candidate, target_sum)
            continue

        b = res.x
        b_sum = b.sum()
        if b_sum <= 1e-12:
            # degenerate solution – abort LP phase
            break

        # rescale to the required ℓ¹‑norm
        scale = target_sum / b_sum
        g = b * scale

        # ---------------------------------------------------------
        # Decide whether to replace a by g or to mix.
        conv_g = _max_convolution(g)
        M_g = conv_g.max()

        if M_g < M - 1e-12:
            # a strict improvement – take g directly
            a = g
            continue
        else:
            # no direct improvement; mix a and g.
            t = 0.5   # mixing coefficient; can be tuned
            a = (1.0 - t) * a + t * g
            a = _project_to_simplex(a, target_sum)

        # occasional tiny random jitter to avoid stagnation
        if lp_iter % 10 == 0 and np.random.rand() < 0.2:
            a += np.random.randn(n) * (target_sum * 0.0005)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)

    # -------------------------------------------------------------
    # Final stochastic hill‑climb (tiny mass transfers)
    hill_iters = 3000
    for _ in range(hill_iters):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.005
        if eps <= 0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = _project_to_simplex(cand, target_sum)
        cand_score = _max_convolution(cand).max()
        if cand_score < best_score - 1e-12:
            best_seq = cand
            best_score = cand_score
            # occasional log
            if np.random.rand() < 0.05:
                print(f"[HILL] improved max‑conv = {best_score:.6f}")

    total_time = time.time() - start_time
    # Final verification with the official evaluator (includes clipping)
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] time={total_time:.1f}s, best max‑conv ≈ {best_score:.6f}, "
          f"evaluator score = {final_score:.6f}")

    # Return a plain Python list as required by the outer harness
    return best_seq.tolist()