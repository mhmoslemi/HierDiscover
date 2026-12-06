"""
Improved search for a low‑evaluation step function.

The objective to minimise is
    2 * n * max(conv(a, a)) / (sum(a) ** 2)

The algorithm works in two stages:

1.  Linear‑programming “balancing” (the method described in the
    statement).  Starting from a random positive vector f with
    Σ f = √(2 n) we repeatedly
        * compute M = max(conv(f, f)),
        * solve   maximise Σ b   s.t.  b ≥ 0  and  conv(f, b) ≤ M,
        * scale the LP solution to the same ℓ₁‑norm √(2 n) and mix it
          with f.
    This quickly drives M down below the uniform value (M = 2).

2.  A long projected sub‑gradient descent on the probability simplex
    (Σ a = 1) to fine‑tune the result.  The sub‑gradient is taken from
    the index where the convolution attains its maximum.  Random
    perturbations are added when the search stagnates.

Both stages respect a global time‑budget and keep the best sequence
found.  If SciPy is unavailable the code falls back to the original
sub‑gradient routine.
"""

import time
import numpy as np

# ----------------------------------------------------------------------
# optional SciPy imports (high‑performance LP)
# ----------------------------------------------------------------------
try:                               # pragma: no‑cover
    from scipy.optimize import linprog
    from scipy.linalg import toeplitz
    SCIPY_AVAILABLE = True
except Exception:                  # pragma: no‑cover
    SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
# Simple helpers
# ----------------------------------------------------------------------
def _simplex_projection(v):
    """Euclidean projection of v onto the probability simplex."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    rho = np.where(u - cssv / ind > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


def _score(seq):
    """Exact evaluation used by the competition (no security checks)."""
    a = np.asarray(seq, dtype=float)
    n = a.size
    conv = np.convolve(a, a)
    max_b = conv.max()
    s = a.sum()
    if s < 1e-12:
        return float("inf")
    return float(2.0 * n * max_b / (s * s))


def _conv_matrix(f):
    """
    Build the (2n‑1) × n matrix A such that
        conv(f, b) = A @ b
    for any vector b of length n.
    """
    n = f.size
    # Toeplitz with first column (f, 0,…,0) and first row (f0,0,…,0)
    c = np.concatenate([f, np.zeros(n - 1, dtype=f.dtype)])
    r = np.concatenate([f[:1], np.zeros(n - 1, dtype=f.dtype)])
    # scipy.linalg.toeplitz returns a dense array; we slice to needed rows
    A = toeplitz(c, r)[: 2 * n - 1, :]
    return A


# ----------------------------------------------------------------------
# Sub‑gradient optimiser on the simplex (used after the LP stage)
# ----------------------------------------------------------------------
def _subgradient_descent(a0, max_iters, deadline):
    """
    Projected sub‑gradient descent on the probability simplex.
    Returns the best sequence seen and its score.
    """
    a = a0.copy()
    n = a.size
    best_seq = a.copy()
    best_score = _score(a)

    eta0 = 0.5                 # initial step size
    stagnation_patience = 300
    perturb_strength = 0.02
    no_improve = 0

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        conv = np.convolve(a, a)
        k = int(conv.argmax())

        # gradient of the maximal convolution term
        idx = k - np.arange(n)
        mask = (idx >= 0) & (idx < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[idx[mask]]

        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * g
        a_next = _simplex_projection(a_next)

        cur_score = _score(a_next)

        if cur_score < best_score:
            best_score = cur_score
            best_seq = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_next

        if no_improve >= stagnation_patience:
            delta = perturb_strength * (np.random.rand(n) - 0.5)
            a = a + delta
            a = _simplex_projection(a)
            no_improve = 0

    return best_seq, best_score


# ----------------------------------------------------------------------
# LP‑based “balancing’’ optimiser for a fixed length
# ----------------------------------------------------------------------
def _lp_balanced_optimum(n, deadline):
    """
    Perform a few LP‑based mixing steps followed by a sub‑gradient
    refinement.  Returns (best_sequence, best_score) with sum = 1.
    """
    # --- initialise a strictly positive vector (sum = sqrt(2n)) ---
    f = np.random.rand(n) + 1e-6
    f = f / f.sum() * np.sqrt(2.0 * n)

    best_seq = f / f.sum()
    best_score = _score(best_seq)

    # parameters for the outer LP loop
    max_outer = 8
    mix_t = 0.5          # convex combination weight

    for outer in range(max_outer):
        if time.time() >= deadline:
            break

        # current bound M
        M = np.max(np.convolve(f, f))

        # build linear constraints conv(f, b) <= M
        if SCIPY_AVAILABLE:
            A = _conv_matrix(f)                     # (2n‑1) × n
            c = -np.ones(n)                         # maximise Σ b  → minimise –Σ b
            bounds = [(0, None)] * n
            b_ub = M * np.ones(2 * n - 1)

            res = linprog(c, A_ub=A, b_ub=b_ub,
                          bounds=bounds, method='highs')
            if not res.success:
                print("[LP] failed (iteration {})".format(outer))
                break
            b = np.maximum(res.x, 0.0)
        else:
            # SciPy missing – fall back to a trivial step (no LP)
            print("[LP] SciPy not available – skipping LP stage")
            break

        # scale the LP solution back to the required ℓ₁‑norm
        sum_b = b.sum()
        if sum_b == 0:
            break
        scale = np.sqrt(2.0 * n) / sum_b
        g = b * scale

        # convex mixture and keep the ℓ₁‑norm constant
        f = (1.0 - mix_t) * f + mix_t * g

        # evaluate on the simplex (Σ = 1) for comparison
        a_norm = f / f.sum()
        cur_score = _score(a_norm)
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a_norm.copy()
            print("[n={}] LP step {} → improved score {:.6f}"
                  .format(n, outer + 1, best_score))

    # ------------------------------------------------------------------
    # final refinement with the sub‑gradient method
    # ------------------------------------------------------------------
    if time.time() < deadline:
        refined_seq, refined_score = _subgradient_descent(
            best_seq, max_iters=50000, deadline=deadline)
        if refined_score < best_score:
            best_score = refined_score
            best_seq = refined_seq

    return best_seq.tolist(), best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a step‑function (list of non‑negative numbers) with a low
    evaluation score.  The routine tries several lengths and
    combines a linear‑programming “balancing’’ phase with a projection
    sub‑gradient descent.  The best sequence found within the time budget
    is returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # safety margin

    # lengths to explore – larger n gives more freedom but costs more time
    lengths = [500, 1000, 1500, 2000]

    overall_best_seq = None
    overall_best_score = float("inf")

    for n in lengths:
        if time.time() >= deadline:
            break
        print("\n=== Optimising length {} ===".format(n))

        # try the LP‑based optimiser; if SciPy is missing we fall back
        # to the older sub‑gradient routine.
        if SCIPY_AVAILABLE:
            seq, score = _lp_balanced_optimum(n, deadline)
        else:
            # fallback: simple sub‑gradient on the simplex (the previous code)
            from math import sqrt
            a = np.random.rand(n)
            a = a / a.sum()
            seq, score = _subgradient_descent(a, max_iters=50000,
                                              deadline=deadline)

        print("Length {} finished: best score = {:.6f}".format(n, score))

        if score < overall_best_score:
            overall_best_score = score
            overall_best_seq = np.array(seq)

        # early stop if we already beat the target
        if overall_best_score < 1.503:
            break

    # fallback: uniform distribution (guaranteed to be valid)
    if overall_best_seq is None:
        n = 2000
        overall_best_seq = np.full(n, 1.0 / n)
        overall_best_score = _score(overall_best_seq)

    print("\nOverall best score: {:.6f} (length {})"
          .format(overall_best_score, len(overall_best_seq)))
    return overall_best_seq.tolist()