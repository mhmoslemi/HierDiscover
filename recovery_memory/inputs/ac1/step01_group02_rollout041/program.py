"""
Optimisation of the step‑function bound 2·n·max(conv(a,a)) / (sum(a)^2).

The routine proceeds in two stages for each candidate length:

1. **Projected (multi‑active) sub‑gradient descent** –  
   a fast O(n^2) method that uses the whole set of indices where the
   convolution attains (or almost attains) its maximum.  Momentum and a
   diminishing step size are added, together with occasional random kicks
   to escape plateaus.  The iterate is always projected onto the probability
   simplex (∑a_i = 1, a_i ≥ 0).

2. **Conditional‑gradient (Frank‑Wolfe) refinement** –  
   given the current sequence `f`, we solve a small linear programme

        maximise    Σ g_i
        subject to  f * g ≤ M    (component‑wise)
                    g_i ≥ 0

   where `M = max(f*f)`.  The LP is solved with `scipy.optimize.linprog`
   (dense Toeplitz constraint matrix).  The resulting direction `g` is
   normalised to the same ℓ₁‑norm as `f` and mixed with `f` using a line
   search, keeping the best convex combination.  The refinement dramatically
   reduces the peak of the self‑convolution.

The optimiser tries a few lengths (500, 1000, 1500, 2000) and keeps the
overall best sequence found before the time budget (≈1000 s) expires.
The final sequence is returned as a plain Python list.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v: np.ndarray) -> np.ndarray:
    """Project vector v onto the simplex {x | x_i ≥ 0, Σ x_i = 1}."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # sort descending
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


# ----------------------------------------------------------------------
# Multi‑active sub‑gradient of max(conv(a,a))
# ----------------------------------------------------------------------
def _subgradient_step(a: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Return a sub‑gradient of the max‑convolution term at a."""
    n = a.shape[0]
    conv = np.convolve(a, a)
    m = conv.max()
    # indices whose value is within tol·m of the maximum are treated as active
    mask = (conv >= m - tol * m).astype(float)           # length 2n‑1
    # gradient = 2 * Σ_{k active} shift(a, k)
    mask_rev = mask[::-1]
    g_full = np.convolve(a, mask_rev)                   # length 3n‑2
    L = conv.shape[0]                                   # 2n‑1
    grad = 2.0 * g_full[L - 1 - np.arange(n)]
    return grad


def _subgradient_opt(a0: np.ndarray,
                     deadline: float,
                     max_iters: int = 5000) -> tuple[np.ndarray, float]:
    """Projected sub‑gradient descent (with momentum) for a given start."""
    a = a0.copy()
    n = a.shape[0]
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())

    # momentum parameters
    v = np.zeros_like(a)
    beta = 0.9
    eta0 = 0.5
    no_improve = 0

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        grad = _subgradient_step(a, tol=1e-4)
        v = beta * v + (1.0 - beta) * grad
        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * v
        a_next = _simplex_projection(a_next)

        score = evaluate_sequence(a_next.tolist())
        if score < best_score:
            best_score = score
            best_seq = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_next

        # occasional random kick to escape stagnation
        if no_improve >= 300:
            a += 0.02 * (np.random.rand(n) - 0.5)
            a = _simplex_projection(a)
            no_improve = 0

        if it % 500 == 0:
            print(f"[subgrad n={n}] iter={it:4d} best={best_score:.6f}")

    return best_seq, best_score


# ----------------------------------------------------------------------
# Linear‑programming direction (conditional gradient) step
# ----------------------------------------------------------------------
def _lp_direction(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve maximise Σ g_i   s.t.   f * g ≤ M  (component‑wise),   g ≥ 0.
    Returns the optimal g (may be all zeros) or None on failure.
    """
    n = f.shape[0]
    L = 2 * n - 1

    # Build the Toeplitz matrix that realises the convolution f * g.
    # First column: f followed by zeros, length L
    col = np.concatenate([f, np.zeros(n - 1)])
    # First row: f[0] followed by zeros, length n
    row = np.concatenate([f[:1], np.zeros(n - 1)])
    A = toeplitz(col, row)[:L, :]                 # shape (L, n), dense

    c = -np.ones(n)                               # minimise -Σ g_i  → maximise Σ g_i
    b = np.full(L, M)
    bounds = [(0, None)] * n

    # use the high‑performance HiGHS backend
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                  method='highs', options={'presolve': True})

    if not res.success:
        return None
    return res.x


def _lp_refine(a0: np.ndarray,
               deadline: float,
               max_steps: int = 20) -> tuple[np.ndarray, float]:
    """
    Conditional‑gradient (Frank‑Wolfe) refinement starting from a0.
    Performs a limited number of LP‑based steps and a tiny line‑search.
    """
    a = a0.copy()
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    n = a.shape[0]
    stagnation = 0

    for step in range(max_steps):
        if time.time() >= deadline:
            break

        conv = np.convolve(a, a)
        M = conv.max()
        g = _lp_direction(a, M)
        if g is None:
            # fallback: small random perturbation
            a += 0.01 * (np.random.rand(n) - 0.5)
            a = _simplex_projection(a)
            continue

        # Normalise g to the same ℓ₁‑norm as a (which is 1 after projection)
        if g.sum() == 0:
            continue
        g = g / g.sum()

        # Tiny line‑search over convex combinations of a and g
        improved = False
        for t in (0.1, 0.3, 0.5, 0.7, 0.9):
            cand = (1.0 - t) * a + t * g
            cand = _simplex_projection(cand)          # safety
            score = evaluate_sequence(cand.tolist())
            if score < best_score:
                best_score = score
                best_seq = cand.copy()
                a = cand
                improved = True

        if not improved:
            stagnation += 1
        else:
            stagnation = 0

        if stagnation >= 5:
            # random shake to leave a flat region
            a += 0.02 * (np.random.rand(n) - 0.5)
            a = _simplex_projection(a)
            stagnation = 0

        if step % 5 == 0:
            print(f"[LP refine n={n}] step={step:2d} best={best_score:.6f}")

    return best_seq, best_score


# ----------------------------------------------------------------------
# Optimisation driver for a single length
# ----------------------------------------------------------------------
def _optimise_length(n: int, deadline: float, global_start: np.ndarray | None) -> tuple[np.ndarray, float]:
    """
    Run the two‑stage optimiser for a given length n.
    Returns the best sequence found and its score.
    """
    best_overall_seq = None
    best_overall_score = float("inf")
    # we allow a few independent restarts; each restart respects the global deadline
    restarts = 3
    for r in range(restarts):
        if time.time() >= deadline:
            break

        # initialise
        if r == 0 and global_start is not None and len(global_start) == n:
            a0 = global_start.copy()
            a0 = np.maximum(a0, 0.0)               # safety
            a0 = a0 / a0.sum()
        else:
            a0 = np.random.rand(n)
            a0 = a0 / a0.sum()

        # 1) sub‑gradient phase
        sub_seq, sub_score = _subgradient_opt(a0, deadline, max_iters=5000)

        # 2) LP conditional‑gradient refinement
        final_seq, final_score = _lp_refine(sub_seq, deadline, max_steps=20)

        # keep the best of this restart
        if final_score < best_overall_score:
            best_overall_score = final_score
            best_overall_seq = final_seq.copy()

        print(f"Length {n}, restart {r}: best score = {final_score:.6f}")

        # early exit if we already beat the target
        if best_overall_score < 1.503:
            break

    return best_overall_seq, best_overall_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Search for a non‑negative step function (list of heights) that minimises the
    evaluation score.  The routine explores several problem sizes and applies a
    two‑stage optimisation (sub‑gradient + LP refinement) within the time budget.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # safety margin

    # Possible lengths – larger n gives more freedom but is slower.
    lengths = [500, 1000, 1500, 2000]

    # If a previous construction is available, use it as a warm start.
    global_start = None
    if 'height_sequence_1' in globals():
        try:
            tmp = np.asarray(height_sequence_1, dtype=float)
            if tmp.ndim == 1 and np.all(tmp >= 0) and tmp.sum() > 0.0:
                global_start = tmp.copy()
        except Exception:
            global_start = None

    overall_best_seq = None
    overall_best_score = float("inf")

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length {n} ===")
        seq, score = _optimise_length(n, deadline, global_start)
        if seq is None:
            continue
        print(f"Finished length {n}: best score = {score:.6f}")
        if score < overall_best_score:
            overall_best_score = score
            overall_best_seq = seq.copy()

        if overall_best_score < 1.503:
            break   # target reached – can stop early

    # Fallback: uniform distribution of modest size
    if overall_best_seq is None:
        n = 500
        overall_best_seq = np.full(n, 1.0 / n)

    print(f"\nOverall best score: {overall_best_score:.6f} (length {len(overall_best_seq)})")
    return overall_best_seq.tolist()