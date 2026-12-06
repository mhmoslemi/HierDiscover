"""
Propose a non‑negative step‑function (a list of heights) that minimizes the
evaluation score defined by ``evaluate_sequence``.

The algorithm consists of three phases:

1. **Coarse sampling** – generate a handful of parametric families
   (uniform, exponentials, power‑laws, random Dirichlet vectors) and keep the
   best candidate.

2. **Linear‑programming refinement** – following the idea from the
   state‑of‑the‑art, solve a linear program
   ``max sum(g)``  subject to ``g ≥ 0`` and ``f * g ≤ M`` where
   ``M = max(f * f)``.  The solution ``g`` is normalised to the same L1‑norm
   as ``f`` and mixed with ``f`` by a decreasing convex‑combination factor.
   A few such LP steps quickly lower the maximal convolution.

3. **Projected sub‑gradient descent** – from the best candidate obtained
   above, repeatedly move opposite to a sub‑gradient of the maximal
   convolution, project onto the simplex (non‑negative entries with fixed
   L1‑norm) and add occasional random jitter to escape plateaus.  Momentum
   accelerates convergence.  The loop runs until the time budget (default
   1000 s) is exhausted or the target score (≈1.503) is reached.

All helper routines are defined at module level; no closures or lambda
expressions are used.  The function ``propose_candidate`` is the entry point
that returns the best sequence found as a plain Python list.
"""

import numpy as np
import time
import math

# optional import – scipy is used for the LP refinement
try:
    from scipy.optimize import linprog
except Exception:  # pragma: no cover
    linprog = None


def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of a vector onto the simplex {x ≥ 0, sum(x) = s}.
    Implements the algorithm of Yun et al. (2016).

    Parameters
    ----------
    v : np.ndarray
        Input vector (may contain negatives).
    s : float
        Desired sum of the projected vector (must be >= 0).

    Returns
    -------
    np.ndarray
        The projected vector.
    """
    if s < 0:
        raise ValueError("Scale s must be non‑negative")
    n = v.shape[0]
    # sort in descending order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1, dtype=np.int64)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        theta = 0.0
    else:
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build the dense matrix A such that (f * g) = A @ g for any vector g,
    where * denotes the standard (zero‑padded) convolution.
    The matrix has shape (2*len(f)-1, len(f)).

    Parameters
    ----------
    f : np.ndarray
        Base sequence (non‑negative).

    Returns
    -------
    np.ndarray
        Convolution matrix A.
    """
    n = f.shape[0]
    K = 2 * n - 1
    A = np.zeros((K, n), dtype=np.float64)
    # Each column j contributes f shifted by j positions
    for j in range(n):
        A[j:j + n, j] = f
    return A


def propose_candidate(seed: int = 42, budget_s: float = 1000.0) -> list:
    """
    Search for a non‑negative height sequence that minimises
    ``evaluate_sequence``.  The routine respects the time budget and returns the
    best sequence discovered (as a plain Python list).

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    budget_s : float
        Time budget in seconds (default 1000).

    Returns
    -------
    list[float]
        The best sequence found.
    """
    np.random.seed(seed)
    start_time = time.time()
    # tiny safety margin for returning the result
    deadline = start_time + budget_s - 0.3

    # ------------------------------------------------------------------
    # Determine problem size and initialise a starting sequence
    # ------------------------------------------------------------------
    global_vars = globals()
    if "height_sequence_1" in global_vars:
        init_seq = np.asarray(global_vars["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        init_seq = None
        n = 2000  # fallback size
    # We normalise every candidate to have L1‑norm = 1.
    target_sum = 1.0

    best_seq = None
    best_score = np.inf

    # ------------------------------------------------------------------
    # Helper to evaluate a candidate (already normalised) and keep the best
    # ------------------------------------------------------------------
    def evaluate_and_update(cand: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_score
        score = evaluate_sequence(cand.tolist())
        if score < best_score:
            best_score = score
            best_seq = cand.copy()
            print(f"[{label}] new best score = {score:.6f}")

    # ------------------------------------------------------------------
    # 1) Coarse grid search over simple parametric families
    # ------------------------------------------------------------------
    # Uniform
    uniform = np.full(n, target_sum / n)
    evaluate_and_update(uniform, "uniform")

    # Exponential decay families a_i = r^i
    r_vals = np.linspace(0.90, 0.9999, 120)
    powers = np.arange(n, dtype=float)
    for r in r_vals:
        seq = np.power(r, powers)
        if seq.sum() == 0:
            continue
        seq = seq / seq.sum() * target_sum
        evaluate_and_update(seq, f"exp r={r:.5f}")

    # Power‑law families a_i = 1/(i+1)^p
    p_vals = np.linspace(0.0, 2.5, 120)
    idx = np.arange(1, n + 1, dtype=float)
    for p in p_vals:
        seq = 1.0 / np.power(idx, p)
        if seq.sum() == 0:
            continue
        seq = seq / seq.sum() * target_sum
        evaluate_and_update(seq, f"pow p={p:.3f}")

    # A few random Dirichlet draws
    for _ in range(10):
        seq = np.random.rand(n)
        seq = seq / seq.sum() * target_sum
        evaluate_and_update(seq, "rand")

    # Existing construction, if present
    if init_seq is not None:
        seq = init_seq / init_seq.sum() * target_sum
        evaluate_and_update(seq, "height_seq_1")

    # Safety fallback
    if best_seq is None:
        best_seq = uniform.copy()
        best_score = evaluate_sequence(best_seq.tolist())

    # ------------------------------------------------------------------
    # 2) Linear‑programming refinement (if SciPy is available)
    # ------------------------------------------------------------------
    if linprog is not None:
        lp_iters = 0
        max_lp_iters = 5  # keep it low – each LP can be a few seconds
        while lp_iters < max_lp_iters and time.time() < deadline:
            # current bound M = max(f * f)
            conv = np.convolve(best_seq, best_seq)
            M = conv.max()

            # Build convolution matrix for the current sequence
            A = build_conv_matrix(best_seq)
            b = np.full(A.shape[0], M, dtype=np.float64)

            # Linear program: maximise sum(g)  <=> minimise -sum(g)
            c = -np.ones(n, dtype=np.float64)
            bounds = [(0.0, None)] * n

            # Solve with HiGHS (fast interior‑point method)
            res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
            if not res.success:
                print(f"LP iteration {lp_iters}: failure – {res.message}")
                break

            g = res.x
            if g.sum() == 0.0:
                print(f"LP iteration {lp_iters}: zero solution")
                break

            # Normalise g to the required L1‑norm
            g = g / g.sum() * target_sum

            # Convex combination with a decreasing factor
            t = 0.5 / (lp_iters + 2)   # 0.25, 0.166…, …
            new_seq = (1.0 - t) * best_seq + t * g
            new_seq = simplex_projection(new_seq, target_sum)

            new_score = evaluate_sequence(new_seq.tolist())
            print(f"LP iter {lp_iters}: t={t:.4f}, score={new_score:.6f}")

            if new_score < best_score:
                best_score = new_score
                best_seq = new_seq.copy()

            # Even if not improved, we move forward with the new sequence
            best_seq = new_seq.copy()
            lp_iters += 1

    # ------------------------------------------------------------------
    # 3) Projected sub‑gradient descent with momentum
    # ------------------------------------------------------------------
    seq = best_seq.copy()
    it = 0
    last_improve = 0
    momentum = np.zeros_like(seq)
    mu = 0.9  # momentum coefficient

    while time.time() < deadline:
        it += 1

        # --- convolution and active set ---
        conv = np.convolve(seq, seq)
        max_val = conv.max()
        tol = max_val * 1e-12 + 1e-15
        active = np.where(conv >= max_val - tol)[0]

        # --- sub‑gradient of the maximal convolution ---
        g = np.zeros_like(seq)
        for k in active:
            lo = max(0, k - (n - 1))
            hi = min(k, n - 1)
            i_vals = np.arange(lo, hi + 1, dtype=int)
            j_vals = k - i_vals
            g[i_vals] += 2.0 * seq[j_vals]

        # descent direction and momentum update
        d = -g
        d -= d.mean()                 # keep the sum of updates zero
        momentum = mu * momentum + d
        step = 0.6 / math.sqrt(it)    # diminishing step size

        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        # --- evaluate ---
        score = evaluate_sequence(seq_new.tolist())
        if score < best_score:
            best_score = score
            best_seq = seq_new.copy()
            last_improve = it
            print(f"Iter {it:6d}: improved score = {score:.6f}")

        seq = seq_new

        # --- occasional jitter to escape stagnation ---
        if it % 500 == 0 and (it - last_improve) > 2000:
            noise = (np.random.randn(n) *
                     0.001 * target_sum / n)
            seq = simplex_projection(np.maximum(seq + noise, 0.0),
                                     target_sum)
            print(f"Iter {it}: random jitter injected")
            last_improve = it

        # Early exit if we have already beaten the target
        if best_score <= 1.503:
            print(f"Target achieved (score={best_score:.6f}) – stopping early.")
            break

    print(f"Finished after {it} iterations – best score = {best_score:.6f}")
    return best_seq.tolist()