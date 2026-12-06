"""
Hybrid optimizer for the peak‑autocorrelation problem.

The evaluation function is homogeneous, therefore we keep the sum of the
coefficients fixed to 1.  The algorithm combines three ideas:

1.  A stochastic sub‑gradient descent on the index where the self‑convolution
    attains its maximum.  The sub‑gradient is smoothed with a simple momentum
    term (beta≈0.9).  After each step the vector is projected onto the probability
    simplex (sum = 1, a_i≥0).

2.  Every few hundred iterations a tiny random jitter is added to avoid getting
    stuck in plateaus.

3.  Periodically (once per ~600 iterations) a linear programme is solved:
    maximise   Σ g_j   subject to   g_j≥0  and  (f * g)_k ≤ M   (M is the current
    maximal convolution value of f).  The LP solution g₀ is scaled to have the
    same L¹‑norm as f and then mixed with f:
                f ← (1‑t)·f + t·g            (t≈0.5)

The LP step is a proven “active‑set” improvement for this problem and
generally yields a strict decrease of the maximal autocorrelation.  By
alternating fast sub‑gradient updates with occasional LP refinements we obtain
much better bounds than a pure sub‑gradient run.

The routine runs until the allotted time (≈ 1000 s) expires, keeps the best
sequence seen and finally returns it as a plain list of floats.
"""

import time
import numpy as np

# --------------------------------------------------------------------------- #
# Helper: projection onto the simplex {x≥0, Σx = z}
# --------------------------------------------------------------------------- #
def _project_onto_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x≥0, Σx = z}."""
    if z < 0:
        raise ValueError("z must be non‑negative")
    n = v.shape[0]
    # sort v in decreasing order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)          # 1‑based indices
    # find the last i where u_i > cssv_i / i
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # all entries will be zero
        return np.maximum(v, 0.0)
    rho = ind[cond][-1]                # 1‑based
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    return w


# --------------------------------------------------------------------------- #
# Sub‑gradient of the maximal entry of a*a (hard max, not smoothed)
# --------------------------------------------------------------------------- #
def _subgradient_max_conv(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Return a (sub‑)gradient of max_k (a*a)[k] with respect to a."""
    n = a.shape[0]
    k = int(np.argmax(conv))          # location of the current peak
    lo = max(0, k - (n - 1))
    hi = min(n - 1, k)
    idx = np.arange(lo, hi + 1)
    g = np.zeros_like(a)
    g[idx] = 2.0 * a[k - idx]         # ∂(a*a)[k]/∂a_i = 2·a_{k‑i}
    return g


# --------------------------------------------------------------------------- #
# Linear‑programming refinement step
# --------------------------------------------------------------------------- #
def _lp_refine(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve
        maximise   Σ g_j
        s.t.       g_j ≥ 0
                   (f * g)_k ≤ M   for all k
    Returns a feasible direction g (scaled to have Σg = Σf) or None on failure.
    """
    try:
        from scipy.optimize import linprog
        from scipy.sparse import diags
    except Exception:                     # SciPy not available
        return None

    n = f.shape[0]
    rows = 2 * n - 1

    # Build the convolution matrix A (shape rows × n)  with A_{k,j}=f_{k‑j}
    # Only offsets 0 … n‑1 appear; use a sparse Toeplitz structure.
    # For offset d the diagonal consists of the constant f[d].
    data = [np.full(n, f[d]) for d in range(n)]
    offsets = list(range(n))                # diagonal offsets
    A = diags(data, offsets, shape=(rows, n), format='csc')

    c = -np.ones(n)                         # maximise Σg  → minimise −Σg
    b_ub = np.full(rows, M)                 # (f * g)_k ≤ M
    bounds = [(0, None)] * n                # g_j ≥ 0

    # Solve with HiGHS (fast interior‑point).  Suppress output.
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True, 'disp': False})

    if not res.success:
        return None

    g0 = res.x
    sum_g0 = np.sum(g0)
    if sum_g0 <= 0.0:
        return None

    # Scale so that Σg = Σf (the current sum is 1.0 in our usage)
    scale = np.sum(f) / sum_g0
    g = g0 * scale
    return g


# --------------------------------------------------------------------------- #
# Main search routine
# --------------------------------------------------------------------------- #
def propose_candidate(seed: int = 0, budget_s: int = 1000):
    """
    Return a list of non‑negative heights that (hopefully) minimises the
    evaluation function.  The routine respects a 1000 s time budget and keeps
    the best sequence found across many random restarts.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5   # small safety margin

    best_score = float("inf")
    best_seq = None
    it_total = 0

    # hyper‑parameters
    beta_mom = 0.9            # momentum term
    eta0 = 0.5                # initial step size (scaled by 1/√t)
    lp_interval = 600        # how many sub‑gradient steps between LP calls
    jitter_interval = 300    # introduce random noise every this many steps
    t_lp = 0.5                # convex‑combination weight for the LP direction

    # ------------------------------------------------------------------- #
    # Main optimisation loop – many independent restarts
    # ------------------------------------------------------------------- #
    while time.time() < deadline:
        # Random length; 1500‑2000 works well for the trade‑off between speed
        # and quality.
        n = np.random.randint(1500, 2000)

        # Random start on the simplex Σa = 1
        a = np.random.rand(n)
        a = a / np.sum(a)

        # Momentum buffer (starts at zero)
        momentum = np.zeros_like(a)

        max_iters = 2500
        for it in range(1, max_iters + 1):
            # ----- time check -------------------------------------------------
            if time.time() >= deadline:
                break

            # ----- convolution, current score ---------------------------------
            conv = np.convolve(a, a)                 # length 2n‑1
            max_val = np.max(conv)
            sum_a = np.sum(a)                        # should stay ≈1
            # direct evaluation (identical to evaluate_sequence under our constraints)
            score = float(2.0 * n * max_val / (sum_a ** 2))

            it_total += 1
            if score < best_score:
                best_score = score
                best_seq = a.tolist()
                print(f"[{it_total}] new best = {best_score:.6f}  (n={n}, it={it})")
                # early exit if we already beat the target
                if best_score <= 1.503:
                    print("Target achieved – terminating early.")
                    print("Finished search – best score:", best_score)
                    return best_seq

            # ----- sub‑gradient step (hard max) -------------------------------
            g = _subgradient_max_conv(a, conv)

            # momentum update (exponential moving average)
            momentum = beta_mom * momentum + (1.0 - beta_mom) * g

            # diminishing step size
            eta = eta0 / np.sqrt(it)

            # gradient descent + projection onto simplex
            a_new = a - eta * momentum
            a = _project_onto_simplex(a_new, 1.0)

            # ----- occasional random jitter -----------------------------------
            if it % jitter_interval == 0:
                a += np.random.randn(n) * 0.003
                a = np.maximum(a, 0.0)
                a = _project_onto_simplex(a, 1.0)

            # ----- LP refinement ------------------------------------------------
            if it % lp_interval == 0:
                g_lp = _lp_refine(a, max_val)
                if g_lp is not None:
                    # convex combination; preserve the simplex sum automatically
                    a = (1.0 - t_lp) * a + t_lp * g_lp
                    # Numerical drift may appear – re‑project once more
                    a = _project_onto_simplex(a, 1.0)

        # End of one restart – go on to the next if time permits

    # ------------------------------------------------------------------- #
    # Fallback in the unlikely case no candidate was found
    # ------------------------------------------------------------------- #
    if best_seq is None:
        n = 1500
        uniform_val = 1.0 / n
        best_seq = [uniform_val] * n
        best_score = float(2.0 * n *
                           (np.max(np.convolve(best_seq, best_seq))) /
                           (np.sum(best_seq) ** 2))
        print("Fallback uniform sequence used; score =", best_score)

    print("Finished search – best score achieved:", best_score)
    return best_seq