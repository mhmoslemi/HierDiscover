"""
Hybrid optimisation for the step‑function problem.

The algorithm works in two stages for a given length ``n``:

1. **Projected sub‑gradient descent** on the simplex (sum = 1) reduces the
   maximal self‑convolution quickly.  The sub‑gradient of the worst
   convolution entry is known analytically, so each iteration is O(n).

2. **Linear‑programming refinement** (optional, requires SciPy).  For the
   current point ``a`` we solve
        maximise   Σ b_j
        subject to 0 ≤ b,
                    (a * b)_k ≤ M  for all k,
        where M = max(a * a).
   This LP finds a direction that can increase the total mass while keeping
   the convolution peak unchanged.  After normalising the solution to the
   simplex we move a little towards it (convex combination) and repeat.
   The LP step is a powerful “global” move that often yields a lower bound
   than pure sub‑gradient updates.

The two stages are interleaved: a short sub‑gradient burn‑in followed by a
few LP moves.  Multiple random restarts are performed, the best sequence
found within the time budget is returned.  If SciPy is unavailable the
algorithm falls back to pure sub‑gradient descent (the previous baseline).

The code respects the global ``deadline`` (budget seconds) and prints
progress information.
"""

import time
import numpy as np

# ----------------------------------------------------------------------
# Simplex projection (Euclidean) – used after every gradient step.
# ----------------------------------------------------------------------
def _simplex_projection(v):
    """Project a vector onto the probability simplex {x≥0, Σx = 1}."""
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


# ----------------------------------------------------------------------
# Optional SciPy imports (LP refinement).  If missing we simply skip the
# LP phase – the algorithm still works (sub‑gradient only).
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    from scipy.sparse import diags
    _HAS_SCIPY = True
except Exception:      # pragma: no cover
    _HAS_SCIPY = False


# ----------------------------------------------------------------------
# Stage 1: projected sub‑gradient descent.
# ----------------------------------------------------------------------
def _subgradient_phase(a, deadline,
                       max_iters=4000,
                       eta0=0.5,
                       stagnation_patience=250,
                       perturb_strength=0.02):
    """Run a short sub‑gradient descent on the simplex.

    Returns the best point found (array) and its evaluation score.
    """
    n = len(a)
    best_a = a.copy()
    best_score = evaluate_sequence(a.tolist())
    no_improve = 0

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        # convolution and worst index
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        # sub‑gradient of the worst term
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        # step with diminishing step size and projection
        eta = eta0 / np.sqrt(it + 1.0)
        a_next = _simplex_projection(a - eta * g)

        # evaluate
        cur_score = evaluate_sequence(a_next.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_a = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_next

        # occasional random kick when we seem stuck
        if no_improve >= stagnation_patience:
            delta = perturb_strength * (np.random.rand(n) - 0.5)
            a = _simplex_projection(a + delta)
            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score:
                best_score = cur_score
                best_a = a.copy()
            no_improve = 0

        # early stop if we already beat the target
        if best_score < 1.503:
            break

    return best_a, best_score


# ----------------------------------------------------------------------
# Stage 2: LP based refinement (only if SciPy is available).
# ----------------------------------------------------------------------
def _lp_refinement_phase(a, deadline,
                         max_iters=100,
                         alphas=(0.5, 0.3, 0.2, 0.1, 0.05),
                         stagnation_patience=8,
                         perturb_strength=0.02):
    """Perform a few LP‑driven mixing steps.

    Returns the best point seen and its score.
    """
    if not _HAS_SCIPY:
        return a, evaluate_sequence(a.tolist())

    n = len(a)
    best_a = a.copy()
    best_score = evaluate_sequence(a.tolist())
    no_improve = 0

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        # current peak of the self‑convolution
        conv = np.convolve(a, a)
        M = conv.max()

        # Build the (2n‑1) × n convolution matrix of ``a``.
        # Each column j contains ``a`` on the diagonal with offset j.
        A_ub = diags([a] * n, np.arange(n), shape=(2 * n - 1, n), format='csc')
        b_ub = np.full(2 * n - 1, M, dtype=float)

        # maximise Σ b  → minimise –Σ b
        c_vec = -np.ones(n, dtype=float)

        # Solve the LP
        res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub,
                      bounds=[(0, None)] * n,
                      method='highs',
                      options={'presolve': True})
        if res.status != 0:   # infeasible or other failure
            break

        b_opt = res.x
        if b_opt.sum() <= 1e-12:
            break

        # Normalise the LP solution to the simplex
        g = b_opt / b_opt.sum()

        improved = False
        for alpha in alphas:
            new_a = (1.0 - alpha) * a + alpha * g
            new_a = np.maximum(new_a, 0.0)
            s = new_a.sum()
            if s == 0.0:
                continue
            new_a /= s
            score = evaluate_sequence(new_a.tolist())
            if score < best_score - 1e-12:
                a = new_a
                best_a = a.copy()
                best_score = score
                improved = True
                no_improve = 0
                break

        if not improved:
            no_improve += 1

        # random perturbation if we have stagnated
        if no_improve >= stagnation_patience:
            delta = perturb_strength * (np.random.rand(n) - 0.5)
            a = _simplex_projection(a + delta)
            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score:
                best_score = cur_score
                best_a = a.copy()
            no_improve = 0

        # early stop
        if best_score < 1.503:
            break

    return best_a, best_score


# ----------------------------------------------------------------------
# Core optimisation for a single length.
# ----------------------------------------------------------------------
def _optimise_length(n, deadline):
    """Run several restarts (sub‑gradient + optional LP) for a fixed n."""
    overall_best_seq = None
    overall_best_score = float('inf')

    # Small collection of initial points (uniform, random, possibly previous best)
    init_points = []

    # uniform
    init_points.append(np.full(n, 1.0 / n))

    # random Dirichlet
    rnd = np.random.rand(n)
    rnd /= rnd.sum()
    init_points.append(rnd)

    # if a previous global solution exists, reuse it (trim or pad)
    try:
        prev = np.array(height_sequence_1, dtype=float)
        if prev.shape[0] >= n:
            tmp = prev[:n]
        else:
            tmp = np.concatenate([prev, np.zeros(n - prev.shape[0])])
        if tmp.sum() > 0:
            tmp = tmp / tmp.sum()
            init_points.append(tmp)
    except NameError:
        pass

    # each restart gets its own budget (roughly equal share)
    for a0 in init_points:
        if time.time() >= deadline:
            break

        # ------- sub‑gradient burn‑in -------
        a, score = _subgradient_phase(a0.copy(), deadline)

        # ------- LP refinement -------
        a, score = _lp_refinement_phase(a, deadline)

        if score < overall_best_score:
            overall_best_score = score
            overall_best_seq = a.copy()
            print(f"[n={n}] new best score {overall_best_score:.6f}")

        # early exit if we have already crossed the target
        if overall_best_score < 1.503:
            break

    return overall_best_seq, overall_best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises
    ``2·n·max(conv(a,a)) / (sum(a)**2)``.

    The routine tries a few problem sizes, uses a hybrid
    sub‑gradient / LP optimisation and returns the best sequence found.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # margin for safety

    # lengths to explore – larger lengths give more flexibility but cost more
    lengths = [500, 1000, 1500, 2000]

    overall_best_seq = None
    overall_best_score = float('inf')

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"=== Optimising length {n} ===")
        seq, score = _optimise_length(n, deadline)
        if seq is None:
            continue
        print(f"Finished length {n}: best score = {score:.6f}")
        if score < overall_best_score:
            overall_best_score = score
            overall_best_seq = seq.copy()

        if overall_best_score < 1.503:
            print("Target reached – stopping early.")
            break

    # fallback: uniform distribution if nothing succeeded
    if overall_best_seq is None:
        n = 200
        overall_best_seq = np.full(n, 1.0 / n)

    print(f"Overall best score: {overall_best_score:.6f} (length {len(overall_best_seq)})")
    return overall_best_seq.tolist()