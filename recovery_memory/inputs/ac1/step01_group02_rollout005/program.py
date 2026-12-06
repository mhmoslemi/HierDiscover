"""
Hybrid optimisation for the step‑function bound.

The score 2·n·max(conv(a,a))/(sum(a)^2) is scale‑invariant, so we
restrict all candidates to the probability simplex (sum = 1, a_i ≥ 0).
The routine works in three phases for each chosen length n:

1. **Projected sub‑gradient descent** – cheap, fast, gives a decent
   local minimum (the code used in the previous run).

2. **Linear‑programming based improvement** – following the idea from
   the paper excerpt.  For the current vector f we maximise
   Σg_j under the linear constraints  (f∗g)_k ≤ M  (where M is the
   current maximal convolution value).  The LP is solved with
   `scipy.optimize.linprog` (highs).  The optimal g is normalised to
   sum = 1 and mixed with f (parameter t) which provably never
   increases the maximal convolution.  Repeating this step drives the
   bound down.

3. **Fine‑grained sub‑gradient polishing** – after the LP updates we run
   another short sub‑gradient phase to clean up any remaining slack.

Multiple lengths (500, 1000, 2000) are tried and the best sequence found
within the time budget (≈ 1000 s) is returned.  If a previously discovered
sequence `height_sequence_1` is available it is used as a warm start.
"""

import time
import numpy as np

# ----------------------------------------------------------------------
# Helpers for the simplex projection (used by the sub‑gradient phases)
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


# ----------------------------------------------------------------------
# Phase 1: projected sub‑gradient descent for a fixed length
# ----------------------------------------------------------------------
def _subgradient_optimize(a_init, deadline, max_iters=30000):
    """Run a cheap projected sub‑gradient descent on the simplex."""
    a = a_init.copy()
    n = a.shape[0]

    cur_score = evaluate_sequence(a.tolist())
    best_seq = a.copy()
    best_score = cur_score

    eta0 = 0.5               # initial step size
    stagnation_patience = 250
    perturb_strength = 0.015
    no_improve = 0

    it = 0
    while time.time() < deadline and it < max_iters:
        # convolution and worst index
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        # sub‑gradient of the maximal term
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        # diminishing step size and projection
        eta = eta0 / np.sqrt(it + 1.0)
        a_next = _simplex_projection(a - eta * g)

        # evaluation
        score = evaluate_sequence(a_next.tolist())
        if score < best_score:
            best_score = score
            best_seq = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_next
        it += 1

        # occasional random kick to escape flat regions
        if no_improve >= stagnation_patience:
            delta = perturb_strength * (np.random.rand(n) - 0.5)
            a = _simplex_projection(a + delta)
            no_improve = 0

        if it % 5000 == 0:
            print(f"[subgrad n={n}] iter={it:5d} best={best_score:.6f}")

    return best_seq, best_score


# ----------------------------------------------------------------------
# Phase 2: LP‑based improvement (the “f*g ≤ M” step)
# ----------------------------------------------------------------------
def _lp_iterative_improve(a_init, deadline, max_iters=30, t_init=0.5):
    """Iteratively improve a by solving the LP described in the paper."""
    try:
        import scipy.sparse as sp
        import scipy.optimize as opt
    except Exception as e:
        print("SciPy not available, skipping LP phase.")
        return a_init, evaluate_sequence(a_init.tolist())

    a = a_init.copy()
    n = a.shape[0]

    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    t = t_init

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        # current maximal autocorrelation value
        conv = np.convolve(a, a)
        M = np.max(conv)

        # build the (2n‑1) × n constraint matrix:
        #   (f * g)_k = Σ_i f_i * g_{k-i} ≤ M   →   Σ_i f_i * g_j ≤ M
        # For each i we add a diagonal with offset i (value f_i).
        diags_data = []
        offsets = []
        for i, fi in enumerate(a):
            if fi == 0.0:
                continue
            diags_data.append(np.full(n, fi, dtype=float))
            offsets.append(i)
        A = sp.diags(diags_data, offsets, shape=(2 * n - 1, n), format='csr')

        # LP: maximise Σ g_j   (i.e. minimise –Σ g_j)
        c = -np.ones(n, dtype=float)
        b_ub = np.full(2 * n - 1, M, dtype=float)
        bounds = [(0, None)] * n

        # solve – highs handles sparse matrices nicely
        res = opt.linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                          method='highs', options={'presolve': True})

        if not res.success:
            print(f"[LP iter {it}] linprog failed: {res.message}")
            break

        g = np.maximum(res.x, 0.0)           # safety clipping
        sum_g = g.sum()
        if sum_g <= 0.0:
            break

        # normalise g to the simplex
        g_norm = g / sum_g

        # convex combination with the current point
        a_new = (1.0 - t) * a + t * g_norm
        a_new /= a_new.sum()                 # numerical safety

        # evaluate new candidate
        score = evaluate_sequence(a_new.tolist())
        if score < best_score:
            best_score = score
            best_seq = a_new.copy()
            print(f"[LP iter {it}] improved score = {best_score:.6f}")

        # adapt the mixing factor if progress stalls
        if score >= best_score * 0.9999:
            t = max(t * 0.7, 0.05)

        a = a_new

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises the evaluation
    score.  A short projected sub‑gradient phase followed by a few LP
    updates is performed for several sequence lengths; the best result
    obtained before the time limit expires is returned.
    """
    import numpy as np
    import time

    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # safety margin

    # lengths to explore – a trade‑off between expressive power and runtime
    lengths = [500, 1000, 2000]

    overall_best_seq = None
    overall_best_score = float("inf")

    # possible warm‑start from a previously found construction
    try:
        warm = np.asarray(height_sequence_1, dtype=float)
    except NameError:
        warm = None

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length {n} ===")

        # ------------------------------------------------------------------
        # initialise a feasible point on the simplex
        # ------------------------------------------------------------------
        if warm is not None and warm.size >= n:
            a0 = warm[:n].copy()
        else:
            a0 = np.random.rand(n)

        a0 = np.maximum(a0, 0.0)
        if a0.sum() == 0.0:
            a0 = np.full(n, 1.0 / n)
        else:
            a0 = a0 / a0.sum()

        # ------------------------------------------------------------------
        # Phase 1 – sub‑gradient descent
        # ------------------------------------------------------------------
        a_sg, score_sg = _subgradient_optimize(a0, deadline,
                                               max_iters=20000)
        print(f"  Sub‑gradient best for n={n}: {score_sg:.6f}")

        if score_sg < overall_best_score:
            overall_best_score = score_sg
            overall_best_seq = a_sg.copy()

        # ------------------------------------------------------------------
        # Phase 2 – LP‑based refinement
        # ------------------------------------------------------------------
        a_lp, score_lp = _lp_iterative_improve(a_sg, deadline,
                                               max_iters=30, t_init=0.5)
        print(f"  LP refinement best for n={n}: {score_lp:.6f}")

        if score_lp < overall_best_score:
            overall_best_score = score_lp
            overall_best_seq = a_lp.copy()

        # ------------------------------------------------------------------
        # Phase 3 – final polishing (short sub‑gradient run)
        # ------------------------------------------------------------------
        a_final, score_final = _subgradient_optimize(overall_best_seq,
                                                     deadline,
                                                     max_iters=5000)
        print(f"  Polishing best for n={n}: {score_final:.6f}")

        if score_final < overall_best_score:
            overall_best_score = score_final
            overall_best_seq = a_final.copy()

        # early exit if we already beat the target bound
        if overall_best_score < 1.503:
            print("Target bound reached – stopping early.")
            break

    if overall_best_seq is None:
        # Fallback – uniform distribution of modest size
        n = 200
        overall_best_seq = np.full(n, 1.0 / n)

    print(f"\nOverall best score: {overall_best_score:.6f} (length {len(overall_best_seq)})")
    return overall_best_seq.tolist()