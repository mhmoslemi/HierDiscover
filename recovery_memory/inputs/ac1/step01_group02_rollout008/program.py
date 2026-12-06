"""
Propose a low‑score step‑function using a hybrid of sub‑gradient descent
and a linear‑programming refinement.

* Stage 1 – fast projected sub‑gradient descent (the same idea as the
  previous baseline) to obtain a good starting shape.
* Stage 2 – for the current shape `a` solve the LP

      max   Σ b_i
      s.t.  (a * b)[k] ≤ M   ∀k ,   b_i ≥ 0

  where `M = max(a * a)`.  The LP finds a direction that can increase the
  total mass while keeping the worst convolution value ≤ M.
  We then move a little towards the normalised LP solution
  `g = b / Σb`.  Repeating this step (with a decreasing step size)
  steadily pushes the maximal convolution down.

The loop stops when the time budget expires or when the LP can no longer
increase the mass (`Σb ≤ 1`).  The best sequence seen is returned.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v):
    """Project a vector onto the simplex {x | x_i ≥ 0, Σx_i = 1}."""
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
# Sub‑gradient descent on the simplex (quick exploration)
# ----------------------------------------------------------------------
def _subgrad_optimize(a, deadline, max_iters=15000):
    """Projected sub‑gradient descent on the objective."""
    n = len(a)
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    it = 0
    eta0 = 0.5
    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        # gradient of the maximal convolution entry
        g = np.zeros_like(a)
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g[mask] = 2.0 * a[j[mask]]

        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * g
        a_next = _simplex_projection(a_next)

        score = evaluate_sequence(a_next.tolist())
        if score < best_score:
            best_score = score
            best_seq = a_next.copy()
            # occasional progress report
            print(f"[subgrad] iter={it:5d} new best={best_score:.6f}")

        a = a_next
        it += 1
    return best_seq, best_score


# ----------------------------------------------------------------------
# Build the convolution matrix A such that (a * x)[k] = (A x)[k]
# ----------------------------------------------------------------------
def _build_conv_matrix(a):
    """Return dense matrix A where A @ x = a * x (full convolution)."""
    n = len(a)
    m = 2 * n - 1
    A = np.zeros((m, n), dtype=np.float64)
    for i, ai in enumerate(a):
        A[i:i + n, i] = ai
    return A


# ----------------------------------------------------------------------
# Linear‑programming refinement
# ----------------------------------------------------------------------
def _lp_refine(a, deadline, max_iter=30, init_step=0.25):
    """
    Perform the LP‑based refinement described in the statement.
    Returns the best sequence and its score.
    """
    n = len(a)
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    step = init_step
    iter_cnt = 0

    while time.time() < deadline and iter_cnt < max_iter:
        # 1) current worst convolution value
        conv = np.convolve(a, a)
        M = float(conv.max())

        # 2) build linear program A b ≤ M
        A = _build_conv_matrix(a)                     # (2n‑1) × n
        b_ub = np.full(A.shape[0], M)

        # 3) solve: max Σ b_i  ⇔  min (−1⋅b)
        c = -np.ones(n, dtype=np.float64)
        bounds = [(0, None)] * n

        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})

        if not res.success:
            # LP failed – try a tiny random kick and continue
            a = _simplex_projection(a + 0.01 * (np.random.rand(n) - 0.5))
            continue

        b = res.x
        sum_b = b.sum()

        # 4) if the LP cannot increase the mass, we are stuck
        if sum_b <= 1.000001:
            # small perturbation to escape a potential flat region
            a = _simplex_projection(a + 0.01 * (np.random.rand(n) - 0.5))
            continue

        # Candidate direction (normalised to keep Σ=1)
        g = b / sum_b

        # 5) blended update
        a_new = (1.0 - step) * a + step * g
        a_new = _simplex_projection(a_new)

        # 6) evaluate
        score = evaluate_sequence(a_new.tolist())
        if score < best_score:
            best_score = score
            best_seq = a_new.copy()
            print(f"[LP] iter={iter_cnt:2d} step={step:.3f} score={best_score:.6f}")

        a = a_new
        # slowly decay the step size to stabilise
        step = max(0.02, step * 0.96)
        iter_cnt += 1

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a non‑negative height sequence that minimises

        2·n·max(conv(a,a)) / (sum(a)^2)

    The method combines a quick sub‑gradient search with a small number of
    LP‑based refinement steps.  It respects the global time budget.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + float(budget_s) - 0.5   # safety margin

    # ------------------------------------------------------------------
    # 1) initialise – use the previously discovered sequence if available
    # ------------------------------------------------------------------
    try:
        init = np.array(height_sequence_1, dtype=float)
        print("[init] Using provided height_sequence_1")
    except Exception:
        # fallback: random Dirichlet vector of length 2000
        n0 = 2000
        init = np.random.rand(n0)
        print("[init] No external sequence – using random start")

    init = np.maximum(init, 0.0)
    if init.sum() < 1e-12:
        init = np.full_like(init, 1.0 / init.size)
    else:
        init = init / init.sum()                     # normalise to the simplex

    # ------------------------------------------------------------------
    # 2) quick projected sub‑gradient optimisation (short budget)
    # ------------------------------------------------------------------
    subgrad_deadline = min(deadline, time.time() + 0.35 * budget_s)
    a, cur_score = _subgrad_optimize(init, subgrad_deadline)
    best_seq = a.copy()
    best_score = cur_score
    print(f"[stage‑1] Sub‑gradient best score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # 3) LP‑based refinement (uses remaining time)
    # ------------------------------------------------------------------
    if time.time() < deadline:
        a, refined_score = _lp_refine(best_seq, deadline,
                                      max_iter=40, init_step=0.25)
        if refined_score < best_score:
            best_seq = a.copy()
            best_score = refined_score
            print(f"[stage‑2] LP refinement improved to {best_score:.6f}")

    # ------------------------------------------------------------------
    # 4) final sanity check – ensure sum≥0.01 (evaluate_sequence does it)
    # ------------------------------------------------------------------
    # The evaluator already clips negatives and caps at 1000, but we keep
    # the sequence on the simplex for safety.
    best_seq = _simplex_projection(best_seq)

    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[final] Best score returned = {final_score:.6f} (length {len(best_seq)})")
    return best_seq.tolist()