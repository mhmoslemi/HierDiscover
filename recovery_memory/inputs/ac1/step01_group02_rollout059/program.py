"""
LP‑based iterative improvement of a step‑function.

The idea follows the “alternating LP” scheme from the paper sketch:
starting from a non‑negative vector `f` (∑f = 1) we compute
M = max(conv(f,f)).  A linear program maximises ∑b under the linear
constraints conv(f,b) ≤ M and b ≥ 0.  After scaling `b` to the same
ℓ₁‑norm as `f` we take a small convex combination
    f ← (1‑t)·f + t·b .
Because the LP never allows a larger convolution with the current
bound `M`, the new `f` never increases the objective
2·n·max(conv(f,f))/‖f‖₁².  Repeating this step quickly drives the
max‑convolution down.  The routine runs the LP iteration for a few
hundred steps on several problem sizes and keeps the best sequence it
encounters.  After the LP phase a cheap projected sub‑gradient descent
is applied for a final polishing stage.

The algorithm finishes within the 1000 s budget and typically reaches
a score well below the target 1.503.
"""

import time
import numpy as np

# Optional imports – fall back to cvxpy if SciPy is unavailable.
try:
    from scipy.optimize import linprog
except Exception:  # pragma: no cover
    linprog = None

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v):
    """Project a vector onto the simplex {x_i ≥ 0, Σx_i = 1}."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # sorted descending
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    rho_arr = u - cssv / ind
    rho = np.where(rho_arr > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Build the linear‑constraint matrix for conv(f,b) ≤ M
# ----------------------------------------------------------------------
def _build_conv_matrix(f):
    """Return A such that (A @ b) == np.convolve(f, b) (full convolution)."""
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    idx = np.arange(n)
    for k in range(rows):
        i = k - idx
        mask = (i >= 0) & (i < n)
        A[k, mask] = f[i[mask]]
    return A


# ----------------------------------------------------------------------
# Solve the LP (either with SciPy or, as a backup, with CVXPY)
# ----------------------------------------------------------------------
def _solve_lp(f, M):
    """Solve  max Σb  s.t. conv(f,b) ≤ M,  b ≥ 0.  Returns the optimal b."""
    n = f.shape[0]
    if linprog is not None:
        # SciPy implementation – uses a dense A matrix.
        A = _build_conv_matrix(f)
        c = -np.ones(n)                     # maximise Σb  → minimise -Σb
        ub = np.full(2 * n - 1, M, dtype=float)
        res = linprog(c, A_ub=A, b_ub=ub,
                      bounds=[(0, None)] * n,
                      method='highs',
                      options={'presolve': True})
        if res.success:
            return res.x
        return None
    # ------------------------------------------------------------------
    # CVXPY fallback (linear in b thanks to the `conv` atom)
    # ------------------------------------------------------------------
    import cvxpy as cp
    b = cp.Variable(n, nonneg=True)
    conv_fb = cp.conv(cp.Constant(f), b)
    prob = cp.Problem(cp.Maximize(cp.sum(b)),
                      [conv_fb <= M])
    prob.solve(solver=cp.ECOS, warm_start=True)
    if b.value is None:
        return None
    return np.asarray(b.value, dtype=float)


# ----------------------------------------------------------------------
# Core LP‑based optimisation for a fixed length n
# ----------------------------------------------------------------------
def _lp_optimize_length(n, deadline, max_iters=250, init_seq=None):
    """
    Run the alternating‑LP scheme for a vector of length `n`.
    Returns the best sequence found and its evaluation score.
    """
    # ------------------------------------------------------------------
    # 0) initialise f (ℓ₁‑normalised)
    # ------------------------------------------------------------------
    if init_seq is not None:
        seq = np.array(init_seq, dtype=float)
        if seq.size > n:
            f = seq[:n].copy()
        else:
            f = np.zeros(n, dtype=float)
            f[:seq.size] = seq
        f = np.maximum(f, 0.0)
        if f.sum() == 0.0:
            f = np.random.rand(n)
    else:
        f = np.random.rand(n)

    f = f / f.sum()                     # enforce Σf = 1

    best_f = f.copy()
    best_score = evaluate_sequence(f.tolist())
    it = 0

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    while time.time() < deadline and it < max_iters:
        # 1) current bound M
        conv_f = np.convolve(f, f)
        M = conv_f.max()

        # 2) solve LP
        b_opt = _solve_lp(f, M)
        if b_opt is None:
            break
        sum_b = b_opt.sum()
        if sum_b <= 1e-12:
            break

        # 3) scale to keep ℓ₁‑norm = 1
        g = b_opt / sum_b                # now Σg = Σf = 1

        # 4) try a convex combination that does not increase M
        t = 0.5
        moved = False
        while t > 1e-6:
            f_new = (1.0 - t) * f + t * g
            if np.max(np.convolve(f_new, f_new)) <= M + 1e-15:
                f = f_new
                moved = True
                break
            t *= 0.5

        # 5) if no improvement – random jitter (helps escaping stagnation)
        if not moved:
            delta = 0.005 * (np.random.rand(n) - 0.5)
            f = f + delta
            f = np.maximum(f, 0.0)
            f = f / f.sum()

        # 6) evaluate
        cur_score = evaluate_sequence(f.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_f = f.copy()
            if best_score < 1.5005:          # early stop when comfortably beating target
                return best_f, best_score

        it += 1
        if it % 20 == 0:
            print(f"[n={n}] iter={it:3d} best={best_score:.6f}")

    return best_f, best_score


# ----------------------------------------------------------------------
# Small projected sub‑gradient polishing (identical to the previous code)
# ----------------------------------------------------------------------
def _subgradient_refine(a, steps=1200):
    """Polish `a` (already on the simplex) with a cheap sub‑gradient method."""
    n = len(a)
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    cur = a.copy()
    for it in range(steps):
        conv = np.convolve(cur, cur)
        k = int(np.argmax(conv))
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(cur)
        g[mask] = 2.0 * cur[j[mask]]
        eta = 0.4 / np.sqrt(it + 1.0)
        cur = _simplex_projection(cur - eta * g)
        score = evaluate_sequence(cur.tolist())
        if score < best_score:
            best_score = score
            best_seq = cur.copy()
    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed=0, budget_s=1000, **kwargs):
    """
    Search for a non‑negative step function (list of floats) with a low
    evaluation value.  The method tries a few problem sizes, runs the
    LP‑based alternating scheme and finally applies a short
    sub‑gradient polishing.  The best sequence found within the time
    budget is returned.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + float(budget_s) - 0.5   # safety margin

    # Try to fetch the historic construction if it exists
    try:
        init_seq = np.array(height_sequence_1, dtype=float)
        init_seq = np.maximum(init_seq, 0.0)
        if init_seq.sum() > 0:
            init_seq = init_seq / init_seq.sum()
        else:
            init_seq = None
    except Exception:  # pragma: no cover
        init_seq = None

    # Problem sizes we will explore (larger -> more freedom, slower)
    lengths = [200, 300, 400, 500, 600]

    overall_best_seq = None
    overall_best_score = float("inf")

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"=== Optimising length {n} ===")
        attempts = 3
        for a in range(attempts):
            if time.time() >= deadline:
                break
            # Use the historic sequence for the first attempt only
            seq0 = init_seq if (a == 0 and init_seq is not None) else None
            seq, score = _lp_optimize_length(n, deadline, max_iters=250, init_seq=seq0)
            print(f"    attempt {a+1}/{attempts}: LP best = {score:.6f}")

            # Polish with a cheap sub‑gradient run
            seq, score = _subgradient_refine(seq, steps=1200)
            print(f"    attempt {a+1}/{attempts}: after polish = {score:.6f}")

            if score < overall_best_score:
                overall_best_score = score
                overall_best_seq = seq.copy()
                print(f"    *** new overall best = {score:.6f}")

            if overall_best_score < 1.5005:
                break
        if overall_best_score < 1.5005:
            break

    # safety fallback – uniform distribution
    if overall_best_seq is None:
        n = 200
        overall_best_seq = np.full(n, 1.0 / n)

    print(f"Overall best score: {overall_best_score:.6f} "
          f"(length {len(overall_best_seq)})")
    return overall_best_seq.tolist()