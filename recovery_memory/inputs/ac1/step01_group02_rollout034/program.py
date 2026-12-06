"""
Propose a step‑function (non‑negative list) with a low value of

    2·n·max(conv(a,a)) / (sum(a)**2)

The algorithm is a two‑stage meta‑heuristic:

1️⃣  **Fast projected sub‑gradient descent** on the probability simplex.
    Momentum and a simple learning‑rate schedule are used,
    plus occasional random kicks to escape plateaus.

2️⃣  **Linear‑program refinement** – for the current sequence `a`
    we solve  

        maximize   Σ g_i
        subject to  (a * g)_k ≤ M    for every k,
                    g_i ≥ 0,

    where `M = max(conv(a,a))`.  The LP pushes mass into positions
    that do not increase the worst convolution value.
    The solution `g` is normalised to sum 1 and mixed with `a`
    (convex combination) which provably does not increase `M`.
    A few such mixing steps give a strong “clean‑up”.

The whole search runs for the allowed wall‑clock budget (≤ 1000 s),
trying several lengths (2000, 3000, 4000) and many random restarts.
The best sequence found so far is returned.
"""

import time
import numpy as np
from scipy.sparse import diags
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v):
    """Project vector v onto the simplex {x | x_i ≥ 0, sum x_i = 1}."""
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
# Fast convolution via FFT (real‑valued, linear convolution)
# ----------------------------------------------------------------------
def _conv_fft(a):
    """Return the linear convolution a * a using FFT (real rfft)."""
    n = a.shape[0]
    # size = next power of two ≥ 2*n-1
    L = 1 << ((2 * n - 1).bit_length())
    fa = np.fft.rfft(a, L)
    conv = np.fft.irfft(fa * fa, L)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
# Sub‑gradient descent with momentum on the simplex
# ----------------------------------------------------------------------
def _subgradient_optimize(a0, deadline, max_iters=5000, n=None):
    """Run a momentum sub‑gradient descent starting from a0."""
    if n is None:
        n = a0.shape[0]
    a = a0.copy()
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    v = np.zeros_like(a)          # momentum term
    beta = 0.9                    # momentum decay
    eta0 = 0.8                    # initial step size
    stagnation = 0
    for it in range(max_iters):
        if time.time() >= deadline:
            break

        # convolution and worst index
        conv = _conv_fft(a)
        k = int(conv.argmax())

        # sub‑gradient of the worst term
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        # momentum update and projected step
        v = beta * v + (1 - beta) * g
        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * v
        a_next = _simplex_projection(a_next)

        # evaluate
        score = evaluate_sequence(a_next.tolist())
        if score < best_score - 1e-12:
            best_score = score
            best_seq = a_next.copy()
            stagnation = 0
        else:
            stagnation += 1

        a = a_next

        # occasional random kick to leave flat regions
        if stagnation >= 200:
            delta = 0.02 * (np.random.rand(n) - 0.5)
            a = a + delta
            a = _simplex_projection(a)
            stagnation = 0

        # progress report
        if it % 2000 == 0:
            print(f"[subgrad n={n}] iter={it:5d} cur={score:.6f} best={best_score:.6f}")
    return best_seq, best_score


# ----------------------------------------------------------------------
# Linear‑program refinement (Frank‑Wolfe style)
# ----------------------------------------------------------------------
def _lp_refine(a, deadline, max_iters=30, mix=0.2):
    """
    Improve `a` by repeatedly solving the LP
        max Σ g_i   s.t. (a * g)_k ≤ M  ∀k,  g ≥ 0
    and mixing the solution back into `a`.
    """
    n = a.shape[0]
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        conv = _conv_fft(a)
        M = conv.max()

        # Build the Toeplitz constraint matrix A_{k,i} = a_{k-i}
        # (each column i is a placed on the diagonal shifted by i)
        A = diags([a] * n, np.arange(n), shape=(2 * n - 1, n), format="csr")
        b = np.full(2 * n - 1, M, dtype=float)

        # linprog minimises; maximise Σ g_i  ⇔ minimise −Σ g_i
        c = -np.ones(n)

        res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None),
                      method="highs", options={"presolve": True})
        if not res.success:
            # if LP fails, fall back to a small random perturbation
            print(f"[lp] iteration {it}: LP failed ({res.message}) – aborting refinement")
            break

        g = res.x
        sum_g = g.sum()
        if sum_g == 0:
            break
        g = g / sum_g                     # renormalise to sum‑1

        # convex combination (mixing)
        a = (1.0 - mix) * a + mix * g
        a = _simplex_projection(a)        # safety projection

        score = evaluate_sequence(a.tolist())
        if score < best_score - 1e-12:
            best_score = score
            best_seq = a.copy()

        # optional quick termination if improvement stalls
        if it % 5 == 0:
            print(f"[lp n={n}] iter={it:2d} cur={score:.6f} best={best_score:.6f}")

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises the evaluation
    score.  Multiple lengths and random restarts are explored within the
    prescribed time budget.  The best sequence obtained is returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # safety margin

    # ------------------------------------------------------------------
    # Determine which lengths to try – longer sequences give more freedom
    # but are a bit slower.  2000 is the previous best, we also explore
    # 3000 and 4000.
    # ------------------------------------------------------------------
    lengths = [2000, 3000, 4000]

    # If a historic construction is present, keep it as a possible start.
    try:
        historic = np.array(height_sequence_1, dtype=float)
        historic = np.maximum(historic, 0.0)
        historic = historic / historic.sum()
    except Exception:
        historic = None

    overall_best_seq = None
    overall_best_score = float("inf")

    for n in lengths:
        # allocate roughly equal time slices to each length
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        # try a few restarts – each takes ≈ 10‑30 s depending on n
        max_attempts = max(1, int(remaining // 25))
        print(f"\n=== Optimising length {n} (up to {max_attempts} attempts) ===")

        for attempt in range(max_attempts):
            if time.time() >= deadline:
                break

            # ----------- initial point ---------------------------------
            if historic is not None and historic.size == n:
                a0 = historic * 0.9 + 0.1 * np.random.rand(n)
                a0 = np.maximum(a0, 0.0)
                a0 = a0 / a0.sum()
            else:
                # sparse Dirichlet (alpha < 1) gives many near‑zero entries
                alpha = 0.2
                a0 = np.random.dirichlet(np.full(n, alpha))

            # ----------- sub‑gradient phase ----------------------------
            seq_sg, score_sg = _subgradient_optimize(a0, deadline,
                                                     max_iters=8000, n=n)

            # ----------- linear‑program refinement --------------------
            seq_ref, score_ref = _lp_refine(seq_sg, deadline,
                                            max_iters=30, mix=0.2)

            # ----------- bookkeeping ----------------------------------
            if score_ref < overall_best_score:
                overall_best_score = score_ref
                overall_best_seq = seq_ref.copy()
                print(f"*** New overall best: {overall_best_score:.6f} "
                      f"(length {n}, attempt {attempt}) ***")

            # early exit if we already beat the target score
            if overall_best_score < 1.503:
                print("Target reached – stopping search.")
                break

        if overall_best_score < 1.503:
            break

    # ------------------------------------------------------------------
    # Fallback – should never happen but guards against an empty result.
    # ------------------------------------------------------------------
    if overall_best_seq is None:
        n = 2000
        overall_best_seq = np.full(n, 1.0 / n)

    print(f"\nOverall best score: {overall_best_score:.6f} "
          f"with length {len(overall_best_seq)}")
    return overall_best_seq.tolist()