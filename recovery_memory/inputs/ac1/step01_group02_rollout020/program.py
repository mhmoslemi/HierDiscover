"""
Heuristic optimiser for the convolution‑peak objective.

The objective 2·n·max(conv(a,a)) / (sum(a)^2) is invariant to scaling,
so the algorithm works on the probability simplex (sum = 1,
a_i ≥ 0).

Main idea (Frank‑Wolfe style):
    * Let f be the current sequence and M = max(conv(f,f)).
    * Solve the linear programme
          maximise   1ᵀ b
          subject to conv(f,b) ≤ M ,  b ≥ 0 .
      The LP pushes mass into the positions where f is small while keeping
      the convolution bound intact.
    * Normalise the LP solution to the simplex (g = b / sum(b)).
    * Replace f by a convex combination (1‑t)·f + t·g.
      A tiny line‑search over a few values of t picks the combination that
      yields the smallest new maximal convolution.
    * Repeat until the bound stops decreasing or the time budget runs out.

If SciPy is unavailable or the LP cannot be solved, the routine falls back
to the projected sub‑gradient descent that was used previously (it already
reaches ≈ 1.54).  Several sequence lengths and random restarts are tried;
the best sequence found is returned.
"""

import time
import numpy as np

# ----------------------------------------------------------------------
# optional SciPy import – the LP based optimiser uses it
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    SCIPY_AVAILABLE = True
except Exception:               # pragma: no cover
    SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> float:
    """Maximum entry of the discrete self‑convolution a*a."""
    return np.convolve(a, a).max()


def _simplex_projection(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of a vector onto the probability simplex."""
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
    return np.maximum(v - theta, 0.0)


def _solve_lp_max_sum(f: np.ndarray, M: float):
    """
    Solve  max 1ᵀb  s.t.  conv(f,b) ≤ M , b ≥ 0.
    Returns the optimal b (numpy array) or None if the solver fails.
    """
    n = f.shape[0]
    L = 2 * n - 1

    # Build the convolution matrix A where   (A b)_k = (f*b)_k .
    # Column j of A contains the vector f placed starting at row j.
    A = np.zeros((L, n), dtype=np.float64)
    for j in range(n):
        A[j:j + n, j] = f

    b_ub = np.full(L, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)           # minimise -sum(b)  <=> maximise sum(b)

    # HiGHS (default in recent SciPy) is fast for dense medium‑size LPs.
    try:
        res = linprog(c, A_ub=A, b_ub=b_ub,
                      bounds=[(0, None)] * n,
                      method='highs')
    except Exception:  # pragma: no cover
        return None

    return res.x if res.success else None


def _line_search_mix(f: np.ndarray, g: np.ndarray, cur_M: float):
    """
    Return the convex combination (1‑t)·f + t·g (t from a short list)
    that gives the smallest maximal convolution value.
    """
    best_seq = f
    best_M = cur_M
    # Candidate mixing factors – 0 and 1 are always included in the loop
    for t in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        cand = (1.0 - t) * f + t * g
        cand_M = _max_convolution(cand)
        if cand_M < best_M - 1e-15:
            best_M = cand_M
            best_seq = cand
    return best_seq, best_M


# ----------------------------------------------------------------------
# Frank‑Wolfe optimiser (LP + mixing)
# ----------------------------------------------------------------------
def _optimize_with_fw(n: int, deadline: float):
    """
    Frank‑Wolfe style optimisation for a fixed length `n`.
    Returns a tuple (best_sequence, best_score).
    """
    # initialise with a sparse‑ish Dirichlet (shape<1) – helps exploration
    a = np.random.gamma(0.5, 1.0, size=n)
    a = a / a.sum()

    cur_M = _max_convolution(a)
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())

    iteration = 0
    while time.time() < deadline:
        if not SCIPY_AVAILABLE:
            break

        # 1) solve the LP
        b = _solve_lp_max_sum(a, cur_M)
        if b is None or b.sum() <= 0:
            break

        # 2) bring the LP solution to the simplex
        g = b / b.sum()

        # 3) line‑search mixing
        a_new, new_M = _line_search_mix(a, g, cur_M)

        # 4) evaluate
        score_new = evaluate_sequence(a_new.tolist())
        if score_new < best_score:
            best_score = score_new
            best_seq = a_new.copy()

        # 5) check for progress – if the maximal convolution did not drop,
        #    we assume we reached a (local) optimum and stop.
        if new_M >= cur_M - 1e-12:
            break

        a = a_new
        cur_M = new_M

        iteration += 1
        if iteration >= 30:          # safety cap
            break

    # ------------------------------------------------------------------
    # Refine the result with a few sub‑gradient steps (cheap and often
    # improves the bound slightly).  This is optional and only runs if
    # time permits.
    # ------------------------------------------------------------------
    if time.time() < deadline:
        a_ref, score_ref = _subgradient_refine(best_seq, deadline, max_iters=20000)
        if score_ref < best_score:
            best_seq, best_score = a_ref, score_ref

    return best_seq, best_score


# ----------------------------------------------------------------------
# Projected sub‑gradient descent (fallback / refinement)
# ----------------------------------------------------------------------
def _subgradient_refine(start_a: np.ndarray, deadline: float, max_iters: int = 20000):
    """
    Simple projected sub‑gradient descent starting from `start_a`.
    Returns (best_sequence, best_score).  The routine stops either after
    `max_iters` or when the global deadline is reached.
    """
    n = start_a.shape[0]
    a = start_a.copy()
    cur_score = evaluate_sequence(a.tolist())
    best_seq = a.copy()
    best_score = cur_score

    eta0 = 0.5
    stagnation_patience = 200
    perturb_strength = 0.015

    no_improve = 0
    it = 0

    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * g
        a_next = _simplex_projection(a_next)

        score = evaluate_sequence(a_next.tolist())
        if score < best_score:
            best_score = score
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

        it += 1

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a step‑function (non‑negative list) with a low evaluation score.
    Several sequence lengths and random restarts are tried; the best
    sequence discovered before the time budget expires is returned.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + float(budget_s) - 0.5   # small safety margin

    # Lengths we explore – they give a reasonable trade‑off between
    # expressive power and LP size.
    lengths = [500, 1000, 1500, 2000]

    overall_best_seq = None
    overall_best_score = float('inf')

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"=== Optimising length {n} ===")
        # a few independent random starts for each length
        for attempt in range(3):
            if time.time() >= deadline:
                break

            if SCIPY_AVAILABLE:
                seq, score = _optimize_with_fw(n, deadline)
            else:
                # pure sub‑gradient baseline
                seq, score = _subgradient_refine(
                    np.random.rand(n) / np.random.rand(n).sum(),
                    deadline, max_iters=50000
                )

            print(f"  attempt {attempt + 1}: score = {score:.6f}")

            if score < overall_best_score:
                overall_best_score = score
                overall_best_seq = seq.copy()
                print(f"  *** New overall best: {overall_best_score:.6f}")

            # early exit if we have already beaten the target
            if overall_best_score < 1.503:
                break
        if overall_best_score < 1.503:
            break

    # ------------------------------------------------------------------
    # Fallback: uniform distribution (should never be needed)
    # ------------------------------------------------------------------
    if overall_best_seq is None:
        n = 500
        overall_best_seq = np.full(n, 1.0 / n)

    print(f"Overall best score after search: {overall_best_score:.6f} "
          f"(length {len(overall_best_seq)})")
    return overall_best_seq.tolist()