"""
Algorithm Overview
------------------

1. **Initialisation**
   * Use the previously discovered sequence `height_sequence_1` if it exists,
     otherwise start from a random Dirichlet vector.
   * Normalise to the probability simplex (sum = 1, a_i ≥ 0).

2. **LP‑based improvement**
   * For the current sequence `f` compute `M = max(f*f)`.
   * Solve the linear programme  
        maximise   Σ g_i
        subject to g_i ≥ 0  and  (f * g)_k ≤ M  for all k
     (the convolution `f*g` is linear in `g`).
   * The optimiser `g` is scaled back to Σ g_i = 1 and mixed with `f`
     (`f ← (1‑t)f + t g ,  t = 0.5`).  The mixture keeps the sum = 1
     and, by the theory from the statement, never increases the objective.
   * The step is repeated a few times (or until the time budget runs out).

3. **Projected sub‑gradient descent**
   * Starting from the best point found by the LP phase,
     perform a classic projected sub‑gradient descent on the simplex:
       - locate the index `k` where the self‑convolution is maximal,
       - the sub‑gradient is `g_i = 2·f_{k‑i}` (zero when the index is out of range),
       - take a diminishing step and project back onto the simplex.
   * Random “kicks’’ are injected after a long streak without improvement
     to escape flat regions.

4. **Final random polishing**
   * A light random walk is performed while time permits; any improvement
     is kept.

The whole routine respects the global time budget (default 1000 s) and
returns the best non‑negative step function found.
"""

import time
import numpy as np

# ----------------------------------------------------------------------
# Optional import of the LP solver (SciPy).  If unavailable we simply
# skip the LP phase and fall back to pure gradient descent.
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog  # type: ignore
    _HAS_LINPROG = True
except Exception:  # pragma: no cover
    _HAS_LINPROG = False

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def _simplex_projection(v: np.ndarray) -> np.ndarray:
    """Project a real vector onto the simplex {x | x_i ≥ 0, Σ x_i = 1}."""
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
# Fast objective (valid because we keep Σ a_i = 1 throughout)
# ----------------------------------------------------------------------
def _fast_score(seq: np.ndarray) -> float:
    """Return 2·n·max(conv(seq,seq)) for a sequence normalised to sum = 1."""
    n = seq.shape[0]
    max_b = np.max(np.convolve(seq, seq))
    return 2.0 * n * max_b


# ----------------------------------------------------------------------
# Linear‑programming step (see the description above)
# ----------------------------------------------------------------------
def _lp_partner(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Given a current distribution `f` (sum = 1) and its maximal self‑convolution `M`,
    solve the LP that maximises Σ g_i under the constraint f*g ≤ M.
    Returns the normalised partner `g` (sum = 1) or None on failure.
    """
    n = f.shape[0]
    rows = 2 * n - 1

    # Build the constraint matrix A (dense – still modest for n ≤ 2000)
    A = np.zeros((rows, n), dtype=float)
    for j in range(n):
        A[j : j + n, j] = f  # each column is a shifted copy of f

    b = np.full(rows, M, dtype=float)
    c = -np.ones(n, dtype=float)          # maximise Σ g_i  → minimise -Σ g_i

    res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
    if not res.success:
        return None

    g0 = res.x
    sum_g0 = g0.sum()
    if sum_g0 <= 1e-12:
        return None

    # Scale back to the simplex (sum = 1).  Because the LP already guarantees sum ≥ 1,
    # the scaling factor is ≤ 1 and the constraints stay satisfied.
    g = g0 / sum_g0
    return g


# ----------------------------------------------------------------------
# LP‑driven improvement phase
# ----------------------------------------------------------------------
def _run_lp_phase(start_seq: np.ndarray, deadline: float,
                  max_iters: int = 30) -> tuple[np.ndarray, float]:
    """Iteratively apply the LP step, mixing the partner into the current sequence."""
    a = start_seq.copy()
    best_seq = a.copy()
    best_sc = _fast_score(a)
    it = 0

    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        M = conv.max()

        g = _lp_partner(a, M)
        if g is None:
            break

        # Mix with factor t = 0.5 (any 0 < t ≤ 1 works)
        t = 0.5
        a_new = (1.0 - t) * a + t * g
        a_new = np.maximum(a_new, 0.0)
        a_new /= a_new.sum()

        sc = _fast_score(a_new)
        if sc < best_sc:
            best_sc = sc
            best_seq = a_new.copy()
            print(f"[LP] iter={it:02d}  score={best_sc:.6f}")

        a = a_new
        it += 1
        if best_sc < 1.503:            # early exit once the target is passed
            break

    return best_seq, best_sc


# ----------------------------------------------------------------------
# Projected sub‑gradient descent (the method that already gave ~1.54)
# ----------------------------------------------------------------------
def _run_subgrad_phase(start_seq: np.ndarray, deadline: float,
                       max_iters: int = 20000) -> tuple[np.ndarray, float]:
    """Standard projected sub‑gradient descent on the simplex."""
    a = start_seq.copy()
    n = a.shape[0]
    best_seq = a.copy()
    best_sc = _fast_score(a)

    eta0 = 0.5
    stagnation_patience = 200
    perturb_strength = 0.01

    it = 0
    no_improve = 0

    while time.time() < deadline and it < max_iters:
        # 1) locate the worst convolution index
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        # 2) sub‑gradient of the maximal entry
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        # 3) step with diminishing size & projection
        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * g
        a_next = _simplex_projection(a_next)

        sc = _fast_score(a_next)
        if sc < best_sc:
            best_sc = sc
            best_seq = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_next
        it += 1

        # inject a small random kick after a while without improvement
        if no_improve >= stagnation_patience:
            delta = perturb_strength * (np.random.rand(n) - 0.5)
            a = a + delta
            a = _simplex_projection(a)
            no_improve = 0

        if best_sc < 1.503:                # stop once we are under the target
            break

        if it % 2000 == 0:
            print(f"[SG] iter={it:05d}  best={best_sc:.6f}")

    return best_seq, best_sc


# ----------------------------------------------------------------------
# Tiny random polishing (fallback when time is still left)
# ----------------------------------------------------------------------
def _final_random_tweak(best_seq: np.ndarray, deadline: float,
                        target: float = 1.503) -> tuple[np.ndarray, float]:
    """Very cheap random walk that keeps any improvement."""
    a = best_seq.copy()
    best_sc = _fast_score(a)
    n = a.shape[0]

    while time.time() < deadline:
        # perturb a few percent of the mass
        delta = 0.02 * (np.random.rand(n) - 0.5)
        cand = a + delta
        cand = np.maximum(cand, 0.0)
        cand /= cand.sum()

        sc = _fast_score(cand)
        if sc < best_sc:
            best_sc = sc
            a = cand
            print(f"[Rnd] improved to {best_sc:.6f}")
            if best_sc < target:
                break

    return a, best_sc


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Search for a non‑negative step function that minimises
    2·n·max(conv(a,a)) / (sum(a)^2).
    The routine combines an LP‑based refinement with projected sub‑gradient
    descent and finishes with a tiny random walk.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # keep a small safety margin

    # ------------------------------------------------------------------
    # 1) initialise – try to reuse the previously found construction
    # ------------------------------------------------------------------
    try:
        init = np.array(height_sequence_1, dtype=float).ravel()
    except Exception:
        init = None

    if init is None or init.size == 0:
        n = 2000
        init = np.random.rand(n)
    else:
        n = init.shape[0]

    # make sure we are on the simplex
    init = np.maximum(init, 0.0)
    s = init.sum()
    if s < 1e-12:
        init = np.full(n, 1.0 / n)
    else:
        init = init / s

    print(f"Initial length {n}, initial fast score = {_fast_score(init):.6f}")

    # ------------------------------------------------------------------
    # 2) LP‑based improvement (if SciPy is available)
    # ------------------------------------------------------------------
    best_seq = init.copy()
    best_sc = _fast_score(best_seq)

    if _HAS_LINPROG:
        lp_deadline = time.time() + min(200.0, (deadline - time.time()) * 0.3)
        seq_lp, sc_lp = _run_lp_phase(best_seq, lp_deadline, max_iters=30)
        if sc_lp < best_sc:
            best_sc = sc_lp
            best_seq = seq_lp.copy()
        print(f"After LP phase: best fast score = {best_sc:.6f}")

    # ------------------------------------------------------------------
    # 3) Projected sub‑gradient descent from the best point so far
    # ------------------------------------------------------------------
    if time.time() < deadline:
        seq_sg, sc_sg = _run_subgrad_phase(best_seq, deadline, max_iters=20000)
        if sc_sg < best_sc:
            best_sc = sc_sg
            best_seq = seq_sg.copy()
        print(f"After sub‑gradient phase: best fast score = {best_sc:.6f}")

    # ------------------------------------------------------------------
    # 4) Light random polishing while we still have time
    # ------------------------------------------------------------------
    if time.time() < deadline:
        seq_rnd, sc_rnd = _final_random_tweak(best_seq, deadline, target=1.503)
        if sc_rnd < best_sc:
            best_sc = sc_rnd
            best_seq = seq_rnd.copy()
        print(f"After random polish: best fast score = {best_sc:.6f}")

    # ------------------------------------------------------------------
    # 5) Return the result as a plain Python list
    # ------------------------------------------------------------------
    print(f"Final best fast score = {best_sc:.6f} (length {len(best_seq)})")
    return best_seq.tolist()