"""
propose_candidate
-----------------

Search for a non‑negative step‑function (sequence of heights) that minimises
the evaluation function defined in the statement.

The method is an *alternating linear‑program* loop, but with a much tighter
time budget per iteration:

* Work with a moderate length `n` (200 – 800).  This keeps the LP tiny
  (≈ 2 n constraints) so we can perform thousands of iterations in the
  allotted 1000 s.

* Starting from a random (or the supplied ``height_sequence_1``) normalised
  to Σ a = √(2 n), we repeatedly

    1. compute `M = max(a * a)`;
    2. solve a linear programme
          maximise   Σ b
          subject to   a * b ≤ M   (component‑wise)  and   Σ b ≤ cap,
       where `a * b` is the ordinary linear convolution.
    3. if the LP yields a larger ℓ¹‑norm (`Σ b > Σ a`) we replace the
       current sequence by the scaled LP solution
       `g = target_sum * b / Σ b`.  This never violates the bound
       `a * b ≤ M` and therefore never increases the objective.
    4. evaluate the new candidate, keep the best globally and continue.
    5. if no improvement is obtained for many successive iterations we
       inject a tiny random jitter to escape possible plateaus.

* The whole search is repeated with several random restarts until the
  time budget expires.  The best sequence found is returned as a plain
  Python list.

The algorithm uses only `numpy` and `scipy.optimize.linprog` (fallback to
`cvxpy` if SciPy is unavailable).  Because the objective is
scale‑invariant, only the *shape* of the sequence matters; the routine
normalises every candidate to the canonical ℓ¹‑norm `√(2 n)`.
"""

import time
import math
import random
import numpy as np

# ----------------------------------------------------------------------
# Optional import of a fast LP solver (SciPy).  If unavailable we fall back
# to cvxpy which is slower but still works.
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False

if not _HAS_SCIPY:
    try:
        import cvxpy as cp
        _HAS_CVX = True
    except Exception:  # pragma: no cover
        _HAS_CVX = False

# ----------------------------------------------------------------------
def _conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build the dense convolution matrix A such that
        (A @ b)[k] = (f * b)[k]
    for any vector b of the same length as f.
    The matrix has shape (2*len(f)-1, len(f)).
    """
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    for i in range(n):
        A[i:i + n, i] = f
    return A


def _solve_lp_scipy(f: np.ndarray, M: float, cap: float):
    """
    Solve the linear program
        maximise   sum(b)
        subject to A @ b <= M_vec,  b >= 0,  sum(b) <= cap

    where A is the convolution matrix built from f.
    Returns the optimal b (numpy array) or None if the solver fails.
    """
    n = f.shape[0]
    A = _conv_matrix(f)                     # (2n-1) x n
    rows = A.shape[0]

    # inequality matrix (A_ub) and vector (b_ub)
    A_ub = np.vstack([A, np.ones((1, n))])
    b_ub = np.concatenate([np.full(rows, M), np.array([cap])])

    # objective: minimise -sum(b)  <=> maximise sum(b)
    c = -np.ones(n)

    bounds = [(0.0, None) for _ in range(n)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if not res.success or res.x is None:
        return None
    return res.x


def _solve_lp_cvx(f: np.ndarray, M: float, cap: float):
    """
    Same LP as _solve_lp_scipy but using cvxpy.  Used only when SciPy is not
    available.
    """
    n = f.shape[0]
    A = _conv_matrix(f)
    b = cp.Variable(n, nonneg=True)
    constraints = [
        A @ b <= M,
        cp.sum(b) <= cap
    ]
    prob = cp.Problem(cp.Maximize(cp.sum(b)), constraints)
    try:
        prob.solve(solver=cp.ECOS, warm_start=True, max_iters=2000)
    except Exception:  # pragma: no cover
        prob.solve(solver=cp.SCS, warm_start=True, max_iters=5000)

    if b.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    return np.asarray(b.value).flatten()


def _lp_solve(f: np.ndarray, M: float, cap: float):
    """Dispatch to the available LP backend."""
    if _HAS_SCIPY:
        return _solve_lp_scipy(f, M, cap)
    elif _HAS_CVX:
        return _solve_lp_cvx(f, M, cap)
    else:
        # No LP solver – signal failure
        return None


def _evaluate(seq: np.ndarray) -> float:
    """Thin wrapper around the provided evaluate_sequence."""
    return evaluate_sequence(seq.tolist())


def _normalise(a: np.ndarray) -> np.ndarray:
    """Shift to non‑negative, enforce a tiny floor, and normalise to √(2 n)."""
    eps = 1e-9
    a = np.maximum(a, eps)               # avoid exact zeros (unbounded LP)
    target = math.sqrt(2.0 * a.shape[0])
    s = a.sum()
    if s == 0.0:
        return np.full_like(a, target / a.shape[0])
    return a * (target / s)


def _jitter(a: np.ndarray, scale: float = 1e-4) -> np.ndarray:
    """Add a small random perturbation and renormalise."""
    a = a + np.random.randn(*a.shape) * scale
    return _normalise(a)


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Find a step‑function (list of non‑negative heights) with a low
    ``evaluate_sequence`` score.  The function respects the time budget
    ``budget_s`` (seconds) and returns the best sequence found as a plain
    Python list.
    """
    random.seed(seed)
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # safety margin

    best_seq = None
    best_score = float('inf')
    run_counter = 0

    # ------------------------------------------------------------------
    # Main outer loop – perform many independent restarts until time runs
    # out.  Each restart runs a fast LP‑based refinement on a moderate
    # sequence length.
    # ------------------------------------------------------------------
    while time.time() < deadline:
        remaining = deadline - time.time()
        if remaining < 0.5:
            break

        run_counter += 1
        # ------- pick a problem size (mix of small and medium) ----------
        n = random.randint(200, 700)   # length of the sequence for this run

        # ------- initialise a starting sequence -------------------------
        if "height_sequence_1" in globals():
            ref = np.asarray(globals()["height_sequence_1"], dtype=float)
            # if the reference is longer we truncate / down‑sample
            if ref.size > n:
                # simple uniform down‑sampling
                idx = np.round(np.linspace(0, ref.size - 1, n)).astype(int)
                f = ref[idx].copy()
            else:                         # pad with zeros (will be normalised)
                f = np.zeros(n, dtype=float)
                f[:ref.size] = ref
        else:
            # random start – exponential distribution gives more variety
            f = np.random.exponential(scale=1.0, size=n)

        f = _normalise(f)

        cur_score = _evaluate(f)
        if cur_score < best_score:
            best_score = cur_score
            best_seq = f.copy()
            print(f"[run {run_counter:3d}] n={n}, initial score={cur_score:.6f}")

        # ------- LP refinement loop ------------------------------------
        no_improve = 0
        max_no_improve = 70          # after this we give up the current run
        iteration = 0
        # a generous cap on the ℓ¹‑norm (does not bind in practice)
        sum_cap = math.sqrt(2.0 * n) * 20.0

        while time.time() < deadline:
            iteration += 1

            # 1) worst self‑convolution of the current candidate
            conv_f = np.convolve(f, f)
            M = conv_f.max()

            # 2) solve the LP: maximise Σ b  s.t.  f*b ≤ M   and   Σ b ≤ sum_cap
            b = _lp_solve(f, M, sum_cap)

            if b is None:
                # LP failure – jitter and continue
                f = _jitter(f, scale=1e-3)
                no_improve += 1
                if no_improve >= max_no_improve:
                    break
                continue

            sum_b = b.sum()

            # 3) check whether we actually increased the ℓ¹‑norm
            target_sum = math.sqrt(2.0 * n)
            if sum_b <= target_sum * (1.0 + 1e-8):
                # no progress – try to shake the current vector
                no_improve += 1
                if no_improve >= max_no_improve:
                    break
                if no_improve % 10 == 0:
                    f = _jitter(f, scale=1e-4)
                continue

            # we have a genuine improvement – construct the scaled candidate
            g = target_sum * b / sum_b
            g = _normalise(g)          # safety normalisation

            # 4) evaluate candidate and keep if it is better
            cand_score = _evaluate(g)
            if cand_score < best_score:
                best_score = cand_score
                best_seq = g.copy()
                print(f"[run {run_counter:3d}, it {iteration:4d}] new best = {cand_score:.6f}")

            # 5) decide whether to accept g as the new current point
            if cand_score < cur_score:
                f = g
                cur_score = cand_score
                no_improve = 0            # reset stagnation counter
            else:
                # keep the old f but still replace a fraction to keep moving
                f = (0.7 * f + 0.3 * g)
                f = _normalise(f)
                # we did not improve, count it
                no_improve += 1
                if no_improve >= max_no_improve:
                    break

            # early exit if we already beat the target bound
            if best_score <= 1.503:
                print("[stop] target bound reached")
                return best_seq.tolist()

        # end of one restart
        # (optional) print a short summary for this run
        print(f"[run {run_counter:3d} finished] best score so far = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Return the best sequence discovered overall.
    # ------------------------------------------------------------------
    if best_seq is None:
        # Should never happen, but return a safe fallback
        n = 300
        best_seq = np.full(n, math.sqrt(2.0 * n) / n)
    print(f"Finished after {run_counter} runs – overall best score = {best_score:.6f}")
    return best_seq.tolist()