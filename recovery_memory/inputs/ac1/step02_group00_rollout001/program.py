"""
Propose a candidate sequence by an iterative linear‑programming + line‑search scheme.

The algorithm keeps the L¹‑norm fixed to √(2 n) (the normalisation used by the
scorer).  Starting from a known good construction (``height_sequence_1``) or,
if unavailable, a uniform distribution, it repeatedly:

1. Computes the current maximum self‑convolution M = max(a*a).
2. Builds the convolution matrix A such that (A @ g) = a * g.
3. Solves an LP that maximises Σ g_j subject to A·g ≤ M and g ≥ 0.
   (The optimal g “fills the gaps’’ of the active constraints.)
4. Rescales g to the required L¹‑norm.
5. Performs a cheap line‑search on the mixing factor α ∈ [0,1] and
   selects the convex combination a←(1‑α)a+αg that yields the smallest
   max‑convolution.
6. If no improvement is observed for several iterations a small random
   jitter is added to escape a possible local minimum.

The loop runs until the time budget (≈ 1000 s) is exhausted or a target
score ≤ 1.503 is reached.  The best sequence found over all restarts is
returned.  The score is simply the maximum self‑convolution because the
normalisation makes the denominator cancel.
"""

import time
import math
import random
import numpy as np
from scipy.optimize import linprog


def _max_self_convolution(seq: np.ndarray) -> float:
    """Return max_k (seq * seq)[k] (the score that evaluate_sequence would give)."""
    return np.convolve(seq, seq).max()


def _build_convolution_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build the dense matrix A (shape (2*n-1, n)) such that (A @ g) = f * g.
    For each column j, the column is f shifted by j positions.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    # A[j : j+n, j] = f for every j
    for j in range(n):
        A[j:j + n, j] = f
    return A


def _solve_lp_for_g(f: np.ndarray, M: float) -> np.ndarray:
    """
    Solve the linear program:
        maximise    Σ g_j
        subject to  A @ g ≤ M      (A depends on f)
                    g ≥ 0
    Returns the optimal g (not yet rescaled).
    """
    n = f.shape[0]
    A = _build_convolution_matrix(f)
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)          # minimise -Σ g_j  → maximise Σ g_j
    bounds = [(0.0, None)] * n

    # Use the HiGHS interior‑point simplex implementation (fast for moderate sizes)
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs',
                  options={'presolve': True})
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    return res.x


def _line_search_best_mix(a: np.ndarray, g: np.ndarray,
                          target_sum: float) -> tuple[np.ndarray, float]:
    """
    Search a small set of mixing coefficients α∈[0,1] and return the convex
    combination (1‑α)a+αg with the smallest max self‑convolution.
    Also returns the achieved score.
    """
    alphas = np.linspace(0.0, 1.0, 11)  # 0,0.1,…,1.0
    best_score = math.inf
    best_h = a
    for alpha in alphas:
        h = (1.0 - alpha) * a + alpha * g
        # keep non‑negativity (numerical noise may create -1e‑16)
        h = np.clip(h, 0.0, None)
        h = h / h.sum() * target_sum      # renormalise – this is cheap and harmless
        score = _max_self_convolution(h)
        if score < best_score:
            best_score = score
            best_h = h
    return best_h, best_score


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑function sequence that minimises
    `evaluate_sequence`.  The method combines a linear‑programming subproblem
    with a simple line‑search and occasional random jitter.  It respects the
    given time budget and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    # ------------------------------------------------------------------
    # Determine problem size and initialise a starting vector a
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals() and isinstance(globals()["height_sequence_1"], list):
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
        if init.size == 0:
            n = 1200
            init = np.full(n, 1.0)
        else:
            n = init.size
    else:
        n = 1200
        init = np.full(n, 1.0)

    target_sum = math.sqrt(2.0 * n)               # the normalisation used by the scorer
    a = np.clip(init, 0.0, None)                  # enforce non‑negativity
    if a.sum() == 0.0:
        a = np.full(n, 1.0)
    a = a / a.sum() * target_sum                  # scale to the required L¹‑norm

    best_seq = a.copy()
    best_score = _max_self_convolution(best_seq)
    print(f"[init] length={n}, initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # Main optimisation loop – may contain several independent runs
    # ------------------------------------------------------------------
    global_iter = 0
    run_id = 0
    while time.time() < deadline:
        run_id += 1
        print(f"\n=== Run {run_id} (time left {deadline - time.time():.1f}s) ===")
        # start each run from the current best (or a fresh random pick if we
        # have been stuck for a while)
        if run_id == 1:
            cur_a = a.copy()
        else:
            # occasional random restart to avoid deep local minima
            cur_a = np.random.rand(n)
            cur_a = cur_a / cur_a.sum() * target_sum

        cur_best_score = _max_self_convolution(cur_a)
        cur_best_seq = cur_a.copy()
        stagnation = 0            # counts iterations without improvement
        iter_in_run = 0

        # ------------------------------------------------------------------
        # Inner LP‑driven refinement loop
        # ------------------------------------------------------------------
        while time.time() < deadline:
            iter_in_run += 1
            global_iter += 1

            # 1) current bound M
            conv_self = np.convolve(cur_a, cur_a)
            M = conv_self.max()

            # 2) solve the LP to obtain g
            try:
                g_raw = _solve_lp_for_g(cur_a, M)
            except RuntimeError as e:
                print(f"[run {run_id}, iter {iter_in_run}] LP error: {e}")
                break

            # 3) rescale g to satisfy the L¹‑norm constraint
            if g_raw.sum() == 0.0:
                # degenerate LP – give up this run
                print(f"[run {run_id}, iter {iter_in_run}] LP returned all‑zero g.")
                break
            g = g_raw / g_raw.sum() * target_sum

            # 4) line‑search the best mixing factor α
            cand_h, cand_score = _line_search_best_mix(cur_a, g, target_sum)

            # 5) decide whether to accept the candidate
            if cand_score < cur_best_score - 1e-9:
                cur_a = cand_h
                cur_best_score = cand_score
                cur_best_seq = cur_a.copy()
                stagnation = 0
                if cur_best_score < best_score:
                    best_score = cur_best_score
                    best_seq = cur_best_seq.copy()
                    print(f"[run {run_id}, iter {iter_in_run}] NEW GLOBAL BEST = {best_score:.6f}")
                else:
                    if global_iter % 100 == 0:
                        print(f"[run {run_id}, iter {iter_in_run}] local improvement to {cur_best_score:.6f}")
            else:
                stagnation += 1

            # 6) occasional jitter to escape plateaus
            if stagnation >= 20:
                sigma = target_sum * 0.02 / n      # small absolute perturbation
                jitter = np.random.randn(n) * sigma
                cur_a = cur_a + jitter
                cur_a = np.clip(cur_a, 0.0, None)
                cur_a = cur_a / cur_a.sum() * target_sum
                stagnation = 0
                print(f"[run {run_id}, iter {iter_in_run}] jitter applied")

            # 7) early stopping if target reached
            if best_score <= 1.503:
                print("[stop] target bound reached")
                return best_seq.tolist()

            # safety‑check: stop inner loop if it becomes too long
            if iter_in_run >= 300:
                break

        # after a run we keep the best sequence found so far and possibly
        # start a fresh run if time permits
        a = best_seq.copy()   # initialise next run from the global best

    print(f"\nFinished after {global_iter} total iterations – best score = {best_score:.6f}")
    return best_seq.tolist()