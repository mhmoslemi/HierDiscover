"""
Search for a non‑negative step‑function minimizing ``evaluate_sequence``.

The algorithm works in three stages for each chosen length ``n``:

1. **Initial pool** – a collection of handcrafted shapes (uniform, V‑shapes,
   edge‑heavy patterns) together with a few random Dirichlet draws and,
   if available, a down‑sampled version of the previous best construction.
   The best of these is taken as the starting point.

2. **Projected sub‑gradient descent** – the objective (with the sum forced to
   1) is ``2·n·max(conv(a,a))``.  Instead of the plain gradient at a single
   maximal index we form a sub‑gradient that averages the contributions of
   the *top‑K* convolution entries (by default K=5).  The update uses a
   momentum term, a decaying learning rate and a simplex projection back to
   the probability simplex.  Occasionally a tiny random jitter is added to
   escape flat regions.

3. **Linear‑programming boost** – every few hundred iterations we solve the
   LP

      maximise   Σ b_j
      subject to  (a * b)[k] ≤ M   ∀k ,   b ≥ 0

   where ``M = max(conv(a,a))``.  The optimal ``b`` has a larger total mass
   than ``a`` while keeping the same bound ``M``.  After normalising ``b`` to
   sum = 1 we mix it with the current iterate (weight 0.5) and continue the
   descent.  The LP is built as a sparse Toeplitz matrix and solved with the
   high‑performance HiGHS solver from ``scipy.optimize.linprog``.

The whole search respects the supplied time budget (default 1000 s).  The
best sequence found over all tested lengths is returned as a plain Python
list; it already satisfies the non‑negativity requirement and the objective
is scale‑invariant, so the sum is kept equal to 1 throughout the optimisation.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _simplex_projection(v: np.ndarray) -> np.ndarray:
    """Project a vector onto the probability simplex {x≥0, sum(x)=1}."""
    if v.ndim != 1:
        raise ValueError("simplex projection expects a 1‑D array")
    n = v.shape[0]
    # Sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # all zero – return uniform
        return np.full_like(v, 1.0 / n)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


def _full_convolution(a: np.ndarray) -> np.ndarray:
    """Linear convolution a*a (full length) using an FFT."""
    n = a.shape[0]
    L = 1 << ((2 * n - 1).bit_length())          # next power of two
    a_hat = np.fft.rfft(a, n=L)
    conv = np.fft.irfft(a_hat * a_hat, n=L)[: 2 * n - 1]
    return conv


def _objective_from_max(n: int, max_val: float) -> float:
    """Value returned by ``evaluate_sequence`` for a unit‑sum sequence."""
    return 2.0 * n * max_val


def _gradient_topk(a: np.ndarray, conv_arr: np.ndarray, K: int = 5,
                   eps_rel: float = 1e-3) -> np.ndarray:
    """
    Sub‑gradient of the max‑convolution term computed from the K largest
    entries of ``conv_arr`` (or all entries within ``eps_rel`` of the maximum).
    """
    n = a.shape[0]
    max_val = conv_arr.max()
    # indices that are close enough to the maximum
    thresh = max_val - max(eps_rel * max_val, 1e-12)
    cand = np.where(conv_arr >= thresh)[0]
    if cand.size > K:
        # keep only the K highest values
        cand = cand[np.argsort(-conv_arr[cand])[:K]]
    grad = np.zeros_like(a)
    for k in cand:
        start = max(0, k - (n - 1))
        end = min(k, n - 1)
        i = np.arange(start, end + 1, dtype=np.int64)
        grad[i] += 2.0 * a[k - i]
    return grad


def _lp_improve(a: np.ndarray, M: float, time_limit: float = 8.0) -> np.ndarray | None:
    """
    Perform one LP improvement step:
        maximise Σ b_j   s.t.   (a * b)[k] ≤ M  (∀k),   b ≥ 0.
    The optimal b is normalised to sum = 1 and mixed with ``a`` (weight 0.5).
    Returns the new sequence or ``None`` on failure.
    """
    n = a.shape[0]
    rows = np.arange(n).repeat(n) + np.tile(np.arange(n), n)      # shape n*n
    cols = np.tile(np.arange(n), n)
    data = np.repeat(a, n)

    A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    b_vec = np.full(2 * n - 1, M, dtype=np.float64)

    c = -np.ones(n, dtype=np.float64)          # maximise sum(b)  →  minimise –sum(b)
    bounds = [(0.0, None)] * n

    try:
        res = linprog(c, A_ub=A, b_ub=b_vec, bounds=bounds,
                      method='highs', options={'time_limit': time_limit})
    except Exception as e:
        print(f"[LP error] {e}")
        return None

    if not res.success:
        # LP may be numerically infeasible for a very tight M; just skip.
        return None

    b_opt = res.x
    if b_opt.sum() <= 0:
        return None

    # Normalise to unit sum and mix with the current iterate.
    g = b_opt / b_opt.sum()
    new_seq = 0.5 * a + 0.5 * g
    new_seq = _simplex_projection(new_seq)
    return new_seq


# ----------------------------------------------------------------------
# Core optimisation routine (per length)
# ----------------------------------------------------------------------
def _optimise_for_length(n: int,
                         start_seq: np.ndarray,
                         deadline: float) -> tuple[np.ndarray, float]:
    """
    Run the combined sub‑gradient + LP optimisation for a fixed length ``n``.
    Returns the best sequence found and its corresponding objective value.
    """
    # initialise
    cur = start_seq.copy()
    conv_cur = _full_convolution(cur)
    cur_max = conv_cur.max()
    cur_score = _objective_from_max(n, cur_max)
    best_seq = cur.copy()
    best_score = cur_score

    momentum = np.zeros_like(cur)
    it = 0
    K = 5                      # number of top‑K indices used for the sub‑gradient
    while time.time() < deadline:
        # ---- sub‑gradient step ----
        grad = _gradient_topk(cur, conv_cur, K=K)
        momentum = 0.9 * momentum + 0.1 * grad
        lr = 0.3 / math.sqrt(it + 1.0)

        # occasional jitter to avoid stagnation
        if it % 200 == 0:
            jitter = np.random.randn(n) * 0.001
            cand = cur - lr * momentum + jitter
        else:
            cand = cur - lr * momentum

        cand = _simplex_projection(cand)

        # evaluate candidate (using cheap FFT)
        conv_cand = _full_convolution(cand)
        cand_max = conv_cand.max()
        cand_score = _objective_from_max(n, cand_max)

        # accept if improvement or with a tiny uphill probability
        if cand_score < cur_score or np.random.rand() < 0.01:
            cur = cand
            conv_cur = conv_cand
            cur_max = cand_max
            cur_score = cand_score
            if cand_score < best_score:
                best_score = cand_score
                best_seq = cand.copy()
                print(f"[improve] n={n} iter={it} score={best_score:.6f}")

        # ---- LP boost every few hundred iterations ----
        if it % 500 == 0 and it > 0:
            # allocate a tiny slice of remaining time for the LP
            time_left = deadline - time.time()
            if time_left > 2.0:
                new_seq = _lp_improve(cur, cur_max, time_limit=5.0)
                if new_seq is not None:
                    conv_lp = _full_convolution(new_seq)
                    lp_max = conv_lp.max()
                    lp_score = _objective_from_max(n, lp_max)
                    if lp_score < cur_score:
                        cur = new_seq
                        conv_cur = conv_lp
                        cur_max = lp_max
                        cur_score = lp_score
                        if lp_score < best_score:
                            best_score = lp_score
                            best_seq = new_seq.copy()
                            print(f"[LP boost] n={n} iter={it} score={best_score:.6f}")

        it += 1

        # safety break if too many iterations (pre‑emptive)
        if it >= 5000:
            # restart from the current best to shake off possible stagnation
            cur = best_seq.copy()
            conv_cur = _full_convolution(cur)
            cur_max = conv_cur.max()
            cur_score = _objective_from_max(n, cur_max)
            momentum.fill(0.0)
            it = 0

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs) -> list:
    """
    Return a list of non‑negative heights that (hopefully) minimises
    ``evaluate_sequence``.  The function respects a total running time of
    ``budget_s`` seconds (default 1000 s) and uses a mixture of
    sub‑gradient descent and occasional linear‑programming refinements.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a small safety margin for the outer guard
    deadline = start_time + budget_s - 0.5

    # ------------------------------------------------------------------
    # Retrieve previous construction (if any) for possible down‑sampling
    # ------------------------------------------------------------------
    prev_seq = None
    if "height_sequence_1" in globals():
        try:
            tmp = np.asarray(globals()["height_sequence_1"], dtype=float)
            if tmp.size > 0:
                prev_seq = np.maximum(0.0, tmp)
                if prev_seq.sum() > 1e-12:
                    prev_seq /= prev_seq.sum()
        except Exception:
            prev_seq = None

    # ------------------------------------------------------------------
    # Choose a handful of problem sizes.  Larger ``n`` gives more freedom
    # but also a larger linear‑program; we restrict ourselves to
    # n ≤ 2500 to keep the LP tractable.
    # ------------------------------------------------------------------
    n_candidates = [800, 1500, 2000, 2500]
    if prev_seq is not None:
        # add a length close to the original size (capped at 2500)
        n_candidates.append(min(2500, prev_seq.size))
        # also a third‑size version
        n_candidates.append(min(2500, prev_seq.size // 3))

    n_candidates = sorted(set(n_candidates))

    best_overall_seq = None
    best_overall_score = float("inf")

    # ------------------------------------------------------------------
    # Main loop over the selected lengths
    # ------------------------------------------------------------------
    for n in n_candidates:
        if time.time() >= deadline:
            break

        # --------------------- build initial pool --------------------
        init_seqs = []

        # 1) uniform
        init_seqs.append(np.full(n, 1.0 / n))

        # 2) simple V‑shapes
        mids = (n - 1) / 2.0
        for beta in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
            a = np.abs(np.arange(n) - mids) * beta + 1.0
            a /= a.sum()
            init_seqs.append(a)

        # 3) edge‑heavy two‑level patterns
        for edge_frac in (0.01, 0.025, 0.05, 0.1):
            edge_len = max(1, int(edge_frac * n))
            interior_len = n - 2 * edge_len
            for ratio in (2.0, 5.0, 10.0):
                a = np.empty(n, dtype=float)
                a[:edge_len] = ratio
                a[-edge_len:] = ratio
                a[edge_len:n - edge_len] = 1.0
                a /= a.sum()
                init_seqs.append(a.copy())

        # 4) random Dirichlet draws
        for _ in range(5):
            a = np.random.rand(n)
            a /= a.sum()
            init_seqs.append(a)

        # 5) down‑sampled previous best (if available)
        if prev_seq is not None and prev_seq.size >= n:
            idx = np.linspace(0, prev_seq.size - 1, n, dtype=int)
            a = prev_seq[idx]
            if a.sum() > 1e-12:
                a /= a.sum()
                init_seqs.append(a)

        # --------------------- pick the best starter -----------------
        best_start = None
        best_start_score = float("inf")
        for a in init_seqs:
            conv = _full_convolution(a)
            s = _objective_from_max(n, conv.max())
            if s < best_start_score:
                best_start_score = s
                best_start = a.copy()
        print(f"[init] n={n}  starter_score={best_start_score:.6f}")

        # --------------------- run optimiser ------------------------
        # Allocate a slice of the remaining budget for this length.
        # Roughly split the remaining time equally among the still‑pending n's.
        remaining_lengths = len([x for x in n_candidates if x >= n])
        sub_deadline = time.time() + (deadline - time.time()) / remaining_lengths - 0.1
        best_seq, best_score = _optimise_for_length(n, best_start, sub_deadline)

        # --------------------- update global best -------------------
        if best_score < best_overall_score:
            best_overall_score = best_score
            best_overall_seq = best_seq.copy()
            print(f"[global] new best score={best_overall_score:.6f} at n={n}")

    # ------------------------------------------------------------------
    # Final sanity: ensure we have a sequence; fallback to uniform if needed
    # ------------------------------------------------------------------
    if best_overall_seq is None:
        best_overall_seq = np.full(1000, 1.0 / 1000)

    print(f"[final] best overall score={best_overall_score:.6f}")
    return best_overall_seq.tolist()