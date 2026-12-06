"""
Hybrid LP‑guided optimisation + occasional jitter.

The method follows the iterative scheme described in the statement:

    * Let f be the current non‑negative sequence (sum = √(2·n)).
    * Compute M = max(f * f) where * denotes the linear convolution.
    * Solve the linear programme
          maximise   Σ g_j
          s.t.       g_j ≥ 0
                     f * g ≤ M      (2·n‑1 inequalities)
      The solution g has the same length as f.
    * Rescale g so that Σ g = √(2·n) and mix it with f:
          f ← (1‑t)·f + t·g ,  0 < t ≤ 1.
      This mixing never increases the L‑1 norm and provably does not raise M.
    * Occasionally add a tiny random jitter to escape flat regions.

The loop runs until the 1000 s time budget is exhausted (a small safety
margin is kept).  The best sequence encountered is returned as a plain
list of floats.  If a previous construction is available in the global
variable ``height_sequence_1`` it is used as the initial point, otherwise
a uniform vector of length 2000 is taken.
"""

import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linprog


def _simplex_projection(v: np.ndarray, target_sum: float) -> np.ndarray:
    """Project a non‑negative vector onto the simplex Σx = target_sum."""
    # implementation of the classic algorithm of Duchi et al.
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - target_sum
    rho = np.nonzero(u - cssv / (np.arange(1, n + 1)) > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


def propose_candidate(budget_s: float = 1000.0):
    """Search for a step‑function sequence that minimises ``evaluate_sequence``.

    Parameters
    ----------
    budget_s : float
        Time budget in seconds (default 1000).

    Returns
    -------
    list[float]
        The best sequence found within the allotted time.
    """
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # -------------------------------------------------
    # 1) initialise a feasible sequence (sum = √(2·n))
    # -------------------------------------------------
    if "height_sequence_1" in globals():
        a = np.asarray(globals()["height_sequence_1"], dtype=float).copy()
        n = a.size
    else:
        n = 2000
        a = np.full(n, 1.0, dtype=float)

    target_sum = np.sqrt(2.0 * n)
    if a.sum() <= 0:
        a = np.full(n, target_sum / n)
    else:
        a = a * (target_sum / a.sum())

    cur_score = evaluate_sequence(a.tolist())
    best_seq = a.copy()
    best_score = cur_score
    print(f"[init] n={n} score={cur_score:.6f}")

    # -------------------------------------------------
    # 2) pre‑compute the sparsity pattern of the convolution matrix
    #    A has shape (2n‑1) × n and satisfies A @ g = f * g .
    # -------------------------------------------------
    rows = np.concatenate([np.arange(i, i + n, dtype=np.int32) for i in range(n)])
    cols = np.concatenate([np.full(n, i, dtype=np.int32) for i in range(n)])

    # -------------------------------------------------
    # 3) main optimisation loop (LP steps + jitter)
    # -------------------------------------------------
    it = 0
    # mixing factor – start fairly aggressive and decay slowly
    mix = 0.45
    mix_min = 0.02

    while time.time() < deadline:
        it += 1

        # ---- a) current bound M ------------------------------------------------
        conv = np.convolve(a, a)
        M = conv.max()

        # ---- b) build the (2n‑1)×n constraint matrix A (data changes each it) ---
        data = np.repeat(a, n)                 # each a[i] appears in n rows
        A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))

        # ---- c) solve the LP  max Σ g  s.t. g ≥ 0 , A g ≤ M --------------------
        c = -np.ones(n)                         # linprog minimises, so -sum(g)
        ub = np.full(2 * n - 1, M)              # right‑hand side of the inequality
        bounds = [(0, None)] * n

        # solve with HiGHS – fast for moderate‑size LPs
        res = linprog(c, A_ub=A, b_ub=ub, bounds=bounds,
                      method='highs', options={'presolve': True})
        if not res.success:
            # LP failed (numerical issues).  Apply a tiny random perturbation
            jitter = np.random.randn(n) * 0.004 * a.mean()
            a = np.clip(a + jitter, 0, None)
            a = a * (target_sum / a.sum())
            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.copy()
                print(f"[jitter after LP fail] it={it} score={cur_score:.6f}")
            continue

        g = res.x
        sum_g = g.sum()
        if sum_g <= 1e-12:
            # No feasible direction – stop the loop
            break

        # ---- d) rescale g to the same L1‑norm as a ----------------------------
        g = g * (target_sum / sum_g)

        # ---- e) mix current a with g (mixing factor decays) ------------------
        t = max(mix_min, mix * (0.997 ** it))   # slowly decay mixing strength
        a_candidate = (1.0 - t) * a + t * g

        # ---- f) evaluate the candidate ----------------------------------------
        cand_score = evaluate_sequence(a_candidate.tolist())

        # ---- g) accept if we improve; otherwise try a small jitter ------------
        if cand_score < cur_score:
            a = a_candidate
            cur_score = cand_score
            if cand_score < best_score:
                best_score = cand_score
                best_seq = a.copy()
                print(f"[Iter {it:5d}] new best = {cand_score:.6f}")
        else:
            # Random jitter to possibly escape a local plateau
            jitter = np.random.randn(n) * 0.002 * a.mean()
            a_jit = np.clip(a + jitter, 0, None)
            a_jit = a_jit * (target_sum / a_jit.sum())
            jit_score = evaluate_sequence(a_jit.tolist())
            if jit_score < cur_score:
                a = a_jit
                cur_score = jit_score
                if jit_score < best_score:
                    best_score = jit_score
                    best_seq = a.copy()
                    print(f"[Iter {it:5d}] jitter improved best = {jit_score:.6f}")

        # ---- h) early exit if target bound is reached -------------------------
        if best_score <= 1.503:
            print("[stop] target bound reached")
            break

    print(f"Finished after {it} iterations – best score = {best_score:.6f}")
    return best_seq.tolist()