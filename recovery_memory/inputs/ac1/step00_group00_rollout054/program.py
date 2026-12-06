"""
Propose a better step‑function sequence.

The algorithm is a compact implementation of the “LP‑move” method described in the
state‑of‑the‑art paper.  Starting from a uniform sequence (which gives the
evaluation value 2.0) we repeatedly:

1. Solve a linear program  
   maximise   Σ b_j               (increase the total mass)  
   subject to  (f * b)_k ≤ M      (convolution with the current f stays below the
                                   current maximum M) and b_j ≥ 0.

   Here f is the current sequence, M = max(f*f) and “*’’ denotes the ordinary
   discrete convolution.

2. Scale the LP‑solution to the normalisation Σ b_j = √(2 n) (the same as f).

3. Find the largest mixing factor t∈[0,1] such that the convex combination
   h = (1‑t)·f + t·g does **not** increase the maximal convolution value.
   This is done by a short binary‑search.

4. Replace f by h and recompute M.  The value M (= the evaluation score after
   normalisation) never grows and typically drops noticeably.  The loop is
   repeated until the time budget expires.

Multiple lengths are tried (small n gives fast LP solves, larger n gives a
tighter bound).  The best sequence found over all lengths is returned.
"""

import time
import numpy as np
from scipy import optimize
linprog = optimize.linprog


def _conv_matrix(f):
    """
    Build the (2n‑1) × n matrix A such that (A @ b)_k = (f * b)_k,
    i.e. the convolution of f with a variable vector b.
    """
    n = len(f)
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    for k in range(rows):
        i_min = max(0, k - (n - 1))
        i_max = min(n - 1, k)
        i = np.arange(i_min, i_max + 1)
        j = k - i
        # f[i] contributes to column j
        A[k, j] = f[i]
    return A


def _solve_lp(f, M, time_limit):
    """
    Solve   maximise Σ b_j   s.t.   (f * b) ≤ M,   b ≥ 0.
    Returns the optimal vector b (or None if infeasible / timeout).
    """
    n = len(f)
    A = _conv_matrix(f)
    b_ub = np.full(A.shape[0], M, dtype=float)
    c = -np.ones(n, dtype=float)                # maximise → minimise –Σb
    bounds = [(0, None)] * n                     # b_j ≥ 0

    # SciPy’s HiGHS solver understands a time_limit option (seconds)
    try:
        res = linprog(c,
                      A_ub=A,
                      b_ub=b_ub,
                      bounds=bounds,
                      method='highs',
                      options={'time_limit': time_limit, 'disp': False})
    except Exception:      # safety net for any unexpected failure
        return None

    if res.success:
        return res.x
    return None


def _max_convolution(x):
    """Return max_k (x * x)[k] – a tiny wrapper to keep code tidy."""
    return np.max(np.convolve(x, x))


def _improve_sequence(f, deadline):
    """
    Main optimisation loop for a single length.
    f is assumed to be already normalised to sum = sqrt(2*n).
    Returns the best sequence (as a NumPy array) and its evaluation value.
    """
    n = len(f)
    target_sum = np.sqrt(2.0 * n)

    # normalise once – the optimisation works with a fixed sum
    f = f * (target_sum / np.sum(f))
    M = _max_convolution(f)          # current upper bound (also the score)
    best_f = f.copy()
    best_M = M

    iteration = 0
    while time.time() < deadline:
        remaining = max(0.0, deadline - time.time() - 0.5)   # leave a small margin
        if remaining <= 0.0:
            break

        # 1) LP step – try to find a direction that can increase the total mass
        b = _solve_lp(f, M, time_limit=min(4.0, remaining))
        if b is None:
            # LP failed – give up on this length
            break

        sum_b = np.sum(b)
        if sum_b <= target_sum * 1.001:      # no substantial increase → stop
            break

        # 2) Scale the LP solution to the normalisation used for f
        g = b * (target_sum / sum_b)

        # 3) binary search for the largest feasible mixing factor t
        low, high = 0.0, 1.0
        for _ in range(15):                 # enough for ~1e‑5 precision
            mid = (low + high) * 0.5
            h = (1.0 - mid) * f + mid * g
            M_h = _max_convolution(h)
            if M_h <= M + 1e-12:            # still respects the bound
                low = mid
            else:
                high = mid
        t_opt = low

        if t_opt < 1e-6:                     # no movement possible
            break

        # 4) update the current sequence
        f = (1.0 - t_opt) * f + t_opt * g
        M = _max_convolution(f)

        # keep the best ever seen
        if M < best_M:
            best_M = M
            best_f = f.copy()
            print(f"[{n}] iter {iteration:3d}: M = {M:.6f}, t = {t_opt:.4f}")

        # very good bound – stop early
        if best_M < 1.51:
            break

        iteration += 1

    return best_f, best_M


def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a low‑evaluation step function.
    The function respects the 1000‑second wall‑time and returns the best
    sequence found (as a plain Python list).
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5.0   # small safety margin

    # try a few different lengths – smaller lengths give fast LP solves,
    # larger lengths give a tighter final bound.
    lengths = [200, 400, 800, 1600]   # can be adjusted if time permits
    overall_best_seq = None
    overall_best_score = np.inf

    for n in lengths:
        if time.time() >= deadline:
            break

        # start from the uniform sequence (the obvious baseline)
        start = np.full(n, np.sqrt(2.0 * n) / n, dtype=float)

        print(f"--- Optimising length {n} ---")
        seq, score = _improve_sequence(start, deadline)

        print(f"Length {n}: best M = {score:.6f}")

        if score < overall_best_score:
            overall_best_score = score
            overall_best_seq = seq.copy()

        # optional cheap random restart if we still have ample time
        if time.time() < deadline - 30 and overall_best_score > 1.6:
            # a random sparse start – sometimes helps escaping local minima
            rand_seq = np.zeros(n, dtype=float)
            idx = np.random.choice(n, size=n // 3, replace=False)
            rand_seq[idx] = np.random.rand(len(idx))
            rand_seq *= (np.sqrt(2.0 * n) / np.sum(rand_seq))   # normalise
            seq2, score2 = _improve_sequence(rand_seq, deadline)
            print(f"Random restart length {n}: M = {score2:.6f}")
            if score2 < overall_best_score:
                overall_best_score = score2
                overall_best_seq = seq2.copy()

    if overall_best_seq is None:
        # fallback – uniform sequence (guaranteed to be valid)
        n = 4579
        overall_best_seq = [np.sqrt(2.0 * n) / n] * n
        print("Fallback to uniform sequence.")

    # final sanity check – evaluate with the provided function (cheap)
    try:
        from __main__ import evaluate_sequence  # the grader injects it
        final_score = evaluate_sequence(overall_best_seq.tolist())
        print(f"Final evaluation score = {final_score:.6f}")
    except Exception:
        pass

    return overall_best_seq.tolist()