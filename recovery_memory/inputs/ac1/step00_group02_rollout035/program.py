"""
Propose a better step‑function sequence.

The method is a simple “LP‑guided” local search.
* Start from a random non‑negative vector whose L1–norm is
  √(2 n) (the built‑in evaluator is scale‑invariant, this normalization
  is convenient for the linear program).
* Let f be the current sequence.  Compute M = max_k (f*f)_k.
* Solve a linear program which, for the fixed f, finds a non‑negative
  vector g with the **largest possible sum** while keeping the
  convolution f*g bounded by M.
  (All constraints are linear because f is fixed.)
* Mix the old vector and the new one:
        h(t) = (1‑t)·f + t·g        ,   t∈[0,1]
  For a handful of t‑values we evaluate the true objective
  (via `evaluate_sequence`).  The best mixture is kept.
* Occasionally apply a tiny random mass‑transfer perturbation to
  escape plateaus.
* The loop runs until the time budget (≈ 1000 s) is exhausted.
  The best sequence seen so far is returned.

The LP has (2 n‑1) + n constraints but only n variables, therefore it
is cheap for n≈1500–2000 – the whole search fits well inside the time
limit while still allowing a reasonably large candidate.
"""

import time
import numpy as np
from scipy import optimize

# ----------------------------------------------------------------------
def solve_convolution_lp(f_seq, bound, time_limit=5.0):
    """
    Solve:
        maximise   sum(b)
        subject to convolve(f_seq, b)_k <= bound  for all k
                   b >= 0
    The problem is linear because f_seq is fixed.
    Returns the optimal b (numpy array) or None on failure.
    """
    n = len(f_seq)
    # Build the matrix A_ub where row k, column j carries coefficient
    # f_seq[i] with i = k‑j (i must be in [0,n)).
    # This is equivalent to placing the vector f_seq on each column j,
    # shifted by j rows.
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j:j + n, j] = f_seq  # fill the shifted column

    # Upper‑bound for each convolution entry.
    b = np.full(rows, bound, dtype=np.float64)

    # Add the non‑negativity constraints b >= 0 as -I·b <= 0.
    A = np.vstack([A, -np.eye(n, dtype=np.float64)])
    b = np.hstack([b, np.zeros(n, dtype=np.float64)])

    c = -np.ones(n, dtype=np.float64)          # maximise sum(b)  -> minimise -sum(b)

    # SciPy's HiGHS solver is fast and accepts a simple `options` dict.
    res = optimize.linprog(
        c,
        A_ub=A,
        b_ub=b,
        method="highs",
        options={"presolve": True, "time_limit": time_limit, "disp": False},
    )
    if res.success:
        return res.x
    return None


# ----------------------------------------------------------------------
def propose_candidate(seed=0, budget_s=1000, **kwargs):
    """Return a sequence (list of non‑negative floats) with a low score."""
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5   # leave a margin for the return

    # ------------------------------------------------------------------
    # 1.  Choose a working length.
    #     A length of ~1500 is a good trade‑off between quality and speed.
    # ------------------------------------------------------------------
    n = 1500
    target_norm = np.sqrt(2.0 * n)          # √(2 n)

    # ------------------------------------------------------------------
    # 2.  Initial sequence – a random exponential vector, then normalised.
    # ------------------------------------------------------------------
    seq = np.random.exponential(scale=1.0, size=n)
    seq = seq / np.sum(seq) * target_norm
    seq = seq.tolist()

    best_seq = seq.copy()
    best_score = evaluate_sequence(best_seq)
    print(f"[init] n={n}, score={best_score:.6f}")

    # Mixing coefficients examined at every LP step.
    mix_factors = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]

    iteration = 0
    while time.time() < deadline:
        iteration += 1

        # ----------------------------------------------------------------
        # 2.1 Normalise the current vector – required for the LP bound.
        # ----------------------------------------------------------------
        cur_sum = float(np.sum(seq))
        if cur_sum < 1e-12:
            break
        f = (np.array(seq) * (target_norm / cur_sum)).tolist()

        # ---------------------------------------------------------------
        # 2.2 Current convolution bound M = max_k (f*f)_k
        # ---------------------------------------------------------------
        conv_f = np.convolve(f, f)
        M = float(np.max(conv_f))

        # ---------------------------------------------------------------
        # 2.3 Solve the LP that tries to increase the L1‑norm while
        #     keeping the convolution (f * g) under the same bound.
        # ---------------------------------------------------------------
        g_raw = solve_convolution_lp(f, M, time_limit=4.0)

        if g_raw is not None:
            # Scale g so that it also satisfies the normalisation.
            g_sum = float(np.sum(g_raw))
            if g_sum <= 0:
                continue
            g = (np.array(g_raw) * (target_norm / g_sum)).tolist()

            # -----------------------------------------------------------
            # 2.4  Line‑search: try several convex combinations.
            # -----------------------------------------------------------
            best_local_seq = None
            best_local_score = None
            for t in mix_factors:
                cand = [(1.0 - t) * a + t * b for a, b in zip(seq, g)]
                # enforce non‑negativity (numerical safety)
                cand = [max(0.0, x) for x in cand]
                # re‑normalise to keep the sum exactly √(2 n)
                s = float(np.sum(cand))
                if s <= 0:
                    continue
                cand = (np.array(cand) * (target_norm / s)).tolist()

                score = evaluate_sequence(cand)
                if best_local_score is None or score < best_local_score:
                    best_local_score = score
                    best_local_seq = cand

            # Accept the best mixture if it improves the overall best.
            if best_local_score is not None and best_local_score < best_score:
                best_score = best_local_score
                best_seq = best_local_seq.copy()
                print(f"[iter {iteration:04d}] improved → {best_score:.6f}")

            # Move the current point to the best local mixture (even if it
            # does not improve the global best – this drives the search).
            if best_local_seq is not None:
                seq = best_local_seq
        else:
            # -----------------------------------------------------------
            # 2.5  LP failed (usually because the current f is already
            #       optimal for its bound).  Apply a tiny random perturb‑
            #       ation to break symmetry.
            # -----------------------------------------------------------
            i, j = np.random.randint(n, size=2)
            # Transfer a small amount of mass from i to j.
            delta = np.random.randn() * 0.01 * max(seq)
            if delta > 0 and seq[i] > delta:
                seq[i] -= delta
                seq[j] += delta
            elif delta < 0 and seq[j] > -delta:
                seq[j] += delta
                seq[i] -= delta
            # Re‑normalise.
            seq = [max(0.0, x) for x in seq]
            s = float(np.sum(seq))
            if s > 0:
                seq = (np.array(seq) * (target_norm / s)).tolist()

        # ----------------------------------------------------------------
        # 2.6  Every few hundred iterations perform a small random reset
        #      to help escape possible plateaus.
        # ----------------------------------------------------------------
        if iteration % 200 == 0:
            for _ in range(10):
                idx = np.random.randint(n)
                seq[idx] = np.random.rand() * np.max(seq)
            seq = (np.array(seq) * (target_norm / float(np.sum(seq)))).tolist()

    # --------------------------------------------------------------------
    # Return the best sequence discovered.
    # --------------------------------------------------------------------
    print(f"[final] best score = {best_score:.6f}")
    return best_seq