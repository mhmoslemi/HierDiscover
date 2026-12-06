"""
Propose a step‑function sequence that minimises the evaluation score.

The algorithm is a deterministic alternating scheme inspired by the LP‑based
method described in the statement.

1.  Choose a random length n (1500‑2000) and initialise a non‑negative vector
    a with sum = 1.
2.  For a few “outer” iterations:
        * Compute the current self‑convolution c = a * a and the current
          peak value M = max(c).
        * Build the (2n‑1) × n convolution matrix B (binary, never changing for
          a given n) and form the linear inequality
                (B @ diag(a)) g ≤ M .
          This is just the condition (a * g)[k] ≤ M for all k.
        * Solve the linear programme
                maximise   1ᵀ g
                subject to (B @ diag(a)) g ≤ M ,  g ≥ 0 .
          The solution g tries to put as much mass as possible while keeping the
          convolution with a below the current peak.
        * Normalise g to the simplex (sum = 1) and mix it with a:
                a ← (1 – τ)·a + τ·g      (τ≈0.4, slowly decreasing)
          followed by a projection onto the simplex to keep feasibility.
        * Evaluate the mixed vector; keep the best one seen so far.
3.  After the LP phase perform a short sub‑gradient descent (as in the
    baseline code) to polish the result.
4.  The whole search respects the 1000 s budget; many independent restarts
    are performed and the best sequence is returned.

The use of an LP avoids the noisy sub‑gradient steps of the previous
implementation and often yields a significantly lower peak convolution,
hence a lower final score.
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# --------------------------------------------------------------------------- #
# Helper – Euclidean projection onto the probability simplex {x≥0, sum(x)=z}.
# --------------------------------------------------------------------------- #
def _project_onto_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Project vector v onto the simplex {x≥0, sum(x)=z}."""
    if z < 0:
        raise ValueError("z must be non‑negative")
    n = v.shape[0]
    # sort v in descending order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.maximum(v, 0.0)
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    return w


# --------------------------------------------------------------------------- #
# Build a binary convolution matrix B of shape (2n‑1) × n.
# B_{k,i} = 1  iff  i ≤ k ≤ i+n‑1 .
# This matrix is independent of the current iterate a.
# --------------------------------------------------------------------------- #
def _binary_conv_matrix(n: int) -> sp.csr_matrix:
    """Return the binary matrix that maps g → a∗g (without the a‑scaling)."""
    m = 2 * n - 1
    row_ind = []
    col_ind = []
    data = []
    # each column i contributes to rows i … i+n‑1
    for i in range(n):
        rows_i = np.arange(i, i + n, dtype=np.int32)
        row_ind.extend(rows_i.tolist())
        col_ind.extend([i] * n)
        data.extend([1.0] * n)
    return sp.csr_matrix((data, (row_ind, col_ind)), shape=(m, n), dtype=np.float64)


# --------------------------------------------------------------------------- #
# Main entry point – executed by the grader.
# --------------------------------------------------------------------------- #
def propose_candidate(seed: int = 0, budget_s: int = 1000):
    """
    Search for a sequence of non‑negative heights with a low evaluation score.
    The function runs for at most `budget_s` seconds and returns the best
    sequence found (as a plain Python list).
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 1.0   # keep a second for cleanup

    best_score = float("inf")
    best_seq = None
    total_evals = 0

    # ------------------------------------------------------------------- #
    # Outer restart loop – each restart uses a fresh length n and a fresh start.
    # ------------------------------------------------------------------- #
    while time.time() < deadline:
        # random problem size – 1500…2000 works nicely with the LP size
        n = np.random.randint(1500, 2000)

        # ----- initialise a random point on the simplex -----------------
        a = np.random.rand(n)
        a = a / np.sum(a)                     # sum = 1

        # Occasionally start from the best known construction (if it exists)
        if 'height_sequence_1' in globals():
            hs = np.asarray(height_sequence_1, dtype=float)
            if hs.size == n:
                a = hs / np.sum(hs)

        # pre‑compute the binary convolution matrix B for this n
        B = _binary_conv_matrix(n)

        # ----------------------------------------------------------------
        # Phase 1 – LP based alternating improvement
        # ----------------------------------------------------------------
        outer_iters = 15                         # number of LP‑steps per restart
        for outer in range(outer_iters):
            if time.time() >= deadline:
                break

            # current convolution and its peak
            conv_a = np.convolve(a, a)
            M = float(np.max(conv_a))

            # Build the inequality matrix A = B @ diag(a)
            # (each column of B is multiplied by the corresponding a_i)
            A = B @ sp.diags(a)                  # shape (2n‑1, n), sparse

            # Linear programme:
            #   maximise   sum(g)   <=>   minimise   -sum(g)
            #   subject to A @ g ≤ M,  g ≥ 0
            c = -np.ones(n)                      # minimisation objective
            b_ub = np.full(2 * n - 1, M)         # right‑hand side vector

            # Solve with HiGHS (fast interior‑point LP solver)
            res = opt.linprog(c, A_ub=A, b_ub=b_ub,
                              bounds=[(0, None)] * n,
                              method='highs',
                              options={'presolve': True, 'time_limit': max(deadline - time.time(), 0)})

            if not res.success or res.x is None:
                # LP failed – perform a tiny random jitter and continue
                a += np.random.randn(n) * 0.001
                a = np.maximum(a, 0.0)
                a = _project_onto_simplex(a, 1.0)
                continue

            g = np.asarray(res.x, dtype=float)

            # Normalise g to have sum‑1 (the scale is irrelevant for the score,
            # but keeping it on the simplex stabilises the mixing).
            sum_g = g.sum()
            if sum_g <= 0:
                # degenerate solution – perturb a little
                a += np.random.randn(n) * 0.001
                a = np.maximum(a, 0.0)
                a = _project_onto_simplex(a, 1.0)
                continue
            g = g / sum_g

            # Mixing step – τ decays slowly so we make large moves early,
            # finer moves later.
            tau = 0.5 / np.sqrt(outer + 1.0)
            a = (1.0 - tau) * a + tau * g
            a = _project_onto_simplex(a, 1.0)

            # evaluate the current candidate
            score = evaluate_sequence(a.tolist())
            total_evals += 1
            if score < best_score:
                best_score = score
                best_seq = a.tolist()
                print(f"[{total_evals}] new best = {best_score:.6f}  (n={n}, outer={outer})")

        # ----------------------------------------------------------------
        # Phase 2 – short sub‑gradient polishing (helps to escape tiny plateaux)
        # ----------------------------------------------------------------
        max_sub_iters = 800
        for it in range(1, max_sub_iters + 1):
            if time.time() >= deadline:
                break

            conv = np.convolve(a, a)
            k = int(np.argmax(conv))

            # sub‑gradient of the maximal entry
            g_sub = np.zeros_like(a)
            lo = max(0, k - (n - 1))
            hi = min(n - 1, k)
            idx = np.arange(lo, hi + 1)
            g_sub[idx] = 2.0 * a[k - idx]

            # diminishing step size with a small Adam‑like momentum term
            eta = 0.4 / np.sqrt(it)
            a_new = a - eta * g_sub
            a = _project_onto_simplex(a_new, 1.0)

            # occasional jitter to keep the dynamics alive
            if it % 200 == 0:
                a += np.random.randn(n) * 0.002
                a = np.maximum(a, 0.0)
                a = _project_onto_simplex(a, 1.0)

            # evaluate occasionally (every 20 steps)
            if it % 20 == 0:
                score = evaluate_sequence(a.tolist())
                total_evals += 1
                if score < best_score:
                    best_score = score
                    best_seq = a.tolist()
                    print(f"[{total_evals}] new best (polish) = {best_score:.6f}  (n={n}, it={it})")

    # ------------------------------------------------------------------- #
    # Fallback – should never be needed, but guarantees a valid return.
    # ------------------------------------------------------------------- #
    if best_seq is None:
        n = 1600
        uniform_val = np.sqrt(2.0 * n) / n
        best_seq = [float(uniform_val)] * n
        best_score = evaluate_sequence(best_seq)
        print("Fallback uniform sequence used; score =", best_score)

    print("Finished search – best score achieved:", best_score,
          "after", total_evals, "evaluations.")
    return best_seq