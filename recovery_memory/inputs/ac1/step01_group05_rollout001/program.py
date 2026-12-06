"""
Propose a better sequence using an LP‑based “peak‑shaving” step.

The evaluation function is homogeneous, so we keep the sum of the
coefficients fixed to 1.  For a given sequence f we compute its peak
autocorrelation M = max_k (f*f)[k].  The linear program

    maximise   1ᵀ b
    subject to  f * b ≤ M          (element‑wise convolution)
                b ≥ 0

finds a non‑negative vector b with the same peak bound but with a
larger L¹‑norm.  After normalising b to have the same sum as f we
mix it with f:
        f ← (1‑t)·f + t·b̂ ,   0 < t ≤ 1

which never increases the peak and often reduces it.  Repeating the
LP step (with a small number of updates) quickly drives the peak down.
The algorithm performs many independent restarts within the time budget,
keeps the best sequence seen and falls back to a uniform sequence if
nothing is found.

The LP is solved with SciPy’s sparse “highs” solver, which handles
~2000 variables and ~4000 constraints comfortably.
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# Helper: build the convolution matrix A such that A @ b = f * b
# ----------------------------------------------------------------------
def _conv_matrix(f: np.ndarray) -> sp.csc_matrix:
    """
    Return a sparse matrix A of shape (2*len(f)-1, len(f)) with
    A @ b == np.convolve(f, b) for any vector b.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    cols = n
    # offsets 0,…,n‑1 give the required Toeplitz structure.
    offsets = np.arange(n, dtype=int)
    # each offset j uses the same coefficient f[j] on the whole diagonal
    data = [np.full(cols, float(fj), dtype=float) for fj in f]
    A = sp.diags(data, offsets, shape=(rows, cols), format="csc")
    return A


# ----------------------------------------------------------------------
# Helper: solve the LP for the current f and its peak M
# ----------------------------------------------------------------------
def _lp_max_sum_under_peak(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve
        maximise   1ᵀ b
        subject to  f * b ≤ M
                    b ≥ 0
    and return the optimal b (as a dense ndarray).  Return None on failure.
    """
    n = f.shape[0]
    A = _conv_matrix(f)                         # (2n‑1) × n sparse matrix
    ub = np.full(2 * n - 1, M, dtype=float)    # right‑hand side of A @ b ≤ M
    c = -np.ones(n, dtype=float)               # minimise –sum(b) == maximise sum(b)

    # bounds for each variable: b_i ≥ 0, no upper bound
    bounds = [(0, None)] * n

    # solve with the HiGHS interior‑point solver (sparse, fast)
    res = opt.linprog(c, A_ub=A, b_ub=ub, bounds=bounds,
                      method="highs", options={"presolve": True})
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
# Main entry point required by the grader
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 0, budget_s: int = 1000):
    """
    Return a list of non‑negative heights (the best sequence found).

    The routine respects a wall‑clock budget of `budget_s` seconds.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 1.0      # leave 1 s margin

    best_seq = None
    best_score = float("inf")
    total_lp_calls = 0
    total_evals = 0

    # Helper to evaluate and possibly update the global best
    def _maybe_update(seq: np.ndarray):
        nonlocal best_seq, best_score, total_evals
        score = evaluate_sequence(seq.tolist())
        total_evals += 1
        if score < best_score:
            best_score = score
            best_seq = seq.tolist()
            print(f"[{total_evals}] new best = {best_score:.6f} "
                  f"(len={len(seq)})")
        return score

    # ------------------------------------------------------------------
    # Main search loop – many short restarts
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # Random length in the sweet‑spot discovered earlier
        n = np.random.randint(1500, 2000)

        # Initialise.  Prefer the global sequence `height_sequence_1`
        # if it exists and has a compatible length, otherwise start random.
        init = globals().get("height_sequence_1")
        if isinstance(init, (list, tuple, np.ndarray)) and len(init) == n:
            a = np.array(init, dtype=float)
        else:
            a = np.random.rand(n)
        # Normalise to sum = 1 (the evaluation is homogeneous)
        a = a / np.sum(a)

        # Parameters for the inner LP‑based refinement
        max_updates = 12          # LP solves per restart
        t = 0.25                  # mixing weight (1‑t)·f + t·b̂

        # ------------------------------------------------------------------
        # Iterative refinement for the current restart
        # ------------------------------------------------------------------
        for upd in range(max_updates):
            if time.time() >= deadline:
                break

            # 1) current peak
            conv = np.convolve(a, a)            # length 2n‑1
            M = np.max(conv)

            # 2) solve LP: maximise L1 norm under the same peak bound
            b_opt = _lp_max_sum_under_peak(a, M)
            total_lp_calls += 1
            if b_opt is None:
                # LP failed – abort this restart early
                break

            sum_b = np.sum(b_opt)
            if sum_b < 1e-12:                  # numerical safety
                break

            # 3) rescale to keep the total mass = 1
            b_norm = b_opt / sum_b

            # 4) convex combination – does not change the sum
            a = (1.0 - t) * a + t * b_norm

            # 5) occasional tiny jitter to escape shallow plateaus
            if upd % 4 == 0:
                jitter = np.random.randn(n) * 1e-4
                a = np.maximum(a + jitter, 0.0)
                a = a / np.sum(a)             # re‑normalise

            # 6) evaluate current candidate
            _maybe_update(a)

        # End of one restart – loop again if time permits

    # ------------------------------------------------------------------
    # Fallback in the unlikely case that nothing was discovered
    # ------------------------------------------------------------------
    if best_seq is None:
        n_fallback = 1800
        uniform_val = 1.0 / n_fallback
        best_seq = [uniform_val] * n_fallback
        best_score = evaluate_sequence(best_seq)
        print("Fallback uniform sequence used; score =", best_score)

    print(f"Search finished – best score {best_score:.6f} "
          f"after {total_evals} evaluations, {total_lp_calls} LP calls.")
    return best_seq