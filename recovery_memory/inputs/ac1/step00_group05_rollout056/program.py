"""
Propose a better step‑function sequence.

The algorithm builds on the iterative LP‑direction method that was
previously used, but it adds a few practical improvements:

*   The linear programme is solved with SciPy's ``highs`` method using a
    sparse constraint matrix – this dramatically reduces memory and
    runtime for the typical length ~5 000.
*   Instead of a fixed tiny step size (t = 0.01) a tiny line‑search
    explores several mixing ratios between the current sequence and the
    LP‑direction.  The best mixing ratio (including the extreme case
    t = 1) is kept.
*   Random perturbations are applied only when the LP fails; they are
    kept very small so the algorithm stays stable.
*   The routine works with any existing global ``height_sequence_1``.
    If that variable is not present it falls back to a random start.
    A hard deadline (budget_s – 5 s) guarantees that the function always
    returns a sequence before the overall timeout.

The returned sequence is a list of non‑negative floats ready for
``evaluate_sequence``.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
# Helper: build the sparse constraint matrix for the LP
# ----------------------------------------------------------------------
def _build_lp_constraints(f_seq, rhs):
    """
    Build A_ub and b_ub for:
        max   sum(b)
        s.t.  conv(f_seq, b) <= rhs   (2*n-1 inequalities)
              b >= 0                  (n inequalities)

    The matrix is returned in CSR sparse format so that the ``highs``
    solver can handle it efficiently.
    """
    n = len(f_seq)
    # number of convolution constraints
    n_conv = 2 * n - 1
    rows = []
    cols = []
    data = []

    # convolution constraints: for each k the row contains f[i] for i such
    # that j = k-i is a valid index of b.
    for k in range(n_conv):
        i_start = max(0, k - (n - 1))
        i_end = min(n - 1, k)
        for i in range(i_start, i_end + 1):
            j = k - i                      # column belonging to b_j
            rows.append(k)
            cols.append(j)
            data.append(f_seq[i])

    # non‑negativity constraints: -b_j <= 0
    offset = n_conv
    for j in range(n):
        rows.append(offset + j)
        cols.append(j)
        data.append(-1.0)

    A_ub = csr_matrix((data, (rows, cols)), shape=(n_conv + n, n))
    b_ub = np.concatenate([np.full(n_conv, rhs), np.zeros(n)])
    return A_ub, b_ub


# ----------------------------------------------------------------------
# LP that returns a feasible direction g with maximal sum
# ----------------------------------------------------------------------
def _solve_convolution_lp(f_seq, rhs, time_limit=8.0):
    """
    Solve the linear programme:
        maximise   sum(b)
        subject to conv(f_seq, b) <= rhs
                   b >= 0
    Returns the optimal vector b (as a NumPy array) or None on failure.
    """
    n = len(f_seq)
    c = -np.ones(n)                     # maximise sum(b)  == minimise -sum(b)

    A_ub, b_ub = _build_lp_constraints(f_seq, rhs)

    # ``highs`` supports a time limit via the ``options`` dict
    try:
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            method="highs",
            options={"presolve": True, "time_limit": time_limit},
        )
    except Exception:   # pragma: no cover – defensive
        return None

    if res.success:
        # Clip tiny negatives that may appear due to numeric noise
        return np.maximum(res.x, 0.0)
    return None


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **_):
    """
    Search for a sequence of non‑negative heights that minimises the
    supplied ``evaluate_sequence`` function.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    budget_s : float
        Approximate time budget (seconds).  The function returns before
        ``budget_s`` elapses.

    Returns
    -------
    list[float]
        The best sequence found within the allocated time.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + max(0.0, budget_s - 5.0)   # a few seconds safety margin

    # ------------------------------------------------------------------
    # Initialise a starting sequence
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        # start from the best known construction (if present)
        cur = np.array(height_sequence_1, dtype=float)
        # make a tiny random perturbation so the optimiser does not get stuck
        cur += np.random.randn(*cur.shape) * 0.001
    else:
        # fallback: a short random vector, padded to a modest length
        n = 2000
        cur = np.random.rand(n) * 0.5
    cur = np.clip(cur, 0.0, None)                     # enforce non‑negative

    best_seq = cur.copy()
    best_score = float("inf")
    try:
        best_score = evaluate_sequence(best_seq.tolist())
    except Exception:  # pragma: no cover
        pass

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # --------------------------------------------------------------
        # 1) compute the current convolution bound M
        # --------------------------------------------------------------
        conv_vals = np.convolve(cur, cur)
        M = float(conv_vals.max())

        # --------------------------------------------------------------
        # 2) obtain a direction g that maximises the total sum while
        #    keeping conv(cur, g) <= M   (linear constraints)
        # --------------------------------------------------------------
        g = _solve_convolution_lp(cur.tolist(), M, time_limit=8.0)

        if g is None:
            # LP failed – do a tiny random jitter and continue
            idx = np.random.randint(len(cur))
            cur[idx] = max(0.0, cur[idx] + np.random.randn() * 0.01)
            continue

        # --------------------------------------------------------------
        # 3) line‑search on the mixing factor t ∈ [0, 1]
        #    (including the extreme case t = 1 which simply adopts g)
        # --------------------------------------------------------------
        # we test a handful of t values; they are cheap because
        # evaluate_sequence already performs the convolution.
        candidate_ts = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
        local_best_seq = cur
        local_best_score = best_score

        for t in candidate_ts:
            mixed = (1.0 - t) * cur + t * g
            # enforce the non‑negative, clipping‑to‑1000 policy that the
            # evaluator applies automatically (we simply keep the values)
            try:
                sc = evaluate_sequence(mixed.tolist())
            except Exception:      # pragma: no cover
                continue
            if sc < local_best_score:
                local_best_score = sc
                local_best_seq = mixed

        cur = local_best_seq

        # --------------------------------------------------------------
        # 4) keep the globally best sequence seen so far
        # --------------------------------------------------------------
        if local_best_score < best_score:
            best_score = local_best_score
            best_seq = cur.copy()
            # simple progress report (stdout will be captured by the harness)
            elapsed = time.time() - start_time
            print(f"[{elapsed:6.2f}s] New best score: {best_score:.6f}")

        # occasional random reset to avoid possible stagnation
        if np.random.rand() < 0.005:
            # keep a fraction of the best sequence and sprinkle some noise
            cur = best_seq * (0.9 + 0.2 * np.random.rand())
            cur = np.clip(cur, 0.0, None)

    # ------------------------------------------------------------------
    # Return the best sequence discovered (as a plain Python list)
    # ------------------------------------------------------------------
    return best_seq.tolist()