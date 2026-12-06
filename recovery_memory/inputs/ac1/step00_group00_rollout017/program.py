"""
Propose a better step‑function sequence.

The algorithm improves the classic LP‑based iteration in three ways:

1. **Sparse LP** – the convolution constraints are built as a sparse
   matrix (SciPy/HiGHS) to keep memory and solve time reasonable even for
   n ≈ 5000.

2. **Adaptive mixing** – after solving the LP for a direction `g`,
   a cheap 1‑dimensional line search finds the optimal mixing coefficient
   `t ∈ (0,1]` that minimises the new max‑convolution value.  The previous
   implementation used a fixed `t = 0.01`, which converges very slowly.

3. **Robust exploration** – occasional random perturbations and
   occasional restarts from the best known sequence help escape local
   minima while keeping the whole run inside the 1000 s budget.

The evaluation for a normalised sequence (∑a_i = √(2n)) equals the
maximum entry of the self‑convolution, so minimising `max(conv(f,f))`
is exactly the goal.  The code returns the best sequence found
within the time limit.
"""
import time
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------


def _build_convolution_ub(f):
    """
    Build the sparse matrix A_ub for the constraints
          conv(f, b) <= M
    where conv(f, b)[k] = sum_i f[i] * b[k-i] .
    The matrix has shape (2*n-1, n); each row k contains the vector
    f shifted according to the convolution definition.
    """
    n = f.shape[0]
    rows = 2 * n - 1

    # For offset i (0 <= i < n) the diagonal consists of n entries equal to f[i].
    # Use scipy.sparse.diags with a (n, n) array where each row = f.
    # This creates exactly n diagonals with length n each.
    diag_data = np.tile(f, (n, 1))            # shape (n, n)
    offsets = np.arange(n, dtype=int)        # 0,1,…,n‑1
    A_conv = sparse.diags(diag_data, offsets, shape=(rows, n), format='csr')
    return A_conv


def solve_convolution_lp(f, M, time_limit=1.0):
    """
    Solve the LP:
        maximize   sum(b)
        subject to conv(f, b) <= M   (for every shift)
                   b >= 0
    Returns the optimal b as a dense 1‑D ndarray, or None on failure.
    """
    n = f.shape[0]
    # Build sparse constraint matrix
    A_conv = _build_convolution_ub(f)               # (2n‑1) × n
    # Non‑negativity constraints: -I * b <= 0
    A_nonneg = -sparse.identity(n, format='csr')
    # Stack vertically
    A_ub = sparse.vstack([A_conv, A_nonneg], format='csr')
    b_ub = np.hstack([np.full(2 * n - 1, M), np.zeros(n)])

    # Linear objective: maximize sum(b)  ⇔  minimize -sum(b)
    c = -np.ones(n)

    # HiGHS supports sparse matrices and a time limit.
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        method='highs',
        options={'time_limit': time_limit, 'presolve': True, 'disp': False}
    )
    if res.success:
        return res.x
    return None


def _best_mix(f, g, ff, fg, gg, current_M):
    """
    Find a mixing coefficient t∈[0,1] minimizing the max entry of
        conv( (1‑t) f + t g , (1‑t) f + t g )
    using a simple grid search.  Returns (t, new_max, new_seq).
    """
    # Pre‑compute values for the quadratic formula:
    # conv_t = (1‑t)^2 * ff + 2 t(1‑t) * fg + t^2 * gg
    best_t = 0.0
    best_val = current_M
    # Grid of 41 points is a good trade‑off between speed and precision.
    for t in np.linspace(0.0, 1.0, 41)[1:]:   # skip t = 0 (no change)
        coeff0 = (1.0 - t) ** 2
        coeff1 = 2.0 * t * (1.0 - t)
        coeff2 = t ** 2
        conv_t = coeff0 * ff + coeff1 * fg + coeff2 * gg
        val = conv_t.max()
        if val < best_val:
            best_val = val
            best_t = t
    if best_t == 0.0:
        # No improvement found on the grid – keep the old sequence.
        return 0.0, current_M, f
    new_seq = (1.0 - best_t) * f + best_t * g
    return best_t, best_val, new_seq


def _normalise(seq):
    """Scale seq so that its ℓ₁‑norm equals √(2·len(seq))."""
    seq = np.asarray(seq, dtype=float)
    n = seq.shape[0]
    target = np.sqrt(2.0 * n)
    s = seq.sum()
    if s == 0:
        # avoid division by zero – give a tiny uniform mass
        seq[:] = target / n
    else:
        seq *= (target / s)
    return seq


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------


def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a step‑function sequence with a low evaluation value.
    Returns the best sequence (as a list of floats) found before the
    time budget expires.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5.0          # small safety margin

    # ------------------------------------------------------------------
    # 1. Initialise the sequence
    # ------------------------------------------------------------------
    if 'height_sequence_1' in globals() and np.random.rand() < 0.5:
        # start from the provided construction
        seq = np.array(height_sequence_1, dtype=float)
    else:
        # random start – length chosen in a reasonable range
        n0 = np.random.randint(2500, 5000)
        seq = np.random.rand(n0)

    seq = _normalise(seq)                # ensure sum = √(2n)
    best_seq = seq.copy()
    best_val = evaluate_sequence(best_seq.tolist())
    print(f"[init] n={len(seq)}  eval={best_val:.6f}")

    iteration = 0
    no_improve_cnt = 0

    # ------------------------------------------------------------------
    # 2. Main optimisation loop
    # ------------------------------------------------------------------
    while time.time() < deadline:
        n = len(seq)
        # Re‑normalise occasionally (numeric drift)
        seq = _normalise(seq)

        # Current maximum convolution value (the quantity we are minimising)
        conv_ff = np.convolve(seq, seq)
        M = conv_ff.max()

        # Solve the LP to obtain a direction that can increase the ℓ₁‑norm
        # while respecting the current bound M.
        g_raw = solve_convolution_lp(seq, M, time_limit=1.0)

        if g_raw is None:
            # LP failed – perform a tiny random perturbation
            idx = np.random.randint(n)
            seq[idx] = max(0.0, seq[idx] + np.random.randn() * 0.005)
            continue

        # Normalise the LP solution to the same ℓ₁‑norm as seq.
        g = _normalise(g_raw)

        # Pre‑compute convolutions needed for the line search.
        conv_fg = np.convolve(seq, g)
        conv_gg = np.convolve(g, g)

        # Find the best mixing coefficient t.
        t, new_M, cand = _best_mix(seq, g, conv_ff, conv_fg, conv_gg, M)

        if t == 0.0:
            # No improvement – inject a small random move.
            idx = np.random.randint(n)
            seq[idx] = max(0.0, seq[idx] + np.random.randn() * 0.01)
            no_improve_cnt += 1
            continue

        # Evaluate the candidate (the cheap max‑conv value already
        # coincides with evaluate_sequence for normalised sequences).
        cand_val = new_M

        if cand_val < best_val - 1e-12:
            best_val = cand_val
            best_seq = cand.copy()
            seq = cand
            no_improve_cnt = 0
            iteration += 1
            print(f"[iter {iteration:4d}] improved to {best_val:.6f} (t={t:.3f})")
        else:
            # No global improvement – keep current sequence but try a
            # small random tweak to escape a flat region.
            idx = np.random.randint(n)
            seq[idx] = max(0.0, seq[idx] + np.random.randn() * 0.02)
            no_improve_cnt += 1

        # Periodic strong random restart from the best known sequence.
        if iteration % 80 == 0 and np.random.rand() < 0.15:
            seq = best_seq.copy()
            # Apply a moderate jitter to a few random positions.
            for _ in range(3):
                i = np.random.randint(len(seq))
                seq[i] = max(0.0, seq[i] + np.random.randn() * 0.1)

    # ------------------------------------------------------------------
    # 3. Return the best sequence found
    # ------------------------------------------------------------------
    print(f"[done] iterations={iteration} best_eval={best_val:.6f}")
    # Ensure the returned list obeys the checks in evaluate_sequence.
    final = np.maximum(0.0, best_seq)               # clip negatives
    final = np.minimum(1000.0, final)               # clip large values
    return final.tolist()