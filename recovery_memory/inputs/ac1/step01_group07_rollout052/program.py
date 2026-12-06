"""
Propose a non‑negative step function minimizing ``evaluate_sequence``.

The algorithm starts from the best known sequence (``height_sequence_1`` if
available, otherwise a uniform distribution) and repeatedly applies a
*linear‑program‑guided* re‑balancing:

1. Compute the discrete convolution f*f and the current peak M.
2. Build a tiny active set of convolution indices where the peak is attained
   (the K largest entries of f*f).  For each active index k we have a linear
   inequality   (f * g)[k] ≤ M  that is linear in the unknown vector g.
3. Solve the LP  

        maximise   1ᵀ g
        subject to A_ub·g ≤ M·1 , g ≥ 0

   where the rows of A_ub are the coefficient vectors of (f*g)[k] for the
   active indices.  The solution g may have an arbitrary ℓ₁‑norm; we
   normalise it to sum(g)=1.
4. Form a convex combination f←(1−t)·f+t·g (t is reduced if the new peak
   does not improve).  The combination preserves the sum‑to‑one normalisation.
5. Keep the best sequence seen (lowest 2·n·max(f*f)).

Only a few active rows are needed, so the LP is tiny (≈K·n variables,
K≈10–20).  Convolutions are computed by FFT for speed.  The whole
procedure runs until the time budget (default 1000 s) is exhausted and
returns the best sequence found.
"""

import time
import math
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# Helper functions (no closures)
# ----------------------------------------------------------------------


def _full_convolution_fft(a: np.ndarray) -> np.ndarray:
    """Linear convolution a*a using FFT (returns full 2·len(a)‑1 array)."""
    n = a.size
    L = 1 << ((2 * n - 1).bit_length())      # next power of two
    a_hat = np.fft.rfft(a, n=L)
    conv = np.fft.irfft(a_hat * a_hat, n=L)[: 2 * n - 1]
    return conv


def _score_from_seq(a: np.ndarray) -> float:
    """Exact value of evaluate_sequence for a sum‑normalised sequence."""
    n = a.size
    conv = _full_convolution_fft(a)
    return float(2.0 * n * conv.max())


def _active_indices(conv: np.ndarray, K: int = 12) -> np.ndarray:
    """
    Return the indices of the K largest entries of ``conv``.
    If conv is shorter than K, return all indices.
    """
    if K >= conv.size:
        return np.arange(conv.size, dtype=int)
    # argpartition is O(N); we then sort the selected ones for reproducibility
    idx = np.argpartition(conv, -K)[-K:]
    return np.sort(idx)


def _build_constraint_matrix(f: np.ndarray, active_idx: np.ndarray) -> sp.csr_matrix:
    """
    Build the sparse matrix A (size |active_idx| × len(f)) such that
        (A @ g)[r] = (f * g)[k_r]   for the r‑th active index k_r.
    """
    n = f.size
    rows = []
    cols = []
    data = []

    for r, k in enumerate(active_idx):
        # i runs over indices where 0 ≤ i < n and 0 ≤ k-i < n
        i_start = max(0, k - (n - 1))
        i_end = min(k, n - 1)
        # number of coefficients in this row
        length = i_end - i_start + 1
        rows.extend([r] * length)
        cols.extend(range(i_start, i_end + 1))
        # coefficient for column i is f[k - i]
        coeffs = f[k - np.arange(i_start, i_end + 1, dtype=int)]
        data.extend(coeffs.tolist())

    return sp.csr_matrix((data, (rows, cols)), shape=(len(active_idx), n), dtype=float)


def _solve_lp_max_sum(f: np.ndarray, M: float, active_idx: np.ndarray) -> np.ndarray:
    """
    Solve  maximise 1ᵀ g   subject to   A·g ≤ M·1 , g ≥ 0,
    where A is built from ``f`` and ``active_idx``.
    Returns the optimal g (may have arbitrary ℓ₁ norm).  If the LP is
    unbounded or fails, returns a zero vector.
    """
    n = f.size
    A = _build_constraint_matrix(f, active_idx)
    b = np.full(A.shape[0], M, dtype=float)
    c = -np.ones(n, dtype=float)                      # linprog minimises, so -c → maximise
    bounds = [(0.0, None)] * n

    # use HiGHS (fast, supports sparse matrix)
    res = opt.linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                      method="highs", options={"presolve": True})
    if not res.success:
        # LP failed – return a zero vector (handled later)
        return np.zeros_like(f)
    return res.x


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list:
    """
    Return a list of non‑negative heights that (hopefully) minimizes the
    ``evaluate_sequence`` objective.  The search uses an LP‑guided
    re‑balancing strategy described above and respects the given time budget.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5          # a small safety margin

    # --------------------------------------------------------------
    # Determine problem size and initialise the sequence f
    # --------------------------------------------------------------
    try:
        # Use the best known construction if present.
        f = np.array(globals()["height_sequence_1"], dtype=float)
        n = f.size
    except Exception:
        # Fallback: a moderate size that still gives good expressive power.
        n = 2000
        f = np.full(n, 1.0 / n, dtype=float)

    # Clean‑up: ensure non‑negative, normalise to a probability vector.
    f = np.maximum(f, 0.0)
    if f.sum() < 1e-12:
        f = np.full_like(f, 1.0 / n)
    else:
        f = f / f.sum()

    best_f = f.copy()
    best_score = _score_from_seq(best_f)

    # ------------------------------------------------------------------
    # Parameters for the iterative scheme
    # ------------------------------------------------------------------
    max_no_improve = 80          # after this many iterations without improvement
    no_improve_counter = 0
    iteration = 0
    t = 0.5                      # initial mixing weight
    min_t = 1e-4                 # stop reducing t when it becomes tiny
    epsilon = 1e-9               # to keep LP bounded (forces all f_i>0)

    while time.time() < deadline:
        iteration += 1

        # ----------------------------------------------------------
        # 1. Evaluate current sequence (full convolution)
        # ----------------------------------------------------------
        conv = _full_convolution_fft(f)
        M = conv.max()
        cur_score = 2.0 * n * M

        # keep the best ever
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_f = f.copy()
            no_improve_counter = 0
            print(f"[improve] iter={iteration}  score={best_score:.6f}")
        else:
            no_improve_counter += 1

        # ----------------------------------------------------------
        # 2. Build active set (indices of the largest convolution values)
        # ----------------------------------------------------------
        active_idx = _active_indices(conv, K=12)

        # ----------------------------------------------------------
        # 3. Solve LP to obtain a direction g
        # ----------------------------------------------------------
        # protect against zeros – a tiny epsilon makes the LP bounded
        f_lp = np.maximum(f, epsilon)
        f_lp = f_lp / f_lp.sum()
        g = _solve_lp_max_sum(f_lp, M, active_idx)

        # Unbounded / failure handling – fall back to a small random jitter
        if np.allclose(g, 0):
            jitter = np.random.randn(n) * 1e-4
            f = f + jitter
            f = np.maximum(f, 0.0)
            f = f / f.sum()
            continue

        # Normalise g to a probability vector (the LP maximises its ℓ₁‑norm)
        sum_g = g.sum()
        if sum_g <= 0:
            # degenerate solution – add jitter and continue
            f = f + np.random.randn(n) * 1e-4
            f = np.maximum(f, 0.0)
            f = f / f.sum()
            continue
        g_norm = g / sum_g

        # ----------------------------------------------------------
        # 4. Line search on mixing weight t
        # ----------------------------------------------------------
        accepted = False
        t_try = t
        while t_try > min_t:
            f_candidate = (1.0 - t_try) * f + t_try * g_norm
            f_candidate = np.maximum(f_candidate, 0.0)
            f_candidate /= f_candidate.sum()
            conv_cand = _full_convolution_fft(f_candidate)
            M_cand = conv_cand.max()
            if M_cand < M * (1.0 - 1e-7):          # any strict decrease is good
                f = f_candidate
                accepted = True
                # optionally increase t a little for the next round
                t = min(0.9, t_try * 1.1)
                break
            t_try *= 0.5

        if not accepted:
            # mixing did not lower the peak – shrink t for future attempts
            t = max(min_t, t * 0.7)

        # ----------------------------------------------------------
        # 5. Stagnation handling – occasional random restart
        # ----------------------------------------------------------
        if no_improve_counter >= max_no_improve:
            # inject a fresh random Dirichlet‑draw but keep a trace of the best
            f = np.random.rand(n)
            f = f / f.sum()
            no_improve_counter = 0
            t = 0.5
            print(f"[restart] iter={iteration}")

    # ----------------------------------------------------------------------
    # Return the best sequence (as plain Python list)
    # ----------------------------------------------------------------------
    print(f"[final] best_score={best_score:.6f}")
    return best_f.tolist()