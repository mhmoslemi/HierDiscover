"""
search algorithm for a low‑value step function

The evaluation metric is   E(a) = 2·n·max(conv(a,a)) / (sum(a)^2)
and is invariant under scaling of the sequence.
The algorithm works with a *normalized* sequence (sum = 1) and
iteratively improves it.

Core ideas
----------
* For the current sequence f we solve a linear program that finds a
  direction g with a *larger* ℓ₁‑norm while keeping the cross‑convolution
  `conv(f,g)` bounded by the present maximum `M = max(conv(f,f))`.
  The constraints are imposed only on a modest subset of shifts,
  which keeps the LP small (≈250 constraints for a length of ∼7000).

* After obtaining g we perform a line‑search over several mixing
  coefficients `t ∈ (0,1]` and evaluate the exact self‑convolution of
  the mixture `f_t = (1‑t)·f + t·g`.  The best `t` (if any) yields a new
  sequence with a smaller evaluation value.

* If no improvement is found a small random redistribution is applied
  to escape possible plateaus.  Periodically a full random restart is
  performed.

* All convolutions are computed with an FFT based routine, which is
  fast for the long vectors used here.

The routine runs for the allotted time budget (default 1000 s)
and returns the best sequence found as a plain list of floats.
"""

import numpy as np
import time
from scipy.optimize import linprog


def _conv_full(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """FFT based full linear convolution of two 1‑D real arrays."""
    size = len(a) + len(b) - 1
    nfft = 1 << (size - 1).bit_length()          # next power of two
    fa = np.fft.rfft(a, n=nfft)
    fb = np.fft.rfft(b, n=nfft)
    conv = np.fft.irfft(fa * fb, n=nfft)[:size]
    return conv


def _build_lp_matrix(f: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """
    Build the matrix A such that (A @ g)_k = (f * g)[shifts[k]].
    Only the rows corresponding to the given shifts are constructed.
    """
    n = f.size
    mat = np.zeros((shifts.size, n), dtype=np.float64)
    for row, k in enumerate(shifts):
        # indices j for which 0 <= k-j < n  <=>  max(0,k-n+1) <= j <= min(k,n-1)
        j_start = max(0, k - (n - 1))
        j_end = min(k, n - 1)
        # fill the slice in one go
        js = np.arange(j_start, j_end + 1, dtype=np.int64)
        mat[row, j_start:j_end + 1] = f[k - js]
    return mat


def _solve_lp_direction(f: np.ndarray, M: float, shift_set: np.ndarray) -> np.ndarray | None:
    """
    Solve   max sum(g)  s.t.  conv(f,g)[shift] <= M  for all `shift` in `shift_set`,
    with g >= 0.  Returns the optimal g or None if the LP fails.
    """
    n = f.size
    A = _build_lp_matrix(f, shift_set)
    b = np.full(A.shape[0], M, dtype=np.float64)

    # maximise sum(g)  -> minimise -sum(g)
    c = -np.ones(n, dtype=np.float64)

    # bounds: g_i >= 0
    bounds = [(0, None)] * n

    # use HiGHS (the default) – it is fast for dense problems of this size
    result = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs",
                     options={"presolve": True, "time_limit": 5.0})
    if result.success:
        return result.x
    return None


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Return a step‑function (list of non‑negative heights) that minimizes
    `evaluate_sequence`.  The search proceeds for roughly `budget_s` seconds.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5.0   # a small safety margin

    # ------------------------------------------------------------------ #
    # initialise ------------------------------------------------------- #
    try:
        # use the globally available best construction if present
        init = np.array(height_sequence_1, dtype=np.float64)
    except Exception:
        # fall back to a uniformly random vector of moderate length
        n0 = np.random.randint(300, 800)
        init = np.random.rand(n0).astype(np.float64)

    init = np.maximum(0.0, init)
    if init.sum() == 0.0:
        init = np.ones_like(init)

    # normalise to sum = 1 (the objective is scale‑invariant)
    f = init / init.sum()

    best_seq = f.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[init] length={len(f)}  score={best_score:.6f}")

    # ------------------------------------------------------------------ #
    # main optimisation loop ------------------------------------------- #
    iter_no = 0
    no_improve = 0
    # parameters controlling the LP – we keep them fairly static
    max_constraints = 250          # target number of convolution constraints
    line_search_ts = [0.001, 0.005, 0.01, 0.02, 0.05,
                      0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]

    while time.time() < deadline:
        iter_no += 1
        n = f.size

        # ----- current statistics -------------------------------------------------
        conv_ff = _conv_full(f, f)                     # length 2n‑1
        M = conv_ff.max()
        # identify the shift where the maximum occurs – a good anchor for constraints
        k_max = int(np.argmax(conv_ff))

        # ----- choose a set of shifts for the LP ---------------------------------
        # central window around the current maximum
        win = max(1, int(0.01 * n))
        central = np.arange(max(0, k_max - win),
                            min(2 * n - 2, k_max + win) + 1,
                            dtype=np.int64)

        # a sparse sampling of the whole range (to keep the LP safe)
        step = max(1, (2 * n - 1) // max_constraints)
        sampled = np.arange(0, 2 * n - 1, step, dtype=np.int64)

        # union without duplicates
        shift_set = np.unique(np.concatenate((central, sampled)))

        # ----- solve the LP to get a promising direction -------------------------
        g = _solve_lp_direction(f, M, shift_set)

        if g is None:
            # LP failed – apply a tiny random redistribution and continue
            i, j = np.random.choice(n, size=2, replace=False)
            delta = min(f[i], np.random.rand() * 0.02)
            f[i] -= delta
            f[j] += delta
            f = np.maximum(f, 0.0)
            f /= f.sum()
            continue

        # ----- pre‑compute the three convolutions needed for the line search -----
        conv_fg = _conv_full(f, g)
        conv_gg = _conv_full(g, g)

        # ----- line search over mixing coefficients -------------------------------
        improved = False
        for t in line_search_ts:
            ft = (1.0 - t) * f + t * g
            ft_sum = ft.sum()
            if ft_sum == 0.0:
                continue
            ft /= ft_sum                     # keep sum = 1

            # conv(ft,ft) = (1‑t)²·FF + 2t(1‑t)·FG + t²·GG   (element‑wise)
            coeff0 = (1.0 - t) ** 2
            coeff1 = 2.0 * t * (1.0 - t)
            coeff2 = t * t
            conv_ft = coeff0 * conv_ff + coeff1 * conv_fg + coeff2 * conv_gg
            M_ft = conv_ft.max()
            score = 2.0 * n * M_ft / (ft_sum ** 2)   # ft_sum is 1, kept for completeness

            if score < best_score:
                best_score = score
                best_seq = ft.copy()
                f = ft                                   # accept as the new current point
                improved = True
                print(f"[iter {iter_no:04d}] t={t:.3f} → score={score:.6f}")
                break   # exit the t‑loop – we take the first improvement

        if improved:
            no_improve = 0
            continue

        # ----- no improvement: apply a small stochastic perturbation ------------
        no_improve += 1
        if no_improve % 15 == 0:
            # larger shuffle every few unsuccessful steps
            i, j = np.random.choice(n, size=2, replace=False)
            delta = min(f[i], np.random.rand() * 0.05)
            f[i] -= delta
            f[j] += delta
        else:
            # tiny jitter
            idx = np.random.randint(n)
            f[idx] = max(0.0, f[idx] + np.random.randn() * 0.002)

        f = np.maximum(f, 0.0)
        f /= f.sum()

        # ----- occasional full restart to escape deep local minima --------------
        if no_improve > 60 and iter_no % 30 == 0:
            f = np.random.rand(n)
            f /= f.sum()
            no_improve = 0
            print(f"[iter {iter_no:04d}] random restart (len={n})")

    # final conversion to Python list (evaluate_sequence expects a list)
    print(f"[done] best score achieved: {best_score:.6f}  length = {len(best_seq)}")
    return best_seq.tolist()