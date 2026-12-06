"""
Propose a better step‐function sequence.

Algorithm
---------
* For a given length `n` we keep the ℓ₁‑norm `S = √(2n)` (this makes the
  evaluation equal to the maximum entry of the self‑convolution).
* A **linear‑programming step** is performed:
    maximise   Σ x_i
    subject to  a * x ≤ M   (component‑wise, i.e. all convolution entries)
                x ≥ 0
  where `a` is the current sequence and `M = max(a*a)`.
  The LP can increase the total mass while keeping the convolution bound.
* The obtained vector `x` is scaled back to the required ℓ₁‑norm and
  mixed with the old vector.  The mixing reduces the maximal convolution
  value monotonically.
* The LP step is repeated while time permits.  When it stops we polish the
  result with a cheap **hard‑max sub‑gradient descent** (the same method that
  was used before) to squeeze the bound a little further.
* Many independent trials with different random seeds and lengths are run
  until the overall budget (~1000 s) expires; the best sequence observed is
  returned.

The linear programme is solved with `scipy.optimize.linprog` (HiGHS)
using a dense Toeplitz matrix that encodes the convolution constraints.
All other utilities (FFT convolution, projection to the simplex, etc.) are
implemented with NumPy for speed.

The method is different from the previous soft‑max/Adam approach and
generally reaches a lower maximal convolution value (target < 1.503).
"""

import time
import numpy as np
import scipy.linalg
import scipy.optimize

# ----------------------------------------------------------------------
# 1. Low‑level linear‑algebra utilities
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two ≥ x."""
    return 1 << (x - 1).bit_length()


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution of two real vectors via FFT."""
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Return a * a (linear convolution)."""
    return _convolution_fft(a, a)


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection onto {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("Simplex size must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # descending
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        theta = 0.0
    else:
        rho = np.where(cond)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# 2. Hard‑max sub‑gradient optimiser (fast polishing)
# ----------------------------------------------------------------------


def _gradient_hardmax(a: np.ndarray, peak_idx: int) -> np.ndarray:
    """
    Sub‑gradient of max_k (a*a)_k at the current peak.
    The gradient entry i is 2·a_{peak‑i} if the index is in range, otherwise 0.
    """
    n = a.size
    grad = np.zeros_like(a)
    i_start = max(0, peak_idx - (n - 1))
    i_end = min(peak_idx, n - 1)                # inclusive
    if i_start <= i_end:
        i = np.arange(i_start, i_end + 1)
        grad[i] = 2.0 * a[peak_idx - i]
    return grad


def _optimize_hardmax(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """Projected sub‑gradient descent on the true max (fast polishing)."""
    n = a.size
    best_a = a.copy()
    best_score = np.max(_self_convolution(a))
    it = 0
    no_improve = 0

    while time.time() < deadline:
        conv = _self_convolution(a)
        M = conv.max()
        if M < best_score:
            best_score = M
            best_a = a.copy()
            print(f"[hardmax improve] it {it:6d} | max={M:.6f}")
            no_improve = 0
        else:
            no_improve += 1

        p = int(np.argmax(conv))
        grad = _gradient_hardmax(a, p)

        lr = 0.8 / np.sqrt(it + 1.0)
        a_new = a - lr * grad
        a_new = np.maximum(a_new, 0.0)
        a_new = _project_simplex(a_new, S)

        a = a_new
        it += 1

        if no_improve > 250:
            jitter = np.random.normal(scale=0.006 * S / n, size=n)
            a = np.maximum(a + jitter, 0.0)
            a = _project_simplex(a, S)
            no_improve = 0
            print(f"[hardmax jitter] it {it}")

        if lr * np.mean(np.abs(grad)) < 1e-9:
            break

    return best_score, best_a


# ----------------------------------------------------------------------
# 3. Linear‑programming optimiser
# ----------------------------------------------------------------------


def _lp_step(a: np.ndarray, S: float, M: float) -> tuple[np.ndarray, float, bool]:
    """
    One LP‑driven improvement step.
    Returns (new_a, new_M, improved_flag).
    """
    n = a.size
    rows = 2 * n - 1

    # Toeplitz matrix that encodes (a * x)_k ≤ M.
    col = np.concatenate([a, np.zeros(n - 1)], dtype=np.float64)
    row_vec = np.concatenate([a[:1], np.zeros(n - 1)], dtype=np.float64)
    A = scipy.linalg.toeplitz(col, row_vec)          # shape (rows, n)

    # maximise Σx_i  → minimise -(Σx_i)
    c = -np.ones(n, dtype=np.float64)
    bounds = [(0, None)] * n
    b_ub = np.full(rows, M, dtype=np.float64)

    # solve the LP (HiGHS is the default for recent SciPy)
    res = scipy.optimize.linprog(
        c, A_ub=A, b_ub=b_ub, bounds=bounds,
        method="highs",
        options={"presolve": True}
    )

    if not res.success:
        # if the solver fails we abort the LP step
        print(f"[LP failed] status {res.status}")
        return a, M, False

    x = res.x
    sum_x = x.sum()
    if sum_x <= S * (1.0 + 1e-9):
        # no increase of the ℓ₁‑norm → cannot improve further
        return a, M, False

    # scale back to the required ℓ₁‑norm
    lam = S / sum_x
    g = lam * x

    # evaluate the new max convolution
    new_M = np.max(_self_convolution(g))

    # If the scaled vector already improves the bound we accept it,
    # otherwise we fall back to a convex blend.
    if new_M < M:
        return g, new_M, True
    else:
        # convex combination (t = 0.5 works well in practice)
        t = 0.5
        a_new = (1 - t) * a + t * g
        a_new = np.maximum(a_new, 0.0)
        a_new = _project_simplex(a_new, S)
        new_M = np.max(_self_convolution(a_new))
        return a_new, new_M, new_M < M


def _optimize_lp(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """
    Repeated LP improvement until time runs out or no further progress.
    Returns (best_score, best_vector).
    """
    best_a = a.copy()
    best_score = np.max(_self_convolution(a))
    it = 0
    while time.time() < deadline:
        conv = _self_convolution(a)
        M = conv.max()
        if M < best_score - 1e-12:
            best_score = M
            best_a = a.copy()
            print(f"[LP improve] it {it:6d} | max={M:.6f}")

        a, new_M, improved = _lp_step(a, S, M)

        if not improved:
            # No progress – stop the LP phase.
            break
        it += 1

    return best_score, best_a


# ----------------------------------------------------------------------
# 4. Main candidate‑generation routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function minimising `evaluate_sequence`.
    The routine mixes a linear‑programming phase with a fast hard‑max
    sub‑gradient polish.  Multiple independent trials are performed until the
    time budget expires; the best sequence encountered is returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5  # small safety margin

    best_global_seq = None
    best_global_score = np.inf
    trial = 0

    # ------------------------------------------------------------------
    # Helper: initialise a feasible vector of length n
    # ------------------------------------------------------------------
    def init_vector(n):
        S = np.sqrt(2.0 * n)
        a = np.random.exponential(scale=1.0, size=n)
        a = a * (S / a.sum())
        return a, S

    # ------------------------------------------------------------------
    # Main loop over independent trials
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # 1) pick a problem size (larger sizes give more freedom)
        n = np.random.randint(1800, 4800)   # same range as the reference code
        S = np.sqrt(2.0 * n)

        # optionally warm‑start from the current best construction
        if best_global_seq is not None and np.random.rand() < 0.20:
            a = np.array(best_global_seq, dtype=float)
            if a.size > n:
                a = a[:n]
            elif a.size < n:
                a = np.concatenate([a, np.zeros(n - a.size)])
        else:
            a, S = init_vector(n)

        # allocate a time slice for this trial (~6 s or less)
        trial_deadline = min(deadline, time.time() + 6.0)

        # 2) LP‑driven optimisation phase
        score_lp, a_lp = _optimize_lp(a, S, trial_deadline)

        # 3) If there is still time remaining, do a short hard‑max polish
        if time.time() < trial_deadline:
            score_hard, a_hard = _optimize_hardmax(a_lp, S, trial_deadline)
            # keep the better of the two
            if score_hard < score_lp:
                a_lp, score_lp = a_hard, score_hard

        # 4) Record global improvement
        if score_lp < best_global_score:
            best_global_score = score_lp
            best_global_seq = a_lp.copy()
            print(f"[global improve] trial {trial} n={n} score={best_global_score:.6f}")

        trial += 1

    # ------------------------------------------------------------------
    # Final polishing on the best candidate (hard‑max only)
    # ------------------------------------------------------------------
    if best_global_seq is not None:
        n = best_global_seq.size
        S = np.sqrt(2.0 * n)
        polish_deadline = min(deadline, time.time() + 3.0)
        final_score, polished = _optimize_hardmax(best_global_seq, S, polish_deadline)
        if final_score < best_global_score:
            best_global_score = final_score
            best_global_seq = polished.copy()
            print(f"[polish improve] final score={best_global_score:.6f}")

    # ------------------------------------------------------------------
    # Return result
    # ------------------------------------------------------------------
    if best_global_seq is None:
        raise RuntimeError("No candidate sequence produced.")
    print(f"[final] best_score={best_global_score:.6f}, length={best_global_seq.size}")
    # expose the sequence globally for potential reuse in subsequent runs
    globals()["height_sequence_1"] = best_global_seq.tolist()
    return best_global_seq.tolist()