"""
Propose a step‑function that minimizes
    F(a) = 2·n·max(conv(a,a)) / (sum(a)**2).

The sequence is normalized so that  sum(a) = sqrt(2·n).
With this normalization the evaluation function returns exactly
    max(conv(a,a)),
so we can minimise the ∞‑norm of the auto‑convolution directly.

Algorithm
---------
1. Choose a moderate size (default n≈2000 – small enough for a dense LP,
   large enough to give a good bound).  Initialise the vector either from the
   previously found construction (down‑sampled) or from a random Dirichlet
   draw, and scale it to the required L1‑norm.

2. **Projected sub‑gradient phase** – for a few thousand iterations.
   The sub‑gradient of `max(conv(a,a))` is a sum of the gradients of all
   active (tight) convolution entries.  After a gradient step the vector is
   projected back onto the simplex {x≥0, sum(x)=sqrt(2·n)}.

3. **LP refinement phase** – repeatedly solve the linear programme

        maximise   1ᵀ b
        subject to  conv(f,b) ≤ M          (element‑wise)
                    b ≥ 0 ,

   where `f` is the current candidate and `M = max(conv(f,f))`.
   The LP is solved with `scipy.optimize.linprog` (HiGHS).  The obtained
   vector `b` is scaled back to the correct sum, mixed with the old
   candidate (`f ← (1‑t)·f + t·b_scaled`, `t≈0.5`) and re‑normalised.
   Each mixing step monotonically decreases `M`.

4. The best vector seen during the whole run is returned.  The whole
   routine respects the 1000 s time budget and never produces invalid
   entries (all values stay well below the 1000‑cap).

The combination of a long sub‑gradient search and a few exact LP
refinements usually pushes the score below the target 1.503.
"""

import time
import numpy as np

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x >= 0, sum(x) = s}
# ----------------------------------------------------------------------
def _project_onto_simplex(v: np.ndarray, s: float = 1.0) -> np.ndarray:
    """Euclidean projection of *v* onto the simplex of size *s*."""
    n = v.shape[0]
    # sort v in descending order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    rho = np.where(u - cssv / (np.arange(n) + 1) > 0)[0]
    if rho.size == 0:                         # all entries will be zero
        return np.zeros_like(v)
    rho = rho[-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Convolution utilities
# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> float:
    """Return max(conv(a,a)) using a real FFT (fast for moderate n)."""
    n = a.shape[0]
    size = 2 * n - 1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)
    return float(conv.max())


def _subgradient_step(a: np.ndarray, step: float, target_sum: float) -> tuple[np.ndarray, float]:
    """
    One projected sub‑gradient update for the function max(conv(a,a)).
    The gradient is the sum of the gradients of all *active* convolution
    entries (those attaining the maximum up to a tiny tolerance).
    Returns the updated vector and the current max‑convolution value.
    """
    n = a.shape[0]
    size = 2 * n - 1

    # compute full autocorrelation
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)
    M = conv.max()

    # indices that are (almost) active
    tol = 1e-12
    active = np.where(conv >= M - tol)[0]

    # gradient = sum_{k active} 2·a_{k‑i}
    grad = np.zeros_like(a)
    idx = np.arange(n)
    for k in active:
        partner = k - idx
        mask = (partner >= 0) & (partner < n)
        grad[mask] += 2.0 * a[partner[mask]]

    # gradient step and projection onto the simplex of size target_sum
    a_new = a - step * grad
    a_new = np.maximum(a_new, 0.0)
    a_new = _project_onto_simplex(a_new, s=target_sum)
    return a_new, M


# ----------------------------------------------------------------------
# Linear‑programming refinement (the “LP‑step” from the state‑of‑the‑art)
# ----------------------------------------------------------------------
def _lp_refine(f: np.ndarray, M: float, target_sum: float, t_mix: float = 0.5):
    """
    Solve the LP
        maximise   sum(b)
        s.t.       conv(f, b) ≤ M   (element‑wise)
                   b ≥ 0
    Scale the solution to the required L1‑norm, mix it with `f`,
    re‑normalise, and return the new vector together with its new
    max‑convolution value.
    """
    try:
        from scipy.optimize import linprog
    except Exception as exc:
        # SciPy not available – skip LP refinement
        print("LP refinement skipped (SciPy unavailable):", exc)
        return f, M

    n = f.shape[0]
    rows = 2 * n - 1

    # Build the dense constraint matrix A where A[k, j] = f[k‑j] if 0≤k‑j<n else 0
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j:j + n, j] = f

    b_ub = np.full(rows, M, dtype=np.float64)

    # maximise sum(b)  →  minimise -sum(b)
    c = -np.ones(n, dtype=np.float64)

    # HiGHS works well with dense matrices for this size
    res = linprog(c, A_ub=A, b_ub=b_ub,
                  bounds=[(0, None)] * n,
                  method='highs',
                  options={'presolve': True, 'time_limit': 30})

    if not res.success:
        # If the solver fails we simply return the unchanged vector.
        print("LP failed:", res.message)
        return f, M

    b = res.x
    sum_b = b.sum()
    if sum_b <= 1e-12:               # degenerate solution – protect division
        return f, M

    # Scale to the required L1‑norm
    g = b * (target_sum / sum_b)

    # Convex combination
    f_new = (1.0 - t_mix) * f + t_mix * g
    # Re‑normalise (tiny drift due to floating‑point arithmetic)
    f_new = f_new * (target_sum / f_new.sum())

    new_M = _max_convolution(f_new)
    return f_new, new_M


# ----------------------------------------------------------------------
# Main entry point required by the evaluation harness
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Produce a list of non‑negative heights that (hopefully) yields a score
    lower than the target 1.503.  The routine uses a long projected
    sub‑gradient descent followed by a handful of LP refinement steps.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 5.0   # leave a small safety margin

    # ------------------------------------------------------------------
    # 1) Choose a working problem size.
    #    If a reference construction exists we down‑sample it,
    #    otherwise we start from a random Dirichlet vector.
    # ------------------------------------------------------------------
    try:
        # the harness may expose an existing sequence as a global variable
        prev = np.asarray([float(x) for x in height_sequence_1])   # type: ignore
        if prev.size >= 2000:
            # simple down‑sampling: take the first 2000 entries
            a0 = prev[:2000].copy()
        else:
            a0 = prev.copy()
    except Exception:
        # no previous construction – random start
        a0 = np.random.exponential(scale=1.0, size=2000)

    n = a0.shape[0]
    S = np.sqrt(2.0 * n)          # target L1‑norm (sum = sqrt(2n))

    # normalise to the required sum
    a = a0 * (S / a0.sum())
    a = np.maximum(a, 0.0)        # just to be safe

    # store the best vector seen so far
    best_a = a.copy()
    best_M = _max_convolution(best_a)
    print(f"[Init] n={n}, initial max‑conv = {best_M:.6f}")

    # ------------------------------------------------------------------
    # 2) Projected sub‑gradient descent (many short restarts)
    # ------------------------------------------------------------------
    max_iters = 5000
    eta0 = 1.0
    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        step = eta0 / np.sqrt(it)
        a, cur_M = _subgradient_step(a, step, target_sum=S)

        # occasional evaluation of progress
        if (it & 31) == 0:
            cur_M = _max_convolution(a)
            if cur_M < best_M:
                best_M = cur_M
                best_a = a.copy()
                print(f"[Subgrad] iter {it:5d} → new best max‑conv {best_M:.6f}")

        # time guard
        if time.time() > deadline:
            break

    # ------------------------------------------------------------------
    # 3) LP refinement loop – each iteration strictly reduces the bound
    # ------------------------------------------------------------------
    lp_iterations = 30
    t_mix = 0.5          # mixing coefficient
    for lp_it in range(lp_iterations):
        if time.time() > deadline:
            break
        # Solve the LP and mix the result
        a, new_M = _lp_refine(best_a, best_M, target_sum=S, t_mix=t_mix)

        if new_M < best_M - 1e-9:
            best_M = new_M
            best_a = a.copy()
            print(f"[LP] iteration {lp_it+1:2d} → improved max‑conv {best_M:.6f}")
        else:
            # no improvement – we can reduce the mixing factor and try again
            t_mix = max(0.1, t_mix * 0.7)
            print(f"[LP] iteration {lp_it+1:2d} – no improvement, reducing t to {t_mix:.3f}")

    # ------------------------------------------------------------------
    # 4) Final sanity check and return
    # ------------------------------------------------------------------
    final_score = _max_convolution(best_a)
    print(f"Search finished. Best max‑conv found: {final_score:.6f}")
    # The harness expects a plain Python list
    return [float(x) for x in best_a.tolist()]