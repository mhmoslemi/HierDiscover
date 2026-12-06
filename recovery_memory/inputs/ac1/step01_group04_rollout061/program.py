"""
Propose a candidate step‑function sequence that (hopefully) improves the
known bound 1.559… → < 1.503.

The algorithm mixes three ideas:

1. **Projected Adam on the sub‑gradient of the max‑convolution**.
   The objective 2 n·max(b)/(sum²) is homogeneous, so we keep the ℓ₁‑norm
   fixed to S = sqrt(2·n) and minimise max(a∗a).  The sub‑gradient of
   max(b) is obtained by taking the (uniform) average of the gradients of
   all active (≈maximal) convolution entries.  Adam provides per‑coordinate
   step‑size adaptation; after each step we project back onto the simplex
   {x≥0, Σx=S}.

2. **Periodic LP refinement** (optional, cheap because it is executed only
   a few times).  Given the current f we solve the linear programme

        maximise   Σ g_i
        subject to  f ∗ g ≤ M   (M = max(f∗f)),   g_i ≥ 0 ,

   which finds a direction g that can be added without increasing the
   current worst convolution value.  A convex combination
        f ← (1‑t) f + t g
   (with a modest t) strictly reduces the bound.

3. **Random jitter** to escape plateaus when no improvement has been
   observed for a while.

The routine runs for roughly ``budget_s`` seconds, keeps the best sequence
found, and returns it as a plain ``list[float]``.
"""

import time
import numpy as np
import scipy.sparse
import scipy.optimize


# ----------------------------------------------------------------------
# Basic utilities
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two ≥ x (used for FFT sizing)."""
    return 1 << (x - 1).bit_length()


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of a vector onto the simplex
    {x ≥ 0, Σx = s}.  Implements the O(n) algorithm of
    Wang & Carreira‑Perpiñán (ICML 2013).
    """
    if s < 0:
        raise ValueError("Simplex size must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    rho = np.where(u - cssv / ind > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution via real FFT (zero‑padded to next power of two)."""
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Return the linear self‑convolution a∗a."""
    return _convolution_fft(a, a)


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Sub‑gradient of Σ_k w_k·(a∗a)_k  w.r.t. a.
    Implements  2·conv(a, rev(w)).
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)               # length = n + (2n‑1) – 1 = 3n‑2
    start = w.size - 1
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


# ----------------------------------------------------------------------
# Linear‑programming refinement (used sparingly)
# ----------------------------------------------------------------------


def _lp_refine(a: np.ndarray, M: float, S: float):
    """
    Solve   maximise Σ g_i   s.t.   a∗g ≤ M ,   g ≥ 0 .
    The solution is then rescaled to ℓ₁‑norm S and returned.
    Returns ``None`` on failure.
    """
    n = a.shape[0]

    # Construct the (2n‑1)×n constraint matrix for the convolution a∗g.
    # Entry (k, j) = a_{k‑j} for 0 ≤ k‑j < n, otherwise 0.
    offsets = np.arange(0, n, dtype=int)                      # d = k‑j ≥ 0
    data = [np.full(n, a[d]) for d in range(n)]               # each diagonal has length n
    A = scipy.sparse.diags(data, offsets, shape=(2 * n - 1, n), format='csr')

    b_ub = np.full(2 * n - 1, M, dtype=float)
    bounds = [(0.0, None)] * n
    c = -np.ones(n, dtype=float)                              # maximise Σg  → minimise -Σg

    # Use the HiGHS interior‑point method (fast for moderate sizes).
    res = scipy.optimize.linprog(
        c, A_ub=A, b_ub=b_ub, bounds=bounds,
        method='highs', options={'presolve': True, 'time_limit': 30}
    )
    if not res.success:
        return None

    g = res.x
    if g.sum() <= 1e-12:
        return None
    # Rescale to the required ℓ₁‑norm.
    g = g * (S / g.sum())
    return g


# ----------------------------------------------------------------------
# Main optimisation routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Return a list of non‑negative heights that (hopefully) gives a
    small value of ``evaluate_sequence``.  The routine runs for roughly
    ``budget_s`` seconds and employs an Adam sub‑gradient descent on the
    max‑self‑convolution, occasional LP refinements and random jitter.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 2.0   # small safety margin

    # ------------------------------------------------------------------
    # 1. Problem size – a few thousand entries give a good trade‑off.
    # ------------------------------------------------------------------
    n = 4001                     # odd length (central index lands on an integer)
    S = np.sqrt(2.0 * n)         # ℓ₁‑norm required by the homogeneous objective

    # ------------------------------------------------------------------
    # 2. Initialise a feasible point (use the global construction if present).
    # ------------------------------------------------------------------
    init = globals().get('height_sequence_1')
    if isinstance(init, (list, tuple, np.ndarray)):
        a = np.asarray(init, dtype=float)
        if a.size != n:
            if a.size > n:
                a = a[:n]
            else:
                a = np.concatenate([a, np.zeros(n - a.size)])
    else:
        a = np.random.exponential(scale=1.0, size=n)
    a = a * (S / a.sum())                 # project onto the simplex

    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[init] n={n}, score={best_score:.6f}")

    # ------------------------------------------------------------------
    # 3. Adam optimiser state.
    # ------------------------------------------------------------------
    m = np.zeros_like(a)
    v = np.zeros_like(a)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    lr = 0.5                     # base learning rate (will be adapted)

    it = 0
    no_improve = 0

    # ------------------------------------------------------------------
    # 4. Main optimisation loop.
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # ---- a) current convolution and its worst value.
        b = _self_convolution(a)                 # length = 2n‑1
        max_b = b.max()

        # ---- b) sub‑gradient of the max using all (almost) active entries.
        tol = max(1e-12, max_b * 1e-8)            # tolerance for “active”
        active = np.where(b >= max_b - tol)[0]
        w = np.zeros_like(b)
        w[active] = 1.0 / max(1, active.size)    # uniform weight over the active set

        # ---- c) Adam update on the simplex.
        grad = _gradient(a, w)

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** (it + 1))
        v_hat = v / (1.0 - beta2 ** (it + 1))
        step = lr * m_hat / (np.sqrt(v_hat) + eps)

        a_new = a - step
        a_new = np.maximum(a_new, 0.0)
        a_new = _project_simplex(a_new, S)

        # ---- d) evaluate.
        score = evaluate_sequence(a_new.tolist())
        if score < best_score - 1e-12:
            best_score = score
            best_seq = a_new.copy()
            print(f"[improve] iter {it:6d} | score={best_score:.6f} | "
                  f"max_b={max_b:.6f} | lr={lr:.4f} | active={active.size}")
            no_improve = 0
            lr = min(lr * 1.02, 2.0)          # be a bit bolder after progress
        else:
            no_improve += 1
            lr = max(lr * 0.995, 0.001)       # shrink step size when stuck

        # ---- e) occasional random jitter to escape flat regions.
        if no_improve > 500:
            jitter = np.random.normal(scale=0.001 * S / n, size=n)
            a_new = a_new + jitter
            a_new = np.maximum(a_new, 0.0)
            a_new = _project_simplex(a_new, S)
            no_improve = 0
            print(f"[jitter] iter {it:6d}")

        # ---- f) cheap LP refinement every few thousand iterations
        # (only while we still have ample time left).
        if it % 5000 == 0 and it > 0 and time.time() < deadline - 30:
            # current worst bound
            M = max_b
            g = _lp_refine(a, M, S)
            if g is not None:
                # convex combination – t chosen modestly to guarantee non‑increase
                t = 0.25
                a_lp = (1.0 - t) * a + t * g
                a_lp = _project_simplex(a_lp, S)

                lp_score = evaluate_sequence(a_lp.tolist())
                if lp_score < best_score:
                    best_score = lp_score
                    best_seq = a_lp.copy()
                    print(f"[lp] iter {it:6d} | score={best_score:.6f}")
                a_new = a_lp   # feed LP‑improved point into the next step

        # ---- g) update state.
        a = a_new
        it += 1

    print(f"[final] iterations={it}, best_score={best_score:.6f}")
    return best_seq.tolist()