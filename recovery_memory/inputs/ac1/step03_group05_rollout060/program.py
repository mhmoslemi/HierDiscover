"""
Propose a step‑function (non‑negative heights) minimising ``evaluate_sequence``.

The method combines two complementary ideas:

1. **Linear‑programming mixing**
   For the current distribution `a` we compute `M = max(a*a)`.
   We then solve a tiny LP that maximises the ℓ₁‑norm of a partner
   sequence `g` under the constraints `a ∗ g ≤ M`.  Only the
   `K` largest entries of `a*a` are kept as constraints, which makes the
   LP very cheap (a sparse matrix with at most `K·n` non‑zeros).  The
   resulting `g` (renormalised to the simplex) is mixed with `a`:
   `a ← (1−t)·a + t·g` and re‑projected onto the simplex.  Repeating this
   step rapidly reduces the maximal self‑convolution.

2. **Adam‑type projected gradient refinement**
   After the LP phase we switch to a short Adam optimisation on the
   smooth log‑sum‑exp surrogate of the ``max``:
   `L(a) = (2·n/α)·log Σ exp(α·(a*a))`.  The gradient is obtained via a
   soft‑max weighting of the convolution entries and the update is
   projected onto the ℓ₁‑simplex.  The smoothing parameter `α` is
   increased gradually so that the algorithm eventually optimises the
   true `max`.

The whole routine respects the supplied time budget (default 1000 s)
and never returns negative numbers.  The best vector encountered is
returned as a plain Python list.
"""

import time
import numpy as np
import scipy.optimize
import scipy.sparse as sp
from scipy.special import beta as beta_func

# ----------------------------------------------------------------------
# Basic linear‑algebra helpers
# ----------------------------------------------------------------------
def _next_pow2(x: int) -> int:
    """Smallest power of two not less than ``x``."""
    return 1 << (x - 1).bit_length()


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of a vector onto the simplex {x≥0, Σx=s}."""
    n = v.shape[0]
    if s < 0:
        raise ValueError("simplex size must be non‑negative")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    rho = np.where(u - cssv / np.arange(1, n + 1) > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution via real FFT (output length = len(x)+len(y)-1)."""
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Return the linear self‑convolution a*a."""
    return _convolution_fft(a, a)


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of Σ_k w_k·(a*a)_k w.r.t. a.
    Formula: 2·conv(a, rev(w)) restricted to the first |a| coordinates.
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)
    start = w.size - 1
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


def _beta_pdf(alpha: float, n: int) -> np.ndarray:
    """Symmetric Beta(α,α) density on {i/(n‑1)}_i, ℓ₁‑norm = 1."""
    idx = np.arange(n, dtype=float)
    x = idx / (n - 1)
    eps = 1e-15
    x = np.clip(x, eps, 1.0 - eps)
    pdf = np.power(x, alpha - 1) * np.power(1.0 - x, alpha - 1)
    norm = beta_func(alpha, alpha)
    pdf = pdf / norm
    pdf_sum = pdf.sum()
    if pdf_sum == 0.0:
        pdf = np.full_like(pdf, 1.0 / n)
    else:
        pdf = pdf / pdf_sum
    return pdf


def _score_from_a(a: np.ndarray, n: int) -> float:
    """Exact value of ``evaluate_sequence`` for Σa = 1: 2·n·max(a*a)."""
    b = _self_convolution(a)
    return float(2.0 * n * b.max())


# ----------------------------------------------------------------------
# Linear‑programming sub‑routine
# ----------------------------------------------------------------------
def _solve_lp_for_g(a: np.ndarray, M: float, K: int = 60):
    """
    Solve   max Σ g_j   s.t.   a ∗ g ≤ M  (only the K largest entries of a*a
    are enforced) and g ≥ 0.  Returns a feasible g (may have ℓ₁‑norm < 1) or
    ``None`` on failure.
    """
    n = a.shape[0]
    L = 2 * n - 1

    # Locate the K indices where a*a is largest – these are the only
    # constraints we keep.
    b = _self_convolution(a)
    if K >= L:
        active = np.arange(L)
    else:
        active = np.argpartition(b, -K)[-K:]

    rows = []
    cols = []
    data = []
    for row_id, k in enumerate(active):
        i_start = max(0, k - (n - 1))
        i_end = min(n - 1, k)
        for i in range(i_start, i_end + 1):
            j = k - i
            rows.append(row_id)
            cols.append(j)
            data.append(a[i])

    A = sp.csr_matrix((data, (rows, cols)), shape=(len(active), n))
    c = -np.ones(n)                     # maximise Σ g  → minimise –Σ g
    bounds = [(0.0, None) for _ in range(n)]
    ub = np.full(len(active), M, dtype=float)

    try:
        res = scipy.optimize.linprog(c, A_ub=A, b_ub=ub,
                                    bounds=bounds, method='highs')
    except Exception:  # pragma: no cover
        return None
    if not res.success:
        return None
    g = np.maximum(res.x, 0.0)          # numerical safeguard
    return g


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    ``evaluate_sequence`` under the given time budget.  The algorithm first
    performs a few LP‑mixing steps and then a short Adam‑type gradient
    refinement.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5   # safety margin

    # --------------------------------------------------------------
    # Problem size – 8001 points give a good trade‑off between flexibility
    # and speed (FFT‑based convolutions are cheap).
    # --------------------------------------------------------------
    n = 8001
    simplex_sum = 1.0

    # --------------------------------------------------------------
    # 0. Build a pool of analytically motivated start vectors.
    # --------------------------------------------------------------
    candidates = []

    for a in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
        candidates.append(_beta_pdf(a, n))

    candidates.append(np.random.dirichlet(np.full(n, 0.5)))
    candidates.append(np.full(n, 1.0 / n))

    try:
        if isinstance(height_sequence_1, list) and len(height_sequence_1) > 0:
            candidates.append(np.array(height_sequence_1, dtype=float))
    except NameError:
        pass

    best_a = None
    best_score = np.inf
    for cand in candidates:
        cand = np.maximum(cand, 0.0)
        cand = cand / cand.sum() * simplex_sum
        score = _score_from_a(cand, n)
        if score < best_score:
            best_score = score
            best_a = cand.copy()

    a = _project_simplex(best_a, simplex_sum)
    best_seq = a.copy()
    best_score = _score_from_a(a, n)
    print(f"[init] n={n}, initial_score={best_score:.6f}")

    # --------------------------------------------------------------
    # 1. LP‑mixing phase.
    # --------------------------------------------------------------
    t_mix = 0.3          # initial mixing weight
    K_active = 80        # number of active convolution entries used in the LP
    stagnation = 0
    it = 0

    while time.time() < deadline:
        b = _self_convolution(a)
        M = b.max()
        cur_score = 2.0 * n * M

        g = _solve_lp_for_g(a, M, K=K_active)
        if g is None or g.sum() == 0.0:
            # Degenerate LP – add a tiny random perturbation and continue.
            jitter = np.random.normal(scale=1e-4, size=n)
            a = _project_simplex(a + jitter, simplex_sum)
            continue

        g = g / g.sum()            # bring g onto the simplex

        a_new = (1.0 - t_mix) * a + t_mix * g
        a_new = _project_simplex(a_new, simplex_sum)

        new_score = _score_from_a(a_new, n)

        if new_score < cur_score:
            a = a_new
            if new_score < best_score:
                best_score = new_score
                best_seq = a.copy()
                print(f"[improve] iter {it:6d} | score={best_score:.6f}")
            t_mix = max(t_mix * 0.95, 0.01)   # shrink the step size gradually
            stagnation = 0
        else:
            # No improvement – enlarge the step a bit and jitter.
            t_mix = min(t_mix * 1.1, 0.6)
            jitter = np.random.normal(scale=5e-5, size=n)
            a = _project_simplex(a + jitter, simplex_sum)
            stagnation += 1

        it += 1

        if stagnation > 200:
            # Switch to the gradient phase after a prolonged stall.
            break

        if best_score < 1.503:
            print("[target] reached during LP phase.")
            return best_seq.tolist()

    # --------------------------------------------------------------
    # 2. Short Adam‑type projected gradient refinement.
    # --------------------------------------------------------------
    a = best_seq.copy()
    m = np.zeros_like(a)
    v = np.zeros_like(a)
    beta1 = 0.9
    beta2 = 0.999
    eta0 = 0.05
    alpha = 200.0
    max_alpha = 5000.0
    alpha_mult = 1.005
    grad_iter = 0

    while time.time() < deadline:
        # ---- soft‑max weighting of the convolution ----
        b = _self_convolution(a)
        b_max = b.max()
        shifted = b - b_max
        exp_vals = np.exp(alpha * shifted)
        w = exp_vals / exp_vals.sum()

        # ---- gradient of the smoothed objective ----
        grad = _gradient(a, w)

        # ---- Adam update ----
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** (grad_iter + 1))
        v_hat = v / (1.0 - beta2 ** (grad_iter + 1))
        step = eta0 * m_hat / (np.sqrt(v_hat) + 1e-8)

        a = a - step
        a = _project_simplex(a, simplex_sum)

        cur_score = _score_from_a(a, n)
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[adam-improve] iter {it + grad_iter:6d} | score={best_score:.6f}")

        # increase smoothing slowly
        alpha = min(alpha * alpha_mult, max_alpha)
        grad_iter += 1

        if best_score < 1.503:
            print("[target] reached in Adam phase.")
            break

    print(f"[final] best_score={best_score:.6f} after {it + grad_iter} iterations")
    return best_seq.tolist()