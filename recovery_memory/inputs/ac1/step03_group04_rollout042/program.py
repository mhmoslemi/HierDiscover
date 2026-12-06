"""
Hybrid optimizer for the step‑function bound.

The routine keeps the coefficients on the probability simplex using a
log‑soft‑max (mirror‑descent) parametrisation and an Adam optimiser.
Every few‑tens‑of‑thousands of iterations the current distribution is
down‑sampled, a tiny linear programme is solved that maximises the total
mass under the current autocorrelation bound, and the solution is mixed
back (small convex step).  This “LP‑refinement’’ dramatically improves
the flatness of the self‑convolution and helps to push the bound below
the former record ~1.515.  Random jitter and occasional restarts avoid
getting stuck in plateaus.  The function respects a wall‑time budget and
returns the best sequence found (as a plain Python list) so that
``evaluate_sequence`` can be called on it.
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# Low‑level utilities (FFT‑based convolution, soft‑max, gradient)
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two not less than x."""
    return 1 << (x - 1).bit_length()


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Linear convolution via real FFT (fast).
    Length of result = len(x) + len(y) - 1.
    """
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Return a*a (linear convolution) using FFT."""
    return _convolution_fft(a, a)


def _softmax_weights(b: np.ndarray, alpha: float) -> np.ndarray:
    """
    Soft‑max weights for the vector ``b``.
    Returns a probability vector that sums to 1.
    """
    b_max = b.max()
    shifted = b - b_max        # ≤ 0
    exp_vals = np.exp(alpha * shifted)
    tot = exp_vals.sum()
    if tot == 0.0:
        return np.full_like(b, 1.0 / b.size)
    return exp_vals / tot


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of Σ_k w_k (a*a)_k w.r.t. a.
    It equals 2·conv(a, rev(w)) restricted to the first |a| entries.
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)      # length = n + (2n‑1) -1
    start = w.size - 1
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


# ----------------------------------------------------------------------
# Analytic families for initial guesses
# ----------------------------------------------------------------------


def _beta_pdf(alpha: float, n: int) -> np.ndarray:
    """
    Symmetric Beta(α,α) density sampled on the grid {i/(n‑1)}.
    The result is ℓ₁‑normalised.
    """
    from scipy.special import beta as beta_func

    idx = np.arange(n, dtype=float)
    x = idx / (n - 1)                     # grid in [0,1]
    eps = 1e-15
    x = np.clip(x, eps, 1.0 - eps)
    pdf = np.power(x, alpha - 1) * np.power(1.0 - x, alpha - 1)
    norm = beta_func(alpha, alpha)
    pdf = pdf / norm
    s = pdf.sum()
    if s == 0.0:
        pdf = np.full_like(pdf, 1.0 / n)
    else:
        pdf = pdf / s
    return pdf


def _cosine_pdf(n: int) -> np.ndarray:
    """
    Raised‑cosine distribution on the grid.
    a_i ∝ (1+cos(2π(i/(n‑1)−0.5)))⁺, ℓ₁‑normalised.
    """
    idx = np.arange(n, dtype=float)
    x = idx / (n - 1)
    vals = 0.5 * (1.0 + np.cos(2.0 * np.pi * (x - 0.5)))
    vals[vals < 0] = 0.0
    s = vals.sum()
    if s == 0.0:
        vals = np.full_like(vals, 1.0 / n)
    else:
        vals = vals / s
    return vals


# ----------------------------------------------------------------------
# Helper utilities for the LP refinement
# ----------------------------------------------------------------------


def _downsample(vec: np.ndarray, target_len: int) -> np.ndarray:
    """
    Linear interpolation from the current length to ``target_len``.
    Output is ℓ₁‑normalised.
    """
    idx_big = np.linspace(0.0, 1.0, vec.size)
    idx_small = np.linspace(0.0, 1.0, target_len)
    small = np.interp(idx_small, idx_big, vec)
    small = np.maximum(small, 0.0)
    s = small.sum()
    if s == 0.0:
        small[:] = 1.0 / target_len
    else:
        small /= s
    return small


def _upsample(vec_small: np.ndarray, target_len: int) -> np.ndarray:
    """
    Linear interpolation from a short vector to ``target_len``.
    Output is ℓ₁‑normalised.
    """
    idx_small = np.linspace(0.0, 1.0, vec_small.size)
    idx_big = np.linspace(0.0, 1.0, target_len)
    big = np.interp(idx_big, idx_small, vec_small)
    big = np.maximum(big, 0.0)
    s = big.sum()
    if s == 0.0:
        big[:] = 1.0 / target_len
    else:
        big /= s
    return big


def _lp_refine_step(vec_big: np.ndarray, n_small: int = 500) -> np.ndarray:
    """
    One LP‑refinement step.

    * Down‑sample ``vec_big`` to ``n_small`` points.
    * Solve   max Σ g_j   s.t.   (a_small * g)_k ≤ M   (∀k),   g ≥ 0 .
      The constraints are linear because a_small is fixed.
    * Take a small convex combination of the current a_small and the
      optimiser g (t = 0.1) and up‑sample back to the original size.
    * Return the up‑sampled vector (already ℓ₁‑normalised) or ``None`` on
      failure.
    """
    a_small = _downsample(vec_big, n_small)

    # current maximal self‑convolution of the small vector
    M = _self_convolution(a_small).max()

    rows = 2 * n_small - 1
    # Build A_ub sparsely: each row k contains the entries a_small[i] for
    # i such that 0 ≤ i ≤ n_small‑1 and 0 ≤ k−i ≤ n_small‑1.
    data = []
    row_ind = []
    col_ind = []

    for k in range(rows):
        i_start = max(0, k - (n_small - 1))
        i_end = min(k, n_small - 1)
        # entries for i_start … i_end
        idx_range = np.arange(i_start, i_end + 1, dtype=np.int32)
        row_ind.extend([k] * idx_range.size)
        col_ind.extend(idx_range.tolist())
        data.extend([a_small[i] for i in idx_range])

    A_ub = sp.csr_matrix((data, (row_ind, col_ind)), shape=(rows, n_small))
    b_ub = np.full(rows, M)

    # Objective: maximise sum(g)  → minimise -sum(g)
    c = -np.ones(n_small)

    bounds = [(0, None)] * n_small

    # Solve with HiGHS (fast interior‑point) – works well up to a few
    # hundred variables.
    res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})

    if not res.success:
        return None

    g0 = res.x
    if g0.sum() == 0.0:
        return None

    # Normalise g0 to unit ℓ₁‑mass
    g = g0 / g0.sum()

    # Small convex step towards g (t = 0.1 is safe)
    t = 0.1
    a_new_small = (1.0 - t) * a_small + t * g
    a_new_small = np.maximum(a_new_small, 0.0)
    a_new_small /= a_new_small.sum()

    # Upsample back to the original resolution
    return _upsample(a_new_small, vec_big.size)


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    ``evaluate_sequence``.  The routine respects a wall‑time budget, prints
    progress, and finally returns the best sequence found (as a plain list).
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5     # safety margin

    # --------------------------------------------------------------
    # Problem size (odd n gives a nice symmetry for the convolution)
    # --------------------------------------------------------------
    n = 8001
    eps = 1e-16

    # --------------------------------------------------------------
    # 1. Generate a collection of analytically motivated starts
    # --------------------------------------------------------------
    init_candidates = []

    # beta family – a dense sweep of the shape parameter
    for a in np.linspace(0.1, 2.5, 30):
        init_candidates.append(_beta_pdf(a, n))

    # a few extra shapes
    init_candidates.append(_cosine_pdf(n))
    init_candidates.append(np.random.dirichlet(np.full(n, 0.5)))

    # pick the best of the cheap candidates (no optimisation yet)
    best_a = None
    best_score = np.inf
    for cand in init_candidates:
        cur = 2.0 * n * _self_convolution(cand).max()
        if cur < best_score:
            best_score = cur
            best_a = cand.copy()

    # --------------------------------------------------------------
    # 2. Initialise Adam on the log‑soft‑max parametrisation
    # --------------------------------------------------------------
    a = best_a.copy()
    a = np.maximum(a, 0.0)
    a /= a.sum()

    log_z = np.log(a + eps)          # log‑space variables (mirror descent)
    m = np.zeros_like(a)            # first moment
    v = np.zeros_like(a)            # second moment
    beta1, beta2 = 0.9, 0.999
    beta1_pow, beta2_pow = beta1, beta2

    # schedule for the soft‑max approximation of the max‑operator
    alpha = 1.5
    alpha_max = 200.0
    alpha_inc = 1.008

    base_lr = 0.7                     # base learning‑rate for Adam

    # bookkeeping
    best_seq = a.copy()
    best_score = 2.0 * n * _self_convolution(a).max()
    print(f"[init] n={n}, start_score={best_score:.6f}")

    it = 0
    no_improve = 0
    jitter_std = 1e-3
    no_improve_limit = 25000          # after this many unsuccesful iters we restart

    # --------------------------------------------------------------
    # 3. Main optimisation loop
    # --------------------------------------------------------------
    while time.time() < deadline:
        # ----- current objective -----
        b = _self_convolution(a)
        max_b = b.max()
        cur_score = 2.0 * n * max_b

        # ----- record improvement -----
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[improve] iter {it:7d} | score={best_score:.6f} "
                  f"| max_b={max_b:.8e} | α={alpha:.2f}")
            no_improve = 0
            if best_score < 1.503:
                print("[target] desired bound reached – exiting early.")
                break
        else:
            no_improve += 1

        # ----- construct weighting vector w (smooth or exact max) -----
        if alpha < alpha_max:
            w = _softmax_weights(b, alpha)
        else:
            # exact sub‑gradient – uniform over (near‑)maximal entries
            tol = max_b * 1e-12
            mask = (b >= max_b - tol).astype(float)
            total = mask.sum()
            if total > 0.0:
                w = mask / total
            else:
                w = np.full_like(b, 1.0 / b.size)

        # ----- gradient with respect to a and then to log‑variables -----
        grad_a = _gradient(a, w)               # shape (n,)
        avg = np.dot(a, grad_a)                # scalar
        grad_z = a * (grad_a - avg)            # ∂f/∂z

        # ----- Adam update in log‑space -----
        it += 1
        m = beta1 * m + (1.0 - beta1) * grad_z
        v = beta2 * v + (1.0 - beta2) * (grad_z ** 2)

        beta1_pow *= beta1
        beta2_pow *= beta2
        m_hat = m / (1.0 - beta1_pow)
        v_hat = v / (1.0 - beta2_pow)

        lr_t = base_lr / np.sqrt(it)
        step = lr_t * m_hat / (np.sqrt(v_hat) + eps)
        log_z -= step

        # ----- map back to a (soft‑max) and renormalise -----
        a = np.exp(log_z)
        s = a.sum()
        if s == 0.0:
            a = np.full_like(a, 1.0 / n)
        else:
            a = a / s

        # ----- schedule for the max‑approximation temperature -----
        alpha = min(alpha * alpha_inc, alpha_max)

        # ----- occasional jitter to shake the iterate out of plateaus -----
        if no_improve > 5000:
            jitter = np.random.normal(scale=jitter_std, size=n)
            log_z += jitter
            a = np.exp(log_z)
            a = a / a.sum()
            no_improve = 0
            print(f"[jitter] iter {it}")

        # ----- periodic LP refinement (every ~2·10⁴ iterations) -----
        if it % 20000 == 0:
            refined = _lp_refine_step(a, n_small=500)
            if refined is not None:
                a = refined
                log_z = np.log(a + eps)
                # reset Adam statistics – the landscape changes abruptly
                m.fill(0.0)
                v.fill(0.0)
                beta1_pow, beta2_pow = beta1, beta2
                alpha = 1.5
                no_improve = 0
                print(f"[lp_refine] iter {it}")

        # ----- hard restart after a long stagnation period -----
        if no_improve > no_improve_limit:
            a = np.random.dirichlet(np.full(n, 0.5))
            log_z = np.log(a + eps)
            m.fill(0.0)
            v.fill(0.0)
            beta1_pow, beta2_pow = beta1, beta2
            alpha = 1.5
            no_improve = 0
            print(f"[restart] iter {it}")

    # ------------------------------------------------------------------
    # 4. Final sanity check via the provided evaluate_sequence (optional)
    # ------------------------------------------------------------------
    try:
        final_val = evaluate_sequence(best_seq.tolist())
        print(f"[final] iters={it}, best_score={best_score:.6f}, "
              f"evaluate_sequence={final_val:.6f}")
    except Exception:
        print(f"[final] iters={it}, best_score={best_score:.6f}")

    # Return the best sequence as a plain list of Python floats
    return best_seq.tolist()