"""
Propose a step‑function sequence with a very small self‑convolution peak.

Algorithm
---------
1. **Candidate generation** – a mix of analytic families (symmetric Beta,
   raised‑cosine), random Dirichlet draws and a clipped random‑phase shape.
   All candidates are normalised to ℓ₁‑norm = 1 and the best one
   (according to   2·n·max(a*a)) is kept.

2. **LP refinement on a medium size** – the best candidate is down‑sampled
   to n≈2000.  For a fixed bound M=‖a*a‖∞ we solve the linear programme  

       maximise   1ᵀ g
       subject to A(g) ≤ M·1 ,  g ≥ 0

   where A(g) = a ⋆ g is the linear convolution (A is a sparse Toeplitz
   matrix).  The optimiser returns a distribution g that “fills’’ the
   convolution capacity while keeping the max unchanged.  We replace a by a
   convex combination (1‑t)a + t g (t≈0.5) and repeat a few times.  The result
   is interpolated back to the large size.

3. **Fine‑tuning with Adam on the probability simplex** – the large‑size
   sequence (n≈8000) is optimised by Adam on the log‑soft‑max
   parametrisation.  After a short warm‑up we use the exact sub‑gradient of
   the max‑operator (uniform weight on all (near)‑maximal convolution
   entries).  Periodic jitter and full restarts avoid stagnation.

4. **Result** – the best sequence encountered is returned as a plain
   Python list (ready for ``evaluate_sequence``).

The whole routine respects a wall‑time budget (default 1000 s) and prints
progress information.
"""

import time
import numpy as np
import scipy.sparse
import scipy.optimize
from scipy.special import beta as beta_func

# ----------------------------------------------------------------------
# Low‑level utilities
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two ≥ x."""
    return 1 << (x - 1).bit_length()


def _conv_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution via real FFT (fast)."""
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Return a⋆a (linear convolution)."""
    return _conv_fft(a, a)


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of  Σ_k w_k (a⋆a)_k  w.r.t. a.
    It is 2·conv(a, rev(w)) restricted to the first |a| entries.
    """
    w_rev = w[::-1]
    conv_full = _conv_fft(a, w_rev)
    start = w.size - 1
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


def _build_conv_matrix(f: np.ndarray) -> scipy.sparse.csr_matrix:
    """
    Build the sparse Toeplitz matrix A such that A @ g = f⋆g
    (linear convolution).  Shape is (2·n‑1, n).
    """
    n = f.size
    rows = np.repeat(np.arange(n), n) + np.tile(np.arange(n), n)
    cols = np.tile(np.arange(n), n)
    data = np.repeat(f, n)
    A = scipy.sparse.csr_matrix((data, (rows, cols)),
                                shape=(2 * n - 1, n), dtype=np.float64)
    return A


def _lp_step(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve
        maximise   1ᵀ g
        subject to conv(f,g) ≤ M (elementwise), g ≥ 0.
    Returns the optimal g (ℓ₁‑normalised later) or None on failure.
    """
    n = f.size
    A = _build_conv_matrix(f)
    b = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)          # maximise sum(g) → minimise -sum
    bounds = [(0, None)] * n
    # ``highs`` works with sparse matrices and is very fast for this size.
    res = scipy.optimize.linprog(c, A_ub=A, b_ub=b,
                                bounds=bounds, method='highs')
    if not res.success:
        return None
    return res.x


def _interpolate(seq: np.ndarray, new_n: int) -> np.ndarray:
    """Linear interpolation of a sequence to a new length."""
    old_x = np.linspace(0.0, 1.0, seq.size)
    new_x = np.linspace(0.0, 1.0, new_n)
    interp = np.interp(new_x, old_x, seq)
    interp = np.maximum(interp, 0.0)
    s = interp.sum()
    if s == 0.0:
        return np.full(new_n, 1.0 / new_n)
    return interp / s


def _beta_pdf(alpha: float, n: int) -> np.ndarray:
    """Symmetric Beta(α,α) density on a uniform grid, ℓ₁‑normalised."""
    idx = np.arange(n, dtype=float)
    x = idx / (n - 1)                 # grid in [0,1]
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


def _cosine_pdf(n: int) -> np.ndarray:
    """Raised‑cosine shape, non‑negative and ℓ₁‑normalised."""
    idx = np.arange(n, dtype=float)
    x = idx / (n - 1)
    vals = 0.5 * (1.0 + np.cos(2.0 * np.pi * (x - 0.5)))
    vals[vals < 0] = 0.0
    vals_sum = vals.sum()
    if vals_sum == 0.0:
        vals = np.full_like(vals, 1.0 / n)
    else:
        vals = vals / vals_sum
    return vals


def _random_phase_shape(n: int, seed: int | None = None) -> np.ndarray:
    """
    Produce a random non‑negative shape by taking a random Fourier phase,
    inverse‑transforming, clipping negatives and normalising.
    """
    rng = np.random.default_rng(seed)
    # Length for circular convolution; we use 2·n for safety.
    L = _next_pow2(2 * n)
    # Random phases with Hermitian symmetry ⇒ real result.
    phases = rng.uniform(0, 2 * np.pi, size=L // 2 + 1)
    coeffs = np.exp(1j * phases)
    # Enforce Hermitian symmetry manually.
    coeffs_full = np.concatenate([coeffs,
                                  np.conj(coeffs[-2:0:-1])]) if L % 2 == 0 else \
                  np.concatenate([coeffs,
                                  np.conj(coeffs[-1:0:-1])])
    real_seq = np.fft.irfft(coeffs_full, n=L)[:n]
    real_seq = np.maximum(real_seq, 0.0)
    s = real_seq.sum()
    if s == 0.0:
        real_seq = np.full(n, 1.0 / n)
    else:
        real_seq = real_seq / s
    return real_seq


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    ``evaluate_sequence``.  The routine respects a wall‑time budget,
    prints progress, and finally returns the best sequence found.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 0.5      # tiny safety margin

    # ------------------------------------------------------------------
    # 1. Problem sizes
    # ------------------------------------------------------------------
    n_large = 8001                # final resolution (odd, good trade‑off)
    n_small = 2001                # size used for the LP refinement

    # ------------------------------------------------------------------
    # 2. Generate a diverse pool of initial candidates (all ℓ₁‑normalised)
    # ------------------------------------------------------------------
    candidates = []

    # a) previous construction, if available
    try:
        prev = np.asarray(height_sequence_1, dtype=np.float64)   # type: ignore
        candidates.append(_interpolate(prev, n_large))
    except Exception:
        pass

    # b) analytic families
    alphas = np.concatenate([
        np.logspace(-2.0, -0.1, 12),  # U‑shaped (α<1)
        np.logspace(-0.1, 1.5, 20)    # peaked (α>1)
    ])
    for a in alphas:
        candidates.append(_beta_pdf(a, n_large))

    candidates.append(_cosine_pdf(n_large))

    # c) random Dirichlet draws (sparse)
    for _ in range(5):
        candidates.append(np.random.dirichlet(np.full(n_large, 0.5)))

    # d) random‑phase clipped shapes
    for i in range(5):
        candidates.append(_random_phase_shape(n_large, seed=seed + 100 + i))

    # ------------------------------------------------------------------
    # 3. Quick evaluation of the pool – keep the best so far
    # ------------------------------------------------------------------
    best_seq = None
    best_score = np.inf
    for cand in candidates:
        cand = np.maximum(cand, 0.0)
        if cand.sum() == 0.0:
            continue
        cand = cand / cand.sum()
        b = _self_convolution(cand)
        cur_score = 2.0 * n_large * b.max()
        if cur_score < best_score:
            best_score = cur_score
            best_seq = cand.copy()
    print(f"[phase‑1] best initial score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # 4. LP refinement on a moderate size (n_small)
    # ------------------------------------------------------------------
    # Down‑sample the current best to n_small for the LP stage.
    a_small = _interpolate(best_seq, n_small)

    # Parameters for the LP‑based improvement.
    t = 0.5                      # convex‑combination weight
    max_lp_iters = 12
    lp_iter = 0

    while lp_iter < max_lp_iters and time.time() < deadline:
        # current max‑convolution bound
        M = _self_convolution(a_small).max()
        # solve the linear programme
        g = _lp_step(a_small, M)
        if g is None:
            print(f"[LP] iteration {lp_iter}: solver failed – aborting LP phase")
            break

        # normalise g to ℓ₁‑norm = 1
        g_sum = g.sum()
        if g_sum == 0.0:
            g = np.full_like(g, 1.0 / g.size)
        else:
            g = g / g_sum

        # convex blend and re‑normalise
        a_small = (1.0 - t) * a_small + t * g
        a_small = np.maximum(a_small, 0.0)
        a_small = a_small / a_small.sum()

        # Evaluate the interpolated large sequence – keep if it improves.
        cand_large = _interpolate(a_small, n_large)
        cand_large = cand_large / cand_large.sum()
        cur_score_large = 2.0 * n_large * _self_convolution(cand_large).max()
        if cur_score_large < best_score:
            best_score = cur_score_large
            best_seq = cand_large.copy()
            print(f"[LP improve] iter {lp_iter} → score {best_score:.6f}")

        # slowly shrink the step size to stabilise later iterations
        t = max(0.1, t * 0.9)
        lp_iter += 1

    # ------------------------------------------------------------------
    # 5. Fine‑tuning with Adam on the probability simplex (large n)
    # ------------------------------------------------------------------
    a = best_seq.copy()
    a = np.maximum(a, 0.0)
    if a.sum() == 0.0:
        a = np.full_like(a, 1.0 / n_large)
    else:
        a = a / a.sum()

    # Log‑soft‑max parametrisation (guarantees non‑negativity & ℓ₁‑norm)
    eps = 1e-16
    log_z = np.log(a + eps)

    m = np.zeros_like(a)
    v = np.zeros_like(a)
    beta1, beta2 = 0.9, 0.999
    beta1_pow, beta2_pow = beta1, beta2

    base_lr = 0.7               # base learning rate (scaled by 1/√t)
    it = 0
    no_improve = 0
    jitter_std = 5e-4
    no_improve_limit = 20000

    # bookkeeping
    best_seq = a.copy()
    best_score = 2.0 * n_large * _self_convolution(a).max()
    print(f"[Adam start] score = {best_score:.6f}")

    while time.time() < deadline:
        # ---- current objective ----
        b = _self_convolution(a)
        max_b = b.max()
        cur_score = 2.0 * n_large * max_b

        # ---- store improvement ----
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[improve] it {it:7d} | score {best_score:.6f} | max {max_b:.8e}")
            no_improve = 0
            if best_score < 1.503:
                print("[target] desired bound reached – stopping early")
                break
        else:
            no_improve += 1

        # ---- sub‑gradient of the max‑operator (exact) ----
        tol = max_b * 1e-12
        mask = (b >= max_b - tol).astype(float)
        mask_sum = mask.sum()
        if mask_sum > 0.0:
            w = mask / mask_sum
        else:
            w = np.full_like(b, 1.0 / b.size)

        # ---- gradient w.r.t. a and then w.r.t. log‑parameters ----
        grad_a = _gradient(a, w)                # ∂/∂a of Σ w·(a⋆a)
        avg = a.dot(grad_a)                     # scalar  = a·∇f
        grad_z = a * (grad_a - avg)            # chain rule for log‑soft‑max

        # ---- Adam update in log‑space ----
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

        # recover a from log‑space and re‑normalise (soft‑max)
        a = np.exp(log_z)
        a = a / a.sum()

        # ---- occasional jitter to escape plateaus ----
        if no_improve > 5000:
            jitter = np.random.normal(scale=jitter_std, size=n_large)
            log_z += jitter
            a = np.exp(log_z)
            a = a / a.sum()
            no_improve = 0
            print(f"[jitter] it {it}")

        # ---- full restart if we get stuck for a long time ----
        if no_improve > no_improve_limit:
            a = np.random.dirichlet(np.full(n_large, 0.5))
            log_z = np.log(a + eps)
            m.fill(0.0)
            v.fill(0.0)
            beta1_pow, beta2_pow = beta1, beta2
            no_improve = 0
            print(f"[restart] it {it}")

    # ------------------------------------------------------------------
    # 6. Final sanity check (optional)
    # ------------------------------------------------------------------
    try:
        val = evaluate_sequence(best_seq.tolist())
        print(f"[final] best_score={best_score:.6f}, evaluate_sequence={val:.6f}")
    except Exception:
        print(f"[final] best_score={best_score:.6f}")

    # Return the plain list as required by the outer harness.
    return best_seq.tolist()