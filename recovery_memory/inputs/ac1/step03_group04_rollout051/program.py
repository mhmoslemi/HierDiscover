"""
Propose a step‑function (non‑negative heights) with a low value of
evaluate_sequence().  The method has two stages:

1. **Small‑scale linear‑programming refinement** (n≈600).  
   For a probability vector p (sum=1) we maximise its total mass under the
   constraint p·g ≤ M, where M = max(p∗p) and ∗ denotes linear convolution.
   The LP (solved with SciPy’s HiGHS) pushes mass into “quiet’’ positions.
   The resulting distribution is mixed back into p, decreasing the peak of
   the self‑convolution.

2. **Large‑scale Adam optimisation** (n≈8000).  
   The distribution from stage 1 is interpolated to a larger grid and
   refined with mirror‑descent on the simplex (log‑soft‑max
   parametrisation).  An annealed soft‑max approximates the max‑operator,
   Adam supplies adaptive step‑sizes and occasional jitter avoids plateaus.

Both stages respect the 1000 s wall‑time budget and return the best
sequence discovered (as a plain Python list).  The algorithm is
fully reproducible, uses only NumPy / SciPy and prints status updates.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Low‑level convolution utilities (FFT based, O(n log n))
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two ≥ x."""
    return 1 << (x - 1).bit_length()


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution via real FFT (fast)."""
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Return a∗a (linear convolution) using FFT."""
    return _convolution_fft(a, a)


def _softmax_weights(b: np.ndarray, alpha: float) -> np.ndarray:
    """Smooth approximation of the max‑operator (soft‑max over b)."""
    b_max = b.max()
    shifted = b - b_max          # ≤ 0
    exp_vals = np.exp(alpha * shifted)
    total = exp_vals.sum()
    if total == 0.0:
        return np.full_like(b, 1.0 / b.size)
    return exp_vals / total


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Sub‑gradient of  Σ_k w_k (a∗a)_k  w.r.t. a.
    It equals 2·conv(a, rev(w)) restricted to the first |a| entries.
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)          # length = n + (2n‑1) -1
    start = w.size - 1
    # extract the slice that aligns with the coordinates of a
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


# ----------------------------------------------------------------------
# Small‑scale LP refinement (n ≈ 600)
# ----------------------------------------------------------------------


def _build_conv_matrix(p: np.ndarray) -> np.ndarray:
    """
    Build the matrix A (size (2n‑1) × n) such that
    (A @ g)[k] = (p ∗ g)_k  for all k.
    Column j of A contains the vector p placed from row j to j+n‑1.
    """
    n = p.size
    K = 2 * n - 1
    A = np.zeros((K, n), dtype=np.float64)
    for j in range(n):
        A[j:j + n, j] = p
    return A


def _lp_refine(p: np.ndarray, deadline: float) -> np.ndarray:
    """
    Repeatedly solve the LP

        maximise  Σ g_i
        subject   p ∗ g ≤ M,
                   g ≥ 0,

    where M = max(p∗p).  The solution g is mixed back into p
    (convex combination) whenever the maximal convolution value
    decreases.  The loop stops when time runs out or when no
    improvement is possible.
    """
    n = p.size
    best = p.copy()
    best_M = np.max(_self_convolution(p))

    # limits – a few dozen LP solves are enough for the tiny problem
    max_lp_iters = 200
    while max_lp_iters > 0 and time.time() < deadline:
        M = best_M
        A = _build_conv_matrix(best)               # (2n‑1) × n
        b_ub = np.full(2 * n - 1, M, dtype=np.float64)
        c = -np.ones(n, dtype=np.float64)          # maximise Σ g ⇢ minimise −Σ g
        bounds = [(0.0, None)] * n

        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})
        if not res.success:
            break

        g0 = res.x
        s0 = g0.sum()
        if s0 <= 1e-12:
            break

        # scale g0 to have the same ℓ₁‑norm as best (here the norm is 1)
        g = g0 / s0

        # try to mix g back into best – use a simple back‑tracking on t
        t = 0.5
        improved = False
        while t > 1e-4:
            cand = (1.0 - t) * best + t * g
            cand = np.clip(cand, 0.0, None)
            cand /= cand.sum()
            cand_M = np.max(_self_convolution(cand))
            if cand_M < best_M - 1e-14:            # genuine improvement
                best = cand
                best_M = cand_M
                improved = True
                break
            t *= 0.5

        if not improved:
            # no mixing step could improve – stop the LP phase
            break

        max_lp_iters -= 1

    return best


# ----------------------------------------------------------------------
# Large‑scale Adam optimiser (n ≈ 8000)
# ----------------------------------------------------------------------


def _adam_optimize(a0: np.ndarray, deadline: float,
                   target: float = 1.503) -> np.ndarray:
    """
    Mirror‑descent / Adam optimisation on the simplex.
    a0 must already be normalised (ℓ₁‑norm = 1).
    Returns the best vector observed before the time limit.
    """
    a = a0.copy()
    eps = 1e-16
    log_z = np.log(a + eps)          # log‑space (soft‑max) variables

    m = np.zeros_like(a)
    v = np.zeros_like(a)
    beta1, beta2 = 0.9, 0.999
    beta1_pow, beta2_pow = beta1, beta2

    # soft‑max temperature for the max‑approximation
    alpha = 2.0
    alpha_inc = 1.015
    alpha_max = 200.0

    base_lr = 0.5

    best_seq = a.copy()
    best_score = 2.0 * a.size * np.max(_self_convolution(a))

    it = 0
    no_improve = 0
    jitter_std = 5e-4
    while time.time() < deadline:
        # ------- objective -------
        b = _self_convolution(a)
        max_b = b.max()
        cur_score = 2.0 * a.size * max_b

        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if best_score < target:
                # good enough – stop early
                break
        else:
            no_improve += 1

        # ------- weighting vector w (soft‑max or exact) -------
        if alpha < alpha_max:
            w = _softmax_weights(b, alpha)
        else:
            # exact sub‑gradient: uniform over (near‑)maximal entries
            tol = max_b * 1e-12
            mask = (b >= max_b - tol).astype(float)
            tot = mask.sum()
            w = mask / tot if tot > 0 else np.full_like(b, 1.0 / b.size)

        # ------- gradient w.r.t. a then to log‑variables -------
        grad_a = _gradient(a, w)                 # ∇_a
        avg = np.dot(a, grad_a)                  # a·∇_a
        grad_z = a * (grad_a - avg)              # ∇_z (mirror‑descent)

        # ------- Adam update (log‑space) -------
        it += 1
        m = beta1 * m + (1.0 - beta1) * grad_z
        v = beta2 * v + (1.0 - beta2) * (grad_z ** 2)

        beta1_pow *= beta1
        beta2_pow *= beta2
        m_hat = m / (1.0 - beta1_pow)
        v_hat = v / (1.0 - beta2_pow)

        lr_t = base_lr / np.sqrt(it + 1.0)
        step = lr_t * m_hat / (np.sqrt(v_hat) + eps)
        log_z -= step

        # recover a from log‑space (soft‑max) and re‑normalise
        a = np.exp(log_z)
        a_sum = a.sum()
        a = a / a_sum if a_sum > 0 else np.full_like(a, 1.0 / a.size)

        # ------- temperature schedule -------
        alpha = min(alpha * alpha_inc, alpha_max)

        # ------- occasional jitter to leave plateaus -------
        if no_improve > 4000:
            jitter = np.random.normal(scale=jitter_std, size=a.size)
            log_z += jitter
            a = np.exp(log_z)
            a = a / a.sum()
            no_improve = 0

    return best_seq


# ----------------------------------------------------------------------
# Main entry point required by the evaluator
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step‑function that minimises
    evaluate_sequence().  The routine respects the supplied time budget
    (≈1000 s) and returns the best sequence found as a plain Python list.
    """
    np.random.seed(seed)
    deadline = time.time() + float(budget_s) - 0.5   # tiny safety margin

    # ------------------------------------------------------------------
    # 1. Small LP stage (n_small ≈ 600)
    # ------------------------------------------------------------------
    n_small = 600                         # fast LP solves, still captures shape
    a_small = np.full(n_small, 1.0 / n_small)   # start from uniform

    # try a few analytical seeds and keep the one with the lowest initial bound
    seeds = [a_small]
    # symmetric beta pdfs (α∈[0.5, 4]) – quick analytic candidates
    for a in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
        x = np.arange(n_small, dtype=float) / (n_small - 1)
        pdf = np.power(x, a - 1) * np.power(1.0 - x, a - 1)
        pdf_sum = pdf.sum()
        if pdf_sum == 0.0:
            pdf = np.full_like(pdf, 1.0 / n_small)
        else:
            pdf /= pdf_sum
        seeds.append(pdf)

    # pick the best among the cheap seeds (objective = 2·n·max(b))
    best_local = None
    best_val = np.inf
    for cand in seeds:
        M = np.max(_self_convolution(cand))
        val = 2.0 * n_small * M
        if val < best_val:
            best_val = val
            best_local = cand.copy()
    a_small = best_local

    # LP refinement – allocate roughly 20 % of the total budget
    lp_deadline = min(deadline, time.time() + 0.20 * float(budget_s))
    a_small = _lp_refine(a_small, lp_deadline)

    # ------------------------------------------------------------------
    # 2. Upsample to a larger grid (n_large ≈ 8000)
    # ------------------------------------------------------------------
    n_large = 8001                       # odd size – keeps middle index integral
    old_idx = np.linspace(0.0, 1.0, a_small.size)
    new_idx = np.linspace(0.0, 1.0, n_large)
    a_large = np.interp(new_idx, old_idx, a_small)
    a_large = np.clip(a_large, 0.0, None)
    a_large /= a_large.sum()             # enforce ℓ₁‑norm = 1

    # ------------------------------------------------------------------
    # 3. Large‑scale Adam optimisation (use remaining time)
    # ------------------------------------------------------------------
    final_seq = _adam_optimize(a_large, deadline, target=1.503)

    # ------------------------------------------------------------------
    # 4. Final sanity check via evaluate_sequence (optional)
    # ------------------------------------------------------------------
    try:
        val = evaluate_sequence(final_seq.tolist())
        print(f"[final] best_score={2.0 * len(final_seq) * np.max(_self_convolution(final_seq)):.6f}, "
              f"evaluate_sequence={val:.6f}")
    except Exception as exc:            # evaluate_sequence may not be present in the sandbox
        print("[final] evaluation failed:", exc)

    # Return as plain Python list – evaluate_sequence expects a list of floats
    return final_seq.tolist()