"""
Hybrid stochastic search for a low‑max‑autocorrelation step function.

Algorithm
---------
* Initialise a population of plausible probability vectors (Beta PDFs,
  cosine shape, a Dirichlet sample, optionally the previous best solution).
* Keep the best candidate `a` (ℓ₁‑norm = 1).  Its quality is measured by
  ``score = 2·n·max(conv(a,a))`` – this is exactly the value returned by
  ``evaluate_sequence`` when the sum of the coefficients equals 1.
* Main loop (≤ 1000 s):
    – Simulated‑annealing mutation: move a small random amount of mass
      from one index to another and accept the move if it improves the
      score or with a temperature‑dependent probability.
    – Every few thousand iterations solve a tiny linear programme that
      seeks a feasible direction `g` with the largest possible ℓ₁‑mass
      while keeping ``conv(a,g) ≤ max(conv(a,a))``.  Mixing the current
      vector with this extreme point often reduces the peak.
    – Occasionally invoke a short Adam‑gradient refinement (the same
      “soft‑max → exact‑subgradient” schedule used in the reference code)
      to polish the solution.
    – Record the best ever vector and stop early if the target bound
      (1.503) is reached.
* Return the best sequence as a plain Python list.

All helper functions are defined at module level – no closures or lambdas.
The search works on a moderate size (default n = 2001) to keep each
iteration cheap while still allowing high‑quality solutions.
"""

import time
import math
import numpy as np
from scipy.special import beta as beta_func
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Low‑level utilities
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two not less than ``x``."""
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
    """Return the linear self‑convolution a ∗ a."""
    return _convolution_fft(a, a)


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Sub‑gradient of ``∑_k w_k (a∗a)_k`` w.r.t. ``a``.
    Implements 2·conv(a,reversed(w)) restricted to the first |a| entries.
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)               # length = 3·n‑2
    start = w.size - 1                                   # = 2·n‑2
    idx = start - np.arange(a.size)                      # reversed slice
    grad = 2.0 * conv_full[idx]
    return grad


def _beta_pdf(alpha: float, n: int) -> np.ndarray:
    """
    Symmetric Beta(α,α) density sampled on the grid {i/(n‑1)}.
    The result is ℓ₁‑normalised.
    """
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
    Raised‑cosine shape on the grid.
    a_i ∝ (1 + cos(2π(i/(n‑1)‑0.5)) )_+ .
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
# Linear‑programming direction finder
# ----------------------------------------------------------------------


def _lp_improve(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   max  Σ g_i   s.t.   conv(f,g) ≤ M   and   Σ g_i ≤ 1 , g_i ≥ 0.
    Returns the optimal ``g`` normalised to sum = 1 (or None if LP fails).
    """
    n = f.size
    m = 2 * n - 1                     # length of a∗g

    # Build Toeplitz matrix A where A @ g = conv(f,g)
    A = np.zeros((m, n), dtype=np.float64)
    for i in range(n):
        A[i:i + n, i] = f

    # Upper‑bounds for each convolution entry
    b_ub = np.full(m, M, dtype=np.float64)

    # Add the ℓ₁‑normalisation constraint Σ g_i ≤ 1
    A = np.vstack([A, np.ones((1, n), dtype=np.float64)])
    b_ub = np.concatenate([b_ub, [1.0]])

    # Objective: maximise Σ g_i  →  minimise -Σ g_i
    c = -np.ones(n, dtype=np.float64)

    bounds = [(0.0, None) for _ in range(n)]

    # Use the HiGHS solver (fast and reliable)
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})

    if not res.success:
        return None

    g = res.x
    s = g.sum()
    if s == 0.0:
        return np.full_like(g, 1.0 / n)
    return g / s


# ----------------------------------------------------------------------
# Short Adam refinement (identical to the reference but wrapped)
# ----------------------------------------------------------------------


def _adam_refine(a: np.ndarray,
                 n_iters: int = 500,
                 base_lr: float = 0.5,
                 beta1: float = 0.9,
                 beta2: float = 0.999,
                 eps: float = 1e-16) -> np.ndarray:
    """Perform a few Adam steps on the soft‑max parametrisation."""
    n = a.size
    log_z = np.log(a + eps)
    m = np.zeros_like(a)
    v = np.zeros_like(a)
    beta1_pow = 1.0
    beta2_pow = 1.0
    alpha_max = 200.0
    alpha = 1.5
    alpha_inc = 1.008

    for it in range(1, n_iters + 1):
        # current self‑convolution
        b = _self_convolution(a)
        max_b = b.max()

        # exact sub‑gradient (uniform weight over all maximal entries)
        tol = max_b * 1e-12
        mask = (b >= max_b - tol).astype(float)
        total = mask.sum()
        if total > 0.0:
            w = mask / total
        else:
            w = np.full_like(b, 1.0 / b.size)

        # gradient w.r.t. a and then w.r.t. log‑variables
        grad_a = _gradient(a, w)
        avg = np.dot(a, grad_a)
        grad_z = a * (grad_a - avg)

        # Adam update
        m = beta1 * m + (1.0 - beta1) * grad_z
        v = beta2 * v + (1.0 - beta2) * (grad_z ** 2)
        beta1_pow *= beta1
        beta2_pow *= beta2
        m_hat = m / (1.0 - beta1_pow)
        v_hat = v / (1.0 - beta2_pow)

        lr_t = base_lr / np.sqrt(it)
        step = lr_t * m_hat / (np.sqrt(v_hat) + eps)
        log_z -= step

        # recover a
        a = np.exp(log_z)
        s = a.sum()
        if s == 0.0:
            a = np.full_like(a, 1.0 / n)
        else:
            a = a / s

        # temperature for the soft‑max approximation of the max‑operator
        if alpha < alpha_max:
            alpha = min(alpha * alpha_inc, alpha_max)

    return a


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     n: int = 2001) -> list[float]:
    """
    Search for a non‑negative step‑function (list of heights) that minimises
    ``evaluate_sequence``.  Uses a hybrid of simulated annealing,
    occasional linear‑programming direction steps and short Adam refinements.
    The routine respects a wall‑time budget and returns the best sequence
    found (as a plain Python list).
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5          # small safety margin

    # --------------------------------------------------------------
    # 1. Build a set of initial candidates (all ℓ₁‑normalised)
    # --------------------------------------------------------------
    init_candidates = []

    # a) reuse the previous best if available
    try:
        prev = np.asarray(height_sequence_1, dtype=np.float64)   # type: ignore
        if prev.size != n:
            # linear interpolation to required size
            old_x = np.linspace(0, 1, prev.size)
            new_x = np.linspace(0, 1, n)
            prev = np.interp(new_x, old_x, prev)
        init_candidates.append(prev / prev.sum())
    except Exception:
        pass

    # b) analytical shapes
    for a in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
        init_candidates.append(_beta_pdf(a, n))
    init_candidates.append(_cosine_pdf(n))

    # c) a random Dirichlet start (concentration 0.5 → sparse)
    init_candidates.append(np.random.dirichlet(np.full(n, 0.5)))

    # --------------------------------------------------------------
    # 2. Choose the best among the cheap candidates
    # --------------------------------------------------------------
    best_seq = None
    best_score = np.inf
    for cand in init_candidates:
        val = 2.0 * n * _self_convolution(cand).max()
        if val < best_score:
            best_score = val
            best_seq = cand.copy()
    if best_seq is None:
        # fallback – uniform distribution
        best_seq = np.full(n, 1.0 / n)
        best_score = 2.0 * n * _self_convolution(best_seq).max()

    a = best_seq.copy()                 # current state (always ℓ₁‑normalised)
    best_seq = a.copy()
    best_score = 2.0 * n * _self_convolution(a).max()
    print(f"[init] n={n}, best_initial_score={best_score:.6f}")

    # --------------------------------------------------------------
    # 3. Main stochastic optimisation loop
    # --------------------------------------------------------------
    it = 0
    T0 = 0.02                     # initial temperature (relative to the score)
    max_no_improve = 5000        # after this many stale iterations add jitter
    stale = 0

    while time.time() < deadline:
        # current score (used for Metropolis acceptance)
        cur_val = 2.0 * n * _self_convolution(a).max()

        # ---------------------------------------------------------- 
        # 3a. Simulated‑annealing mutation
        # ----------------------------------------------------------
        cand = a.copy()

        # pick source index with non‑negligible mass
        src = np.random.randint(n)
        if cand[src] < 1e-12:
            nz = np.where(cand > 1e-12)[0]
            if nz.size:
                src = np.random.choice(nz)

        dst = np.random.randint(n)
        # move a random amount (up to 2 % of the total mass)
        eps_move = 0.02
        delta = np.random.rand() * min(eps_move, cand[src])
        cand[src] -= delta
        cand[dst] += delta

        # re‑normalise (keeps ℓ₁‑norm = 1)
        cand = np.maximum(cand, 0.0)
        s = cand.sum()
        if s == 0.0:
            cand = np.full_like(cand, 1.0 / n)
        else:
            cand /= s

        cand_val = 2.0 * n * _self_convolution(cand).max()

        # temperature schedule (linear cooling)
        elapsed = time.time() - start_time
        frac = min(elapsed / budget_s, 1.0)
        temperature = T0 * (1.0 - frac)

        # Metropolis acceptance
        accept = False
        if cand_val < cur_val:
            accept = True
        elif temperature > 0.0:
            prob = math.exp(-(cand_val - cur_val) / temperature)
            if np.random.rand() < prob:
                accept = True

        if accept:
            a = cand
            cur_val = cand_val
            stale = 0
        else:
            stale += 1

        # ----------------------------------------------------------
        # 3b. Record global improvement
        # ----------------------------------------------------------
        if cur_val < best_score:
            best_score = cur_val
            best_seq = a.copy()
            print(f"[improve] iter {it:7d} | score={best_score:.6f}")
            stale = 0
            if best_score < 1.503:
                print("[target] desired bound reached – terminating early.")
                break

        # ----------------------------------------------------------
        # 3c. Occasional jitter to escape plateaus
        # ----------------------------------------------------------
        if stale >= max_no_improve:
            jitter_std = 1e-3
            log_z = np.log(a + 1e-16)
            log_z += np.random.normal(scale=jitter_std, size=n)
            a = np.exp(log_z)
            a /= a.sum()
            stale = 0
            print(f"[jitter] iter {it}")

        # ----------------------------------------------------------
        # 3d. Linear‑programming direction step (rare)
        # ----------------------------------------------------------
        if it % 5000 == 0 and it > 0:
            # bound for current vector
            M = _self_convolution(a).max()
            g = _lp_improve(a, M)
            if g is not None:
                t = 0.2                     # mixing weight
                a = (1.0 - t) * a + t * g
                a = np.maximum(a, 0.0)
                a /= a.sum()
                # evaluate after mixing
                new_val = 2.0 * n * _self_convolution(a).max()
                if new_val < best_score:
                    best_score = new_val
                    best_seq = a.copy()
                    print(f"[lp‑mix] iter {it} | score={best_score:.6f}")

        # ----------------------------------------------------------
        # 3e. Short Adam refinement (very occasional)
        # ----------------------------------------------------------
        if it % 20000 == 0 and it > 0:
            a = _adam_refine(a, n_iters=2000)
            refined_val = 2.0 * n * _self_convolution(a).max()
            if refined_val < best_score:
                best_score = refined_val
                best_seq = a.copy()
                print(f"[adam] iter {it} | score={best_score:.6f}")

        it += 1

    # --------------------------------------------------------------
    # 4. Final sanity check using the supplied evaluate_sequence
    # --------------------------------------------------------------
    try:
        final_val = evaluate_sequence(best_seq.tolist())
        print(f"[final] iterations={it}, best_score={best_score:.6f}, "
              f"evaluate_sequence={final_val:.6f}")
    except Exception as exc:  # pragma: no cover
        print("[final] evaluate_sequence raised an exception:", exc)

    return best_seq.tolist()