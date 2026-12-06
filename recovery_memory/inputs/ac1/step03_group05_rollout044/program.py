"""
Hybrid random‑initialisation + projected Adam + occasional LP mixing.

1.  A cheap random search on a modest grid (n≈2000) builds a diverse
    pool of β‑, power‑, exponential‑ and cosine‑shaped step functions.
    The best candidate (symmetrised, ℓ₁‑normalised) is up‑sampled to the
    target size (default 8001).

2.  The main optimiser works on the full size:
    – a projected Adam step minimises the smooth approximation of the
      max‑convolution (soft‑max with a temperature that is increased
      slowly);
    – every ``LP_PERIOD`` iterations a tiny linear‑program is solved:
      maximise ℓ₁‑norm of a new vector ``g`` under the current bound
      ``M = max(a*a)``.  Mixing ``a←(1‑t)·a + t·g`` often reduces the peak
      faster than pure gradients.
    – symmetry (a ↔ a[::-1]) and the ℓ₁‑simplex are enforced after each
      update; jitter is injected after long stagnation.

The routine respects the supplied time budget (default 1000 s) and
returns the best sequence found as a plain Python list.
"""

import time
import numpy as np
from scipy.special import beta as beta_func
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Low‑level utilities (no closures)
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two ≥ x."""
    return 1 << (x - 1).bit_length()


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection of ``v`` onto the simplex {x≥0, Σx = s}.
    """
    if s < 0:
        raise ValueError("simplex size must be non‑negative")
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


def _softmax_weights(b: np.ndarray, alpha: float) -> np.ndarray:
    """
    Soft‑max weighting of ``b`` – returns a probability vector.
    """
    b_max = b.max()
    shifted = b - b_max                # ≤ 0  → safe exponentials
    exp_vals = np.exp(alpha * shifted)
    total = exp_vals.sum()
    if total == 0.0:
        return np.full_like(b, 1.0 / b.size)
    return exp_vals / total


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Linear convolution via real FFT.
    Result length = len(x)+len(y)-1.
    """
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Linear self‑convolution a*a."""
    return _convolution_fft(a, a)


def _gradient(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of Σ_k w_k (a*a)_k w.r.t. a.
    Formula: 2·conv(a, rev(w)) restricted to the first |a| entries.
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)
    start = w.size - 1                     # = 2·|a|‑2
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


# ----------------------------------------------------------------------
# Parametric families for the cheap random search
# ----------------------------------------------------------------------


def _shape_beta(alpha: float, beta_: float, n: int) -> np.ndarray:
    """Symmetric (or not) Beta(α,β) PDF on a uniform grid, ℓ₁‑normalised."""
    idx = np.arange(n, dtype=float)
    x = idx / (n - 1)
    eps = 1e-12
    x = np.clip(x, eps, 1.0 - eps)
    pdf = np.power(x, alpha - 1) * np.power(1.0 - x, beta_ - 1)
    norm = beta_func(alpha, beta_)
    pdf = pdf / norm
    s = pdf.sum()
    if s == 0.0:
        pdf = np.full_like(pdf, 1.0 / n)
    else:
        pdf = pdf / s
    return pdf


def _shape_power(p: float, q: float, n: int) -> np.ndarray:
    """a_i ∝ (i+1)^p·(n‑i)^q, symmetrised and ℓ₁‑normalised."""
    idx = np.arange(n, dtype=float)
    eps = 1e-12
    left = (idx + 1.0 + eps) ** p
    right = (n - idx + eps) ** q
    arr = left * right
    arr = np.maximum(arr, 0.0)
    s = arr.sum()
    if s == 0.0:
        arr = np.full_like(arr, 1.0 / n)
    else:
        arr = arr / s
    return arr


def _shape_exponential(c: float, n: int) -> np.ndarray:
    """a_i ∝ exp(-c·i) + exp(-c·(n‑1‑i)), ℓ₁‑normalised."""
    idx = np.arange(n, dtype=float)
    arr = np.exp(-c * idx) + np.exp(-c * (n - 1 - idx))
    arr = np.maximum(arr, 0.0)
    s = arr.sum()
    if s == 0.0:
        arr = np.full_like(arr, 1.0 / n)
    else:
        arr = arr / s
    return arr


def _shape_cosine(p: float, n: int) -> np.ndarray:
    """a_i ∝ (1‑cos(π·i/(n‑1)))^p, ℓ₁‑normalised."""
    idx = np.arange(n, dtype=float)
    x = idx / (n - 1)
    arr = (1.0 - np.cos(np.pi * x)) ** p
    arr = np.maximum(arr, 0.0)
    s = arr.sum()
    if s == 0.0:
        arr = np.full_like(arr, 1.0 / n)
    else:
        arr = arr / s
    return arr


def _shape_dirichlet(alpha: float, n: int) -> np.ndarray:
    """Draw a Dirichlet vector with concentration ``alpha`` and normalise."""
    conc = np.full(n, alpha)
    arr = np.random.dirichlet(conc)
    arr = np.maximum(arr, 0.0)
    s = arr.sum()
    if s == 0.0:
        arr = np.full_like(arr, 1.0 / n)
    else:
        arr = arr / s
    return arr


# ----------------------------------------------------------------------
# Small helper for the LP mixing step
# ----------------------------------------------------------------------


def _lp_optimize_g(a: np.ndarray, M: float, tol: float = 1e-12,
                   max_iter: int = 8) -> np.ndarray:
    """
    Solve  max Σ g_i  s.t. a * g ≤ M  (elementwise),  g≥0.
    Only constraints that are currently active (or become violated) are used.
    Returns a feasible vector g (ℓ₁‑norm not fixed – it will be re‑scaled later).
    """
    n = a.shape[0]
    conv_aa = _self_convolution(a)
    active = np.where(conv_aa >= M - tol)[0]
    if active.size == 0:
        active = np.array([np.argmax(conv_aa)], dtype=int)

    for _ in range(max_iter):
        rows = []
        for k in active:
            row = np.zeros(n, dtype=float)
            start = max(0, k - (n - 1))
            end = min(k, n - 1)
            # indices of x that appear in (a * x)[k]
            idx = k - np.arange(start, end + 1)
            row[start:end + 1] = a[idx]
            rows.append(row)
        A_ub = np.stack(rows)                # shape (|active|, n)
        b_ub = np.full(A_ub.shape[0], M)

        res = linprog(c=-np.ones(n), A_ub=A_ub, b_ub=b_ub,
                      bounds=[(0, None)] * n,
                      method='highs',
                      options={'presolve': True, 'time_limit': 5.0})
        if not res.success:
            # fall back to the current a (feasible) – this is safe
            return a.copy()
        g = res.x

        # Verify feasibility on *all* indices
        conv_ag = _convolution_fft(a, g)
        viol = np.where(conv_ag > M + tol)[0]
        if viol.size == 0:
            return g
        # expand the active set and repeat
        active = np.unique(np.concatenate([active, viol]))
    # Return the last attempt even if infeasible (will be projected later)
    return g


# ----------------------------------------------------------------------
# Scoring (fast version of evaluate_sequence)
# ----------------------------------------------------------------------


def _score_from_a(a: np.ndarray, n: int) -> float:
    """
    For a vector ``a`` with ℓ₁‑norm = 1 the true objective equals
    2·n·max(a*a).
    """
    b = _self_convolution(a)
    return 2.0 * n * b.max()


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step‑function that minimises
    ``evaluate_sequence``.  The routine combines a cheap random
    exploration on a coarse grid with a projected Adam optimiser on the
    full size, enhanced by periodic LP‑based mixing.
    """
    np.random.seed(seed)
    deadline = time.time() + budget_s - 1.0          # safety margin

    # ------------------------------------------------------------------
    # 0. Problem size
    # ------------------------------------------------------------------
    # Prefer the length of the previously found best sequence if it exists,
    # otherwise fall back to 8001 (the size used in the reference code).
    try:
        n_target = len(height_sequence_1)          # type: ignore[name-defined]
    except Exception:
        n_target = 8001

    simplex_sum = 1.0                              # we stay on the ℓ₁‑simplex

    # ------------------------------------------------------------------
    # 1. Coarse random search (n≈2000)
    # ------------------------------------------------------------------
    n_coarse = 2000
    best_coarse = None
    best_coarse_score = np.inf

    # allocate about 15 % of the total budget (or 180 s, whichever is smaller)
    coarse_budget = min(180.0, budget_s * 0.15)
    coarse_deadline = time.time() + coarse_budget
    families = ['beta', 'power', 'expo', 'cos', 'dir']
    n_trials = 0

    while time.time() < coarse_deadline:
        choice = np.random.choice(families)
        if choice == 'beta':
            a = np.random.uniform(0.2, 5.0)
            b = np.random.uniform(0.2, 5.0)
            cand = _shape_beta(a, b, n_coarse)
        elif choice == 'power':
            p = np.random.uniform(-2.0, 2.0)
            q = np.random.uniform(-2.0, 2.0)
            cand = _shape_power(p, q, n_coarse)
        elif choice == 'expo':
            c = np.random.uniform(0.0005, 0.02)
            cand = _shape_exponential(c, n_coarse)
        elif choice == 'cos':
            p = np.random.uniform(0.5, 5.0)
            cand = _shape_cosine(p, n_coarse)
        else:  # 'dir'
            conc = np.random.uniform(0.05, 3.0)
            cand = _shape_dirichlet(conc, n_coarse)

        # enforce symmetry (helps the convolution)
        cand = (cand + cand[::-1]) * 0.5
        cand = np.maximum(cand, 0.0)
        cand = _project_simplex(cand, simplex_sum)

        score = _score_from_a(cand, n_coarse)
        n_trials += 1
        if score < best_coarse_score:
            best_coarse_score = score
            best_coarse = cand.copy()
            print(f"[coarse] trial {n_trials:5d} | score={score:.6f}")

    if best_coarse is None:
        # fallback: uniform distribution
        best_coarse = np.full(n_coarse, 1.0 / n_coarse)

    # ------------------------------------------------------------------
    # 2. Upsample to the target size and initialise the main optimiser
    # ------------------------------------------------------------------
    x_coarse = np.linspace(0.0, 1.0, n_coarse)
    x_target = np.linspace(0.0, 1.0, n_target)
    a = np.interp(x_target, x_coarse, best_coarse)
    a = np.maximum(a, 0.0)
    a = _project_simplex(a, simplex_sum)
    a = (a + a[::-1]) * 0.5                     # enforce exact symmetry

    best_seq = a.copy()
    best_score = _score_from_a(a, n_target)
    print(f"[init] n_target={n_target}, coarse_score={best_coarse_score:.6f}, "
          f"init_score={best_score:.6f}")

    # ------------------------------------------------------------------
    # 3. Hyper‑parameters for the Adam optimiser + LP mixing
    # ------------------------------------------------------------------
    # Adam state
    m = np.zeros_like(a)
    v = np.zeros_like(a)
    beta1, beta2 = 0.9, 0.999
    eps_adam = 1e-8
    base_lr = 0.5

    # Soft‑max temperature (approximates the max)
    alpha = 1.0
    max_alpha = 400.0
    alpha_inc = 1.005

    # Mixing with LP solution
    LP_PERIOD = 250                 # iterations between LP mixes
    t_mix = 0.07                    # convex‑combination weight

    # Stagnation handling
    stagnation = 0
    jitter_std = 5e-4

    it = 0

    # ------------------------------------------------------------------
    # 4. Main optimisation loop
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # ----- current objective -----
        b_self = _self_convolution(a)
        max_b = b_self.max()
        cur_score = 2.0 * n_target * max_b

        # ----- record improvement -----
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[improve] it {it:6d} | score={best_score:.6f} "
                  f"| max_b={max_b:.2e} | alpha={alpha:.2f}")
            stagnation = 0
        else:
            stagnation += 1

        # ----- early exit if target reached -----
        if best_score < 1.503:
            print("[target] desired bound reached.")
            break

        # ----- weighting vector w (soft‑max or exact sub‑gradient) -----
        if alpha < max_alpha:
            w = _softmax_weights(b_self, alpha)
        else:
            mask = (b_self >= max_b - 1e-14).astype(float)
            w = mask / mask.sum() if mask.sum() > 0 else np.full_like(b_self, 1.0 / b_self.size)

        # ----- gradient of the smoothed objective -----
        grad = _gradient(a, w)

        # ----- Adam update -----
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** (it + 1))
        v_hat = v / (1.0 - beta2 ** (it + 1))
        step = base_lr * m_hat / (np.sqrt(v_hat) + eps_adam)

        a_new = a - step
        a_new = _project_simplex(a_new, simplex_sum)
        a_new = (a_new + a_new[::-1]) * 0.5   # enforce symmetry

        # ----- occasional LP mixing (helps to break plateaus) -----
        if it > 0 and (it % LP_PERIOD) == 0:
            g = _lp_optimize_g(a, max_b)
            # re‑normalise the LP solution
            g = np.maximum(g, 0.0)
            g = _project_simplex(g, simplex_sum)
            g = (g + g[::-1]) * 0.5
            a_new = (1.0 - t_mix) * a + t_mix * g
            a_new = _project_simplex(a_new, simplex_sum)
            a_new = (a_new + a_new[::-1]) * 0.5

        # ----- jitter to escape long stagnation -----
        if stagnation > 500:
            jitter = np.random.normal(scale=jitter_std * simplex_sum / n_target,
                                      size=n_target)
            a_new = a_new + jitter
            a_new = _project_simplex(a_new, simplex_sum)
            a_new = (a_new + a_new[::-1]) * 0.5
            stagnation = 0
            print(f"[jitter] it {it:6d} – injected random noise")

        # ----- temperature update -----
        alpha = min(alpha * alpha_inc, max_alpha)

        # ----- accept the new point -----
        a = a_new
        it += 1

    print(f"[final] iterations={it}, best_score={best_score:.6f}")
    return best_seq.tolist()