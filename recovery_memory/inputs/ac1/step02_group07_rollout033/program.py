"""
Improved step‑function search.

The objective after normalising ‖a‖₁ = √(2 n) is simply
    max_k (a ⋆ a)[k] .
We therefore minimise the peak of the self‑convolution while keeping a ≥ 0
and Σa = √(2 n).

The search consists of many short independent runs.  Each run:

1. Picks a length n (2000‑8000) and an initial feasible vector
   (uniform, exponential, Dirichlet or a perturbation of the best so far).

2. Optimises the peak with a *soft‑max* Adam descent (the soft‑max gets very
   sharp, i.e. α up to 2000).  If the run becomes stalled, a *hard‑max*
   sub‑gradient phase finishes the refinement.

3. When a sufficiently good vector is found (peak < 1.6) an LP is solved:
   maximise Σb  subject to b ≥ 0 and (a ⋆ b) ≤ current‑peak.
   The solution b is scaled to the required ℓ₁‑norm and mixed with a.
   This “linear‑programming kick‑step’’ often lowers the peak dramatically.

4. The best vector of the run is compared to the global best.

After the time budget a final polishing hard‑max run (and a final LP step
if cheap) is applied to the global best and the resulting list is returned.
All vectors are kept on the ℓ₁‑simplex, so the value returned by
`evaluate_sequence` equals the peak of the self‑convolution.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz


# ----------------------------------------------------------------------
# Low‑level utilities
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two ≥ x."""
    return 1 << (x - 1).bit_length()


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution via FFT (real inputs)."""
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """a ⋆ a."""
    return _convolution_fft(a, a)


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection onto {x ≥ 0, Σx = s}.
    Implements the O(n) algorithm of Wang & Carreira‑Perpiñán (2013).
    """
    if s < 0:
        raise ValueError("Simplex size must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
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


def _softmax_weights(b: np.ndarray, alpha: float) -> np.ndarray:
    """Soft‑max w ∝ exp(alpha·(b‑max(b))) – numerically safe."""
    b_max = b.max()
    shifted = b - b_max          # ≤ 0
    exp_vals = np.exp(alpha * shifted)
    total = exp_vals.sum()
    if total == 0.0:
        return np.full_like(b, 1.0 / b.size)
    return exp_vals / total


def _gradient_softmax(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of   Σ_k w_k (a⋆a)_k   w.r.t. a.
    Returned gradient = 2·conv(a, rev(w)).
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)   # length = n + n - 1 = 2n‑1
    # only the first n entries of the convolution are needed
    return 2.0 * conv_full[:a.size]


def _gradient_hardmax(a: np.ndarray, peak_idx: int) -> np.ndarray:
    """
    Sub‑gradient of max_k (a⋆a)_k at the current peak.
    grad[i] = 2·a_{peak‑i} when both indices are in range, else 0.
    """
    n = a.size
    grad = np.zeros_like(a)
    i_start = max(0, peak_idx - (n - 1))
    i_end = min(peak_idx, n - 1)
    if i_start <= i_end:
        i = np.arange(i_start, i_end + 1)
        grad[i] = 2.0 * a[peak_idx - i]
    return grad


# ----------------------------------------------------------------------
# Optimisers
# ----------------------------------------------------------------------


def _optimize_softmax(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """
    Adam‑style projected gradient descent on a soft‑max surrogate of the peak.
    The temperature α is increased slowly up to α_max = 2000.
    """
    n = a.size
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    m = np.zeros_like(a)
    v = np.zeros_like(a)

    lr0 = 0.6                # base learning rate
    alpha = 2.0              # initial soft‑max sharpness
    alpha_max = 2000.0

    best_score = np.max(_self_convolution(a))
    best_a = a.copy()
    it = 0
    stagnant = 0

    while time.time() < deadline:
        # current surrogate
        b = _self_convolution(a)
        max_b = b.max()
        if max_b < best_score:
            best_score = max_b
            best_a = a.copy()
            print(f"[softmax improve] it {it:6d} | max={max_b:.6f} | α={alpha:.1f}")
            stagnant = 0
        else:
            stagnant += 1

        # weights and gradient
        w = _softmax_weights(b, alpha)
        grad = _gradient_softmax(a, w)

        # Adam update
        it += 1
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)
        step = lr0 * m_hat / (np.sqrt(v_hat) + eps)

        a_new = a - step
        a_new = np.maximum(a_new, 0.0)
        a_new = _project_simplex(a_new, S)

        # jitter after a while without improvement
        if stagnant > 250:
            sigma = 0.006 * S / n
            jitter = np.random.normal(scale=sigma, size=n)
            a_new = np.maximum(a_new + jitter, 0.0)
            a_new = _project_simplex(a_new, S)
            stagnant = 0
            print(f"[softmax jitter] it {it}")

        a = a_new
        alpha = min(alpha * 1.004, alpha_max)

        # early stop if step becomes tiny
        if lr0 * np.mean(np.abs(step)) < 1e-9:
            break

    return best_score, best_a


def _optimize_hardmax(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """
    Projected sub‑gradient descent using the true max entry.
    Simple O(n) gradient, diminishing step size.
    """
    n = a.size
    best_a = a.copy()
    best_score = np.max(_self_convolution(a))
    it = 0
    stagnant = 0

    while time.time() < deadline:
        b = _self_convolution(a)
        max_b = b.max()
        if max_b < best_score:
            best_score = max_b
            best_a = a.copy()
            print(f"[hardmax improve] it {it:6d} | max={max_b:.6f}")
            stagnant = 0
        else:
            stagnant += 1

        p = int(np.argmax(b))
        grad = _gradient_hardmax(a, p)

        lr = 0.7 / np.sqrt(it + 1.0)
        a_new = a - lr * grad
        a_new = np.maximum(a_new, 0.0)
        a_new = _project_simplex(a_new, S)

        a = a_new
        it += 1

        if stagnant > 200:
            sigma = 0.008 * S / n
            jitter = np.random.normal(scale=sigma, size=n)
            a = np.maximum(a + jitter, 0.0)
            a = _project_simplex(a, S)
            stagnant = 0
            print(f"[hardmax jitter] it {it}")

        if lr * np.mean(np.abs(grad)) < 1e-9:
            break

    return best_score, best_a


# ----------------------------------------------------------------------
# Linear‑programming kick‑step
# ----------------------------------------------------------------------


def _lp_kick(a: np.ndarray, S: float) -> np.ndarray | None:
    """
    Solve:
        maximise Σ b_j
        s.t.   b ≥ 0,
               (a ⋆ b)_k ≤ M   for all k,
    where M = max_k (a⋆a)_k.
    Returns a scaled vector g (Σg = S) if the LP succeeds,
    otherwise None.
    """
    n = a.size
    if n > 3000:          # keep the LP tractable
        return None

    M = np.max(_self_convolution(a))

    # Build the Toeplitz matrix that implements the convolution a⋆b.
    c = np.concatenate([a, np.zeros(n - 1)])
    r = np.concatenate([a[:1], np.zeros(n - 1)])
    A = toeplitz(c, r)                # shape (2n‑1, n), dense but modest for n≤3000

    # Upper‑bound constraints A @ b ≤ M
    b_ub = np.full(2 * n - 1, M, dtype=float)

    # Objective: maximise Σ b → minimise –Σ b
    c_obj = -np.ones(n, dtype=float)

    res = linprog(c=c_obj, A_ub=A, b_ub=b_ub,
                  bounds=[(0, None)] * n,
                  method='highs',
                  options={'presolve': True, 'time_limit': 30})

    if not res.success:
        return None

    b = res.x
    sum_b = b.sum()
    if sum_b <= 1e-12:
        return None
    scale = S / sum_b
    g = b * scale
    return g


# ----------------------------------------------------------------------
# Main routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 12345, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step‑function minimising `evaluate_sequence`.
    The routine runs for roughly ``budget_s`` seconds and returns the best
    sequence (as a plain Python list) found.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # safety margin

    # keep the best solution globally
    best_global_seq = None
    best_global_score = np.inf

    trial = 0
    lp_calls = 0
    max_lp_calls = 12    # limit LP usage (each call is expensive)

    # ------------------------------------------------------------------
    # Helper to generate a fresh feasible vector
    # ------------------------------------------------------------------
    def _initial_vector(n: int) -> np.ndarray:
        S = np.sqrt(2.0 * n)
        # choose a random recipe
        r = np.random.rand()
        if r < 0.25:
            # Dirichlet (uniform on simplex)
            a = np.random.dirichlet(np.ones(n)) * S
        elif r < 0.5:
            # exponential decay, random rate
            rate = np.random.uniform(0.5, 3.0)
            a = np.exp(-rate * np.arange(n))
            a = a.astype(float)
            a = a * (S / a.sum())
        elif r < 0.75 and 'height_sequence_1' in globals():
            # perturb the current best known construction
            base = np.array(globals()['height_sequence_1'], dtype=float)
            if base.size >= n:
                a = base[:n].copy()
            else:
                a = np.concatenate([base, np.zeros(n - base.size)])
            # small multiplicative noise
            sigma = 0.03
            a = a * np.exp(np.random.normal(scale=sigma, size=n))
        else:
            # plain exponential (scale 1)
            a = np.random.exponential(scale=1.0, size=n)
        a = a * (S / a.sum())
        return a

    # ------------------------------------------------------------------
    # Main search loop
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # ----- problem size ------------------------------------------------
        n = np.random.randint(2000, 8001)        # 2 k – 8 k elements
        S = np.sqrt(2.0 * n)

        a = _initial_vector(n)

        # ----- allocate a time slice for this trial -----------------------
        trial_deadline = min(deadline, time.time() + 7.0)

        # ----- run a soft‑max optimisation (most runs) -------------------
        if np.random.rand() < 0.6:
            score, a_opt = _optimize_softmax(a, S, trial_deadline)
        else:
            score, a_opt = _optimize_hardmax(a, S, trial_deadline)

        # ----- occasional LP kick‑step ------------------------------------
        if lp_calls < max_lp_calls and score < 1.6 and n <= 3000:
            g = _lp_kick(a_opt, S)
            lp_calls += 1
            if g is not None:
                # blend a_opt and g (mixing factor 0.4)
                mix = 0.4
                a_mix = (1.0 - mix) * a_opt + mix * g
                a_mix = _project_simplex(a_mix, S)
                # short polish with hard‑max
                polish_deadline = min(deadline, time.time() + 2.0)
                score_mix, a_mix_opt = _optimize_hardmax(a_mix, S, polish_deadline)
                if score_mix < score:
                    score, a_opt = score_mix, a_mix_opt
                    print(f"[lp‑mix improve] trial {trial} n={n} score={score:.6f}")

        # ----- record global improvement -----------------------------------
        if score < best_global_score:
            best_global_score = score
            best_global_seq = a_opt.copy()
            print(f"[global improve] trial {trial} n={n} score={best_global_score:.6f}")

        trial += 1

    # ------------------------------------------------------------------
    # Final polishing of the best candidate found
    # ------------------------------------------------------------------
    if best_global_seq is not None:
        n = best_global_seq.size
        S = np.sqrt(2.0 * n)

        # A last hard‑max run (≈4 s)
        final_deadline = min(deadline, time.time() + 4.0)
        score, polished = _optimize_hardmax(best_global_seq, S, final_deadline)
        if score < best_global_score:
            best_global_score = score
            best_global_seq = polished.copy()
            print(f"[final hardmax] improve to {best_global_score:.6f}")

        # One optional LP refinement (cheap if n ≤ 3000)
        if n <= 3000:
            g = _lp_kick(best_global_seq, S)
            if g is not None:
                candidate = (best_global_seq + g) / 2.0
                candidate = _project_simplex(candidate, S)
                score = np.max(_self_convolution(candidate))
                if score < best_global_score:
                    best_global_score = score
                    best_global_seq = candidate.copy()
                    print(f"[final lp] improve to {best_global_score:.6f}")

    # ------------------------------------------------------------------
    # Return the best sequence (plain Python list)
    # ------------------------------------------------------------------
    if best_global_seq is None:
        raise RuntimeError("No candidate sequence produced.")
    print(f"[final] best_score={best_global_score:.6f}, length={best_global_seq.size}")
    return best_global_seq.tolist()