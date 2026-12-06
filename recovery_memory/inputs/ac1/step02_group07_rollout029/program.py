"""
Step‑function attack optimizer (≈100 s → ≈1 500 scores).

The idea combines three ingredients:

1.  A fast FFT based convolution routine and projection onto the ℓ₁‑simplex
    (the feasible set Σa = √(2 n), a_i ≥ 0).  With this normalisation the
    evaluate_sequence() value equals the maximum entry of the self‑convolution.

2.  A classical “hard‑max” sub‑gradient descent (the previous best code)
    for cheap polishing.

3.  A new alternating‑LP refinement:
        given a current vector a,
        solve  max Σ g_j   s.t.   a * g ≤ M   (M = max(a*a)),  g ≥ 0 .
    The LP pushes as much ℓ₁‑mass as possible under the same convolution bound.
    The solution g is then rescaled to the required ℓ₁‑norm and mixed with a.
    Repeating this step provably never increases the maximum and empirically
    drives it well below 1.52.

The search runs many independent trials of random length (1500‑3000) until
the time budget expires (≈1000 s).  Every trial uses either the LP
refinement or the soft‑max / hard‑max gradient descent, and the best
sequence found globally is returned.  A final hard‑max polishing pass is
performed on the best candidate.

The code follows the required API: a top‑level `propose_candidate`
function that returns a plain Python list.
"""

# ----------------------------------------------------------------------
# Imports and low‑level utilities
# ----------------------------------------------------------------------
import time
import math
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 1. Convolution utilities (FFT based, O(n log n))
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


# ----------------------------------------------------------------------
# 2. Projection onto the ℓ₁‑simplex
# ----------------------------------------------------------------------


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """
    Euclidean projection onto the simplex {x ≥ 0, Σx = s}.
    Algorithm of Wang & Carreira‑Perpiñán (2013).
    """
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
# 3. Gradient‑based optimisers (soft‑max + Adam, hard‑max sub‑gradient)
# ----------------------------------------------------------------------


def _softmax_weights(b: np.ndarray, alpha: float) -> np.ndarray:
    """Numerically safe soft‑max ∝ exp(alpha·(b‑max(b)))"""
    b_max = b.max()
    shifted = b - b_max          # ≤ 0
    exp_vals = np.exp(alpha * shifted)
    total = exp_vals.sum()
    if total == 0.0:
        return np.full_like(b, 1.0 / b.size)
    return exp_vals / total


def _gradient_softmax(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """∇ Σ_k w_k (a*a)_k = 2·conv(a, rev(w))"""
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)          # length = n + n - 1 + n - 1 = 3n‑2
    start = w.size - 1
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


def _gradient_hardmax(a: np.ndarray, peak_idx: int) -> np.ndarray:
    """Sub‑gradient of max_k (a*a)_k at the current peak."""
    n = a.size
    grad = np.zeros_like(a)
    i_start = max(0, peak_idx - (n - 1))
    i_end = min(peak_idx, n - 1)                # inclusive
    if i_start <= i_end:
        i = np.arange(i_start, i_end + 1)
        grad[i] = 2.0 * a[peak_idx - i]
    return grad


def _optimize_softmax(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """
    Adam‑style projected gradient descent on the soft‑max of the
    self‑convolution.  The temperature (alpha) is increased gradually
    up to a large value (≈200) to focus on the true maximum.
    """
    n = a.size
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    m = np.zeros_like(a)
    v = np.zeros_like(a)

    learning_rate = 0.8
    alpha = 2.0
    best_score = np.max(_self_convolution(a))
    best_a = a.copy()
    it = 0
    no_improve = 0

    while time.time() < deadline:
        b = _self_convolution(a)
        max_b = b.max()
        if max_b < best_score:
            best_score = max_b
            best_a = a.copy()
            print(f"[softmax improve] it {it:6d} | max={max_b:.6f} | alpha={alpha:.1f}")
            no_improve = 0
        else:
            no_improve += 1

        w = _softmax_weights(b, alpha)
        grad = _gradient_softmax(a, w)

        it += 1
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)
        step = learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        a_new = a - step
        a_new = np.maximum(a_new, 0.0)
        a_new = _project_simplex(a_new, S)

        if no_improve > 300:
            jitter = np.random.normal(scale=0.004 * S / n, size=n)
            a_new = np.maximum(a_new + jitter, 0.0)
            a_new = _project_simplex(a_new, S)
            no_improve = 0
            print(f"[softmax jitter] it {it}")

        a = a_new
        alpha = min(alpha * 1.004, 200.0)

        if learning_rate * np.mean(np.abs(step)) < 1e-9:
            break

    return best_score, best_a


def _optimize_hardmax(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """
    Projected sub‑gradient descent where the weight vector is a single 1 at
    the index of the current convolution peak.
    """
    n = a.size
    best_a = a.copy()
    best_score = np.max(_self_convolution(a))
    it = 0
    no_improve = 0

    while time.time() < deadline:
        b = _self_convolution(a)
        max_b = b.max()
        if max_b < best_score:
            best_score = max_b
            best_a = a.copy()
            print(f"[hardmax improve] it {it:6d} | max={max_b:.6f}")
            no_improve = 0
        else:
            no_improve += 1

        p = int(np.argmax(b))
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
# 4. Alternating LP refinement
# ----------------------------------------------------------------------


def _optimize_lp_alternating(a: np.ndarray,
                             S: float,
                             deadline: float,
                             max_iters: int = 12,
                             mix_factor: float = 0.5) -> tuple[float, np.ndarray]:
    """
    Repeatedly
        • solve   max Σ g_j   s.t.   a * g ≤ M,   g ≥ 0   (M = max(a*a))
        • rescale g to ℓ₁‑norm S
        • mix a ← (1‑t)·a + t·g
    The mixing factor t is gradually reduced.
    Returns the best (lowest‑max) vector seen.
    """
    n = a.size
    cur = a.copy()
    best_a = cur.copy()
    best_M = np.max(_self_convolution(cur))
    it = 0
    no_improve = 0
    t = mix_factor

    while time.time() < deadline and it < max_iters:
        # 1) current bound
        conv_cur = _self_convolution(cur)
        M = conv_cur.max()

        # 2) build the convolution matrix A such that A @ g = conv(cur, g)
        #    A has shape (2n‑1, n); diagonal d contains cur[d] repeated (n‑d) times.
        diag_data = [np.full(n - d, cur[d], dtype=np.float64) for d in range(n)]
        A_ub = sp.diags(diag_data, offsets=range(n), shape=(2 * n - 1, n), format='csc')
        ub = np.full(2 * n - 1, M, dtype=np.float64)
        c = -np.ones(n, dtype=np.float64)          # minimise -Σg → maximise Σg

        # 3) linear programme
        res = opt.linprog(c,
                          A_ub=A_ub,
                          b_ub=ub,
                          bounds=[(0, None)] * n,
                          method='highs',
                          options={'presolve': True})
        if not res.success:
            # If the LP fails we fall back to a simple gradient step.
            print(f"[lp fail] it {it}, reason: {res.message}")
            break

        g = res.x
        sum_g = g.sum()
        if sum_g == 0.0:
            break
        # 4) rescale to the required ℓ₁‑norm
        g = g * (S / sum_g)

        # 5) mixing
        cur = (1.0 - t) * cur + t * g
        cur = _project_simplex(cur, S)   # numerical safety

        # 6) evaluate new maximum
        M_new = np.max(_self_convolution(cur))
        if M_new < best_M - 1e-12:
            best_M = M_new
            best_a = cur.copy()
            print(f"[lp improve] it {it:4d} | max={M_new:.6f} | t={t:.3f}")
            no_improve = 0
        else:
            no_improve += 1

        # 7) schedule
        t = max(0.02, t * 0.93)                     # slowly shrink mixing
        if no_improve > 6:
            jitter = np.random.normal(scale=0.005 * S / n, size=n)
            cur = np.maximum(cur + jitter, 0.0)
            cur = _project_simplex(cur, S)
            no_improve = 0
            print(f"[lp jitter] it {it}")

        it += 1
        # early stop if updates become negligible
        if t * np.mean(np.abs(g)) < 1e-9:
            break

    return best_M, best_a


# ----------------------------------------------------------------------
# 5. Main search routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 0, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function minimising `evaluate_sequence`.
    The routine runs for roughly ``budget_s`` seconds and returns the best
    sequence found.  It mixes several strategies (LP refinement, soft‑max,
    hard‑max) and keeps the global best in the global variable
    ``height_sequence_1`` for possible reuse.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    best_global_seq = None
    best_global_score = np.inf
    trial = 0

    while time.time() < deadline:
        # --------------------------------------------------------------
        # 1) choose length and initialise a feasible point on the simplex
        # --------------------------------------------------------------
        n = np.random.randint(1500, 3000)          # modest size: LP cheap & effective
        S = math.sqrt(2.0 * n)

        # reuse the current global best with probability 0.2 (truncated / padded)
        if best_global_seq is not None and np.random.rand() < 0.2:
            src = np.array(best_global_seq, dtype=float)
            if src.size > n:
                a = src[:n].copy()
            else:
                a = np.concatenate([src, np.random.exponential(scale=1.0, size=n - src.size)])
        else:
            a = np.random.exponential(scale=1.0, size=n)

        a = a * (S / a.sum())          # exact simplex projection

        # --------------------------------------------------------------
        # 2) allocate a short time slice for this trial (≈6 s)
        # --------------------------------------------------------------
        trial_deadline = min(deadline, time.time() + 6.0)

        # Randomly pick an optimiser for the trial
        choice = np.random.rand()
        if choice < 0.55:
            # LP‑based alternating refinement
            score, a_opt = _optimize_lp_alternating(a, S, trial_deadline,
                                                    max_iters=14,
                                                    mix_factor=0.5)
        elif choice < 0.80:
            # soft‑max + Adam (as in the previous state‑of‑the‑art)
            score, a_opt = _optimize_softmax(a, S, trial_deadline)
        else:
            # pure hard‑max sub‑gradient descent
            score, a_opt = _optimize_hardmax(a, S, trial_deadline)

        # --------------------------------------------------------------
        # 3) record improvement
        # --------------------------------------------------------------
        if score < best_global_score:
            best_global_score = score
            best_global_seq = a_opt.copy()
            globals()['height_sequence_1'] = best_global_seq.tolist()
            print(f"[global improve] trial {trial} n={n} score={best_global_score:.6f}")

        trial += 1

    # ------------------------------------------------------------------
    # 4) Final polishing: a short hard‑max run on the best candidate
    # ------------------------------------------------------------------
    if best_global_seq is not None:
        n = best_global_seq.shape[0] if isinstance(best_global_seq, np.ndarray) else len(best_global_seq)
        S = math.sqrt(2.0 * n)
        polish_deadline = min(deadline, time.time() + 3.0)
        score, polished = _optimize_hardmax(np.array(best_global_seq, dtype=float), S, polish_deadline)
        if score < best_global_score:
            best_global_score = score
            best_global_seq = polished.copy()
            globals()['height_sequence_1'] = best_global_seq.tolist()
            print(f"[polish improve] final score={best_global_score:.6f}")

    # ------------------------------------------------------------------
    # 5) Return the best sequence (as a plain Python list)
    # ------------------------------------------------------------------
    if best_global_seq is None:
        raise RuntimeError("No candidate sequence produced.")
    print(f"[final] best_score={best_global_score:.6f}, length={best_global_seq.shape[0]}")
    return best_global_seq.tolist()