"""
Improved step‑function optimizer.

The algorithm mixes three complementary ideas:

1️⃣  Random start on the ℓ₁‑simplex (∑a = √(2 n)).
2️⃣  A short linear‑programming “exchange’’ phase (the LP described
    in the statement).  For the current vector f we maximise
    ‖g‖₁ subject to  f ∗ g ≤ max(f ∗ f)  and g ≥ 0.
    The solution g is scaled to the required ℓ₁‑norm and mixed with f.
3️⃣  A final projected Adam/soft‑max descent followed by a
    hard‑max sub‑gradient polish.

Many independent trials with different lengths are performed until the
budget expires; the best sequence seen globally is returned.
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# Low‑level linear‑algebra utilities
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
    """Return a ∗ a (linear convolution)."""
    return _convolution_fft(a, a)


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection onto {x ≥ 0, Σx = s} (Wang‑Carreira‑Perpiñán)."""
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


def _softmax_weights(b: np.ndarray, alpha: float) -> np.ndarray:
    """Soft‑max weights ∝ exp(alpha·(b‑max(b))).  Numerically safe."""
    b_max = b.max()
    shifted = b - b_max        # ≤ 0
    exp_vals = np.exp(alpha * shifted)
    total = exp_vals.sum()
    if total == 0.0:
        return np.full_like(b, 1.0 / b.size)
    return exp_vals / total


def _gradient_softmax(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gradient of  Σ_k w_k (a∗a)_k  w.r.t. a  = 2·conv(a, rev(w))."""
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)            # length = n + (2n‑1) -1 = 3n‑2
    start = w.size - 1
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


def _gradient_hardmax(a: np.ndarray, peak_idx: int) -> np.ndarray:
    """Sub‑gradient of max_k (a∗a)_k at the current peak."""
    n = a.size
    grad = np.zeros_like(a)
    i_start = max(0, peak_idx - (n - 1))
    i_end = min(peak_idx, n - 1)                # inclusive
    if i_start <= i_end:
        i = np.arange(i_start, i_end + 1)
        grad[i] = 2.0 * a[peak_idx - i]
    return grad


# ----------------------------------------------------------------------
# Optimisers (soft‑max + Adam, hard‑max sub‑gradient)
# ----------------------------------------------------------------------


def _optimize_softmax(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """
    Adam‑style projected gradient descent on the soft‑max of the
    self‑convolution.  α (soft‑max sharpness) is increased gradually.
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
    Projected sub‑gradient descent where the weight vector is a single
    1 at the current convolution peak.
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
# Linear‑programming exchange phase
# ----------------------------------------------------------------------


def _solve_lp_for_g(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   max Σ g_j   s.t.   f * g ≤ M,   g ≥ 0.
    Returns the un‑scaled optimal g, or None if the solver fails.
    """
    n = f.size
    # Build sparse convolution matrix A where A[i, j] = f[i‑j] (0 if out of range)
    diagonals = [np.full(n - d, f[d], dtype=np.float64) for d in range(n)]
    offsets = np.arange(n)
    A = sp.diags(diagonals, offsets, shape=(2 * n - 1, n), format='csc')
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)          # minimise –Σ g  →  maximise Σ g
    bounds = [(0, None)] * n

    # HiGHS interior‑point method (fast for moderate problems)
    res = opt.linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})

    if not res.success:
        return None
    g = res.x
    g[g < 0] = 0.0
    return g


def _lp_exchange_phase(a: np.ndarray, S: float,
                       max_iter: int = 5, t0: float = 0.5) -> tuple[float, np.ndarray]:
    """
    Perform a few LP‑based exchange steps.
    Returns (best_max, best_vector).
    """
    n = a.size
    best_a = a.copy()
    best_score = np.max(_self_convolution(a))
    t = t0

    for it in range(max_iter):
        M = np.max(_self_convolution(a))
        g0 = _solve_lp_for_g(a, M)
        if g0 is None:
            break
        sum_g0 = g0.sum()
        if sum_g0 < 1e-12:
            break
        # Scale to the required ℓ₁‑norm
        g = g0 * (S / sum_g0)
        # Blend a little towards the LP solution
        a = (1.0 - t) * a + t * g
        a = np.maximum(a, 0.0)
        a = _project_simplex(a, S)

        cur_max = np.max(_self_convolution(a))
        if cur_max < best_score:
            best_score = cur_max
            best_a = a.copy()
            print(f"[LP improve] it {it} | max={cur_max:.6f} | t={t:.3f}")

        t = max(t * 0.8, 0.05)   # shrink the mixing factor

    return best_score, best_a


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises
    `evaluate_sequence`.  The routine runs for roughly ``budget_s``
    seconds, performing many independent trials that combine a
    linear‑programming exchange phase with Adam‑style soft‑max
    descent and a hard‑max polish.  The best sequence found is
    returned as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    best_global_seq = None
    best_global_score = np.inf
    trial = 0

    # Lengths that have historically given good trade‑offs.
    length_choices = list(range(1800, 4800, 300))

    while time.time() < deadline:
        # --------------------------------------------------------------
        # 1) pick a problem size and initialise a feasible vector
        # --------------------------------------------------------------
        n = int(np.random.choice(length_choices))
        S = np.sqrt(2.0 * n)

        if 'height_sequence_1' in globals() and np.random.rand() < 0.30:
            seed_vec = np.array(globals()['height_sequence_1'], dtype=float)
            if seed_vec.size > n:
                a = seed_vec[:n].copy()
            else:
                a = np.concatenate([seed_vec, np.zeros(n - seed_vec.size)])
        else:
            a = np.random.exponential(scale=1.0, size=n)

        a = a * (S / a.sum())
        a = _project_simplex(a, S)

        # --------------------------------------------------------------
        # 2) allocate a time slice for this trial (~7 s)
        # --------------------------------------------------------------
        trial_deadline = min(deadline, time.time() + 7.0)

        # ------------------- LP exchange ------------------------------
        if time.time() < trial_deadline - 2.0:
            lp_score, a_lp = _lp_exchange_phase(a, S, max_iter=6, t0=0.6)
            if lp_score < best_global_score:
                best_global_score = lp_score
                best_global_seq = a_lp.copy()
                print(f"[global LP improve] trial {trial} n={n} score={lp_score:.6f}")
            a = a_lp

        # ------------------- soft‑max Adam -----------------------------
        soft_deadline = min(trial_deadline, time.time() + 2.0)
        score_soft, a_soft = _optimize_softmax(a, S, soft_deadline)
        if score_soft < best_global_score:
            best_global_score = score_soft
            best_global_seq = a_soft.copy()
            print(f"[global soft improve] trial {trial} n={n} score={score_soft:.6f}")

        # ------------------- hard‑max polish ---------------------------
        hard_deadline = min(trial_deadline, time.time() + 1.5)
        score_hard, a_hard = _optimize_hardmax(a_soft, S, hard_deadline)
        if score_hard < best_global_score:
            best_global_score = score_hard
            best_global_seq = a_hard.copy()
            print(f"[global hard improve] trial {trial} n={n} score={score_hard:.6f}")

        trial += 1

    # ------------------------------------------------------------------
    # 4) final polishing on the best candidate found so far
    # ------------------------------------------------------------------
    if best_global_seq is not None:
        n_best = best_global_seq.size
        S_best = np.sqrt(2.0 * n_best)

        # a final, slightly longer LP exchange
        lp_score, a_lp = _lp_exchange_phase(best_global_seq, S_best,
                                            max_iter=8, t0=0.7)
        if lp_score < best_global_score:
            best_global_score = lp_score
            best_global_seq = a_lp.copy()
            print(f"[final LP polish] score={lp_score:.6f}")

        # finish with a hard‑max sub‑gradient run
        final_deadline = min(deadline, time.time() + 3.0)
        hard_score, a_final = _optimize_hardmax(best_global_seq, S_best, final_deadline)
        if hard_score < best_global_score:
            best_global_score = hard_score
            best_global_seq = a_final.copy()
            print(f"[final hard polish] score={hard_score:.6f}")

    # ------------------------------------------------------------------
    # 5) return the best sequence (plain Python list)
    # ------------------------------------------------------------------
    if best_global_seq is None:
        raise RuntimeError("No candidate sequence produced.")
    print(f"[final] best_score={best_global_score:.6f}, length={best_global_seq.size}")

    # expose the result for possible later runs
    globals()['height_sequence_1'] = best_global_seq.tolist()
    return best_global_seq.tolist()