"""
Optimise a non‑negative step‑function for the objective

    score = 2·n·max(conv(a, a)) / (sum(a)²)

The algorithm consists of four stages for each candidate length n:

1.  **Family sweep** – evaluate a large collection of analytically defined
    sequences (uniform, exponential, power‑law, V‑shape, Gaussian,
    piecewise‑constant, random Gamma etc.).  The best family member is kept.

2.  **Projected Adam descent** – minimise a smooth log‑sum‑exp surrogate
    of the maximal convolution using Adam with projection onto the simplex
    {x ≥ 0, Σx = √(2n)}.  The surrogate becomes tighter as a temperature β
    is annealed from 5 to 1500.

3.  **LP‑partner refinement** – given a current f, solve a linear programme

        maximise   Σ b_j
        subject to  (f * b)_k ≤ M   (k = 0…2n‑2)
                    b_j ≥ 0

    where M = max(conv(f,f)).  The solution b is scaled to the required sum
    and mixed with f (t = 0.5).  A few such refinements often lower the peak
    of the autocorrelation further.

4.  **Hill‑climber** – tiny mass transfers between random positions while
    staying on the simplex; improvements are kept immediately.

All stages respect the overall time budget (default 1000 s) and work for
any length n.  The best sequence found is projected onto the simplex once
more, clipped to the evaluator’s limits and finally evaluated with the
provided ``evaluate_sequence`` routine.
"""

import math
import random
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Simplex projection (onto {x ≥ 0, sum(x) = s})
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x) = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]          # descending order
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast convolution (full linear convolution using FFT)
# ----------------------------------------------------------------------
def fft_convolve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution of real vectors using FFT (real‑valued)."""
    n = len(x)
    m = len(y)
    size = 1 << ((n + m - 1).bit_length())  # next power of two
    fx = np.fft.rfft(x, size)
    fy = np.fft.rfft(y, size)
    conv = np.fft.irfft(fx * fy, size)[: n + m - 1]
    return conv


def linear_convolution(a: np.ndarray) -> np.ndarray:
    """Full convolution a * a (real, length 2·n‑1)."""
    return fft_convolve(a, a)


# ----------------------------------------------------------------------
# Log‑sum‑exp surrogate gradient of max(conv(a,a))
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Gradient of (1/β)·log Σ_i exp(β·(a*a)_i)
    using a single FFT‑based convolution.
    """
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)

    max_c = conv.max()
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[conv.argmax()] = 1.0
    else:
        w = w_raw / w_sum

    rev = a[::-1]
    tmp = fft_convolve(rev, w)                 # length 2·n‑1
    grad = 2.0 * tmp[n - 1 : n - 1 + n]       # slice the central n entries
    return grad


# ----------------------------------------------------------------------
# Fast (scale‑invariant) evaluation used during the search
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return 2·n·max(a*a)/(sum(a)²) for a non‑negative vector."""
    n = seq.shape[0]
    if n == 0:
        return np.inf
    s = np.sum(seq)
    if s <= 0.0:
        return np.inf
    conv = linear_convolution(seq)
    return 2.0 * n * conv.max() / (s * s)


# ----------------------------------------------------------------------
# Families of analytically‑defined candidate sequences
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield (candidate_vector, label) tuples."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential decay / rise
    r_vals = np.concatenate(
        [
            np.linspace(0.4, 0.9, 12, endpoint=False),
            np.linspace(0.9, 0.99, 12, endpoint=False),
            np.linspace(0.99, 0.9995, 6),
        ]
    )
    for r in r_vals:
        exp_dec = np.power(r, np.arange(n))
        exp_inc = exp_dec[::-1]
        yield exp_dec, f"exp_dec r={r:.4f}"
        yield exp_inc, f"exp_inc r={r:.4f}"

    # 3. Power‑law decay / rise
    for p in np.linspace(0.5, 3.0, 12):
        pow_dec = 1.0 / np.power(np.arange(1, n + 1), p)
        pow_inc = pow_dec[::-1]
        yield pow_dec, f"pow_dec p={p:.2f}"
        yield pow_inc, f"pow_inc p={p:.2f}"

    # 4. V‑shapes a_i = 1/(1+β·i)^p
    betas = np.logspace(-3, 0.5, 12)
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * np.arange(n), p)
            yield cand, f"Vleft p={p} β={beta:.4f}"

    # 5. Gaussian blobs
    for sigma_frac in (0.08, 0.12, 0.18):
        sigma = sigma_frac * n
        x = np.arange(n)
        gauss = np.exp(-0.5 * ((x - n / 2) / sigma) ** 2)
        yield gauss, f"gauss σ={sigma_frac:.2f}"

    # 6. Piecewise constant (large block at the front)
    outer_fracs = [0.02, 0.05, 0.10, 0.18]
    outer_masses = [0.5, 0.7, 0.9]
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - outer_sz
        for mass in outer_masses:
            outer_val = mass * target_sum / outer_sz
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            yield cand, f"piecewise outer={outer_sz} mass={mass:.2f}"

    # 7. Random draws
    for i in range(10):
        yield np.random.rand(n), f"rand{i}"
    for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
        yield np.random.gamma(alpha, size=n), f"gamma α={alpha}"

    # 8. Global previous best (if same length)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if len(prev) == n:
            yield prev, "prev_best"


def search_families(n: int, target_sum: float, deadline: float) -> Tuple[np.ndarray, float]:
    """Pick the best family member (fast score) for the given length."""
    best_seq = None
    best_val = np.inf
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= deadline - 3.0:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        val = fast_score(cand)
        if val < best_val:
            best_val = val
            best_seq = cand.copy()
            print(f"[family {label}] new best fast = {val:.6f}")
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)
        best_val = fast_score(best_seq)
    return best_seq, best_val


# ----------------------------------------------------------------------
# Resampling helper (to reuse a previous sequence at a different length)
# ----------------------------------------------------------------------
def resample_sequence(seq: np.ndarray, new_n: int) -> np.ndarray:
    """Linear interpolation of `seq` to a new length `new_n`."""
    old_n = len(seq)
    if old_n == new_n:
        return seq.copy()
    x_old = np.linspace(0.0, 1.0, old_n)
    x_new = np.linspace(0.0, 1.0, new_n)
    return np.interp(x_new, x_old, seq)


# ----------------------------------------------------------------------
# Adam optimiser on the log‑sum‑exp surrogate (projected onto simplex)
# ----------------------------------------------------------------------
def adam_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 12000,
    alpha0: float = 0.8,
    b1: float = 0.9,
    b2: float = 0.999,
    beta_start: float = 5.0,
    beta_end: float = 1500.0,
) -> Tuple[np.ndarray, float]:
    """Projected Adam descent on the smooth surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    m = np.zeros_like(seq)
    v = np.zeros_like(seq)

    best_seq = seq.copy()
    conv = linear_convolution(seq)
    best_max = conv.max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        # anneal β
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        # gradient of surrogate
        grad = surrogate_gradient(seq, beta, conv)

        # Adam update (note the minus sign because we minimise)
        m = b1 * m + (1.0 - b1) * grad
        v = b2 * v + (1.0 - b2) * (grad * grad)

        m_hat = m / (1.0 - b1 ** it)
        v_hat = v / (1.0 - b2 ** it)

        step = alpha0 / math.sqrt(it)
        seq = seq - step * m_hat / (np.sqrt(v_hat) + 1e-8)

        # keep on the simplex (automatically enforces non‑negativity)
        seq = simplex_projection(seq, target_sum)

        # occasional jitter if stuck
        if it % 800 == 0:
            eps = 1e-4 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Linear‑programming partner (maximise sum(b) s.t. f*b ≤ M)
# ----------------------------------------------------------------------
def build_convolution_matrix(f: np.ndarray) -> np.ndarray:
    """Dense matrix A with A[k, j] = f[k‑j] (zero if index out of range)."""
    n = len(f)
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j : j + n, j] = f
    return A


def solve_lp_partner(f: np.ndarray, M: float, target_sum: float) -> np.ndarray:
    """
    Solve  max Σ b_j   s.t. (f * b)_k ≤ M  (∀k), b ≥ 0.
    The returned vector is already scaled to have Σ = target_sum.
    """
    n = f.shape[0]
    A = build_convolution_matrix(f)                # (2n‑1) × n
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)

    # maximise Σ b   → minimise -Σ b
    c = -np.ones(n, dtype=np.float64)

    res = linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=[(0, None)] * n,
        method="highs",
        options={"presolve": True},
    )
    if not res.success:
        return None

    b = res.x
    sum_b = b.sum()
    if sum_b == 0.0:
        return None
    # scale to the required total mass
    return b * (target_sum / sum_b)


def lp_refine(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 5,
    mix: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Iteratively improve `seq` using the LP‑partner construction."""
    f = seq.copy()
    for it in range(max_iters):
        if time.time() >= deadline:
            break
        conv = linear_convolution(f)
        M = conv.max()
        g = solve_lp_partner(f, M, target_sum)
        if g is None:
            break
        # convex combination – the mix parameter can be annealed if desired
        f = (1.0 - mix) * f + mix * g
        f = simplex_projection(f, target_sum)
    return f, linear_convolution(f).max()


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill climbing, staying on the simplex."""
    n = len(seq)
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best = cand
            print(f"[HC] improved max = {best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    # ------------------------------------------------------------------
    # Decide which lengths to explore
    # ------------------------------------------------------------------
    n_candidates = []
    prev_seq = globals().get("height_sequence_1")
    if prev_seq is not None:
        n_prev = len(prev_seq)
        n_candidates.append(n_prev)

    # a ladder of modestly increasing lengths – larger n often yields lower scores
    for n in [1500, 1800, 2000, 2300, 2600, 3000, 3400]:
        if n not in n_candidates:
            n_candidates.append(n)

    global_best_seq = None
    global_best_score = np.inf
    global_best_n = None

    # ------------------------------------------------------------------
    # Optimisation loop over chosen lengths
    # ------------------------------------------------------------------
    for n in n_candidates:
        if time.time() >= deadline - 4.0:
            break
        print(f"\n=== Optimising length n = {n} ===")
        target_sum = math.sqrt(2.0 * n)

        # --------------------------------------------------------------
        # Stage 1 – families
        # --------------------------------------------------------------
        seq, score = search_families(n, target_sum, deadline)

        # If a previous global best exists, try to resize it and use as a warm start
        if prev_seq is not None:
            candidate = simplex_projection(resample_sequence(np.asarray(prev_seq, float), n), target_sum)
            cand_score = fast_score(candidate)
            if cand_score < score:
                seq, score = candidate, cand_score
                print(f"[warm‑start] imported previous best, fast score = {cand_score:.6f}")

        # --------------------------------------------------------------
        # Stage 2 – Adam descent
        # --------------------------------------------------------------
        seq_adam, _ = adam_descent(seq, target_sum, deadline)
        score_adam = fast_score(seq_adam)
        if score_adam < score:
            seq, score = seq_adam, score_adam
            print(f"[Adam] new best fast = {score_adam:.6f}")

        # --------------------------------------------------------------
        # Stage 3 – LP partner refinement (few iterations)
        # --------------------------------------------------------------
        seq_lp, _ = lp_refine(seq, target_sum, deadline, max_iters=4, mix=0.5)
        score_lp = fast_score(seq_lp)
        if score_lp < score:
            seq, score = seq_lp, score_lp
            print(f"[LP] new best fast = {score_lp:.6f}")

        # --------------------------------------------------------------
        # Stage 4 – cheap hill climbing
        # --------------------------------------------------------------
        seq_hc = hill_climb(seq, target_sum, deadline)
        score_hc = fast_score(seq_hc)
        if score_hc < score:
            seq, score = seq_hc, score_hc
            print(f"[HC] new best fast = {score_hc:.6f}")

        # --------------------------------------------------------------
        # Record global optimum
        # --------------------------------------------------------------
        if score < global_best_score:
            global_best_score = score
            global_best_seq = seq.copy()
            global_best_n = n
            print(f"[GLOBAL] new overall best for n={n}: fast = {score:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection and true evaluation
    # ------------------------------------------------------------------
    if global_best_seq is not None:
        target_sum = math.sqrt(2.0 * global_best_n)
        global_best_seq = simplex_projection(global_best_seq, target_sum)
        global_best_seq = np.clip(global_best_seq, 0.0, 1000.0)

        try:
            true_score = evaluate_sequence(global_best_seq.tolist())
        except Exception as exc:          # pragma: no cover
            true_score = None
            print("Error during final evaluation:", exc)

        print(
            f"\nSearch finished – best fast = {global_best_score:.6f} – "
            f"true evaluate_sequence = {true_score} – length = {global_best_n}"
        )
        return global_best_seq.tolist()

    # If everything failed, return a safe fallback (uniform sequence of length 1)
    print("No feasible sequence found – returning fallback.")
    return [1.0]