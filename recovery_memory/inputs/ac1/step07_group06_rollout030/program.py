"""
Propose a non‑negative step‑function sequence that minimises `evaluate_sequence`.

Algorithm
---------

1. **Initialisation** – start from the previously best known sequence
   (`height_sequence_1`) if available, otherwise from a random simplex‑point.
2. **LP‑mixing phase** – perform the classic alternating‑minimisation
   described in the statement:
        given f, let M = max(f * f).
        maximise Σ g_i  subject to g ≥ 0 and f * g ≤ M (component‑wise).
   The LP solution g is rescaled to the same ℓ¹‑norm as f and mixed:
        f ← (1‑t)·f + t·g   with a decreasing step size t.
   A few (≤ 12) iterations usually shrink M substantially.
3. **Refinement** – run the three local‑search phases from the previous
   state‑of‑the‑art code:
   * exponentiated‑gradient descent on the exact max‑convolution,
   * corrected simulated‑annealing mass‑transfer,
   * tiny hill‑climber.
4. Return the best vector found (as a list of floats).  All steps respect
   the overall time budget (default 1000 s).

The code uses only `numpy`, `scipy` and the standard library.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix


# ----------------------------------------------------------------------
# Convolution utilities
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using a real FFT (length 2·n‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())          # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution a * b using a real FFT (linear, not circular)."""
    n = a.shape[0] + b.shape[0] - 1
    m = 1 << (n - 1).bit_length()
    Fa = np.fft.rfft(a, n=m)
    Fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(Fa * Fb, n=m)
    return conv[:n]


# ----------------------------------------------------------------------
# Simplex projection (ℓ¹‑norm = target_sum)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, target_sum: float) -> np.ndarray:
    """Project `v` onto the simplex {x ≥ 0, Σx = target_sum}."""
    if target_sum < 0:
        raise ValueError("target_sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - target_sum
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
# Sub‑gradient of max‑convolution (used by exponentiated‑gradient)
# ----------------------------------------------------------------------
def max_conv_subgradient(a: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """Sub‑gradient of max(conv) w.r.t. `a` (conv = a * a)."""
    n = a.shape[0]
    max_val = conv.max()
    active = np.where(conv >= max_val - 1e-12)[0]
    g = np.zeros_like(a)
    for k in active:
        if k < n:
            # indices 0 … k correspond to a_{k-i}
            g[: k + 1] += 2.0 * a[k :: -1]
        else:
            start = k - (n - 1)
            length = 2 * n - 1 - k
            g[start:] += 2.0 * a[:length][::-1]
    return g


# ----------------------------------------------------------------------
# Exponentiated‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def exponentiated_gradient_descent(a: np.ndarray, target_sum: float,
                                  deadline: float) -> np.ndarray:
    """Mirror‑descent style optimisation on the simplex."""
    best_a = a.copy()
    best_max = linear_convolution(best_a).max()
    eta = 0.3
    itr = 0
    while time.time() < deadline:
        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = a.copy()
            print(f"[EG] iter {itr} new best max={best_max:.6f}")
        grad = max_conv_subgradient(a, conv)
        a_candidate = a * np.exp(-eta * grad)
        a_candidate = simplex_projection(a_candidate, target_sum)
        new_max = linear_convolution(a_candidate).max()
        if new_max < cur_max:
            a = a_candidate
            eta = min(eta * 1.05, 2.0)
        else:
            eta *= 0.5
            if eta < 1e-6:
                a = a + 1e-4 * np.random.randn(len(a))
                a = np.maximum(a, 0.0)
                a = a * (target_sum / a.sum())
                eta = 0.3
        itr += 1
    return best_a


# ----------------------------------------------------------------------
# Simulated‑annealing mass‑transfer (exact update of the convolution)
# ----------------------------------------------------------------------
def simulated_annealing_correct(start_seq: np.ndarray, target_sum: float,
                                deadline: float) -> np.ndarray:
    """Mass‑transfer SA that respects the true convolution update."""
    n = start_seq.shape[0]
    a = start_seq.copy()
    conv = linear_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[SA] new best max={best_max:.6f}")

        # donor proportional to current mass
        i = np.random.choice(n, p=a / target_sum)
        # distinct receiver
        j = random.randint(0, n - 2)
        if j >= i:
            j += 1
        if a[i] <= 0.0:
            continue

        eps = min(base_eps * (T / T0), a[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0.0:
            continue

        # Incremental convolution update (O(n))
        new_conv = conv.copy()
        new_conv[i:i + n] -= 2.0 * delta * a
        new_conv[j:j + n] += 2.0 * delta * a
        new_conv[2 * i] += delta * delta
        new_conv[2 * j] += delta * delta
        new_conv[i + j] -= 2.0 * delta * delta
        new_conv[new_conv < 0.0] = 0.0
        new_max = new_conv.max()

        accept = False
        if new_max < cur_max:
            accept = True
        else:
            prob = math.exp(-(new_max - cur_max) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            a[i] -= delta
            a[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float,
               deadline: float) -> np.ndarray:
    """Fine local optimisation by moving a tiny ε from one index to another."""
    n = seq.shape[0]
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
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Pre‑computed index/column pattern for the convolution matrix (used by LP)
# ----------------------------------------------------------------------
def conv_matrix_template(n: int):
    """Return (rows, cols, shape) describing the linear map g ↦ f * g."""
    rows = np.add.outer(np.arange(n), np.arange(n)).ravel()
    cols = np.repeat(np.arange(n), n)
    shape = (2 * n - 1, n)
    return rows, cols, shape


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # tiny safety margin

    # ------------------------------------------------------------------
    # Problem size – reuse a previously found sequence if present
    # ------------------------------------------------------------------
    prev = globals().get("height_sequence_1")
    if prev is not None:
        n = len(prev)
        f = np.asarray(prev, dtype=float)
        f = np.maximum(f, 0.0)
    else:
        n = 2000                     # a comfortable default
        f = np.random.rand(n)

    target_sum = 1.0                 # we normalise to unit ℓ¹‑norm
    f = f / f.sum() * target_sum

    conv_f = linear_convolution(f)
    M = conv_f.max()
    best_f = f.copy()
    best_M = M
    print(f"[Init] n={n}, max={M:.6f}, score={2 * n * M / target_sum ** 2:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – LP mixing (alternating minimisation)
    # ------------------------------------------------------------------
    rows, cols, shape = conv_matrix_template(n)

    lp_iter = 0
    while time.time() < deadline - 10.0 and lp_iter < 12:
        # Build the matrix A where (A @ g) = f * g
        data = np.tile(f, n)                 # each column gets the current f
        A = csr_matrix((data, (rows, cols)), shape=shape)

        # LP: maximise Σ g_i   ⇔   minimise -Σ g_i
        c = -np.ones(n)
        b_ub = np.full(2 * n - 1, M)         # f * g ≤ M component‑wise

        # linprog respects a time limit only via external checks, so we set a generous max_iter
        res = linprog(c, A_ub=A, b_ub=b_ub,
                      bounds=[(0, None)] * n,
                      method='highs',
                      options={'presolve': True})

        if not res.success:
            print(f"[LP] iter {lp_iter} failed: {res.message}")
            break

        g = np.maximum(res.x, 0.0)
        sum_g = g.sum()
        if sum_g <= 0:
            print("[LP] zero solution – aborting LP phase")
            break

        # Rescale g to the same ℓ¹‑norm as f
        g = g * (target_sum / sum_g)

        # Mixing step – larger step early, smaller later
        if lp_iter < 4:
            t = 0.5
        elif lp_iter < 8:
            t = 0.3
        else:
            t = 0.1
        f = (1 - t) * f + t * g
        f = np.maximum(f, 0.0)
        f = f / f.sum() * target_sum

        conv_f = linear_convolution(f)
        M = conv_f.max()
        if M < best_M - 1e-12:
            best_M = M
            best_f = f.copy()
            print(f"[LP] iter {lp_iter} new best max={best_M:.6f}, score={2*n*best_M:.6f}")

        lp_iter += 1

    # ------------------------------------------------------------------
    # Phase 2 – exponentiated‑gradient descent (exact max‑convolution)
    # ------------------------------------------------------------------
    if time.time() < deadline - 5.0:
        best_f = exponentiated_gradient_descent(best_f, target_sum, deadline)
        cur_M = linear_convolution(best_f).max()
        if cur_M < best_M - 1e-12:
            best_M = cur_M
            print(f"[EG] post‑LP new best max={best_M:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – corrected simulated‑annealing mass transfer
    # ------------------------------------------------------------------
    if time.time() < deadline - 5.0:
        best_f = simulated_annealing_correct(best_f, target_sum, deadline)
        cur_M = linear_convolution(best_f).max()
        if cur_M < best_M - 1e-12:
            best_M = cur_M
            print(f"[SA] post‑SA new best max={best_M:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – tiny hill‑climber refinement
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        best_f = hill_climb(best_f, target_sum, deadline)
        cur_M = linear_convolution(best_f).max()
        if cur_M < best_M - 1e-12:
            best_M = cur_M
            print(f"[HC] post‑HC new best max={best_M:.6f}")

    # ------------------------------------------------------------------
    # Final sanity checks and return
    # ------------------------------------------------------------------
    best_f = simplex_projection(best_f, target_sum)
    final_max = linear_convolution(best_f).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)
    print(f"Search finished – best max={final_max:.6f}, score={final_score:.6f}, length={n}")
    return best_f.tolist()