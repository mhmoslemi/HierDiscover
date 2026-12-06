"""
Hybrid Frank‑Wolfe + gradient polishing search for a step‑function that
minimises the peak of its self‑convolution (the value returned by
evaluate_sequence).  The algorithm proceeds in four stages:

1.  Analytic and random seeds (uniform, beta‑shapes, cosine powers,
    gamma draws, the previous best) are generated and the best one kept.
2.  A Frank‑Wolfe style linear‑programming step:
    given the current vector f, solve   max Σb_j   s.t.
        (f * b)_k ≤ M   (M = max(f*f)) ,  b ≥ 0 .
    The solution b is scaled to the required ℓ₁–norm and mixed with f
    (step size 2/(iteration+2)).  This strictly reduces the peak.
3.  A short Adam optimisation on the smooth log‑sum‑exp surrogate
    further smooths the distribution.
4.  A cheap hill‑climber makes tiny mass‑shifts for final polishing.

All phases respect the overall time budget (default 1000 s) and the
best sequence found is stored in the global variable ``height_sequence_1``.
"""

import math
import random
import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Fast linear convolution (full length 2n‑1) via real FFT
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of seq with itself using FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Utility: keep best sequence seen so far
# ----------------------------------------------------------------------
def _update_best(
    cand: np.ndarray,
    target_sum: float,
    best_seq: np.ndarray | None,
    best_val: float,
    label: str,
) -> tuple[np.ndarray, float]:
    """Normalise cand onto the simplex and keep it if it improves."""
    cand = np.asarray(cand, dtype=float)
    total = cand.sum()
    if total <= 0.0:
        return best_seq, best_val
    cand = cand * (target_sum / total)          # project onto simplex
    cur_max = linear_convolution(cand).max()
    if cur_max < best_val:
        best_val = cur_max
        best_seq = cand.copy()
        print(f"[{label}] new best max = {best_val:.8f}")
    return best_seq, best_val


# ----------------------------------------------------------------------
# Pre‑compute the index arrays for the convolution matrix A (size (2n‑1)×n)
# ----------------------------------------------------------------------
def precompute_conv_matrix_indices(n: int):
    """Return row and column index arrays for the matrix (f*b)_k = Σ f_i b_{k-i}."""
    i = np.arange(n, dtype=np.int32)[:, None]       # shape (n,1)
    j = np.arange(n, dtype=np.int32)[None, :]       # shape (1,n)
    rows = (i + j).ravel()                         # (i+j) for all pairs
    cols = np.tile(np.arange(n, dtype=np.int32), n)  # repeat 0..n‑1 for each i
    return rows, cols


# ----------------------------------------------------------------------
# Frank‑Wolfe iteration using a linear program
# ----------------------------------------------------------------------
def frank_wolfe_lp(
    f: np.ndarray,
    target_sum: float,
    rows: np.ndarray,
    cols: np.ndarray,
    deadline: float,
    max_iter: int = 30,
) -> tuple[np.ndarray, float]:
    """
    Perform up to max_iter Frank‑Wolfe steps.
    Each step solves   max Σ b   s.t. (f*b) ≤ M, b ≥ 0,
    rescales the solution to the required ℓ₁ norm and mixes it with f.
    Returns the best vector found and its max‑convolution.
    """
    n = f.shape[0]
    best_seq = f.copy()
    best_val = linear_convolution(f).max()
    it = 0

    while time.time() < deadline - 1.0 and it < max_iter:
        it += 1
        conv = linear_convolution(f)
        M = conv.max()

        # Build the (2n‑1)×n convolution matrix A with entries A[k,j]=f_{k-j}
        data = np.repeat(f, n)                       # length n²
        A = sparse.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))

        # Linear programme: maximise Σ b  <=> minimise -Σ b
        c = -np.ones(n, dtype=np.float64)
        b_ub = np.full(2 * n - 1, M, dtype=np.float64)
        bounds = [(0.0, None) for _ in range(n)]

        result = linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            # quiet any spurious output from HiGHS
            options={"presolve": True},
        )

        if not result.success:
            print("[LP] linprog failed, breaking")
            break

        b0 = result.x
        sum_b0 = b0.sum()
        if sum_b0 <= 0.0:
            break

        # Scale to the required ℓ₁‑norm
        g = b0 * (target_sum / sum_b0)

        # Frank‑Wolfe step size (theoretical 2/(k+2))
        t = 2.0 / (it + 2)
        t = min(t, 1.0)

        f = (1.0 - t) * f + t * g

        # Re‑project onto the simplex to correct numerical drift
        total = f.sum()
        if total > 0.0:
            f = f * (target_sum / total)
        else:
            f = np.full_like(f, target_sum / n)

        cur_max = linear_convolution(f).max()
        if cur_max < best_val:
            best_val = cur_max
            best_seq = f.copy()
            print(f"[LP] iter {it} new best max = {best_val:.8f}")

    return best_seq, best_val


# ----------------------------------------------------------------------
# Soft‑max projection (used by Adam optimiser below)
# ----------------------------------------------------------------------
def softmax_projection(x: np.ndarray, s: float) -> np.ndarray:
    """Map unrestricted x to a = s·softmax(x) (always on the simplex)."""
    shift = np.max(x)
    exps = np.exp(x - shift)
    a = s * exps / exps.sum()
    return a


# ----------------------------------------------------------------------
# Gradient of the log‑sum‑exp surrogate for max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇ₐ ( (1/β)·log Σᵢ exp(β·(a*a)ᵢ) ) using FFT for speed."""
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

    # convolution of reversed a with w gives the gradient
    rev = a[::-1]
    L = 1
    while L < rev.size + w.size - 1:
        L <<= 1
    rev_f = np.fft.rfft(rev, n=L)
    w_f = np.fft.rfft(w, n=L)
    tmp = np.fft.irfft(rev_f * w_f, n=L)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Adam optimiser on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def adam_optimize(
    start_a: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 10**9,
    beta_start: float = 2.0,
    beta_end: float = 12000.0,
    lr0: float = 0.05,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, float]:
    """
    Adam optimisation of a soft‑max‑parametrised vector.
    Returns the best vector (on the simplex) seen and its max‑convolution.
    """
    n = start_a.shape[0]
    delta = 1e-12
    x = np.log(start_a + delta)

    m = np.zeros_like(x)
    v = np.zeros_like(x)

    best_seq = softmax_projection(x, target_sum)
    best_max = linear_convolution(best_seq).max()

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        a = softmax_projection(x, target_sum)

        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[Adam] it={it} new best max = {best_max:.8f}")

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad_a = surrogate_gradient(a, beta, conv)

        G = np.dot(a, grad_a)                     # ⟨a,∂L/∂a⟩
        grad_x = a * (grad_a - G / target_sum)    # chain rule

        m = beta1 * m + (1.0 - beta1) * grad_x
        v = beta2 * v + (1.0 - beta2) * (grad_x ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = lr0 / math.sqrt(it)
        x -= step * m_hat / (np.sqrt(v_hat) + eps)

        # occasional jitter to avoid plateaus
        if it % 5000 == 0:
            jitter = np.random.randn(n) * (target_sum / n) * 0.001
            x += jitter

    return best_seq, best_max


# ----------------------------------------------------------------------
# Tiny hill‑climber (mass‑shift moves)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Fine‑grained hill climbing that shifts a tiny amount of mass."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[Hill] new best max = {best_max:.8f}")

    return best_seq


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2  # safety margin

    # --------------------------------------------------------------
    # Problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, int(prev.size))
    else:
        n = 2500

    target_sum = math.sqrt(2.0 * n)

    best_seq = None
    best_val = float("inf")

    # --------------------------------------------------------------
    # Phase 0 – generate analytic and random seeds
    # --------------------------------------------------------------
    # uniform
    cand = np.full(n, target_sum / n)
    best_seq, best_val = _update_best(cand, target_sum, best_seq, best_val,
                                      "uniform")

    # beta‑shape family
    x = np.arange(n, dtype=float) + 0.5
    for a in np.linspace(0.2, 3.5, 8):
        for b in np.linspace(0.2, 3.5, 8):
            cand = (x ** a) * ((n + 0.5 - x) ** b)
            best_seq, best_val = _update_best(cand, target_sum,
                                              best_seq, best_val,
                                              f"beta a={a:.2f} b={b:.2f}")

    # cosine‑power family
    for p in np.linspace(0.5, 3.0, 6):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"cos^p p={p:.2f}")

    # random gamma shapes
    for shape in [0.1, 0.3, 0.6, 1.0, 2.0, 5.0]:
        cand = np.random.gamma(shape, size=n)
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"gamma a={shape}")

    # a few pure random vectors
    for i in range(4):
        cand = np.random.rand(n)
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"rand{i}")

    # previous best, if any (interpolated / sorted)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0.0, 1.0, prev.size, endpoint=False)
            xs_new = np.linspace(0.0, 1.0, n, endpoint=False)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          "prev_best")
        best_seq, best_val = _update_best(np.sort(cand)[::-1], target_sum,
                                          best_seq, best_val,
                                          "sorted_desc")

    # --------------------------------------------------------------
    # Pre‑compute matrix indices for the LP (used repeatedly)
    # --------------------------------------------------------------
    rows_idx, cols_idx = precompute_conv_matrix_indices(n)

    # --------------------------------------------------------------
    # Phase 1 – Frank‑Wolfe LP iterations
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 8.0:
        best_seq, best_val = frank_wolfe_lp(best_seq, target_sum,
                                            rows_idx, cols_idx,
                                            deadline, max_iter=25)

    # --------------------------------------------------------------
    # Phase 2 – short Adam refinement (smooth surrogate)
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 4.0:
        run_deadline = min(deadline - 1.0, time.time() + 5.0)
        seq_adam, max_adam = adam_optimize(
            start_a=best_seq,
            target_sum=target_sum,
            deadline=run_deadline,
            max_iters=100000,
            beta_start=2.0,
            beta_end=8000.0,
            lr0=0.06,
        )
        best_seq, best_val = _update_best(seq_adam, target_sum,
                                          best_seq, best_val,
                                          "adam_refine")

    # --------------------------------------------------------------
    # Phase 3 – tiny hill‑climber for final polishing
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline:
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        best_seq, best_val = _update_best(seq_hc, target_sum,
                                          best_seq, best_val,
                                          "hill_final")

    # --------------------------------------------------------------
    # Final sanity & return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    total = best_seq.sum()
    if total > 0.0:
        best_seq = best_seq * (target_sum / total)
    else:
        best_seq = np.full_like(best_seq, target_sum / n)

    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max = {final_max:.8f}, length = {len(best_seq)}")
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()