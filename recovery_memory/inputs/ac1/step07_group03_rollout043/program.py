"""
Propose a candidate step‑height sequence that minimises the peak of the
self‑convolution (hence the value returned by evaluate_sequence).

The search proceeds in several stages:

1. **Seed generation** – analytic families (uniform, beta, cosine‑power,
   exponential decay, random gamma) are evaluated and the best is kept.

2. **Short Adam runs** – a soft‑max parametrisation a = S·softmax(x) is
   optimised on a smooth log‑sum‑exp surrogate of the max‑convolution.
   Several random starts are tried; the best result is retained.

3. **LP refinement** – using the current best vector f, solve the linear
   program  

        maximise   ∑ b_j
        subject to  b_j ≥ 0,
                    (f * b)_k ≤ M   for all k,
        where M = max (f * f).

   The solution b is scaled to the required ℓ¹‑norm and blended with f
   (f ← (1‑t)·f + t·b).  Repeating this step (≈15 ×) usually drives the
   max‑convolution lower than pure gradient descent.

4. **Long Adam run** – a final unrestricted‑time Adam optimisation from
   the LP‑refined vector.

5. **Exact sub‑gradient descent** – further polishing on the true
   max‑convolution.

6. **Tiny hill‑climber** – random mass‑shifts of size ε to finish the
   search.

All phases respect the overall time budget (default 1000 s).  The
resulting sequence is stored in the global ``height_sequence_1`` variable
and returned as a plain list of floats.
"""

import math
import random
import time
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# Fast linear (full) convolution via real FFT
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of seq with itself using real FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]

# ----------------------------------------------------------------------
# Surrogate gradient for smooth approximation of the maximum
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float,
                       conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) via FFT."""
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    # soft weights
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[conv.argmax()] = 1.0
    else:
        w = w_raw / w_sum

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
# Soft‑max projection onto the simplex {x ≥ 0, Σx = S}
# ----------------------------------------------------------------------
def softmax_projection(x: np.ndarray, S: float) -> np.ndarray:
    """Map unrestricted x to a = S·softmax(x)."""
    shift = np.max(x)
    exps = np.exp(x - shift)
    a = S * exps / exps.sum()
    return a

# ----------------------------------------------------------------------
# Helper – keep best sequence seen so far
# ----------------------------------------------------------------------
def _update_best(cand: np.ndarray, target_sum: float,
                 best_seq: np.ndarray, best_val: float,
                 label: str):
    """Scale cand onto the simplex and keep it if it improves."""
    total = cand.sum()
    if total <= 0.0:
        return best_seq, best_val
    cand = cand * (target_sum / total)          # projection onto simplex
    cur_max = linear_convolution(cand).max()
    if cur_max < best_val:
        best_val = cur_max
        best_seq = cand.copy()
        print(f"[{label}] new best max = {best_val:.9f}")
    return best_seq, best_val

# ----------------------------------------------------------------------
# Adam optimiser on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def adam_optimize(start_a: np.ndarray,
                  target_sum: float,
                  deadline: float,
                  max_iters: int = 10**9,
                  beta_start: float = 2.0,
                  beta_end: float = 20000.0,
                  lr0: float = 0.05,
                  beta1: float = 0.9,
                  beta2: float = 0.999,
                  eps: float = 1e-8) -> tuple[np.ndarray, float]:
    """
    Adam optimisation of a soft‑max‑parametrised vector.
    Returns (best_vector_on_simplex, its max‑convolution).
    """
    n = start_a.shape[0]
    delta = 1e-12
    x = np.log(start_a + delta)          # initialise unrestricted logits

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
            print(f"[Adam] it={it} new best max = {best_max:.9f}")

        # schedule beta from smooth to sharp
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad_a = surrogate_gradient(a, beta, conv)

        # chain rule to go from ∂L/∂a to ∂L/∂x
        G = np.dot(a, grad_a)                      # scalar ⟨a,∂L/∂a⟩
        grad_x = a * (grad_a - G / target_sum)     # size n

        # Adam update (bias‑corrected)
        m = beta1 * m + (1.0 - beta1) * grad_x
        v = beta2 * v + (1.0 - beta2) * (grad_x ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        # simple step‑size decay
        step = lr0 / math.sqrt(it)
        x -= step * m_hat / (np.sqrt(v_hat) + eps)

        # occasional jitter to escape plateaus
        if it % 5000 == 0:
            jitter = np.random.randn(n) * (target_sum / n) * 0.001
            x += jitter

    return best_seq, best_max

# ----------------------------------------------------------------------
# Exact sub‑gradient descent on max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 12000,
                       alpha0: float = 0.4) -> tuple[np.ndarray, float]:
    """Direct descent on the true max‑convolution."""
    n = init_seq.shape[0]
    seq = init_seq.copy()
    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()
        mask = (conv >= max_c - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = seq[::-1]
        L = 1
        while L < rev.size + w.size - 1:
            L <<= 1
        rev_f = np.fft.rfft(rev, n=L)
        w_f = np.fft.rfft(w, n=L)
        tmp = np.fft.irfft(rev_f * w_f, n=L)
        grad = 2.0 * tmp[n - 1 : n - 1 + n]

        direction = -grad
        direction -= direction.mean()
        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * direction
        seq_new = np.maximum(seq_new, 0.0)

        total = seq_new.sum()
        if total > 0:
            seq_new = seq_new * (target_sum / total)
        else:
            seq_new = np.full_like(seq_new, target_sum / n)

        seq = seq_new
        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Tiny hill‑climber (mass‑shift moves)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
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
            print(f"[Hill] new best max = {best_max:.9f}")

    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming refinement (single update step)
# ----------------------------------------------------------------------
def _build_conv_matrix(f: np.ndarray):
    """Return sparse matrix A (2n‑1 × n) with (A·b) = f * b."""
    n = f.shape[0]
    # each column i contributes the constant value f[i] on the diagonal
    # with offset i.
    diags = [np.full(n, f[i], dtype=np.float64) for i in range(n)]
    offsets = np.arange(n, dtype=int)
    A = sp.diags(diags, offsets, shape=(2 * n - 1, n), format='csr')
    return A


def lp_update(f: np.ndarray,
              target_sum: float,
              mix: float,
              deadline: float) -> tuple[np.ndarray, float]:
    """
    One LP refinement step:
        maximise   Σ b_j
        subject to b_j ≥ 0,
                   (f * b)_k ≤ M
    Scale to the simplex and blend with f.
    Returns (new_f, new_max).
    """
    n = f.shape[0]
    conv_f = linear_convolution(f)
    M = conv_f.max()

    # Build the convolution matrix for the current f
    A = _build_conv_matrix(f)

    # Linear program: maximise sum(b)  <=> minimise -sum(b)
    c = -np.ones(n, dtype=np.float64)
    b_ub = np.full(2 * n - 1, M, dtype=np.float64)

    # Solve with HiGHS (fast, accepts sparse A)
    res = opt.linprog(c, A_ub=A, b_ub=b_ub,
                      bounds=(0, None),
                      method='highs',
                      options={'presolve': True})
    if not res.success:
        print("[LP] linprog failed:", res.message)
        return f, M

    b = np.maximum(res.x, 0.0)
    sum_b = b.sum()
    if sum_b <= 0.0:
        return f, M
    scale = target_sum / sum_b
    g = b * scale

    # convex combination
    f_new = (1.0 - mix) * f + mix * g
    total = f_new.sum()
    if total > 0:
        f_new = f_new * (target_sum / total)
    else:
        f_new = np.full_like(f_new, target_sum / n)

    new_max = linear_convolution(f_new).max()
    return f_new, new_max


def lp_refine(initial_seq: np.ndarray,
              target_sum: float,
              deadline: float,
              max_iters: int = 30,
              mix_start: float = 0.3,
              mix_decay: float = 0.95) -> tuple[np.ndarray, float]:
    """Repeated LP updates until time runs out or max_iters reached."""
    f = initial_seq.copy()
    best_seq = f.copy()
    best_max = linear_convolution(f).max()
    mix = mix_start
    it = 0
    while time.time() < deadline and it < max_iters:
        f, cur_max = lp_update(f, target_sum, mix, deadline)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = f.copy()
            print(f"[LP] iter={it} improved max = {best_max:.9f}")
        mix = max(0.05, mix * mix_decay)
        it += 1
    return best_seq, best_max


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence minimising
    evaluate_sequence().  Returns the best sequence found as a plain list.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # tiny safety margin

    # --------------------------------------------------------------
    # Problem size (use previous length if available)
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
    # Phase 0 – generate a variety of analytic / random seeds
    # --------------------------------------------------------------
    # uniform
    cand = np.full(n, target_sum / n)
    best_seq, best_val = _update_best(cand, target_sum,
                                      best_seq, best_val, "uniform")

    # beta‑shape family (x**a * (n+0.5-x)**b)
    x = np.arange(n, dtype=float) + 0.5
    for a in np.linspace(0.2, 3.5, 9):
        for b in np.linspace(0.2, 3.5, 9):
            cand = (x ** a) * ((n + 0.5 - x) ** b)
            best_seq, best_val = _update_best(cand, target_sum,
                                              best_seq, best_val,
                                              f"beta a={a:.2f} b={b:.2f}")

    # cosine‑power family
    for p in np.linspace(0.5, 3.0, 7):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"cos^p p={p:.2f}")

    # exponential decay families
    for r in [0.99, 0.995, 0.998]:
        cand = r ** np.arange(n)
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"exp r={r}")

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

    # previous best (if any)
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
        # also try the sorted‑descending version (often beneficial)
        best_seq, best_val = _update_best(np.sort(cand)[::-1], target_sum,
                                          best_seq, best_val,
                                          "sorted_desc")

    # --------------------------------------------------------------
    # Phase 1 – multi‑start short Adam runs
    # --------------------------------------------------------------
    seeds = []
    if best_seq is not None:
        seeds.append(best_seq)
    for _ in range(6):
        seeds.append(np.random.gamma(random.choice([0.2, 0.6, 1.5]), size=n))

    for idx, seed_vec in enumerate(seeds):
        if time.time() >= deadline - 40.0:       # keep buffer for later phases
            break
        run_deadline = min(deadline - 5.0, time.time() + 5.0)
        seq_adam, _ = adam_optimize(
            start_a=seed_vec,
            target_sum=target_sum,
            deadline=run_deadline,
            max_iters=30000,
            beta_start=2.0,
            beta_end=10000.0,
            lr0=0.06
        )
        best_seq, best_val = _update_best(seq_adam, target_sum,
                                          best_seq, best_val,
                                          f"adam_short{idx}")

    # --------------------------------------------------------------
    # Phase 2 – LP alternating refinement
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 30.0:
        lp_deadline = deadline - 30.0
        seq_lp, max_lp = lp_refine(best_seq, target_sum,
                                   lp_deadline,
                                   max_iters=20,
                                   mix_start=0.3,
                                   mix_decay=0.92)
        best_seq, best_val = _update_best(seq_lp, target_sum,
                                          best_seq, best_val,
                                          "lp_refine")

    # --------------------------------------------------------------
    # Phase 3 – long Adam refinement from the current best
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 12.0:
        long_deadline = deadline - 12.0
        seq_adam_long, _ = adam_optimize(
            start_a=best_seq,
            target_sum=target_sum,
            deadline=long_deadline,
            max_iters=10**9,
            beta_start=2.0,
            beta_end=20000.0,
            lr0=0.05
        )
        best_seq, best_val = _update_best(seq_adam_long, target_sum,
                                          best_seq, best_val,
                                          "adam_long")

    # --------------------------------------------------------------
    # Phase 4 – exact sub‑gradient refinement
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 4.0:
        sub_deadline = deadline - 4.0
        seq_sub, _ = subgradient_refine(best_seq,
                                        target_sum,
                                        sub_deadline,
                                        max_iters=12000,
                                        alpha0=0.4)
        best_seq, best_val = _update_best(seq_sub, target_sum,
                                          best_seq, best_val,
                                          "sub_refine")

    # --------------------------------------------------------------
    # Phase 5 – final hill‑climber polishing
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline:
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        best_seq, best_val = _update_best(seq_hc, target_sum,
                                          best_seq, best_val,
                                          "hill")

    # --------------------------------------------------------------
    # Final sanity check & return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)
    total = best_seq.sum()
    if total > 0:
        best_seq = best_seq * (target_sum / total)
    else:
        best_seq = np.full_like(best_seq, target_sum / n)

    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max = {final_max:.9f}, length = {len(best_seq)}")
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()