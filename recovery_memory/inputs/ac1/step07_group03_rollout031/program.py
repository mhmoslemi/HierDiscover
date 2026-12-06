"""
Propose a candidate step‑height sequence that minimizes the peak of the
self‑convolution (the value returned by evaluate_sequence).

Algorithm
---------

1. Generate a diverse set of analytic and random seed vectors and keep the
   best (lowest max‑convolution) among them.

2. Run a few short Adam optimisations on the smooth log‑sum‑exp surrogate
   of the max‑convolution.  The parameters are tuned for speed and for a
   gradual sharpening of the surrogate (β grows from 2 to ~2·10⁴).

3. **Linear‑programming refinement** – for the current best sequence `f`
   solve the LP

        minimise   t
        subject to sum(g) = S                (S = √(2·n))
                   (f * g)_k ≤ t   for all k
                   g_i ≥ 0

   (the convolution constraints are linear in `g`).  The optimum `g`
   gives the best possible cross‑convolution bound with `f`.  A convex
   combination `f←(1‑α)·f+α·g` (α∈{0.5,0.33,0.2,0.1}) is tried; if the
   resulting max‑convolution improves we accept it and repeat the LP step
   until the time budget is exhausted.

4. A long Adam run on the (now improved) sequence, followed by a
   high‑iteration exact sub‑gradient descent (the same routine used in the
   reference implementation).

5. A cheap hill‑climber that shifts a tiny amount of mass between two
   random positions for final polishing.

The routine respects the supplied time budget (default 1000 s) and stores
the best sequence in the global variable `height_sequence_1` for reuse.
"""

import math
import random
import time
import numpy as np

# optional import – LP refinement is far more powerful when SciPy is present
try:
    from scipy.optimize import linprog
except Exception:         # pragma: no cover
    linprog = None

# ----------------------------------------------------------------------
# Fast linear convolution (full, length 2n‑1) via real FFT
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Gradient of the log‑sum‑exp surrogate for max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    # soft‑max weights
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[np.argmax(conv)] = 1.0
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
# Soft‑max projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def softmax_projection(x: np.ndarray, s: float) -> np.ndarray:
    shift = np.max(x)
    exps = np.exp(x - shift)
    a = s * exps / exps.sum()
    return a


# ----------------------------------------------------------------------
# Utility: keep best sequence seen so far
# ----------------------------------------------------------------------
def _update_best(cand: np.ndarray, target_sum: float,
                 best_seq: np.ndarray, best_val: float,
                 label: str):
    tot = cand.sum()
    if tot <= 0.0:
        return best_seq, best_val
    cand = cand * (target_sum / tot)          # project onto simplex
    cur_max = linear_convolution(cand).max()
    if cur_max < best_val:
        best_val = cur_max
        best_seq = cand.copy()
        print(f"[{label}] new best max = {best_val:.8f}")
    return best_seq, best_val


# ----------------------------------------------------------------------
# Adam optimiser on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def adam_optimize(start_a: np.ndarray,
                  target_sum: float,
                  deadline: float,
                  max_iters: int = 10**9,
                  beta_start: float = 2.0,
                  beta_end: float = 12000.0,
                  lr0: float = 0.05,
                  beta1: float = 0.9,
                  beta2: float = 0.999,
                  eps: float = 1e-8) -> tuple[np.ndarray, float]:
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

        G = np.dot(a, grad_a)                     # scalar ⟨a,∂L/∂a⟩
        grad_x = a * (grad_a - G / target_sum)    # size n

        m = beta1 * m + (1.0 - beta1) * grad_x
        v = beta2 * v + (1.0 - beta2) * (grad_x ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = lr0 / math.sqrt(it)

        x -= step * m_hat / (np.sqrt(v_hat) + eps)

        if it % 5000 == 0:
            jitter = np.random.randn(n) * (target_sum / n) * 0.001
            x += jitter

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient refinement (exact max‑convolution)
# ----------------------------------------------------------------------
def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 200000,
                       alpha0: float = 0.4) -> tuple[np.ndarray, float]:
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
            print(f"[SubGrad] it={it} new best max = {best_max:.8f}")

    return best_seq, best_max


# ----------------------------------------------------------------------
# Tiny hill‑climber
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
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
# Simple symmetry enforcement (helps to keep the shape balanced)
# ----------------------------------------------------------------------
def symmetrize(a: np.ndarray) -> np.ndarray:
    return (a + a[::-1]) / 2.0


# ----------------------------------------------------------------------
# Linear‑programming step: minimise the peak of the cross‑convolution f*g
# ----------------------------------------------------------------------
def lp_step(f: np.ndarray, target_sum: float, deadline: float):
    """Return (g, t_opt) solving the LP described in the main docstring."""
    if linprog is None:
        return None                     # LP not available

    n = f.size
    m = 2 * n - 1

    # Build the (m × (n+1)) constraint matrix.
    # Column 0..n‑1: contributions of g_i, column n: coefficient of –t.
    A_ub = np.zeros((m, n + 1), dtype=np.float64)
    for i in range(n):
        A_ub[i:i + n, i] = f[i]        # f_i contributes on rows i … i+n‑1
    A_ub[:, n] = -1.0                 # –t term

    b_ub = np.zeros(m, dtype=np.float64)   # (f*g)_k – t ≤ 0  → RHS = 0

    # Equality: sum(g) = target_sum
    A_eq = np.zeros((1, n + 1), dtype=np.float64)
    A_eq[0, :n] = 1.0
    b_eq = np.array([target_sum], dtype=np.float64)

    # Objective: minimise t
    c = np.zeros(n + 1, dtype=np.float64)
    c[n] = 1.0

    bounds = [(0, None)] * n + [(0, None)]

    # Solve – we keep a small safety margin for the overall deadline.
    time_left = deadline - time.time()
    options = {"presolve": True}
    if time_left > 0.1:
        options["time_limit"] = max(0.0, time_left - 0.05)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds,
                  method='highs',
                  options=options)

    if not res.success:
        return None
    g = res.x[:n]
    t_opt = res.x[n]
    return g, t_opt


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
    deadline = start_time + budget_s - 0.2    # safety margin

    # --------------------------------------------------------------
    # Problem size (use previous length if a previous solution exists)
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
    # Uniform seed
    cand = np.full(n, target_sum / n)
    best_seq, best_val = _update_best(cand, target_sum,
                                      best_seq, best_val, "uniform")

    # Beta‑shape family
    x = np.arange(n, dtype=float) + 0.5
    for a in np.linspace(0.2, 3.5, 8):
        for b in np.linspace(0.2, 3.5, 8):
            cand = (x ** a) * ((n + 0.5 - x) ** b)
            best_seq, best_val = _update_best(cand, target_sum,
                                              best_seq, best_val,
                                              f"beta a={a:.2f} b={b:.2f}")

    # Cosine‑power family
    for p in np.linspace(0.5, 3.0, 6):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"cos^p p={p:.2f}")

    # Random gamma seeds
    for shape in [0.1, 0.3, 0.6, 1.0, 2.0, 5.0]:
        cand = np.random.gamma(shape, size=n)
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"gamma a={shape}")

    # Pure random vectors
    for i in range(4):
        cand = np.random.rand(n)
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"rand{i}")

    # Previous best (if any)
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
    # Phase 1 – short Adam runs (≈5 s each) while time permits
    # --------------------------------------------------------------
    seeds = []
    if best_seq is not None:
        seeds.append(best_seq)
    for _ in range(6):
        seeds.append(np.random.gamma(random.choice([0.2, 0.6, 1.5]), size=n))

    for idx, seed_vec in enumerate(seeds):
        if time.time() >= deadline - 30.0:
            break
        run_deadline = min(deadline - 5.0, time.time() + 5.0)
        seq_adam, _ = adam_optimize(start_a=seed_vec,
                                    target_sum=target_sum,
                                    deadline=run_deadline,
                                    max_iters=25000,
                                    beta_start=2.0,
                                    beta_end=8000.0,
                                    lr0=0.06)
        best_seq, best_val = _update_best(seq_adam, target_sum,
                                          best_seq, best_val,
                                          f"adam_short{idx}")

    # --------------------------------------------------------------
    # Phase 2 – Linear‑programming refinement (if SciPy is available)
    # --------------------------------------------------------------
    if linprog is not None and best_seq is not None:
        lp_steps = 0
        max_lp_steps = 20
        while time.time() < deadline - 8.0 and lp_steps < max_lp_steps:
            cur_max = linear_convolution(best_seq).max()
            # solve LP
            lp_res = lp_step(best_seq, target_sum, deadline)
            if lp_res is None:
                break
            g, t_opt = lp_res
            g = symmetrize(g)                     # keep the shape balanced
            improved = False
            for alpha in (0.5, 0.33, 0.2, 0.1):
                cand = (1.0 - alpha) * best_seq + alpha * g
                cand = symmetrize(cand)
                cand_max = linear_convolution(cand).max()
                if cand_max < best_val - 1e-12:
                    best_seq, best_val = _update_best(cand, target_sum,
                                                      best_seq, best_val,
                                                      f"lp_mix{lp_steps}_a{alpha}")
                    improved = True
                    break
            lp_steps += 1
            if not improved:
                # no improvement with the tested alphas – abort further LP steps
                break

    # --------------------------------------------------------------
    # Phase 3 – long Adam refinement on the current best
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 12.0:
        long_deadline = deadline - 12.0
        seq_adam_long, _ = adam_optimize(start_a=best_seq,
                                         target_sum=target_sum,
                                         deadline=long_deadline,
                                         max_iters=10**9,
                                         beta_start=2.0,
                                         beta_end=20000.0,
                                         lr0=0.045)
        best_seq, best_val = _update_best(seq_adam_long, target_sum,
                                          best_seq, best_val,
                                          "adam_long")

    # --------------------------------------------------------------
    # Phase 4 – sub‑gradient refinement (run until time runs out)
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 4.0:
        seq_sub, _ = subgradient_refine(init_seq=best_seq,
                                        target_sum=target_sum,
                                        deadline=deadline,
                                        max_iters=200000,
                                        alpha0=0.45)
        best_seq, best_val = _update_best(seq_sub, target_sum,
                                          best_seq, best_val,
                                          "sub_refine")

    # --------------------------------------------------------------
    # Phase 5 – final hill‑climber
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline:
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        best_seq, best_val = _update_best(seq_hc, target_sum,
                                          best_seq, best_val,
                                          "hill")

    # --------------------------------------------------------------
    # Final sanity checks and return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    best_seq = symmetrize(best_seq)

    total = best_seq.sum()
    if total > 0:
        best_seq = best_seq * (target_sum / total)
    else:
        best_seq = np.full_like(best_seq, target_sum / n)

    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max = {final_max:.8f}, length = {len(best_seq)}")
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()