"""
Propose a step‑height sequence that minimizes the peak of its
self‑convolution (hence the value returned by ``evaluate_sequence``).

The algorithm proceeds in several stages, each respecting the global
time‑budget (default 1000 s):

0.  Build a pool of analytic and random seeds (uniform, beta‑shapes,
    cosine‑powers, gamma draws, the previous best if any) and keep the
    best among them.

1.  Multi‑start Adam optimisation on a soft‑max parametrisation.
    The Adam optimiser minimises a smooth log‑sum‑exp surrogate of the
    max‑convolution, gradually sharpening the surrogate (β grows from 2
    to 1e4).  Several short runs quickly explore the landscape.

2.  A long Adam refinement from the current best vector (no projection
    required – the soft‑max guarantees feasibility).

3.  An *alternating linear programme* step:  for the current vector
    ``a`` compute its current peak ``M`` and solve the LP

        maximise   Σ g_i
        subject to (a * g)_k ≤ M   for all k
                  g_i ≥ 0

    The LP determines a direction that can increase the total mass
    while keeping the convolution peak ≤ M.  After normalising ``g`` to
    the target L1‑norm we move a fraction ``t`` towards it.  Repeating
    this a few times tightens the peak further.

4.  Exact sub‑gradient descent on the true max‑convolution (the same
    routine as in the reference implementation but with a larger
    iteration budget).

5.  A tiny hill‑climber that shifts a small amount of mass between
    two positions while accepting only improving moves.

All phases constantly update the globally best sequence seen so far.
The final sequence is projected onto the simplex (sum = √(2 n)) to
guard against numerical drift and returned as a plain ``list``.
"""

import math
import random
import time
import numpy as np

# ----------------------------------------------------------------------
# Fast linear convolution via real FFT (full, length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of seq with itself using real FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]

# ----------------------------------------------------------------------
# Surrogate (log‑sum‑exp) and its gradient
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Gradient of (1/β)·log Σ_i exp(β·c_i) where c = a*a (full convolution).
    Computed via FFT for speed.
    """
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    # weights proportional to exp(β·(c - max))
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[np.argmax(conv)] = 1.0
    else:
        w = w_raw / w_sum

    # convolution of reversed a with weights gives gradient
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
# Soft‑max parametrisation (always on the simplex)
# ----------------------------------------------------------------------
def softmax_projection(x: np.ndarray, s: float) -> np.ndarray:
    """Map unrestricted x to a = s·softmax(x)."""
    shift = np.max(x)                     # numeric stability
    exps = np.exp(x - shift)
    a = s * exps / exps.sum()
    return a

# ----------------------------------------------------------------------
# Helper: keep the best sequence seen so far
# ----------------------------------------------------------------------
def _update_best(cand: np.ndarray, target_sum: float,
                 best_seq: np.ndarray, best_val: float,
                 label: str):
    """Normalise ``cand`` onto the simplex and keep it if it improves."""
    total = cand.sum()
    if total <= 0.0:
        return best_seq, best_val
    cand = cand * (target_sum / total)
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
                  beta_end: float = 10000.0,
                  lr0: float = 0.05,
                  beta1: float = 0.9,
                  beta2: float = 0.999,
                  eps: float = 1e-8) -> tuple[np.ndarray, float]:
    """Adam optimisation of a soft‑max‑parametrised vector."""
    n = start_a.shape[0]
    delta = 1e-12
    x = np.log(start_a + delta)               # unrestricted parameters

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

        # schedule β (smooth → sharp)
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad_a = surrogate_gradient(a, beta, conv)

        # chain rule for soft‑max
        G = np.dot(a, grad_a)                     # scalar ⟨a,∂L/∂a⟩
        grad_x = a * (grad_a - G / target_sum)    # size n

        # Adam update (bias‑corrected)
        m = beta1 * m + (1.0 - beta1) * grad_x
        v = beta2 * v + (1.0 - beta2) * (grad_x ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = lr0 / math.sqrt(it)
        x -= step * m_hat / (np.sqrt(v_hat) + eps)

        # occasional jitter
        if it % 5000 == 0:
            jitter = np.random.randn(n) * (target_sum / n) * 0.001
            x += jitter

    return best_seq, best_max

# ----------------------------------------------------------------------
# Exact sub‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 20000,
                       alpha0: float = 0.4) -> tuple[np.ndarray, float]:
    """Sub‑gradient descent directly on the exact max‑convolution."""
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
            print(f"[Subgrad] it={it} new best max = {best_max:.8f}")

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
            print(f"[Hill] new best max = {best_max:.8f}")

    return best_seq

# ----------------------------------------------------------------------
# Linear‑programming improvement (alternating step)
# ----------------------------------------------------------------------
def solve_lp_for_g(a: np.ndarray, M: float) -> np.ndarray:
    """Solve   maximise Σ g_i   subject to   (a * g)_k ≤ M, g ≥ 0."""
    from scipy.optimize import linprog
    from scipy.sparse import diags, csr_matrix

    n = a.shape[0]
    k_len = 2 * n - 1

    # Build A_ub with Toeplitz structure using diagonals.
    offsets = -np.arange(n)                     # -0, -1, …, -(n‑1)
    # each diagonal has constant entry a[d]
    data = [np.full(n, a[d]) for d in range(n)]
    A = diags(data, offsets, shape=(k_len, n), format='csr')
    b = np.full(k_len, M)

    # maximise Σ g_i  -> minimise -Σ g_i
    c = -np.ones(n)

    res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None),
                  method='highs', options={'presolve': True})
    if not res.success:
        # fallback – return the original vector (no improvement)
        return a.copy()
    return res.x

def lp_alternating_optimize(start_a: np.ndarray,
                            target_sum: float,
                            deadline: float,
                            max_iters: int = 12,
                            mix_frac: float = 0.5) -> tuple[np.ndarray, float]:
    """Alternating LP step: improve `start_a` by moving towards LP solution."""
    a = start_a.copy()
    best_seq = a.copy()
    best_max = linear_convolution(a).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(a)
        M = conv.max()

        g = solve_lp_for_g(a, M)

        # normalise g to the target L1‑norm
        sum_g = g.sum()
        if sum_g > 0:
            g = g * (target_sum / sum_g)
        else:
            g = np.full_like(g, target_sum / len(g))

        # convex combination (mix_frac can be reduced later if desired)
        a = (1.0 - mix_frac) * a + mix_frac * g
        a = np.maximum(a, 0.0)
        total = a.sum()
        if total > 0:
            a = a * (target_sum / total)
        else:
            a = np.full_like(a, target_sum / len(a))

        cur_max = linear_convolution(a).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[LP-Alt] it={it} new best max = {best_max:.8f}")

    return best_seq, best_max

# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence`` (i.e. the peak of the self‑convolution).
    The routine respects a 1000 s wall‑time budget and returns the
    best sequence found.
    """
    import numpy as np
    import random
    import math
    import time

    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # small safety margin

    # ------------------------------------------------------------------
    # Problem size (use previous best as a starting point, possibly enlarge)
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        prev_n = prev.size
        # Prefer a slightly larger problem to get a finer discretisation
        n = max(3000, int(prev_n * 1.2))
    else:
        n = 3000

    target_sum = math.sqrt(2.0 * n)   # normalisation such that evaluate = max(conv)

    # ------------------------------------------------------------------
    # Initialise best sequence with analytic/random seeds
    # ------------------------------------------------------------------
    best_seq = None
    best_val = float("inf")

    # uniform seed
    cand = np.full(n, target_sum / n)
    best_seq, best_val = _update_best(cand, target_sum, best_seq, best_val,
                                      "uniform")

    # beta‑shape family
    x = np.arange(n, dtype=float) + 0.5
    for a_par in np.linspace(0.2, 3.5, 6):
        for b_par in np.linspace(0.2, 3.5, 6):
            cand = (x ** a_par) * ((n + 0.5 - x) ** b_par)
            best_seq, best_val = _update_best(cand, target_sum,
                                              best_seq, best_val,
                                              f"beta a={a_par:.2f} b={b_par:.2f}")

    # cosine‑power family
    for p in np.linspace(0.5, 3.0, 4):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"cos^p p={p:.2f}")

    # random gamma shapes
    for shape in [0.1, 0.4, 0.7, 1.5, 3.0]:
        cand = np.random.gamma(shape, size=n)
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"gamma a={shape}")

    # pure random vectors
    for i in range(3):
        cand = np.random.rand(n)
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          f"rand{i}")

    # previous best (interpolated to current n) if available
    if "height_sequence_1" in globals():
        if prev_n != n:
            xs_old = np.linspace(0.0, 1.0, prev_n, endpoint=False)
            xs_new = np.linspace(0.0, 1.0, n, endpoint=False)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev.copy()
        best_seq, best_val = _update_best(cand, target_sum,
                                          best_seq, best_val,
                                          "prev_best")
        # also try sorted descending version
        best_seq, best_val = _update_best(np.sort(cand)[::-1], target_sum,
                                          best_seq, best_val,
                                          "sorted_desc")

    # ------------------------------------------------------------------
    # Phase 1 – multi‑start short Adam runs
    # ------------------------------------------------------------------
    seeds = []
    if best_seq is not None:
        seeds.append(best_seq.copy())
    for _ in range(5):
        seeds.append(np.random.gamma(random.choice([0.2, 0.6, 1.0, 2.0]), size=n))

    for idx, vec in enumerate(seeds):
        if time.time() >= deadline - 30.0:
            break
        run_deadline = min(deadline - 5.0, time.time() + 6.0)
        seq_adam, _ = adam_optimize(
            start_a=vec,
            target_sum=target_sum,
            deadline=run_deadline,
            max_iters=30000,
            beta_start=2.0,
            beta_end=9000.0,
            lr0=0.06
        )
        best_seq, best_val = _update_best(seq_adam, target_sum,
                                          best_seq, best_val,
                                          f"adam_short{idx}")

    # ------------------------------------------------------------------
    # Phase 2 – long Adam refinement
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 20.0:
        long_deadline = deadline - 20.0
        seq_adam_long, _ = adam_optimize(
            start_a=best_seq,
            target_sum=target_sum,
            deadline=long_deadline,
            max_iters=10**9,
            beta_start=2.0,
            beta_end=15000.0,
            lr0=0.05
        )
        best_seq, best_val = _update_best(seq_adam_long, target_sum,
                                          best_seq, best_val,
                                          "adam_long")

    # ------------------------------------------------------------------
    # Phase 3 – alternating LP improvement
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 12.0:
        lp_deadline = deadline - 12.0
        seq_lp, _ = lp_alternating_optimize(
            start_a=best_seq,
            target_sum=target_sum,
            deadline=lp_deadline,
            max_iters=12,          # a handful of LP rounds are cheap
            mix_frac=0.5
        )
        best_seq, best_val = _update_best(seq_lp, target_sum,
                                          best_seq, best_val,
                                          "lp_alternating")

    # ------------------------------------------------------------------
    # Phase 4 – sub‑gradient refinement (exact max)
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 6.0:
        sub_deadline = deadline - 6.0
        seq_sub, _ = subgradient_refine(
            init_seq=best_seq,
            target_sum=target_sum,
            deadline=sub_deadline,
            max_iters=25000,
            alpha0=0.45
        )
        best_seq, best_val = _update_best(seq_sub, target_sum,
                                          best_seq, best_val,
                                          "sub_refine")

    # ------------------------------------------------------------------
    # Phase 5 – tiny hill‑climber for final polishing
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline:
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        best_seq, best_val = _update_best(seq_hc, target_sum,
                                          best_seq, best_val,
                                          "hill")

    # ------------------------------------------------------------------
    # Final sanity check and return
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)

    total = best_seq.sum()
    if total > 0:
        best_seq = best_seq * (target_sum / total)
    else:
        best_seq = np.full_like(best_seq, target_sum / n)

    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max = {final_max:.8f}, length = {len(best_seq)}")
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()