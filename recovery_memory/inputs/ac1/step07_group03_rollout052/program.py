"""
search for a step‑height sequence that minimises the maximal value of its
self‑convolution (i.e. the value returned by evaluate_sequence).

The algorithm is a multi‑phase pipeline:

1. **Analytic & random seeds** – a rich collection of candidate shapes
   (uniform, beta‑type, cosine‑powers, exponentials, Dirichlet draws,
   the previous best, etc.) are generated and projected onto the simplex
   Σa = sqrt(2·n).

2. **Adam optimisation** – each seed is refined by Adam on a
   log‑sum‑exp smooth approximation of max(conv).  The smoothing
   parameter β is increased exponentially during the run, finally
   approaching the true max.  The optimisation works on the
   soft‑max parametrisation a = S·softmax(x) so the feasibility
   constraints (non‑negative, fixed Σ) are satisfied automatically.

3. **Linear‑programming refinement** – a classic alternating LP step:
   given the current vector f, solve the LP
        maximise Σ g_j  s.t.  (f ∗ g)_k ≤ M   (∀k)
   where M = max(f∗f).  The LP pushes mass into positions where f
   is small, thereby lowering the convolution peak.  The new vector
   g is scaled to the target sum and mixed with f: f ← (1‑t)·f + t·g.
   This step is repeated a few times (t=0.2).

4. **Fine‑grained hill‑climber** – tiny mass transfers between two
   random indices are accepted only if they strictly improve the
   current max‑convolution.  The step size decays with the remaining
   time.

All phases respect the supplied time budget (default 1000 s).  The
best sequence found is stored in the global `height_sequence_1` for
future runs.
"""

import math
import random
import time
import numpy as np

# Optional – SciPy is used only for the linear‑programming refinement.
# It is part of the standard Python scientific stack.
try:
    from scipy.optimize import linprog
    from scipy.sparse import diags
    SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
# Convolution helpers (FFT based, O(n log n))
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of a real sequence with itself using FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Simple soft‑max projection onto the simplex Σa = S
# ----------------------------------------------------------------------
def softmax_projection(x: np.ndarray, S: float) -> np.ndarray:
    """Map an unrestricted vector x to a = S·softmax(x)."""
    shift = np.max(x)                 # for numerical stability
    exps = np.exp(x - shift)
    a = S * exps / exps.sum()
    return a


# ----------------------------------------------------------------------
# Surrogate (log‑sum‑exp) and its gradient
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a∗a)_i) ) using FFT for speed."""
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

    # gradient = 2·(rev(a) ∗ w)   (only the central n entries are needed)
    rev = a[::-1]
    L = 1
    while L < rev.size + w.size - 1:
        L <<= 1
    rev_f = np.fft.rfft(rev, n=L)
    w_f = np.fft.rfft(w, n=L)
    tmp = np.fft.irfft(rev_f * w_f, n=L)
    grad = 2.0 * tmp[n - 1: n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Adam optimiser on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def adam_optimize(start_a: np.ndarray,
                  S: float,
                  deadline: float,
                  max_iters: int = 10 ** 9,
                  beta_start: float = 2.0,
                  beta_end: float = 12000.0,
                  lr0: float = 0.05,
                  beta1: float = 0.9,
                  beta2: float = 0.999,
                  eps: float = 1e-8) -> tuple[np.ndarray, float]:
    """
    Adam optimisation on a soft‑max‑parametrised vector.
    Returns the best feasible vector (on the simplex) seen and its
    maximal self‑convolution value.
    """
    n = start_a.shape[0]
    delta = 1e-12
    x = np.log(start_a + delta)               # unrestricted parameters

    m = np.zeros_like(x)
    v = np.zeros_like(x)

    best_seq = softmax_projection(x, S)
    best_val = linear_convolution(best_seq).max()

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1

        # current feasible a
        a = softmax_projection(x, S)

        # evaluate current max
        conv = linear_convolution(a)
        cur_max = conv.max()
        if cur_max < best_val:
            best_val = cur_max
            best_seq = a.copy()
            print(f"[Adam] it={it:,} new best max = {best_val:.8f}")

        # schedule for β (exponential increase)
        progress = min(1.0, it / max_iters)
        beta = beta_start * ((beta_end / beta_start) ** progress)

        # gradient of the smooth surrogate
        grad_a = surrogate_gradient(a, beta, conv)

        # chain rule for soft‑max: ∂L/∂x = (diag(a) - a aᵀ / S)·grad_a
        G = np.dot(a, grad_a)                     # scalar ⟨a,grad_a⟩
        grad_x = a * (grad_a - G / S)

        # Adam update (bias‑corrected)
        m = beta1 * m + (1.0 - beta1) * grad_x
        v = beta2 * v + (1.0 - beta2) * (grad_x ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = lr0 / math.sqrt(it)                # simple 1/√t decay
        x -= step * m_hat / (np.sqrt(v_hat) + eps)

        # occasional jitter to avoid plateaus
        if it % 4000 == 0:
            jitter = np.random.randn(n) * (S / n) * 0.001
            x += jitter

    return best_seq, best_val


# ----------------------------------------------------------------------
# Utility – keep the best candidate seen so far
# ----------------------------------------------------------------------
def _update_best(cand: np.ndarray,
                 S: float,
                 best_seq: np.ndarray | None,
                 best_val: float,
                 label: str) -> tuple[np.ndarray, float]:
    """Normalize cand onto the simplex and keep it if it improves the max‑conv."""
    total = cand.sum()
    if total <= 0.0:
        return best_seq, best_val
    cand = cand * (S / total)                     # projection onto Σa = S
    cur_max = linear_convolution(cand).max()
    if cur_max < best_val:
        best_val = cur_max
        best_seq = cand.copy()
        print(f"[{label}] new best max = {best_val:.8f}")
    return best_seq, best_val


# ----------------------------------------------------------------------
# Linear‑programming refinement (classic alternating LP step)
# ----------------------------------------------------------------------
def _build_conv_matrix(f: np.ndarray):
    """
    Build a sparse matrix A such that (A @ g) = f ∗ g (full linear convolution)
    for a fixed left operand f.  Shape: (2·n‑1) × n.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    # each diagonal d (0 ≤ d < n) contains the constant f[d]
    data = [np.full(rows - d, f[d]) for d in range(n)]
    offsets = list(range(n))
    A = diags(data, offsets, shape=(rows, n), format='csr')
    return A


def lp_refine(f: np.ndarray,
              S: float,
              deadline: float,
              mix_factor: float = 0.2,
              max_lp_iters: int = 6) -> tuple[np.ndarray, float]:
    """
    Perform a few alternating LP refinements.
    Each iteration solves
        maximise Σ g_j  s.t. (f ∗ g) ≤ M,
    where M = max(f ∗ f).  The result g is scaled to Σg = S and mixed
    with f: f ← (1‑t)·f + t·g.
    Returns the final f and its maximal self‑convolution.
    """
    if not SCIPY_AVAILABLE:           # fallback – return unchanged
        return f, linear_convolution(f).max()

    n = f.shape[0]
    best_f = f.copy()
    best_val = linear_convolution(best_f).max()

    for it in range(max_lp_iters):
        if time.time() >= deadline - 2.0:
            break

        M = best_val
        A = _build_conv_matrix(best_f)
        b = np.full(2 * n - 1, M)

        # maximise Σ g_j  → minimise −Σ g_j
        c = -np.ones(n)

        # bounds: g_j ≥ 0
        bounds = [(0, None)] * n

        # Solve the LP (highs is fast and works with csr matrices)
        res = linprog(c,
                      A_ub=A,
                      b_ub=b,
                      bounds=bounds,
                      method='highs',
                      options={'presolve': True, 'time_limit': int(deadline - time.time())})

        if not res.success or res.x is None:
            # LP failed – abort further refinements
            break

        g_raw = res.x
        sum_g = g_raw.sum()
        if sum_g <= 0.0:
            break

        # scale to the target sum
        g = g_raw * (S / sum_g)

        # mix and re‑evaluate
        new_f = (1.0 - mix_factor) * best_f + mix_factor * g
        new_val = linear_convolution(new_f).max()

        if new_val < best_val:
            best_val = new_val
            best_f = new_f
            print(f"[LP] iter={it + 1} improved max = {best_val:.8f}")
        else:
            # no improvement – stop early
            break

    return best_f, best_val


# ----------------------------------------------------------------------
# Tiny hill‑climber for final polishing
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               S: float,
               deadline: float) -> np.ndarray:
    """Fine‑grained hill climbing that moves a tiny amount of mass."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = 0.001 * S / n       # base step size

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps

        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[Hill] new best max = {best_max:.8f}")

    return best_seq


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: float = 1000.0,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step‑height sequence minimising evaluate_sequence().
    The routine respects the supplied time budget (default 1000 s) and returns
    the best sequence found (as a plain Python list).
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # safety margin

    # --------------------------------------------------------------
    # Determine problem size (reuse previous if present)
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, int(prev.size))
    else:
        n = 2500
    S = math.sqrt(2.0 * n)                  # target sum Σa = sqrt(2·n)

    best_seq: np.ndarray | None = None
    best_val = float("inf")

    # --------------------------------------------------------------
    # Phase 0 – generate a large pool of analytic/random seeds
    # --------------------------------------------------------------
    # 1. Uniform
    cand = np.full(n, S / n)
    best_seq, best_val = _update_best(cand, S, best_seq, best_val, "uniform")

    # 2. Beta‑type (x^a * (n+0.5‑x)^b)
    x = np.arange(n, dtype=float) + 0.5
    for a in np.linspace(0.2, 6.0, 10):
        for b in np.linspace(0.2, 6.0, 10):
            cand = (x ** a) * ((n + 0.5 - x) ** b)
            best_seq, best_val = _update_best(cand, S, best_seq, best_val,
                                              f"beta a={a:.2f} b={b:.2f}")

    # 3. Cosine‑power family
    for p in np.linspace(0.5, 4.0, 8):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        best_seq, best_val = _update_best(cand, S, best_seq, best_val,
                                          f"cos^p p={p:.2f}")

    # 4. Exponential decays
    for c in np.linspace(0.0005, 0.005, 6):
        cand = np.exp(-c * np.arange(n))
        best_seq, best_val = _update_best(cand, S, best_seq, best_val,
                                          f"exp c={c:.5f}")

    # 5. Dirichlet draws (different concentration parameters)
    for alpha in [0.1, 0.4, 0.8, 2.0, 5.0]:
        cand = np.random.dirichlet([alpha] * n)
        best_seq, best_val = _update_best(cand, S, best_seq, best_val,
                                          f"dirichlet a={alpha}")

    # 6. Random gamma / uniform mixes
    for _ in range(6):
        shape = random.choice([0.2, 0.6, 1.2, 2.0, 4.0])
        cand = np.random.gamma(shape, size=n)
        best_seq, best_val = _update_best(cand, S, best_seq, best_val,
                                          f"gamma shape={shape}")

    # 7. The previous best (if any) – also try its sorted version
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0.0, 1.0, prev.size, endpoint=False)
            xs_new = np.linspace(0.0, 1.0, n, endpoint=False)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev
        best_seq, best_val = _update_best(cand, S, best_seq, best_val,
                                          "prev_raw")
        best_seq, best_val = _update_best(np.sort(cand)[::-1], S,
                                          best_seq, best_val,
                                          "prev_sorted_desc")

    # --------------------------------------------------------------
    # Phase 1 – short Adam runs from a few promising seeds
    # --------------------------------------------------------------
    seeds = []
    if best_seq is not None:
        seeds.append(best_seq)
    # additional random starts
    for _ in range(8):
        seeds.append(np.random.gamma(random.choice([0.3, 0.8, 1.5, 3.0]), size=n))

    for idx, seed_vec in enumerate(seeds):
        if time.time() >= deadline - 30.0:
            break
        run_deadline = min(deadline - 5.0, time.time() + 5.0)
        seq_adam, max_adam = adam_optimize(
            start_a=seed_vec,
            S=S,
            deadline=run_deadline,
            max_iters=22000,
            beta_start=2.0,
            beta_end=8000.0,
            lr0=0.07,
        )
        best_seq, best_val = _update_best(seq_adam, S, best_seq, best_val,
                                          f"adam_short{idx}")

    # --------------------------------------------------------------
    # Phase 2 – long Adam refinement from the current best
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 12.0:
        long_deadline = deadline - 12.0
        seq_adam_long, max_adam_long = adam_optimize(
            start_a=best_seq,
            S=S,
            deadline=long_deadline,
            max_iters=10 ** 9,
            beta_start=2.0,
            beta_end=15000.0,
            lr0=0.05,
        )
        best_seq, best_val = _update_best(seq_adam_long, S,
                                          best_seq, best_val,
                                          "adam_long")

    # --------------------------------------------------------------
    # Phase 3 – linear‑programming refinement (alternating LP)
    # --------------------------------------------------------------
    if (
        best_seq is not None
        and SCIPY_AVAILABLE
        and time.time() < deadline - 6.0
    ):
        lp_deadline = deadline - 6.0
        seq_lp, max_lp = lp_refine(best_seq, S, lp_deadline,
                                   mix_factor=0.2,
                                   max_lp_iters=7)
        best_seq, best_val = _update_best(seq_lp, S, best_seq, best_val,
                                          "lp_refine")

    # --------------------------------------------------------------
    # Phase 4 – final hill‑climber polishing
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline:
        seq_hc = hill_climb(best_seq, S, deadline)
        best_seq, best_val = _update_best(seq_hc, S,
                                          best_seq, best_val,
                                          "hill")

    # --------------------------------------------------------------
    # Final sanity checks & return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, S / n)

    total = best_seq.sum()
    if total > 0:
        best_seq = best_seq * (S / total)
    else:
        best_seq = np.full_like(best_seq, S / n)

    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max = {final_max:.8f}, length = {len(best_seq)}")
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()