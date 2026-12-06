"""
Improved step‑function optimiser.

The algorithm consists of the following stages:

1. **Fast length scan** – evaluate a few classic analytic families for a
   handful of candidate lengths.  The three lengths with the lowest
   fast score (max‑convolution) are selected for deep optimisation.

2. **Partner‑vector LP refinement** – repeatedly solve a small linear
   programme (via ``scipy.optimize.linprog``) that finds a “partner”
   vector g satisfying f∗g ≤ M (M = max(f∗f)).  A convex combination
   (1‑t)f + t g reduces the peak.  Several iterations are performed.

3. **Adam‑based surrogate optimisation** – minimise a smooth
   log‑sum‑exp surrogate of the max‑convolution using the Adam optimiser.
   This quickly drives the peak down while respecting the simplex
   constraint.

4. **Sub‑gradient polish** – a few iterations of true sub‑gradient
   descent on the (non‑smooth) max‑convolution tighten the bound
   further.

5. **Multi‑scale hill‑climbing** – random mass transfers with a
   decreasing ε‑schedule provide a cheap local search.

6. **Final fine‑tuning** – one last round of hill‑climbing until the
   time budget expires.

All steps respect the simplex {x≥0, Σx = √(2 n)} and the
0 ≤ x ≤ 1000 clipping required by ``evaluate_sequence``.
The routine respects the 1000 s budget and returns the best sequence
found.
"""

import math
import random
import time
import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Simplex projection (Wang & Carreira‑Perpiñán, 2013)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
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
# Linear convolution via real FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Log‑sum‑exp surrogate gradient
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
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
    m = 2 * n
    fw = np.fft.rfft(w, n=m)
    frev = np.fft.rfft(rev, n=m)
    tmp = np.fft.irfft(fw * frev, n=m)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Adam optimiser on the surrogate
# ----------------------------------------------------------------------
def adam_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 60000,
    beta_start: float = 10.0,
    beta_end: float = 10000.0,
    lr: float = 0.2,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    m = np.zeros_like(seq)
    v = np.zeros_like(seq)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        conv = linear_convolution(seq)
        grad = surrogate_gradient(seq, beta, conv)

        # Adam updates
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)
        m_hat = m / (1 - beta1 ** it)
        v_hat = v / (1 - beta2 ** it)

        step = lr / (np.sqrt(v_hat) + eps)
        seq = seq - step * m_hat
        seq = np.maximum(seq, 0.0)
        seq = simplex_projection(seq, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20000,
    step0: float = 0.05,
    decay: float = 0.999,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    step = step0
    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        M = conv.max()
        # active set (allow tiny tolerance)
        w = (conv >= M - 1e-12).astype(float)

        # window sums of w of length n
        prefix = np.concatenate(([0.0], np.cumsum(w)))
        window_sums = prefix[n:] - prefix[:n]  # length n
        grad = 2.0 * seq * window_sums

        seq = seq - step * grad
        seq = np.maximum(seq, 0.0)
        seq = simplex_projection(seq, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        step *= decay

    return best_seq, best_max


# ----------------------------------------------------------------------
# Linear programme partner‑vector step (uses scipy.linprog)
# ----------------------------------------------------------------------
def lp_partner_step(f: np.ndarray, target_sum: float, cur_M: float, t: float = 0.3):
    n = f.shape[0]

    # build convolution matrix A (size (2n‑1)×n)
    col = np.concatenate([f, np.zeros(n - 1)])
    row = np.concatenate([f[:1], np.zeros(n - 1)])
    A = toeplitz(col, row)[: 2 * n - 1, :]

    # linear programme: maximise ∑g  ⇔ minimise −∑g
    c = -np.ones(n)
    b = np.full(2 * n - 1, cur_M)
    bounds = [(0.0, None) for _ in range(n)]
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs", options={"presolve": True})
    if not res.success or res.x is None:
        return None, cur_M

    g = np.maximum(res.x, 0.0)
    s = g.sum()
    if s <= 0.0:
        return None, cur_M
    # scale to target sum
    g = g * (target_sum / s)
    # convex combination
    new_f = (1 - t) * f + t * g
    new_f = simplex_projection(new_f, target_sum)
    new_M = linear_convolution(new_f).max()
    return new_f, new_M


# ----------------------------------------------------------------------
# Hill‑climbing with decreasing ε
# ----------------------------------------------------------------------
def multi_epsilon_hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps_factors = [0.02, 0.01, 0.005, 0.001, 0.0005, 0.0001]

    for factor in eps_factors:
        eps = factor * target_sum / n
        while time.time() < deadline - 0.5:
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
    return best_seq


# ----------------------------------------------------------------------
# Fast score (max‑convolution) – used during search
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    if seq.size == 0:
        return np.inf
    if seq.sum() <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Analytic families for quick scanning
# ----------------------------------------------------------------------
def generate_basic_families(n: int, target_sum: float):
    i = np.arange(n)

    # Uniform
    yield np.ones(n), "uniform"

    # Half‑sine
    yield np.sin(np.pi * (i + 0.5) / n), "half_sine"

    # Raised‑cosine
    yield 0.5 - 0.5 * np.cos(np.pi * (i + 0.5) / n), "raised_cosine"

    # Parabola (inverted)
    parab = 1.0 - ((2.0 * i / (n - 1) - 1.0) ** 2)
    parab = np.maximum(parab, 0.0)
    yield parab, "parabola"

    # Triangular (tent)
    tri = 1.0 - np.abs(2.0 * i / (n - 1) - 1.0)
    yield tri, "triangular"

    # Exponential decreasing
    r = 0.92
    exp_dec = r ** i
    yield exp_dec, f"exp_dec r={r}"

    # Power‑law decreasing
    p = 1.3
    pow_dec = 1.0 / ((i + 1) ** p)
    yield pow_dec, f"pow_dec p={p}"

    # Dirichlet draws (α = 0.3, 0.6, 1.0)
    for alpha in (0.3, 0.6, 1.0):
        d = np.random.dirichlet([alpha] * n) * target_sum
        yield d, f"dirichlet α={alpha}"

    # Previous best for this length
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if len(prev) == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # ------------------------------------------------------------------
    # 1️⃣  Choose candidate lengths
    # ------------------------------------------------------------------
    candidate_lengths = [800, 1200, 1600, 2000, 2400, 2800, 3200]
    if "height_sequence_1" in globals():
        candidate_lengths.append(len(globals()["height_sequence_1"]))
    candidate_lengths = sorted(set(candidate_lengths))

    # ------------------------------------------------------------------
    # 2️⃣  Quick scan of lengths (≈30 s)
    # ------------------------------------------------------------------
    scan_deadline = min(deadline - 5.0, start_time + 30.0)
    best_per_len = {}
    for n in candidate_lengths:
        if time.time() >= scan_deadline:
            break
        target_sum = math.sqrt(2.0 * n)
        best_seq = None
        best_val = np.inf
        for raw, label in generate_basic_families(n, target_sum):
            if time.time() >= scan_deadline:
                break
            cand = np.clip(raw, 0.0, 1000.0)
            cand = simplex_projection(cand, target_sum)
            val = fast_score(cand)
            if val < best_val:
                best_val = val
                best_seq = cand.copy()
                print(f"[scan n={n:4d} {label:12s}] fast score = {val:.6f}")
        if best_seq is not None:
            best_per_len[n] = (best_seq, best_val)

    # If nothing was evaluated (unlikely), fall back to a modest length
    if not best_per_len:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        best_seq = simplex_projection(np.ones(n), target_sum)
        best_per_len[n] = (best_seq, fast_score(best_seq))

    # ------------------------------------------------------------------
    # 3️⃣  Pick the top three lengths for deep optimisation
    # ------------------------------------------------------------------
    sorted_lens = sorted(best_per_len.items(), key=lambda kv: kv[1][1])
    top_lengths = [item[0] for item in sorted_lens[:3]]
    print("\n=== Selected lengths for deep search ===")
    for n in top_lengths:
        print(f"  n={n}, initial fast score = {best_per_len[n][1]:.6f}")

    # ------------------------------------------------------------------
    # 4️⃣  Deep optimisation on each selected length
    # ------------------------------------------------------------------
    global_best_seq = None
    global_best_score = np.inf
    remaining_lengths = len(top_lengths)

    for n in top_lengths:
        if time.time() >= deadline - 2.0:
            break
        # Allocate roughly equal remaining time per length
        time_left = deadline - time.time() - 2.0
        alloc = time_left / remaining_lengths
        slice_deadline = time.time() + alloc
        remaining_lengths -= 1

        target_sum = math.sqrt(2.0 * n)
        seq, _ = best_per_len[n]   # start from the best family for this n

        print(f"\n--- Optimising length n={n} (time budget ≈ {alloc:.1f}s) ---")
        # --------------------------------------------------------------
        # Phase A – LP partner refinement (up to 7 iterations)
        # --------------------------------------------------------------
        cur_seq = seq.copy()
        cur_M = linear_convolution(cur_seq).max()
        for lp_it in range(7):
            if time.time() >= slice_deadline - 2.0:
                break
            new_seq, new_M = lp_partner_step(cur_seq, target_sum, cur_M, t=0.3)
            if new_seq is None or new_M >= cur_M - 1e-12:
                break
            cur_seq, cur_M = new_seq, new_M
            print(f"[LP {lp_it+1}] max = {cur_M:.6f}")

        # --------------------------------------------------------------
        # Phase B – Adam optimiser on the log‑sum‑exp surrogate
        # --------------------------------------------------------------
        adam_deadline = time.time() + min(alloc * 0.45, 180.0)
        cur_seq, cur_M = adam_descent(
            init_seq=cur_seq,
            target_sum=target_sum,
            deadline=adam_deadline,
            max_iters=60000,
            beta_start=10.0,
            beta_end=10000.0,
            lr=0.2,
        )
        cur_M = linear_convolution(cur_seq).max()
        print(f"[Adam] max after Adam = {cur_M:.6f}")

        # --------------------------------------------------------------
        # Phase C – Sub‑gradient polish
        # --------------------------------------------------------------
        sub_deadline = time.time() + min(alloc * 0.20, 120.0)
        cur_seq, cur_M = subgradient_descent(
            init_seq=cur_seq,
            target_sum=target_sum,
            deadline=sub_deadline,
            max_iters=20000,
            step0=0.05,
            decay=0.999,
        )
        cur_M = linear_convolution(cur_seq).max()
        print(f"[SubGrad] max after sub‑gradient = {cur_M:.6f}")

        # --------------------------------------------------------------
        # Phase D – Multi‑scale hill climbing
        # --------------------------------------------------------------
        hc_deadline = min(deadline - 1.0, time.time() + alloc * 0.30)
        cur_seq = multi_epsilon_hill_climb(cur_seq, target_sum, hc_deadline)
        cur_M = linear_convolution(cur_seq).max()
        print(f"[HC] max after hill‑climb = {cur_M:.6f}")

        # --------------------------------------------------------------
        # Record if this length beats the global best
        # --------------------------------------------------------------
        if cur_M < global_best_score:
            global_best_score = cur_M
            global_best_seq = cur_seq.copy()
            print(f"*** New global best (n={n}) → {global_best_score:.6f}")

    # ------------------------------------------------------------------
    # 5️⃣  Final fine‑tuning on the global best (if time permits)
    # ------------------------------------------------------------------
    if global_best_seq is not None and time.time() < deadline - 0.5:
        n = len(global_best_seq)
        target_sum = math.sqrt(2.0 * n)
        final_deadline = deadline - 0.2
        global_best_seq = multi_epsilon_hill_climb(global_best_seq, target_sum, final_deadline)
        global_best_score = fast_score(global_best_seq)
        print(f"[Final HC] final max = {global_best_score:.6f}")

    # ------------------------------------------------------------------
    # 6️⃣  Final safety projection & clipping
    # ------------------------------------------------------------------
    if global_best_seq is None:
        # fallback: uniform distribution of modest length
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        global_best_seq = simplex_projection(np.ones(n), target_sum)

    target_sum = math.sqrt(2.0 * len(global_best_seq))
    global_best_seq = simplex_projection(global_best_seq, target_sum)
    global_best_seq = np.clip(global_best_seq, 0.0, 1000.0)

    # ------------------------------------------------------------------
    # 7️⃣  Compute true score via the provided evaluator (optional)
    # ------------------------------------------------------------------
    try:
        true_score = evaluate_sequence(global_best_seq.tolist())
    except Exception as exc:
        true_score = None
        print("Warning: evaluate_sequence raised:", exc)

    print(
        f"\nSearch finished – best fast score = {global_best_score:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {len(global_best_seq)}"
    )
    return global_best_seq.tolist()