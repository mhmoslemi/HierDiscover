"""
Propose a step‑function sequence that minimizes `evaluate_sequence`.

Algorithm
---------
1. **Length selection** – test a handful of nearby lengths with a cheap
   exponential‑decay start and keep the most promising length.
2. **Adam optimisation** – minimise a smooth log‑sum‑exp surrogate of the
   max‑convolution while staying on the probability simplex (fixed L1 sum
   √(2 n)).  The optimiser works in the log‑domain and uses an exponential
   temperature schedule (β from ~5 to 2·10⁵).
3. **Hill‑climbing** – cheap pairwise mass transfers improve the solution
   until time runs out.
4. **LP refinement** – given the current sequence `f`, solve a linear
   program that maximises Σ g under the constraint `f * g ≤ max(f*f)`.
   The LP solution `g` is projected back onto the simplex and, if it
   improves the objective, replaces the current best.
5. **Post‑processing** – try several inexpensive transforms
   (sorting, symmetrising, smoothing, power‑law) and keep any improvement.
6. **Time management** – the whole search respects the global 1000 s budget;
   each stage only runs while enough time remains.

The code is self‑contained, uses only `numpy`, `scipy.optimize.linprog`,
and the already‑imported `evaluate_sequence`.  The best sequence is stored
in the global variable `height_sequence_1` for warm‑starts in subsequent runs.
"""

import math
import random
import time
import numpy as np
from numpy.fft import rfft, irfft
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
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
# Fast full linear convolution via real FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x (real FFT, returns length 2*n‑1)."""
    n = x.shape[0]
    m = 2 * n
    fx = rfft(x, n=m)
    conv = irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast objective (max of auto‑convolution) – assumes sum is already √(2 n)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return the maximal entry of the auto‑convolution of seq."""
    if seq.size == 0:
        return np.inf
    sum_a = seq.sum()
    if sum_a <= 0.0:
        return np.inf
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Surrogate gradient (log‑sum‑exp) – approximates sub‑gradient of max
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """
    Compute ∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using a single convolution.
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
    m = 2 * n
    fw = rfft(w, n=m)
    frev = rfft(rev, n=m)
    tmp = irfft(fw * frev, n=m)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Adam optimiser on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def adam_optimize(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 60000,
    beta_start: float = 5.0,
    beta_end: float = 200000.0,
    lr0: float = 0.2,
) -> tuple[np.ndarray, float]:
    """
    Optimise a sequence with Adam on the log‑sum‑exp surrogate.
    Returns the best sequence found and its max‑convolution value.
    """
    eps_log = 1e-12
    y = np.log(np.maximum(init_seq, eps_log))
    m = np.zeros_like(y)
    v = np.zeros_like(y)
    beta1 = 0.9
    beta2 = 0.999
    eps_adam = 1e-8

    best_seq = None
    best_val = np.inf

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        a = np.exp(y)
        sum_a = a.sum()
        if sum_a == 0.0:
            a = np.full_like(a, target_sum / a.size)
            sum_a = target_sum
        a_scaled = a * (target_sum / sum_a)

        conv = linear_convolution(a_scaled)
        cur_val = conv.max()
        if cur_val < best_val:
            best_val = cur_val
            best_seq = a_scaled.copy()

        t = it / max_iters
        beta = beta_start * (beta_end / beta_start) ** t

        grad_a = surrogate_gradient(a_scaled, beta, conv)

        weighted_average = np.dot(grad_a, a_scaled) / target_sum
        grad_y = a_scaled * (grad_a - weighted_average)

        m = beta1 * m + (1.0 - beta1) * grad_y
        v = beta2 * v + (1.0 - beta2) * (grad_y ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        lr_t = lr0 / math.sqrt(it)
        y -= lr_t * m_hat / (np.sqrt(v_hat) + eps_adam)
        y = np.clip(y, -25.0, 25.0)

    if best_seq is None:
        best_seq = simplex_projection(init_seq, target_sum)
        best_val = fast_score(best_seq)

    return best_seq, best_val


# ----------------------------------------------------------------------
# Simple hill‑climber (pairwise mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill‑climbing on the current best sequence."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = fast_score(best_seq)

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue

        remaining = deadline - time.time()
        base_eps = 0.003 * target_sum / n
        if random.random() < 0.3:
            eps = min(0.01 * target_sum / n, 0.5 * best_seq[i])
        else:
            eps = min(base_eps, 0.5 * best_seq[i])

        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps

        cur_max = fast_score(cand)
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")

    return best_seq


# ----------------------------------------------------------------------
# Post‑process helpers
# ----------------------------------------------------------------------
def smooth_sequence(seq: np.ndarray, target_sum: float, times: int = 2) -> np.ndarray:
    """Apply a 3‑point smoothing kernel a few times, re‑project each iteration."""
    kernel = np.array([0.25, 0.5, 0.25])
    cur = seq.copy()
    for _ in range(times):
        cur = np.convolve(cur, kernel, mode="same")
        cur = simplex_projection(cur, target_sum)
    return cur


# ----------------------------------------------------------------------
# Linear‑programming refinement
# ----------------------------------------------------------------------
def lp_improve(seq: np.ndarray, target_sum: float, max_conv: float) -> tuple[np.ndarray, float]:
    """
    Solve
        max   Σ g_j
        s.t.  (seq * g)_k ≤ max_conv   for all k
              g_j ≥ 0
    and project the result onto the simplex.
    Returns the projected candidate and its fast score.
    """
    n = seq.shape[0]
    rows = 2 * n - 1

    # Build the convolution matrix A such that (A @ g)_k = (seq * g)_k
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j:j + n, j] = seq

    c = -np.ones(n)                     # minimize -sum(g)  => maximize sum(g)
    b_ub = np.full(rows, max_conv)      # upper bound for each convolution entry
    bounds = [(0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        # LP failed – fall back to original sequence
        return seq, max_conv

    g = res.x
    # Project onto the simplex to enforce the L1 constraint exactly
    g_proj = simplex_projection(g, target_sum)
    val = fast_score(g_proj)
    return g_proj, val


# ----------------------------------------------------------------------
# Optimise a single length (coordinates the above stages)
# ----------------------------------------------------------------------
def optimise_length(
    n: int,
    init_seq: np.ndarray | None,
    deadline: float,
) -> tuple[np.ndarray, float]:
    """
    Optimise a sequence of length n within the remaining time.
    Returns the best sequence and its max‑convolution value.
    """
    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Initialise
    # ------------------------------------------------------------------
    if init_seq is not None:
        seq0 = simplex_projection(np.asarray(init_seq, dtype=float), target_sum)
    else:
        # Exponential decay gives a decent deterministic start
        seq0 = np.exp(-np.arange(n) / (n * 0.25))
        seq0 = simplex_projection(seq0, target_sum)

    best_seq = seq0.copy()
    best_val = fast_score(best_seq)

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------
    while time.time() < deadline - 2.0:
        # ---------- Adam ----------
        slice_deadline = time.time() + min(20.0, deadline - time.time() - 2.0)
        seq_adam, val_adam = adam_optimize(
            init_seq=best_seq,
            target_sum=target_sum,
            deadline=slice_deadline,
            max_iters=50000,
            beta_start=5.0,
            beta_end=200000.0,
            lr0=0.25,
        )
        if val_adam < best_val:
            best_seq, best_val = seq_adam, val_adam
            print(f"[Adam] new best max = {best_val:.6f}")

        # ---------- Hill‑climb ----------
        hc_deadline = slice_deadline - 0.5
        if time.time() < hc_deadline:
            seq_hc = hill_climb(best_seq, target_sum, hc_deadline)
            val_hc = fast_score(seq_hc)
            if val_hc < best_val:
                best_seq, best_val = seq_hc, val_hc
                print(f"[HC] new best max = {best_val:.6f}")

        # ---------- LP refinement (skip for very large n) ----------
        if n <= 2500 and time.time() < deadline - 5.0:
            seq_lp, val_lp = lp_improve(best_seq, target_sum, best_val)
            if val_lp < best_val:
                best_seq, best_val = seq_lp, val_lp
                print(f"[LP] new best max = {best_val:.6f}")

        # ---------- Post‑processing ----------
        candidates = [best_seq]

        # descending order
        candidates.append(np.sort(best_seq)[::-1])

        # symmetrise
        candidates.append((best_seq + best_seq[::-1]) / 2.0)

        # smoothing
        candidates.append(smooth_sequence(best_seq, target_sum, times=1))

        # power‑law transforms
        for p in (0.5, 2.0, 0.33, 3.0):
            tr = np.power(best_seq, p)
            tr = simplex_projection(tr, target_sum)
            candidates.append(tr)

        for cand in candidates:
            val = fast_score(cand)
            if val < best_val - 1e-12:
                best_seq, best_val = cand, val
                print(f"[Post] improved best max = {best_val:.6f}")

    return best_seq, best_val


# ----------------------------------------------------------------------
# Entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence` within the allotted time budget.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # small safety margin

    # ------------------------------------------------------------------
    # Warm‑start handling
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        n_start = len(globals()["height_sequence_1"])
        prev_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
    else:
        n_start = 2000
        prev_seq = None

    # ------------------------------------------------------------------
    # Quick length exploration (≈30 s or 30 % of the budget, whichever is smaller)
    # ------------------------------------------------------------------
    explore_deadline = start_time + min(30.0, budget_s / 3.0)
    lengths = [
        max(50, n_start - 200),
        n_start,
        n_start + 200,
        n_start + 500,
        n_start + 1000,
    ]
    lengths = [int(min(5000, max(50, l))) for l in lengths]
    lengths = sorted(set(lengths))

    best_n = n_start
    best_seq = prev_seq
    best_val = np.inf

    print("\n=== Length exploration ===")
    for n in lengths:
        if time.time() >= explore_deadline:
            break
        target_sum = math.sqrt(2.0 * n)
        # deterministic start: exponential decay
        shape = np.exp(-np.arange(n) / (n * 0.30))
        seq0 = simplex_projection(shape, target_sum)
        val = fast_score(seq0)
        print(f"[Explore] length {n:4d} → fast score {val:.6f}")
        if val < best_val:
            best_val = val
            best_n = n
            best_seq = seq0.copy()

    # ------------------------------------------------------------------
    # Main optimisation on the chosen length
    # ------------------------------------------------------------------
    print(f"\n=== Optimising length n = {best_n} ===")
    seq_best, score_best = optimise_length(best_n, best_seq, deadline)

    # Final projection & clipping (safety against possible numerical drift)
    target_sum = math.sqrt(2.0 * best_n)
    seq_best = simplex_projection(seq_best, target_sum)
    seq_best = np.clip(seq_best, 0.0, 1000.0)

    # True evaluation (includes internal clipping performed by the provided function)
    try:
        true_score = evaluate_sequence(seq_best.tolist())
    except Exception as e:
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", e)

    print(
        f"\nSearch finished – best fast score = {score_best:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {best_n}"
    )

    # Export the sequence for possible reuse in later runs
    globals()["height_sequence_1"] = seq_best.tolist()
    return seq_best.tolist()