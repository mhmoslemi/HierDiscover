"""
Propose a low‑score step‑function.

The algorithm follows four stages:

1. **Initialisation** – start from the previous best (if any) or from a
   simple piecewise‑constant shape, normalised so that
   Σa_i = sqrt(2·n).

2. **LP‑driven improvement** – given a current f, solve the linear program
   max Σg_j   s.t.   f * g ≤ M,  g ≥ 0,
   where M = max(f*f).  The optimal g is rescaled to the required sum
   and mixed with f (several mixing ratios are tried).  This step is
   repeated a few times.

3. **Fast simulated‑annealing** – perform many tiny mass‑transfer moves.
   The convolution is updated explicitly with O(n) slices, so millions
   of moves can be evaluated quickly.  Acceptance follows a simple
   annealing schedule.

4. **Refinement** – a few iterations of the projected‑gradient method
   from the original code, followed by a cheap hill‑climber.

All phases respect the global time budget (default 1000 s) and the
final sequence is projected onto the simplex and clipped to the limits
used by ``evaluate_sequence``.  The routine returns the best sequence
found.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Simplex projection (used at the very end)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]               # descending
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
# Fast full linear convolution using real FFT (length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Scale‑invariant score used during the search
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    n = len(seq)
    sum_a = np.sum(seq)
    if sum_a <= 0.0:
        return np.inf
    conv = linear_convolution(seq)
    max_b = conv.max()
    return 2.0 * n * max_b / (sum_a * sum_a)


# ----------------------------------------------------------------------
# Build sparse convolution matrix T_f such that T_f @ g = f * g
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> sp.csc_matrix:
    n = f.shape[0]
    # each diagonal k (offset k) contains the constant f[k]
    # for offset k the diagonal has length n (since 2n‑1‑k ≥ n)
    diags = [np.full(n, val, dtype=np.float64) for val in f]
    offsets = np.arange(n)                     # 0 … n‑1
    T = sp.diags(diagonals=diags, offsets=offsets,
                 shape=(2 * n - 1, n), format='csc')
    return T


# ----------------------------------------------------------------------
# Linear‑programming step: maximise Σg subject to f*g ≤ M, g ≥ 0,
# then rescale to the target sum.
# ----------------------------------------------------------------------
def lp_step(f: np.ndarray, M: float, target_sum: float):
    n = f.shape[0]
    A = build_conv_matrix(f)
    b = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)          # maximise Σg  ⇔ minimise –Σg
    bounds = [(0.0, None)] * n
    # ``highs`` accepts sparse A_ub
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                  method='highs', options={'presolve': True})
    if not res.success:
        return None
    g0 = res.x
    s0 = g0.sum()
    if s0 <= 0.0:
        return None
    g = g0 * (target_sum / s0)                 # rescale to the required sum
    return g


# ----------------------------------------------------------------------
# Projected gradient descent on the log‑sum‑exp surrogate (same as
# the original implementation, slightly tuned).
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float,
                       conv: np.ndarray = None) -> np.ndarray:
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
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


def gradient_descent(init_seq: np.ndarray, target_sum: float,
                     deadline: float, max_iters: int = 15000,
                     beta_start: float = 5.0,
                     beta_end: float = 3000.0,
                     alpha0: float = 0.7,
                     mu: float = 0.9):
    """Projected gradient descent on the smooth surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    conv = linear_convolution(seq)
    best_max = conv.max()
    best_seq = seq.copy()
    last_improve = 0

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
            last_improve = it

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

        if it % 800 == 0 and it - last_improve > 2000:
            eps = 0.0008 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:5d} – injected jitter")
    return best_seq, best_max


# ----------------------------------------------------------------------
# Very fast simulated annealing using explicit O(n) delta updates.
# ----------------------------------------------------------------------
def fast_simulated_annealing(seq: np.ndarray, target_sum: float,
                             deadline: float,
                             init_temp_frac: float = 0.02,
                             min_temp_frac: float = 1e-5,
                             cooling: float = 0.9995):
    """Mass‑transfer SA with O(n) convolution updates."""
    n = seq.shape[0]
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    # temperature is a fraction of the current max value
    temp = init_temp_frac * cur_max
    min_temp = min_temp_frac * cur_max
    # step size (absolute mass to move)
    eps = 0.001 * target_sum / n

    while time.time() < deadline and temp > min_temp:
        i, j = np.random.randint(0, n, size=2)
        if i == j or seq[i] <= 0.0:
            continue
        delta = min(eps, seq[i]) * np.random.rand()  # random fraction up to eps
        if delta <= 0.0:
            continue

        # build the convolution delta (linear part)
        delta_arr = np.zeros_like(conv)
        # subtraction from position i
        delta_arr[i:i + n] -= 2.0 * delta * seq
        # addition to position j
        delta_arr[j:j + n] += 2.0 * delta * seq
        # quadratic correction (tiny)
        delta_sq = delta * delta
        delta_arr[2 * i] += delta_sq
        delta_arr[2 * j] += delta_sq
        k = i + j
        delta_arr[k] -= 2.0 * delta_sq

        new_conv = conv + delta_arr
        new_max = new_conv.max()

        # Metropolis acceptance
        accept = False
        if new_max < cur_max:
            accept = True
        else:
            if np.random.rand() < math.exp(-(new_max - cur_max) / temp):
                accept = True

        if accept:
            seq[i] -= delta
            seq[j] += delta
            conv = new_conv
            cur_max = new_max
            if cur_max < best_max:
                best_max = cur_max
                best_seq = seq.copy()
                # print(f"[SA] new best max = {best_max:.6f}")
        # cool down
        temp *= cooling

    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple hill‑climber (local mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Tiny mass‑transfer hill climbing; keeps sum invariant."""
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
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects a 1000 s budget and
    returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5     # small safety margin

    # ------------------------------------------------------------------
    # Choose length
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        n = len(globals()["height_sequence_1"])
        print(f"Using previous length n = {n}")
    else:
        n = 2000
        print(f"No previous sequence – using default length n = {n}")

    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Initialise a feasible sequence
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals() and len(height_sequence_1) == n:
        f = np.asarray(globals()["height_sequence_1"], dtype=float)
        f = np.clip(f, 0.0, 1000.0)
        f = f * (target_sum / f.sum())
        print("[Init] Using previous best as start")
    else:
        # simple piecewise‑constant shape (large block at the beginning)
        outer_frac = 0.06
        outer_sz = max(1, int(round(outer_frac * n)))
        inner_sz = n - outer_sz
        mass = 0.75                      # proportion of total mass in the block
        outer_val = mass * target_sum / outer_sz
        inner_val = (1.0 - mass) * target_sum / inner_sz
        f = np.full(n, inner_val, dtype=np.float64)
        f[:outer_sz] = outer_val
        print("[Init] Piecewise‑constant start constructed")

    f = np.clip(f, 0.0, 1000.0)
    f = f * (target_sum / f.sum())
    best_seq = f.copy()
    best_score = fast_score(best_seq)
    print(f"[Init] Fast score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – LP‑driven improvement (few iterations)
    # ------------------------------------------------------------------
    while time.time() < deadline - 30.0:
        conv = linear_convolution(best_seq)
        M = conv.max()
        g = lp_step(best_seq, M, target_sum)
        if g is None:
            break
        improved = False
        # try a few mixing ratios
        for t in (0.3, 0.5, 0.7):
            cand = (1.0 - t) * best_seq + t * g
            cand = np.clip(cand, 0.0, 1000.0)
            cand_score = fast_score(cand)
            if cand_score < best_score - 1e-12:
                best_seq = cand
                best_score = cand_score
                improved = True
                print(f"[LP mix t={t:.1f}] improved fast score = {best_score:.6f}")
                # after a successful mix we break to recompute M
                break
        if not improved:
            # no improvement for any mixing coefficient – stop LP phase
            break

    # ------------------------------------------------------------------
    # Phase 2 – Fast simulated annealing (mass transfers)
    # ------------------------------------------------------------------
    if time.time() < deadline - 20.0:
        sa_deadline = deadline - 10.0
        seq_sa, max_sa = fast_simulated_annealing(best_seq, target_sum, sa_deadline)
        score_sa = fast_score(seq_sa)
        if score_sa < best_score - 1e-12:
            best_seq = seq_sa
            best_score = score_sa
            print(f"[SA] improved fast score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – Projected gradient descent on a smooth surrogate
    # ------------------------------------------------------------------
    if time.time() < deadline - 8.0:
        gd_deadline = deadline - 4.0
        seq_gd, _ = gradient_descent(
            init_seq=best_seq,
            target_sum=target_sum,
            deadline=gd_deadline,
            max_iters=20000,
            beta_start=5.0,
            beta_end=4000.0,
            alpha0=0.8,
            mu=0.9,
        )
        score_gd = fast_score(seq_gd)
        if score_gd < best_score - 1e-12:
            best_seq = seq_gd
            best_score = score_gd
            print(f"[GD] improved fast score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – Cheap hill‑climber for final polishing
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        score_hc = fast_score(seq_hc)
        if score_hc < best_score - 1e-12:
            best_seq = seq_hc
            best_score = score_hc
            print(f"[HC] final fast score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection & clipping
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    best_seq = np.clip(best_seq, 0.0, 1000.0)

    # ------------------------------------------------------------------
    # Compute the true score using the provided evaluator
    # ------------------------------------------------------------------
    true_score = None
    try:
        true_score = evaluate_sequence(best_seq.tolist())
    except Exception:
        pass

    print(
        f"\nSearch finished – best fast score = {best_score:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {n}"
    )
    return best_seq.tolist()