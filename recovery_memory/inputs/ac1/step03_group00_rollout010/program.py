"""
Hybrid optimizer for the step‑function score.
================================================

The score returned by ``evaluate_sequence`` (for non‑negative vectors with the
required ℓ¹‑norm) is exactly the maximum value of the self‑convolution.
We therefore minimise ``max(conv(a,a))`` subject to

    a_i ≥ 0 ,   Σ a_i = √(2·n) .

The algorithm works in three phases:

1. **Initialisation** – use the previously found best vector (if any) and
   project it onto the simplex.

2. **LP‑driven improvement** – for the current vector ‑f‑ we solve the linear
   program

        maximise   Σ g_j
        subject to g_j ≥ 0
                   (f * g)_k ≤ M   for all k

   where M = max(f*f).  The LP maximises the ℓ¹‑mass of a feasible
   partner vector g while keeping the convolution bound unchanged.
   After the LP we scale g back to the required ℓ¹‑norm and replace f by a
   convex combination (1‑t)·f + t·g.  The step size t is searched on a
   small grid; the best improvement is kept.  Repeating this step rapidly
   drives the maximal convolution down.

3. **Fine‑tuning** – a few short runs of the smooth surrogate‑gradient
   descent from the previous code, followed by a cheap pair‑wise mass‑transfer
   hill‑climber, polish the solution.

All updates respect the simplex `{x ≥ 0, Σx = √(2·n)}` and the whole routine
stops well before the supplied time budget (default 1000 s).  The best
sequence found is returned as a plain Python list.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags, csr_matrix


# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast linear convolution (full length 2n‑1) using FFT (real)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Gradient descent on the log‑sum‑exp surrogate (same code as before)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) – one convolution."""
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


def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20000,
    beta_start: float = 5.0,
    beta_end: float = 1000.0,
    alpha0: float = 0.5,
    mu: float = 0.9,
):
    """Projected momentum gradient descent on the smooth surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_score = linear_convolution(seq).max()
    last_improve = 0

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_score - 1e-12:
            best_score = cur_max
            best_seq = seq.copy()
            last_improve = it

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        # descent direction, keep zero‑mean to preserve the sum after projection
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        if it % 500 == 0 and it - last_improve > 2000:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:6d} – injected jitter")
    return best_seq, best_score


# ----------------------------------------------------------------------
# Simple hill‑climber (pair‑wise mass transfer)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill climbing on the current best sequence."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_score = linear_convolution(best_seq).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_score:
            best_score = cur
            best_seq = cand
            print(f"[HC] new best = {best_score:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Main optimisation entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises the
    evaluation function.  The algorithm mixes a linear‑programming driven
    improvement step with gradient descent and a final hill‑climber.
    The routine respects the given time budget (default 1000 s) and returns
    the best sequence discovered.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # keep a small safety margin for the final return
    deadline = start_time + budget_s - 0.5

    # ------------------------------------------------------------------
    # Determine problem size – reuse the previous best if available
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        cur = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = cur.size
        print(f"[Init] using existing sequence of length {n}")
    else:
        n = 1800
        cur = np.full(n, 1.0)
        print(f"[Init] no previous sequence – start with length {n}")

    target_sum = math.sqrt(2.0 * n)
    cur = simplex_projection(cur, target_sum)

    # ------------------------------------------------------------------
    # Helper to keep the global best (score == max convolution)
    # ------------------------------------------------------------------
    best_seq = cur.copy()
    best_score = linear_convolution(best_seq).max()
    print(f"[Init] initial score = {best_score:.6f}")

    def maybe_update(candidate: np.ndarray, label: str = ""):
        """Project candidate, compute its score and keep it if better."""
        nonlocal best_seq, best_score
        cand = simplex_projection(candidate, target_sum)
        score = linear_convolution(cand).max()
        if score < best_score - 1e-12:
            best_score = score
            best_seq = cand.copy()
            print(f"[{label}] new best = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – a few random perturbations to obtain a diverse start
    # ------------------------------------------------------------------
    phase1_deadline = deadline - 180.0   # reserve most time for LP/grad phases
    while time.time() < phase1_deadline:
        jitter = 0.02 * np.random.randn(n) * target_sum / n
        cand = best_seq + jitter
        cand = np.maximum(cand, 0.0)
        maybe_update(cand, "rand_perturb")
        if time.time() > phase1_deadline:
            break

    # ------------------------------------------------------------------
    # Phase 2 – LP‑driven improvement loop
    # ------------------------------------------------------------------
    lp_iter = 0
    t_initial = 0.4
    t_min = 0.05
    while time.time() < deadline - 40.0:
        conv = linear_convolution(best_seq)
        M = conv.max()

        # Build the Toeplitz‑like constraint matrix A (sparse)
        # Each row k corresponds to (best_seq * g)_k ≤ M
        f = best_seq
        # data matrix where each row j contains f_j repeated n times
        data = np.broadcast_to(f[:, None], (n, n))
        offsets = np.arange(n)               # 0 … n‑1
        A = diags(data, offsets, shape=(2 * n - 1, n), format="csr")

        # Solve the LP: maximise Σ g_j  (i.e. minimise –Σ g_j)
        c = -np.ones(n)
        b_ub = np.full(2 * n - 1, M)
        bounds = [(0, None)] * n

        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method="highs", options={"presolve": True})
        if not res.success:
            print("[LP] solve failed:", res.message)
            break

        g0 = res.x
        sum_g0 = g0.sum()
        # If LP could not increase the ℓ¹‑mass, stop
        if sum_g0 <= target_sum * 1.001:
            print("[LP] no ℓ¹‑mass improvement (sum_g0 ≈ target)")
            break

        # Scale back to the required ℓ¹‑norm
        scale = target_sum / sum_g0
        g = g0 * scale

        # Try a few mixing factors and keep the best improvement
        best_local_seq = best_seq
        best_local_score = best_score
        t = t_initial
        while t >= t_min:
            cand = (1.0 - t) * best_seq + t * g
            cand = simplex_projection(cand, target_sum)
            score = linear_convolution(cand).max()
            if score < best_local_score - 1e-12:
                best_local_score = score
                best_local_seq = cand.copy()
            t *= 0.75     # geometrically shrink the step size

        if best_local_score < best_score - 1e-12:
            best_score = best_local_score
            best_seq = best_local_seq.copy()
            print(f"[LP] iter {lp_iter:3d} – improved score = {best_score:.6f}")
        else:
            # no improvement – reduce the step size for the next outer iteration
            t_initial = max(t_min, t_initial * 0.8)

        lp_iter += 1

    # ------------------------------------------------------------------
    # Phase 3 – short bursts of smooth surrogate gradient descent
    # ------------------------------------------------------------------
    remaining = deadline - time.time()
    if remaining > 12.0:
        gd_deadline = time.time() + remaining - 8.0
        while time.time() < gd_deadline:
            # random start respecting the simplex
            start = np.random.rand(n)
            start = start * target_sum / start.sum()
            slice_end = time.time() + min(12.0, gd_deadline - time.time())
            seq_gd, _ = gradient_descent(
                start,
                target_sum,
                slice_end,
                max_iters=12000,
                beta_start=5.0,
                beta_end=800.0,
                alpha0=0.6,
                mu=0.9,
            )
            maybe_update(seq_gd, "GD")
            # also try the monotone rearrangement
            sorted_desc = np.sort(seq_gd)[::-1]
            maybe_update(sorted_desc, "GD‑sorted")
            if time.time() > gd_deadline:
                break

    # ------------------------------------------------------------------
    # Phase 4 – final cheap hill‑climber
    # ------------------------------------------------------------------
    final_seq = hill_climb(best_seq, target_sum, deadline)
    if final_seq is not None:
        maybe_update(final_seq, "HC‑final")
        best_seq = final_seq

    # ------------------------------------------------------------------
    # Return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    print(f"Search finished – best score = {best_score:.6f} – length = {len(best_seq)}")
    return best_seq.tolist()