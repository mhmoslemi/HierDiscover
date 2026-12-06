"""
Propose a low‑score non‑negative step function.

The algorithm starts from the best known construction (if available) or from a
simple uniform guess.  It first runs a projected gradient descent on a smooth
log‑sum‑exp surrogate of the max‑convolution (exactly as in the reference
implementation).  Afterwards an LP‑based “direction‑finding” step is applied:
for the current sequence f we solve a linear program that maximises ∑g_j
subject to the linear constraints (f * g)_k ≤ M, where M is the present
maximum of f*f.  The resulting g is mixed with f (convex combination) and the
joint sequence is projected back onto the simplex.  Repeating this step
typically reduces the peak of the convolution.  Finally a cheap hill‑climber
performs tiny mass‑transfer moves.  All stages respect the global time budget
(≈1000 s) and the final sequence is clipped to the allowed range before being
returned.
"""

import math
import random
import time
import numpy as np
import scipy.optimize
import scipy.sparse

# ----------------------------------------------------------------------
# Projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project a vector onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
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
# Fast linear convolution (full length 2n‑1) using FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x (real FFT, returns length 2n‑1)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient of (1/β)·log Σ exp(β·(a*a))
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """Gradient of the log‑sum‑exp surrogate of max(a*a)."""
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
    # derivative of a*a_k = Σ_i a_i a_{k-i}
    rev = a[::-1]
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected gradient descent on the surrogate.
# Returns best raw vector (still on the simplex) and its max‑convolution.
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 25000,
    beta_start: float = 5.0,
    beta_end: float = 3000.0,
    alpha0: float = 0.7,
    mu: float = 0.9,
):
    """Projected GD on the log‑sum‑exp surrogate of max(a*a)."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()
    last_improve = 0

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-14:
            best_max = cur_max
            best_seq = seq.copy()
            last_improve = it

        # anneal β linearly
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()        # keep sum unchanged
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

        # occasional jitter if stuck
        if it % 600 == 0 and it - last_improve > 2500:
            eps = 0.0007 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:6d} – jitter injected")

    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple hill‑climber: move a tiny amount of mass between two positions.
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer hill climbing on the current best sequence."""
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
        if cur_max < best_max - 1e-14:
            best_max = cur_max
            best_seq = cand
            print(f"[HC] new best max = {best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Fast scale‑invariant score (used during search)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return 2·n·max(a*a)/(sum(a)²) for a non‑negative vector."""
    n = len(seq)
    if n == 0:
        return np.inf
    sum_a = np.sum(seq)
    if sum_a <= 0.0:
        return np.inf
    conv = linear_convolution(seq)
    max_b = conv.max()
    return 2.0 * n * max_b / (sum_a * sum_a)


# ----------------------------------------------------------------------
# Linear program: maximise Σ g_j  subject to  f*g ≤ M  and  g ≥ 0 .
# ----------------------------------------------------------------------
def solve_lp_max_sum(f_vec: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve  max Σ g_j   s.t. (f * g)_k ≤ M for all k,
    where convolution is linear in g.
    Returns the optimal g (numpy array) or None on failure.
    """
    n = f_vec.shape[0]
    # Build sparse convolution matrix A (shape (2n-1, n))
    # Row index = i + j, column index = i, value = f_j
    i_idx = np.arange(n, dtype=np.int32)
    j_idx = np.arange(n, dtype=np.int32)

    rows = (i_idx[:, None] + j_idx[None, :]).ravel()
    cols = np.repeat(i_idx, n)
    data = np.tile(f_vec, n)

    A = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))

    c = -np.ones(n)                      # maximise Σg  → minimise -Σg
    b = np.full(2 * n - 1, M)
    bounds = [(0.0, 1000.0) for _ in range(n)]  # respect clipping limits

    # Use the high‑performance HiGHS interior‑point method
    res = scipy.optimize.linprog(
        c,
        A_ub=A,
        b_ub=b,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": 30},
    )
    if res.success:
        return np.maximum(res.x, 0.0)
    else:
        print("[LP] linprog failure:", res.message)
        return None


# ----------------------------------------------------------------------
# LP‑based refinement loop.
# ----------------------------------------------------------------------
def lp_refine(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_outer_iters: int = 30,
) -> np.ndarray:
    """
    Repeatedly solve the LP that sends mass to positions where f is small.
    Each successful solve is mixed with the current sequence.
    """
    n = seq.shape[0]
    current = seq.copy()
    for outer in range(max_outer_iters):
        if time.time() >= deadline:
            break

        conv = linear_convolution(current)
        M = conv.max()
        g = solve_lp_max_sum(current, M)
        if g is None:
            break

        # Try a few mixing factors
        improved = False
        for alpha in (0.1, 0.2, 0.3, 0.5, 0.8):
            cand = (1.0 - alpha) * current + alpha * g
            cand = simplex_projection(cand, target_sum)   # enforce sum exactly
            new_max = linear_convolution(cand).max()
            if new_max < M - 1e-12:
                print(
                    f"[LP] mix α={alpha:.2f} improved max from {M:.6f} to {new_max:.6f}"
                )
                current = cand
                improved = True
                break
        if not improved:
            # No improvement with any α – stop the refinement.
            print("[LP] No improvement in this outer iteration, terminating LP phase.")
            break
    return current


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget and
    returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    # ------------------------------------------------------------------
    # Choose a starting length and initial sequence
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        n = len(globals()["height_sequence_1"])
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        print(f"[INIT] Using previous best of length {n}")
    else:
        n = 2000
        init_seq = np.ones(n, dtype=float)
        print(f"[INIT] No previous best – start with uniform length {n}")

    target_sum = math.sqrt(2.0 * n)
    init_seq = simplex_projection(init_seq, target_sum)

    best_seq = init_seq.copy()
    best_val = fast_score(best_seq)
    print(f"[INIT] Initial fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – surrogate gradient descent (global improvement)
    # ------------------------------------------------------------------
    gd_deadline = deadline - 250.0   # reserve time for LP + hill‑climb
    if gd_deadline > time.time():
        seq_gd, max_gd = gradient_descent(
            init_seq, target_sum, gd_deadline,
            max_iters=30000,
            beta_start=5.0,
            beta_end=3000.0,
            alpha0=0.7,
            mu=0.9,
        )
        score_gd = fast_score(seq_gd)
        if score_gd < best_val:
            best_val = score_gd
            best_seq = seq_gd
            print(f"[GD] Post‑gradient best fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – LP‑based refinement (directional improvement)
    # ------------------------------------------------------------------
    lp_deadline = deadline - 120.0
    if lp_deadline > time.time():
        refined = lp_refine(best_seq, target_sum, lp_deadline, max_outer_iters=25)
        refined_score = fast_score(refined)
        if refined_score < best_val:
            best_val = refined_score
            best_seq = refined
            print(f"[LP] After refinement best fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – final hill climbing (tiny adjustments)
    # ------------------------------------------------------------------
    hc_deadline = deadline
    if hc_deadline > time.time():
        final_seq = hill_climb(best_seq, target_sum, hc_deadline)
        final_score = fast_score(final_seq)
        if final_score < best_val:
            best_val = final_score
            best_seq = final_seq
            print(f"[HC] After hill‑climb best fast score = {best_val:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection & clipping
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    best_seq = np.clip(best_seq, 0.0, 1000.0)

    # Compute the true (clipped) score for reporting
    try:
        true_score = evaluate_sequence(best_seq.tolist())
    except Exception:
        true_score = None

    print(
        f"\nSearch finished – best fast score = {best_val:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {n}"
    )
    return best_seq.tolist()