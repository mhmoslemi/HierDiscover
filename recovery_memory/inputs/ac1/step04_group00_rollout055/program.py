"""
Search for step‑function heights that minimise the maximum auto‑convolution.

Algorithm
---------

* Start from the best known construction (`height_sequence_1`) when it is
  available; otherwise fall back to a uniform or slightly noisy vector.
* For each chosen length `n`
    1. Resize (by linear interpolation) the starting vector to length `n`,
       then project it onto the simplex Σa = √(2 n).
    2. Run a **smooth surrogate** gradient descent.  The surrogate is the
       log‑sum‑exp of the convolution, gradually annealed to a very high
       temperature (`β ≈ 8000`) so that it behaves almost like the true max.
    3. Refine with a **true sub‑gradient descent** on the maximum
       convolution entry (exact gradient of the active term).
    4. Apply a few **LP‑based balancing steps**:
       maximise the total mass `Σg` under the current bound
       `f∗g ≤ M` (`M` = current max‑convolution).  After solving the LP,
       rescale `g` to the required sum and mix it with the current vector.
    5. Finish with a cheap **hill‑climber** that moves tiny amounts of mass
       between two positions while staying on the simplex.
* Keep the best‑scoring sequence across all lengths and return it.

All stages respect the overall 1000 s time budget.
"""

import math
import random
import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                 # descending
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
# Fast linear convolution (full) via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Fast evaluation (scale‑invariant): returns the max convolution value.
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max(a*a) for a vector whose sum is √(2 n)."""
    if seq.size == 0:
        return np.inf
    if seq.sum() <= 0.0:
        return np.inf
    return float(linear_convolution(seq).max())


# ----------------------------------------------------------------------
# Gradient of the log‑sum‑exp surrogate of max(a*a)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇ of (1/β)·log Σ exp(β·(a*a)_i)."""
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


# ----------------------------------------------------------------------
# Projected gradient descent on the surrogate (smooth) objective.
# ----------------------------------------------------------------------
def surrogate_gradient_descent(init_seq: np.ndarray, target_sum: float,
                               deadline: float,
                               max_iters: int = 25000,
                               beta_start: float = 5.0,
                               beta_end: float = 8000.0,
                               alpha0: float = 0.7,
                               mu: float = 0.9):
    """Projected gradient descent on the log‑sum‑exp surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_max = linear_convolution(seq).max()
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

        if it % 500 == 0 and it - last_improve > 2000:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[Surrogate GD] iter {it:6d} – injected jitter")
    return best_seq, best_max


# ----------------------------------------------------------------------
# Exact sub‑gradient descent on the true max‑convolution.
# ----------------------------------------------------------------------
def max_subgradient_descent(init_seq: np.ndarray, target_sum: float,
                            deadline: float,
                            max_iters: int = 40000):
    """Projected sub‑gradient descent using the exact max‑convolution."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()
    step0 = 0.8 * target_sum / n  # initial step size

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        k = conv.argmax()                     # index of the active shift
        idx = np.arange(n)
        kj = k - idx
        mask = (kj >= 0) & (kj < n)
        grad = np.zeros_like(seq)
        grad[mask] = 2.0 * seq[kj[mask]]      # exact gradient of the active term

        direction = -grad
        direction -= direction.mean()

        step = step0 / math.sqrt(it)
        cand = seq + step * direction
        cand = np.maximum(cand, 0.0)
        cand = simplex_projection(cand, target_sum)

        seq = cand

        if it % 2000 == 0:                    # occasional shake‑up
            eps = 0.001 * target_sum / n
            shake = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + shake, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Linear programme that maximises the total mass under the current max‑convolution bound.
# ----------------------------------------------------------------------
def lp_balance_step(f: np.ndarray, M: float):
    """Solve  max Σ g_j  s.t. f∗g ≤ M,  g ≥ 0.  Returns the optimal g or None."""
    n = f.shape[0]
    rows = 2 * n - 1

    # Build the convolution matrix A where A[k,i] = f_i when i ≤ k ≤ i+n‑1
    A = np.empty((rows, n), dtype=np.float64)
    A[:] = 0.0
    for i in range(n):
        A[i:i + n, i] = f[i]

    b = np.full(rows, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)            # maximise Σg  ⇔ minimise –Σg
    bounds = [(0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
# LP‑based balancing: a few mixing iterations that try to lift the total mass.
# ----------------------------------------------------------------------
def lp_improve(seq: np.ndarray, target_sum: float,
               deadline: float, max_iters: int = 6):
    cur = seq.copy()
    for it in range(max_iters):
        if time.time() >= deadline - 2.0:
            break
        M = linear_convolution(cur).max()
        g0 = lp_balance_step(cur, M)
        if g0 is None:
            break
        sum_g0 = g0.sum()
        if sum_g0 <= 0.0:
            break
        # Rescale to the required total mass
        g = g0 * (target_sum / sum_g0)
        # Mix – 0.5 proved robust in practice
        t = 0.5
        cur = (1 - t) * cur + t * g
        cur = np.maximum(cur, 0.0)
        cur = simplex_projection(cur, target_sum)
        new_M = linear_convolution(cur).max()
        print(f"[LP] iter {it} – max after mix = {new_M:.6f}")
        if new_M >= M - 1e-6:               # stagnation → stop
            break
    return cur


# ----------------------------------------------------------------------
# Simple hill‑climber that moves a tiny amount of mass between two positions.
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
        if cur_max < best_max:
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
    ``evaluate_sequence``.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # tiny safety margin

    # --------------------------------------------------------------
    # Choose a modest set of lengths to explore.
    # --------------------------------------------------------------
    lengths = []
    if "height_sequence_1" in globals():
        n0 = len(globals()["height_sequence_1"])
        lengths.append(n0)
    for n in [2100, 2400, 2800, 3200]:
        if n not in lengths:
            lengths.append(n)

    global_best_seq = None
    global_best_val = np.inf
    global_best_n = None

    for n in lengths:
        if time.time() >= deadline - 5.0:
            break
        print(f"\n=== Optimising length n = {n} ===")
        target_sum = math.sqrt(2.0 * n)

        # ----------------------------------------------------------
        # Initialise a candidate vector for this length.
        # ----------------------------------------------------------
        if "height_sequence_1" in globals() and n == len(globals()["height_sequence_1"]):
            init = np.asarray(globals()["height_sequence_1"], dtype=float)
        elif global_best_seq is not None and len(global_best_seq) == n:
            init = global_best_seq.copy()
        elif "height_sequence_1" in globals():
            old = np.asarray(globals()["height_sequence_1"], dtype=float)
            old_n = len(old)
            x_old = np.linspace(0.0, 1.0, old_n)
            x_new = np.linspace(0.0, 1.0, n)
            init = np.interp(x_new, x_old, old)
        else:
            init = np.ones(n, dtype=float) + 0.02 * np.random.randn(n)

        init = np.maximum(init, 0.0)
        init = simplex_projection(init, target_sum)

        # ----------------------------------------------------------
        # Stage 1: surrogate‑gradient descent (smooth)
        # ----------------------------------------------------------
        sub_deadline = time.time() + min(30.0, deadline - time.time() - 10.0)
        seq, max_val = surrogate_gradient_descent(
            init_seq=init,
            target_sum=target_sum,
            deadline=sub_deadline,
            max_iters=25000,
            beta_start=5.0,
            beta_end=8000.0,
            alpha0=0.7,
            mu=0.9,
        )
        print(f"[Stage 1] max after surrogate GD = {max_val:.6f}")

        # ----------------------------------------------------------
        # Stage 2: exact max‑subgradient descent
        # ----------------------------------------------------------
        sub_deadline = time.time() + min(40.0, deadline - time.time() - 10.0)
        seq, max_val2 = max_subgradient_descent(
            init_seq=seq,
            target_sum=target_sum,
            deadline=sub_deadline,
            max_iters=40000,
        )
        print(f"[Stage 2] max after max‑subgradient = {max_val2:.6f}")

        # ----------------------------------------------------------
        # Stage 3: LP‑based balancing (a few iterations)
        # ----------------------------------------------------------
        seq = lp_improve(seq, target_sum, deadline, max_iters=6)

        # ----------------------------------------------------------
        # Stage 4: final cheap hill‑climber
        # ----------------------------------------------------------
        seq = hill_climb(seq, target_sum, deadline)

        # ----------------------------------------------------------
        # Evaluate the final candidate.
        # ----------------------------------------------------------
        cur_score = fast_score(seq)
        print(f"[Result] length {n}, fast_score = {cur_score:.6f}")

        if cur_score < global_best_val:
            global_best_val = cur_score
            global_best_seq = seq.copy()
            global_best_n = n
            print(f"[GLOBAL] new overall best (n={n}) with fast_score = {cur_score:.6f}")

    # --------------------------------------------------------------
    # Final projection and true evaluation.
    # --------------------------------------------------------------
    if global_best_seq is not None:
        target = math.sqrt(2.0 * global_best_n)
        global_best_seq = simplex_projection(global_best_seq, target)
        global_best_seq = np.clip(global_best_seq, 0.0, 1000.0)

    try:
        true_score = evaluate_sequence(global_best_seq.tolist())
    except Exception:
        true_score = None

    print(
        f"\nSearch finished – best fast score = {global_best_val:.6f} – "
        f"true evaluate_sequence score = {true_score} – length = {global_best_n}"
    )
    return global_best_seq.tolist()