"""
Propose a candidate sequence that minimises the evaluation metric.

The algorithm is a projected (sub‑)gradient descent that tries to flatten the
auto‑convolution of the sequence.  For a vector `a` with ‖a‖₁ = 1 we have

    b = a * a   (linear convolution)
    avg = b.mean() = 1/(2n‑1)

If `b` were exactly constant, the objective 2 n·max(b) would equal 1, the
theoretical lower bound.  We minimise the squared deviation
    L(a) = Σ_k (b_k – avg)²
by a gradient step (computed efficiently with FFTs) and then project back onto
the simplex (non‑negative, sum = 1).  To accelerate reduction of the current
maximum we also add a small sub‑gradient term that directly targets the peak
of `b`.  Periodic random jitter and occasional restarts help to escape local
minima.  The best sequence seen during the allotted time is returned.
"""

import numpy as np
import time
from scipy import optimize  # for the optional LP refinement


def _linconv(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution using an FFT (fast for lengths ~2000)."""
    n = len(x) + len(y) - 1
    size = 1 << (n - 1).bit_length()          # next power of two
    X = np.fft.rfft(x, size)
    Y = np.fft.rfft(y, size)
    conv = np.fft.irfft(X * Y, size)
    return conv[:n]                           # exact linear result


def _gradient_flat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Gradient of the squared deviation Σ(b‑avg)² w.r.t. `a`.
    b = a * a ; avg = mean(b) .
    grad = 2 * ((b‑avg) ⋆ a)  where ⋆ is cross‑correlation.
    """
    avg = b.mean()
    diff = b - avg                     # length 2n‑1
    # cross‑correlation (diff ⋆ a) = (diff * a[::-1])[n‑1 : n‑1+n]
    corr = _linconv(diff, a[::-1])
    start = len(a) - 1
    grad = 2.0 * corr[start:start + len(a)]
    return grad


def _gradient_max_peak(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Sub‑gradient of the max‑convolution term.
    For the index k where b is maximal we have
    ∂b_k/∂a_i = 2 * a_{k‑i}  (if index in range, else 0).
    """
    n = len(a)
    k = int(np.argmax(b))
    grad = np.zeros_like(a)
    lo = max(0, k - (n - 1))
    hi = min(k, n - 1)
    i = np.arange(lo, hi + 1, dtype=int)
    j = k - i
    grad[i] = 2.0 * a[j]
    return grad


def _project_onto_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {x≥0, Σx=1}."""
    if v.sum() == 0:
        # fallback to uniform
        return np.full_like(v, 1.0 / len(v))
    # standard algorithm (see https://arxiv.org/abs/1309.1541)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1
    ind = np.arange(len(v)) + 1
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    # re‑normalise to avoid tiny rounding errors
    w_sum = w.sum()
    if w_sum == 0:
        return np.full_like(v, 1.0 / len(v))
    return w / w_sum


# ----------------------------------------------------------------------
# Optional LP refinement (the approach used in the reference code)
def _solve_convolution_lp(f_seq: np.ndarray, rhs: float):
    """Linear program:
       maximise Σ b_j   s.t.  conv(f,b) ≤ rhs ,  b ≥ 0 .
    """
    n = len(f_seq)
    # Objective: maximise sum(b)  → minimise -sum(b)
    c = -np.ones(n)

    # Build the convolution constraints:  (f * b)_k ≤ rhs
    a_ub = []
    b_ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        for i in range(n):
            j = k - i
            if 0 <= j < n:
                row[j] = f_seq[i]
        a_ub.append(row)
        b_ub.append(rhs)

    # b ≥ 0  →  -b ≤ 0
    a_ub = np.vstack([a_ub, -np.eye(n)])
    b_ub = np.hstack([b_ub, np.zeros(n)])

    res = optimize.linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=(0, None),
        method="highs",
        options={"time_limit": 8.0},
    )
    return res.x if res.success else None


def _good_direction(sequence: np.ndarray):
    """Return a new sequence obtained by the LP direction from the reference approach."""
    n = len(sequence)
    s = sequence.sum()
    if s < 1e-12:
        return None
    # normalise to √(2n) as the reference method expects
    norm_seq = sequence * np.sqrt(2.0 * n) / s
    rhs = np.max(_linconv(norm_seq, norm_seq))
    g = _solve_convolution_lp(norm_seq, rhs)
    if g is None:
        return None
    g = np.asarray(g)
    g = g * np.sqrt(2.0 * n) / g.sum()
    # small mixing step
    t = 0.02
    new_seq = (1.0 - t) * sequence + t * g
    return new_seq


# ----------------------------------------------------------------------
def propose_candidate(budget_s: int = 1000, **kwargs):
    """Search for a sequence that lowers ``evaluate_sequence``.
    The function runs for at most ``budget_s`` seconds and returns the best
    sequence found.
    """
    import random

    # ------------------------------------------------------------------
    # problem size – try to use the previously discovered length if available
    n = int(globals().get("height_sequence_1", [0] * 1000).__len__())
    if n < 100:
        n = 1000                     # fallback length

    rng = np.random.default_rng(20231123)

    # start from a uniform baseline (its score is exactly 2.0)
    best_seq = np.full(n, 1.0 / n)
    best_score = float(evaluate_sequence(best_seq.tolist()))
    print(f"[init] uniform baseline score = {best_score:.6f}")

    # overall time budget
    deadline = time.time() + budget_s - 5.0  # keep a tiny safety margin

    # main outer loop – a few restarts if we get stuck
    restart = 0
    while time.time() < deadline:
        restart += 1
        # random start (always normalised)
        a = rng.random(n)
        a /= a.sum()

        # parameters for the inner optimisation
        eta0 = 0.5                     # initial step size
        decay = 0.9998                 # geometric decay per iteration
        beta = 0.35                    # weight for the max‑peak sub‑gradient
        it = 0
        last_improve_it = 0
        max_iters_without_improve = 3000

        while time.time() < deadline:
            # compute convolution and objective occasionally
            b = _linconv(a, a)               # length 2n‑1
            if it % 15 == 0:
                cur_score = evaluate_sequence(a.tolist())
                if cur_score < best_score:
                    best_score = cur_score
                    best_seq = a.copy()
                    print(
                        f"[{time.time():.1f}] restart {restart} it {it}  "
                        f"new best = {best_score:.6f}"
                    )
                # early exit if we already beat the target comfortably
                if best_score < 1.505:
                    # tiny margin to avoid premature termination
                    deadline = time.time() + 0.5

            # composite gradient: flattening + max‑peak reduction
            grad_flat = _gradient_flat(a, b)
            grad_max = _gradient_max_peak(a, b)
            grad = beta * grad_max + (1.0 - beta) * grad_flat

            # step size schedule
            eta = max(1e-7, eta0 * (decay ** it))

            # projected gradient step (simple Euclidean projection onto simplex)
            a_new = a - eta * grad
            a_new = _project_onto_simplex(a_new)

            # occasional random jitter to avoid stagnation
            if it % 500 == 0 and it > 0:
                jitter = rng.normal(scale=0.012, size=n)
                a_new = np.maximum(a_new + jitter, 0.0)
                a_new = _project_onto_simplex(a_new)

            a = a_new
            it += 1

            # simple stagnation detection – restart if nothing improves for long
            if it - last_improve_it > max_iters_without_improve:
                break

        # after each restart we also try a brief LP “polish” step on the best found
        if time.time() < deadline:
            polished = _good_direction(best_seq)
            if polished is not None:
                polished = np.maximum(polished, 0.0)
                polished /= polished.sum()
                pol_score = evaluate_sequence(polished.tolist())
                if pol_score < best_score:
                    best_score = pol_score
                    best_seq = polished
                    print(f"[{time.time():.1f}] LP polish improved to {best_score:.6f}")

        # stop early if we already reached the desired bound
        if best_score < 1.503:
            break

    print(f"[final] best score = {best_score:.6f}")
    # return as a plain Python list (the evaluator expects a list)
    return best_seq.tolist()