"""Hybrid search using smooth‑max gradient descent, occasional LP‑driven updates,
and simulated‑annealing random mass transfers to minimise the bound returned by
`evaluate_sequence`.  The algorithm works on the ℓ₁‑simplex (∑a = √(2 n)) and
combines three complementary moves:

  1. A smooth‑maximum gradient step that pushes mass away from all large
     convolution entries (the smoothness is controlled by an annealing
     parameter α that grows during the run).

  2. A simple random mass‑transfer move (SA) for global exploration.

  3. A linear‑programming step that computes a feasible direction keeping the
     current convolution peak unchanged.  The direction is then mixed into the
     current design.

The loop runs until the allocated budget expires, keeps the best sequence
found, and finishes with a short deterministic hill‑climb.  The returned list
conforms to the security checks of `evaluate_sequence`."""

import time
import math
import numpy as np

# optional import of scipy for the LP step
try:
    from scipy.optimize import linprog
except Exception:  # pragma: no cover
    linprog = None


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x) = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # enforce exact sum (tiny numerical errors)
    w *= z / (w.sum() + 1e-20)
    return w


def _max_convolution(a: np.ndarray) -> np.ndarray:
    """
    Full self‑convolution a*a using a power‑of‑two FFT.
    Returns a 1‑D array of length 2*len(a)-1.
    """
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


def _score(a: np.ndarray) -> float:
    """Fast surrogate of evaluate_sequence: 2·n·max(conv)/sum²."""
    total = a.sum()
    if total < 1e-12:
        return float('inf')
    conv = _max_convolution(a)
    m = conv.max()
    n = a.shape[0]
    return 2.0 * n * m / (total * total)


def _smooth_weights(conv: np.ndarray, alpha: float) -> np.ndarray:
    """Return a probability vector proportional to exp(alpha*conv)."""
    maxc = conv.max()
    shifted = conv - maxc    # non‑positive, avoids overflow
    exp_vals = np.exp(alpha * shifted)
    w = exp_vals / exp_vals.sum()
    return w


def _gradient_smooth_max(a: np.ndarray, conv: np.ndarray, alpha: float) -> np.ndarray:
    """
    Gradient of the smooth‑max surrogate of max(conv) w.r.t. a.
    grad_i = 2 * sum_j a_j * w_{i+j}, where w is the soft‑max weight.
    """
    n = a.shape[0]
    w = _smooth_weights(conv, alpha)
    w_rev = w[::-1]
    conv_rev = np.convolve(a, w_rev)          # length = 3*n‑2
    start = n - 1
    end = 2 * n - 1
    grad = 2.0 * conv_rev[start:end][::-1]
    return grad


def _solve_lp(a: np.ndarray, M: float, target_sum: float):
    """
    Solve   maximise sum(b)  subject to  b≥0  and  (a * b)_k ≤ M  for all k.
    Returns the scaled vector g that has ℓ₁‑norm = target_sum,
    or None if the LP fails or yields a trivial solution.
    """
    if linprog is None:
        return None
    n = a.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    # Fill A[k, j] = a[k‑j] when 0 ≤ k‑j < n, else 0
    for k in range(rows):
        lo = 0 if k < n else k - (n - 1)
        hi = k if k < n else n - 1
        i_vals = np.arange(lo, hi + 1)
        j_vals = k - i_vals
        A[k, j_vals] = a[i_vals]
    b = np.full(rows, M, dtype=np.float64)
    c = -np.ones(n, dtype=np.float64)          # minimise -sum(b) → maximise sum(b)
    bounds = [(0.0, None) for _ in range(n)]
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success:
        return None
    x = res.x
    sum_x = x.sum()
    if sum_x < 1e-12:
        return None
    g = x * (target_sum / sum_x)
    return g


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    The algorithm runs for at most ``budget_s`` seconds and returns the best
    sequence found as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # safety margin

    # ------------------------------------------------------------------
    # Problem size – reuse a previously discovered sequence if available
    if "height_sequence_1" in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    target_sum = math.sqrt(2.0 * n)

    # Initialise a feasible point on the simplex
    if base_seq is not None and np.random.rand() < 0.75:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.001)
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    cur_score = _score(a)
    best_seq = a.copy()
    best_score = cur_score

    # ------------------------------------------------------------------
    # Hyper‑parameters
    max_iters = 800_000
    T0 = 1.0
    Tf = 1e-5
    prob_random = 0.35      # plain SA move probability
    prob_grad = 0.65        # smooth‑max gradient move probability
    LP_FREQ = 25000         # solve LP every this many iterations
    last_improve = 0

    alpha = 0.5
    alpha_max = 15.0

    base_step = 0.05 * target_sum   # base step size for gradient moves

    itr = 0
    while time.time() < deadline and itr < max_iters:
        itr += 1
        ratio = itr / max_iters
        T = T0 * (Tf / T0) ** ratio   # annealing temperature for Metropolis

        # --------------------------------------------------------------
        # Periodic LP‑based direction
        if itr % LP_FREQ == 0:
            conv_self = _max_convolution(a)
            M = conv_self.max()
            g = _solve_lp(a, M, target_sum)
            if g is not None:
                tau = 0.2
                cand = (1.0 - tau) * a + tau * g   # convex combination keeps ℓ₁‑norm
                cand_score = _score(cand)
                if cand_score < cur_score or np.random.rand() < math.exp(
                        (cur_score - cand_score) / (T + 1e-12)):
                    a = cand
                    cur_score = cand_score
                    if cand_score < best_score - 1e-12:
                        best_score = cand_score
                        best_seq = cand.copy()
                        last_improve = itr
                        print(f"[{itr:07d}] LP UPDATE  best={best_score:.6f}")

        else:
            # --------------------------------------------------------------
            # Choose between a random SA move and a smooth‑max gradient step
            move_type = np.random.rand()
            if move_type < prob_random:
                # ----- random mass‑transfer (SA) -----
                i, j = np.random.choice(n, 2, replace=False)
                max_transfer = a[i] * min(0.5, T)
                if max_transfer > 0:
                    delta = np.random.rand() * max_transfer
                    cand = a.copy()
                    cand[i] -= delta
                    cand[j] += delta
                    cand = _project_to_simplex(cand, target_sum)
                    cand_score = _score(cand)
                    if cand_score < cur_score or np.random.rand() < math.exp(
                            (cur_score - cand_score) / (T + 1e-12)):
                        a = cand
                        cur_score = cand_score
                        if cand_score < best_score - 1e-12:
                            best_score = cand_score
                            best_seq = cand.copy()
                            last_improve = itr
                            print(f"[{itr:07d}] SA MOVE   best={best_score:.6f}")

            else:
                # ----- smooth‑max gradient descent -----
                conv_self = _max_convolution(a)
                grad = _gradient_smooth_max(a, conv_self, alpha)
                step = base_step * T
                cand = a - step * grad
                cand = _project_to_simplex(cand, target_sum)
                cand_score = _score(cand)
                if cand_score < cur_score or np.random.rand() < math.exp(
                        (cur_score - cand_score) / (T + 1e-12)):
                    a = cand
                    cur_score = cand_score
                    if cand_score < best_score - 1e-12:
                        best_score = cand_score
                        best_seq = cand.copy()
                        last_improve = itr
                        print(f"[{itr:07d}] GRAD STEP best={best_score:.6f}")

        # --------------------------------------------------------------
        # Increase the smooth‑max temperature α gradually
        if alpha < alpha_max:
            alpha += (alpha_max - 0.5) / max_iters

        # --------------------------------------------------------------
        # Stagnation restart
        if itr - last_improve > 200_000:
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.002)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            last_improve = itr
            print(f"[{itr:07d}] RESTART (no improvement for {itr - last_improve} iters)")

        # --------------------------------------------------------------
        # Light progress output
        if itr % 5_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:07d}] elapsed={elapsed:.1f}s  cur={cur_score:.6f}  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Deterministic hill‑climb with tiny local mass transfers
    for _ in range(3_000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.004
        if eps <= 0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = _project_to_simplex(cand, target_sum)
        cand_score = _score(cand)
        if cand_score < best_score:
            best_seq = cand
            best_score = cand_score

    total_time = time.time() - start_time
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] iterations={itr:,} time={total_time:.1f}s "
          f"best_score={best_score:.6f} final_score={final_score:.6f}")

    return best_seq.tolist()