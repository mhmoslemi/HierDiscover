"""
Improved hybrid optimiser for the step‑function bound.

The routine mixes three complementary moves:
1. Simulated‑annealing random mass transfers (as in the baseline).
2. A projected‑gradient step that pushes mass away from the current
   convolution peak.
3. Every few thousand iterations a linear‑programming “boost”:
   for the current sequence f we solve
        maximise   Σ g_i
        s.t.      f * g ≤ M   (element‑wise full convolution)
        and      0 ≤ g_i ≤ 1000.
   Here M = max(f*f).  The LP puts as much L1‑mass as possible into
   positions where f is small, thereby increasing the admissible sum
   without raising the peak.  After scaling g back to the target
   ℓ₁‑norm we mix it into the current sequence.  This step typically
   yields a noticeable drop in the objective.

All moves keep the vector on the ℓ₁‑simplex (∑a = √(2 n)) and are
projected back onto the feasible set after each update.  The algorithm
runs for at most ``budget_s`` seconds and returns the best sequence
found.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project v onto {x ≥ 0, sum(x) = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    w *= z / (w.sum() + 1e-20)      # remove tiny drift
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full linear convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _score(a: np.ndarray) -> float:
    """Fast surrogate of `evaluate_sequence`: 2·n·max(conv)/sum²."""
    total = a.sum()
    if total < 1e-12:
        return float('inf')
    conv = _max_convolution(a)
    m = conv.max()
    n = a.shape[0]
    return 2.0 * n * m / (total * total)


# ----------------------------------------------------------------------
def _lp_boost(f: np.ndarray, M: float, target_sum: float):
    """
    Linear‑programming boost.
    Maximise Σ g_i subject to    f * g ≤ M  (full convolution),
    0 ≤ g_i ≤ 1000.
    Returns the optimiser g (un‑scaled) or None if the solver fails.
    """
    try:
        from scipy.optimize import linprog
    except Exception:               # SciPy not available – silently skip LP
        return None

    n = f.shape[0]

    # Build matrix A_{k,j} = f_{k-j} (zero‑padded).  Use integer index array once.
    rows = np.arange(2 * n - 1, dtype=np.int32)[:, None] - np.arange(n, dtype=np.int32)[None, :]
    mask = (rows >= 0) & (rows < n)
    A = np.zeros((2 * n - 1, n), dtype=float)
    A[mask] = f[rows[mask]]

    b = np.full(2 * n - 1, M + 1e-12)        # a tiny slack for numerical safety
    c = -np.ones(n)                         # maximise Σ g_i  → minimise -Σ g_i
    bounds = [(0.0, 1000.0)] * n

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises ``evaluate_sequence``.
    The routine runs for at most ``budget_s`` seconds and returns the best
    coefficient list found.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # safety margin

    # --------------------------------------------------------------
    # Problem size
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    target_sum = math.sqrt(2.0 * n)          # fixed ℓ₁‑norm (scale‑invariant)

    # --------------------------------------------------------------
    # Initialise a feasible point on the simplex
    if base_seq is not None and np.random.rand() < 0.7:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.001)
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    cur_score = _score(a)
    best_seq = a.copy()
    best_score = cur_score

    # --------------------------------------------------------------
    # Hyper‑parameters
    max_iters = 1_000_000
    T0, Tf = 1.0, 1e-5
    prob_grad = 0.35           # probability of a gradient step
    lp_interval = 3000         # invoke LP boost every this many iterations
    last_improve = 0
    stagnation_limit = 200_000

    itr = 0
    while time.time() < deadline and itr < max_iters:
        itr += 1
        # exponential temperature schedule (only used for Metropolis)
        t = T0 * (Tf / T0) ** (itr / max_iters)

        # ----------------------------------------------------------
        # Choose a move
        if np.random.rand() < prob_grad:
            # ---- projected gradient move (push away from the current peak) ----
            conv = _max_convolution(a)
            k_max = int(np.argmax(conv))

            grad = np.zeros_like(a)
            lo = max(0, k_max - (n - 1))
            hi = min(n - 1, k_max)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad[idx] = 2.0 * a[k_max - idx]

            step = 0.5 * t                    # step size decays with temperature
            a_candidate = a - step * grad
            a_candidate = _project_to_simplex(a_candidate, target_sum)
        else:
            # ---- random mass‑transfer (SA) ----
            i, j = np.random.choice(n, 2, replace=False)
            max_transfer = a[i] * min(0.5, t)
            if max_transfer <= 0:
                continue
            delta = np.random.rand() * max_transfer
            a_candidate = a.copy()
            a_candidate[i] -= delta
            a_candidate[j] += delta

        cand_score = _score(a_candidate)

        # ---- Metropolis acceptance ----
        if cand_score < cur_score:
            accept = True
        else:
            accept = np.random.rand() < math.exp((cur_score - cand_score) / (t + 1e-20))

        if accept:
            a = a_candidate
            cur_score = cand_score
            if cand_score < best_score - 1e-12:
                best_seq = a.copy()
                best_score = cand_score
                last_improve = itr
                if itr % 500 == 0:
                    print(f"[{itr:07d}] NEW BEST  score={best_score:.6f}")

        # ----------------------------------------------------------
        # Periodic linear‑programming boost
        if itr % lp_interval == 0:
            conv = _max_convolution(a)
            M = conv.max()
            g = _lp_boost(a, M, target_sum)
            if g is not None:
                sum_g = g.sum()
                if sum_g > target_sum * 1.01:          # we can actually increase L1‑mass
                    g_scaled = g * (target_sum / sum_g)

                    # try a few mixing factors and keep the best
                    best_local = a
                    best_local_score = cur_score
                    for alpha in (0.2, 0.4, 0.6, 0.8):
                        cand = (1.0 - alpha) * a + alpha * g_scaled
                        cand = _project_to_simplex(cand, target_sum)
                        cand_score = _score(cand)
                        if cand_score < best_local_score:
                            best_local = cand
                            best_local_score = cand_score

                    if best_local_score < cur_score - 1e-12:
                        a = best_local
                        cur_score = best_local_score
                        if cur_score < best_score - 1e-12:
                            best_seq = a.copy()
                            best_score = cur_score
                            last_improve = itr
                            print(f"[{itr:07d}] LP BOOST  score={best_score:.6f}")

        # ----------------------------------------------------------
        # Stagnation handling
        if itr - last_improve > stagnation_limit:
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.002)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            last_improve = itr
            print(f"[{itr:07d}] RESTART (no improvement)")

        # Light progress output
        if itr % 10_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:07d}] elapsed={elapsed:.1f}s  cur={cur_score:.6f}  best={best_score:.6f}")

    # --------------------------------------------------------------
    # Deterministic hill‑climb with tiny mass transfers
    for _ in range(3_000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.005
        if eps <= 0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = _project_to_simplex(cand, target_sum)
        cand_score = _score(cand)
        if cand_score < best_score:
            best_seq = cand
            best_score = cand_score

    total_time = time.time() - start_time
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] iterations={itr}, time={total_time:.1f}s, "
          f"best_score={best_score:.6f}, final_score={final_score:.6f}")

    # Return a plain Python list as required by the harness
    return best_seq.tolist()