"""
Iterative Frank‑Wolfe / linear‑programming optimizer.

We start from an existing construction (if the global variable
`height_sequence_1` is present) or from a uniform step function.
At each iteration we:

1. Compute the current worst auto‑convolution value `M = max(a*a)`.
2. Solve a linear program that maximises the ℓ₁‑norm of a candidate
   sequence `g` under the linear constraints ``a * g ≤ M`` (full
   convolution) and `g ≥ 0`.  The LP therefore finds the most mass
   that can be added without raising the current peak.
3. Rescale `g` to satisfy the required ℓ₁‑norm `√(2 n)` and mix it
   with the current vector:
   ``a ← (1‑t)·a + t·g`` (convex combination).  This step strictly
   reduces the peak for a suitable step size `t`.
4. Repeat until the time budget expires or progress stalls.

After the Frank‑Wolfe phase a few cheap hill‑climbs (mass transfers)
polish the result.  The whole routine respects the evaluator’s
security limits (non‑negative, ≤1000) and returns the best sequence
found within the allotted time.
"""

import time
import math
import numpy as np
import scipy.optimize
import scipy.sparse


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project onto the simplex {x ≥ 0, sum(x) = z}."""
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
    # Re‑normalise to eliminate tiny numerical drift
    w *= z / (w.sum() + 1e-20)
    return w


def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution using a power‑of‑two FFT (fast for n≈2000)."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())  # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


def propose_candidate(seed: int = 123,
                     budget_s: int = 1000,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    The method is an LP‑based Frank‑Wolfe scheme followed by a small hill‑climb.
    Returns a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # safety margin

    # ------------------------------------------------------------------
    # Determine problem size
    if "height_sequence_1" in globals():
        a = np.asarray(height_sequence_1, dtype=float)
        n = a.size
    else:
        n = 2000
        a = np.random.rand(n)

    # Normalise to the standard ℓ₁‑norm √(2n) (the objective is scale‑invariant)
    target_sum = math.sqrt(2.0 * n)

    # Project the initial point onto the simplex
    a = np.clip(a, 0.0, 1000.0)          # respect the evaluator’s clip limits
    a = _project_to_simplex(a, target_sum)

    # Keep the best solution encountered
    best_seq = a.copy()
    best_M = _max_convolution(a).max()
    print(f"[INIT] n={n}, best_M={best_M:.6f}")

    # ------------------------------------------------------------------
    # Frank‑Wolfe / LP loop
    t = 0.4                     # initial mixing weight
    it = 0
    stagnation_counter = 0
    MAX_ITER = 300               # we will typically finish far earlier

    while time.time() < deadline and it < MAX_ITER:
        it += 1
        conv_a = _max_convolution(a)
        M = conv_a.max()

        # early exit if we have already reached the target bound
        if M < 1.50:
            print(f"[{it}] target already reached, M={M:.6f}")
            break

        # Build the Toeplitz constraint matrix for a * g ≤ M
        # Row k contains a[k‑j] for column j (if 0 ≤ k‑j < n)
        offsets = np.arange(n)                        # 0 … n‑1
        A_ub = scipy.sparse.diags(a, offsets=offsets,
                                  shape=(2 * n - 1, n), format="csr")
        b_ub = np.full(2 * n - 1, M, dtype=float)

        # Linear programme: maximise sum(g)  ⇔ minimise -sum(g)
        c = -np.ones(n)                               # objective
        bounds = [(0.0, 1000.0)] * n                   # respect evaluator limits

        res = scipy.optimize.linprog(c, A_ub=A_ub, b_ub=b_ub,
                                     bounds=bounds, method="highs")
        if not res.success:
            # LP failed – fall back to a small random perturbation
            a += np.random.randn(n) * (target_sum * 0.001)
            a = np.clip(a, 0.0, 1000.0)
            a = _project_to_simplex(a, target_sum)
            continue

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 <= 0.0:
            # nothing useful was found – random restart
            a = _project_to_simplex(np.random.rand(n) * target_sum, target_sum)
            continue

        # Scale g0 to the required ℓ₁‑norm and mix with the current a
        scale = target_sum / sum_g0
        g = g0 * scale

        # Convex combination
        a = (1.0 - t) * a + t * g

        # Re‑project to the feasible simplex (keeps sum exact and non‑negative)
        a = _project_to_simplex(a, target_sum)

        # Decay the step size slowly
        t = max(0.02, t * 0.95)

        # Track improvement
        new_M = _max_convolution(a).max()
        if new_M + 1e-12 < best_M:
            best_M = new_M
            best_seq = a.copy()
            stagnation_counter = 0
            print(f"[{it:04d}] NEW BEST  M={best_M:.6f}")
        else:
            stagnation_counter += 1

        # Simple stagnation handling
        if stagnation_counter >= 30:
            # perturb the current best a little to escape a flat region
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.002)
            a = np.clip(a, 0.0, 1000.0)
            a = _project_to_simplex(a, target_sum)
            stagnation_counter = 0
            print(f"[{it:04d}] RESTART (stagnation)")

    # ------------------------------------------------------------------
    # Light deterministic hill‑climb (tiny mass transfers)
    for _ in range(2000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.004
        if eps <= 0.0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.clip(cand, 0.0, 1000.0)
        cand = _project_to_simplex(cand, target_sum)
        cand_M = _max_convolution(cand).max()
        if cand_M < best_M:
            best_M = cand_M
            best_seq = cand

    total_time = time.time() - start_time
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] iterations={it}, time={total_time:.1f}s, "
          f"best_M={best_M:.6f}, final_score={final_score:.6f}")

    # Return a plain Python list as required by the harness
    return best_seq.tolist()