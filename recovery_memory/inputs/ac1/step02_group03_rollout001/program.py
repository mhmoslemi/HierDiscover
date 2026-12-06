"""
Optimization of non‑negative step functions via alternating LP and mixing.

The algorithm works in two phases:
1. **LP improvement step** – for the current sequence `a` we compute
   `M = max(a * a)`.  Keeping `M` fixed we solve a linear program

        maximize    sum(g)
        subject to  (a * g)[k] ≤ M   for all k
                    g ≥ 0

   The convolution `a * g` is linear in `g`, so the constraints are
   linear.  The LP yields a candidate `g₀` with the largest possible
   ℓ₁‑mass that does *not* raise the convolution peak.  `g₀` is scaled
   to the required ℓ₁‑norm and mixed with `a` using a small step size.
   A short line‑search over several step sizes accepts the best
   improvement.

2. **Local refinement** – after the LP loop a deterministic hill‑climb
   (tiny random mass transfers) further reduces the objective.

The routine respects all security checks of `evaluate_sequence`,
runs for at most `budget_s` seconds, prints progress, and returns the
best sequence found as a plain Python list.
"""

import time
import math
import numpy as np
from scipy import sparse as sp
from scipy import optimize as opt

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x) = z}."""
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
    # compensate for tiny numerical drift
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution using FFT (length 2·len(a)‑1)."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _score(a: np.ndarray) -> float:
    """Fast surrogate of evaluate_sequence: 2·n·max(conv)/sum²."""
    total = a.sum()
    if total < 1e-12:
        return float('inf')
    conv = _max_convolution(a)
    m = conv.max()
    n = a.shape[0]
    return 2.0 * n * m / (total * total)


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function with minimal `evaluate_sequence`
    value.  Uses an LP‑based mixing scheme followed by a local hill‑climb.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # keep a safety margin

    # ------------------------------------------------------------------
    # Problem size / initial point
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    target_sum = math.sqrt(2.0 * n)      # ℓ₁‑norm that we keep throughout

    if base_seq is not None and np.random.rand() < 0.85:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.001)   # tiny jitter
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    cur_score = _score(a)
    best_seq = a.copy()
    best_score = cur_score
    last_improve = 0

    # ------------------------------------------------------------------
    # Main optimisation loop (LP + mixing)
    max_outer_iters = 400        # a safe upper bound; loop will stop earlier
    t_candidates = [0.3, 0.2, 0.1, 0.05, 0.02, 0.01]

    for outer in range(1, max_outer_iters + 1):
        if time.time() >= deadline:
            break

        conv = _max_convolution(a)
        M = conv.max()

        # Build convolution matrix C (sparse, shape (2n‑1, n))
        # keep only columns with appreciable weight to keep the matrix small
        nz_idx = np.where(a > 1e-12)[0]
        if nz_idx.size == 0:
            # degenerate – re‑initialise
            a = _project_to_simplex(np.random.rand(n), target_sum)
            cur_score = _score(a)
            continue

        offsets = nz_idx.astype(int)
        # each diagonal is a constant equal to the corresponding a[i]
        data = [np.full(n, a[i]) for i in nz_idx]
        C = sp.diags(data, offsets, shape=(2 * n - 1, n), format='csc')

        # Linear program: maximise sum(g)  ⇔ minimise -sum(g)
        c = -np.ones(n)
        b_ub = np.full(2 * n - 1, M)
        bounds = [(0, None)] * n

        # Time left for the solver (HiGHS respects the 'time_limit' option)
        remaining = deadline - time.time()
        solver_opts = {"presolve": True}
        if remaining > 0:
            solver_opts["time_limit"] = remaining

        res = opt.linprog(
            c,
            A_ub=C,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options=solver_opts,
        )

        # Clean up the large matrix early for the next iteration
        del C

        if not res.success:
            # fallback: a small random perturbation
            a += np.random.randn(n) * (target_sum * 0.005)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            continue

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 < 1e-12:
            # nothing useful – random jitter
            a += np.random.randn(n) * (target_sum * 0.005)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            continue

        # Scale g0 to have the required ℓ₁‑norm (still non‑negative)
        g = g0 * (target_sum / sum_g0)

        # ------------------------------------------------------------------
        # Try to improve by mixing a with g (line‑search over step sizes)
        improved = False
        for t in t_candidates:
            a_new = (1.0 - t) * a + t * g
            a_new = _project_to_simplex(a_new, target_sum)
            new_score = _score(a_new)

            if new_score < cur_score - 1e-12:
                a = a_new
                cur_score = new_score
                improved = True
                if new_score < best_score - 1e-12:
                    best_score = new_score
                    best_seq = a.copy()
                    last_improve = outer
                    print(f"[Iter {outer:04d}] NEW BEST  score={best_score:.6f}")
                break

        # ------------------------------------------------------------------
        # Stagnation handling
        if not improved and (outer - last_improve) > 120:
            # random restart around the current best
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.003)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            last_improve = outer
            print(f"[Iter {outer:04d}] RESTART (stagnation)")

        # occasional progress report
        if outer % 10 == 0:
            elapsed = time.time() - start_time
            print(f"[Iter {outer:04d}] elapsed={elapsed:.1f}s  cur={cur_score:.6f}  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final deterministic hill‑climb (tiny mass transfers)
    for _ in range(3000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.003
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

    # ------------------------------------------------------------------
    # Final official evaluation (the evaluator also clips, but our data are safe)
    final_score = evaluate_sequence(best_seq.tolist())
    total_time = time.time() - start_time
    print(f"[DONE] outer_iters={outer} time={total_time:.1f}s "
          f"best_score={best_score:.6f} final_score={final_score:.6f}")

    # Return plain Python list as required by the harness
    return best_seq.tolist()