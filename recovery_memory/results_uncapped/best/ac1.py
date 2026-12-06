```python
"""
Hybrid LP‑refinement + analytic‑family scan + hill‑climbing search.

The algorithm works in four stages:
1. Scan a rich collection of analytic families (U‑shapes, exponentials,
   blocks, random draws) and keep the best shape.
2. Iteratively improve the current best shape by solving a linear program:
   maximise the total mass of a fresh sequence `b` under the constraint
   (f * b) ≤ M, where M is the current maximal auto‑convolution of f.
   The solution is scaled back to the required ℓ¹‑norm and mixed
   with f (optimal mixing factor found by a tiny line‑search).
   This step is guaranteed to never increase the objective and
   quickly drives the bound down.
3. A short hill‑climber performs random mass transfers to escape any
   remaining plateaus.
4. The final sequence is projected onto the admissible simplex
   (non‑negative, Σ a = √(2 n)) and returned.

All operations respect the global time budget (default 1000 s) and
no external files or network I/O are used.
"""

import math
import random
import time
import numpy as np
import scipy.optimize as opt
from scipy.linalg import toeplitz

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
# Fast convolutions via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x (auto‑convolution) using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def linear_convolution_two(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full linear convolution a*b using real FFT."""
    m = a.shape[0] + b.shape[0] - 1
    fa = np.fft.rfft(a, n=m)
    fb = np.fft.rfft(b, n=m)
    conv = np.fft.irfft(fa * fb, n=m)
    return conv


# ----------------------------------------------------------------------
# Fast evaluation (max of auto‑convolution) – assumes sum = √(2n)
# ----------------------------------------------------------------------
def fast_score(seq: np.ndarray) -> float:
    """Return max entry of the auto‑convolution; equal to the true score."""
    return linear_convolution(seq).max()


# ----------------------------------------------------------------------
# Linear‑programming refinement: maximise Σ b under (f * b) ≤ M
# ----------------------------------------------------------------------
def solve_lp_max_sum(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve  max Σ b_j   s.t. f * b ≤ M,  b ≥ 0.
    Returns the optimal vector b (may be dense) or None on failure.
    """
    n = f.shape[0]
    # Build the full convolution matrix A where (A @ b)[k] = (f*b)_k
    # A is a (2n‑1) × n Toeplitz matrix with first column (f,0,…,0)
    c = np.concatenate([f, np.zeros(n - 1, dtype=f.dtype)])
    r = np.concatenate([f[:1], np.zeros(n - 1, dtype=f.dtype)])
    A = toeplitz(c, r)                     # shape (2n‑1, n)

    # Linear program data
    obj = -np.ones(n)                      # maximise Σb  → minimise –Σb
    ub = np.full(2 * n - 1, M)             # RHS of A @ b ≤ M
    bounds = [(0, None)] * n

    # Solve with HiGHS (fast interior‑point/simplex)
    res = opt.linprog(obj, A_ub=A, b_ub=ub, bounds=bounds, method="highs")
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
# Analytic families + random blockwise shapes (used in phase 1)
# ----------------------------------------------------------------------
def generate_families(n: int, target_sum: float):
    """Yield (candidate_vector, label) pairs for a given length."""
    # 1. Uniform
    yield np.ones(n), "uniform"

    # 2. Exponential decreasing / increasing
    for r in np.linspace(0.4, 0.99, 12):
        yield np.power(r, np.arange(n)), f"exp_dec r={r:.3f}"
        yield np.power(r, np.arange(n)[::-1]), f"exp_inc r={r:.3f}"

    # 3. Power‑law decreasing / increasing
    for p in np.linspace(0.6, 2.5, 10):
        y = 1.0 / np.power(np.arange(1, n + 1), p)
        yield y, f"pow_dec p={p:.2f}"
        yield y[::-1], f"pow_inc p={p:.2f}"

    # 4. Symmetric high‑mass blocks at both ends
    for frac in [0.02, 0.05, 0.08, 0.12]:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz < 0:
            continue
        for mass in [0.5, 0.65, 0.8]:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / max(1, inner_sz)
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            yield cand, f"sym_piece outer={outer_sz} mass={mass:.2f}"

    # 5. Single‑side heavy block
    for frac in [0.02, 0.05, 0.1, 0.15]:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - outer_sz
        for mass in [0.5, 0.7, 0.9]:
            outer_val = mass * target_sum / outer_sz
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            yield cand, f"piecewise outer={outer_sz} mass={mass:.2f}"

    # 6. Distance‑to‑centre powers (U‑shaped)
    mid = (n - 1) / 2.0
    dist = np.abs(np.arange(n) - mid)
    for p in np.linspace(0.2, 3.0, 15):
        cand = (dist + 1e-9) ** p
        yield cand, f"dist_pow p={p:.2f}"

    # 7. Exponential of distance
    for a in np.linspace(0.01, 0.07, 7):
        cand = np.exp(a * dist)
        yield cand, f"exp_dist a={a:.3f}"

    # 8. Symmetric exponential tails
    for r in [0.4, 0.5, 0.6, 0.7]:
        cand = np.power(r, np.arange(n)) + np.power(r, np.arange(n)[::-1])
        yield cand, f"sym_exp_tails r={r:.2f}"

    # 9. Half‑sine and parabola
    i = np.arange(n)
    sin_cand = np.sin(np.pi * (i + 0.5) / n)
    yield sin_cand, "half_sine"
    yield sin_cand[::-1], "half_sine_rev"

    parab = 1.0 - ((2 * i / (n - 1) - 1) ** 2)
    parab = np.maximum(parab, 0.0)
    yield parab, "parabola"
    yield parab[::-1], "parabola_rev"

    # 10. Random draws for diversity
    for _ in range(6):
        yield np.random.rand(n), f"rand{_}"
    for alpha in [0.2, 0.5, 1.0, 2.0]:
        yield np.random.gamma(alpha, size=n), f"gamma α={alpha}"

    # 11. Random blockwise piecewise‑constant families
    for block_id in range(12):
        B = random.randint(2, 6)                     # number of blocks
        lengths = np.random.dirichlet(np.ones(B)) * n
        lens_int = np.maximum(np.round(lengths).astype(int), 1)
        diff = n - lens_int.sum()
        while diff != 0:
            idx = random.randint(0, B - 1)
            if diff > 0:
                lens_int[idx] += 1
                diff -= 1
            else:
                if lens_int[idx] > 1:
                    lens_int[idx] -= 1
                    diff += 1
        heights = np.random.rand(B) + 0.1
        seq = np.repeat(heights, lens_int)[:n]
        yield seq, f"rand_blocks_{block_id}_B{B}"

    # 12. Previous global best (if available)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.shape[0] == n:
            yield prev, "prev_best"


# ----------------------------------------------------------------------
# Main entry point required by the platform.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.5   # tiny safety margin

    # --------------------------------------------------------------
    # Choose a problem size.
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        n = len(globals()["height_sequence_1"])
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
    else:
        n = 2000
        init_seq = np.random.rand(n)

    target_sum = math.sqrt(2.0 * n)
    init_seq = simplex_projection(init_seq, target_sum)

    best_seq = init_seq.copy()
    best_val = fast_score(best_seq)
    print(f"Initial fast score (max conv) = {best_val:.6f} for n={n}")

    # --------------------------------------------------------------
    # Phase 1 – scan analytic families (fast, cheap).
    # --------------------------------------------------------------
    print("[Phase 1] scanning analytic families")
    for cand_raw, label in generate_families(n, target_sum):
        if time.time() >= deadline - 5.0:
            break
        cand = np.clip(cand_raw, 0.0, 1000.0)
        cand = simplex_projection(cand, target_sum)
        val = fast_score(cand)
        if val < best_val - 1e-12:
            best_val = val
            best_seq = cand.copy()
            print(f"[family:{label}] new best = {val:.6f}")

    # --------------------------------------------------------------
    # Phase 2 – LP‑based refinement (guaranteed monotone improvement).
    # --------------------------------------------------------------
    print("[Phase 2] LP refinement")
    lp_iter = 0
    max_lp_iters = 25
    while time.time() < deadline - 4.0 and lp_iter < max_lp_iters:
        seq = best_seq.copy()
        conv_f = linear_convolution(seq)
        M = conv_f.max()

        # Linear program: maximise total mass while keeping f*b ≤ M
        b = solve_lp_max_sum(seq, M)
        if b is None:
            print("[LP] failed to solve – aborting LP loop")
            break
        sum_b = b.sum()
        if sum_b == 0.0:
            break

        # Scale to the required ℓ¹‑norm
        g = b * (target_sum / sum_b)

        # Pre‑compute the three convolutions needed for mixing
        conv_g = linear_convolution(g)
        conv_f_g = linear_convolution_two(seq, g)

        # ------------------------------------------------------------------
        # Find the mixing coefficient t ∈ [0,1] that minimises the max.
        # ------------------------------------------------------------------
        # coarse grid
        t_grid = np.linspace(0.0, 1.0, 21)
        best_t = 0.0
        best_max = M
        for t in t_grid:
            mixed = ((1 - t) ** 2) * conv_f + 2 * t * (1 - t) * conv_f_g + (t ** 2) * conv_g
            cur = mixed.max()
            if cur < best_max:
                best_max = cur
                best_t = t
        # refined neighbourhood around the best coarse point
        lo = max(0.0, best_t - 0.05)
        hi = min(1.0, best_t + 0.05)
        t_fine = np.linspace(lo, hi, 21)
        for t in t_fine:
            mixed = ((1 - t) ** 2) * conv_f + 2 * t * (1 - t) * conv_f_g + (t ** 2) * conv_g
            cur = mixed.max()
            if cur < best_max:
                best_max = cur
                best_t = t

        # Update the sequence (projection restores exact sum)
        new_seq = (1.0 - best_t) * seq + best_t * g
        new_seq = simplex_projection(new_seq, target_sum)
        new_val = fast_score(new_seq)

        # LP steps are monotone (but numerical noise may cause tiny increases)
        if new_val < best_val - 1e-12:
            print(f"[LP iter {lp_iter:2d}] improvement: {best_val:.6f} → {new_val:.6f} (t={best_t:.4f})")
        else:
            print(f"[LP iter {lp_iter:2d}] no improvement (t={best_t:.4f})")
        best_seq = new_seq
        best_val = new_val
        lp_iter += 1

    # --------------------------------------------------------------
    # Phase 3 – cheap hill‑climber (mass transfers).
    # --------------------------------------------------------------
    print("[Phase 3] hill climbing")
    hc_iter = 0
    while time.time() < deadline - 1.0:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] <= 0.0:
            continue
        # occasional larger steps
        if random.random() < 0.3:
            eps = min(0.02 * target_sum / n, 0.5 * best_seq[i])
        else:
            eps = min(0.005 * target_sum / n, 0.5 * best_seq[i])
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = simplex_projection(cand, target_sum)  # keep feasible
        cur_val = fast_score(cand)
        if cur_val < best_val - 1e-12:
            best_val = cur_val
            best_seq = cand
            print(f"[HC iter {hc_iter:6d}] new best max = {best_val:.6f}")
        hc_iter += 1

    # --------------------------------------------------------------
    # Final safety projection (clip to evaluator’s hard limits)
    # --------------------------------------------------------------
    best_seq = np.clip(best_seq, 0.0, 1000.0)
    best_seq = simplex_projection(best_seq, target_sum)

    # Evaluate with the provided function (includes any last‑minute clipping)
    try:
        true_score = evaluate_sequence(best_seq.tolist())
    except Exception as exc:
        true_score = None
        print("Warning: evaluate_sequence raised an exception:", exc)

    print(f"\nSearch finished – best fast score = {best_val:.6f} – "
          f"true evaluate_sequence = {true_score}")

    # Export for possible reuse in later runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()
```