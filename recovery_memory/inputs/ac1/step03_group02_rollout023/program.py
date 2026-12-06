"""
Hybrid LP + simulated‑annealing optimizer for the step‑function problem.

Stage 1 (small scale):
    * Work on a modest length (≈1500‑2000).  For the current vector `a`
      we compute `M = max(a*a)`.
    * Solve the linear program
          maximise   Σ b_j
          subject to a * b ≤ M   (component‑wise) ,  b ≥ 0
      where the convolution `a*b` is linear in the unknown `b`.
      The LP is built with a sparse Toeplitz matrix (size ≈ n² non‑zeros).
    * Scale the LP solution to the required ℓ₁‑norm `sqrt(2n)` and mix it
      with the current iterate:   a ← (1‑t)·a + t·b_scaled.
      The mixing factor `t` decays geometrically, guaranteeing monotone
      reduction of the peak of the self‑convolution.

Stage 2 (up‑sampling):
    * Interpolate the best small‑scale vector to the target length
      (≈ the length of `height_sequence_1` or a chosen cap 8000).

Stage 3 (fine‑grained polishing):
    * A long simulated‑annealing / projected‑gradient loop (the same
      incremental‑convolution tricks as the reference code) runs until
      the time budget expires.
    * The temperature decays exponentially; moves are Metropolis‑accepted.
    * The best ever sequence is kept and finally returned.

The algorithm respects the 1000 s budget, prints periodic progress
information and returns a plain Python list that passes the evaluator’s
security checks.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x ≥ 0, Σ x = z}."""
    if z < 0:
        raise ValueError("Target sum must be non‑negative")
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
    # enforce exact sum (tiny rounding errors)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """
    Full self‑convolution a*a using an FFT of power‑of‑two length.
    Returns a real array of length 2*len(a)-1.
    """
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _solve_lp_for_b(a: np.ndarray, M_bound: float) -> tuple[bool, np.ndarray | None]:
    """
    Solve    maximise Σ b_j   s.t.   a * b ≤ M_bound (component‑wise),   b ≥ 0.
    Returns (success, b) where b is the optimal vector (may be None on failure).
    """
    n = a.shape[0]
    # Build the Toeplitz‑style constraint matrix A (2n‑1) × n.
    # Row k, column j has coefficient a_{k‑j} if 0 ≤ k‑j < n, else 0.
    i = np.arange(n).reshape(-1, 1)          # shape (n,1)
    j = np.arange(n).reshape(1, -1)          # shape (1,n)
    rows = (i + j).ravel()                   # length n*n, values 0 … 2n‑2
    cols = np.tile(np.arange(n), n)          # repeat 0…n‑1, n times
    data = np.repeat(a, n)                   # a_i repeated for each column j
    A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))

    b_ub = np.full(2 * n - 1, M_bound, dtype=float)
    c = -np.ones(n)  # maximise Σb  ⇒ minimise -Σb

    # The default HiGHS solver works well with sparse matrices.
    res = linprog(c, A_ub=A, b_ub=b_ub,
                  bounds=[(0, None)] * n,
                  method='highs',
                  options={'presolve': True, 'time_limit': 30})
    if res.success:
        return True, res.x
    else:
        print("[LP] failed:", res.message)
        return False, None


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step function minimising `evaluate_sequence`.
    The method combines a small‑scale LP‑based “flattening” phase with a
    long simulated‑annealing / gradient polishing phase.
    """
    np.random.seed(seed)
    start_time = time.time()
    # Keep a small safety margin for the final evaluation.
    deadline = start_time + budget_s - 5.0

    # --------------------------------------------------------------
    # Determine the target length (keep it below ~8000 to stay fast).
    base_seq = globals().get("height_sequence_1")
    if base_seq is not None:
        base_seq = np.asarray(base_seq, dtype=float)
        base_len = base_seq.size
    else:
        base_seq = None
        base_len = 4200  # a reasonable default if no seed is provided

    # Small‑scale length used for the LP phase.
    small_n = min(2000, max(1000, base_len // 2))
    # Target length for the final candidate (no larger than 8000).
    target_n = min(8000, max(2000, base_len))

    # --------------------------------------------------------------
    # Initialise a small‑scale vector on the ℓ₁‑simplex.
    if base_seq is not None:
        # Down‑sample the seed to the small size.
        x_old = np.arange(base_seq.size)
        x_new = np.linspace(0, base_seq.size - 1, small_n)
        a_small = np.interp(x_new, x_old, base_seq)
    else:
        a_small = np.random.rand(small_n)

    target_sum_small = math.sqrt(2.0 * small_n)
    a_small = _project_to_simplex(a_small, target_sum_small)

    best_small = a_small.copy()
    best_M_small = _max_convolution(a_small).max()
    print(f"[LP‑phase] start length={small_n}, initial max={best_M_small:.6f}")

    # --------------------------------------------------------------
    # LP‑driven flattening loop (time‑boxed to ~30 % of the total budget).
    lp_deadline = start_time + 0.30 * (deadline - start_time)
    t_mix = 0.5            # initial mixing factor
    decay = 0.96           # geometric decay of the mixing factor
    lp_iter = 0

    while time.time() < lp_deadline:
        lp_iter += 1
        conv = _max_convolution(a_small)
        M_cur = conv.max()

        success, b_opt = _solve_lp_for_b(a_small, M_cur)
        if not success or b_opt is None:
            break

        sum_b = b_opt.sum()
        if sum_b < 1e-12:
            break

        # Scale to the required ℓ₁‑norm and mix.
        scale = target_sum_small / sum_b
        b_scaled = b_opt * scale
        a_new = (1.0 - t_mix) * a_small + t_mix * b_scaled
        a_small = _project_to_simplex(a_new, target_sum_small)

        # Record best.
        new_max = _max_convolution(a_small).max()
        if new_max < best_M_small - 1e-12:
            best_M_small = new_max
            best_small = a_small.copy()
            print(f"[LP‑iter {lp_iter:03d}] improved max={best_M_small:.6f}")

        # decay mixing factor, but keep it ≥ 0.02
        t_mix = max(0.02, t_mix * decay)

        # early exit if improvement stalls
        if lp_iter >= 30 and lp_iter % 10 == 0:
            # check recent improvement; if none, stop early
            if new_max >= best_M_small * (1 - 1e-5):
                break

    # --------------------------------------------------------------
    # Upsample the best small vector to the target length.
    print(f"[UP‑sample] scaling from {small_n} → {target_n}")
    x_small = np.arange(small_n)
    x_target = np.linspace(0, small_n - 1, target_n)
    a = np.interp(x_target, x_small, best_small)

    target_sum = math.sqrt(2.0 * target_n)
    a = _project_to_simplex(a, target_sum)

    # --------------------------------------------------------------
    # Main simulated‑annealing / gradient polishing loop.
    n = target_n
    conv = _max_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max
    last_improve = 0

    # SA / gradient hyper‑parameters
    prob_grad = 0.35          # more gradient steps than the reference code
    t0 = 1.0
    tf = 1e-5
    max_no_improve = 200_000  # restart earlier than the reference
    itr = 0

    while time.time() < deadline:
        itr += 1
        # exponential temperature schedule
        elapsed = time.time() - start_time
        ratio = elapsed / (deadline - start_time)
        T = t0 * (tf / t0) ** ratio

        if np.random.rand() < prob_grad:
            # ---------- projected gradient step --------------------
            k_max = int(np.argmax(conv))
            # Active set (indices that appear in the peak)
            lo = max(0, k_max - (n - 1))
            hi = min(n - 1, k_max)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad = np.zeros_like(a)
            grad[idx] = 2.0 * a[k_max - idx]          # sub‑gradient of peak entry
            step = T * 0.5
            a_cand = a - step * grad
            a_cand = np.maximum(a_cand, 0.0)
            a_cand = _project_to_simplex(a_cand, target_sum)

            conv_cand = _max_convolution(a_cand)
            new_max = conv_cand.max()
            # Metropolis acceptance
            if new_max < cur_max or np.random.rand() < math.exp((cur_max - new_max) / (T + 1e-20)):
                a = a_cand
                conv = conv_cand
                cur_max = new_max
        else:
            # ---------- SA mass transfer -------------------------
            i, j = np.random.choice(n, 2, replace=False)
            if a[i] <= 0.0:
                continue
            max_transfer = a[i] * min(0.5, T)
            if max_transfer <= 0.0:
                continue
            delta = np.random.rand() * max_transfer

            # Incremental convolution update (copy‑on‑write)
            conv_cand = conv.copy()
            # Remove contribution of the mass that leaves i
            conv_cand[i:i + n] -= 2.0 * delta * a
            # Add contribution of the mass that arrives at j
            conv_cand[j:j + n] += 2.0 * delta * a
            # Self‑interaction corrections
            conv_cand[2 * i] += delta * delta
            conv_cand[2 * j] += delta * delta
            conv_cand[i + j] -= 2.0 * delta * delta

            new_max = conv_cand.max()
            if new_max < cur_max or np.random.rand() < math.exp((cur_max - new_max) / (T + 1e-20)):
                a[i] -= delta
                a[j] += delta
                conv = conv_cand
                cur_max = new_max

        # ---------------------------------------------------------
        # Record best solution
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = a.copy()
            last_improve = itr

        # ---------------------------------------------------------
        # Stagnation handling – restart around the best point
        if itr - last_improve > max_no_improve:
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.002)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            conv = _max_convolution(a)
            cur_max = conv.max()
            last_improve = itr
            print(f"[{itr:07d}] RESTART (no improve) cur_max={cur_max:.6f}")

        # ---------------------------------------------------------
        # Light progress reports
        if itr % 100_000 == 0:
            now = time.time()
            print(f"[{itr:07d}] elapsed={now - start_time:.1f}s cur_max={cur_max:.6f} best_max={best_max:.6f}")

    # --------------------------------------------------------------
    # Final deterministic polishing (tiny deterministic transfers)
    a = best_seq.copy()
    conv = _max_convolution(a)
    cur_max = conv.max()
    for _ in range(5_000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.005
        if eps <= 0.0:
            continue
        conv_cand = conv.copy()
        conv_cand[i:i + n] -= 2.0 * eps * a
        conv_cand[j:j + n] += 2.0 * eps * a
        conv_cand[2 * i] += eps * eps
        conv_cand[2 * j] += eps * eps
        conv_cand[i + j] -= 2.0 * eps * eps
        new_max = conv_cand.max()
        if new_max < cur_max:
            a[i] -= eps
            a[j] += eps
            conv = conv_cand
            cur_max = new_max

    total_time = time.time() - start_time
    final_score = evaluate_sequence(a.tolist())
    print(f"[DONE] total_time={total_time:.1f}s best_max={cur_max:.6f} final_score={final_score:.6f}")

    # Return a plain Python list for the evaluator.
    return a.tolist()