"""
Propose a low‑peak step‑height sequence.

Algorithm
---------
1. Initialise a sequence of length n (default 2500) on the simplex
   Σa = √(2 n).  If a previous best sequence exists, it is interpolated to
   the chosen length.

2. Iteratively improve the sequence by solving a linear programme:
   maximise Σb  subject to  a∗b ≤ M  and  b ≥ 0,
   where M = max(a∗a) and “∗” denotes linear convolution.
   The optimiser returns a vector b with a larger ℓ¹‑norm than a
   while respecting the same peak.  After normalising b to the simplex,
   we blend a ← (1‑t) a + t b (t≈0.2).  Repeating this step (≈10–15 times)
   steadily reduces the maximal self‑convolution.

3. Refine the best sequence with a few iterations of non‑smooth
   sub‑gradient descent on the exact max‑convolution (the `subgradient_refine`
   routine from the previous baseline).

4. Finish with a cheap hill‑climber that moves tiny mass quanta
   between random indices.

All updates keep the vector on the simplex {x≥0, Σx=√(2 n)}.
The routine respects the given time budget (default 1000 s) and stores
the final sequence in the global variable `height_sequence_1` for reuse.
"""

import math
import random
import time
import numpy as np
import scipy.linalg
import scipy.optimize

# ----------------------------------------------------------------------
# Projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    rho_arr = np.nonzero(u - cssv / np.arange(1, n + 1) > 0)[0]
    if rho_arr.size == 0:
        theta = 0.0
    else:
        rho = rho_arr[-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w

# ----------------------------------------------------------------------
# Linear convolution via real FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of seq with itself using real FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]

# ----------------------------------------------------------------------
# Sub‑gradient descent on the exact max‑convolution (non‑smooth)
# ----------------------------------------------------------------------
def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 12000,
                       alpha0: float = 0.4):
    """Sub‑gradient descent directly on max(convolution)."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()
        # mask of (almost) maximal entries
        mask = (conv >= max_c - 1e-12).astype(float)
        cnt = mask.sum()
        if cnt > 0:
            w = mask / cnt
        else:
            w = np.zeros_like(conv)

        rev = seq[::-1]
        L = 1
        while L < rev.size + w.size - 1:
            L <<= 1
        rev_f = np.fft.rfft(rev, n=L)
        w_f = np.fft.rfft(w, n=L)
        tmp = np.fft.irfft(rev_f * w_f, n=L)
        grad = 2.0 * tmp[n - 1 : n - 1 + n]   # ∂max/∂a (sub‑gradient)

        direction = -grad
        direction -= direction.mean()        # keep on simplex direction
        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * direction
        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max

# ----------------------------------------------------------------------
# Simple hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
    """Fine‑grained hill climbing that shifts a tiny amount of mass."""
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
        cand = simplex_projection(cand, target_sum)
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.8f}")

    return best_seq

# ----------------------------------------------------------------------
# One LP improvement step (max‑sum b under a∗b ≤ M)
# ----------------------------------------------------------------------
def lp_improve(a: np.ndarray,
               target_sum: float,
               blend_frac: float = 0.2) -> tuple[np.ndarray, float]:
    """
    Solve the LP:
        maximise Σ b_j   s.t.   a∗b ≤ M,   b ≥ 0
    where M = max(a∗a).  Return the blended sequence (1‑t)a + t b̂
    and the new maximal convolution value.
    """
    n = a.shape[0]
    conv = linear_convolution(a)
    M = conv.max()

    # Build Toeplitz matrix T such that (a∗b) = T @ b
    first_col = np.r_[a, np.zeros(n - 1)]
    first_row = np.r_[a[0], np.zeros(n - 1)]
    T = scipy.linalg.toeplitz(first_col, first_row)           # (2n‑1) × n

    # Linear programme data
    c = -np.ones(n)                                          # maximise Σb → minimise -Σb
    A_ub = T
    b_ub = np.full(2 * n - 1, M)
    bounds = [(0, None)] * n

    # Solve with HiGHS – fast for dense LPs
    res = scipy.optimize.linprog(c, A_ub=A_ub, b_ub=b_ub,
                                bounds=bounds, method='highs',
                                options={'presolve': True})
    if not res.success:
        # If the optimiser fails we simply return the original sequence.
        return a, M

    b_opt = res.x
    sum_b = b_opt.sum()
    if sum_b <= 0:
        return a, M

    # Normalise b to the required ℓ¹‑norm
    scale = target_sum / sum_b
    g = b_opt * scale

    # Blend towards g
    new_a = (1.0 - blend_frac) * a + blend_frac * g
    new_a = simplex_projection(new_a, target_sum)

    new_max = linear_convolution(new_a).max()
    return new_a, new_max

# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2  # safety margin

    # --------------------------------------------------------------
    # Choose problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2000, int(prev.size))          # we like a few thousand entries
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)            # required ℓ¹‑norm (scale‑invariant)

    # --------------------------------------------------------------
    # Initial sequence
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        # Interpolate previous best to the current length if needed
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0.0, 1.0, prev.size, endpoint=False)
            xs_new = np.linspace(0.0, 1.0, n, endpoint=False)
            seq = np.interp(xs_new, xs_old, prev)
        else:
            seq = prev.copy()
    else:
        seq = np.full(n, target_sum / n)

    seq = simplex_projection(seq, target_sum)
    best_seq = seq.copy()
    best_val = linear_convolution(best_seq).max()
    print(f"[Init] length={n}, max={best_val:.8f}")

    # --------------------------------------------------------------
    # Phase 1 – LP‑based iterative improvement
    # --------------------------------------------------------------
    lp_iter = 0
    # reserve a couple of seconds for the final refinements
    while time.time() < deadline - 4.0:
        lp_iter += 1
        seq, new_max = lp_improve(seq, target_sum, blend_frac=0.2)
        if new_max < best_val - 1e-8:
            best_val = new_max
            best_seq = seq.copy()
            print(f"[LP {lp_iter}] improved max={best_val:.8f}")
        # occasional small jitter to escape tiny plateaus
        if lp_iter % 5 == 0:
            eps = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    # --------------------------------------------------------------
    # Phase 2 – non‑smooth sub‑gradient refinement
    # --------------------------------------------------------------
    if time.time() < deadline - 2.0:
        sub_deadline = deadline - 0.5
        seq_sub, val_sub = subgradient_refine(best_seq, target_sum,
                                              sub_deadline,
                                              max_iters=8000,
                                              alpha0=0.5)
        if val_sub < best_val:
            best_val = val_sub
            best_seq = seq_sub.copy()
            print(f"[Sub‑grad] new best max={best_val:.8f}")

    # --------------------------------------------------------------
    # Phase 3 – cheap hill‑climber
    # --------------------------------------------------------------
    if time.time() < deadline - 0.1:
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        val_hc = linear_convolution(seq_hc).max()
        if val_hc < best_val:
            best_val = val_hc
            best_seq = seq_hc.copy()
            print(f"[Hill‑climb] new best max={best_val:.8f}")

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_val = linear_convolution(best_seq).max()
    print(f"Search finished – best max={final_val:.8f}, length={len(best_seq)}")

    # make the result available to future runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()