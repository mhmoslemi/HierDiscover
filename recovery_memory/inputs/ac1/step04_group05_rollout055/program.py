"""
Hybrid LP + smooth‑max gradient descent for the self‑convolution
peak minimisation problem.

* Phase 1 – tiny LP refinement (n≈1200).  Starting from a simple
  interpolated or random step‑function we solve a linear programme
  max ∑bₖ  s.t. f * b ≤ M (M = max (f*f)).  The LP solution is mixed
  back into the current vector with a small step‑size; repeating a few
  times yields a very good initial shape.

* Phase 2 – hierarchical up‑sampling.  The improved shape is linearly
  interpolated to larger lengths (≈8000) and projected onto the
  ℓ₁‑simplex Σa = √(2 n).

* Phase 3 – smooth‑max gradient descent.  The objective max (a*a) is
  approximated by a soft‑max with a temperature γ that grows during the
  run.  A Euclidean gradient of the smoothed objective is obtained by
  a single FFT‑based correlation, followed by a projected line‑search.
  The step‑size is adapted automatically.

* Phase 4 – final load‑balancing and sub‑gradient polishing (as in the
  reference code).

The routine respects the 1000 s wall‑time limit, prints progress
messages and returns the best coefficient list found.
"""

import time
import math
import numpy as np
import scipy.optimize
import scipy.sparse

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of a vector onto {x ≥ 0, Σx = z}."""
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
    # re‑scale to eliminate tiny drift
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _full_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a*a via a power‑of‑two FFT (real‑valued)."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())          # next pow‑2 ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _grad_softmax(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of  Σ_i w_i (a*a)_i  w.r.t. a,  where w_i ≥ 0, Σw_i = 1.

    Using the identity  ∂/∂a (a*a)_i = 2·a_{i‑j},
    the gradient is 2·corr(w, a).  The correlation is obtained by a
    single FFT‑based convolution with the reversed a.
    """
    n = a.shape[0]
    m = len(w)                    # m = 2n‑1
    size = 1 << ((m + n - 1).bit_length())
    fw = np.fft.rfft(w, n=size)
    fa_rev = np.fft.rfft(a[::-1], n=size)
    corr_full = np.fft.irfft(fw * fa_rev, n=size)
    start = n - 1                 # index where lag 0 appears
    grad = 2.0 * corr_full[start:start + n]
    return grad


# ----------------------------------------------------------------------
def _build_lp_matrix(f: np.ndarray) -> scipy.sparse.csc_matrix:
    """
    Build the (2n‑1) × n matrix A such that (f * b)_i = (A @ b)_i .
    Entry A[i, j] = f[i‑j] if 0 ≤ i‑j < n, else 0.
    """
    n = f.shape[0]
    rows = []
    cols = []
    data = []
    for i in range(2 * n - 1):
        lo = max(0, i - (n - 1))
        hi = min(n - 1, i)
        js = np.arange(lo, hi + 1, dtype=int)
        rows.extend([i] * len(js))
        cols.extend(js.tolist())
        data.extend(f[i - js].tolist())
    A = scipy.sparse.coo_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    return A.tocsc()


# ----------------------------------------------------------------------
def _lp_improvement_step(f: np.ndarray, M: float, target_sum: float) -> tuple[np.ndarray, float]:
    """
    Perform one LP‑based improvement of the current vector f.

    Returns the (potentially) improved vector and its new peak value.
    """
    n = f.shape[0]
    # Linear programme:
    #   maximise   Σ b_j          → minimise  -Σ b_j
    #   subject to  (f * b)_i ≤ M,  b_j ≥ 0
    A = _build_lp_matrix(f)                     # (2n‑1) × n
    b_vec = np.full(2 * n - 1, M, dtype=float) # RHS of the inequality
    c = -np.ones(n)                             # minimise –Σ b_j
    bounds = [(0, None)] * n

    res = scipy.optimize.linprog(c, A_ub=A, b_ub=b_vec,
                                 bounds=bounds, method='highs',
                                 options={'presolve': True})
    if not res.success:
        # LP failed – just return the original vector
        return f, M

    b = res.x
    sum_b = b.sum()
    if sum_b <= 0:
        return f, M

    # Rescale to the ℓ₁‑simplex required by the evaluator
    scale = target_sum / sum_b
    g = b * scale

    # Mix the new candidate with the old one (small step)
    t = 0.20
    f_new = (1.0 - t) * f + t * g
    f_new = np.maximum(f_new, 0.0)
    f_new = _project_to_simplex(f_new, target_sum)

    conv_new = _full_convolution(f_new)
    M_new = conv_new.max()

    # The LP guarantees that (f * g) ≤ M; with a modest mixing weight
    # the new self‑convolution does not increase the peak noticeably.
    if M_new <= M * (1 + 1e-12):
        return f_new, M_new
    else:
        # fall back to the original vector
        return f, M


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step function minimising `evaluate_sequence`.
    Returns the best coefficient list found before the time budget expires.
    """
    np.random.seed(seed)
    start = time.time()
    # keep a small safety margin for the final polishing phase
    deadline = start + budget_s - 5.0

    # ------------------------------------------------------------------
    # Determine a base length and a final target length.
    base_seq = globals().get("height_sequence_1")
    n0 = len(base_seq) if isinstance(base_seq, (list, np.ndarray)) else 1500

    # final length – the original code used 8000, we keep the same cap.
    n_target = min(8000, max(2500, int(2.2 * n0)))

    # ------------------------------------------------------------------
    # -------------------------------------------------- Phase 1: LP bootstrap
    # Use a modest size for the LP (fast, yet expressive).
    n_lp = min(1400, max(800, n_target // 5))
    if base_seq is not None:
        # interpolate the supplied sequence to the LP size
        base_arr = np.asarray(base_seq, dtype=float)
        x_old = np.arange(base_arr.size)
        x_new = np.linspace(0, base_arr.size - 1, n_lp)
        a = np.interp(x_new, x_old, base_arr)
    else:
        a = np.random.rand(n_lp)

    target_sum_lp = math.sqrt(2.0 * n_lp)
    a = _project_to_simplex(a, target_sum_lp)

    # run a handful of LP improvement steps (time‑controlled)
    lp_steps = 0
    while time.time() < deadline - 30.0 and lp_steps < 12:
        conv = _full_convolution(a)
        M = conv.max()
        a_new, M_new = _lp_improvement_step(a, M, target_sum_lp)
        if M_new < M - 1e-10:
            a = a_new
            lp_steps += 1
        else:
            # no improvement – break early
            break

    # --------------------------------------------------- Phase 2: up‑sample
    # Interpolate to the final target length
    x_old = np.arange(a.shape[0])
    x_new = np.linspace(0, a.shape[0] - 1, n_target)
    a = np.interp(x_new, x_old, a)
    target_sum = math.sqrt(2.0 * n_target)
    a = _project_to_simplex(a, target_sum)

    # --------------------------------------------------- Phase 3: smooth‑max gradient descent
    conv = _full_convolution(a)
    cur_max = conv.max()
    best_a = a.copy()
    best_max = cur_max

    # parameters for the adaptive schedule
    step_factor = 0.5                # initial step‑size multiplier
    gamma_start = 0.5
    gamma_end = 30.0
    iter_no = 0
    last_improve_iter = 0
    max_no_improve = 200_000

    while time.time() < deadline - 8.0:
        iter_no += 1
        elapsed = time.time() - start
        total_allowed = deadline - start - 8.0
        # linear increase of the softmax inverse temperature
        gamma = gamma_start + (gamma_end - gamma_start) * (elapsed / total_allowed)
        # compute soft‑max weights
        max_c = conv.max()
        exps = np.exp(gamma * (conv - max_c))
        w = exps / (exps.sum() + 1e-30)

        # gradient of the smoothed objective
        grad = _grad_softmax(a, w)
        norm_g = np.linalg.norm(grad)
        if norm_g == 0.0:
            break

        # back‑tracking line search
        improved = False
        for factor in (step_factor, step_factor * 0.5, step_factor * 0.25):
            step = factor * target_sum / (norm_g + 1e-20)
            a_cand = a - step * grad
            a_cand = np.maximum(a_cand, 0.0)
            a_cand = _project_to_simplex(a_cand, target_sum)

            conv_cand = _full_convolution(a_cand)
            new_max = conv_cand.max()
            if new_max < cur_max - 1e-12:
                a, conv, cur_max = a_cand, conv_cand, new_max
                step_factor = min(1.0, factor * 1.3)   # grow a bit on success
                improved = True
                break
        if not improved:
            step_factor *= 0.5
            # occasional random jitter to escape plateaus
            if np.random.rand() < 0.02:
                a += np.random.randn(n_target) * (target_sum * 0.001)
                a = np.maximum(a, 0.0)
                a = _project_to_simplex(a, target_sum)
                conv = _full_convolution(a)
                cur_max = conv.max()

        # keep the best ever seen
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = a.copy()
            last_improve_iter = iter_no

        # simple stagnation handling – restart from the best seen
        if iter_no - last_improve_iter > max_no_improve:
            a = best_a.copy()
            a += np.random.randn(n_target) * (target_sum * 0.0015)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            conv = _full_convolution(a)
            cur_max = conv.max()
            last_improve_iter = iter_no
            print(f"[{iter_no:07d}] RESTART cur_max={cur_max:.6f}")

        # light progress report
        if iter_no % 150_000 == 0:
            print(f"[{iter_no:07d}] elapsed={elapsed:.1f}s cur_max={cur_max:.6f} best_max={best_max:.6f}")

    # --------------------------------------------------- Phase 4: greedy load‑balancing
    a = best_a.copy()
    conv = _full_convolution(a)
    cur_max = conv.max()

    while time.time() < deadline - 4.0:
        max_val = cur_max
        max_idx = np.where(conv == max_val)[0]

        # compute per‑index load contributed to the current peak(s)
        load = np.zeros(n_target)
        for k in max_idx:
            lo = max(0, k - (n_target - 1))
            hi = min(n_target - 1, k)
            idx = np.arange(lo, hi + 1, dtype=int)
            load[idx] += a[k - idx]

        src = np.argmax(load * a)   # high load & high mass
        dst = np.argmin(load)       # lowest load
        if src == dst or a[src] <= 0.0:
            break

        eps = a[src] * 0.015        # move ~1.5 % of source mass
        if eps <= 0.0:
            break

        a_tmp = a.copy()
        a_tmp[src] -= eps
        a_tmp[dst] += eps
        conv_tmp = _full_convolution(a_tmp)
        new_max = conv_tmp.max()
        if new_max < cur_max - 1e-12:
            a, conv, cur_max = a_tmp, conv_tmp, new_max
            if cur_max < best_max:
                best_max, best_a = cur_max, a.copy()
        else:
            # try a smaller transfer on the next loop iteration
            eps *= 0.5
            if eps < 1e-12:
                break

    # ------------------------------------------------------------------
    total_time = time.time() - start
    final_score = evaluate_sequence(best_a.tolist())
    print(f"[DONE] time={total_time:.1f}s best_max={best_max:.6f} final_score={final_score:.6f}")

    return best_a.tolist()