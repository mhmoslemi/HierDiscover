"""
Mixed LP + Simulated‑Annealing optimizer.

Phase 1 – solve a small linear program repeatedly.
         Starting from a uniform (or interpolated) distribution we
         maximise the total ℓ₁‑mass while keeping the self‑convolution
         ≤ the current peak.  Mixing the LP solution back into the
         current vector strictly reduces the peak.

Phase 2 – linear‑interpolate the obtained shape to a larger length
         (≈ 3–4 × more points) and re‑normalise to the simplex
         ∑a = √(2 n).

Phase 3 – targeted simulated‑annealing / projected‑gradient descent.
         Moves are biased towards indices that actually contribute to
         the current maximal convolution entry, which accelerates the
         reduction of the peak.

Phase 4 – a short deterministic hill‑climb with tiny transfers.

The routine respects a 1000 s wall‑time budget and returns the best
sequence found.  All numbers are non‑negative and the final sequence
is projected onto the simplex, so the security checks of
`evaluate_sequence` are satisfied.
"""

import time
import math
import numpy as np
import scipy.linalg
import scipy.optimize


# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, sum(x) = z}."""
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
    # re‑normalise to eliminate tiny numerical drift
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a*a using an FFT of power‑of‑two length."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())  # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _solve_lp_max_sum(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Linear program:
        maximise    Σ b_j
        subject to  b ≥ 0
                    (f * b)[k] ≤ M  for all k=0…2n‑2
    Returns the optimal b (or None if the solver fails).
    """
    n = f.shape[0]
    rows = 2 * n - 1

    # Build the Toeplitz matrix A with A[k,i] = f[k‑i] (zero when out of range)
    col = np.concatenate([f, np.zeros(n - 1)])
    row = np.concatenate([np.array([f[0]]), np.zeros(n - 1)])
    A = scipy.linalg.toeplitz(col, row)          # shape (2n‑1, n)

    c = -np.ones(n)                               # maximise Σ b  → minimise –Σ b
    bounds = [(0, None)] * n
    ub = np.full(rows, M)

    # 'highs' is fast and reliable for dense problems of this size
    res = scipy.optimize.linprog(c, A_ub=A, b_ub=ub, bounds=bounds,
                                 method='highs')
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Mixed LP + SA optimizer for the step‑function evaluation problem.
    Returns a Python list of non‑negative heights.
    """
    np.random.seed(seed)
    start_time = time.time()
    # a few seconds margin for final evaluation
    deadline = start_time + budget_s - 5.0

    # --------------------------------------------------------------
    # Phase 1 – small LP construction
    n_small = 300                         # small enough for fast LPs
    target_sum_small = math.sqrt(2.0 * n_small)

    # initialise – either interpolate the provided base sequence or use uniform
    base_seq = globals().get("height_sequence_1")
    if base_seq is not None:
        base_seq = np.asarray(base_seq, dtype=float)
        x_old = np.arange(base_seq.size)
        x_new = np.linspace(0, base_seq.size - 1, n_small)
        a_small = np.interp(x_new, x_old, base_seq)
    else:
        a_small = np.full(n_small, target_sum_small / n_small)

    # enforce simplex
    a_small = _project_to_simplex(a_small, target_sum_small)

    best_small = a_small.copy()
    best_M_small = _max_convolution(a_small).max()

    max_lp_iters = 30
    mix_factor = 0.5          # initial mixing weight for the LP solution

    for lp_iter in range(max_lp_iters):
        if time.time() >= deadline:
            break

        conv = _max_convolution(a_small)
        M = conv.max()

        b = _solve_lp_max_sum(a_small, M)
        if b is None:
            print(f"[LP] iteration {lp_iter}: solver failure")
            break

        sum_b = b.sum()
        if sum_b <= 0:
            break

        # scale to the correct ℓ₁‑norm
        g = target_sum_small * b / sum_b

        # convex combination of current point and LP result
        a_candidate = (1.0 - mix_factor) * a_small + mix_factor * g
        a_candidate = _project_to_simplex(a_candidate, target_sum_small)

        new_M = _max_convolution(a_candidate).max()
        if new_M < M:
            a_small = a_candidate
            best_small = a_small.copy()
            best_M_small = new_M
            # keep the same mixing weight
        else:
            # no improvement – shrink the mixing weight
            mix_factor *= 0.7
            if mix_factor < 1e-3:
                break

        if lp_iter % 5 == 0:
            print(f"[LP {lp_iter:02d}] M={new_M:.6f} mix={mix_factor:.4f}")

    # --------------------------------------------------------------
    # Phase 2 – up‑sample to a larger size
    n_large = min(8000, max(2000, int(best_small.size * 3)))
    x_small = np.arange(best_small.size)
    x_large = np.linspace(0, best_small.size - 1, n_large)
    a_large = np.interp(x_large, x_small, best_small)

    target_sum_large = math.sqrt(2.0 * n_large)
    a_large = _project_to_simplex(a_large, target_sum_large)

    # --------------------------------------------------------------
    # Phase 3 – targeted simulated‑annealing / gradient descent
    n = n_large
    a = a_large.copy()
    conv = _max_convolution(a)
    cur_max = conv.max()

    best_seq = a.copy()
    best_max = cur_max
    last_improve = 0
    itr = 0

    prob_grad = 0.25          # probability of doing a gradient step
    t0 = 1.0
    tf = 1e-5
    max_no_improve = 200_000

    while time.time() < deadline:
        itr += 1

        # temperature (exponential decay)
        elapsed = time.time() - start_time
        ratio = elapsed / (deadline - start_time)
        T = t0 * (tf / t0) ** ratio

        # current peak index and the active index range that contributes to it
        k_max = int(np.argmax(conv))
        lo = max(0, k_max - (n - 1))
        hi = min(n - 1, k_max)
        idx_range = np.arange(lo, hi + 1, dtype=int)

        # ----------------------------------------------------------
        # decide move type
        if np.random.rand() < prob_grad:
            # ----- projected gradient step -----
            grad = np.zeros_like(a)
            grad[idx_range] = 2.0 * a[k_max - idx_range]      # sub‑gradient of the active peak
            step = T * 0.6
            a_cand = a - step * grad
            a_cand = np.maximum(a_cand, 0.0)
            a_cand = _project_to_simplex(a_cand, target_sum_large)

            conv_cand = _max_convolution(a_cand)
            new_max = conv_cand.max()
            if new_max < cur_max or np.random.rand() < math.exp((cur_max - new_max) / (T + 1e-20)):
                a = a_cand
                conv = conv_cand
                cur_max = new_max

        else:
            # ----- targeted SA transfer -----
            # pick a source index from the active set, weighted by its contribution product
            contrib = a[idx_range] * a[k_max - idx_range]
            if contrib.sum() > 0 and np.random.rand() < 0.7:
                probs = contrib / contrib.sum()
                i = np.random.choice(idx_range, p=probs)
            else:
                i = np.random.choice(n)

            # pick a distinct destination uniformly at random
            j = np.random.choice(n - 1)
            if j >= i:
                j += 1

            if a[i] <= 0.0:
                continue
            max_transfer = a[i] * min(0.5, T)
            if max_transfer <= 0.0:
                continue
            delta = np.random.rand() * max_transfer

            # fast incremental update of the convolution
            conv_cand = conv.copy()
            conv_cand[i:i + n] -= 2.0 * delta * a
            conv_cand[j:j + n] += 2.0 * delta * a
            conv_cand[2 * i] += delta * delta
            conv_cand[2 * j] += delta * delta
            conv_cand[i + j] -= 2.0 * delta * delta

            new_max = conv_cand.max()
            if new_max < cur_max or np.random.rand() < math.exp((cur_max - new_max) / (T + 1e-20)):
                a[i] -= delta
                a[j] += delta
                conv = conv_cand
                cur_max = new_max

        # ----------------------------------------------------------
        # keep best ever seen
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = a.copy()
            last_improve = itr

        # ----------------------------------------------------------
        # restart if we have been stuck too long
        if itr - last_improve > max_no_improve:
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum_large * 0.0015)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum_large)
            conv = _max_convolution(a)
            cur_max = conv.max()
            last_improve = itr
            print(f"[{itr:07d}] RESTART cur_max={cur_max:.6f}")

        # occasional progress report
        if itr % 200_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:07d}] elapsed={elapsed:.1f}s cur_max={cur_max:.6f} best={best_max:.6f}")

    # --------------------------------------------------------------
    # Phase 4 – deterministic polishing with tiny transfers
    a = best_seq.copy()
    conv = _max_convolution(a)
    cur_max = conv.max()
    for _ in range(8000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.004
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

    # return a plain Python list
    return a.tolist()