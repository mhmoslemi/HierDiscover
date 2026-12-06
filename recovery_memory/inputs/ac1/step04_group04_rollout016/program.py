"""
LP‑based Frank‑Wolfe optimizer for the max‑convolution bound.

For a non‑negative sequence `a` of length n we keep the ℓ₁‑norm fixed to
√(2 n).  The objective `evaluate_sequence` then equals the maximal
self‑convolution coefficient `M = max (a*a)`.  The algorithm repeatedly
solves the linear program

    max 1ᵀg   subject to   a * g ≤ M ,  g ≥ 0

where `a * g` denotes the (linear) convolution of `a` and `g`.  The LP
solution `g₀` is scaled to the target sum, mixed with `a` and the process
is iterated (the Frank‑Wolfe/conditional‑gradient scheme described in
the statement).  Several independent runs with different random seeds
are performed within the allotted budget; the best sequence found is
returned.

A tiny deterministic “peak‑balancing” hill‑climb is applied after each
run to squeeze a little more out of the final solution.
"""

import time
import math
import numpy as np
import scipy.optimize
import scipy.sparse

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project `v` onto the simplex {x ≥ 0, sum(x)=z}."""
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
    w *= z / (w.sum() + 1e-20)          # kill tiny drift
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return np.maximum(conv, 0.0)


# ----------------------------------------------------------------------
def _transfer_incremental(a: np.ndarray,
                          conv: np.ndarray,
                          i: int,
                          j: int,
                          delta: float) -> np.ndarray:
    """
    Return a copy of `conv` after moving `delta` mass from index i to index j.
    """
    n = a.shape[0]
    new = conv.copy()
    # loss from source i
    new[i:i + n] -= 2.0 * delta * a
    # gain at destination j
    new[j:j + n] += 2.0 * delta * a
    # the three “self‑interaction” correction terms
    new[2 * i] += delta * delta
    new[2 * j] += delta * delta
    new[i + j] -= 2.0 * delta * delta
    return new


# ----------------------------------------------------------------------
def _build_conv_matrix(f: np.ndarray) -> scipy.sparse.csc_matrix:
    """
    Build the sparse matrix A such that (A @ g) == f * g (linear convolution).
    Shape of A is (2*n-1, n).  Entry A[k, j] = f[k-j] if 0 ≤ k-j < n else 0.
    """
    n = f.shape[0]
    nnz = n * n
    rows = np.empty(nnz, dtype=np.int32)
    cols = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=np.float64)

    idx = 0
    for j in range(n):
        rows[idx:idx + n] = np.arange(j, j + n, dtype=np.int32)
        cols[idx:idx + n] = j
        data[idx:idx + n] = f
        idx += n

    return scipy.sparse.csc_matrix((data, (rows, cols)), shape=(2 * n - 1, n))


# ----------------------------------------------------------------------
def _lp_step(f: np.ndarray, target_sum: float, time_deadline: float):
    """
    One Frank‑Wolfe iteration:
      * compute M = max(f*f)
      * solve LP  max Σ g   s.t.  f*g ≤ M,  g ≥ 0
      * scale g to ℓ₁‑norm = target_sum
      * mix f←(1‑t)f + t g   (t=0.2)
    Returns the updated vector and the old peak M (used only for LP
    constraints; the caller recomputes the new peak afterwards).
    """
    n = f.shape[0]
    conv = _max_convolution(f)
    M = conv.max()

    A = _build_conv_matrix(f)
    b = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n)                     # minimise -Σg  ⇔ maximise Σg
    bounds = [(0, None)] * n

    remaining = max(0.0, time_deadline - time.time())
    options = {"time_limit": remaining} if remaining > 0 else {}

    try:
        res = scipy.optimize.linprog(c, A_ub=A, b_ub=b,
                                    bounds=bounds, method='highs',
                                    options=options)
    except Exception:
        # fall back to a call without the time_limit option (older SciPy)
        res = scipy.optimize.linprog(c, A_ub=A, b_ub=b,
                                    bounds=bounds, method='highs')

    if not res.success:
        # LP failed – keep the current vector unchanged
        return f, M

    g0 = res.x
    sum_g0 = g0.sum()
    if sum_g0 <= 0:
        return f, M

    # scale to the required ℓ₁‑norm
    g = g0 * (target_sum / sum_g0)

    # convex combination (step size 0.2)
    t = 0.2
    f_new = (1.0 - t) * f + t * g
    f_new = _project_to_simplex(f_new, target_sum)

    return f_new, M


# ----------------------------------------------------------------------
def _peak_balancing(a: np.ndarray, max_iter: int = 2000) -> np.ndarray:
    """
    Deterministic hill‑climb that repeatedly moves mass from the entry
    contributing most to the current maximal convolution value to the
    globally smallest entry.
    """
    n = a.shape[0]
    conv = _max_convolution(a)

    for _ in range(max_iter):
        k_max = int(np.argmax(conv))
        lo = max(0, k_max - (n - 1))
        hi = min(n - 1, k_max)
        idx = np.arange(lo, hi + 1, dtype=int)

        # contribution of each pair (i, k_max-i) to the peak
        contrib = a[idx] * a[k_max - idx]
        src = idx[np.argmax(contrib)]

        dst = int(np.argmin(a))
        if src == dst:
            break

        eps = a[src] * 0.5
        if eps < 1e-12:
            break

        conv_cand = _transfer_incremental(a, conv, src, dst, eps)
        if conv_cand.max() < conv.max():
            a[src] -= eps
            a[dst] += eps
            conv = conv_cand
            continue

        # try a smaller step
        eps = a[src] * 0.1
        if eps < 1e-12:
            break
        conv_cand = _transfer_incremental(a, conv, src, dst, eps)
        if conv_cand.max() < conv.max():
            a[src] -= eps
            a[dst] += eps
            conv = conv_cand
            break
        else:
            break
    return a


# ----------------------------------------------------------------------
def _run_one_instance(n: int, seed: int, budget_s: float):
    """
    Run a single optimisation instance for at most `budget_s` seconds.
    Returns the best sequence found (as a plain Python list).
    """
    rng = np.random.default_rng(seed)
    start = time.time()
    deadline = start + budget_s - 2.0   # a small safety margin

    target_sum = math.sqrt(2.0 * n)

    # ----- initial vector -------------------------------------------------
    base = globals().get("height_sequence_1")
    if base is not None:
        arr = np.array(base[:n], dtype=float)
        if arr.size < n:
            arr = np.concatenate([arr, np.full(n - arr.size, 1e-8, dtype=float)])
    else:
        arr = rng.random(n)

    arr = np.maximum(arr, 1e-8)               # avoid exact zeros (helps LP)
    arr = _project_to_simplex(arr, target_sum)

    best = arr.copy()
    best_score = evaluate_sequence(best.tolist())
    print(f"[seed {seed}] initial score = {best_score:.6f}")

    it = 0
    while time.time() < deadline:
        it += 1
        arr, _ = _lp_step(arr, target_sum, deadline)

        # cheap score – with our normalisation it equals the current max
        cur_score = evaluate_sequence(arr.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best = arr.copy()
            print(f"[seed {seed} iter {it}] improved to {best_score:.6f}")

        # occasional jitter to escape plateaus
        if it % 10 == 0:
            jitter = rng.normal(scale=target_sum * 5e-4, size=n)
            arr = np.maximum(arr + jitter, 0.0)
            arr = _project_to_simplex(arr, target_sum)

    # ----- final deterministic polishing ----------------------------------
    arr = _peak_balancing(arr, max_iter=3000)
    final_score = evaluate_sequence(arr.tolist())
    if final_score < best_score:
        best_score = final_score
        best = arr.copy()
        print(f"[seed {seed}] post‑polish score = {best_score:.6f}")

    print(f"[seed {seed}] finished after {time.time() - start:.1f}s, best = {best_score:.6f}")
    return best.tolist()


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step function minimising `evaluate_sequence`.
    Multiple independent Frank‑Wolfe/LP runs are launched (different seeds)
    within the time budget; the best sequence over all runs is returned.
    """
    start_time = time.time()
    deadline = start_time + budget_s - 5.0   # keep a few seconds free for finalisation

    # ----- choose a tractable length ------------------------------------
    base = globals().get("height_sequence_1")
    n0 = len(base) if base is not None else 0
    # 1500 … 3000 works well: LP stays fast, yet the bound improves with size.
    n_target = max(1500, min(3000, int(0.33 * n0) if n0 > 0 else 2000))

    best_overall = None
    best_score = math.inf
    attempt = 0

    # ----- run independent instances until time runs out -----------------
    while time.time() < deadline:
        remaining = deadline - time.time()
        if remaining < 30:                     # not enough time for a fresh run
            break
        sub_budget = min(250.0, remaining)     # each run gets ≤250 s
        seq = _run_one_instance(n_target, seed + attempt, sub_budget)

        try:
            score = evaluate_sequence(seq)
        except Exception:
            score = math.inf

        print(f"[overall attempt {attempt}] score = {score:.6f}")
        if score < best_score:
            best_score = score
            best_overall = seq
        attempt += 1

    # ----- fallback (should never be needed) -----------------------------
    if best_overall is None:
        n = n_target
        target_sum = math.sqrt(2.0 * n)
        uniform = np.full(n, target_sum / n, dtype=float)
        best_overall = uniform.tolist()
        best_score = evaluate_sequence(best_overall)

    print(f"[DONE] total_time = {time.time() - start_time:.1f}s, best_score = {best_score:.6f}")
    return best_overall