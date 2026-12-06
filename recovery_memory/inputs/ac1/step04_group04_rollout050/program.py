"""
Hybrid optimisation for the step‑function bound.
-------------------------------------------------
* Work on the ℓ₁‑simplex (∑a = √(2 n), a_i ≥ 0).
* Three elementary moves are mixed:
  – Gradient descent on the current convolution peak.
  – Simulated‑annealing inspired mass transfer between two indices.
  – An exact linear‑programming boost: maximise Σg under
    the linear constraints (a * g)_k ≤ M (M = max(a*a)).
    The LP is tiny (n variables, 2 n−1 constraints) and solved
    with SciPy‑HiGHS.  The optimiser g_0 is then scaled to the
    target ℓ₁‑norm and mixed into the current a.
* A deterministic “peak‑balancing’’ hill‑climb finishes the run.
* Several problem sizes (n≈2000…5000) are tried sequentially; the
  best sequence found overall is returned.
"""

import math
import time
import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x≥0, sum(x)=z}."""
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
    w *= z / (w.sum() + 1e-20)                 # renormalise numeric drift
    return w


def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


def _transfer_incremental(a: np.ndarray,
                          conv: np.ndarray,
                          i: int,
                          j: int,
                          delta: float) -> np.ndarray:
    """
    Return a copy of `conv` after moving `delta` mass from index i to j.
    The update is exact and O(n).
    """
    n = a.shape[0]
    new = conv.copy()
    # loss from i
    new[i:i + n] -= 2.0 * delta * a
    # gain at j
    new[j:j + n] += 2.0 * delta * a
    # self‑interaction correction (quadratic terms)
    new[2 * i] += delta * delta
    new[2 * j] += delta * delta
    new[i + j] -= 2.0 * delta * delta
    return new


def _solve_lp_max_g(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve  max Σ g_j  s.t. (f * g)_k ≤ M  (k = 0 … 2n−2), g ≥ 0.
    Returns the optimal vector g (may be empty if the LP fails).
    """
    n = f.shape[0]
    # Build the convolution matrix A (2n‑1) × n  :   A[k, j] = f_{k‑j}  (if valid)
    diags = [np.full(n, f[i]) for i in range(n)]   # one diagonal per offset i
    offsets = np.arange(n)                         # 0 … n‑1
    A = sp.diags(diags, offsets, shape=(2 * n - 1, n), format='csc')
    b = np.full(2 * n - 1, M, dtype=float)
    c = -np.ones(n)                               # maximise Σg  ⇔ minimise −Σg
    bounds = [(0.0, None)] * n

    # HiGHS is extremely fast for this size of LP
    res = opt.linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                      method='highs', options={'presolve': True})
    if res.success:
        return res.x
    return None


def _improve_sequence(a0: np.ndarray,
                      total_budget: float,
                      seed: int) -> np.ndarray:
    """
    Main optimiser for a fixed length `n = len(a0)`.
    Runs a mixture of gradient, SA‑transfer and LP‑boost moves until
    `total_budget` seconds have elapsed.
    Returns the best vector found.
    """
    rng = np.random.default_rng(seed)
    n = a0.shape[0]
    target_sum = math.sqrt(2.0 * n)

    a = a0.copy()
    conv = _max_convolution(a)
    cur_max = conv.max()

    best_a = a.copy()
    best_max = cur_max

    start = time.time()
    deadline = start + total_budget
    it = 0
    last_improve = 0
    max_no_improve = 150_000        # restart after this many idle iterations

    # probabilities for the three move types
    prob_grad = 0.45
    prob_transfer = 0.45
    prob_lp = 0.10

    while time.time() < deadline:
        it += 1
        # temperature (exponential cooling)
        elapsed = time.time() - start
        ratio = elapsed / total_budget
        T = 1.0 * (1e-5 / 1.0) ** ratio

        move = rng.random()
        # ---------------------------------------------------- gradient move
        if move < prob_grad:
            k = int(np.argmax(conv))
            lo = max(0, k - (n - 1))
            hi = min(n - 1, k)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad = np.zeros_like(a)
            grad[idx] = 2.0 * a[k - idx]

            step = T * 0.7
            cand = a - step * grad
            cand = np.maximum(cand, 0.0)
            cand = _project_to_simplex(cand, target_sum)
            conv_cand = _max_convolution(cand)
            new_max = conv_cand.max()

            if new_max < cur_max or rng.random() < math.exp((cur_max - new_max) / (T + 1e-20)):
                a = cand
                conv = conv_cand
                cur_max = new_max

        # ---------------------------------------------------------- SA transfer
        elif move < prob_grad + prob_transfer:
            if a.sum() == 0.0:
                continue
            src = rng.choice(n, p=a / a.sum())
            dst = rng.integers(0, n - 1)
            while dst == src:
                dst = rng.integers(0, n - 1)

            if a[src] <= 0.0:
                continue
            max_transfer = a[src] * min(0.5, T)
            if max_transfer <= 0.0:
                continue
            delta = rng.random() * max_transfer

            conv_cand = _transfer_incremental(a, conv, src, dst, delta)
            new_max = conv_cand.max()

            if new_max < cur_max or rng.random() < math.exp((cur_max - new_max) / (T + 1e-20)):
                a[src] -= delta
                a[dst] += delta
                conv = conv_cand
                cur_max = new_max

        # --------------------------------------------------------------- LP boost
        else:
            M = cur_max
            g0 = _solve_lp_max_g(a, M)
            if g0 is not None:
                sum_g0 = g0.sum()
                if sum_g0 > 0.0:
                    g = g0 * (target_sum / sum_g0)
                    # modest mixing step
                    α = 0.22
                    cand = (1.0 - α) * a + α * g
                    cand = _project_to_simplex(cand, target_sum)
                    conv_cand = _max_convolution(cand)
                    new_max = conv_cand.max()
                    if new_max < cur_max or rng.random() < math.exp((cur_max - new_max) / (T + 1e-20)):
                        a = cand
                        conv = conv_cand
                        cur_max = new_max

        # -------------------------------------------------------- bookkeeping
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_a = a.copy()
            last_improve = it

        # --------------------------------------------------- stagnation handling
        if it - last_improve > max_no_improve:
            a = best_a.copy()
            a += rng.normal(scale=target_sum * 0.006, size=n)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            conv = _max_convolution(a)
            cur_max = conv.max()
            last_improve = it

    # -------------------------------------------------------- final hill‑climb
    a = best_a.copy()
    conv = _max_convolution(a)
    cur_max = conv.max()
    for _ in range(3000):
        k = int(np.argmax(conv))
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        idx = np.arange(lo, hi + 1, dtype=int)
        contrib = a[idx] * a[k - idx]
        src = idx[np.argmax(contrib)]
        dst = int(np.argmin(a))
        if dst == src:
            break
        eps = a[src] * 0.45
        if eps <= 1e-14:
            break
        conv_cand = _transfer_incremental(a, conv, src, dst, eps)
        new_max = conv_cand.max()
        if new_max < cur_max:
            a[src] -= eps
            a[dst] += eps
            conv = conv_cand
            cur_max = new_max
        else:
            # try a smaller step
            eps = a[src] * 0.12
            if eps <= 1e-14:
                break
            conv_cand = _transfer_incremental(a, conv, src, dst, eps)
            if conv_cand.max() < cur_max:
                a[src] -= eps
                a[dst] += eps
                conv = conv_cand
                cur_max = conv_cand.max()
            else:
                break
    return a


def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    The routine tries several problem sizes, uses a hybrid of gradient,
    simulated‑annealing and exact linear‑programming moves, and finally
    applies a deterministic peak‑balancing hill‑climb.
    """
    start = time.time()
    deadline = start + budget_s - 2.0            # safety margin

    # ------------------------------------------------------------------ lengths
    # Use a few different lengths; smaller ones make the LP cheap.
    length_options = [2000, 3000, 4000, 5000]
    # Prefer to start near the size of the previously known construction.
    base = globals().get("height_sequence_1")
    if base is not None:
        base_len = len(base)
        # insert a length close to the known one if it fits the list
        if base_len not in length_options:
            length_options.insert(0, min(max(2000, base_len), 8000))

    best_seq = None
    best_score = math.inf
    attempt = 0

    for n in length_options:
        if time.time() >= deadline:
            break
        remaining = deadline - time.time()
        # allocate at most 250 s per length, but respect the global deadline
        sub_budget = min(250.0, remaining)
        target_sum = math.sqrt(2.0 * n)

        # -------------------------- initialise a (reuse old construction if possible)
        if base is not None and len(base) >= n:
            a0 = np.array(base[:n], dtype=float)
        else:
            rng = np.random.default_rng(seed + attempt)
            a0 = rng.random(n)
        a0 = _project_to_simplex(a0, target_sum)

        # -------------------------- run the optimiser for this length
        a_opt = _improve_sequence(a0, sub_budget, seed + attempt + n)
        seq = a_opt.tolist()
        try:
            score = evaluate_sequence(seq)
        except Exception:                        # safety net
            score = math.inf
        print(f"[attempt {attempt}] n={n} score={score:.6f}")

        if score < best_score:
            best_score = score
            best_seq = seq

        attempt += 1

    # ------------------------------------------------------------------ fallback
    if best_seq is None:
        n = 3000
        target_sum = math.sqrt(2.0 * n)
        best_seq = ([target_sum / n] * n)
        best_score = evaluate_sequence(best_seq)

    total_time = time.time() - start
    print(f"[FINISHED] time={total_time:.1f}s best_score={best_score:.6f}")
    return best_seq