"""
Hybrid LP → up‑scale → smoothed gradient descent → deterministic peak‑balancing.

* Stage 1 (LP): on a modest length (≈ 2000) solve the linear program
  max Σb   s.t.   (f * b)_k ≤ M  (all k) ,  b ≥ 0.
  The solution is scaled to the target L₁‑norm and mixed with the current
  vector.  A few LP iterations already flatten the convolution dramatically.

* Stage 2: linear interpolation to the final length (≈ 8000).

* Stage 3: minimise a smoothed max (log‑sum‑exp) of the self‑convolution.
  The gradient is obtained by a convolution with the soft‑max weights and
  projected onto the simplex; a back‑tracking line‑search guarantees monotone
  improvement.

* Stage 4: deterministic hill‑climb moving mass from the dominant pair
  (the pair that creates the current peak) to the smallest entry.

All steps honour the constraints required by `evaluate_sequence`.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
# optional import – the LP stage is used only if SciPy is available
try:
    from scipy.optimize import linprog
    _SCIPY_AVAILABLE = True
except Exception:               # pragma: no cover
    _SCIPY_AVAILABLE = False
# ----------------------------------------------------------------------


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project onto the simplex {x ≥ 0, sum(x)=z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, v.shape[0] + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # re‑normalise to eliminate tiny numerical drift
    w *= z / (w.sum() + 1e-20)
    return w


def _conv_fft(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution using a power‑of‑two FFT."""
    n = a.shape[0] + b.shape[0] - 1
    size = 1 << ((n - 1).bit_length())
    fa = np.fft.rfft(a, n=size)
    fb = np.fft.rfft(b, n=size)
    conv = np.fft.irfft(fa * fb, n=size)[:n]
    return conv


def _auto_convolve_fft(a: np.ndarray) -> np.ndarray:
    """Self‑convolution a*a."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


def _objective(a: np.ndarray) -> float:
    """2·n·max(a*a) – the quantity that we finally minimise."""
    n = a.shape[0]
    conv = _auto_convolve_fft(a)
    return 2.0 * n * conv.max()


def _lp_optimize(f: np.ndarray, M: float, target_sum: float):
    """Solve max Σb  s.t. (f*b)_k ≤ M, b ≥ 0.  Returns the scaled direction g."""
    n = len(f)
    rows = 2 * n - 1

    # Build the Toeplitz‐like matrix A (rows × cols)
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j:j + n, j] = f

    c = -np.ones(n, dtype=np.float64)                # maximise Σb  ⇔ minimise –Σb
    bounds = [(0, None)] * n
    res = linprog(
        c,
        A_ub=A,
        b_ub=np.full(rows, M, dtype=np.float64),
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if not res.success:
        return None
    b = res.x
    s = b.sum()
    if s <= 0:
        return None
    # scale to the required L₁‑norm
    g = b * (target_sum / s)
    return g


def _lp_iterative(a0: np.ndarray,
                  target_sum: float,
                  t0: float,
                  max_iters: int,
                  time_budget: float) -> np.ndarray:
    """Iterative LP improvement on a vector a0."""
    a = a0.copy()
    best = a.copy()
    best_val = _objective(a)
    start = time.time()
    t = t0

    for it in range(max_iters):
        if time.time() - start > time_budget:
            break
        M = _auto_convolve_fft(a).max()
        g = _lp_optimize(a, M, target_sum)
        if g is None:
            break
        a = (1.0 - t) * a + t * g
        a = _project_to_simplex(a, target_sum)
        val = _objective(a)
        if val < best_val:
            best_val, best = val, a.copy()
        t = max(0.02, t * 0.9)            # slowly shrink the mixing factor
    return best


def _gradient_from_softmax(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """∇_a  ε·log Σ exp((a*a)/ε)  =  2·conv(a, w_rev) evaluated at proper slice."""
    n = a.shape[0]
    conv2 = _conv_fft(a, w[::-1])               # length = 3n‑2
    idx = 2 * n - 2 - np.arange(n)               # positions that correspond to ∂/∂a_i
    grad = 2.0 * conv2[idx]
    return grad


def _gradient_descent_optimize(a0: np.ndarray,
                               target_sum: float,
                               max_iters: int,
                               time_budget: float) -> np.ndarray:
    """Smoothed gradient descent on the log‑sum‑exp of the convolution."""
    a = a0.copy()
    n = len(a)
    best = a.copy()
    best_val = _objective(a)
    start = time.time()
    eps = None

    for it in range(max_iters):
        if time.time() - start > time_budget:
            break

        conv = _auto_convolve_fft(a)
        m = conv.max()
        # schedule ε – start relatively large and shrink exponentially
        if eps is None:
            eps = m * 0.5
        else:
            eps = m * max(0.1, 0.9 ** (it + 1))

        # soft‑max weights
        w = np.exp((conv - m) / eps)
        w_sum = w.sum()
        if w_sum == 0:
            w = np.full_like(w, 1.0 / w.shape[0])
        else:
            w /= w_sum

        grad = _gradient_from_softmax(a, w)

        # back‑tracking line search (few trials)
        step = 1.0
        improved = False
        for _ in range(12):
            cand = _project_to_simplex(a - step * grad, target_sum)
            val = _objective(cand)
            if val < best_val - 1e-12:
                a = cand
                best_val, best = val, cand.copy()
                improved = True
                break
            step *= 0.5
        if not improved:
            # no improvement – continue with a smaller step next iteration
            continue
    return best


def _transfer_incremental(a: np.ndarray,
                          conv: np.ndarray,
                          i: int,
                          j: int,
                          delta: float) -> np.ndarray:
    """Update the full self‑convolution after moving `delta` from i to j."""
    n = len(a)
    new = conv.copy()
    new[i:i + n] -= 2.0 * delta * a
    new[j:j + n] += 2.0 * delta * a
    new[2 * i] += delta * delta
    new[2 * j] += delta * delta
    new[i + j] -= 2.0 * delta * delta
    return new


def _hill_climb(a: np.ndarray,
                target_sum: float,
                max_iters: int,
                time_budget: float) -> np.ndarray:
    """Deterministic peak‑balancing hill‑climb (exactly as in the reference)."""
    n = len(a)
    conv = _auto_convolve_fft(a)
    cur_max = conv.max()
    start = time.time()

    for _ in range(max_iters):
        if time.time() - start > time_budget:
            break
        k_max = int(np.argmax(conv))
        lo = max(0, k_max - (n - 1))
        hi = min(n - 1, k_max)
        idx = np.arange(lo, hi + 1, dtype=int)
        partner = a[k_max - idx]
        contrib = a[idx] * partner
        src = idx[np.argmax(contrib)]

        dst = int(np.argmin(a))
        if dst == src:
            break
        eps = a[src] * 0.5
        if eps <= 1e-12:
            break

        cand_conv = _transfer_incremental(a, conv, src, dst, eps)
        new_max = cand_conv.max()
        if new_max < cur_max:
            a[src] -= eps
            a[dst] += eps
            conv = cand_conv
            cur_max = new_max
            continue

        # try a smaller step
        eps = a[src] * 0.1
        if eps <= 1e-12:
            break
        cand_conv = _transfer_incremental(a, conv, src, dst, eps)
        new_max = cand_conv.max()
        if new_max < cur_max:
            a[src] -= eps
            a[dst] += eps
            conv = cand_conv
            cur_max = new_max
            continue
        break
    return a


def _upscale(a_small: np.ndarray, n_big: int) -> np.ndarray:
    """Linear interpolation from a_small (len = n0) to length n_big."""
    n0 = len(a_small)
    x0 = np.linspace(0.0, 1.0, n0)
    x1 = np.linspace(0.0, 1.0, n_big)
    a_big = np.interp(x1, x0, a_small)
    a_big = _project_to_simplex(a_big, 1.0)
    return a_big


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000) -> list[float]:
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.

    The method consists of
      1. a few LP‑based refinements on a small problem,
      2. up‑scaling to the final length,
      3. smoothed gradient descent,
      4. deterministic peak‑balancing.
    The best sequence found before the deadline is returned.
    """
    start = time.time()
    deadline = start + budget_s - 5.0                # safety margin

    # ------------------------------------------------------------------
    # 1. LP refinement (only if SciPy is present)
    target_sum = 1.0                                 # we work on the L1‑simplex
    n_small = 2000
    best_small = None
    best_score_small = math.inf

    if _SCIPY_AVAILABLE:
        attempts = 0
        # keep a small reserve for the later stages
        while attempts < 3 and time.time() < deadline - 200:
            rng = np.random.default_rng(seed + attempts)
            a0 = rng.random(n_small)
            a0 = _project_to_simplex(a0, target_sum)

            # allocate ~120 s for one LP run (or whatever is left)
            remaining = deadline - time.time() - 120
            time_for_run = max(30.0, min(120.0, remaining))
            a_opt = _lp_iterative(
                a0, target_sum, t0=0.30,
                max_iters=12,
                time_budget=time_for_run,
            )
            sc = _objective(a_opt)
            print(f"[LP attempt {attempts}] objective={sc:.6f}")
            if sc < best_score_small:
                best_score_small, best_small = sc, a_opt.copy()
            attempts += 1
    # fallback – uniform vector if LP was unavailable or failed
    if best_small is None:
        best_small = np.full(n_small, target_sum / n_small, dtype=np.float64)
        best_score_small = _objective(best_small)

    # ------------------------------------------------------------------
    # 2. Upscale to final length
    n_big = 8000
    a_big = _upscale(best_small, n_big)

    # ------------------------------------------------------------------
    # 3. Smoothed gradient descent (most of the remaining time)
    remaining = deadline - time.time()
    grad_budget = remaining * 0.6                     # 60 % for this stage
    max_grad_iters = 8000
    a_big = _gradient_descent_optimize(
        a_big,
        target_sum,
        max_iters=max_grad_iters,
        time_budget=grad_budget,
    )

    # ------------------------------------------------------------------
    # 4. Deterministic hill‑climb to polish the final answer
    remaining = deadline - time.time()
    a_big = _hill_climb(
        a_big,
        target_sum,
        max_iters=5000,
        time_budget=remaining,
    )

    # ------------------------------------------------------------------
    seq = a_big.tolist()
    # final (official) evaluation – this is what the grader will use
    try:
        final_score = evaluate_sequence(seq)
    except Exception:                                 # pragma: no cover
        final_score = float("inf")
    total_time = time.time() - start
    print(f"[DONE] total_time={total_time:.1f}s final_score={final_score:.6f}")
    return seq