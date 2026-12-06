"""
Propose a sequence that minimizes `evaluate_sequence`.

Algorithm
---------
1.  Initialise a feasible step function on the ℓ₁‑simplex
    (∑a = √(2 n)) – use the provided best construction if present,
    otherwise a random start.

2.  **LP‑phase** – repeat while time permits:
        • Compute M = max(a∗a).
        • Solve the linear programme
              maximise   Σ b_j
              subject to b_j ≥ 0
                         (a∗b)_k ≤ M   for all k
          (the convolution matrix is built explicitly).
        • Scale the LP‑solution to the target ℓ₁‑norm and mix
              a ← (1‑t)·a + t·g   (t decreasing from 0.5 toward 0.1).
        • Keep the best sequence seen (lowest M).

   This implements the “alternating optimisation” described in the
   statement and typically reduces the supremum of the self‑convolution
   much faster than pure simulated‑annealing.

3.  **Refinement** – after the LP‑phase perform a few thousand
    sub‑gradient steps on the peak of a∗a with a diminishing step size
    and projection onto the simplex.

4.  **Final hill‑climb** – tiny random mass‑transfer moves (ε‑moves)
    to polish the result.

5.  Return the best list found.  Progress and intermediate bounds are
    printed; the routine respects the supplied time budget (default 1000 s).
"""

import time
import math
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x ≥ 0, Σx = z}."""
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
    # enforce exact sum (tiny numerical errors)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a∗a using an FFT of power‑of‑two length."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """Build the (2n‑1)×n matrix A such that (A·b)_k = (f∗b)_k."""
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    for k in range(rows):
        j_start = max(0, k - (n - 1))
        j_end = min(k, n - 1)
        if j_end >= j_start:
            idx = np.arange(j_start, j_end + 1)
            A[k, idx] = f[k - idx]
    return A


# ----------------------------------------------------------------------
def _lp_step(f: np.ndarray, M: float, target_sum: float) -> np.ndarray | None:
    """
    Solve the LP:
        maximise   Σ b_j
        subject to b_j ≥ 0,
                   (f∗b)_k ≤ M   ∀k .
    Returns the *scaled* vector g (∑g = target_sum) if successful,
    otherwise None.
    """
    n = f.shape[0]
    A = _build_conv_matrix(f)                     # (2n‑1)×n
    c = -np.ones(n)                               # maximise Σb  <=> minimise -Σb
    b_ub = np.full(2 * n - 1, M)
    bounds = [(0.0, None)] * n

    # Solve with HiGHS – generally the fastest dense LP solver in SciPy
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if not res.success:
        return None

    b = res.x
    s = b.sum()
    if s <= 0.0:
        return None
    # Scale to the required ℓ₁‑norm
    g = b * (target_sum / s)
    return g


# ----------------------------------------------------------------------
def _subgradient_refine(a: np.ndarray, target_sum: float,
                        deadline: float, max_iters: int = 20000) -> np.ndarray:
    """
    Perform a few thousand sub‑gradient steps on the peak of a∗a.
    Each step moves a little mass away from the indices that
    participate in the current convolution maximum.
    """
    n = a.shape[0]
    cur_M = _max_convolution(a).max()
    step_factor = 0.8 * target_sum            # raw step magnitude
    for itr in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = _max_convolution(a)
        k_max = int(np.argmax(conv))

        # sub‑gradient of max‑entry (linearised) – 2·a_{k_max‑i}
        grad = np.zeros_like(a)
        lo = max(0, k_max - (n - 1))
        hi = min(n - 1, k_max)
        idx = np.arange(lo, hi + 1, dtype=int)
        grad[idx] = 2.0 * a[k_max - idx]

        # diminishing step size (≈ 1/√t)
        step = step_factor / math.sqrt(itr)
        a_candidate = _project_to_simplex(a - step * grad, target_sum)

        M_candidate = _max_convolution(a_candidate).max()
        if M_candidate < cur_M - 1e-12:
            a = a_candidate
            cur_M = M_candidate
            if itr % 500 == 0:
                print(f"[SUBGD] itr={itr:05d}  M={cur_M:.6f}")

    return a


# ----------------------------------------------------------------------
def _tiny_hill_climb(a: np.ndarray, target_sum: float,
                     deadline: float, steps: int = 2000) -> np.ndarray:
    """
    Final polishing: tiny random transfers (ε‑moves) that keep the
    ℓ₁‑norm fixed and respect non‑negativity.
    """
    n = a.shape[0]
    cur_M = _max_convolution(a).max()
    for _ in range(steps):
        if time.time() >= deadline:
            break
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.005
        if eps <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = _project_to_simplex(cand, target_sum)
        M_cand = _max_convolution(cand).max()
        if M_cand < cur_M:
            a = cand
            cur_M = M_cand
    return a


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: int = 1000,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    The routine combines an LP‑based alternating optimisation with
    sub‑gradient refinement and a final tiny hill‑climb.
    It respects a hard time‑budget and returns the best list found.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0               # safety margin

    # --------------------------------------------------------------
    # Problem size
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    target_sum = math.sqrt(2.0 * n)                     # ℓ₁‑norm target

    # --------------------------------------------------------------
    # Initialise a feasible point on the simplex
    if base_seq is not None and np.random.rand() < 0.7:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.01)   # modest perturbation
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    best_seq = a.copy()
    best_M = _max_convolution(a).max()
    print(f"[INIT] n={n}  target_sum={target_sum:.4f}  M={best_M:.6f}")

    # --------------------------------------------------------------
    # ---------- LP‑based alternating optimisation -----------------
    mix = 0.5                         # initial mixing factor t
    outer_iter = 0
    while time.time() < deadline and outer_iter < 50:
        outer_iter += 1
        conv = _max_convolution(a)
        M = conv.max()

        # solve LP, obtain scaled partner g
        g = _lp_step(a, M, target_sum)
        if g is None:
            print(f"[LP] iteration {outer_iter}: LP failed – aborting LP phase")
            break

        # convex combination
        a_new = (1.0 - mix) * a + mix * g

        M_new = _max_convolution(a_new).max()
        if M_new < M - 1e-12:                 # successful reduction
            a = a_new
            best_seq = a.copy()
            best_M = M_new
            mix = max(0.1, mix * 0.9)          # slowly tighten the step
            print(f"[LP] iter={outer_iter:02d}  M={best_M:.6f}  mix={mix:.3f}")
        else:
            # did not improve – become more conservative
            mix = max(0.05, mix * 0.6)

        # occasional restart from the current best with a tiny jitter
        if outer_iter % 15 == 0:
            a_restart = best_seq + np.random.randn(n) * (target_sum * 0.002)
            a_restart = np.maximum(a_restart, 0.0)
            a_restart = _project_to_simplex(a_restart, target_sum)
            a = a_restart
            print(f"[RESTART] after {outer_iter} LP‑iters – jitter applied")

    # --------------------------------------------------------------
    # --------- Sub‑gradient refinement (fine‑tuning) -------------
    if time.time() < deadline:
        print("[REFINE] starting sub‑gradient refinement")
        a = _subgradient_refine(a, target_sum, deadline,
                                max_iters=20000)
        cur_M = _max_convolution(a).max()
        if cur_M < best_M:
            best_M = cur_M
            best_seq = a.copy()
            print(f"[REFINE] improved M to {best_M:.6f}")

    # --------------------------------------------------------------
    # ------------------- final hill‑climb -----------------------
    if time.time() < deadline:
        print("[CLIMB] final tiny hill‑climb")
        a = _tiny_hill_climb(a, target_sum, deadline,
                             steps=3000)
        cur_M = _max_convolution(a).max()
        if cur_M < best_M:
            best_M = cur_M
            best_seq = a.copy()
            print(f"[CLIMB] improved M to {best_M:.6f}")

    # --------------------------------------------------------------
    # Verify with the official (clipping) evaluator and return
    total_time = time.time() - start_time
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] time={total_time:.1f}s  best_M={best_M:.6f} "
          f"final_score={final_score:.6f}")
    return best_seq.tolist()