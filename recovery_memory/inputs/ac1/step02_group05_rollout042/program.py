"""
Hybrid optimizer for the ℓ∞‑convolution bound.

The objective to minimise is
    2·n·max(a⊛a) / (∑a)²   (scale‑invariant).

The algorithm mixes three ideas:

1.  **Sub‑gradient step on the worst convolution entry**  
    – locate the index where the auto‑convolution is maximal,  
    – compute the exact gradient of that entry (a simple shift of `a`),  
    – take an additive (or multiplicative) projected step on the simplex.

2.  **Occasional soft‑max (log‑sum‑exp) gradient with a fast FFT‑based
    convolution** – this gives a smoother descent direction and helps
    flatten many large entries simultaneously.

3.  **Exploratory restarts**  
    – when the search stagnates a new candidate is generated from a
    random Fourier phase spectrum (constant magnitude, random phase),
      projected back onto the simplex;  
    – a cheap linear‑program (SciPy `linprog`) is also called from
    time to time to obtain a direction that strictly respects the
    current maximal convolution bound.

All heavy work (convolution, gradient, scoring) uses NumPy/FFT and is
vectorised, allowing tens of thousands of iterations in the 1000 s
budget.  The best sequence seen so far is returned as a plain Python
list.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x≥0, Σx = z}."""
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
    # numerical guard: enforce exact sum
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _linear_convolution(a: np.ndarray) -> np.ndarray:
    """Linear (non‑circular) convolution a*a using FFT – O(n log n)."""
    n = a.shape[0]
    # next power of two ≥ 2·n‑1  (fast for FFT)
    L = 1 << ((2 * n - 1).bit_length())
    A = np.fft.rfft(a, n=L)
    conv = np.fft.irfft(A * A, n=L)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _softmax_weights(conv: np.ndarray, beta: float) -> np.ndarray:
    """Soft‑max (log‑sum‑exp) weights over the convolution entries."""
    max_c = conv.max()
    w = np.exp(beta * (conv - max_c))
    s = w.sum()
    if s == 0.0:                         # under‑flow guard
        return np.full_like(conv, 1.0 / conv.size)
    return w / s


# ----------------------------------------------------------------------
def _solve_lp(a: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve  max Σ b_j   s.t.   T(a)·b ≤ M ,  b ≥ 0,
    where T(a) is the linear‑convolution matrix of `a`.
    Returns the optimal b (may be all zeros) or None on failure.
    """
    try:
        from scipy.optimize import linprog
    except Exception:                # SciPy not present – give up gracefully
        return None

    n = a.shape[0]
    size = 2 * n - 1

    # Build the (size × n) convolution matrix row‑by‑row.
    # C[k, i] = a[k‑i]  if 0≤k‑i<n else 0
    C = np.zeros((size, n), dtype=float)
    for i in range(n):
        C[i : i + n, i] = a
    # Linear program: maximise sum(b)  → minimise -sum(b)
    c = -np.ones(n, dtype=float)
    res = linprog(
        c,
        A_ub=C,
        b_ub=np.full(size, M, dtype=float),
        bounds=[(0, None)] * n,
        method="highs",
        options={"presolve": True, "time_limit": 5.0},
    )
    if not res.success:
        return None
    return res.x


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs) -> list[float]:
    """
    Search for a non‑negative step function that minimises ``evaluate_sequence``.
    The search runs for at most ``budget_s`` seconds and returns the best
    sequence found.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a tiny safety margin for the harness
    deadline = start_time + budget_s - 1.5

    # ------------------------------------------------------------------
    # initialise – start from the previously discovered sequence if possible
    if "height_sequence_1" in globals():
        a = np.asarray(height_sequence_1, dtype=float)
    else:
        a = np.random.rand(2000)          # a reasonably sized start
    n = a.shape[0]

    # Normalise to the required ℓ₁‑norm (√(2 n))
    target_sum = math.sqrt(2.0 * n)
    a = _project_to_simplex(a, target_sum)

    # Pre‑compute constant factor in the objective ( ∝ max(conv) )
    const_factor = 2.0 * n / (target_sum * target_sum)

    # ------------------------------------------------------------------
    # bookkeeping
    best_seq = a.copy()
    best_score = const_factor * _linear_convolution(a).max()
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # hyper‑parameters
    iteration = 0
    stagnation = 0
    max_stagnation = 8000          # when to trigger a restart
    step_start = 0.9               # additive step size (large at the beginning)
    step_decay = 3e-5              # slow decay → keep rather aggressive steps
    beta = 0.0                     # temperature for soft‑max
    beta_inc = 0.006               # raise beta quickly
    beta_max = 800.0               # high enough to approximate a hard max
    prob_mul_update = 0.35         # probability to use multiplicative (EG) update
    prob_random_move = 0.03        # occasional pure random transfer
    lp_interval = 12000            # try an LP every this many iterations
    lp_step = 0.4                  # mixing factor when applying LP direction

    # ------------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # --------------------------------------------------------------
        # 1) current convolution and its worst entry
        conv = _linear_convolution(a)
        max_conv = conv.max()
        idx_max = int(conv.argmax())

        cur_score = const_factor * max_conv
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            stagnation = 0
            if iteration % 2000 == 0:
                print(f"[{iteration:06d}] NEW BEST  score={best_score:.6f}")
        else:
            stagnation += 1

        # --------------------------------------------------------------
        # 2) decide the update direction
        if np.random.rand() < prob_mul_update:
            # ---------- multiplicative (exponentiated‑gradient) update ----------
            # soft‑max weights over all entries
            beta = min(beta_max, beta + beta_inc)
            w = _softmax_weights(conv, beta)          # shape (2n‑1,)
            # gradient of the smoothed max: 2·corr(w, a)  (valid mode = n)
            grad = 2.0 * np.correlate(w, a, mode="valid")
            # exponentiated‑gradient style multiplicative step
            step = step_start / (1.0 + iteration * step_decay)
            a_candidate = a * np.exp(-step * grad)
            a = _project_to_simplex(a_candidate, target_sum)
        else:
            # ---------- sub‑gradient of the single worst entry ----------
            # gradient_i = 2·a_{idx_max-i}   (if the index lies in the support)
            indices = np.arange(n)
            j = idx_max - indices
            mask = (j >= 0) & (j < n)
            grad = np.zeros_like(a)
            grad[mask] = 2.0 * a[j[mask]]

            step = step_start / (1.0 + iteration * step_decay)
            a_candidate = a - step * grad
            a = _project_to_simplex(a_candidate, target_sum)

        # --------------------------------------------------------------
        # 3) occasional pure random mass‑transfer move (exploration)
        if np.random.rand() < prob_random_move:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * (np.random.rand() * 0.18)   # up to 18 % of source mass
            a[i] -= delta
            a[j] += delta
            a = _project_to_simplex(a, target_sum)

        # --------------------------------------------------------------
        # 4) LP‑based global move – rarely, when we have time
        if (iteration % lp_interval == 0) and (iteration > 0):
            # build LP only if SciPy is available
            M = max_conv
            b_dir = _solve_lp(a, M)
            if b_dir is not None and b_dir.sum() > 1e-12:
                # scale to the required ℓ₁‑norm
                b_scaled = b_dir * (target_sum / b_dir.sum())
                # mix a little towards the LP direction
                a = (1.0 - lp_step) * a + lp_step * b_scaled
                a = _project_to_simplex(a, target_sum)

        # --------------------------------------------------------------
        # 5) restart if we have been stuck for a while
        if stagnation >= max_stagnation:
            # --- spectral restart: random phase, constant magnitude ---
            # generate a random real vector, flatten its spectrum
            L = 1 << ((2 * n - 1).bit_length())
            rand_vec = np.random.randn(n)
            A = np.fft.rfft(rand_vec, n=L)
            mag = np.abs(A).mean()
            # keep phases, force a constant magnitude
            A_new = np.exp(1j * np.angle(A)) * mag
            cand = np.fft.irfft(A_new, n=L)[:n]
            cand = np.maximum(cand, 0.0)
            cand = _project_to_simplex(cand, target_sum)
            a = cand
            stagnation = 0
            cand_score = const_factor * _linear_convolution(a).max()
            if cand_score < best_score:
                best_score = cand_score
                best_seq = a.copy()
            print(f"[{iteration:06d}] RESTART (stagnation)  score={best_score:.6f}")

        # --------------------------------------------------------------
        # progress report (lightweight)
        if iteration % 5000 == 0:
            elapsed = time.time() - start_time
            print(
                f"[{iteration:06d}] elapsed={elapsed:.1f}s  best={best_score:.6f}"
            )

    # ------------------------------------------------------------------
    # Final deterministic hill‑climbing: tiny pairwise transfers
    a = best_seq.copy()
    for _ in range(3000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.008                     # move 0.8 % of source mass
        if eps <= 0.0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps
        cand_score = const_factor * _linear_convolution(a_candidate).max()
        if cand_score < best_score - 1e-13:
            a = a_candidate
            best_seq = a_candidate.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s  best_score={best_score:.6f}")

    # Return a plain Python list (the harness expects a list)
    return best_seq.tolist()