"""
Propose a sequence of non‑negative heights that minimizes the
`evaluate_sequence` objective.

Algorithm overview
------------------
1.  Work on a fixed length `n`.  If a previous construction
    (`height_sequence_1`) is available it is used as a starting point,
    otherwise we start from a uniform distribution with the canonical
    ℓ₁‑norm `sqrt(2·n)`.

2.  The objective can be written as

        score(a) = 2·n·max(conv(a,a)) / (sum(a)**2)

    where `conv` is the linear self‑convolution.
    Scaling does not change the score, therefore the vector is kept on
    the ℓ₁‑simplex.

3.  The search is a hybrid of three ingredients
    * **Projected‑gradient descent** on a smoothed version of the
      `max` (soft‑max over the convolution values).  The gradient is
      computed by a single FFT‑based correlation, which is O(n log n).
    * **Simulated‑annealing style random mass‑transfer moves** to
      escape local minima.
    * **Occasional linear‑programming refinement** (if SciPy is
      available).  For the current iterate `f` we solve

            maximise   Σ b_j
            subject to b_j ≥ 0
                       conv(f,b) ≤ M   (M = max(conv(f,f)))

      The solution `b` is rescaled to the target ℓ₁‑norm and mixed
      with `f`.  This step implements the “LP‑update” described in the
      statement and typically yields a further drop in the peak.

4.  The best sequence found during the run is kept.  After the timed
    budget a light deterministic hill‑climb (tiny mass transfers) is
    performed to polish the result.

The whole routine stops well before the 1000 s budget, returns a plain
Python list and prints progress information.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a vector onto the simplex {x≥0, sum(x)=z}."""
    if z < 0:
        raise ValueError("Target sum must be non‑negative")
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
    # Force the exact sum (tiny numerical errors)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full linear self‑convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())      # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def _score(a: np.ndarray) -> float:
    """Fast surrogate of evaluate_sequence: 2·n·max(conv)/sum²."""
    total = a.sum()
    if total < 1e-12:
        return float('inf')
    conv = _max_convolution(a)
    return 2.0 * a.shape[0] * conv.max() / (total * total)


# ----------------------------------------------------------------------
def _gradient_from_weights(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Sub‑gradient of the soft‑max of the convolution.
    The gradient is   g_i = 2·∑_k w_k · a_{k-i}   (indices out of range → 0).
    It is computed by a single FFT‑based correlation.
    """
    n = a.shape[0]
    L = len(w)
    size = 1 << ((L + n - 1).bit_length())   # power of two ≥ L+n‑1
    fa = np.fft.rfft(a, n=size)
    fw = np.fft.rfft(w, n=size)
    # linear correlation a ⋆ w  (lag 0 at index L‑1)
    corr = np.fft.irfft(fa * np.conj(fw), n=size)
    offset = L - 1
    grad = 2.0 * corr[offset: offset + n]
    return grad


# ----------------------------------------------------------------------
def _lp_refine(a: np.ndarray, M: float, target_sum: float) -> np.ndarray:
    """
    One LP refinement step (if SciPy is present).

    maximise   Σ b_j
    subject to b_j ≥ 0
               conv(a,b) ≤ M   (elementwise)
    The solution is rescaled to the target ℓ₁‑norm and mixed with `a`.
    """
    try:
        import scipy.optimize as opt
    except Exception:                # SciPy missing – skip the refinement
        return a

    n = a.shape[0]
    rows = 2 * n - 1

    # Build the dense constraint matrix A_ub where
    #   (A_ub @ b)[k] = Σ_i a_i * b_{k-i}
    A = np.zeros((rows, n), dtype=float)
    for k in range(rows):
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        idx = np.arange(lo, hi + 1, dtype=int)
        A[k, idx] = a[k - idx]

    c = -np.ones(n)                      # minimise -Σb  ⇔ maximise Σb
    b_ub = np.full(rows, M)              # conv(a,b) ≤ M
    bounds = [(0.0, None)] * n

    res = opt.linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})
    if not res.success or res.x is None:
        return a

    b = res.x
    sum_b = b.sum()
    if sum_b <= 0:
        return a
    # Rescale to the canonical ℓ₁‑norm
    b = b * (target_sum / sum_b)

    # Mix the current vector with the new one (t = 0.5 works well)
    t = 0.5
    a_new = (1.0 - t) * a + t * b
    a_new = _project_to_simplex(a_new, target_sum)
    return a_new


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 123, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises
    `evaluate_sequence`.  The routine runs for at most ``budget_s`` seconds
    and returns the best sequence found (as a plain Python list).
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # small safety margin

    # --------------------------------------------------------------
    # Problem size ---------------------------------------------------
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    target_sum = math.sqrt(2.0 * n)                # canonical ℓ₁‑norm
    # --------------------------------------------------------------
    # Initial feasible point -----------------------------------------
    if base_seq is not None and np.random.rand() < 0.7:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.001)
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    cur_score = _score(a)
    best_seq = a.copy()
    best_score = cur_score

    # --------------------------------------------------------------
    # Hyper‑parameters ------------------------------------------------
    max_iters = 800_000               # total inner iterations
    T0 = 1.0
    Tf = 1e-5
    prob_grad = 0.6                   # how often we use the gradient step
    eps_mask = 0.005                  # ▸ 0.5 % of the current max defines “active” set
    lp_interval = 150_000             # perform an LP refinement every … iterations
    last_improve = 0

    itr = 0
    while time.time() < deadline and itr < max_iters:
        itr += 1
        # linear temperature schedule (exponential decay works as well)
        t = T0 * (Tf / T0) ** (itr / max_iters)

        # ------- decide move type ----------------------------------
        if np.random.rand() < prob_grad:
            # ---------- Gradient step on a soft‑max of the convolution ----------
            conv = _max_convolution(a)
            max_c = conv.max()
            # build a weight vector putting mass on all almost‑max entries
            active = conv >= max_c * (1.0 - eps_mask)
            if active.sum() == 0:                     # safety fallback
                active = np.array([np.argmax(conv)])
            w = active.astype(float)
            w /= w.sum()
            grad = _gradient_from_weights(a, w)

            # simple step size that shrinks with temperature
            step = t * target_sum * 0.5
            a_candidate = a - step * grad
            a_candidate = _project_to_simplex(a_candidate, target_sum)
        else:
            # ----------- Random mass‑transfer move (simulated annealing) -----
            i, j = np.random.choice(n, 2, replace=False)
            max_transfer = a[i] * min(0.5, t)          # transfer less when cold
            if max_transfer <= 0:
                continue
            delta = np.random.rand() * max_transfer
            a_candidate = a.copy()
            a_candidate[i] -= delta
            a_candidate[j] += delta
            a_candidate = _project_to_simplex(a_candidate, target_sum)

        cand_score = _score(a_candidate)

        # ------------------- Metropolis acceptance --------------------
        if cand_score < cur_score:
            accept = True
        else:
            # the denominator t prevents division by zero
            accept = np.random.rand() < math.exp((cur_score - cand_score) / (t + 1e-20))

        if accept:
            a = a_candidate
            cur_score = cand_score
            if cand_score < best_score - 1e-12:
                best_score = cand_score
                best_seq = a.copy()
                last_improve = itr
                if itr % 1000 == 0:
                    print(f"[{itr:06d}] NEW BEST  score={best_score:.6f}")

        # ---------- occasional LP refinement -------------------------
        if itr % lp_interval == 0 and itr > 0:
            M = _max_convolution(a).max()
            a_lp = _lp_refine(a, M, target_sum)
            lp_score = _score(a_lp)
            if lp_score < best_score:
                best_score = lp_score
                best_seq = a_lp.copy()
                a = a_lp
                cur_score = lp_score
                print(f"[{itr:06d}] LP REFINEMENT  score={best_score:.6f}")

        # ---------- stagnation handling (restart) --------------------
        if itr - last_improve > 200_000:
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.002)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            last_improve = itr
            print(f"[{itr:06d}] RESTART (no improvement)")

        # ---------- light progress output -----------------------------
        if itr % 5_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:06d}] elapsed={elapsed:.1f}s  cur={cur_score:.6f}  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final deterministic hill‑climb (tiny mass transfers)
    for _ in range(3_000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.005
        if eps <= 0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = _project_to_simplex(cand, target_sum)
        cand_score = _score(cand)
        if cand_score < best_score:
            best_seq = cand
            best_score = cand_score

    total_time = time.time() - start_time
    # Verify with the official evaluator (extra safety)
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] time={total_time:.1f}s  surrogate_best={best_score:.6f}  eval_score={final_score:.6f}")

    return best_seq.tolist()