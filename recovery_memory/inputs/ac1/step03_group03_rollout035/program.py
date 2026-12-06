"""
Propose a step‑function (non‑negative heights) that minimizes
``evaluate_sequence``.  
The method consists of three stages:

* **Stage 1 – fast LP “Frank–Wolfe’’ updates.**  
  For the current vector `a` we compute `M = max(a⊛a)`.  
  Then we solve the linear programme  

        maximise   Σ g_j
        subject to g_j ≥ 0  and  (a⊛g)_k ≤ M   for all k

  which pushes mass as far away from the current worst convolution
  value as possible.  The optimal `g` is rescaled to the same ℓ₁‑norm
  as `a` and mixed with `a` using a decreasing step size.
  The linear programme is solved with ``scipy.optimize.linprog`` (HiGHS)
  on a sparse Toeplitz matrix representing the convolution; this
  makes a single LP cheap enough to run many hundred times within the
  time budget.

* **Stage 2 – smoothed gradient descent.**  
  After the LP phase we fine‑tune the vector using a smooth
  approximation of the max‑convolution:

        f_α(a) = (1/α)·log Σ_k exp(α·(a⊛a)_k)

  The gradient of `f_α` is easily obtained by
  `grad = 2·correlate(w, a, 'valid')`, where `w` are the
  soft‑max weights.  A diminishing step size with a simple back‑tracking
  line search is used, together with occasional random mass‑transfer
  moves for exploration.

* **Stage 3 – deterministic hill‑climbing.**  
  A short pass of tiny random transfers is performed to polish the
  final result.

All iterates are projected onto the simplex
{ x ≥ 0 , Σ x = √(2 n) } after every modification,
ensuring that the security checks inside ``evaluate_sequence`` are
satisfied.  The best sequence encountered throughout the run is returned.
"""

import time
import math
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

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
    # enforce exact sum (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _build_conv_matrix(a: np.ndarray) -> sp.csr_matrix:
    """
    Construct the (2n‑1)×n sparse matrix T such that T @ g = a ⊛ g
    (linear convolution with zero padding).
    """
    n = a.size
    data = []
    offsets = []
    # diagonal i (offset i) contains the constant value a[i] for
    # rows i .. i+n-1-i (length n‑i)
    for i in range(n):
        length = n - i
        data.append(np.full(length, a[i]))
        offsets.append(i)
    T = sp.diags(data, offsets, shape=(2 * n - 1, n), format="csr")
    return T


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 123, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function (list of heights) that
    minimises ``evaluate_sequence``.  The routine spends at most
    ``budget_s`` seconds and returns the best sequence found.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a tiny safety margin so the harness can read the return value
    deadline = start_time + budget_s - 2.0

    # ------------------------------------------------------------------
    # Starting point
    if "height_sequence_1" in globals():
        a = np.asarray(height_sequence_1, dtype=float)
    else:
        # a random start – length around 2000 (good trade‑off)
        a = np.random.rand(2000)

    n = a.size
    target_sum = math.sqrt(2.0 * n)          # ℓ₁‑norm required by the objective
    a = _project_to_simplex(a, target_sum)

    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}  initial score={best_score:.6f}")

    # ------------------------------------------------------------------
    # -------- Stage 1 – fast LP updates ---------------------------------
    lp_iter = 0
    max_lp_iters = 500                     # generous upper bound; time limits us
    # we dedicate roughly the first 60 % of the budget to this phase
    lp_deadline = start_time + 0.60 * (deadline - start_time)

    while time.time() < lp_deadline and lp_iter < max_lp_iters:
        lp_iter += 1

        # current worst convolution value
        conv = np.convolve(a, a)
        M = conv.max()

        # build sparse matrix representing convolution a ⊛ g ≤ M
        T = _build_conv_matrix(a)           # shape (2n‑1, n)

        # linear program: maximise Σ g_j   ⇔ minimise -Σ g_j
        c = -np.ones(n)                     # objective coefficients
        b_ub = np.full(2 * n - 1, M)        # right‑hand side
        bounds = [(0, None)] * n            # g_j ≥ 0

        # solve with HiGHS (fast for sparse LPs)
        res = opt.linprog(
            c,
            A_ub=T,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options={"presolve": True, "time_limit": 5.0},
        )

        if not res.success or res.x is None:
            print(f"[LP {lp_iter}] linprog failed: {res.message if hasattr(res, 'message') else 'unknown'}")
            break

        g = res.x
        sum_g = g.sum()
        if sum_g <= 0:
            print(f"[LP {lp_iter}] zero‑mass solution – abort LP phase")
            break

        # rescale to keep the ℓ₁‑norm constant (scale‑invariant objective)
        g = g * (a.sum() / sum_g)

        # mixing parameter – starts large and decays slowly
        t = 0.5 / (1.0 + 0.08 * lp_iter)    # ~0.5, 0.46, … → ≈0.07 after 400 iters
        a = (1.0 - t) * a + t * g
        a = _project_to_simplex(a, target_sum)

        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[LP {lp_iter}] NEW BEST  score={best_score:.6f}")

        # occasional tiny random jitter to avoid exact cycling
        if np.random.rand() < 0.05:
            i, j = np.random.choice(n, 2, replace=False)
            eps = a[i] * np.random.rand() * 0.18
            a[i] -= eps
            a[j] += eps
            a = _project_to_simplex(a, target_sum)

        # progress report
        if lp_iter % 20 == 0:
            elapsed = time.time() - start_time
            print(f"[LP {lp_iter:03d}] elapsed={elapsed:.1f}s  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # -------- Stage 2 – smoothed gradient descent -----------------------
    it = 0
    no_improve = 0
    while time.time() < deadline:
        it += 1
        conv = np.convolve(a, a)
        max_conv = conv.max()
        cur_score = evaluate_sequence(a.tolist())

        # store improvement
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if it % 500 == 0:
                print(f"[GD {it:06d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # ---------- smoothed max (soft‑max) ----------
        # α grows slowly – starts smooth and becomes sharper
        alpha = min(30.0, 0.5 + 0.015 * it)
        shift = conv - max_conv                # shift for numerical stability
        w = np.exp(alpha * shift)
        w_sum = w.sum()
        if w_sum == 0:
            w = np.full_like(w, 1.0 / w.size)
        else:
            w = w / w_sum

        # gradient of the smoothed objective
        grad = 2.0 * np.correlate(w, a, mode="valid")   # length n

        # diminishing step size with simple back‑tracking
        step = 0.6 / (1.0 + it * 0.001)                 # initial guess
        for _ in range(5):
            a_candidate = a - step * grad
            a_candidate = _project_to_simplex(a_candidate, target_sum)
            cand_score = evaluate_sequence(a_candidate.tolist())
            if cand_score < cur_score:
                a = a_candidate
                break
            step *= 0.5

        # occasional random mass‑transfer move (exploration)
        if np.random.rand() < 0.07:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * np.random.rand() * 0.12
            a[i] -= delta
            a[j] += delta
            a = _project_to_simplex(a, target_sum)

        # restart if we are stuck for a long time
        if no_improve >= 12000:
            noise = np.random.randn(n) * (target_sum * 0.008)
            a = best_seq + noise
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            no_improve = 0
            print(f"[GD {it:06d}] RESTART due to stagnation")

        # progress log
        if it % 2000 == 0:
            elapsed = time.time() - start_time
            print(f"[GD {it:06d}] elapsed={elapsed:.1f}s  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # -------- Stage 3 – deterministic hill climbing --------------------
    a = best_seq.copy()
    for _ in range(3000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01
        if eps <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = _project_to_simplex(cand, target_sum)
        cand_score = evaluate_sequence(cand.tolist())
        if cand_score < best_score - 1e-13:
            a = cand
            best_seq = cand.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] total_time={total_time:.1f}s  best_score={best_score:.6f}")

    # Return a plain Python list as required by the external harness
    return best_seq.tolist()