"""
Search for a non‑negative step function that minimises the provided
evaluation function.

The algorithm is a hybrid of three ideas:

1. **Soft‑max smoothed max‑convolution gradient descent** – we
   smooth the ℓ∞‑norm of the self‑convolution with a temperature‑
   controlled soft‑max, compute the gradient analytically and perform
   an Adam‑style update.  After every step we project back onto the
   simplex {x ≥ 0, Σx = √(2 n)}.

2. **Periodic linear‑programming refinement** – for the current iterate
   f we solve the LP  

        maximise   Σ b_j
        subject to  f * b ≤ M   (entrywise),   b ≥ 0

   where M = max(f * f).  The optimal b adds as much mass as possible
   without worsening the worst convolution entry.  We scale b to the
   required ℓ₁‑norm and blend a small fraction of it into f, then
   re‑project.

3. **Exploration & hill‑climbing** – occasional random mass‑transfer
   moves, restarts after long stagnation, and a final deterministic
   fine‑tuning pass.

All numbers stay non‑negative, the ℓ₁‑norm is kept fixed, and the
routine stops after the allotted time (default 1000 s), returning the
best sequence found.
"""

import time
import math
import random
import numpy as np

# ----------------------------------------------------------------------
# Optional SciPy import – used for the LP refinement.
try:
    from scipy.optimize import linprog
    _SCIPY_AVAILABLE = True
except Exception:                         # SciPy may be missing in the sandbox
    _SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """
    Euclidean projection of a vector v onto the simplex
        S = {x ≥ 0, Σ x = z}.
    """
    if z < 0:
        raise ValueError("Target sum must be non‑negative")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # Force the exact sum (helps with numerical drift)
    tot = w.sum()
    if tot > 0:
        w *= z / tot
    else:
        w.fill(0.0)
    return w


def _build_conv_matrix(a: np.ndarray) -> np.ndarray:
    """
    Build the (2 n‑1) × n matrix K such that K @ b == np.convolve(a, b)
    for any non‑negative vector b of length n.
    """
    n = a.shape[0]
    rows = 2 * n - 1
    K = np.empty((rows, n), dtype=float)
    for j in range(n):
        K[j:j + n, j] = a
    return K


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a step‑function (list of heights) that minimises
    ``evaluate_sequence``.  The search runs for at most ``budget_s``
    seconds and returns the best sequence discovered.
    """
    # ------------------------------------------------------------------
    # RNG and time‑budget handling
    np.random.seed(seed)
    random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 2.0            # safety margin

    # ------------------------------------------------------------------
    # Problem size – start from the best known construction if it exists
    if 'height_sequence_1' in globals():
        a = np.asarray(height_sequence_1, dtype=float)
    else:
        a = np.random.rand(2000)                     # a fresh random start
    n = a.shape[0]
    target_sum = math.sqrt(2.0 * n)

    # Normalise onto the simplex {x≥0, Σx = √(2 n)}
    a = _project_to_simplex(a, target_sum)

    # ------------------------------------------------------------------
    # Book‑keeping
    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[INIT] n={n}, initial score={best_score:.6f}")

    # Adam optimiser state
    m = np.zeros_like(a)
    v_adam = np.zeros_like(a)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    lr0 = 0.5                     # base learning rate for Adam

    # Hyper‑parameters
    iteration = 0
    no_improve = 0
    restart_patience = 8000
    random_move_prob = 0.07
    beta_start = 0.5
    beta_growth = 0.003
    beta_max = 120.0

    # LP schedule
    lp_interval = 4000            # how often we invoke the LP refinement
    lp_blend = 0.28               # blending weight of the LP solution

    # ------------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # --------------------------------------------------------------
        # 1) Current convolution, max entry and score
        conv = np.convolve(a, a)               # length 2 n‑1
        max_conv = float(conv.max())
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            no_improve = 0
            if iteration % 500 == 0:
                print(f"[{iteration:06d}] NEW BEST  score={best_score:.6f}")
        else:
            no_improve += 1

        # --------------------------------------------------------------
        # 2) Soft‑max weights over convolution entries (temperature β)
        beta = min(beta_max, beta_start + beta_growth * iteration)
        w = np.exp(beta * (conv - max_conv))
        w_sum = w.sum()
        if w_sum == 0.0:
            w = np.full_like(conv, 1.0 / conv.size)
        else:
            w /= w_sum

        # --------------------------------------------------------------
        # 3) Gradient of the smoothed max (valid correlation)
        grad = 2.0 * np.correlate(w, a, mode='valid')   # shape (n,)

        # --------------------------------------------------------------
        # 4) Adam update + projection onto the simplex
        m = beta1 * m + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad ** 2)

        # bias‑corrected estimates
        m_hat = m / (1.0 - beta1 ** iteration)
        v_hat = v_adam / (1.0 - beta2 ** iteration)

        step = lr0 / (np.sqrt(v_hat) + eps)
        a_candidate = a - step * m_hat
        a = _project_to_simplex(a_candidate, target_sum)

        # --------------------------------------------------------------
        # 5) Occasional random mass‑transfer (exploration)
        if np.random.rand() < random_move_prob:
            i, j = np.random.choice(n, 2, replace=False)
            delta = a[i] * (np.random.rand() * 0.12)   # up to 12 % of source
            a[i] -= delta
            a[j] += delta
            a = _project_to_simplex(a, target_sum)

        # --------------------------------------------------------------
        # 6) Periodic linear‑programming refinement (if SciPy is available)
        if _SCIPY_AVAILABLE and iteration % lp_interval == 0:
            # Build K such that K @ b == np.convolve(a, b)
            K = _build_conv_matrix(a)                 # shape (2n‑1, n)
            rows = K.shape[0]
            ub = np.full(rows, max_conv, dtype=float) # f * b ≤ M
            c = -np.ones(n)                           # maximise Σ b  → minimise –Σ b
            bounds = [(0, None)] * n

            # Allow the optimiser at most the remaining budget
            time_left = max(0.0, deadline - time.time())
            try:
                res = linprog(
                    c, A_ub=K, b_ub=ub,
                    bounds=bounds,
                    method='highs',
                    options={'time_limit': time_left}
                )
            except Exception as exc:
                print(f"[{iteration}] LP exception: {exc}")
                res = None

            if res is not None and res.success:
                b_opt = res.x
                sum_b = b_opt.sum()
                if sum_b > 1e-12:
                    # Scale to the target ℓ₁‑norm and blend
                    b_scaled = b_opt * (target_sum / sum_b)
                    a = (1.0 - lp_blend) * a + lp_blend * b_scaled
                    a = _project_to_simplex(a, target_sum)
                else:
                    print(f"[{iteration}] LP produced zero mass")
            else:
                if res is not None:
                    print(f"[{iteration}] LP failed: {res.message}")

        # --------------------------------------------------------------
        # 7) Restart after long stagnation
        if no_improve >= restart_patience:
            noise = np.random.randn(n) * (target_sum * 0.01)
            a = best_seq + noise
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            no_improve = 0
            print(f"[{iteration}] RESTART after {restart_patience} idle iterations")

        # --------------------------------------------------------------
        # 8) Light progress reports
        if iteration % 2000 == 0:
            elapsed = time.time() - start_time
            print(f"[{iteration:06d}] elapsed={elapsed:.1f}s best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final deterministic hill‑climbing (tiny systematic tweaks)
    a = best_seq.copy()
    for _ in range(3000):
        i, j = np.random.choice(n, 2, replace=False)
        eps_move = a[i] * 0.01                     # move 1 % of source mass
        if eps_move <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps_move
        cand[j] += eps_move
        cand = _project_to_simplex(cand, target_sum)
        cand_score = evaluate_sequence(cand.tolist())
        if cand_score < best_score - 1e-12:
            a = cand
            best_seq = cand.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] iterations={iteration}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list as required by the external harness
    return best_seq.tolist()