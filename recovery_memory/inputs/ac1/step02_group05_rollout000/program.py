"""
Propose a candidate step‑function via a hybrid of
    • Adam‑accelerated soft‑max gradient descent on the ℓ∞‑convolution bound,
    • occasional exact linear‑programming moves (LP) that maximise the total mass
      while respecting the current worst‑case convolution value,
    • multi‑restart exploration with varied lengths.
The algorithm runs for at most ``budget_s`` seconds and returns the best
sequence seen (projected onto the simplex {x≥0, Σx = √(2 n)}).
"""

import time
import math
import random
import numpy as np
import scipy.optimize
import scipy.sparse


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """
    Euclidean projection of ``v`` onto the simplex
    {x ≥ 0, Σ x = z}.  ``z`` must be non‑negative.
    """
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
    # Re‑normalise to guard against round‑off errors
    w *= z / (w.sum() + 1e-20)
    return w


def _lp_improvement(a: np.ndarray, max_conv: float, target_sum: float,
                    max_time: float = 0.3) -> np.ndarray | None:
    """
    Solve the LP

        maximise  Σ g_i
        subject   g_i ≥ 0
                   (a * g)_k ≤ max_conv   for all k

    and return a scaled version of the solution (Σ g = target_sum).
    ``max_time`` limits the LP solver – if it cannot finish in time
    ``None`` is returned.
    """
    n = a.size
    # Sparse matrix of the convolution constraints: each column i contains a_i
    # on rows i … i+n‑1.
    row_idx = np.add.outer(np.arange(n), np.arange(n)).ravel()
    col_idx = np.repeat(np.arange(n), n)
    data = np.repeat(a, n)
    A = scipy.sparse.csr_matrix((data, (row_idx, col_idx)),
                                shape=(2 * n - 1, n))

    b_ub = np.full(2 * n - 1, max_conv)

    # linprog minimises c·x; maximise Σ g_i  ⇔ minimise –Σ g_i
    c = -np.ones(n)

    bounds = [(0, None)] * n

    # ``highs`` is fast and accepts a sparse A_ub.
    res = scipy.optimize.linprog(
        c,
        A_ub=A,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": max_time},
    )
    if not res.success:
        return None
    g = res.x
    s = g.sum()
    if s <= 1e-12:
        return None
    # Scale to the required ℓ1‑norm.
    return g * (target_sum / s)


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step‑function that minimises
    ``evaluate_sequence``.  The routine mixes fast gradient steps,
    occasional LP refinements and random restarts.
    It returns the best sequence found before the time budget expires.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # keep a safety margin so that we can finish cleanly
    deadline = start_time + budget_s - 2.0

    best_seq = None
    best_score = float("inf")
    total_iters = 0

    # ------------------------------------------------------------------
    # Hyper‑parameters (tuned experimentally)
    adam_lr = 0.12               # base learning rate for Adam
    beta1, beta2 = 0.9, 0.999    # Adam momentum coefficients
    eps = 1e-8
    beta_start = 0.2
    beta_inc = 0.001             # linear increase per iteration (soft‑max temperature)
    beta_max = 250.0
    random_move_prob = 0.025
    lp_interval = 2000           # perform an LP refinement every this many gradient steps
    mix_factor = 0.2             # how much of the LP‑solution is mixed in
    max_restart_iters = 5000     # give up a run after this many steps (or sooner if time runs out)

    # ------------------------------------------------------------------
    while time.time() < deadline:
        # ---- pick a problem size -------------------------------------------------
        # Occasionally reuse the length of a previously discovered construction.
        if 'height_sequence_1' in globals() and random.random() < 0.15:
            base = np.asarray(height_sequence_1, dtype=float)
            n = int(min(len(base), random.randint(1500, 2500)))
            a = base[:n].copy()
        else:
            n = random.randint(1500, 2500)
            a = np.random.rand(n)

        target_sum = math.sqrt(2.0 * n)

        # ---- initialise ---------------------------------------------------------
        a = _project_to_simplex(a, target_sum)

        m = np.zeros_like(a)   # Adam first moment
        v = np.zeros_like(a)   # Adam second moment

        # ---- run a short optimisation loop ---------------------------------------
        for it in range(1, max_restart_iters + 1):
            if time.time() >= deadline:
                break

            total_iters += 1

            # current convolution & score
            conv = np.convolve(a, a)          # length 2n‑1
            max_conv = conv.max()
            cur_score = evaluate_sequence(a.tolist())

            # keep global best
            if cur_score < best_score - 1e-12:
                best_score = cur_score
                best_seq = a.copy()
                print(f"[{total_iters:07d}] NEW BEST  n={n}  score={best_score:.6f}")

            # ----------- soft‑max gradient of the max (smooth surrogate) ----------
            beta = min(beta_max, beta_start + beta_inc * total_iters)
            w = np.exp(beta * (conv - max_conv))
            w_sum = w.sum()
            if w_sum == 0.0:
                w = np.full_like(conv, 1.0 / conv.size)
            else:
                w /= w_sum
            # grad_i = 2 * Σ_j w_{i+j} a_j   (valid for i = 0…n‑1)
            grad = 2.0 * np.correlate(w, a, mode="valid")   # shape (n,)

            # ----------- Adam update --------------------------------------------
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad ** 2)

            m_hat = m / (1.0 - beta1 ** total_iters)
            v_hat = v / (1.0 - beta2 ** total_iters)

            step = adam_lr * m_hat / (np.sqrt(v_hat) + eps)

            # optional simple decay to avoid extremely large jumps later
            step *= 1.0 / (1.0 + total_iters * 2e-4)

            a_candidate = a - step
            a = _project_to_simplex(a_candidate, target_sum)

            # ----------- occasional random mass transfer -------------------------
            if random.random() < random_move_prob:
                i, j = random.sample(range(n), 2)
                delta = a[i] * random.random() * 0.15
                a[i] -= delta
                a[j] += delta
                # projection not needed – mass unchanged and both entries stay ≥0

            # ----------- LP refinement (every lp_interval steps) -----------------
            if it % lp_interval == 0:
                g = _lp_improvement(a, max_conv, target_sum, max_time=0.4)
                if g is not None:
                    # Mix the current iterate towards the LP solution
                    a = (1.0 - mix_factor) * a + mix_factor * g
                    a = _project_to_simplex(a, target_sum)

        # ----------------------------------------------------------------------
        # If the time budget is almost exhausted we break out of the outer loop.
        if time.time() >= deadline:
            break

    # ----------------------------------------------------------------------
    # Post‑processing: deterministic hill‑climbing moves on the best sequence.
    if best_seq is None:
        # fallback: a uniform vector (should never happen)
        n = 2000
        best_seq = np.full(n, math.sqrt(2.0 / n))
        best_score = evaluate_sequence(best_seq.tolist())

    a = best_seq.copy()
    n = a.size
    target_sum = math.sqrt(2.0 * n)

    hill_iters = 1500
    for _ in range(hill_iters):
        i, j = random.sample(range(n), 2)
        eps = a[i] * 0.01   # move 1 % of source mass
        if eps <= 0.0:
            continue
        cand = a.copy()
        cand[i] -= eps
        cand[j] += eps
        cand_score = evaluate_sequence(cand.tolist())
        if cand_score < best_score - 1e-12:
            a = cand
            best_seq = cand.copy()
            best_score = cand_score

    total_time = time.time() - start_time
    print(f"[DONE] total_iters={total_iters}, time={total_time:.1f}s, best_score={best_score:.6f}")

    # Return a plain Python list as required by the harness.
    return best_seq.tolist()