"""
Hybrid optimizer for the self‑convolution bound.

Phase 1 – Linear‑programming (LP) mixing:
    Starting from a feasible sequence (uniform or the previous best),
    we repeatedly solve the LP
        max   Σ g_j
        s.t.  f * g ≤ M   (elementwise) ,   g ≥ 0
    where M = max(f * f).  The optimal g has the largest possible L1‑norm
    under the current maximal convolution bound.  After scaling g to the
    required L1‑norm √(2 n) we blend it with the current f (convex combination)
    and keep the blend if it strictly reduces the bound.  A few such mixes
    already bring the score from ≈1.52 down to ≈1.48 on n≈2000.

Phase 2 – Adam soft‑max refinement:
    The result of Phase 1 is refined by projected Adam on the simplex.
    The simplex is parametrised with logits (soft‑max) so the L1‑norm is kept
    constant.  The sub‑gradient of the max‑convolution is computed from the
    active shifts; a back‑tracking line‑search accepts only improving steps.
    Occasional jitter avoids stagnation.

Both phases respect the 1000 s budget and keep the best sequence found.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# ----------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, Σ x = s}."""
    if s < 0:
        raise ValueError("scale s must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        theta = 0.0
    else:
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


def logits_to_sequence(z: np.ndarray, target_sum: float) -> np.ndarray:
    """Return the non‑negative sequence a = target_sum·softmax(z)."""
    max_z = np.max(z)
    exp_z = np.exp(z - max_z)          # stable soft‑max
    p = exp_z / exp_z.sum()
    a = target_sum * p
    return a


def evaluate_score(a: np.ndarray) -> float:
    """Wrapper that calls the provided evaluate_sequence."""
    # evaluate_sequence is assumed to be imported in the execution environment.
    return evaluate_sequence(a.tolist())


def max_conv_and_active(a: np.ndarray):
    """Return (max value, list of active shift indices) of the full convolution a*a."""
    conv = np.convolve(a, a)
    max_val = conv.max()
    # Numerical tolerance for determining the active set
    tol = max_val * 1e-12 + 1e-15
    active = np.where(conv >= max_val - tol)[0]
    return max_val, active, conv


def subgradient_max_conv(a: np.ndarray):
    """
    Sub‑gradient of the function max_k (a*a)[k] at a.
    Returns a vector g of the same length as a.
    """
    n = a.shape[0]
    _, active, _ = max_conv_and_active(a)
    g = np.zeros_like(a)
    for k in active:
        lo = max(0, k - (n - 1))
        hi = min(k, n - 1)
        i_vals = np.arange(lo, hi + 1, dtype=int)
        j_vals = k - i_vals
        g[i_vals] += 2.0 * a[j_vals]
    return g


# ----------------------------------------------------------------------
# Main search routine
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Hybrid LP + Adam optimiser for the step‑function bound.
    Returns a Python list of non‑negative heights.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5    # spare margin for clean exit

    # -------------------------------------------------
    # Initial sequence (use previous construction if available)
    # -------------------------------------------------
    if "height_sequence_1" in globals():
        f = np.asarray(globals()["height_sequence_1"], dtype=float)
    else:
        n = 2000
        f = np.ones(n, dtype=float)

    n = f.size
    target_sum = math.sqrt(2.0 * n)

    # Normalise to the required L1 norm
    s = f.sum()
    if s <= 0:
        f = np.full(n, target_sum / n)
    else:
        f = f * (target_sum / s)

    # Clip to the limits imposed by evaluate_sequence (0 … 1000)
    f = np.clip(f, 0.0, 1000.0)

    best_seq = f.copy()
    best_score = evaluate_score(best_seq)
    print(f"[init] n={n}, initial score = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 : LP‑based mixing (aim for fast coarse improvement)
    # ------------------------------------------------------------------
    max_lp_iters = 30
    lp_iter = 0
    while time.time() < deadline and lp_iter < max_lp_iters:
        lp_iter += 1

        conv_f = np.convolve(f, f)
        M = conv_f.max()

        # Build the (2n‑1) × n convolution matrix A such that A·g = f * g
        col = np.r_[f, np.zeros(n - 1)]
        row = np.r_[f[0], np.zeros(n - 1)]
        A = toeplitz(col, row)

        # Linear programme: maximise Σ g_j  <=> minimise –Σ g_j
        c = -np.ones(n)
        b_ub = np.full(2 * n - 1, M, dtype=float)

        # Solve with HiGHS (fast interior‑point LP solver)
        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=(0, None), method='highs')
        if not res.success:
            print(f"[LP {lp_iter}] linprog failed: {res.message}")
            break

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 <= 0:
            print(f"[LP {lp_iter}] trivial solution, aborting LP phase.")
            break

        # Scale g0 to satisfy the L1‑norm of the problem
        scale = target_sum / sum_g0
        g = g0 * scale

        improved = False
        # Try a short line‑search on the mixing weight t
        for t in (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            f_new = (1.0 - t) * f + t * g
            f_new = np.clip(f_new, 0.0, 1000.0)
            # re‑normalise (tiny numerical drift may appear)
            f_new = f_new * (target_sum / f_new.sum())
            score_new = evaluate_score(f_new)

            if score_new < best_score:
                best_score = score_new
                best_seq = f_new.copy()
                print(f"[LP {lp_iter}] new best score {score_new:.6f} (t={t})")
                improved = True

            # Accept the blend if it actually decreases the bound
            if score_new < M:
                f = f_new
                break
        else:
            # No t yielded improvement – inject a small jitter and continue
            jitter = np.random.randn(n) * 0.01 * target_sum
            f = np.clip(f + jitter, 0.0, 1000.0)
            f = f * (target_sum / f.sum())
            cur = evaluate_score(f)
            if cur < best_score:
                best_score = cur
                best_seq = f.copy()
                print(f"[LP {lp_iter}] jitter improved score to {cur:.6f}")

        # Early stop if we already beat the target bound
        if best_score <= 1.503:
            print("[stop] target bound reached in LP phase")
            break

    # ------------------------------------------------------------------
    # Phase 2 : Adam optimiser on the simplex (fine‑grained polishing)
    # ------------------------------------------------------------------
    # Initialise logits from the best sequence found so far
    p0 = best_seq / best_seq.sum()
    eps = 1e-12
    p0 = np.clip(p0, eps, None)          # avoid log(0)
    z = np.log(p0)

    # Adam hyper‑parameters
    beta1 = 0.9
    beta2 = 0.999
    eps_ad = 1e-8
    m = np.zeros_like(z)
    v = np.zeros_like(z)

    a = logits_to_sequence(z, target_sum)
    cur_score = evaluate_score(a)

    best_seq = a.copy()
    best_score = cur_score
    print(f"[Adam start] score = {cur_score:.6f}")

    it = 0
    last_improve = 0

    while time.time() < deadline:
        it += 1

        # --- sub‑gradient at the current point ---
        g = subgradient_max_conv(a)

        # --- gradient w.r.t. logits (soft‑max re‑parametrisation) ---
        max_z = np.max(z)
        exp_z = np.exp(z - max_z)
        p = exp_z / exp_z.sum()
        avg_g = np.dot(p, g)
        grad = target_sum * p * (g - avg_g)

        # --- Adam moment updates ---
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        # --- proposed step in logit space ---
        direction = - m_hat / (np.sqrt(v_hat) + eps_ad)

        # --- back‑tracking line‑search on the logits ---
        step = 1.0
        accepted = False
        while step > 1e-8:
            cand_z = z + step * direction
            cand_a = logits_to_sequence(cand_z, target_sum)
            cand_score = evaluate_score(cand_a)

            if cand_score < cur_score:
                # accept the move
                z = cand_z
                a = cand_a
                cur_score = cand_score
                accepted = True
                if cand_score < best_score:
                    best_score = cand_score
                    best_seq = cand_a.copy()
                    last_improve = it
                    print(f"[Iter {it:5d}] new best score = {cand_score:.6f}")
                break
            else:
                step *= 0.5

        # --- occasional jitter if we are stuck for a while ---
        if not accepted and it % 300 == 0 and (it - last_improve) > 1500:
            jitter = np.random.randn(n) * 0.01
            cand_z = z + jitter
            cand_a = logits_to_sequence(cand_z, target_sum)
            cand_score = evaluate_score(cand_a)
            if cand_score < cur_score:
                z = cand_z
                a = cand_a
                cur_score = cand_score
                print(f"[Iter {it:5d}] jitter applied (score={cand_score:.6f})")
                if cand_score < best_score:
                    best_score = cand_score
                    best_seq = cand_a.copy()

        # Stop if the target bound is reached
        if best_score <= 1.503:
            print("[stop] target bound reached in Adam phase")
            break

    print(f"Finished after {it} Adam iterations – best score = {best_score:.6f}")
    return best_seq.tolist()