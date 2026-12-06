"""
Hybrid optimizer for the self‑convolution max‑norm problem.

The objective – after fixing the ℓ¹ norm to √(2·n) – is simply
    max_k (a * a)_k .
We minimise this value by a combination of

* Adam optimisation on the simplex (logits → soft‑max),
  using a *smooth* approximation of the max (soft‑max over the
  convolution values).  This provides a well‑behaved gradient even
  when many entries are close to the current maximum.

* Periodic linear‑programming “mix‑in’’ steps (the same idea as the
  published LP‑based update): for the current bound M = max(a*a)
  we solve   maximise 1ᵀb   s.t.  b ≥ 0 ,  (a ⊗ b) ≤ M .
  The solution b is rescaled to the required ℓ¹ norm and mixed into
  the current iterate.  The LP is solved with a sparse formulation
  and the HiGHS backend (fast and deterministic).

* A multi‑scale schedule: we start with a modest vector length,
  improve it thoroughly, then up‑sample the best‑found vector to a
  larger length and continue refining.  This gives the large‑n
  problems a good warm start without spending too much time on the
  huge search space from the beginning.

The routine respects a 1000 s wall‑time budget; it returns the best
sequence it has discovered as a plain Python list.
"""

import math
import time
from typing import List

import numpy as np
import scipy.optimize
import scipy.sparse


# ----------------------------------------------------------------------
# Helper utilities (all top‑level, no closures)
# ----------------------------------------------------------------------


def _softmax_to_sequence(z: np.ndarray, target_sum: float) -> np.ndarray:
    """Convert logits `z` to a non‑negative sequence with fixed ℓ¹‑norm."""
    max_z = np.max(z)
    exp_z = np.exp(z - max_z)          # stability trick
    p = exp_z / exp_z.sum()
    return target_sum * p


def _project_onto_simplex(v: np.ndarray, target: float) -> np.ndarray:
    """
    Euclidean projection of `v` onto the simplex {x ≥ 0, Σx = target}.
    Implements the algorithm of Wang & Carreira‑Perpinán (2013).
    """
    if target < 0:
        raise ValueError("target must be non‑negative")
    n = v.shape[0]
    # sort v in descending order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - target
    ind = np.arange(n) + 1
    # Find the rho index
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # all entries will be zero
        theta = cssv[-1] / n
    else:
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


def _grad_wrt_logits(z: np.ndarray, a: np.ndarray,
                     g: np.ndarray, target_sum: float) -> np.ndarray:
    """
    Chain rule for the soft‑max parametrisation.
    Returns ∂score/∂z = target_sum * p * (g – ⟨p, g⟩),
    where p = softmax(z) and g = ∂score/∂a.
    """
    max_z = np.max(z)
    exp_z = np.exp(z - max_z)
    p = exp_z / exp_z.sum()
    avg = np.dot(p, g)
    return target_sum * p * (g - avg)


def _adam_step(z: np.ndarray, m: np.ndarray, v: np.ndarray,
               grad: np.ndarray, it: int,
               beta1: float = 0.9, beta2: float = 0.999,
               eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    One Adam update.  Returns (direction, new_m, new_v).
    The direction is the raw step before any line‑search.
    """
    m = beta1 * m + (1.0 - beta1) * grad
    v = beta2 * v + (1.0 - beta2) * (grad * grad)

    m_hat = m / (1.0 - beta1 ** it)
    v_hat = v / (1.0 - beta2 ** it)

    direction = - m_hat / (np.sqrt(v_hat) + eps)
    return direction, m, v


def _smooth_max_grad(a: np.ndarray, alpha: float):
    """
    Gradient of the smooth max (log‑sum‑exp) of the self‑convolution.
    Returns (grad_a, current_max, full_convolution).
    """
    n = a.size
    conv = np.convolve(a, a)                     # length 2n‑1
    max_val = conv.max()
    # soft‑max weights (stable)
    shift = max_val
    exp_vals = np.exp(alpha * (conv - shift))    # all ≤ 1
    w = exp_vals / exp_vals.sum()                # length 2n‑1, non‑negative, sum = 1

    # gradient wrt a:  g_i = 2 * Σ_j a_j * w_{i+j}
    a_rev = a[::-1]
    conv_rev = np.convolve(a_rev, w)             # length 3n‑2
    grad = 2.0 * conv_rev[n - 1:n - 1 + n]       # slice of length n
    return grad, max_val, conv


def _build_conv_matrix(a: np.ndarray):
    """
    Build a sparse (2n‑1) × n matrix A such that (A @ b) = a ⊗ b.
    Row k (0‑based) corresponds to the convolution entry with index k.
    """
    n = a.size
    rows = np.arange(n)[:, None] + np.arange(n)[None, :]          # shape (n,n)
    rows = rows.ravel()                                           # length n²
    cols = np.repeat(np.arange(n), n)                             # length n²
    data = np.tile(a, n)                                          # length n²
    return scipy.sparse.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))


def _upsample_sequence(seq: np.ndarray, new_n: int) -> np.ndarray:
    """
    Linear interpolation of a 1‑D sequence to a new length.
    """
    old_n = seq.size
    if old_n == new_n:
        return seq.copy()
    x_old = np.linspace(0.0, 1.0, old_n)
    x_new = np.linspace(0.0, 1.0, new_n)
    return np.interp(x_new, x_old, seq)


# ----------------------------------------------------------------------
# Core optimisation per problem size
# ----------------------------------------------------------------------


def _optimise_for_n(n: int,
                    target_sum: float,
                    init_a: np.ndarray | None,
                    rng: np.random.Generator,
                    deadline: float,
                    global_best_score: float,
                    global_best_seq: np.ndarray | None) -> tuple[np.ndarray, float]:
    """
    Run a hybrid optimisation for a fixed length `n`.
    Returns (best_sequence, best_score) found before `deadline`.
    """
    best_seq = None
    best_score = float("inf")
    # number of restarts (more restarts for smaller n, fewer for large n)
    max_restarts = 12 if n <= 2048 else 6

    # allocate a modest number of iterations per restart
    max_iters = 7000

    # LP frequency (skip LP for very large n to keep time reasonable)
    do_lp = n <= 2048
    lp_interval = 400

    for restart in range(max_restarts):
        if time.time() >= deadline:
            break

        # ----- initialise -------------------------------------------------
        if restart == 0 and init_a is not None and init_a.size == n:
            a0 = init_a.copy()
        else:
            a0 = rng.exponential(scale=1.0, size=n)
        a0 = a0 * target_sum / a0.sum()           # enforce ℓ¹ norm

        # start from logits (soft‑max parametrisation)
        p0 = a0 / target_sum
        eps = 1e-12
        p0 = np.clip(p0, eps, None)
        z = np.log(p0)

        m = np.zeros_like(z)
        v = np.zeros_like(z)

        # ----- optimisation loop -----------------------------------------
        it = 0
        alpha = 5.0                # smoothing parameter for the soft‑max
        last_improve = 0

        while it < max_iters and time.time() < deadline:
            it += 1

            # current point on the simplex
            a = _softmax_to_sequence(z, target_sum)

            # smooth‑max gradient
            grad_a, cur_max, _ = _smooth_max_grad(a, alpha)

            # keep track of the best incumbent
            if cur_max < best_score:
                best_score = cur_max
                best_seq = a.copy()
                print(f"[n={n} restart={restart} it={it:5d}] "
                      f"new best = {best_score:.6f}")

                # global improvement
                if cur_max < global_best_score:
                    global_best_score = cur_max
                    global_best_seq = a.copy()

            # stop if we have already reached the target
            if best_score <= 1.503:
                return best_seq, best_score

            # -------------------------------------------------------------
            # Adam step on logits
            # -------------------------------------------------------------
            grad_z = _grad_wrt_logits(z, a, grad_a, target_sum)
            direction, m, v = _adam_step(z, m, v, grad_z, it)

            # simple back‑tracking line‑search on logits
            step = 1.0
            accepted = False
            cur_score = cur_max
            while step > 1e-9:
                cand_z = z + step * direction
                cand_a = _softmax_to_sequence(cand_z, target_sum)
                cand_max = np.convolve(cand_a, cand_a).max()
                if cand_max < cur_score - 1e-12:
                    z = cand_z
                    a = cand_a
                    cur_score = cand_max
                    accepted = True
                    break
                step *= 0.5

            # occasional jitter when stuck
            if not accepted and (it % 500 == 0):
                jitter = rng.normal(scale=0.02, size=n)
                cand_z = z + jitter
                cand_a = _softmax_to_sequence(cand_z, target_sum)
                cand_max = np.convolve(cand_a, cand_a).max()
                if cand_max < cur_score:
                    z = cand_z
                    a = cand_a
                    cur_score = cand_max

            # -------------------------------------------------------------
            # LP mixing step (as in the paper) – executed every `lp_interval`
            # -------------------------------------------------------------
            if do_lp and (it % lp_interval == 0):
                M = np.convolve(a, a).max()
                A_ub = _build_conv_matrix(a)               # sparse (2n‑1) × n
                b_ub = np.full(2 * n - 1, M, dtype=float)
                c_obj = -np.ones(n, dtype=float)            # maximise Σb
                lp_res = scipy.optimize.linprog(c=c_obj,
                                                A_ub=A_ub,
                                                b_ub=b_ub,
                                                bounds=[(0, None)] * n,
                                                method='highs')
                if lp_res.success:
                    b = lp_res.x
                    sum_b = b.sum()
                    if sum_b > 0:
                        g = b * (target_sum / sum_b)       # rescale to correct ℓ¹ norm
                        t_mix = 0.2                         # mixing coefficient
                        a_mix = (1.0 - t_mix) * a + t_mix * g
                        # project back onto the simplex via logits
                        p_mix = a_mix / target_sum
                        p_mix = np.clip(p_mix, eps, None)
                        z = np.log(p_mix)

            # gradually sharpen the smooth‑max approximation
            alpha = min(200.0, alpha + 0.02)

            # stagnation detection – restart if no improvement for a while
            if cur_score >= best_score - 1e-12:
                if (it - last_improve) > 2500:
                    break
            else:
                last_improve = it

    return best_seq if best_seq is not None else a0, best_score


# ----------------------------------------------------------------------
# Main entry point required by the evaluation harness
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 42, budget_s: float = 1000.0,
                     **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑function that minimises ``evaluate_sequence``.
    The routine respects a 1000 s wall‑time budget and returns the best
    sequence found as a plain Python list.
    """
    rng = np.random.default_rng(seed)
    start = time.time()
    deadline = start + budget_s - 0.5    # safety margin for the harness

    # ------------------------------------------------------------------
    # Problem sizes – start small, finish large (warm‑start by up‑sampling)
    # ------------------------------------------------------------------
    n_candidates = [512, 1024, 2048, 4096]

    # incorporate historic construction if available
    if "height_sequence_1" in globals():
        hs = np.asarray(globals()["height_sequence_1"], dtype=float)
        n_candidates.append(hs.size)

    n_candidates = sorted(set(n_candidates))

    global_best_seq = None
    global_best_score = float("inf")
    prev_seq = None   # sequence from the previous (smaller) size

    for n in n_candidates:
        if time.time() >= deadline:
            break

        target_sum = math.sqrt(2.0 * n)

        # allocate a fraction of the remaining time to this size
        remaining_sizes = sum(1 for s in n_candidates if s >= n)
        time_for_this_n = (deadline - time.time()) / remaining_sizes

        # initialise with up‑sampled previous best if possible
        init_a = None
        if prev_seq is not None:
            init_a = _upsample_sequence(prev_seq, n)

        # run the optimiser for the current length
        best_seq_n, best_score_n = _optimise_for_n(
            n=n,
            target_sum=target_sum,
            init_a=init_a,
            rng=rng,
            deadline=min(deadline, time.time() + time_for_this_n),
            global_best_score=global_best_score,
            global_best_seq=global_best_seq,
        )

        # update globals
        if best_seq_n is not None and best_score_n < global_best_score:
            global_best_score = best_score_n
            global_best_seq = best_seq_n.copy()
            print(f"[GLOBAL] size={n} new overall best = {global_best_score:.6f}")

        # store for the next size
        prev_seq = best_seq_n.copy()

        # early exit if we already passed the target
        if global_best_score <= 1.503:
            break

    # ------------------------------------------------------------------
    # Fallback: uniform sequence if nothing succeeded (should never happen)
    # ------------------------------------------------------------------
    if global_best_seq is None:
        n = 2000
        uniform_a = np.full(n, math.sqrt(2.0 * n) / n)
        global_best_seq = uniform_a

    print(f"Search finished – best score = {global_best_score:.6f}")
    return global_best_seq.tolist()