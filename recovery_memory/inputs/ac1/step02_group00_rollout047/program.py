"""
Hybrid optimizer for the step‑function score.

The algorithm works in two phases:

1. **LP improvement** –  given a current non‑negative vector `a`
   (with ℓ₁‑norm √(2 n)) we solve the linear programme

        max   Σ b_i
        s.t.  (a * b)_k ≤ M   for all k = 0,…,2n‑2
              b_i ≥ 0,

   where `M` is the present maximum self‑convolution of `a`.
   The solution `b` tries to put as much mass as possible without
   violating the current worst convolution.  After scaling `b` to the
   required ℓ₁‑norm we move a fraction `α` towards `b` (line‑search over
   a few candidate α) and keep the improvement if the evaluation score
   decreases.

2. **Projected gradient descent** – when the LP phase stalls we fall
   back to the soft‑max Adam optimiser that was used previously.  It
   performs projected Adam updates on the probability simplex and a
   simple back‑tracking line‑search, guaranteeing monotone improvement.

Both phases are repeated inside the allowed 1000 s time budget, possibly
with several random restarts (different lengths `n`).  The best sequence
found is returned as a plain list of floats.
"""

import time
import math
import numpy as np

# SciPy is optional – the code works without it (using only the gradient
# descent phase).  If SciPy is present we use the more powerful LP
# refinement.
try:
    from scipy.optimize import linprog
    from scipy.linalg import toeplitz
    _SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    _SCIPY_AVAILABLE = False


def _max_convolution(a: np.ndarray) -> float:
    """Return max_k (a*a)_k .  a is assumed non‑negative."""
    return np.convolve(a, a).max()


def _build_constraint_matrix(a: np.ndarray) -> np.ndarray:
    """
    Build the dense (2n‑1)×n matrix A where A[k,i] = a_i   if 0≤k‑i<n
    and 0 otherwise.  Then (A @ b)[k] = (a * b)_k .
    """
    n = a.shape[0]
    col = np.concatenate([a, np.zeros(n - 1, dtype=a.dtype)])
    row = np.concatenate([a[:1], np.zeros(n - 1, dtype=a.dtype)])
    return toeplitz(col, row)


def _lp_improve(a: np.ndarray,
                target_sum: float,
                deadline: float,
                max_iters: int = 300) -> tuple[np.ndarray, float]:
    """
    Perform a few iterations of the LP‑based improvement.
    Returns the best vector found and its score.
    """
    n = a.shape[0]
    best_seq = a.copy()
    best_score = _max_convolution(a)      # sum = target_sum ⇒ score = max conv
    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        # current maximum convolution
        M = _max_convolution(a)

        # build the (2n‑1)×n convolution matrix
        if _SCIPY_AVAILABLE:
            A = _build_constraint_matrix(a)

            # linear programme: maximise Σb  ⇔ minimise −Σb
            c = -np.ones(n, dtype=np.float64)
            b_ub = np.full(2 * n - 1, M, dtype=np.float64)

            # solve
            res = linprog(c, A_ub=A, b_ub=b_ub,
                          bounds=[(0, None)] * n,
                          method='highs',
                          options={'presolve': True, 'disp': False})
            if not res.success:
                # LP failed – give up on this phase
                break
            b = res.x
        else:
            # No SciPy: abort LP phase
            break

        sum_b = b.sum()
        if sum_b <= 0.0:
            break

        # scale to the required ‖a‖₁ = target_sum
        g = b * (target_sum / sum_b)

        improved = False
        # a few mixing coefficients – try the most aggressive first
        for alpha in (1.0, 0.75, 0.5, 0.25, 0.125, 0.875):
            cand = (1.0 - alpha) * a + alpha * g
            # clipping to the bounds enforced by evaluate_sequence
            cand = np.clip(cand, 0.0, 1000.0)

            # renormalise – clipping can change the ℓ₁‑norm
            total = cand.sum()
            if total <= 0.0:
                continue
            cand = cand * (target_sum / total)

            cand_score = _max_convolution(cand)
            if cand_score < best_score - 1e-12:
                best_seq = cand.copy()
                best_score = cand_score
                a = cand
                improved = True
                print(f"[LP iter {it:4d}] α={alpha:.3f}  new best = {best_score:.6f}")
                break

        if not improved:
            # small random jitter to try to escape a flat region
            jitter = np.random.randn(n) * 0.01 * target_sum
            cand = a + jitter
            cand = np.clip(cand, 0.0, 1000.0)
            total = cand.sum()
            if total > 0.0:
                cand = cand * (target_sum / total)
                cand_score = _max_convolution(cand)
                if cand_score < best_score - 1e-12:
                    best_seq = cand.copy()
                    best_score = cand_score
                    a = cand
                    print(f"[LP jitter {it:4d}] new best = {best_score:.6f}")

        # early stop if we already reached the target
        if best_score <= 1.503:
            break

    return best_seq, best_score


def _softmax_adam_opt(a0: np.ndarray,
                      deadline: float,
                      max_iters: int = 2000,
                      target_sum: float | None = None) -> tuple[np.ndarray, float]:
    """
    Projected Adam optimiser on the probability simplex (soft‑max
    parametrisation).  This is a lightweight copy of the previously
    supplied code with a few tweaks for speed.
    """
    n = a0.shape[0]
    if target_sum is None:
        target_sum = math.sqrt(2.0 * n)

    # initialise logits from the starting point
    p0 = np.clip(a0 / a0.sum(), 1e-12, None)
    z = np.log(p0)

    # Adam parameters
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m = np.zeros_like(z)
    v = np.zeros_like(z)

    best_seq = a0.copy()
    best_score = _max_convolution(a0)

    it = 0
    last_improve = 0

    while time.time() < deadline and it < max_iters:
        it += 1

        # reconstruct a from logits
        max_z = np.max(z)
        exp_z = np.exp(z - max_z)
        p = exp_z / exp_z.sum()
        a = target_sum * p

        # evaluate current max‑convolution
        conv = np.convolve(a, a)
        max_val = conv.max()
        # active constraints
        tol = max_val * 1e-12 + 1e-15
        active_k = np.where(conv >= max_val - tol)[0]

        # sub‑gradient of the max‑convolution
        g = np.zeros_like(a)
        for k in active_k:
            lo = max(0, k - (n - 1))
            hi = min(k, n - 1)
            i_vals = np.arange(lo, hi + 1, dtype=int)
            j_vals = k - i_vals
            g[i_vals] += 2.0 * a[j_vals]

        # gradient w.r.t. logits (soft‑max chain rule)
        avg_g = np.dot(p, g)
        grad = target_sum * p * (g - avg_g)

        # Adam update
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)

        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        direction = -m_hat / (np.sqrt(v_hat) + eps)

        # back‑tracking line‑search in logits space
        step = 1.0
        accepted = False
        cur_score = max_val
        while step > 1e-8:
            cand_z = z + step * direction
            max_zc = np.max(cand_z)
            exp_zc = np.exp(cand_z - max_zc)
            pc = exp_zc / exp_zc.sum()
            cand_a = target_sum * pc
            cand_score = _max_convolution(cand_a)
            if cand_score < cur_score - 1e-12:
                z = cand_z
                a = cand_a
                cur_score = cand_score
                accepted = True
                if cand_score < best_score - 1e-12:
                    best_score = cand_score
                    best_seq = cand_a.copy()
                    last_improve = it
                    print(f"[Adam iter {it:5d}] new best = {best_score:.6f}")
                break
            step *= 0.5

        if not accepted and it % 400 == 0 and (it - last_improve) > 2000:
            # occasional jitter to escape plateaus
            jitter = np.random.randn(n) * 0.01
            cand_z = z + jitter
            max_zc = np.max(cand_z)
            exp_zc = np.exp(cand_z - max_zc)
            pc = exp_zc / exp_zc.sum()
            cand_a = target_sum * pc
            cand_score = _max_convolution(cand_a)
            if cand_score < cur_score - 1e-12:
                z = cand_z
                a = cand_a
                cur_score = cand_score
                if cand_score < best_score - 1e-12:
                    best_score = cand_score
                    best_seq = cand_a.copy()
                    last_improve = it
                    print(f"[Adam jitter {it:5d}] new best = {best_score:.6f}")

        if best_score <= 1.503:
            break

    return best_seq, best_score


def propose_candidate(seed: int = 42,
                     budget_s: float = 1000.0,
                     **kwargs) -> list[float]:
    """
    Search for a non‑negative step‑function sequence that minimises the
    provided ``evaluate_sequence`` score.

    The method starts from the best known construction (if the global
    variable ``height_sequence_1`` exists) and repeatedly applies the
    LP‑based refinement described in the problem statement.  When the
    LP phase makes no progress we fall back to a projected Adam optimiser
    on the simplex.  The whole run respects the 1000 s budget.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 0.5    # tiny safety margin

    # ------------------------------------------------------------------
    # Choose an initial length n and an initial vector.
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=float)
        n0 = init.size
    else:
        n0 = 2000
        init = np.random.rand(n0)

    # We will try a couple of different lengths (helps escaping local minima)
    candidate_lengths = [max(1000, n0 // 2),
                         n0,
                         min(3000, n0 * 2)]

    best_overall_seq = None
    best_overall_score = float('inf')

    # ------------------------------------------------------------------
    # Main outer loop – perform several independent restarts until time runs out.
    # ------------------------------------------------------------------
    while time.time() < deadline:
        # pick a length (cycling through the list)
        n = candidate_lengths[int(time.time() * 1000) % len(candidate_lengths)]
        # initialise a random point (or a shortened version of the global best)
        if "height_sequence_1" in globals():
            # take a random slice/resample of the known best
            src = globals()["height_sequence_1"]
            if len(src) >= n:
                idx = np.random.choice(len(src), n, replace=False)
                a0 = np.asarray(src, dtype=float)[idx]
            else:
                # pad with random values
                a0 = np.concatenate([src, np.random.rand(n - len(src))])
        else:
            a0 = np.random.rand(n)

        target_sum = math.sqrt(2.0 * n)
        a0 = a0 * (target_sum / a0.sum())

        # ------------------------------------------------------------------
        # Phase 1 – LP refinement
        # ------------------------------------------------------------------
        phase_deadline = min(deadline, time.time() + 300.0)  # at most 5 min on LP
        a_lp, score_lp = _lp_improve(a0, target_sum, phase_deadline, max_iters=200)

        # ------------------------------------------------------------------
        # Phase 2 – Adam/soft‑max optimisation (fallback if we have time left)
        # ------------------------------------------------------------------
        if time.time() < deadline:
            phase_deadline2 = deadline
            a_adam, score_adam = _softmax_adam_opt(a_lp, phase_deadline2,
                                                  max_iters=4000,
                                                  target_sum=target_sum)
        else:
            a_adam, score_adam = a_lp, score_lp

        # keep the best from this restart
        if score_adam < best_overall_score:
            best_overall_score = score_adam
            best_overall_seq = a_adam.copy()
            print(f"[restart] n={n}  new global best = {best_overall_score:.6f}")

        # stop early if we have already reached the target bound
        if best_overall_score <= 1.503:
            break

        # small safeguard: avoid endless looping if time is almost exhausted
        if time.time() + 5.0 > deadline:
            break

    # Final sanity – clip to the limits enforced by the evaluator
    best_overall_seq = np.clip(best_overall_seq, 0.0, 1000.0)
    # renormalise to the required ℓ₁‑norm (just in case clipping changed it)
    final_sum = best_overall_seq.sum()
    if final_sum > 0.0:
        final_target = math.sqrt(2.0 * best_overall_seq.size)
        best_overall_seq = best_overall_seq * (final_target / final_sum)

    return best_overall_seq.tolist()