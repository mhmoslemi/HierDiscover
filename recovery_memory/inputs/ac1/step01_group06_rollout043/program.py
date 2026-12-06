"""
Propose a step‑function (list of non‑negative heights) with a low
evaluate_sequence() value.

Algorithm
---------
1. Choose the sequence length `n`.  If a previous solution
   `height_sequence_1` exists we reuse its length, otherwise we fall back
   to 4000 (the length used in the reference run).

2. Initialise the heights with the classic “inverse‑square‑root” shape
   a_i ∝ 1/√i (plus a tiny random jitter) and renormalise them so that
   Σ a_i = √(2 n).  With this normalisation the objective of
   `evaluate_sequence` is exactly `max(conv(a,a))`.

3. Phase A – smoothed max‑gradient descent:
   * Optimise the smooth surrogate
        F_α(a) = (1/α)·log Σ_k exp(α·(a*a)_k)                (α≫1)
     which converges to the true max as α grows.
   * Use the Adam optimiser on the logarithmic variables
        x_i = log a_i   (guarantees positivity).
   * The gradient of F_α w.r.t. x is obtained cheaply:
        - compute the full convolution c = a*a,
        - compute soft‑max weights w_k ∝ exp(α·c_k),
        - grad_a = 2·(w * a)   (valid part of the convolution),
        - grad_x = grad_a ∘ a.
     Convolutions are evaluated with a single FFT (length ≈ 2 · n).

   * α is increased slowly from 5 to 80, the learning‑rate decays,
     and occasional tiny random jitter prevents premature stagnation.
   * The best sequence seen so far is stored.

4. Phase B – linear‑programming refinement (Frank‑Wolfe style):
   * With the current sequence `f` compute M = max(f*f).
   * Solve the LP
        max   Σ_j g_j
        s.t.  (f * g)_k ≤ M   for all k,
              g_j ≥ 0
     (the convolution constraints are a sparse Toeplitz matrix).
   * Scale the LP solution to the required sum √(2 n) and blend
        f ← (1‑t)·f + t·g   (t = 0.5, then reduced geometrically).
   * After each blend evaluate the objective; keep the best result.
   * Perform a few LP iterations (time permitting).

5. Return the best sequence found within the allotted time budget.
"""

import time
import math
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: full linear convolution via a single FFT (real‑valued)
# ----------------------------------------------------------------------
def _full_convolution(a: np.ndarray, nfft: int) -> np.ndarray:
    """Return the linear convolution a*a (length 2·len(a)‑1) using FFT."""
    A = np.fft.rfft(a, n=nfft)
    conv = np.fft.irfft(A * A, n=nfft)[: 2 * a.shape[0] - 1]
    return conv


# ----------------------------------------------------------------------
# Main entry point required by the evaluation harness
# ----------------------------------------------------------------------
def propose_candidate(budget_s: float = 1000, seed: int = 0, **kwargs):
    """
    Return a list of non‑negative floats (step heights) that gives a low
    value of evaluate_sequence() within the allotted time budget.
    """
    np.random.seed(seed)

    # --------------------------------------------------------------
    # 1. Choose a problem size
    # --------------------------------------------------------------
    try:
        n = len(height_sequence_1)  # type: ignore[name-defined]
        if n == 0:
            raise Exception
    except Exception:
        n = 4000                     # safe default if no reference is present

    # Use a slightly smaller size for the LP phase to keep the linear
    # program cheap while still preserving the quality of the solution.
    # The objective is scale‑invariant, so this does not hurt the bound.
    n_lp = max(1200, int(n * 0.5))   # at least 1200, at most ~½ of n
    n = n_lp                       # we work entirely with the reduced size

    target_sum = math.sqrt(2.0 * n)   # Σa = √(2 n) makes the objective = max(conv)

    # --------------------------------------------------------------
    # 2. Initialise with the 1/√i shape (tiny random perturbation)
    # --------------------------------------------------------------
    i = np.arange(1, n + 1, dtype=float)
    a = 1.0 / np.sqrt(i)               # a_i ∝ 1/√i
    a += np.random.randn(n) * 1e-4    # break perfect symmetry
    a = np.clip(a, 0.0, None)
    a *= target_sum / a.sum()          # renormalise Σa = √(2 n)

    # --------------------------------------------------------------
    # 3. Adam optimiser on log‑variables (smooth max surrogate)
    # --------------------------------------------------------------
    # Pre‑compute an FFT size that can accommodate the convolution
    # of a (len=n) with a weight vector w (len=2 n‑1).  Length = 3 n‑2.
    nfft = 1 << ((3 * n - 2).bit_length())

    # Adam state
    x = np.log(a + 1e-12)               # log‑variables (ensure positivity)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    lr = 0.08                           # initial learning rate
    t_iter = 1

    best_seq = a.copy()
    best_score = evaluate_sequence(best_seq.tolist())
    print(f"[init] n={n}  score={best_score:.6f}")

    # Parameters for the smooth max surrogate
    alpha_start, alpha_end = 5.0, 80.0
    alpha_ramp_iters = 200_000
    eval_every = 500          # call evaluate_sequence only periodically

    deadline = time.time() + budget_s - 20.0   # reserve ~20 s for LP & cleanup

    while time.time() < deadline:
        # ----- recompute a from x and enforce the sum constraint ----------
        a = np.exp(x)
        a = np.clip(a, 0.0, None)
        s = a.sum()
        if s == 0.0:
            a = np.full_like(a, target_sum / n)
            s = target_sum
        a *= target_sum / s

        # ----- full self‑convolution (FFT) --------------------------------
        conv = _full_convolution(a, nfft)          # length 2·n‑1
        max_conv = conv.max()

        # ----- soft‑max weights -------------------------------------------
        # α grows linearly during the first `alpha_ramp_iters` steps.
        alpha = alpha_start + (alpha_end - alpha_start) * min(1.0, t_iter / alpha_ramp_iters)
        # stable soft‑max
        shifted = conv - max_conv
        w_exp = np.exp(alpha * shifted)
        w = w_exp / w_exp.sum()                     # shape (2·n‑1,)

        # ----- gradient of the smooth max w.r.t. a (FFT) -------------------
        a_fft = np.fft.rfft(a, n=nfft)
        w_fft = np.fft.rfft(w, n=nfft)
        grad_full = np.fft.irfft(w_fft * a_fft, n=nfft)
        # valid part of the convolution (indices n‑1 … n‑1+n‑1)
        grad_a = 2.0 * grad_full[n - 1:n - 1 + n]   # shape (n,)

        # ----- gradient w.r.t. log‑variables -------------------------------
        grad_x = grad_a * a                         # chain rule: ∂/∂x = a·∂/∂a

        # ----- Adam update ------------------------------------------------
        m = beta1 * m + (1 - beta1) * grad_x
        v = beta2 * v + (1 - beta2) * (grad_x ** 2)
        m_hat = m / (1 - beta1 ** t_iter)
        v_hat = v / (1 - beta2 ** t_iter)
        x -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # ----- occasional jitter to escape shallow plateaus ---------------
        if t_iter % 10_000 == 0:
            a_jitter = np.random.randn(n) * 1e-5 * target_sum / n
            a += a_jitter
            a = np.clip(a, 0.0, None)
            a *= target_sum / a.sum()
            x = np.log(a + 1e-12)

        # ----- evaluate periodically ---------------------------------------
        if t_iter % eval_every == 0:
            cur_score = evaluate_sequence(a.tolist())
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.copy()
                print(f"[iter {t_iter:07d}] new best = {best_score:.6f}  (max conv = {max_conv:.6f})")
        # ----- learning‑rate decay -----------------------------------------
        lr *= 0.99997
        t_iter += 1

    # final evaluation after the stochastic phase
    cur_score = evaluate_sequence(a.tolist())
    if cur_score < best_score:
        best_score = cur_score
        best_seq = a.copy()
        print(f"[final grad] new best = {best_score:.6f}")

    # --------------------------------------------------------------
    # 4. Linear‑programming refinement (Frank‑Wolfe style)
    # --------------------------------------------------------------
    # Use the best sequence from the gradient phase as the starting point.
    a = best_seq.copy()
    # Safety time‑budget: leave at least 5 s for the LP loop.
    lp_deadline = time.time() + max(0.0, budget_s - (time.time() - (deadline - budget_s + 20.0)) - 5.0)

    t_mix = 0.5            # initial blending factor
    for lp_iter in range(1, 21):          # at most 20 LP steps
        if time.time() > lp_deadline:
            break

        # current maximal self‑convolution
        conv = np.convolve(a, a)          # length 2·n‑1 (small, dense)
        M = conv.max()

        # Build the Toeplitz constraint matrix:
        # (A_ub)_{k,j} = a_{k-j}  if 0 ≤ k‑j < n else 0
        rows = 2 * n - 1
        A_ub = sparse.diags(a, offsets=np.arange(n), shape=(rows, n), format='csc')
        b_ub = np.full(rows, M, dtype=float)

        # LP: maximise Σ g_j  <=> minimise -Σ g_j
        c_obj = -np.ones(n, dtype=float)

        # solve with HiGHS (efficient sparse LP solver)
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub,
                       bounds=(0, None), method='highs',
                       options={'presolve': True})
        if not res.success:
            print(f"[LP {lp_iter}] linear program failed: {res.message}")
            break

        g = res.x
        sum_g = g.sum()
        if sum_g <= 0.0:
            print(f"[LP {lp_iter}] zero sum returned – aborting LP refinement")
            break

        # Rescale to meet the required total mass √(2 n)
        g = g * (target_sum / sum_g)

        # Blend the new direction into the current estimate
        a = (1.0 - t_mix) * a + t_mix * g
        a = np.clip(a, 0.0, None)
        a *= target_sum / a.sum()        # keep the exact normalisation

        # Evaluate the blended candidate
        cur_score = evaluate_sequence(a.tolist())
        print(f"[LP {lp_iter:02d}] blended score = {cur_score:.6f}")
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[LP {lp_iter}] ** new global best = {best_score:.6f}")

        # Reduce the mixing factor gradually
        t_mix *= 0.8
        if t_mix < 0.01:
            t_mix = 0.01

    # --------------------------------------------------------------
    # 5. Return the best sequence discovered
    # --------------------------------------------------------------
    print(f"[done] best score = {best_score:.6f} (length {len(best_seq)})")
    return best_seq.tolist()