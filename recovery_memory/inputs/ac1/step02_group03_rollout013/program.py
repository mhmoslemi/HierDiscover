"""
Hybrid optimization for the step‑function “max‑auto‑correlation” problem.

The objective (after fixing the ℓ₁‑norm to √(2 n)) is simply the
maximum entry of the self‑convolution a∗a.
We start from the best known sequence (if available) and run a short
simulated‑annealing phase to break possible bad local structure.
Then we repeatedly solve a linear programme:

    maximise   𝟙ᵀb
    subject to  a∗b ≤ M   (pointwise)
                b ≥ 0

where M is the current maximum convolution value.
Because the constraints are linear in b, the LP is convex and can be
solved quickly with HiGHS.  The optimal b has a larger ℓ₁‑norm than a;
after normalising b back to the target ℓ₁‑norm the maximum convolution
drops (roughly by the factor S/∥b∥₁).  Repeating this step drives the
maximum towards the theoretical lower bound (≈1).

The algorithm finishes with a tiny deterministic hill‑climb and returns
the best sequence found as a plain Python list.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x) = z}."""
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
    # enforce exact sum (tiny numerical errors)
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full linear convolution a*a using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())      # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


def _max_conv_val(a: np.ndarray) -> float:
    """Return max(a*a) – the quantity that evaluate_sequence finally returns."""
    return _max_convolution(a).max()


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function with minimal max‑self‑convolution.
    Returns a Python list of heights; the external harness will call
    evaluate_sequence on the result.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a few seconds margin for the final evaluation/printing
    deadline = start_time + budget_s - 5.0

    # ------------------- problem size ------------------------------------
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    # target ℓ₁‑norm (scale‑invariant, keep inside evaluator limits)
    target_sum = math.sqrt(2.0 * n)

    # ------------------- initialise a feasible point ----------------------
    if base_seq is not None and np.random.rand() < 0.8:
        a = base_seq.copy()
        # tiny perturbation to avoid being exactly at a previous optimum
        a += np.random.randn(n) * (target_sum * 0.001)
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    cur_score = _max_conv_val(a)          # because sum(a)=√(2n) ⇒ score = max(conv)
    best_seq = a.copy()
    best_score = cur_score

    print(f"[INIT] n={n}, initial_score={best_score:.6f}")

    # ------------------------------------------------------------------
    # Phase 1 – short simulated‑annealing to diversify the starting point
    # ------------------------------------------------------------------
    sa_deadline = start_time + budget_s * 0.15   # ~15 % of the total budget
    itr = 0
    while time.time() < sa_deadline:
        itr += 1
        # simple mass‑transfer move
        i, j = np.random.choice(n, 2, replace=False)
        # temperature‑like linear cooling
        temp = max(0.001, 1.0 - itr / 50000.0)
        max_transfer = a[i] * min(0.4, temp)      # transfer up to 40 % of mass at i
        if max_transfer <= 0:
            continue
        delta = np.random.rand() * max_transfer
        cand = a.copy()
        cand[i] -= delta
        cand[j] += delta

        cand_score = _max_conv_val(cand)

        # Metropolis acceptance
        if cand_score < cur_score or np.random.rand() < math.exp((cur_score - cand_score) / max(temp, 1e-12)):
            a = cand
            cur_score = cand_score
            if cand_score < best_score - 1e-12:
                best_score = cand_score
                best_seq = cand.copy()
                print(f"[SA {itr:06d}] new best = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Phase 2 – LP‑driven improvement (the core of the method)
    # ------------------------------------------------------------------
    lp_iter = 0
    no_improve = 0
    while time.time() < deadline:
        lp_iter += 1
        M = _max_conv_val(a)          # current maximal convolution value

        # Build the convolution matrix A such that A @ b = a∗b  (full length)
        # Add a tiny epsilon to avoid exact zero columns (prevents unboundedness)
        eps = 1e-12
        a_eps = a + eps
        col = np.concatenate([a_eps, np.zeros(n - 1)])
        row = np.concatenate([a_eps[:1], np.zeros(n - 1)])
        A = toeplitz(col, row)        # shape (2n‑1, n)

        # Linear programme: maximise Σb  ⇔ minimise -Σb
        c = -np.ones(n)
        b_ub = np.full(2 * n - 1, M)
        # Upper bound for each variable – large enough not to be active,
        # but finite to keep the problem bounded even if some columns are zero.
        bound_val = target_sum * 10.0
        bounds = [(0.0, bound_val) for _ in range(n)]

        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})

        if not res.success:
            print(f"[LP {lp_iter}] linprog failed (status {res.status}); aborting LP phase.")
            break

        b0 = res.x
        sum_b = b0.sum()

        # If the programme could not increase the ℓ₁‑norm we are stuck.
        if sum_b <= target_sum * (1.0 + 1e-8):
            no_improve += 1
            if no_improve >= 5:
                print(f"[LP {lp_iter}] No ℓ₁‑norm increase for 5 consecutive steps – stopping LP phase.")
                break
            continue
        no_improve = 0

        # Scale back to the required ℓ₁‑norm
        scale = target_sum / sum_b
        b = b0 * scale

        b_score = _max_conv_val(b)

        # Accept the candidate if it improves the best score found so far
        if b_score < best_score - 1e-12:
            best_score = b_score
            best_seq = b.copy()
            a = b.copy()
            cur_score = b_score
            print(f"[LP {lp_iter:05d}] improved → score={best_score:.6f} (scale={scale:.4f})")
        else:
            # If the pure LP solution did not improve, try a simple mixing step
            mix = 0.5 * a + 0.5 * b
            mix_score = _max_conv_val(mix)
            if mix_score < best_score - 1e-12:
                best_score = mix_score
                best_seq = mix.copy()
                a = mix.copy()
                cur_score = mix_score
                print(f"[LP {lp_iter:05d}] mixed improvement → score={best_score:.6f}")
            else:
                # keep the old a for the next iteration
                a = a  # unchanged

        # Early exit if we have already reached the target bound
        if best_score <= 1.503 + 1e-6:
            print(f"[TARGET] Reached score ≤ 1.503 after {lp_iter} LP steps.")
            break

    # ------------------------------------------------------------------
    # Phase 3 – final deterministic hill‑climb (tiny mass transfers)
    # ------------------------------------------------------------------
    for _ in range(2000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.005
        if eps <= 0:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = _project_to_simplex(cand, target_sum)
        cand_score = _max_conv_val(cand)
        if cand_score < best_score:
            best_score = cand_score
            best_seq = cand.copy()

    # ------------------------------------------------------------------
    # Final verification with the official evaluator (it also clips)
    # ------------------------------------------------------------------
    final_score = evaluate_sequence(best_seq.tolist())
    total_time = time.time() - start_time
    print(f"[DONE] time={total_time:.1f}s  best_score={best_score:.6f}  final_score={final_score:.6f}")

    # The harness expects a plain Python list
    return best_seq.tolist()