"""
Hybrid sub‑gradient / LP optimiser for the “step‑function’’ evaluation problem.

The algorithm works on the ℓ₁‑simplex (∑a = √(2 n)) and repeatedly
* computes the full self‑convolution a*a,
* builds a smooth approximation of the max‑convolution using a soft‑max
  weighting (parameter α) and takes a projected gradient step away from the
  weighted peak,
* every few hundred iterations solves a tiny linear programme
  max ∑g  s.t. g≥0  and (a·g)≤M (M = current max‑convolution).  The LP gives a
  direction that can push additional mass into “slack’’ positions.  The LP
  solution is rescaled to the simplex and blended with the current iterate.

Occasional random mass‑transfer perturbations and restarts prevent stagnation.
The implementation relies only on NumPy, SciPy and the supplied
`evaluate_sequence` function.
"""

import time
import math
import numpy as np
import scipy.sparse
import scipy.optimize


def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project a non‑negative vector v onto the simplex {x≥0, sum(x)=z}."""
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
    # correct tiny rounding errors on the sum
    w *= z / (w.sum() + 1e-20)
    return w


def _max_convolution(a: np.ndarray) -> np.ndarray:
    """Full self‑convolution a*a (length 2·n‑1) using a power‑of‑two FFT."""
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())  # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


def _score(a: np.ndarray) -> float:
    """Fast surrogate of evaluate_sequence: 2·n·max(conv)/sum² (sum is normalized)."""
    total = a.sum()
    if total < 1e-12:
        return float("inf")
    conv = _max_convolution(a)
    return float(2.0 * a.shape[0] * conv.max() / (total * total))


def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    Returns a plain Python list of heights.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # a small safety margin

    # ----------------------------------------------------------------------
    # Problem size ---------------------------------------------------------
    # use the provided construction if available, otherwise start with n≈3000
    base_seq = None
    if "height_sequence_1" in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)

    # a moderately large n gives the algorithm more degrees of freedom
    n = 3000
    if base_seq is not None:
        n = max(n, base_seq.size)        # keep the existing length if it is larger
    n = min(n, 5000)                     # upper bound to stay fast & memory‑light

    target_sum = math.sqrt(2.0 * n)      # ℓ₁‑norm we keep throughout

    # ----------------------------------------------------------------------
    # Initialise a feasible point on the simplex ---------------------------
    a = np.random.rand(n)
    if base_seq is not None:
        # embed the known construction (centre‑aligned) into the new length
        a[: base_seq.size] = base_seq
        a += np.random.randn(n) * (target_sum * 0.001)   # tiny jitter
    a = _project_to_simplex(a, target_sum)

    cur_score = _score(a)
    best_seq = a.copy()
    best_score = cur_score

    # ----------------------------------------------------------------------
    # Hyper‑parameters -----------------------------------------------------
    max_iters = 250_000                     # hard cap on iteration count
    lp_interval = 400                       # solve an LP every this many steps
    soft_alpha = 12.0                       # softness of the max‑approximation
    step0 = 0.8                             # initial gradient step magnitude
    t_lp = 0.3                              # blending factor for LP updates
    last_improve = 0

    # ----------------------------------------------------------------------
    # Main optimisation loop ------------------------------------------------
    itr = 0
    while time.time() < deadline and itr < max_iters:
        itr += 1

        # -------------------------------------------------- convolution & max
        conv = _max_convolution(a)
        max_val = conv.max()

        # ---------------------------------------------------- soft‑max weights
        # w_k = exp(α·(c_k – max))  ;   max weight = 1, others < 1
        w = np.exp(soft_alpha * (conv - max_val))

        # ----------------------------------------------------------- gradient
        L = conv.size                         # = 2·n‑1
        w_rev = w[::-1]                      # reversed for correlation
        size = 1 << ((n + L - 1).bit_length())   # FFT length ≥ n+L‑1
        fa = np.fft.rfft(a, n=size)
        fw = np.fft.rfft(w_rev, n=size)
        prod = fa * fw
        corr = np.fft.irfft(prod, n=size)[: n + L - 1]   # length = n+L‑1
        # gradient_i = 2 * Σ_k w_k a_{k‑i} = 2 * corr[L‑1‑i]
        grad = 2.0 * corr[L - 1 - np.arange(n)]

        # ----------------------------------------------------- projected step
        # step size gradually decays (≈ 1/√iteration)
        step = step0 / math.sqrt(itr + 1.0)
        a_candidate = a - step * grad
        a_candidate = _project_to_simplex(a_candidate, target_sum)

        cand_score = _score(a_candidate)

        # --------------------------------------------------------- acceptance
        if cand_score < best_score - 1e-12:
            best_score = cand_score
            best_seq = a_candidate.copy()
            last_improve = itr
            print(f"[{itr:06d}] NEW BEST  score={best_score:.6f}")

        # simple Metropolis‑like rule to allow occasional uphill moves
        if cand_score < cur_score or np.random.rand() < math.exp((cur_score - cand_score) / (step + 1e-12)):
            a = a_candidate
            cur_score = cand_score

        # ------------------------------------------------------- LP direction
        if itr % lp_interval == 0 and time.time() < deadline - 5.0:
            # Build constraint matrix A_ub where (A_ub @ g)_k = (a * g)_k
            # A_ub has constant diagonals equal to entries of a.
            # offsets = -np.arange(n)  (negative because row = col + offset)
            offsets = -np.arange(n)
            diags = [np.full(n, a[d]) for d in range(n)]   # each diagonal length = n
            A_ub = scipy.sparse.diags(diags, offsets, shape=(2 * n - 1, n), format="csr")
            b_ub = np.full(2 * n - 1, max_val)

            # maximise ∑g  ⇔ minimise −∑g
            c = -np.ones(n)
            bounds = [(0.0, target_sum) for _ in range(n)]

            res = scipy.optimize.linprog(c, A_ub=A_ub, b_ub=b_ub,
                                        bounds=bounds, method="highs",
                                        options={"presolve": True, "time_limit": 5.0})
            if res.success:
                g0 = res.x
                sum_g0 = g0.sum()
                if sum_g0 > 0:
                    g = g0 * (target_sum / sum_g0)          # scale to the simplex
                    a_lp = (1.0 - t_lp) * a + t_lp * g      # convex blend
                    a_lp = _project_to_simplex(a_lp, target_sum)
                    lp_score = _score(a_lp)
                    if lp_score < best_score - 1e-12:
                        best_score = lp_score
                        best_seq = a_lp.copy()
                        last_improve = itr
                        print(f"[{itr:06d}] LP IMPROV   score={best_score:.6f}")
                    if lp_score < cur_score:
                        a = a_lp
                        cur_score = lp_score

        # ---------------------------------------------------------- restart
        if itr - last_improve > 50_000:
            # Re‑inject a random perturbation around the best point seen so far
            a = best_seq + np.random.randn(n) * (target_sum * 0.002)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            last_improve = itr
            print(f"[{itr:06d}] RESTART (stagnation)")

        # ----------------------------------------------------- lightweight logging
        if itr % 5_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:06d}] elapsed={elapsed:.1f}s cur={cur_score:.6f} best={best_score:.6f}")

    # ----------------------------------------------------------------------
    # Final deterministic hill‑climb (tiny mass transfers)
    for _ in range(3_000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.01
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

    # ----------------------------------------------------------------------
    # Verify with the official (security‑hardened) evaluator
    final_score = evaluate_sequence(best_seq.tolist())
    total_time = time.time() - start_time
    print(f"[DONE] time={total_time:.1f}s best_score={best_score:.6f} final_score={final_score:.6f}")

    return best_seq.tolist()