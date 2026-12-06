"""
Propose a step‑function sequence that minimizes the evaluation metric.

The algorithm is a hybrid of three ideas:

1.  Simulated‑annealing (SA) with a simple random mass‑transfer move.
2.  A projected‑gradient move that pushes mass away from the current
    convolution peak.
3.  An occasional linear‑programming (LP) refinement that, for the
    current sequence `f`, computes a vector `g` of maximal total mass
    under the constraint `f * g ≤ max(f * f)`.  After projecting `g`
    onto the ℓ₁‑simplex (∑ = √(2 n)) the LP‑solution is used as a new
    candidate – this often yields a sizeable drop in the objective.

The SA run lasts almost the whole allotted time (≈ 990 s).  The LP
refinement is invoked every few‑seconds and the whole search is
restarted when no improvement has been seen for a long stretch.
Finally a deterministic hill‑climb with tiny mass transfers cleans
the last bits.

All numbers are kept non‑negative and far below the 0‑1000 clipping
range used by `evaluate_sequence`, so the returned list is safe to
feed directly to the official scorer.
"""

import time
import math
import numpy as np
import scipy.optimize


# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, sum(x) = z}."""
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
    # re‑normalise to eliminate tiny numerical drift
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """
    Full self‑convolution a*a using a power‑of‑two FFT.
    Returns a 1‑D array of length 2*len(a)-1.
    """
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    # Numerical noise can make a few entries slightly negative;
    # they do not affect the max.
    return conv


# ----------------------------------------------------------------------
def _score(a: np.ndarray) -> float:
    """Fast surrogate of evaluate_sequence: 2·n·max(conv)/sum²."""
    total = a.sum()
    if total < 1e-12:
        return float('inf')
    conv = _max_convolution(a)
    m = conv.max()
    n = a.shape[0]
    return 2.0 * n * m / (total * total)


# ----------------------------------------------------------------------
def _build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build matrix A (shape (2n‑1, n)) such that (A @ g)[k] = (f * g)[k].
    Row k contains the relevant slice of f.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.empty((rows, n), dtype=np.float64)
    # each column j contributes f to rows j … j+n‑1
    for j in range(n):
        A[j:j + n, j] = f
    return A


# ----------------------------------------------------------------------
def _lp_improve(f: np.ndarray, target_sum: float) -> tuple[np.ndarray, float] | tuple[None, None]:
    """
    Solve the linear programme:
        maximise    1ᵀ g
        subject to  f * g ≤ M   (M = max(f*f))
                    0 ≤ g ≤ 1000
    Returns (g, score(g)) on success, otherwise (None, None).
    """
    n = f.shape[0]
    M = _max_convolution(f).max()
    A = _build_conv_matrix(f)                 # (2n‑1) × n
    b = np.full(A.shape[0], M, dtype=np.float64)

    c = -np.ones(n, dtype=np.float64)         # minimise –sum(g)  → maximise sum(g)
    bounds = [(0.0, 1000.0)] * n

    # modern HiGHS solver is fast and robust
    res = scipy.optimize.linprog(c, A_ub=A, b_ub=b, bounds=bounds,
                                 method='highs', options={'presolve': True})

    if not res.success:
        return None, None

    g = res.x
    # put g on the same ℓ₁‑simplex as the SA part (scale does not matter,
    # but it keeps numbers comparable and safely below 1000)
    g = _project_to_simplex(g, target_sum)
    return g, _score(g)


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    The routine runs for at most `budget_s` seconds and returns the best
    sequence found as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 2.0   # leave a small safety margin

    # ------------------------------------------------------------------
    # Problem size ----------------------------------------------------
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    # Target ℓ₁‑norm (scale is irrelevant for the true objective)
    target_sum = math.sqrt(2.0 * n)

    # ------------------------------------------------------------------
    # Initialise a feasible point on the simplex
    if base_seq is not None and np.random.rand() < 0.5:
        a = base_seq.copy()
        a += np.random.randn(n) * (target_sum * 0.001)  # tiny jitter
        a = np.maximum(a, 0.0)
    else:
        a = np.random.rand(n)

    a = _project_to_simplex(a, target_sum)

    cur_score = _score(a)
    best_seq = a.copy()
    best_score = cur_score

    # ------------------------------------------------------------------
    # Simulated‑annealing / projected‑gradient schedule
    T0 = 1.0           # initial temperature
    Tf = 1e-5          # final temperature
    prob_grad = 0.45  # probability of a gradient move
    max_iters = 5_000_000
    itr = 0
    last_improve = 0
    last_lp = 0
    lp_interval = 30_000   # try an LP refinement roughly every 30 k iters

    while time.time() < deadline and itr < max_iters:
        itr += 1
        # --------------------------------------------------------------
        # Temperature (exponential decay driven by elapsed fraction)
        elapsed = time.time() - start_time
        frac = elapsed / (budget_s - 2.0)
        t = T0 * (Tf / T0) ** frac

        # --------------------------------------------------------------
        # Choose a move
        if np.random.rand() < prob_grad:
            # ---------- projected gradient move ------------------------
            conv = _max_convolution(a)
            k_max = int(conv.argmax())

            # sub‑gradient of the peak entry (see analysis)
            grad = np.zeros_like(a)
            lo = max(0, k_max - (n - 1))
            hi = min(n - 1, k_max)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad[idx] = 2.0 * a[k_max - idx]

            step = t * 0.6   # a slightly larger step than the original code
            a_candidate = a - step * grad
            a_candidate = _project_to_simplex(a_candidate, target_sum)
        else:
            # ---------- random mass‑transfer (SA) -----------------------
            i, j = np.random.choice(n, 2, replace=False)
            max_transfer = a[i] * min(0.5, t)
            if max_transfer <= 0:
                continue
            delta = np.random.rand() * max_transfer
            a_candidate = a.copy()
            a_candidate[i] -= delta
            a_candidate[j] += delta
            # projection keeps the ℓ₁‑norm exact
            a_candidate = _project_to_simplex(a_candidate, target_sum)

        cand_score = _score(a_candidate)

        # ----- Metropolis acceptance ----------------------------------
        if cand_score < cur_score:
            accept = True
        else:
            accept = np.random.rand() < math.exp((cur_score - cand_score) / (t + 1e-20))

        if accept:
            a = a_candidate
            cur_score = cand_score
            if cand_score < best_score - 1e-12:
                best_score = cand_score
                best_seq = a.copy()
                last_improve = itr
                if itr % 1_000 == 0:
                    print(f"[{itr:07d}] NEW BEST (SA)  score={best_score:.6f}")

        # --------------------------------------------------------------
        # Periodic LP refinement
        if itr - last_lp >= lp_interval:
            last_lp = itr
            g, g_score = _lp_improve(a, target_sum)
            if g is not None and g_score is not None:
                if g_score < best_score - 1e-12:
                    best_score = g_score
                    best_seq = g.copy()
                    a = g.copy()
                    cur_score = g_score
                    last_improve = itr
                    print(f"[{itr:07d}] LP IMPROVEMENT score={best_score:.6f}")

        # --------------------------------------------------------------
        # Stagnation restart
        if itr - last_improve > 200_000:
            # reset from the best found so far with a fresh perturbation
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.002)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            cur_score = _score(a)
            last_improve = itr
            print(f"[{itr:07d}] RESTART (no improvement)")

        # Light progress report
        if itr % 10_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{itr:07d}] elapsed={elapsed:.1f}s  cur={cur_score:.6f}  best={best_score:.6f}")

    # ------------------------------------------------------------------
    # Final deterministic hill‑climbing – tiny mass shuffles
    for _ in range(3_000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = best_seq[i] * 0.003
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
    final_score = evaluate_sequence(best_seq.tolist())
    print(f"[DONE] time={total_time:.1f}s  best_score={best_score:.6f}  final_score={final_score:.6f}")

    # Return a plain Python list
    return best_seq.tolist()