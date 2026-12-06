"""
Propose a step‑function (non‑negative sequence) with minimal ‑∞ convolution norm.

Algorithm outline
-----------------
1. **Problem size & target L1 norm**  
   n = len(height_sequence_1) if that variable exists, else 2000.  
   The scorer normalises every candidate to ∑a = √(2 n); after normalisation the
   score equals the maximum entry of the linear convolution a∗a.

2. **Coarse exploration (Phase 0)** – generate a few simple families
   (uniform, V‑shaped, piecewise‑constant, random Dirichlet draws, the
   previous best) and keep the one with the smallest true score.

3. **Linear‑programming improvement (Phase 1)** – the convex problem

        minimise   t
        s.t.       (f∗b)[k] ≤ t   ∀k
                   b ≥ 0 , ∑b = √(2 n)

   is tackled by the classic alternating LP described in the statement.
   Keeping the current f, we compute M = max(f∗f) and solve

        maximise   ∑b
        s.t.       (f∗b)[k] ≤ M , b ≥ 0

   The solution b₀ is rescaled to have the correct L1‑sum and mixed with f:
   f ← (1‑τ) f + τ b (τ is a small step size).  Repeating this step drives M
   down.  The LP is solved with SciPy’s HiGHS interior‑point method on a sparse
   matrix (only n² non‑zero entries).

4. **Projected sub‑gradient descent (Phase 2)** – after the LP phase we
   apply a simple sub‑gradient method directly on the true max‑convolution
   (no smooth surrogate).  The sub‑gradient of the maximal convolution entry
   k is 2·a reflected and shifted; after a step we project back onto the
   simplex (∑a = √(2 n), a≥0).  A diminishing step size α/√t and occasional
   jitter avoid stagnation.

5. **Cheap hill‑climbing (Phase 3)** – move a tiny amount of mass ε from one
   index to another while preserving the sum; keep any improvement.

The whole routine respects the 1000 s budget, prints progress, and finally
returns the best normalised list it has found.
"""

import math
import time
import random
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
# Helper: projection of a vector onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    # Sort v in descending order
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Helper: evaluate a raw candidate after scaling to the required L1‑norm
# ----------------------------------------------------------------------
def eval_candidate(raw: np.ndarray, target_sum: float) -> float:
    """Scale raw to have L1‑norm target_sum and call evaluate_sequence."""
    total = raw.sum()
    if total <= 0.0:
        return np.inf
    cand = raw * (target_sum / total)
    # evaluate – the black‑box expects a plain Python list
    return evaluate_sequence(cand.tolist())


# ----------------------------------------------------------------------
# Helper: full linear convolution (length 2n‑1) via FFT (real‑valued)
# ----------------------------------------------------------------------
def full_convolution(seq: np.ndarray) -> np.ndarray:
    """Return the linear convolution seq * seq (full, length 2n‑1)."""
    n = seq.size
    L = 2 * n - 1
    # next power of two for efficient FFT
    size = 1 << ((L - 1).bit_length())
    fft_seq = np.fft.rfft(seq, n=size)
    prod = fft_seq * fft_seq
    conv_full = np.fft.irfft(prod, n=size)
    return conv_full[:L]


# ----------------------------------------------------------------------
# Helper: sub‑gradient of the maximal convolution entry
# ----------------------------------------------------------------------
def max_convolution_subgradient(seq: np.ndarray, max_idx: int) -> np.ndarray:
    """Gradient of (a*a)[max_idx] with respect to a (factor 2 included)."""
    n = seq.size
    grad = np.zeros_like(seq)
    if max_idx < n:
        # valid i: 0 … max_idx
        grad[: max_idx + 1] = 2.0 * seq[max_idx::-1]
    else:
        start = max_idx - n + 1           # first index that contributes
        grad[start:] = 2.0 * seq[start:][::-1]
    return grad


# ----------------------------------------------------------------------
# Helper: one LP improvement step (Phase 1)
# ----------------------------------------------------------------------
def lp_improvement_step(seq: np.ndarray,
                        target_sum: float,
                        tau: float,
                        row_idx: np.ndarray,
                        col_idx: np.ndarray,
                        deadline: float) -> tuple[np.ndarray, float] | tuple[None, None]:
    """Perform a single LP improvement step and return new sequence + score."""
    n = seq.size
    # 1) current max convolution
    conv = full_convolution(seq)
    M = conv.max()

    # 2) build sparse matrix for (seq * b)[k] ≤ M   (k = 0 … 2n‑2)
    #    each column j contains seq shifted by j → data = tile(seq, n)
    data = np.tile(seq, n)
    A_ub = csr_matrix((data, (row_idx, col_idx)), shape=(2 * n - 1, n))

    # 3) solve the LP: maximise   ∑b   (i.e. minimise   -∑b)
    c = -np.ones(n)                     # minimise -sum(b)  → maximise sum(b)
    b_ub = np.full(2 * n - 1, M)       # RHS of the convolution constraints
    bounds = [(0.0, None)] * n

    # use the HiGHS interior‑point method (fast for this size)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})

    if not res.success:
        return None, None

    b = res.x
    sum_b = b.sum()
    if sum_b <= 0:
        return None, None

    # 4) scale to the prescribed L1‑norm and mix with the current sequence
    g = b * (target_sum / sum_b)

    # try a few mixing factors and keep the best (cheap line‑search)
    best_seq = None
    best_score = np.inf
    # candidate τ values – we already have a base τ, explore a neighbourhood
    tau_candidates = [tau, tau * 0.5, tau * 1.5, min(1.0, tau * 2.0)]
    for t in tau_candidates:
        cand = (1.0 - t) * seq + t * g
        # re‑normalise just in case of numerical drift
        cand *= target_sum / cand.sum()
        score = eval_candidate(cand, target_sum)
        if score < best_score:
            best_score = score
            best_seq = cand

        # stop early if time runs out
        if time.time() >= deadline:
            break

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main optimiser entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """Search for a non‑negative step‑function that minimises evaluate_sequence."""
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # keep a small safety margin for the final return
    deadline = start_time + budget_s - 0.2

    # ------------------------------------------------------------------
    # 1) problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 2000
        init_seq = None

    target_sum = math.sqrt(2.0 * n)          # the L1‑norm used by the scorer

    # ------------------------------------------------------------------
    # 2) Phase 0 – coarse families (quick exhaustive search)
    # ------------------------------------------------------------------
    best_seq = None
    best_score = np.inf

    def try_candidate(cand: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_score
        score = eval_candidate(cand, target_sum)
        if score < best_score:
            best_score = score
            best_seq = cand * (target_sum / cand.sum())
            print(f"[{label}] new best = {score:.6f}")

    # uniform baseline
    uniform = np.full(n, target_sum / n)
    try_candidate(uniform, "uniform")

    # V‑shaped families a_i = 1/(1+β·dist_i)^p
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    betas = np.logspace(-3, 1.0, 20)   # fewer points than the previous script
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            try_candidate(cand, f"Vshape p={p} β={beta:.4f}")

    # Piecewise constant: large outer block, small inner block
    outer_fracs = [0.02, 0.05, 0.08, 0.12, 0.18]
    outer_masses = [0.5, 0.6, 0.7, 0.8, 0.9]
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for mass in outer_masses:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            try_candidate(cand, f"piecewise outer={outer_sz} mass={mass:.2f}")

    # Symmetric Dirichlet / Gamma draws
    alphas = [0.1, 0.5, 1.0, 2.0, 5.0]
    for alpha in alphas:
        raw = np.random.gamma(alpha, size=n)
        sym = (raw + raw[::-1]) * 0.5
        try_candidate(sym, f"gamma α={alpha}")

    # A few pure random starts
    for i in range(6):
        cand = np.random.rand(n)
        try_candidate(cand, f"rand{i}")

    # Previous best if present
    if init_seq is not None:
        try_candidate(init_seq, "prev_best")

    # safety fallback
    if best_seq is None:
        best_seq = uniform.copy()
        best_score = eval_candidate(best_seq, target_sum)

    # ------------------------------------------------------------------
    # 3) Phase 1 – LP based alternating improvement
    # ------------------------------------------------------------------
    # Pre‑compute the static index pattern for the convolution matrix
    # row_idx[j, i] = i + j  (i = shift, j = column index)
    base = np.arange(n, dtype=np.int32)
    row_idx_matrix = base[:, None] + base[None, :]            # shape (n,n)
    row_idx = row_idx_matrix.ravel('F')                       # column‑major flatten
    col_idx = np.repeat(np.arange(n, dtype=np.int32), n)      # each column repeated n times

    seq = best_seq.copy()
    tau = 0.3                      # initial mixing factor for LP update
    max_lp_iters = 15

    print("\n=== LP Improvement Phase ===")
    for lp_it in range(max_lp_iters):
        if time.time() >= deadline:
            break
        new_seq, new_score = lp_improvement_step(seq, target_sum, tau,
                                                 row_idx, col_idx, deadline)
        if new_seq is None:
            print(f"[LP {lp_it}] LP failed or gave no improvement – stopping.")
            break

        if new_score < best_score:
            best_score = new_score
            best_seq = new_seq.copy()
            print(f"[LP {lp_it}] improved score = {new_score:.6f}")

        seq = new_seq
        # slowly reduce the mixing factor to stabilise
        tau = max(0.05, tau * 0.85)

        # early exit if we already beat the target
        if best_score <= 1.503:
            print("Target reached inside LP phase – exiting early.")
            break

    # ------------------------------------------------------------------
    # 4) Phase 2 – sub‑gradient descent on the true max‑convolution
    # ------------------------------------------------------------------
    print("\n=== Sub‑gradient Descent Phase ===")
    seq = best_seq.copy()
    it = 0
    alpha0 = 0.6
    last_improve = 0

    while time.time() < deadline:
        it += 1
        # compute current convolution and locate maximal entries
        conv = full_convolution(seq)
        max_val = conv.max()
        max_idxs = np.where(np.abs(conv - max_val) < 1e-12)[0]

        # combine sub‑gradients for all maximal indices
        grad = np.zeros_like(seq)
        for k in max_idxs:
            grad += max_convolution_subgradient(seq, k)
        grad /= len(max_idxs)                # average if several ties

        # descent step (move opposite to gradient)
        step = alpha0 / math.sqrt(it)
        seq_new = seq - step * grad

        # enforce feasibility (non‑negative + fixed sum)
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        # evaluate
        score = eval_candidate(seq_new, target_sum)

        if score < best_score:
            best_score = score
            best_seq = seq_new.copy()
            last_improve = it
            print(f"Iter {it:5d} – improved score = {score:.6f}")

        seq = seq_new

        # jitter if stuck for a while
        if it % 500 == 0 and it - last_improve > 2000:
            eps = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"Iter {it:5d} – injected jitter to escape plateau")

        # stop after a reasonable number of iterations
        if it >= 200000:
            break

    # ------------------------------------------------------------------
    # 5) Phase 3 – cheap mass‑transfer hill‑climbing for the remaining time
    # ------------------------------------------------------------------
    print("\n=== Hill‑climbing Phase ===")
    seq = best_seq.copy()
    epsilon = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or seq[i] < epsilon:
            continue
        cand = seq.copy()
        cand[i] -= epsilon
        cand[j] += epsilon
        score = eval_candidate(cand, target_sum)
        if score < best_score:
            best_score = score
            best_seq = cand.copy()
            seq = cand
            print(f"Hill‑climb – new best = {score:.6f}")

    # ------------------------------------------------------------------
    # 6) Return the best sequence found
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    print(f"\nSearch finished after {elapsed:.1f}s – best score = {best_score:.6f}")
    return best_seq.tolist()