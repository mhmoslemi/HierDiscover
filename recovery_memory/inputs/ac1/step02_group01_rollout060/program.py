"""
Propose a step‑function that minimises the black‑box score.

The algorithm has three stages.

1️⃣  *Wide exploration* – a collection of simple analytic families
    (uniform, exponential, power‑law, two‑block, asymmetric V‑shapes,
    random sparse masks).  Every candidate is re‑scaled to the required
    ℓ¹‑norm √(2·n) and the best one is retained.

2️⃣  *Linear‑programming refinement* – starting from the best candidate we
    solve the LP

        maximise   Σ g_j
        subject to (f * g)_k ≤ M   for all k,
                   g_j ≥ 0,

    where `f` is the current vector, `M = max(f*f)`.  The LP pushes mass
    towards positions that do not increase the maximal convolution value.
    The solution `g` is re‑scaled to the target ℓ¹‑norm and mixed with `f`
    (geometric step‑size that decays).  The LP is solved with SciPy’s
    HiGHS optimiser and is repeated a handful of times.

3️⃣  *Fine‑grained Adam optimisation* – a smooth log‑sum‑exp surrogate of
    the max‑convolution is minimised using Adam with projection onto the
    simplex.  The surrogate temperature β grows from 5 to 500, turning the
    surrogate into the true max at the end of the run.

Finally a cheap mass‑transfer hill‑climber is applied for the remaining
time.  The routine stops before the global 1000 s budget expires and
returns the best sequence found (plain ``list[float]``).

All helper routines are top‑level and do not capture closures.
"""

import math
import time
import random
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Helper: projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x >= 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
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
# Helper: evaluate a candidate (first normalise to the required ℓ¹‑norm)
# ----------------------------------------------------------------------
def eval_candidate(raw: np.ndarray, target_sum: float) -> float:
    """Scale `raw` to have ℓ¹‑norm `target_sum` and evaluate it."""
    tot = raw.sum()
    if tot <= 0.0:
        return np.inf
    cand = raw * (target_sum / tot)
    # ``evaluate_sequence`` expects a plain Python list.
    return evaluate_sequence(cand.tolist())


# ----------------------------------------------------------------------
# Helper: gradient of the smooth log‑sum‑exp surrogate of max‑conv.
# ----------------------------------------------------------------------
def weighted_gradient(seq: np.ndarray, beta: float) -> np.ndarray:
    """
    ∇_a  ( (1/β)·log Σ_i exp(β·(a*a)_i) )
    using a single convolution.
    """
    n = seq.size
    conv = np.convolve(seq, seq)                 # length 2n‑1
    max_c = conv.max()
    w_raw = np.exp(beta * (conv - max_c))
    w = w_raw / w_raw.sum()                      # soft‑max weights, Σ w = 1
    rev = seq[::-1]
    tmp = np.convolve(rev, w, mode='full')
    grad = 2.0 * tmp[n - 1:n - 1 + n]            # the n relevant entries
    return grad


# ----------------------------------------------------------------------
# Helper: build the (2n‑1) × n matrix A where A[k, j] = f_{k‑j} (0 if out of range)
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    n = f.size
    rows = np.zeros((2 * n - 1, n), dtype=np.float64)
    for k in range(2 * n - 1):
        i_min = max(0, k - (n - 1))
        i_max = min(k, n - 1)
        idx = np.arange(i_min, i_max + 1, dtype=int)
        rows[k, idx] = f[k - idx]
    return rows


# ----------------------------------------------------------------------
# Phase‑2: LP refinement (max‑convolution bound)
# ----------------------------------------------------------------------
def lp_refine(f: np.ndarray, target_sum: float, deadline: float,
              max_lp_iters: int = 12, initial_t: float = 0.5) -> tuple:
    """
    Perform a few LP steps that increase Σ g while keeping (f * g)_k ≤ M.
    Returns the best sequence and its score.
    """
    n = f.size
    best_seq = f.copy()
    best_score = eval_candidate(best_seq, target_sum)
    M = np.convolve(f, f).max()
    t = initial_t

    for it in range(max_lp_iters):
        if time.time() >= deadline:
            break
        A = build_conv_matrix(f)                     # (2n‑1) × n
        c = -np.ones(n)                               # maximise Σ g  => minimise -Σ g
        b_ub = np.full(2 * n - 1, M, dtype=np.float64)

        # solve the LP
        res = linprog(c, A_ub=A, b_ub=b_ub,
                      bounds=[(0, None)] * n,
                      method='highs', options={'presolve': True})

        if not res.success:
            # fallback – stop the LP phase
            break

        g0 = res.x
        sum_g0 = g0.sum()
        if sum_g0 <= 0:
            break

        # rescale to the required ℓ¹‑norm
        g = g0 * (target_sum / sum_g0)

        # geometric mixing, the step size shrinks steadily
        f = (1.0 - t) * f + t * g
        t = t * 0.85  # decreasing step‑size

        # recompute the bound M and evaluate
        M = np.convolve(f, f).max()
        score = eval_candidate(f, target_sum)
        if score < best_score:
            best_score = score
            best_seq = f.copy()
            print(f"[LP {it+1}] improved score = {score:.6f}")

        # early exit if we have already passed the target
        if best_score <= 1.503:
            break

    return best_seq, best_score


# ----------------------------------------------------------------------
# Phase‑3: Adam based optimiser of the smooth surrogate
# ----------------------------------------------------------------------
def adam_optimize(start_seq: np.ndarray, target_sum: float,
                  deadline: float) -> tuple:
    """Adam optimiser of the log‑sum‑exp surrogate with simplex projection."""
    n = start_seq.size
    seq = start_seq.copy()
    m = np.zeros_like(seq)
    v = np.zeros_like(seq)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    best_seq = seq.copy()
    best_score = eval_candidate(seq, target_sum)

    it = 0
    beta_start = 5.0
    beta_end = 500.0
    max_iters = 200_000

    while time.time() < deadline and it < max_iters:
        it += 1
        # temperature schedule (linear in the iteration index)
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = weighted_gradient(seq, beta)

        # Adam update
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)

        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = 0.5 / (np.sqrt(v_hat) + eps)          # per‑coordinate step
        seq_new = seq - step * m_hat
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        score = eval_candidate(seq_new, target_sum)
        if score < best_score:
            best_score = score
            best_seq = seq_new.copy()
            print(f"[Adam {it:6d}] improved score = {score:.6f}")
            if best_score <= 1.503:
                break

        seq = seq_new

        # occasional jitter to escape plateaus
        if it % 4000 == 0:
            eps_j = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps_j
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_score


# ----------------------------------------------------------------------
# Phase‑4: cheap hill‑climber that moves a tiny mass between two indices
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> tuple:
    """Random single‑unit mass transfers while the score improves."""
    n = seq.size
    best_seq = seq.copy()
    best_score = eval_candidate(seq, target_sum)
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or seq[i] < eps:
            continue
        cand = seq.copy()
        cand[i] -= eps
        cand[j] += eps
        score = eval_candidate(cand, target_sum)
        if score < best_score:
            best_score = score
            best_seq = cand.copy()
            seq = cand
            print(f"[Hill‑climb] new best = {score:.6f}")
            if best_score <= 1.503:
                break

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 12345, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence``.  The routine respects a ~1000 s budget,
    prints progress, and finally returns the best list it found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # tiny safety margin

    # ------------------------------------------------------------------
    # Choose problem size -------------------------------------------------
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        # use the length of the previously found sequence, but cap it for speed
        n = min(800, len(globals()["height_sequence_1"]))
    else:
        n = 800                               # a comfortable size for the LP phase

    target_sum = math.sqrt(2.0 * n)          # required ℓ¹‑norm

    # ------------------------------------------------------------------
    # Phase 1 – wide exploration of simple analytic families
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

    # 1. Uniform baseline
    uniform = np.full(n, target_sum / n)
    try_candidate(uniform, "uniform")

    # 2. Exponential decay families  a_i = exp(-α·i)
    alphas = np.logspace(-4, -1, 20)            # α from 1e‑4 to 1e‑1
    for α in alphas:
        cand = np.exp(-α * np.arange(n))
        try_candidate(cand, f"exp α={α:.5f}")

    # 3. Power‑law decay families  a_i = (i+1)^{-p}
    for p in (0.5, 0.75, 1.0, 1.25, 1.5):
        cand = 1.0 / np.power(np.arange(1, n + 1), p)
        try_candidate(cand, f"power p={p}")

    # 4. Asymmetric V‑shapes (only left side decays, right side flat)
    for β in np.logspace(-2, 0, 12):
        left = 1.0 / (1.0 + β * np.arange(n))          # decreasing left side
        cand = left * 0.5 + (target_sum / n) * 0.5      # blend with uniform base
        try_candidate(cand, f"asym‑V β={β:.4f}")

    # 5. Two‑block piecewise constant sequences
    block_fracs = [0.02, 0.05, 0.10, 0.15, 0.25]
    for frac in block_fracs:
        sz = max(1, int(round(frac * n)))
        inner_sz = n - 2 * sz
        if inner_sz <= 0:
            continue
        outer_val = 0.7 * target_sum / (2 * sz)   # outer blocks a bit heavier
        inner_val = 0.3 * target_sum / inner_sz
        cand = np.full(n, inner_val)
        cand[:sz] = outer_val
        cand[-sz:] = outer_val
        try_candidate(cand, f"piecewise sz={sz}")

    # 6. Random sparse masks (m non‑zero entries, equal height)
    for m in (50, 80, 120, 160, 200):
        for _ in range(8):
            mask = np.zeros(n)
            idx = np.random.choice(n, size=m, replace=False)
            mask[idx] = 1.0
            cand = mask                 # equal mass on the chosen positions
            try_candidate(cand, f"sparse m={m}")

    # 7. Include the previous global solution if present (rescaled)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            # down‑sample / truncate to the current length
            prev = prev[:n] if prev.size > n else np.pad(prev, (0, n - prev.size))
        try_candidate(prev, "prev_best")

    # ------------------------------------------------------------------
    # Phase 2 – LP based refinement (if we have time left)
    # ------------------------------------------------------------------
    if time.time() < deadline and best_seq is not None:
        best_seq, best_score = lp_refine(best_seq, target_sum,
                                         deadline,
                                         max_lp_iters=12,
                                         initial_t=0.5)

    # ------------------------------------------------------------------
    # Phase 3 – Adam optimiser of the smooth surrogate
    # ------------------------------------------------------------------
    if time.time() < deadline and best_seq is not None:
        best_seq, best_score = adam_optimize(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Phase 4 – cheap mass‑transfer hill climbing (remaining time)
    # ------------------------------------------------------------------
    if time.time() < deadline and best_seq is not None:
        best_seq, best_score = hill_climb(best_seq, target_sum, deadline)

    print(f"Search finished – best score = {best_score:.6f} (n = {n})")
    return best_seq.tolist()