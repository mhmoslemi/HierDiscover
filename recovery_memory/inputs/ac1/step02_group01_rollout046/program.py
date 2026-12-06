"""
Search for a step‑function (non‑negative sequence) that minimises the
`evaluate_sequence` score.

The algorithm proceeds in four stages, each respecting the 1000 s wall‑clock
budget:

1. **Broad exploration** – a collection of parametric families (uniform,
   V‑shaped, exponential, cosine, piecewise‑constant), Dirichlet / Gamma
   draws and random starts are generated, normalised to the required L¹‑norm
   (√(2·n)) and the best is remembered.

2. **Projected sub‑gradient descent** – the true objective
   ``max_i (a*a)_i`` is minimised directly.  At every iteration the sub‑gradient
   is obtained from the active (maximal) convolution entries, a momentum term
   is added, and the step is projected onto the simplex
   `{x ≥ 0, Σx = √(2·n)}`.  The step size follows a 1/√t schedule.
   This phase runs until only a few seconds remain.

3. **Feasibility LP boost** – with the current sequence `f`,
   the linear programme `max Σ g_j  s.t. f⨂g ≤ M, g ≥ 0` (where `M` is the
   current maximal convolution) is solved (HiGHS).  The optimal `g` is
   normalised to the L¹‑norm and blended with `f` via a short line‑search;
   any improvement is kept.

4. **Directed mass‑transfer hill‑climbing** – using the sub‑gradient,
   mass is repeatedly moved from indices that contribute most to the current
   peak to indices that contribute least.  Only moves that improve the score
   are accepted.

All heavy work (convolutions, projections) is performed with NumPy; the
objective value for a normalised sequence equals the maximal auto‑convolution
value, so `np.convolve` (or a simple FFT wrapper) is used instead of calling
`evaluate_sequence` repeatedly.  Progress and intermediate best scores are
printed; the best sequence found is returned as a plain ``list[float]``.
"""

import math
import time
import random
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

# ------------------------------------------------------------
# Helper: projection of a vector onto the simplex {x ≥ 0, Σx = s}
# ------------------------------------------------------------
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


# ------------------------------------------------------------
# Helper: fast full convolution (FFT based)
# ------------------------------------------------------------
def full_convolution(a: np.ndarray) -> np.ndarray:
    """Return a * a (full linear convolution) using FFT."""
    n = a.size
    size = 1 << ((2 * n - 1).bit_length())
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ------------------------------------------------------------
# Helper: compute the objective value (max of auto‑convolution)
# ------------------------------------------------------------
def conv_max(seq: np.ndarray) -> float:
    """Maximum entry of the auto‑convolution of seq."""
    return float(full_convolution(seq).max())


# ------------------------------------------------------------
# Helper: sub‑gradient of max_i (a*a)_i and its value
# ------------------------------------------------------------
def subgrad_and_score(seq: np.ndarray):
    """
    Return (g, max_val) where g is a sub‑gradient of max_i (seq*seq)_i
    and max_val is that maximal convolution entry.
    """
    n = seq.size
    conv = np.convolve(seq, seq)  # length 2n‑1, dense but fast for n≈2000
    max_val = conv.max()
    # active set (may contain several indices)
    active = (conv == max_val).astype(float)
    cnt = active.sum()
    if cnt == 0:
        w = np.zeros_like(active)
    else:
        w = active / cnt               # average over the active constraints
    # gradient = 2 * rev(seq) * w   (convolution)
    rev = seq[::-1]
    grad_full = np.convolve(rev, w, mode='full')
    grad = 2.0 * grad_full[n - 1 : n - 1 + n]
    return grad, max_val


# ------------------------------------------------------------
# Main optimiser
# ------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0) -> list:
    """Search for a non‑negative step‑height sequence that minimises evaluate_sequence."""
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # reserve a tiny margin for the final return
    deadline = start_time + budget_s - 0.2

    # --------------------------------------------------------
    # Determine problem size – use previous best if available
    # --------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 2000                # a safe default
        init_seq = None

    target_sum = math.sqrt(2.0 * n)     # the required L¹‑norm

    # --------------------------------------------------------
    # Phase 1 – wide exploration of simple families
    # --------------------------------------------------------
    best_seq = None
    best_score = np.inf

    def try_candidate(cand: np.ndarray, label: str = ""):
        nonlocal best_seq, best_score
        total = cand.sum()
        if total <= 0.0:
            return
        cand = cand * (target_sum / total)   # normalise to required sum
        score = conv_max(cand)               # equals evaluate_sequence after normalisation
        if score < best_score:
            best_score = score
            best_seq = cand.copy()
            print(f"[{label}] new best = {score:.6f}")

    # 1. Uniform baseline
    uniform = np.full(n, target_sum / n)
    try_candidate(uniform, "uniform")

    # 2. Symmetric V‑shaped families a_i = 1/(1+β·dist_i)^p
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    betas = np.logspace(-3, 1.0, 30)               # 0.001 … 10
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            try_candidate(cand, f"Vshape p={p} β={beta:.4f}")

    # 3. Exponential decay families
    for lam in (0.001, 0.005, 0.01, 0.05, 0.1):
        cand = np.exp(-lam * dist)
        try_candidate(cand, f"exp λ={lam}")

    # 4. Cosine‑bump families
    for amp in (0.5, 1.0, 2.0):
        cand = 1.0 + amp * np.cos(np.pi * dist / (n // 2))
        cand = np.maximum(cand, 0.0)
        try_candidate(cand, f"cos amp={amp}")

    # 5. Piecewise‑constant outer/inner blocks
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

    # 6. Symmetric Dirichlet / Gamma draws
    alphas = [0.1, 0.5, 1.0, 2.0, 5.0]
    for alpha in alphas:
        raw = np.random.dirichlet([alpha] * n)
        sym = (raw + raw[::-1]) * 0.5
        try_candidate(sym, f"dirichlet α={alpha}")

    for _ in range(8):
        cand = np.random.rand(n)
        try_candidate(cand, "rand")

    # 7. Include previous best if present
    if init_seq is not None:
        try_candidate(init_seq, "prev_best")

    # Fallback safety
    if best_seq is None:
        best_seq = uniform.copy()
        best_score = conv_max(best_seq)

    # --------------------------------------------------------
    # Phase 2 – projected sub‑gradient descent on the true max‑conv.
    # --------------------------------------------------------
    seq = best_seq.copy()
    momentum = np.zeros_like(seq)
    mu = 0.9                         # momentum coefficient
    alpha0 = 0.7                     # initial step‑size factor
    it = 0
    last_improvement = 0
    max_iters = 200_000

    while time.time() < deadline and it < max_iters:
        it += 1
        grad, cur_max = subgrad_and_score(seq)

        # descent direction with momentum
        direction = -grad
        # keep sum of updates zero (the projection will re‑impose the correct sum)
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        new_score = conv_max(seq_new)

        if new_score < best_score - 1e-9:
            best_score = new_score
            best_seq = seq_new.copy()
            last_improvement = it
            print(f"Iter {it:6d} – improved score = {new_score:.6f}")

            # early exit if we have already crossed the target
            if best_score <= 1.503:
                print("Target reached during gradient phase – stopping early.")
                break

        seq = seq_new

        # occasional jitter if we seem stuck
        if it % 2500 == 0 and (it - last_improvement) > 5000:
            eps = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"Iter {it:6d} – injected jitter to escape stagnation")

    # --------------------------------------------------------
    # Phase 3 – linear‑programming boost (single LP solve)
    # --------------------------------------------------------
    # Build the convolution matrix for the current best sequence
    if time.time() < deadline:
        f = best_seq.copy()
        M = conv_max(f)                     # current maximal convolution value
        # Toeplitz matrix T such that (T @ g) = f ⊛ g
        col = np.concatenate([f, np.zeros(n - 1, dtype=np.float64)])
        row = np.concatenate([np.array([f[0]], dtype=np.float64), np.zeros(n - 1, dtype=np.float64)])
        A = toeplitz(col, row)              # shape (2n‑1, n)
        b = np.full(2 * n - 1, M, dtype=np.float64)

        c = -np.ones(n, dtype=np.float64)   # maximise Σ g_j  ⇒ minimise -Σ g_j
        bounds = [(0, None)] * n

        print("Solving LP to obtain a beneficial direction...")
        lp_res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
        if lp_res.success and lp_res.x.sum() > 0:
            g = lp_res.x
            sum_g = g.sum()
            # Normalise g to the required L¹‑norm
            g_norm = g * (target_sum / sum_g)

            # Try a few convex‑combination weights τ ∈ (0,1)
            for tau in (0.1, 0.2, 0.3, 0.5, 0.7):
                cand = (1 - tau) * f + tau * g_norm
                cand = simplex_projection(cand, target_sum)
                cand_score = conv_max(cand)
                if cand_score < best_score:
                    best_score = cand_score
                    best_seq = cand.copy()
                    print(f"LP blend τ={tau:.2f} → new best = {cand_score:.6f}")
        else:
            print("LP failed or gave a trivial solution – skipping LP boost.")

    # --------------------------------------------------------
    # Phase 4 – directed mass‑transfer hill‑climbing
    # --------------------------------------------------------
    seq = best_seq.copy()
    epsilon = 0.001 * target_sum / n      # tiny amount of mass to relocate each move

    while time.time() < deadline:
        grad, cur_max = subgrad_and_score(seq)
        src = int(np.argmax(grad))       # contributes most to the current peak
        tgt = int(np.argmin(grad))       # contributes least
        if seq[src] < epsilon:
            # pick a random feasible source if current one is too small
            candidates = np.where(seq >= epsilon)[0]
            if candidates.size == 0:
                break
            src = int(np.random.choice(candidates))

        cand = seq.copy()
        move = min(epsilon, seq[src])
        cand[src] -= move
        cand[tgt] += move
        # sum unchanged, non‑negativity preserved
        cand_score = conv_max(cand)
        if cand_score < best_score:
            best_score = cand_score
            best_seq = cand.copy()
            seq = cand
            print(f"Hill‑climb → new best = {cand_score:.6f}")

    # --------------------------------------------------------
    # Return the best sequence found (as a plain Python list)
    # --------------------------------------------------------
    total_iters = it
    print(f"Search finished after {total_iters} gradient iterations – best score = {best_score:.6f}")
    return best_seq.tolist()