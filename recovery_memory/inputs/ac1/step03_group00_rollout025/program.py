"""
Simple but diverse search for a non‑negative step function that
minimises the maximum value of its self‑convolution (the score
returned by `evaluate_sequence`).  The routine consists of three
independent phases that are deliberately different from the previous
gradient‑descent+hill‑climbing implementation:

1. **Broad parametric sweep** – a large collection of analytically
   defined families (uniform, exponential, power‑law, V‑shapes,
   two‑level piecewise constant, random Dirichlet draws, …) is
   generated.  Every candidate is projected onto the simplex
   `{x≥0, Σx = √(2·n)}` and its max‑convolution is evaluated with a
   fast FFT based convolution.  The best candidate is kept.

2. **Linear‑programming “best‑response’’ step** – for the current
   sequence `f` we solve the LP  

        maximise   Σ b_j
        subject to  (f * b)_k ≤ M   for all k
                    b_j ≥ 0

   where `M` is the present maximal self‑convolution of `f`.  The LP
   returns a new direction `b`.  After scaling `b` to the required
   ℓ¹‑norm we take a small convex combination `f ← (1‑t)·f + t·b`
   (with `t≈0.3`) and repeat while time permits.  This is the exact
   “LP‑step’’ described in the literature and often yields a rapid
   drop of the peak.

3. **Guided hill‑climbing** – using the sub‑gradient of the
   max‑convolution (the sum of the gradients of all active constraints)
   we repeatedly move a tiny amount of mass from the most harmful
   coordinate to the most beneficial one.  The move is accepted if it
   reduces the peak, otherwise it may be accepted with a small
   temperature‑dependent probability (simulated‑annealing style).

All updates stay on the simplex `{x≥0, Σx = √(2·n)}`.  The algorithm
stops a few tenths of a second before the allotted budget and returns
the best sequence discovered.
"""

import math
import random
import time
import numpy as np

# ----------------------------------------------------------------------
# Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # descending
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


def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using a real FFT (length 2·len‑1)."""
    n = x.shape[0]
    m = 2 * n                     # zero‑padding length (power of two not required)
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def eval_score(seq: np.ndarray, target_sum: float) -> float:
    """
    Return the max‑convolution of `seq` after scaling it to have
    ℓ¹‑norm = target_sum.  This is exactly the score returned by
    `evaluate_sequence` when the sum constraint is satisfied.
    """
    total = seq.sum()
    if total <= 0.0:
        return np.inf
    scale = target_sum / total
    scaled = seq * scale
    conv = linear_convolution(scaled)
    return float(conv.max())


# ----------------------------------------------------------------------
# Linear‑programming “best‑response’’ step (requires SciPy if available)
# ----------------------------------------------------------------------
try:
    import scipy.optimize as _opt

    def _lp_max_sum_under_bound(kernel: np.ndarray, bound: float) -> np.ndarray | None:
        """
        Solve   maximise Σ b_j   s.t.   (kernel * b)_k ≤ bound ∀k,  b ≥ 0.
        Returns the optimal b (may be all‑zeros if the bound is too tight)
        or None on failure.
        """
        n = kernel.shape[0]
        # Build the (2n‑1) × n convolution matrix for the kernel
        rows = np.zeros((2 * n - 1, n), dtype=np.float64)
        for k in range(2 * n - 1):
            j_start = max(0, k - (n - 1))
            j_end = min(n - 1, k)
            idx = np.arange(j_start, j_end + 1, dtype=int)
            rows[k, idx] = kernel[k - idx]          # kernel[i‑j] → row entry
        A_ub = rows
        b_ub = np.full(2 * n - 1, bound, dtype=np.float64)
        c = -np.ones(n, dtype=np.float64)          # maximise Σ b  ⇔ minimise -Σ b
        bounds = [(0.0, None)] * n
        res = _opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                           bounds=bounds, method='highs',
                           options={'presolve': True, 'time_limit': 10.0})
        if res.success:
            return res.x
        return None

except Exception:                               # SciPy not present – dummy stub
    _opt = None

    def _lp_max_sum_under_bound(kernel: np.ndarray, bound: float) -> np.ndarray | None:
        return None


# ----------------------------------------------------------------------
# Gradient of the (non‑smooth) max‑convolution (sub‑gradient)
# ----------------------------------------------------------------------
def max_convolution_subgradient(a: np.ndarray, conv: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Sub‑gradient of f(a)=max_i (a*a)_i.
    `conv` must be the full linear convolution of `a` with itself.
    The gradient is   2·conv_rev(a, 1_{active}) .
    """
    M = conv.max()
    active = (conv >= M - eps).astype(np.float64)        # 0/1 mask, length 2n‑1
    rev = a[::-1]
    tmp = np.convolve(rev, active, mode="full")
    grad = 2.0 * tmp[len(a) - 1: len(a) - 1 + len(a)]
    return grad


# ----------------------------------------------------------------------
# Candidate generation – phase 1
# ----------------------------------------------------------------------
def _try_candidate(cand: np.ndarray, label: str,
                   best_seq: np.ndarray, best_score: float,
                   target_sum: float) -> tuple[np.ndarray, float]:
    """Scale `cand`, compute its score and update the current best."""
    total = cand.sum()
    if total <= 0.0:
        return best_seq, best_score
    cand = cand * (target_sum / total)          # project onto ℓ¹‑simplex (norm‑preserving)
    score = eval_score(cand, target_sum)
    if score < best_score - 1e-12:
        print(f"[{label}] new best = {score:.6f}")
        return cand.copy(), score
    return best_seq, best_score


def propose_candidate(seed: int = 42,
                     budget_s: float = 1000.0,
                     **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises the
    `evaluate_sequence` score.  The routine respects the given time
    budget (default 1000 s) and returns the best sequence found.
    """
    # ------------------------------------------------------------------
    # Basic set‑up
    # ------------------------------------------------------------------
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3                # small safety margin

    # Problem size – reuse previous global if present, otherwise 2000.
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
        best_seq = init_global.copy()
        best_score = eval_score(best_seq, math.sqrt(2.0 * n))
    else:
        n = 2000
        best_seq = None
        best_score = np.inf

    target_sum = math.sqrt(2.0 * n)                       # required ℓ¹‑norm

    # ------------------------------------------------------------------
    # Phase 1 – sweep a wide variety of analytic families
    # ------------------------------------------------------------------
    # uniform baseline
    uniform = np.full(n, target_sum / n)
    best_seq, best_score = _try_candidate(uniform, "uniform",
                                          best_seq, best_score, target_sum)

    # ---- V‑shaped families (1/(1+β·dist)^p) -------------------------
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    betas = np.logspace(-3, 1.0, 30)                     # 0.001 … 10
    for p in np.linspace(0.2, 4.0, 13):                 # more exponents
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            best_seq, best_score = _try_candidate(cand, f"Vshape p={p:.2f} β={beta:.4f}",
                                                  best_seq, best_score, target_sum)

    # ---- Exponential decays ----------------------------------------
    for alpha in np.logspace(-4, 0.5, 20):               # 1e‑4 … ~3.2
        cand = np.exp(-alpha * np.arange(n))
        best_seq, best_score = _try_candidate(cand, f"exp decay α={alpha:.4f}",
                                              best_seq, best_score, target_sum)
        # symmetric exponential about centre
        cand = np.exp(-alpha * np.abs(np.arange(n) - (n - 1) / 2))
        best_seq, best_score = _try_candidate(cand, f"exp sym α={alpha:.4f}",
                                              best_seq, best_score, target_sum)

    # ---- Power‑law decreasing ---------------------------------------
    for p in np.linspace(0.2, 2.5, 12):
        cand = 1.0 / np.power(np.arange(1, n + 1, dtype=np.float64), p)
        best_seq, best_score = _try_candidate(cand, f"power p={p:.2f}",
                                              best_seq, best_score, target_sum)
        # symmetric power‑law (mirrored)
        cand = np.concatenate([cand[::-1], cand[1:]])[:n]   # ensure correct length
        best_seq, best_score = _try_candidate(cand, f"power sym p={p:.2f}",
                                              best_seq, best_score, target_sum)

    # ---- Two‑level piecewise constant (outer heavy, inner light) ---
    outer_fracs = np.linspace(0.01, 0.25, 15)            # proportion of positions used for the outer blocks
    outer_masses = np.linspace(0.1, 0.9, 17)             # fraction of total mass placed in the outer blocks
    for frac in outer_fracs:
        outer_sz = max(1, int(round(frac * n)))
        inner_sz = n - 2 * outer_sz
        if inner_sz <= 0:
            continue
        for mass in outer_masses:
            outer_val = mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - mass) * target_sum / inner_sz
            cand = np.full(n, inner_val, dtype=np.float64)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            best_seq, best_score = _try_candidate(cand, f"piecewise outer={outer_sz} mass={mass:.2f}",
                                                  best_seq, best_score, target_sum)

    # ---- Random Dirichlet / Gamma draws -----------------------------
    alphas = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    for alpha in alphas:
        raw = np.random.gamma(alpha, size=n)
        cand = raw / raw.sum() * target_sum
        best_seq, best_score = _try_candidate(cand, f"gamma α={alpha}",
                                              best_seq, best_score, target_sum)
        # also try the descending sort of the same draw
        cand_desc = np.sort(cand)[::-1]
        best_seq, best_score = _try_candidate(cand_desc, f"gamma sorted α={alpha}",
                                              best_seq, best_score, target_sum)

    # ---- Include the previous global best if available -------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        best_seq, best_score = _try_candidate(prev, "prev_best",
                                              best_seq, best_score, target_sum)

    # ---- A monotone decreasing rearrangement of the current best ---
    if best_seq is not None:
        desc = np.sort(best_seq)[::-1]
        best_seq, best_score = _try_candidate(desc, "sorted_desc",
                                              best_seq, best_score, target_sum)

    # ------------------------------------------------------------------
    # Phase 2 – LP “best‑response’’ iterations (if SciPy is available)
    # ------------------------------------------------------------------
    if _opt is not None:
        # we keep a working copy that we will iteratively improve
        seq_lp = best_seq.copy() if best_seq is not None else uniform.copy()
        while True:
            remaining = deadline - time.time()
            if remaining < 30.0:           # reserve time for the final hill‑climb
                break

            # current peak
            cur_M = linear_convolution(seq_lp).max()
            # solve LP: maximise Σ b  subject to (seq_lp * b) ≤ cur_M
            b_opt = _lp_max_sum_under_bound(seq_lp, cur_M)

            if b_opt is None or b_opt.sum() < 1e-9:
                # LP could not find a useful direction – abort the LP phase
                break

            # scale to the required ℓ¹‑norm and mix
            scale = target_sum / b_opt.sum()
            b_scaled = b_opt * scale

            # convex mixing (t controls step size)
            t = 0.3
            seq_new = (1.0 - t) * seq_lp + t * b_scaled
            seq_new = simplex_projection(seq_new, target_sum)

            new_score = eval_score(seq_new, target_sum)
            if new_score < best_score - 1e-12:
                best_score = new_score
                best_seq = seq_new.copy()
                print(f"[LP] improved global best = {best_score:.6f}")

            seq_lp = seq_new

    # ------------------------------------------------------------------
    # Phase 3 – guided hill‑climbing / simulated‑annealing refinement
    # ------------------------------------------------------------------
    if best_seq is None:
        best_seq = uniform.copy()

    seq = best_seq.copy()
    cur_best = best_score
    eps = 0.001 * target_sum / n                 # base transfer amount
    # temperature schedule parameters
    T0 = 0.02 * cur_best                         # initial “temperature”
    while time.time() < deadline:
        conv = linear_convolution(seq)
        M = conv.max()

        # compute sub‑gradient of the max‑convolution
        grad = max_convolution_subgradient(seq, conv, eps=1e-12)

        # indices to transfer mass from / to
        i_from = int(np.argmax(grad))
        i_to = int(np.argmin(grad))

        if seq[i_from] < eps:
            # not enough mass to move – pick a random donor with positive mass
            positive = np.where(seq > eps)[0]
            if len(positive) == 0:
                break
            i_from = int(np.random.choice(positive))

        delta = min(eps, seq[i_from])
        cand = seq.copy()
        cand[i_from] -= delta
        cand[i_to] += delta

        new_M = linear_convolution(cand).max()
        accept = False
        if new_M < M - 1e-12:
            accept = True
        else:
            # simulated‑annealing acceptance
            elapsed = time.time() - start_time
            frac = max(0.0, (deadline - time.time()) / (deadline - start_time))
            T = T0 * frac
            prob = math.exp(-(new_M - M) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            seq = cand
            if new_M < cur_best - 1e-12:
                cur_best = new_M
                best_seq = seq.copy()
                best_score = cur_best
                print(f"[HC] new best = {best_score:.6f}")

    # ------------------------------------------------------------------
    # Final safety projection and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    print(f"Search finished – best score = {best_score:.6f} – length = {len(best_seq)}")
    return best_seq.tolist()