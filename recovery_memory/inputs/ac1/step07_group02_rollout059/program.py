"""
Hybrid search for a low‑peak step‑height sequence.

The routine mixes several ideas:
  •  Analytic families (exponential, power‑law, cosine etc.) for quick baselines.
  •  Projected gradient descent on a log‑sum‑exp surrogate of the max‑convolution,
     followed by exact sub‑gradient refinement.
  •  A linear‑programming polishing step that maximises the ℓ¹‑norm of a partner
     sequence while respecting the current max‑convolution bound; the partner
     is mixed back into the current sequence (the “LP‑refine” phase).
  •  Simulated‑annealing + deterministic hill‑climbing as final polish.

All updates keep the vector on the simplex Σa = √(2 n) (so the evaluation
function reduces to max(conv(a))).  The code respects a global time budget
(default 1000 s) and returns the best sequence found.
"""

import math
import random
import time
from typing import List

import numpy as np
import scipy.optimize
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Simplex projection {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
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
# Linear convolution via FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Return the full linear convolution of x with itself (FFT implementation)."""
    n = x.shape[0]
    m = 2 * n            # zero‑pad enough to avoid circular wrap‑around
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient for a log‑sum‑exp approximation of max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """Gradient of the log‑sum‑exp surrogate of max(conv)."""
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    w_raw = np.exp(beta * (conv - max_c))
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.zeros_like(w_raw)
        w[conv.argmax()] = 1.0
    else:
        w = w_raw / w_sum
    rev = a[::-1]
    tmp = np.convolve(rev, w, mode="full")
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected gradient descent on the log‑sum‑exp surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 80000,
    beta_start: float = 2.0,
    beta_end: float = 8000.0,
    alpha0: float = 0.6,
    mu: float = 0.99,
) -> tuple[np.ndarray, float]:
    """Smooth gradient descent with momentum on the surrogate objective."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    # enforce a tiny positive floor – helps later LP step
    seq = np.maximum(seq, 1e-12)

    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq_new = np.maximum(seq_new, 1e-12)      # keep positivity for LP
        seq = seq_new
    return best_seq, best_max


# ----------------------------------------------------------------------
# Exact sub‑gradient descent on max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 15000,
    alpha0: float = 0.4,
) -> tuple[np.ndarray, float]:
    """Exact sub‑gradient descent on max(conv)."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    seq = np.maximum(seq, 1e-12)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()

        mask = (conv >= max_c - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = seq[::-1]
        tmp = np.convolve(rev, w, mode="full")
        grad = 2.0 * tmp[n - 1 : n - 1 + n]

        direction = -grad
        direction -= direction.mean()
        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * direction
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq_new = np.maximum(seq_new, 1e-12)

        seq = seq_new
        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
    return best_seq, best_max


# ----------------------------------------------------------------------
# Simple deterministic hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Deterministic hill‑climber with a fixed small transfer size."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Simulated‑annealing hill‑climber (allows occasional uphill moves)
# ----------------------------------------------------------------------
def annealing_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Annealing‑based hill‑climber that can accept worsening moves."""
    n = seq.shape[0]
    cur_seq = seq.copy()
    cur_max = linear_convolution(cur_seq).max()
    best_seq = cur_seq.copy()
    best_max = cur_max

    start = time.time()
    total = deadline - start
    while time.time() < deadline:
        elapsed = time.time() - start
        T = max(1e-7, 0.02 * (1.0 - elapsed / total))

        i, j = np.random.randint(0, n, size=2)
        if i == j:
            continue
        eps = target_sum / n * (0.003 + 0.017 * random.random())
        if cur_seq[i] < eps:
            continue

        cand = cur_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cand = np.maximum(cand, 0.0)
        cand = simplex_projection(cand, target_sum)

        val = linear_convolution(cand).max()
        delta = val - cur_max
        if delta < 0 or random.random() < math.exp(-delta / T):
            cur_seq = cand
            cur_max = val
            if cur_max < best_max:
                best_max = cur_max
                best_seq = cand.copy()
                print(f"[Anneal] new best max={best_max:.8f}")
    return best_seq


# ----------------------------------------------------------------------
# Analytic families – quick baselines
# ----------------------------------------------------------------------
def generate_analytic_candidates(n: int) -> List[np.ndarray]:
    """Return a list of candidate arrays produced by several analytic families."""
    candidates = []

    # 1. Uniform
    candidates.append(np.full(n, 1.0))

    # 2. Beta‑shaped (x**α (L‑x)**β)
    x = np.arange(n, dtype=float) + 0.5
    L = n + 0.5
    for α in np.linspace(0.2, 3.0, 7):
        for β in np.linspace(0.2, 3.0, 7):
            cand = (x ** α) * ((L - x) ** β)
            candidates.append(cand)

    # 3. Symmetric cosine‑power
    for p in np.linspace(0.5, 3.0, 8):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** p
        candidates.append(cand)

    # 4. Exponential decay
    for γ in np.linspace(5e-4, 2e-2, 12):
        cand = np.exp(-γ * np.arange(n))
        candidates.append(cand)

    # 5. Power‑law decay
    for α in np.linspace(0.2, 3.0, 9):
        cand = 1.0 / (np.arange(n) + 1) ** α
        candidates.append(cand)

    # 6. Linear decreasing with a cutoff
    for frac in np.linspace(0.3, 0.9, 7):
        cut = int(frac * n)
        lin = np.concatenate([np.linspace(1.0, 0.0, cut), np.zeros(n - cut)])
        candidates.append(lin)

    # 7. Random smooth shapes (Gaussian smoothing)
    sigma_vals = [2, 4, 8]
    for sigma in sigma_vals:
        raw = np.random.rand(n)
        xl = np.arange(-3 * sigma, 3 * sigma + 1)
        kern = np.exp(-0.5 * (xl / sigma) ** 2)
        kern /= kern.sum()
        smooth = np.convolve(raw, kern, mode="same")
        candidates.append(np.maximum(smooth, 0.0))

    # 8. Mixture of exponential and uniform
    for γ in [0.001, 0.005, 0.01]:
        exp_vec = np.exp(-γ * np.arange(n))
        for w in [0.3, 0.5, 0.7]:
            cand = w * exp_vec + (1 - w) * np.ones(n)
            candidates.append(cand)

    return candidates


# ----------------------------------------------------------------------
# LP‑based polishing step (theoretical “g‑update”)
# ----------------------------------------------------------------------
def lp_refine(
    f: np.ndarray,
    target_sum: float,
    deadline: float,
    max_lp_iters: int = 8,
    step_size: float = 0.3,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """
    LP polishing:
      given f with current bound M = max(conv(f,f)),
      maximise Σg subject to conv(f,g) ≤ M, g ≥ 0.
      The resulting g is scaled to the target ℓ¹‑norm and mixed back.
    """
    n = f.shape[0]

    # Pre‑compute the index pattern for the convolution matrix (independent of f)
    i = np.arange(n, dtype=np.int32)
    row_idx = (i[:, None] + i[None, :]).ravel()
    col_idx = np.tile(i, n)

    best_f = f.copy()
    best_val = linear_convolution(f).max()
    t = step_size

    for it in range(max_lp_iters):
        if time.time() >= deadline:
            break

        M = linear_convolution(f).max()

        # Build the (2n‑1)×n matrix A such that A @ g = conv(f,g)
        data = np.tile(f, n)  # repeats f for every column
        A = sp.csr_matrix((data, (row_idx, col_idx)), shape=(2 * n - 1, n))

        # Linear program: maximise Σg  <=> minimise -Σg
        c = -np.ones(n)
        b_ub = np.full(2 * n - 1, M)
        bounds = [(0, None) for _ in range(n)]

        res = scipy.optimize.linprog(
            c, A_ub=A, b_ub=b_ub, bounds=bounds, method="highs", options={"presolve": True}
        )
        if not res.success:
            print(f"[LP] iteration {it+1} failed: {res.message}")
            break

        g = res.x
        if g.sum() == 0:
            break

        # Scale g back to the required ℓ¹‑norm
        scale = target_sum / g.sum()
        g = g * scale

        # Mix a bit of g into f
        f = (1.0 - t) * f + t * g

        # Keep entries strictly positive (helps the next LP)
        f = np.maximum(f, eps)
        f = simplex_projection(f, target_sum)

        cur_val = linear_convolution(f).max()
        if cur_val < best_val:
            best_val = cur_val
            best_f = f.copy()
            print(f"[LP] iter {it+1} new best max={best_val:.8f}")

        # shrink step size for stability
        t = max(0.01, t * 0.8)

    return best_f, best_val


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises the provided
    ``evaluate_sequence`` function.  The routine runs for at most ``budget_s``
    seconds and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # tiny safety margin

    # ------------------------------------------------------------------
    # Problem size – a moderate length keeps the LP tractable
    # ------------------------------------------------------------------
    n = 2000
    target_sum = math.sqrt(2.0 * n)          # we enforce Σa = √(2 n)

    best_seq = None
    best_max = np.inf

    # ------------------------------------------------------------------
    # Helper to test a raw candidate (renormalise → evaluate)
    # ------------------------------------------------------------------
    def try_candidate(cand_raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_max
        total = cand_raw.sum()
        if total <= 0:
            return
        cand = cand_raw * (target_sum / total)
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 0 – analytic families (quick baselines)
    # ------------------------------------------------------------------
    for cand in generate_analytic_candidates(n):
        try_candidate(cand, "analytic")
        if time.time() >= deadline:
            break

    # ------------------------------------------------------------------
    # Phase 1 – gradient descent + sub‑gradient refinement (multiple restarts)
    # ------------------------------------------------------------------
    while time.time() < deadline - 30.0:
        # pick a start point: either jitter the best or random gamma draw
        if best_seq is not None and random.random() < 0.5:
            start_vec = best_seq + 0.05 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.2, 0.6, 1.0, 2.0, 4.0])
            start_vec = np.random.gamma(shape, size=n)

        slice_dead = time.time() + min(70.0, deadline - time.time() - 15.0)

        # ---- smooth projected gradient descent on the surrogate ----
        seq_gd, max_gd = gradient_descent(
            start_vec,
            target_sum,
            slice_dead,
            max_iters=150000,
            beta_start=2.0,
            beta_end=20000.0,
            alpha0=0.7,
            mu=0.99,
        )
        try_candidate(seq_gd, "GD")

        # ---- exact sub‑gradient refinement ----
        seq_sub, max_sub = subgradient_refine(
            seq_gd, target_sum, slice_dead, max_iters=25000, alpha0=0.3
        )
        try_candidate(seq_sub, "SubG")

        # ---- cheap deterministic hill‑climb on the refined vector ----
        hc_dead = time.time() + 5.0
        seq_hc = hill_climb(seq_sub, target_sum, hc_dead)
        try_candidate(seq_hc, "HC")
        if time.time() >= deadline:
            break

    # ------------------------------------------------------------------
    # Phase 2 – LP polishing (theoretical g‑update)
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 15.0:
        lp_dead = deadline - 12.0
        seq_lp, max_lp = lp_refine(best_seq, target_sum, lp_dead, max_lp_iters=10, step_size=0.3)
        try_candidate(seq_lp, "LP")

    # ------------------------------------------------------------------
    # Phase 3 – simulated annealing for global polishing
    # ------------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 5.0:
        anneal_dead = deadline - 5.0
        seq_anneal = annealing_climb(best_seq, target_sum, anneal_dead)
        try_candidate(seq_anneal, "Anneal")

    # ------------------------------------------------------------------
    # Phase 4 – final deterministic hill‑climber (tiny transfers)
    # ------------------------------------------------------------------
    if best_seq is not None:
        final_dead = deadline
        seq_final = hill_climb(best_seq, target_sum, final_dead)
        try_candidate(seq_final, "FinalHC")

    # ------------------------------------------------------------------
    # Final projection & return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max={final_max:.8f}, length={len(best_seq)}")

    # expose the sequence under the standard global name for possible reuse
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()