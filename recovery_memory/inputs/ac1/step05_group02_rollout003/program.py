"""
Hybrid optimizer with enhanced analytic families and a linear‑programming
refinement step.

The algorithm proceeds in several phases:

1. **Analytic candidates** – a large collection of parameterised
   shapes (Beta, power‑cosine, Gaussian, arcsine, inverse‑sqrt, etc.) is
   generated, normalised to the required L¹‑norm and evaluated.  The best
   among them seeds the later phases.

2. **Projected gradient + sub‑gradient descent** – multi‑start optimisation
   on a smooth log‑sum‑exp surrogate of the max‑convolution, followed by
   sub‑gradient steps on the exact max.  Each run keeps the best point.

3. **Linear‑programming refinement** – given the current sequence `f`,
   we solve a linear programme that maximises the total mass of a new
   sequence `b` under the constraint that the convolution `f*b` does not
   exceed the current maximal value `M`.  Scaling `b` back to the required
   L¹‑norm and mixing it with `f` strictly reduces the objective unless a
   stationary point is reached.

4. **Targeted simulated annealing** – a fast O(n) mass‑transfer SA that
   preferentially moves mass away from the indices that contribute most
   to the current peak.

5. **Hill‑climbing final polish** – tiny deterministic transfers.

All steps respect the time budget (default 1000 s).  The returned list
conforms to the required format for `evaluate_sequence`.
"""

import math
import random
import time
from typing import List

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
# Fast linear convolution (full, length 2n‑1) via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full convolution of x with itself using real FFT."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient for the log‑sum‑exp approximation of max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) )."""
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
# Projected gradient descent on smooth surrogate
# ----------------------------------------------------------------------
def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 40000,
    beta_start: float = 2.0,
    beta_end: float = 4000.0,
    alpha0: float = 0.6,
    mu: float = 0.98,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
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

        # schedule beta
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        # project gradient onto tangent of simplex
        direction = -grad
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        # occasional jitter to escape flat regions
        if it % 800 == 0:
            eps = 0.0008 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient refinement on exact max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 6000,
    alpha0: float = 0.3,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        max_c = conv.max()

        # uniform weighting over all maximal indices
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
        seq = seq_new

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Linear‑programming refinement step
# ----------------------------------------------------------------------
def lp_refine(
    cur_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    mix_ratio: float = 0.22,
):
    """
    Solve  max Σ b_j   s.t.   (cur_seq * b)_k ≤ M  ∀k,  b ≥ 0
    then mix the solution back into cur_seq.
    """
    n = cur_seq.shape[0]
    conv = linear_convolution(cur_seq)
    M = conv.max()
    rows = 2 * n - 1

    # Build the constraint matrix A_ub where A_ub[k, j] = cur_seq[k-j] if 0≤k-j<n else 0
    A = np.zeros((rows, n), dtype=np.float64)
    for j in range(n):
        A[j : j + n, j] = cur_seq

    c = -np.ones(n)                         # maximize sum(b)  <=> minimize -sum(b)
    b_ub = np.full(rows, M, dtype=np.float64)
    bounds = [(0, None) for _ in range(n)]

    # Solve with HiGHS (fast interior‑point)
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        # LP failed; return original sequence unchanged
        return cur_seq

    b = res.x
    if b.sum() == 0.0:
        return cur_seq

    # Scale to required L1 norm
    g = b * (target_sum / b.sum())
    # Mix a fraction of g into cur_seq
    new_seq = (1.0 - mix_ratio) * cur_seq + mix_ratio * g
    # Project back onto simplex
    new_seq = simplex_projection(new_seq, target_sum)
    return new_seq


# ----------------------------------------------------------------------
# Targeted simulated annealing (mass‑transfer, O(n) updates)
# ----------------------------------------------------------------------
def targeted_simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.025

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[TSA] new best max={best_max:.8f}")

        # pick a maximal convolution index
        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # donor selection weighted by contribution to this max entry
        start_i = max(0, k - (n - 1))
        end_i = min(n - 1, k)
        idx_range = np.arange(start_i, end_i + 1, dtype=int)
        contrib = seq[idx_range] * seq[k - idx_range]
        total_c = contrib.sum()
        if total_c > 0:
            probs = contrib / total_c
            i = int(np.random.choice(idx_range, p=probs))
        else:
            i = int(random.randrange(n))

        # pick a receiver different from i
        j = int(random.randrange(n - 1))
        if j >= i:
            j += 1

        if seq[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0:
            continue

        # ----- exact O(n) convolution update -----
        new_conv = conv.copy()
        new_conv[i : i + n] += 2.0 * delta * seq
        new_conv[j : j + n] -= 2.0 * delta * seq

        # quadratic terms
        two_delta2 = 2.0 * delta * delta
        if 2 * i < new_conv.size:
            new_conv[2 * i] += delta * delta
        if 2 * j < new_conv.size:
            new_conv[2 * j] += delta * delta
        if i + j < new_conv.size:
            new_conv[i + j] -= two_delta2

        new_conv[new_conv < 0] = 0.0
        new_max = new_conv.max()

        # Metropolis acceptance
        accept = False
        if new_max < cur_max:
            accept = True
        else:
            prob = math.exp(-(new_max - cur_max) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            seq[i] -= delta
            seq[j] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Cheap hill climber (tiny deterministic transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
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
# Analytic families generator – yields a list of candidate vectors
# ----------------------------------------------------------------------
def generate_analytic_candidates(n: int, target_sum: float) -> List[np.ndarray]:
    candidates = []

    # Helper to normalise and store
    def push(arr: np.ndarray, label: str):
        total = arr.sum()
        if total <= 0:
            return
        cand = arr * (target_sum / total)
        candidates.append((cand, label))

    x = np.arange(n, dtype=float) + 0.5
    # 1. Beta‑type (product of powers) – explore very shallow exponents
    for a in np.concatenate((np.logspace(-2, -0.2, 8), np.linspace(0.2, 3.0, 6))):
        for b in np.concatenate((np.logspace(-2, -0.2, 8), np.linspace(0.2, 3.0, 6))):
            arr = (x ** a) * ((n + 0.5 - x) ** b)
            push(arr, f"beta a={a:.3f} b={b:.3f}")

    # 2. Inverse‑sqrt (U‑shaped, large at edges)
    eps = 1e-6
    arr = 1.0 / np.sqrt((x / n) * (1 - x / n) + eps)
    push(arr, "inv_sqrt")

    # 3. Gaussian‑type (quadratic exponent)
    center = (n - 1) / 2.0
    for sigma in np.linspace(0.15, 0.45, 6):
        arr = np.exp(-0.5 * ((x - center) / (sigma * n)) ** 2)
        push(arr, f"gauss sigma={sigma:.3f}")

    # 4. Cosine power (already used, but extend range)
    for p in np.linspace(0.3, 5.0, 12):
        arr = (np.cos(np.pi * (x) / n) + 1) ** p
        push(arr, f"cos^p p={p:.2f}")

    # 5. Polynomial U‑shape: (x*(n+1-x))^q with negative q to accentuate ends
    for q in np.linspace(-2.0, -0.2, 9):
        arr = (x * (n + 1 - x)) ** q
        push(arr, f"poly q={q:.2f}")

    # 6. Linear tent (peak in the middle, but we will later invert via mixing)
    tent = np.minimum(x, n + 1 - x)
    push(tent, "tent")

    # 7. Random Gamma draws (various shapes)
    for shape in [0.1, 0.3, 0.7, 1.5, 3.0]:
        push(np.random.gamma(shape, size=n), f"gamma shape={shape}")

    # 8. Pure random uniform vectors
    for i in range(5):
        push(np.random.rand(n), f"rand{i}")

    # 9. Interpolated previous best (if available)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0, 1, prev.size)
            xs_new = np.linspace(0, 1, n)
            arr = np.interp(xs_new, xs_old, prev)
        else:
            arr = prev.copy()
        push(arr, "prev_best")

    # Return only the arrays (labels are kept for debugging prints)
    return [(cand, label) for cand, label in candidates]


# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # safety margin

    # ------------------------------------------------------------------
    # Problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, prev.size)   # ensure a comfortable size
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)      # required L¹‑norm

    best_seq = None
    best_max = np.inf

    # Helper to try a candidate and update the global best
    def try_candidate(cand_raw: np.ndarray, label: str = ""):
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
    # Phase 0 – wide sweep of analytic families
    # ------------------------------------------------------------------
    analytic_cands = generate_analytic_candidates(n, target_sum)
    for cand, label in analytic_cands:
        try_candidate(cand, label)

    # ------------------------------------------------------------------
    # Phase 1 – multi‑start projected gradient descent + sub‑gradient
    # ------------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 40.0:   # preserve time for later phases
            break

        # Choose a random start: either perturbed current best or fresh gamma draw
        if best_seq is not None and random.random() < 0.45:
            start = best_seq + 0.04 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.05, 0.15, 0.4, 0.9, 2.0])
            start = np.random.gamma(shape, size=n)

        slice_deadline = time.time() + min(38.0, remaining - 5.0)

        seq_gd, max_gd = gradient_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=50000,
            beta_start=2.0,
            beta_end=5000.0,
            alpha0=0.55,
            mu=0.97,
        )
        if max_gd < best_max:
            best_max = max_gd
            best_seq = seq_gd.copy()
            print(f"[GD] new best max={best_max:.8f}")

        # Sub‑gradient refinement
        seq_sub, max_sub = subgradient_refine(
            seq_gd,
            target_sum,
            slice_deadline,
            max_iters=10000,
            alpha0=0.35,
        )
        if max_sub < best_max:
            best_max = max_sub
            best_seq = seq_sub.copy()
            print(f"[SubG] new best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 2 – linear‑programming refinement (repeated)
    # ------------------------------------------------------------------
    if best_seq is not None:
        lp_iters = 0
        while time.time() < deadline - 5.0 and lp_iters < 12:
            candidate = lp_refine(best_seq, target_sum, deadline, mix_ratio=0.22)
            cur_max = linear_convolution(candidate).max()
            if cur_max + 1e-12 < best_max:
                best_max = cur_max
                best_seq = candidate.copy()
                print(f"[LP{lp_iters+1}] new best max={best_max:.8f}")
            else:
                # no improvement – stop early
                break
            lp_iters += 1

    # ------------------------------------------------------------------
    # Phase 3 – targeted simulated annealing
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_sa = targeted_simulated_annealing(best_seq, target_sum, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_max:
            best_max = max_sa
            best_seq = seq_sa.copy()
            print(f"[TSA] final best max={best_max:.8f}")

    # ------------------------------------------------------------------
    # Phase 4 – cheap hill‑climbing refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Finalisation
    # ------------------------------------------------------------------
    if best_seq is None:
        # fallback to uniform (should never happen)
        best_seq = np.full(n, target_sum / n, dtype=float)

    best_seq = simplex_projection(best_seq, target_sum)

    final_max = linear_convolution(best_seq).max()
    print(
        f"Search finished – best max={final_max:.8f}, length={len(best_seq)}"
    )
    return best_seq.tolist()