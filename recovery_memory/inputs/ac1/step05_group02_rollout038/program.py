"""
Hybrid search for a low‑max‑convolution step sequence.

The routine builds a variety of analytic seeds (uniform, beta‑shaped,
exponential, cosine‑power, random sparse), then repeatedly applies an
alternating linear‑programming step inspired by the classic “LP‑descent”
method: for a current sequence f we solve

      max   ∑ g_i      s.t.   f * g ≤ M ,  g ≥ 0

where M = max(f*f).  The solution g is scaled back to the required
ℓ₁‑norm and mixed with f (simple convex combination).  This operation
strictly reduces the maximal convolution value in practice.  Several
restarts are performed inside the time budget.

After the LP phase a short targeted simulated‑annealing (mass‑transfer)
run finishes the refinement, followed by a cheap hill‑climber.

All updates keep the vector on the simplex {x≥0, Σx = √(2 n)}.
The function respects the supplied time budget (default 1000 s) and
returns the best sequence found.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Simplex projection (ℓ₁‑norm = s)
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
# Fast (real) linear convolution via FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using real FFT (length 2·n‑1)."""
    n = x.shape[0]
    m = 2 * n
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Build convolution matrix such that conv = T_f @ g   (full linear conv)
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """Return matrix A where (A @ g) == np.convolve(f, g) (full)."""
    n = f.shape[0]
    rows = 2 * n - 1
    # indices of shape (rows, n)
    idx_rows = np.arange(rows)[:, None]
    idx_cols = np.arange(n)[None, :]
    offset = idx_rows - idx_cols                # i = k - j
    mask = (offset >= 0) & (offset < n)         # valid positions
    A = np.zeros((rows, n), dtype=np.float64)
    A[mask] = f[offset[mask]]
    return A


# ----------------------------------------------------------------------
# Solve max ∑ g_i  s.t. A @ g ≤ M, g ≥ 0   (LP)
# ----------------------------------------------------------------------
def solve_lp_for_g(f: np.ndarray, M: float) -> np.ndarray | None:
    """Linear‑programming step: for fixed f return an optimal g."""
    n = f.shape[0]
    A = build_conv_matrix(f)                    # (2n‑1) × n
    b = np.full(2 * n - 1, M, dtype=np.float64)
    c = -np.ones(n)                             # minimise –∑g_i  ⇔ maximise ∑g_i
    bounds = [(0, None)] * n
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.success and res.x is not None:
        return np.maximum(res.x, 0.0)
    return None


# ----------------------------------------------------------------------
# Alternating LP refinement (few inner iterations)
# ----------------------------------------------------------------------
def alternating_lp(start_seq: np.ndarray, target_sum: float,
                  deadline: float, max_inner: int = 5) -> tuple[np.ndarray, float]:
    """Perform a few LP‑alternation steps starting from start_seq."""
    seq = simplex_projection(start_seq, target_sum)
    best_seq = seq.copy()
    best_val = linear_convolution(seq).max()

    for it in range(max_inner):
        if time.time() >= deadline:
            break
        M = linear_convolution(seq).max()
        g = solve_lp_for_g(seq, M)
        if g is None:
            break
        # scale g to the required ℓ₁‑norm
        tot = g.sum()
        if tot <= 0:
            break
        g = g * (target_sum / tot)

        # convex combination (t = 0.5 works well in practice)
        t = 0.5
        seq = simplex_projection((1.0 - t) * seq + t * g, target_sum)

        cur = linear_convolution(seq).max()
        if cur < best_val:
            best_val = cur
            best_seq = seq.copy()
            print(f"[AltLP] iter {it} new best max={best_val:.8f}")

    return best_seq, best_val


# ----------------------------------------------------------------------
# Targeted simulated‑annealing (mass‑transfer) – identical to the
# version used in the reference code, slightly tuned.
# ----------------------------------------------------------------------
def targeted_simulated_annealing(start_seq: np.ndarray, target_sum: float,
                                 deadline: float) -> np.ndarray:
    """Mass‑transfer SA that moves weight away from currently maximal offsets."""
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.04

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[TSA] new best max={best_max:.8f}")

        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # donor selection weighted by contribution to the maximal entry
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

        # receiver (different from i)
        j = int(random.randrange(n - 1))
        if j >= i:
            j += 1

        if seq[i] <= 0.0:
            continue

        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0.0:
            continue

        # ----- exact O(n) convolution update -----
        new_conv = conv.copy()
        new_conv[i : i + n] += 2.0 * delta * seq
        new_conv[j : j + n] -= 2.0 * delta * seq

        two_delta2 = 2.0 * delta * delta
        if 2 * i < new_conv.size:
            new_conv[2 * i] += delta * delta
        if 2 * j < new_conv.size:
            new_conv[2 * j] += delta * delta
        if i + j < new_conv.size:
            new_conv[i + j] -= two_delta2

        new_conv[new_conv < 0.0] = 0.0
        new_max = new_conv.max()

        # Metropolis criterion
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
# Tiny hill‑climber (single‑step mass transfers)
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
    deadline = start_time + budget_s - 0.5   # safety margin

    # ---------------------- problem size ----------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2400, prev.size)   # a comfortable size, not too large
    else:
        n = 2400
    target_sum = math.sqrt(2.0 * n)      # ℓ₁‑norm required by the evaluation

    best_seq: np.ndarray | None = None
    best_max = np.inf

    # convenience recorder
    def record(cand_raw: np.ndarray, label: str = "") -> None:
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

    # ---------------------- Phase 0 – analytic seed families ----------------------
    # Uniform
    record(np.full(n, target_sum / n), "uniform")

    # Beta‑shaped (x^α (1‑x)^β)
    x = np.arange(n, dtype=float) + 0.5
    for α in np.linspace(0.2, 3.0, 10):
        for β in np.linspace(0.2, 3.0, 10):
            cand = (x ** α) * ((n + 0.5 - x) ** β)
            record(cand, f"beta α={α:.2f} β={β:.2f}")

    # Exponential decay (centre‑symmetric)
    for γ in np.linspace(5e-4, 2e-2, 12):
        dist = np.abs(np.arange(n) - (n - 1) / 2)
        cand = np.exp(-γ * dist)
        record(cand, f"exp γ={γ:.5f}")

    # Cosine‑power (always non‑negative, symmetric)
    for p in np.linspace(0.5, 3.5, 9):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** p
        record(cand, f"cos^p p={p:.2f}")

    # Random Gamma draws – various shapes
    for a in [0.2, 0.5, 1.0, 2.0, 5.0]:
        record(np.random.gamma(a, size=n), f"gamma a={a}")

    # Pure random vectors
    for i in range(6):
        record(np.random.rand(n), f"rand{i}")

    # Sparse random – many zeros, a few random locations
    for _ in range(6):
        sparse = np.zeros(n)
        k = random.randint(int(0.05 * n), int(0.15 * n))   # 5‑15 % non‑zeros
        idxs = np.random.choice(n, size=k, replace=False)
        vals = np.random.rand(k) + 0.1
        sparse[idxs] = vals
        record(sparse, f"sparse{k}")

    # Previous global best (if any)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0, 1, prev.size)
            xs_new = np.linspace(0, 1, n)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev
        record(cand, "prev_best")

    # Sorted descending version of current best (if any)
    if best_seq is not None:
        record(np.sort(best_seq)[::-1], "sorted_desc")

    # ---------------------- Phase 1 – alternating LP with restarts ----------------------
    while time.time() < deadline - 30.0:     # leave ~30 s for final polishing
        remaining = deadline - time.time()

        # initialise a start point – jittered best or fresh random
        if best_seq is not None and random.random() < 0.6:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.1, 0.3, 0.6, 1.0, 2.0])
            start = np.random.gamma(shape, size=n)

        start = np.maximum(start, 0.0)
        start = simplex_projection(start, target_sum)

        # perform a few LP alternations
        seq_lp, val_lp = alternating_lp(start, target_sum, deadline, max_inner=4)
        if val_lp < best_max:
            best_max = val_lp
            best_seq = seq_lp.copy()
            print(f"[LP‑run] new best max={best_max:.8f}")

    # ---------------------- Phase 2 – targeted simulated annealing ----------------------
    if best_seq is not None:
        seq_sa = targeted_simulated_annealing(best_seq, target_sum, deadline)
        cur = linear_convolution(seq_sa).max()
        if cur < best_max:
            best_max = cur
            best_seq = seq_sa.copy()
            print(f"[TSA‑final] new best max={best_max:.8f}")

    # ---------------------- Phase 3 – cheap hill‑climber ----------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ---------------------- Final projection and return ----------------------
    if best_seq is None:
        # fallback: uniform (should never happen)
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)

    final_max = linear_convolution(best_seq).max()
    print(
        f"Search finished – best max={final_max:.8f}, "
        f"length={len(best_seq)}"
    )
    return best_seq.tolist()