"""
Propose a step‑function sequence with a smaller max self‑convolution.
Algorithm
---------
* Initialise a feasible non‑negative sequence with ℓ¹‑norm √(2·n).
* Repeatedly perform a *linear‑programming descent step*:
    - Let M = max(f * f).  Build the full convolution matrix A
      (A@x = f * x) and solve
          maximise   Σ x_i
          s.t.       A @ x ≤ M·1,   x ≥ 0 .
    - Scale the solution to the required ℓ¹‑norm and take a convex
      combination f ← (1‑t)·f + t·x (t≈0.2).  Project back onto the simplex.
    - If the new max convolution improved the best value, keep it.
* After the LP phase, run a short simulated‑annealing + hill‑climbing
  perturbation (same O(n) update as the reference code) to polish the
  solution.
* Return the best sequence found (as a list of floats).

The LP step is the novelty compared with the earlier L‑BFGS‑only
routine; it directly enforces the current maximal convolution bound and
pushes the mass distribution in a feasible direction, typically
lowering the maximal entry further.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog


# ----------------------------------------------------------------------
# Convolution utilities (full linear convolution via real FFT)
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x * x using FFT (length 2·len(x)‑1)."""
    n = x.shape[0]
    m = 1 << ((2 * n - 1).bit_length())   # next power of two
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Simplex projection (ℓ¹‑norm = s, non‑negative)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if np.any(cond):
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Build the convolution matrix A such that A @ g = f * g (full)
# ----------------------------------------------------------------------
def build_conv_matrix(f: np.ndarray) -> np.ndarray:
    """Return dense matrix A (shape (2n‑1, n)) with (A @ g) == f * g."""
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=np.float64)
    # column j contributes f shifted by j positions
    for j in range(n):
        A[j:j + n, j] = f
    return A


# ----------------------------------------------------------------------
# One LP update step: given current f, compute a new feasible direction
# ----------------------------------------------------------------------
def lp_update(f: np.ndarray, target_sum: float, t: float) -> (np.ndarray, float):
    """
    Perform a single linear‑programming descent step.
    Returns (new_f, new_max) where new_f is the updated sequence and
    new_max = max(new_f * new_f).
    """
    n = f.shape[0]
    # current maximal convolution entry
    cur_max = linear_convolution(f).max()

    # Build convolution matrix A (f * g)
    A = build_conv_matrix(f)

    # Linear programme (maximize Σ g_i  ↔ minimise -Σ g_i)
    c = -np.ones(n, dtype=np.float64)
    b_ub = np.full(2 * n - 1, cur_max, dtype=np.float64)  # allow a tiny slack?
    bounds = [(0.0, None)] * n

    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        # LP failed – fall back to the original f
        return f, cur_max

    g = res.x
    sum_g = g.sum()
    if sum_g <= 0.0:
        return f, cur_max

    # Rescale to the required ℓ¹‑norm
    scale = target_sum / sum_g
    g = g * scale

    # Clamp to the evaluator's 1000‑limit and re‑project onto the simplex
    g = np.clip(g, 0.0, 1000.0)
    g = simplex_projection(g, target_sum)

    # Convex combination step
    new_f = (1.0 - t) * f + t * g
    new_f = simplex_projection(new_f, target_sum)

    new_max = linear_convolution(new_f).max()
    return new_f, new_max


# ----------------------------------------------------------------------
# Simulated annealing (mass‑transfer) – quick local refinement
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Simple SA that moves a tiny amount of mass from one index to another."""
    n = start_seq.shape[0]
    a = start_seq.copy()
    conv = linear_convolution(a)
    cur_max = conv.max()
    best_seq = a.copy()
    best_max = cur_max

    # initial temperature heuristic
    T = max(0.1, (cur_max - 1.0) * 0.5)
    decay = 0.9995
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = a.copy()
            print(f"[SA] new best max={best_max:.6f}")

        # pick donor proportional to current mass
        if a.sum() == 0.0:
            break
        donor = np.random.choice(n, p=a / target_sum)
        receiver = np.random.randint(0, n)
        if donor == receiver or a[donor] <= 0.0:
            continue

        eps = min(base_eps * (T / (0.5 * (cur_max - 1.0) + 0.1)), a[donor] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0.0:
            continue

        # update convolution efficiently (O(n))
        new_conv = conv.copy()
        new_conv[donor:donor + n] += 2.0 * delta * a
        new_conv[receiver:receiver + n] -= 2.0 * delta * a

        two_delta2 = 2.0 * delta * delta
        # diagonal corrections
        if 2 * donor < new_conv.size:
            new_conv[2 * donor] += delta * delta
        if 2 * receiver < new_conv.size:
            new_conv[2 * receiver] += delta * delta
        if donor + receiver < new_conv.size:
            new_conv[donor + receiver] -= two_delta2

        new_conv[new_conv < 0.0] = 0.0
        new_max = new_conv.max()

        accept = False
        if new_max < cur_max:
            accept = True
        else:
            prob = math.exp(-(new_max - cur_max) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            a[donor] -= delta
            a[receiver] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Local optimisation moving a tiny ε from one index to another."""
    n = seq.shape[0]
    best = seq.copy()
    best_max = linear_convolution(best).max()
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best[i] < eps:
            continue
        cand = best.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max:
            best_max = cur
            best = cand
            print(f"[HC] new best max={best_max:.6f}")
    return best


# ----------------------------------------------------------------------
# Main entry point – discovers a good sequence within the time budget
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence (i.e. the maximal self‑convolution entry).
    The routine respects a time budget (default 1000 s) and returns the
    best sequence found.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # small safety margin

    # ------------------------------------------------------------------
    # Choose problem size and initial sequence
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=np.float64)
        n = init.size
        target_sum = math.sqrt(2.0 * n)
        if init.sum() == 0.0:
            init = np.full(n, target_sum / n)
        else:
            init = init * (target_sum / max(init.sum(), 1e-12))
    else:
        n = 2000
        target_sum = math.sqrt(2.0 * n)
        init = np.full(n, target_sum / n)

    # ------------------------------------------------------------------
    # Keep track of the best solution discovered
    # ------------------------------------------------------------------
    best_seq = simplex_projection(init, target_sum)
    best_max = linear_convolution(best_seq).max()
    print(f"[init] length={n}, max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 0 – quick random families (helps avoid bad local minima)
    # ------------------------------------------------------------------
    # a few cheap diversified seeds
    def try_candidate(cand_raw: np.ndarray, label: str) -> None:
        nonlocal best_seq, best_max
        cand = np.maximum(cand_raw, 0.0)
        if cand.sum() == 0.0:
            return
        cand = cand * (target_sum / cand.sum())
        cur_max = linear_convolution(cand).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = cand.copy()
            print(f"[{label}] new best max={best_max:.6f}")

    # uniform (already evaluated as init)
    # random gamma seeds
    for alpha in [0.3, 0.7, 1.5]:
        try_candidate(np.random.gamma(alpha, size=n), f"gamma α={alpha}")

    # random flat spectral seeds (like before)
    for _ in range(2):
        spec_len = n // 2 + 1
        phases = np.exp(1j * np.random.uniform(0.0, 2.0 * np.pi, size=spec_len - 2))
        spec = np.empty(spec_len, dtype=complex)
        spec[0] = 0.0
        spec[1:-1] = phases
        if n % 2 == 0:
            spec[-1] = np.random.uniform(-1.0, 1.0)
        else:
            spec[-1] = 0.0
        seq = np.fft.irfft(spec, n=n)
        seq -= seq.min()
        seq = np.maximum(seq, 0.0)
        try_candidate(seq, "spectral")

    # ------------------------------------------------------------------
    # Phase 1 – LP‑based descent (many iterations as budget allows)
    # ------------------------------------------------------------------
    t = 0.2                         # convex‑combination weight
    while time.time() < deadline - 30.0:   # reserve ~30 s for polishing
        remaining = deadline - time.time()
        if remaining < 5.0:
            break

        # occasional random restart to avoid stagnation
        if random.random() < 0.15:
            # random start (spectral)
            spec_len = n // 2 + 1
            phases = np.exp(1j * np.random.uniform(0.0, 2.0 * np.pi, size=spec_len - 2))
            spec = np.empty(spec_len, dtype=complex)
            spec[0] = 0.0
            spec[1:-1] = phases
            if n % 2 == 0:
                spec[-1] = np.random.uniform(-1.0, 1.0)
            else:
                spec[-1] = 0.0
            start_seq = np.fft.irfft(spec, n=n)
            start_seq -= start_seq.min()
            start_seq = np.maximum(start_seq, 0.0)
            start_seq = start_seq * (target_sum / max(start_seq.sum(), 1e-12))
        else:
            start_seq = best_seq.copy()
            # add a tiny perturbation to escape flat spots
            start_seq += 0.01 * target_sum / n * np.random.randn(n)

        # project back onto simplex
        start_seq = simplex_projection(start_seq, target_sum)

        # run a short chain of LP updates (e.g. up to 12 steps)
        for _ in range(12):
            start_seq, cur_max = lp_update(start_seq, target_sum, t)
            if cur_max < best_max - 1e-6:
                best_max = cur_max
                best_seq = start_seq.copy()
                print(f"[LP] new best max={best_max:.6f}")

            # stop early if we have reached the target bound
            if best_max <= 1.503:
                break

        # reduce step size gradually (helps fine‑tuning)
        t = max(0.02, t * 0.93)

        if best_max <= 1.503:
            break

    # ------------------------------------------------------------------
    # Phase 2 – simulated annealing fine‑tuning
    # ------------------------------------------------------------------
    if time.time() < deadline - 10.0:
        best_seq = simulated_annealing(best_seq, target_sum, deadline - 5.0)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max:
            best_max = cur_max
            print(f"[SA] final best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – tiny hill‑climber
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        best_seq = hill_climb(best_seq, target_sum, deadline)
        cur_max = linear_convolution(best_seq).max()
        if cur_max < best_max:
            best_max = cur_max
            print(f"[HC] final best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Final sanity projection and reporting
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)   # == final_max

    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()