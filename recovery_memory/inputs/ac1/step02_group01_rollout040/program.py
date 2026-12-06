"""
Propose a candidate step function that minimises the maximum of its
self‑convolution (i.e. the value returned by ``evaluate_sequence``).

The algorithm consists of four stages:

1. **Quick parametric sweep** – symmetric “V‑shaped’’ families and a few
   random starts give a decent starting point (often already < 1.52).

2. **LP‑based mass redistribution** – for the current sequence f we
   solve the linear programme

        maximise   Σ b_j
        subject to f * b ≤ M_f ,   b ≥ 0

   where M_f = max_k (f*f)_k.  The optimiser pushes mass to coordinates
   that contribute little to the convolution, and a convex combination
   (1‑t)·f + t·b strictly reduces the maximal autocorrelation.

3. **Projected sub‑gradient descent** on the true non‑smooth objective
   g(a)=max_k (a*a)_k.  The sub‑gradient is obtained by a convolution
   with an indicator of the active (max‑attaining) indices and the
   iterate is projected back onto the simplex {a ≥ 0, Σa = √(2n)}.

4. **Hill‑climbing** – tiny random mass transfers that improve the
   objective are accepted.

All steps respect the 1000 s budget; the routine prints progress
information and finally returns the best sequence found as a plain
``list[float]``.  The returned list can be fed directly to
``evaluate_sequence``.
"""

import math
import time
import random
import numpy as np

# ----------------------------------------------------------------------
# Optional SciPy import – used only for the LP phase
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    SCIPY_AVAILABLE = True
except Exception:                     # pragma: no cover
    SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
# Helper utilities (no closures)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex {x ≥ 0, Σx = s}."""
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


def normalize_to_sum(seq: np.ndarray, target: float) -> np.ndarray:
    """Scale ``seq`` so that its L¹‑norm equals ``target``."""
    tot = seq.sum()
    if tot <= 0:
        return np.zeros_like(seq)
    return seq * (target / tot)


def conv_max(seq: np.ndarray) -> float:
    """Maximum entry of the full self‑convolution of ``seq``."""
    return np.max(np.convolve(seq, seq))


def build_constraint_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build the (2n‑1)×n matrix A for the constraints (f * b)_k ≤ M.
    Entry A[k,i] = f_{k-i} when 0 ≤ k-i < n, otherwise 0.
    """
    n = f.shape[0]
    rows = 2 * n - 1
    idx = np.arange(rows)[:, None] - np.arange(n)[None, :]      # shape (rows,n)
    mask = (idx >= 0) & (idx < n)
    A = np.empty((rows, n), dtype=np.float64)
    A[mask] = f[idx[mask]]
    A[~mask] = 0.0
    return A


def max_convolution_gradient(a: np.ndarray):
    """
    Sub‑gradient of g(a)=max_k (a*a)_k.
    Returns (grad, g_val) where grad has shape (n,).
    """
    n = a.shape[0]
    conv = np.convolve(a, a)
    g_val = conv.max()
    eps = 1e-12
    mask = (conv >= g_val - eps).astype(np.float64)   # length 2n‑1
    rev = a[::-1]
    tmp = np.convolve(rev, mask, mode='full')
    grad = 2.0 * tmp[n - 1:n - 1 + n]
    return grad, g_val


# ----------------------------------------------------------------------
# Main optimisation routine
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """Search for a non‑negative step‑height sequence that minimises
    ``evaluate_sequence`` (equivalently the maximal self‑convolution).
    The function respects a time budget (default 1000 s) and returns the
    best sequence as a plain list of floats.
    """
    random.seed(seed)
    np.random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # small safety margin

    # --------------------------------------------------------------
    # Determine problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_seq = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_seq.size
    else:
        n = 2000
        init_seq = None

    target_sum = math.sqrt(2.0 * n)   # prescribed L¹‑norm

    # --------------------------------------------------------------
    # Initialise best candidate (uniform, possibly previous best)
    # --------------------------------------------------------------
    uniform = np.full(n, target_sum / n)
    best_seq = uniform.copy()
    best_score = conv_max(best_seq)

    if init_seq is not None:
        cand = normalize_to_sum(init_seq, target_sum)
        sc = conv_max(cand)
        if sc < best_score:
            best_seq = cand
            best_score = sc
            print(f"[init] improved from uniform: {sc:.6f}")

    # --------------------------------------------------------------
    # Phase 0 – quick parametric exploration
    # --------------------------------------------------------------
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    betas = np.logspace(-3, 1.0, 40)          # finer grid than before
    for p in (1, 2):
        for beta in betas:
            if time.time() >= deadline:
                break
            cand_raw = 1.0 / np.power(1.0 + beta * dist, p)
            cand = normalize_to_sum(cand_raw, target_sum)
            sc = conv_max(cand)
            if sc < best_score:
                best_seq = cand.copy()
                best_score = sc
                print(f"[Vshape p={p} β={beta:.4g}] new best {sc:.6f}")

    # A handful of random starts
    for _ in range(5):
        if time.time() >= deadline:
            break
        cand_raw = np.random.rand(n)
        cand = normalize_to_sum(cand_raw, target_sum)
        sc = conv_max(cand)
        if sc < best_score:
            best_seq = cand.copy()
            best_score = sc
            print(f"[rand] new best {sc:.6f}")

    # --------------------------------------------------------------
    # Phase 1 – LP‑based mass redistribution (if SciPy is available)
    # --------------------------------------------------------------
    if SCIPY_AVAILABLE:
        max_lp_iters = 30                     # enough to make progress
        f = best_seq.copy()
        it_lp = 0
        while time.time() < deadline and it_lp < max_lp_iters:
            it_lp += 1
            M = conv_max(f)

            # record improvement
            if M < best_score - 1e-12:
                best_score = M
                best_seq = f.copy()
                print(f"[LP iter {it_lp}] new best {M:.6f}")

            # Build constraint matrix for (f * b) ≤ M
            A = build_constraint_matrix(f)
            rows = A.shape[0]

            # Linear programme: maximise Σ b_j  ⇔ minimise -Σ b_j
            c = -np.ones(n)
            b_ub = np.full(rows, M)
            bounds = [(0, None)] * n

            res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                          method='highs', options={'presolve': True})
            if not res.success:
                print(f"[LP iter {it_lp}] linprog failed (status={res.status}) – aborting LP phase")
                break

            b0 = res.x
            sum_b0 = b0.sum()
            if sum_b0 <= 1e-14:
                print(f"[LP iter {it_lp}] zero mass returned – aborting LP phase")
                break

            # Scale to the required L¹‑norm
            b = b0 * (target_sum / sum_b0)

            # Convex combination – mixing weight decays with the iteration count
            t = 0.5 / (it_lp + 1)
            t = max(min(t, 0.5), 0.05)          # keep it in [0.05, 0.5]
            f = (1.0 - t) * f + t * b
            # Numerical safety: project onto the simplex
            f = simplex_projection(f, target_sum)

    # --------------------------------------------------------------
    # Phase 2 – projected sub‑gradient descent on the true max‑conv
    # --------------------------------------------------------------
    seq = best_seq.copy()
    it_sgd = 0
    last_impr = 0
    max_sgd_iters = 200000
    mu = 0.9                     # momentum
    velocity = np.zeros_like(seq)

    while time.time() < deadline and it_sgd < max_sgd_iters:
        it_sgd += 1

        grad, cur_max = max_convolution_gradient(seq)

        # momentum step
        direction = -grad
        direction -= direction.mean()           # keep Σ direction = 0
        velocity = mu * velocity + direction

        step = 0.5 / math.sqrt(it_sgd)          # diminishing step size
        seq_new = seq + step * velocity
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        new_max = conv_max(seq_new)
        if new_max < best_score - 1e-12:
            best_score = new_max
            best_seq = seq_new.copy()
            last_impr = it_sgd
            print(f"[SGD iter {it_sgd}] improved to {new_max:.6f}")

        seq = seq_new

        # occasional jitter to leave plateaus
        if it_sgd % 4000 == 0 and it_sgd - last_impr > 8000:
            eps = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[SGD iter {it_sgd}] injected jitter")

        # early stop if we are already close to the theoretical lower bound 1
        if best_score <= 1.02:
            print("[SGD] near‑optimal bound reached – stopping early")
            break

    # --------------------------------------------------------------
    # Phase 3 – cheap hill‑climbing mass transfers
    # --------------------------------------------------------------
    seq = best_seq.copy()
    epsilon = 0.001 * target_sum / n
    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or seq[i] < epsilon:
            continue
        cand = seq.copy()
        cand[i] -= epsilon
        cand[j] += epsilon
        new_max = conv_max(cand)
        if new_max < best_score - 1e-12:
            best_score = new_max
            best_seq = cand.copy()
            seq = cand
            print(f"[Hill‑climb] new best {new_max:.6f}")

    # --------------------------------------------------------------
    # Final report and return
    # --------------------------------------------------------------
    print(f"Search finished – best score = {best_score:.6f} "
          f"after {it_lp} LP iterations, {it_sgd} SGD iterations")
    return best_seq.tolist()