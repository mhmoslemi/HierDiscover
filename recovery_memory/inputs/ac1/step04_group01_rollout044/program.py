"""
Propose a low‑score step‑function.  

Algorithm
---------
1. Initialise from the global best `height_sequence_1` (if present) or from
   a simple analytic family.  All candidates are projected on the simplex
   {x≥0, Σx = √(2·n)}.

2. **LP‑improvement** – a small number of linear‑programming refinements:
   for a current sequence f we solve  

        maximise Σ g_j
        s.t.  g ≥ 0,
              (f ∗ g)_k ≤ max(f∗f)   (k = 0,…,2n‑2)

   The convolution f∗g is linear in g, therefore the problem is a plain
   linear program (≈ 4000 constraints, 2000 variables).  The optimal g
   is rescaled to the target L¹‑norm and mixed with f (parameter t).
   Repeating this step (a few iterations) pushes the maximal convolution
   down.

3. **Adam optimisation on a smooth surrogate** of the max‑convolution.
   We minimise  (1/β)·log Σ_k exp(β·(f∗f)_k)  using Adam with
   projection onto the simplex.  β is increased from a modest value
   (≈ 3) to a large final value (≈ 5000) so that the surrogate becomes
   tighter.

4. **Exact sub‑gradient refinement** – a standard sub‑gradient descent
   on the true max‑convolution with a diminishing step size.

5. **Targeted simulated annealing** – mass–transfer moves that update the
   convolution in O(n) time.  Temperature follows a simple exponential
   decay and uphill moves are accepted with Metropolis probability.

6. **Final cheap hill‑climbing** – tiny mass swaps that locally improve
   the maximal convolution.

All phases respect the global time budget (default 1000 s).  The best
sequence found is returned as a plain Python list of floats.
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
    """Project v onto {x >= 0, sum(x)=s}."""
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
# Fast linear full convolution using real FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x (real FFT, no zero‑padding tricks)."""
    n = x.shape[0]
    m = 2 * n                     # length of zero‑padded FFT (≥2n-1)
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Adam optimiser on the log‑sum‑exp surrogate of max(f∗f)
# ----------------------------------------------------------------------
def adam_optimize(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 30000,
    lr: float = 0.07,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    beta_start: float = 3.0,
    beta_end: float = 5000.0,
):
    """Return (best_seq, best_max) after Adam optimisation."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    m = np.zeros_like(seq)
    v = np.zeros_like(seq)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break

        conv = linear_convolution(seq)
        cur_max = conv.max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

        # temperature‑like β for the smooth max approximation
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        # softmax weights over the convolution values
        max_c = conv.max()
        w_raw = np.exp(beta * (conv - max_c))
        w = w_raw / w_raw.sum()

        # gradient of (1/β)·log Σ exp(β·conv)
        rev = seq[::-1]
        tmp = np.convolve(rev, w, mode="full")
        grad = 2.0 * tmp[n - 1 : n - 1 + n]

        # Adam update (zero‑mean direction to keep sum unchanged)
        grad -= grad.mean()
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad * grad)
        m_hat = m / (1 - beta1 ** it)
        v_hat = v / (1 - beta2 ** it)

        step = lr * m_hat / (np.sqrt(v_hat) + eps)
        seq = seq - step
        seq = np.maximum(seq, 0.0)
        seq = simplex_projection(seq, target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient descent on the true max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine_opt(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 8000,
    alpha0: float = 0.35,
):
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(1, max_iters + 1):
        if time.time() >= deadline:
            break
        conv = linear_convolution(seq)
        cur_max = conv.max()

        # mask of all (near‑)maximal indices – sub‑gradient of max
        mask = (conv >= cur_max - 1e-12).astype(float)
        cnt = mask.sum()
        w = mask / cnt if cnt > 0 else np.zeros_like(conv)

        rev = seq[::-1]
        tmp = np.convolve(rev, w, mode="full")
        grad = 2.0 * tmp[n - 1 : n - 1 + n]
        grad -= grad.mean()

        step = alpha0 / math.sqrt(it)
        seq = seq - step * grad
        seq = np.maximum(seq, 0.0)
        seq = simplex_projection(seq, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Targeted simulated‑annealing with exact O(n) convolution updates
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    # initial temperature – a fraction of the excess above the trivial lower bound (≈1)
    T0 = max(0.1, (cur_max - 1.0) * 0.4)
    T = T0
    decay = 0.9996
    base_eps = target_sum / n * 0.025

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.6f}")

        # pick donor proportional to its mass (more mass → more likely to give)
        if seq.sum() == 0:
            break
        donor = np.random.choice(n, p=seq / target_sum)
        receiver = np.random.randint(0, n)
        if donor == receiver or seq[donor] <= 0:
            continue

        eps = min(base_eps * (T / T0), seq[donor] * 0.6)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        # --- exact O(n) update of the convolution ---------------------------------
        new_conv = conv.copy()

        # cross‑term 2·Δ·a (added at offset donor, subtracted at offset receiver)
        new_conv[donor : donor + n] += 2.0 * delta * seq
        new_conv[receiver : receiver + n] -= 2.0 * delta * seq

        # quadratic terms Δ²
        two_dd = 2.0 * delta * delta
        if 2 * donor < new_conv.size:
            new_conv[2 * donor] += delta * delta
        if 2 * receiver < new_conv.size:
            new_conv[2 * receiver] += delta * delta
        if donor + receiver < new_conv.size:
            new_conv[donor + receiver] -= two_dd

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
            seq[donor] -= delta
            seq[receiver] += delta
            conv = new_conv
            cur_max = new_max

        T *= decay

    return best_seq


# ----------------------------------------------------------------------
# Very cheap hill‑climber (tiny deterministic mass swaps)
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
            print(f"[HC] new best max={best_max:.6f}")
    return best_seq


# ----------------------------------------------------------------------
# Linear‑programming based improvement step (few iterations)
# ----------------------------------------------------------------------
def lp_improve(
    seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 5,
    t: float = 0.2,
):
    """
    Perform a handful of LP refinements:
        maximise Σ g_j
        s.t. g ≥ 0, (seq ∗ g)_k ≤ max(seq∗seq)
    Rescale the solution to the target L¹‑norm and mix it back.
    """
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        M = linear_convolution(seq).max()
        rows = 2 * n - 1

        # Build the dense constraint matrix A (each column is a shifted copy of seq)
        A = np.zeros((rows, n), dtype=np.float64)
        for j in range(n):
            A[j : j + n, j] = seq

        # LP: minimise -∑ g  ↔ maximise ∑ g
        c = -np.ones(n, dtype=np.float64)
        b = np.full(rows, M, dtype=np.float64)

        res = linprog(
            c,
            A_ub=A,
            b_ub=b,
            bounds=[(0, None)] * n,
            method="highs",
            options={"presolve": True},
        )

        if not res.success:
            print(f"[LP] iteration {it} failed ({res.message})")
            break

        g0 = np.maximum(res.x, 0.0)
        sum_g0 = g0.sum()
        if sum_g0 == 0:
            break

        # Rescale to the required simplex
        g = g0 * (target_sum / sum_g0)

        # Mix and re‑project
        seq = (1.0 - t) * seq + t * g
        seq = simplex_projection(seq, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[LP] iter {it} new best max={best_max:.6f}")

    return best_seq, best_max


# ----------------------------------------------------------------------
# Main entry point – respects the global time budget.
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
    deadline = start_time + budget_s - 0.4  # tiny safety margin

    # ------------------------------------------------------------------
    # Problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
    else:
        n = 2500          # reasonable size with many degrees of freedom
        init_global = None

    target_sum = math.sqrt(2.0 * n)  # required L¹‑norm (the normalisation used later)

    # ------------------------------------------------------------------
    # Phase 0 – cheap analytic families (as in the reference code)
    # ------------------------------------------------------------------
    best_seq = None
    best_max = np.inf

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
            print(f"[{label}] new best max={best_max:.6f}")

    # 1. Uniform
    try_candidate(np.full(n, target_sum / n), "uniform")

    # 2. V‑shapes (a_i ∝ (1+β·dist)^‑p)
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    for p in (0.5, 1.0, 1.5, 2.0):
        for beta in np.logspace(-3, 1.5, 24):
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            try_candidate(cand, f"Vshape p={p} β={beta:.4f}")

    # 3. Piecewise constant blocks
    for outer_frac in [0.02, 0.04, 0.06, 0.08, 0.10]:
        outer_sz = max(1, int(round(outer_frac * n)))
        if 2 * outer_sz >= n:
            continue
        inner_sz = n - 2 * outer_sz
        for outer_mass in [0.6, 0.7, 0.8]:
            outer_val = outer_mass * target_sum / (2 * outer_sz)
            inner_val = (1.0 - outer_mass) * target_sum / inner_sz
            cand = np.full(n, inner_val)
            cand[:outer_sz] = outer_val
            cand[-outer_sz:] = outer_val
            try_candidate(cand, f"piecewise outer={outer_sz} mass={outer_mass:.2f}")

    # 4. Sinusoid (always positive)
    cand = np.sin(np.pi * (np.arange(n) + 0.5) / n) + 0.12
    try_candidate(cand, "sinusoid")

    # 5. Logistic step
    scale = n / 10.0
    cand = 1.0 / (1.0 + np.exp((np.arange(n) - n / 2) / scale))
    try_candidate(cand, "logistic")

    # 6. Gamma draws
    for alpha in [0.2, 0.5, 1.0, 2.0, 5.0]:
        raw = np.random.gamma(alpha, size=n)
        try_candidate(raw, f"gamma α={alpha}")

    # 7. Plain random vectors
    for i in range(4):
        try_candidate(np.random.rand(n), f"rand{i}")

    # 8. Global previous best (if any)
    if init_global is not None:
        try_candidate(init_global, "prev_best")

    # 9. Sorted descending version of current best (sometimes helps)
    if best_seq is not None:
        try_candidate(np.sort(best_seq)[::-1], "sorted_desc")

    # ------------------------------------------------------------------
    # Phase 1 – LP‑based improvement (few iterations, cheap)
    # ------------------------------------------------------------------
    while time.time() < deadline - 30.0:          # keep space for later phases
        # run a short LP refinement on the current best sequence
        if best_seq is None:
            break
        seq_lp, max_lp = lp_improve(
            best_seq,
            target_sum,
            deadline,
            max_iters=4,
            t=0.22,
        )
        if max_lp < best_max:
            best_max = max_lp
            best_seq = seq_lp.copy()
            print(f"[LP] global best max={best_max:.6f}")

        # occasionally restart from a fresh random shape to avoid stagnation
        if random.random() < 0.25:
            best_seq = None
            print("[LP] resetting best after random restart")

    # ------------------------------------------------------------------
    # Phase 2 – Adam optimisation on the smooth surrogate (multi‑start)
    # ------------------------------------------------------------------
    while time.time() < deadline - 20.0:
        remaining = deadline - time.time()
        if remaining < 15.0:
            break

        # starting point for this run
        if best_seq is not None and random.random() < 0.4:
            start = best_seq + 0.03 * np.random.randn(n) * target_sum / n
        else:
            # a fresh gamma draw – works well as a generic shape
            start = np.random.gamma(0.7, size=n)

        slice_deadline = time.time() + min(28.0, remaining - 5.0)

        seq_adam, max_adam = adam_optimize(
            start,
            target_sum,
            slice_deadline,
            max_iters=25000,
            lr=0.09,
            beta_start=3.0,
            beta_end=5000.0,
        )
        if max_adam < best_max:
            best_max = max_adam
            best_seq = seq_adam.copy()
            print(f"[Adam] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 3 – exact sub‑gradient refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_sub, max_sub = subgradient_refine_opt(
            best_seq,
            target_sum,
            deadline,
            max_iters=8000,
            alpha0=0.38,
        )
        if max_sub < best_max:
            best_max = max_sub
            best_seq = seq_sub.copy()
            print(f"[SubG] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 4 – targeted simulated annealing (mass transfers)
    # ------------------------------------------------------------------
    if best_seq is not None:
        seq_sa = simulated_annealing(best_seq, target_sum, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_max:
            best_max = max_sa
            best_seq = seq_sa.copy()
            print(f"[SA] global best max={best_max:.6f}")

    # ------------------------------------------------------------------
    # Phase 5 – cheap hill‑climbing refinement
    # ------------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Final projection and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)

    final_max = linear_convolution(best_seq).max()
    final_score = 2.0 * n * final_max / (target_sum ** 2)
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()