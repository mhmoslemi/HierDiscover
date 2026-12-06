"""
Hybrid search for a non‑negative step function that minimizes
evaluate_sequence (i.e. the maximum of its self‑convolution).
The pipeline:

1.  Build many analytic candidates (uniform, beta‑polynomials,
    cosine‑powers, Gaussians, semi‑circles, Dirichlet draws, random).
2.  Multi‑start Adam optimiser on a smooth log‑sum‑exp surrogate,
    keeping the vector on the simplex Σa = √(2n).
3.  Optional LP‑based “average‑with‑a‑partner” improvement
    (the classic LP step from the literature).
4.  Targeted simulated annealing that moves mass away from the
    indices contributing most to the current maximal convolution entry.
5.  Cheap hill‑climber to polish the final result.

All phases respect the global time budget (default 1000 s) and
the simplex constraint (non‑negative, prescribed L¹‑norm).
"""
import math
import random
import time
from typing import List

import numpy as np

# ----------------------------------------------------------------------
# Simplex projection (onto {x >= 0, Σx = s})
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
        theta = cssv[rho] / (rho + 1.0)
    else:
        theta = 0.0
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast linear convolution (full length 2n‑1) via real FFT
# ----------------------------------------------------------------------
def linear_convolution(x: np.ndarray) -> np.ndarray:
    """Full linear convolution x*x using real FFT."""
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
# Adam‑style projected gradient descent on the smooth surrogate
# ----------------------------------------------------------------------
def adam_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 30000,
    beta_start: float = 2.0,
    beta_end: float = 8000.0,
    lr0: float = 0.6,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
):
    """Adam optimiser on the log‑sum‑exp surrogate, projected onto the simplex."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    m = np.zeros_like(seq)
    v = np.zeros_like(seq)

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

        # Adam update (minimise => move opposite to gradient)
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)

        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = lr0 / math.sqrt(it)
        seq_new = seq - step * m_hat / (np.sqrt(v_hat) + eps)

        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Linear‑programming based improvement (classical LP step)
# ----------------------------------------------------------------------
def lp_improve(seq: np.ndarray, target_sum: float, deadline: float, max_iter: int = 12, t: float = 0.3) -> np.ndarray:
    """
    Perform at most `max_iter` LP‑based updates:
    maximize Σb   s.t.   f * b ≤ M   and   b ≥ 0,
    where f is the current sequence and M = max(f*f).
    The resulting b is rescaled to the target L¹‑norm and mixed
    with f (mixing factor `t`).  Works only if SciPy is available.
    """
    try:
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix
    except Exception as exc:  # SciPy missing – just skip this phase
        print("[LP] SciPy not available, skipping LP improvement.")
        return seq

    n = len(seq)
    # Pre‑compute the (row, col) pattern of the convolution matrix.
    total = n * n
    rows = np.empty(total, dtype=np.int32)
    cols = np.empty(total, dtype=np.int32)
    for i in range(n):
        base = i * n
        rows[base : base + n] = i + np.arange(n, dtype=np.int32)
        cols[base : base + n] = np.arange(n, dtype=np.int32)
    shape = (2 * n - 1, n)

    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    it = 0
    while time.time() < deadline and it < max_iter:
        it += 1
        conv = linear_convolution(seq)
        M = conv.max()
        data = np.repeat(seq, n).astype(np.float64)  # each f_i repeated n times
        A_ub = csr_matrix((data, (rows, cols)), shape=shape)
        b_ub = np.full(2 * n - 1, M, dtype=np.float64)
        c = -np.ones(n, dtype=np.float64)  # maximise sum(b)  <=> minimise -sum(b)

        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=[(0, None)] * n,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            print(f"[LP] iteration {it} failed ({res.message}), aborting LP phase.")
            break

        b = res.x
        sum_b = b.sum()
        if sum_b <= 0:
            print("[LP] sum_b zero – cannot improve.")
            break

        # rescale to the required L¹‑norm
        g = b * (target_sum / sum_b)

        # convex combination with the current sequence
        seq_new = (1.0 - t) * seq + t * g
        seq_new = simplex_projection(seq_new, target_sum)
        new_max = linear_convolution(seq_new).max()

        print(f"[LP] iter {it}: M={M:.6f}, new_max={new_max:.6f}")

        if new_max < best_max - 1e-12:
            best_max = new_max
            best_seq = seq_new.copy()

        seq = seq_new
    return best_seq


# ----------------------------------------------------------------------
# Targeted simulated annealing (mass‑transfer SA)
# ----------------------------------------------------------------------
def targeted_simulated_annealing(start_seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Mass‑transfer SA that preferentially removes mass from indices that
    contribute most to the current maximal convolution entry."""
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9997
    base_eps = target_sum / n * 0.03

    while time.time() < deadline:
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[TSA] new best max={best_max:.6f}")

        # pick a maximal index (could be several)
        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # donor (i) selection weighted by its contribution to the maximal entry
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

        # random receiver different from i
        j = int(random.randrange(n - 1))
        if j >= i:
            j += 1

        if seq[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0:
            continue

        # ---- exact convolution update (O(n)) ----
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
# Cheap hill climbing with tiny mass transfers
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
# Main optimiser entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimizes
    evaluate_sequence.  Uses analytic seeds, Adam gradient descent,
    an optional LP improvement step, targeted simulated annealing,
    and a final hill‑climber.  Respects the total time budget.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3  # safety margin

    # --------------------------------------------------------------
    # Problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, prev.size)  # keep at least 2500 entries
    else:
        n = 2500

    target_sum = math.sqrt(2.0 * n)  # required L¹‑norm

    best_seq = None
    best_max = np.inf

    # --------------------------------------------------------------
    # Helper to evaluate a raw candidate (normalises to target sum)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # Phase 0 – analytical families (expanded)
    # --------------------------------------------------------------
    # 0. Uniform (baseline)
    try_candidate(np.full(n, target_sum / n), "uniform")

    # 1. Beta‑shaped (x^α (1‑x)^β)
    x = np.arange(n, dtype=float) + 0.5
    for α in np.linspace(0.2, 3.5, 14):
        for β in np.linspace(0.2, 3.5, 14):
            cand = (x ** α) * ((n + 0.5 - x) ** β)
            try_candidate(cand, f"beta α={α:.2f} β={β:.2f}")

    # 2. Cosine‑power (non‑negative)
    for p in np.linspace(0.5, 10.0, 12):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) ** p
        try_candidate(cand, f"cos^p p={p:.2f}")

    # 3. Gaussian centred
    mid = (n - 1) / 2.0
    for γ in np.logspace(-6, -2, 12):
        dist2 = (np.arange(n) - mid) ** 2
        cand = np.exp(-γ * dist2)
        try_candidate(cand, f"gauss γ={γ:.1e}")

    # 4. Semi‑circle (sqrt of a parabola)
    xs = np.linspace(-1, 1, n)
    cand = np.sqrt(np.clip(1 - xs ** 2, 0, None))
    try_candidate(cand, "semicircle")

    # 5. Random Dirichlet draws (directly on the simplex)
    for i in range(6):
        cand = np.random.dirichlet(np.ones(n))
        cand *= target_sum
        try_candidate(cand, f"dirichlet{i}")

    # 6. Random Gamma draws
    for a in [0.2, 0.5, 1.0, 2.0, 5.0]:
        try_candidate(np.random.gamma(a, size=n), f"gamma a={a}")

    # 7. Pure random vectors (scaled later)
    for i in range(6):
        try_candidate(np.random.rand(n), f"rand{i}")

    # 8. Previous global best (if available)
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0, 1, prev.size)
            xs_new = np.linspace(0, 1, n)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev
        try_candidate(cand, "prev_best")

    # 9. Sorted descending version of current best (if any)
    if best_seq is not None:
        try_candidate(np.sort(best_seq)[::-1], "sorted_desc")

    # --------------------------------------------------------------
    # Phase 1 – multi‑start Adam projected gradient descent
    # --------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 30.0:  # keep a few seconds for later phases
            break

        # Choose a starting point
        if best_seq is not None and random.random() < 0.45:
            start = best_seq + 0.04 * (target_sum / n) * np.random.randn(n)
        else:
            # Dirichlet provides a point already on the simplex
            start = np.random.dirichlet(np.full(n, 1.0))
            start *= target_sum

        slice_deadline = time.time() + min(38.0, remaining - 5.0)

        seq_gd, max_gd = adam_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=50000,
            beta_start=2.0,
            beta_end=8000.0,
            lr0=0.7,
            beta1=0.9,
            beta2=0.999,
        )
        if max_gd < best_max - 1e-12:
            best_max = max_gd
            best_seq = seq_gd.copy()
            print(f"[Adam] new best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 2 – LP‑based improvement (if SciPy is present)
    # --------------------------------------------------------------
    if best_seq is not None:
        seq_lp = lp_improve(best_seq, target_sum, deadline, max_iter=10, t=0.25)
        max_lp = linear_convolution(seq_lp).max()
        if max_lp < best_max - 1e-12:
            best_max = max_lp
            best_seq = seq_lp.copy()
            print(f"[LP] final best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 3 – targeted simulated annealing
    # --------------------------------------------------------------
    if best_seq is not None:
        seq_sa = targeted_simulated_annealing(best_seq, target_sum, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_max - 1e-12:
            best_max = max_sa
            best_seq = seq_sa.copy()
            print(f"[TSA] final best max={best_max:.8f}")

    # --------------------------------------------------------------
    # Phase 4 – cheap hill‑climber refinement
    # --------------------------------------------------------------
    if best_seq is not None:
        best_seq = simplex_projection(best_seq, target_sum)
        best_seq = hill_climb(best_seq, target_sum, deadline)

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    if best_seq is None:
        # Fallback: uniform vector (should never happen)
        best_seq = np.full(n, target_sum / n)

    best_seq = simplex_projection(best_seq, target_sum)
    final_max = linear_convolution(best_seq).max()
    print(
        f"Search finished – best max={final_max:.8f}, length={len(best_seq)}"
    )
    return best_seq.tolist()