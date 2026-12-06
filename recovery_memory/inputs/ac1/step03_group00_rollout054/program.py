"""
search for a non‑negative step‑function that minimises
evaluate_sequence (i.e. minimise max(conv(a,a)) under the L¹‑norm
constraint Σa = √(2·n)).  

The optimiser works in four stages:

1. **Broad families** – generate a collection of analytic
   constructions (uniform, V‑shapes, exponential, piecewise‑constant,
   Gamma draws, random vectors).  Each candidate is projected onto the
   simplex Σa = √(2·n) and the best is remembered.

2. **Linear‑programming refinement** – for the current best vector `f`
   solve the LP  

        maximise   Σ b_j
        s.t.       (f * b)_k ≤ M   for every k = 0 … 2n‑2
                   b_j ≥ 0

   where `M = max(f*f)`.  The LP finds a direction that adds as much
   L¹‑mass as possible without increasing the current worst‑case
   convolution.  The solution `b` is rescaled to the target L¹‑norm,
   mixed with `f` (mixing factor `t`) and projected back onto the
   simplex.  This step is repeated while it yields improvement.

3. **Projected (log‑sum‑exp) gradient descent** – a smooth surrogate of
   the max‑convolution is minimised from several random starts.
   The surrogate parameter β is annealed, momentum and a diminishing
   step‑size are used, and the monotone‑decreasing rearrangement of
   each run is also examined.

4. **Tiny mass‑transfer hill‑climbing** – adjacent entries exchange a
   tiny amount of mass while staying on the simplex; any improvement
   is kept.

The routine respects the supplied time budget (default 1000 s) and
returns the best sequence discovered.
"""

import math
import random
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]            # descending order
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
    """Full linear convolution x*x using FFT (real)."""
    n = x.shape[0]
    m = 2 * n                     # zero‑padding length
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


def conv_max(a: np.ndarray) -> float:
    """Return max entry of the full self‑convolution of a."""
    return linear_convolution(a).max()


def build_conv_matrix(f: np.ndarray) -> sp.csr_matrix:
    """
    Build the (2n‑1) × n matrix A such that A @ b == linear_convolution(f, b).
    Row k corresponds to the constraint (f * b)_k ≤ M.
    """
    n = f.shape[0]
    # each diagonal d (0 ≤ d < n) contains the constant f[d]
    diag_data = [np.full(n, f[d], dtype=np.float64) for d in range(n)]
    offsets = np.arange(n)                     # 0 … n‑1
    A = sp.diags(diag_data, offsets, shape=(2 * n - 1, n), format='csr')
    return A


# ------------------------------------------------------------
# Surrogate gradient (log‑sum‑exp of the max‑convolution)
# ------------------------------------------------------------

def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using a single convolution."""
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


def gradient_descent(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 20000,
    beta_start: float = 5.0,
    beta_end: float = 1000.0,
    alpha0: float = 0.5,
    mu: float = 0.9,
):
    """Projected gradient descent on the smooth surrogate."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)
    momentum = np.zeros_like(seq)

    best_seq = seq.copy()
    best_score = conv_max(seq)

    last_improve = 0
    it = 0
    while time.time() < deadline and it < max_iters:
        it += 1
        conv = linear_convolution(seq)
        cur = conv.max()
        if cur < best_score - 1e-12:
            best_score = cur
            best_seq = seq.copy()
            last_improve = it

        # anneal β
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()               # keep the L¹‑sum unchanged
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)

        seq = seq_new

        # occasional jitter if stuck
        if it % 500 == 0 and it - last_improve > 2000:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)
            print(f"[GD] iter {it:6d} – jitter injected")
    return best_seq, best_score


def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Very cheap mass‑transfer hill‑climber on the simplex."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_score = conv_max(best_seq)
    eps = 0.001 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = conv_max(cand)
        if cur < best_score:
            best_score = cur
            best_seq = cand
            print(f"[HC] new best = {best_score:.6f}")
    return best_seq


# ------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------

def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> list:
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    # give a tiny safety margin for the final return
    deadline = start_time + budget_s - 0.3

    # --------------------------------------------------------
    # Problem size – reuse previous best if present
    # --------------------------------------------------------
    if "height_sequence_1" in globals():
        init_from_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_from_global.size
    else:
        n = 2000
        init_from_global = None

    target_sum = math.sqrt(2.0 * n)          # required L¹‑norm

    # --------------------------------------------------------
    # Phase 1 – coarse analytical families
    # --------------------------------------------------------
    best_seq = None
    best_score = np.inf

    def try_candidate(cand_raw: np.ndarray, label: str = "") -> None:
        nonlocal best_seq, best_score
        total = cand_raw.sum()
        if total <= 0.0:
            return
        cand = cand_raw * (target_sum / total)
        score = conv_max(cand)
        if score < best_score:
            best_score = score
            best_seq = cand.copy()
            print(f"[{label}] new best = {score:.6f}")

    # 1. Uniform
    uniform = np.full(n, target_sum / n)
    try_candidate(uniform, "uniform")

    # 2. V‑shapes  a_i = 1/(1+β·dist_i)^p
    dist = np.minimum(np.arange(n), np.arange(n - 1, -1, -1))
    betas = np.logspace(-3, 1.0, 30)                 # 0.001 … 10
    for p in (1, 2):
        for beta in betas:
            cand = 1.0 / np.power(1.0 + beta * dist, p)
            try_candidate(cand, f"Vshape p={p} β={beta:.4f}")

    # 3. Exponential decay  (e^{‑α·i})
    alphas = np.logspace(-3, -0.2, 20)            # 0.001 … 0.63
    for a in alphas:
        cand = np.exp(-a * np.arange(n))
        try_candidate(cand, f"exp_decay α={a:.4f}")

    # 4. Piecewise‑constant (outer block + inner block)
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

    # 5. Symmetric Gamma draws
    alphas = [0.1, 0.5, 1.0, 2.0, 5.0]
    for a in alphas:
        raw = np.random.gamma(a, size=n)
        sym = (raw + raw[::-1]) * 0.5
        try_candidate(sym, f"gamma α={a}")

    # 6. Pure random starts
    for i in range(12):
        cand = np.random.rand(n)
        try_candidate(cand, f"rand{i}")

    # 7. Include global previous best if available
    if init_from_global is not None:
        try_candidate(init_from_global, "prev_best")

    # 8. Sorted version of current best (monotone decreasing)
    if best_seq is not None:
        try_candidate(np.sort(best_seq)[::-1], "sorted_desc")

    # --------------------------------------------------------
    # Phase 2 – LP refinement (linear‑programming step)
    # --------------------------------------------------------
    # keep a mutable copy that we improve iteratively
    current_seq = best_seq.copy()
    lp_mix = 0.3                         # initial mixing factor

    while True:
        remaining = deadline - time.time()
        # reserve about 40 s for the later gradient‑descent & hill‑climb phase
        if remaining < 40.0:
            break

        # current worst‑case convolution value
        M = conv_max(current_seq)

        # build the (2n‑1)×n convolution matrix for constraints (f*b)_k ≤ M
        A = build_conv_matrix(current_seq)

        # solve the LP: maximise Σ b_j   subject to A·b ≤ M , b ≥ 0
        c = -np.ones(n)                               # maximise → minimise -sum
        b_ub = np.full(2 * n - 1, M, dtype=np.float64)

        # Using the high‑performance HiGHS solver (available in recent SciPy)
        res = linprog(
            c,
            A_ub=A,
            b_ub=b_ub,
            bounds=[(0, None)] * n,
            method="highs",
            options={"presolve": True, "time_limit": max(1.0, remaining - 20.0)},
        )
        if not res.success:
            print("[LP] solver failed –", res.message)
            break

        b_vec = res.x
        sum_b = b_vec.sum()
        if sum_b == 0.0:
            # nothing can be added without violating the bound
            print("[LP] zero‑mass solution – stop")
            break

        # scale to the target L¹‑norm
        g = b_vec * (target_sum / sum_b)

        # convex combination with the current sequence
        new_seq = (1.0 - lp_mix) * current_seq + lp_mix * g
        new_seq = simplex_projection(new_seq, target_sum)

        new_score = conv_max(new_seq)
        if new_score < best_score - 1e-9:
            best_seq = new_seq.copy()
            best_score = new_score
            current_seq = new_seq.copy()
            print(f"[LP] improved best = {best_score:.6f}")
            # keep the mixing factor but give it a tiny boost
            lp_mix = min(0.5, lp_mix * 1.05)
        else:
            # no improvement – reduce the mixing factor and try again
            lp_mix *= 0.5
            if lp_mix < 1e-4:
                print("[LP] mixing factor too small – stop")
                break
        # loop continues

    # --------------------------------------------------------
    # Phase 3 – multi‑start projected gradient descent
    # --------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 20.0:      # keep time for final hill‑climb
            break

        # pick a fresh random start (biased towards the current best)
        if random.random() < 0.3 and best_seq is not None:
            start = best_seq + 0.01 * np.random.randn(n) * target_sum / n
        else:
            shape = random.choice([0.1, 0.3, 0.6, 1.0, 2.0])
            start = np.random.gamma(shape, size=n)

        slice_deadline = time.time() + min(15.0, remaining - 5.0)

        seq_gd, score_gd = gradient_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=25000,
            beta_start=5.0,
            beta_end=1000.0,
            alpha0=0.6,
            mu=0.9,
        )

        if score_gd < best_score:
            best_seq, best_score = seq_gd.copy(), score_gd
            print(f"[GD] new global best = {best_score:.6f}")

        # also test the monotone‑decreasing rearrangement
        desc = np.sort(seq_gd)[::-1]
        s_desc = conv_max(desc)
        if s_desc < best_score:
            best_seq, best_score = desc.copy(), s_desc
            print(f"[GD‑sorted] new global best = {best_score:.6f}")

    # --------------------------------------------------------
    # Phase 4 – cheap hill‑climbing refinement
    # --------------------------------------------------------
    if best_seq is not None:
        final_seq = hill_climb(best_seq, target_sum, deadline)
        if final_seq is not None:
            best_seq = final_seq

    # final projection to eliminate any numeric drift
    best_seq = simplex_projection(best_seq, target_sum)

    print(f"Search finished – best score = {best_score:.6f} – length = {len(best_seq)}")
    return best_seq.tolist()