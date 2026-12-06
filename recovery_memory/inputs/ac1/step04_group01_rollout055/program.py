"""
Propose‑candidate implementation for the step‑function minimisation problem.

Algorithm outline
-----------------
1.  Initialise a sequence length `n` (default 2500) and a target L¹‑norm
    `S = √(2·n)`.  If a previous best sequence (`height_sequence_1`)
    exists we start from it.

2.  Scan a collection of cheap analytic families (uniform, monotone
    linear / quadratic / exponential, power‑law, random monotone,
    simple Sidon‑set binaries).  Each candidate is projected onto the
    simplex Σa = S and its true score (via the provided `evaluate_sequence`)
    is recorded.

3.  Perform several multi‑start projected Adam optimisation runs on the
    smooth log‑sum‑exp surrogate of the max‑convolution.
    The surrogate gradient is obtained analytically; after each step the
    iterate is projected back onto the simplex.  The best iterate of each
    run is kept.

4.  Refine the best iterates with a few steps of exact sub‑gradient descent
    on the true max‑convolution (non‑smooth).

5.  Apply an LP‑based “alternating‑optimisation’’ step (the classic
    `f←(1‑t)f + t·g` scheme from the state‑of‑the‑art):
    * given the current `f` compute `M = max(f*f)`;
    * solve a linear programme `max Σg_i` s.t. `f*g ≤ M` (point‑wise);
    * scale `g` to the simplex and mix with `f` (t = 0.2);
    * repeat a few times while time permits.

6.  Targeted simulated‑annealing with O(n) convolution updates to escape
    possible local minima.

7.  Final cheap hill‑climbing (tiny mass transfers) to polish the result.

All phases respect the global time budget (default 1000 s) and the
best sequence found is returned as a plain list of non‑negative floats.
"""

import math
import random
import time
from typing import List

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix

# --------------------------------------------------------------
# Helper utilities
# --------------------------------------------------------------

def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector `v` onto the simplex {x >= 0, Σx = s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]            # descending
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
    """Full linear convolution `x*x` using a real FFT (fast for n≈2500)."""
    n = x.shape[0]
    m = 2 * n                     # zero‑padding length (no need for power of two)
    fx = np.fft.rfft(x, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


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


def compute_score(seq: np.ndarray) -> float:
    """Exact score returned by the black‑box `evaluate_sequence`."""
    n = len(seq)
    conv = linear_convolution(seq)
    max_b = conv.max()
    sum_a = seq.sum()
    if sum_a < 0.01:
        return float("inf")
    return float(2.0 * n * max_b / (sum_a ** 2))


# --------------------------------------------------------------
# Optimisers
# --------------------------------------------------------------

def adam_optimize(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 30000,
    beta_start: float = 5.0,
    beta_end: float = 2000.0,
    base_alpha: float = 0.7,
    mu: float = 0.95,
):
    """
    Projected Adam (per‑coordinate step size) on the log‑sum‑exp surrogate.
    Returns the best sequence encountered and its max‑convolution value.
    """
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

        # schedule for the soft‑max temperature
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = surrogate_gradient(seq, beta, conv)

        # descent direction (zero‑mean to keep Σa constant)
        direction = -grad
        direction -= direction.mean()

        # Adam bookkeeping
        m = mu * m + (1 - mu) * direction
        v = 0.999 * v + (1 - 0.999) * (direction ** 2)

        # bias‑correction
        m_hat = m / (1 - mu ** it)
        v_hat = v / (1 - 0.999 ** it)

        step = base_alpha / (np.sqrt(v_hat) + 1e-8)
        seq_new = seq + step * m_hat
        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

        # occasional jitter to escape flat plateaus
        if it % 1000 == 0:
            eps = 0.001 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


def subgradient_refine(
    init_seq: np.ndarray,
    target_sum: float,
    deadline: float,
    max_iters: int = 5000,
    alpha0: float = 0.3,
):
    """Exact sub‑gradient descent on the true max‑convolution."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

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
        seq = simplex_projection(seq_new, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


def build_convolution_matrix(f: np.ndarray) -> csr_matrix:
    """
    Construct the (2n‑1) × n matrix A where (A·g)[k] = (f*g)[k].
    The matrix is Toeplitz‑like and built as a sparse CSR matrix.
    """
    n = f.shape[0]
    # column indices repeat 0..n‑1 for each shift
    cols = np.arange(n, dtype=np.int32)
    cols_rep = np.tile(cols, n)

    # row indices = shift + column
    rows = (np.arange(n, dtype=np.int32)[:, None] + cols).ravel()
    # data = f[shift] for each (shift, column) pair
    data = f[rows - cols_rep]

    A = coo_matrix((data, (rows, cols_rep)), shape=(2 * n - 1, n), dtype=np.float64).tocsr()
    return A


def linear_program_step(f: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """
    One LP‑based refinement step:
      maximise Σg_i   s.t.   f * g ≤ M   and   g ≥ 0,
    where M = max(f*f).  The solution g is scaled back to the simplex and
    mixed with f (mixing coefficient t=0.2).  If the LP fails, f is returned.
    """
    n = f.shape[0]
    conv = linear_convolution(f)
    M = conv.max()

    A = build_convolution_matrix(f)

    c = -np.ones(n)                     # minimise -Σg_i  ⇒ maximise Σg_i
    b = np.full(2 * n - 1, M)
    bounds = [(0, None)] * n

    # SciPy's 'highs' solver is fast for dense‑ish problems of this size.
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success:
        # LP did not converge – keep the current vector unchanged.
        return f

    g = res.x
    sum_g = g.sum()
    if sum_g == 0:
        return f

    scale = target_sum / sum_g
    g_scaled = g * scale

    t = 0.2
    new_f = (1 - t) * f + t * g_scaled
    new_f = np.maximum(new_f, 0.0)
    return new_f


def simulated_annealing(
    start_seq: np.ndarray,
    target_sum: float,
    deadline: float,
) -> np.ndarray:
    """Mass‑transfer simulated annealing with O(n) convolution updates."""
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.02

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.6f}")

        if seq.sum() == 0:
            break
        # choose donor proportional to its mass, receiver uniformly
        i = np.random.choice(n, p=seq / target_sum)
        j = np.random.randint(0, n)
        if i == j or seq[i] <= 0:
            continue

        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = np.random.rand() * eps
        if delta <= 0:
            continue

        # ----- O(n) convolution update -----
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


def hill_climb(seq: np.ndarray, target_sum: float, deadline: float) -> np.ndarray:
    """Very cheap mass‑transfer hill‑climber (deterministic acceptance)."""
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


# --------------------------------------------------------------
# Candidate generation – analytic families + Sidon sets
# --------------------------------------------------------------

def generate_sidon_candidate(k: int, n: int) -> np.ndarray:
    """
    Greedy construction of a binary Sidon‑set of size at least `k`
    (if possible).  Returns a {0,1} vector of length `n`.
    """
    best = None
    attempts = 5000
    while attempts > 0:
        attempts -= 1
        S = set()
        sums = set()
        order = np.random.permutation(n)
        for pos in order:
            conflict = False
            # check sums with already chosen elements
            for e in S:
                if (pos + e) in sums:
                    conflict = True
                    break
            if not conflict and (pos + pos) in sums:
                conflict = True
            if conflict:
                continue
            # add position
            for e in S:
                sums.add(pos + e)
            sums.add(pos + pos)
            S.add(pos)
            if len(S) >= k:
                break
        if len(S) >= k:
            best = np.zeros(n)
            best[list(S)] = 1.0
            break
    return best


# --------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------

def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> List[float]:
    """
    Search for a non‑negative step‑height sequence that minimises
    `evaluate_sequence`.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.3   # tiny safety margin

    # ----------------------------------------------------------
    # Problem size
    # ----------------------------------------------------------
    if "height_sequence_1" in globals():
        init_global = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = init_global.size
        best_seq = init_global.copy()
    else:
        n = 2500
        best_seq = None

    target_sum = math.sqrt(2.0 * n)      # L¹‑norm used for projections

    best_score = float("inf")
    best_max = float("inf")

    # ----------------------------------------------------------
    # Helper to evaluate a candidate and possibly update the global best
    # ----------------------------------------------------------
    def try_candidate(cand_raw: np.ndarray, label: str = ""):
        nonlocal best_seq, best_score, best_max
        if cand_raw.ndim != 1:
            return
        # enforce non‑negativity and project onto the simplex
        cand = np.maximum(cand_raw, 0.0)
        cand = simplex_projection(cand, target_sum)
        score = compute_score(cand)
        if score < best_score:
            best_score = score
            best_seq = cand.copy()
            best_max = linear_convolution(cand).max()
            print(f"[{label}] new best score={best_score:.6f}")

    # ----------------------------------------------------------
    # Phase 0 – fast analytic families
    # ----------------------------------------------------------

    # 0.1 Uniform
    try_candidate(np.full(n, target_sum / n), "uniform")

    # 0.2 Monotone families (descending)
    idx = np.arange(n)

    # linear descending
    try_candidate(simplex_projection((n - idx).astype(float), target_sum), "lin_desc")

    # quadratic descending
    try_candidate(simplex_projection(((n - idx) ** 2).astype(float), target_sum), "quad_desc")

    # exponential descending
    for r in [0.99, 0.97, 0.95]:
        cand = r ** idx
        try_candidate(simplex_projection(cand, target_sum), f"exp_r={r}")

    # power‑law families
    for p in [0.5, 1.0, 1.5, 2.0]:
        for beta in np.logspace(-2, 1, 8):
            cand = 1.0 / np.power(1.0 + beta * idx, p)
            try_candidate(simplex_projection(cand, target_sum), f"pow p={p} β={beta:.3g}")

    # random monotone (sorted descending)
    for i in range(4):
        cand = np.random.rand(n)
        cand = np.sort(cand)[::-1]
        try_candidate(simplex_projection(cand, target_sum), f"rand_desc{i}")

    # simple Sidon‑set binary candidates (size 30–45)
    for k in [30, 35, 40, 45]:
        bin_seq = generate_sidon_candidate(k, n)
        if bin_seq is not None and bin_seq.sum() > 0:
            try_candidate(bin_seq, f"sidon_{k}")

    # ----------------------------------------------------------
    # Phase 1 – multi‑start projected Adam optimisation
    # ----------------------------------------------------------
    while time.time() < deadline - 30.0:
        remaining = deadline - time.time()
        if remaining < 20.0:
            break

        # random start – occasionally perturb the current best
        if best_seq is not None and random.random() < 0.3:
            start = best_seq + 0.02 * np.random.randn(n) * target_sum / n
        else:
            start = np.random.rand(n)

        slice_deadline = time.time() + min(25.0, remaining - 5.0)

        seq_gd, max_gd = adam_optimize(
            start,
            target_sum,
            slice_deadline,
            max_iters=25000,
            beta_start=3.0,
            beta_end=2000.0,
            base_alpha=0.7,
            mu=0.95,
        )
        try_candidate(seq_gd, "adam")

        # brief exact sub‑gradient polishing
        seq_sub, max_sub = subgradient_refine(seq_gd, target_sum, slice_deadline, max_iters=4000)
        try_candidate(seq_sub, "subg")

    # ----------------------------------------------------------
    # Phase 2 – LP‑based alternating optimisation (few iterations)
    # ----------------------------------------------------------
    if best_seq is not None:
        seq_lp = best_seq.copy()
        for it_lp in range(4):
            if time.time() >= deadline - 10.0:
                break
            seq_lp = linear_program_step(seq_lp, target_sum, deadline)
            try_candidate(seq_lp, f"lp_{it_lp}")

    # ----------------------------------------------------------
    # Phase 3 – targeted simulated annealing
    # ----------------------------------------------------------
    if best_seq is not None:
        seq_sa = simulated_annealing(best_seq.copy(), target_sum, deadline)
        try_candidate(seq_sa, "SA")

    # ----------------------------------------------------------
    # Phase 4 – final cheap hill‑climbing
    # ----------------------------------------------------------
    if best_seq is not None:
        seq_hc = hill_climb(best_seq.copy(), target_sum, deadline)
        try_candidate(seq_hc, "HC")

    # ----------------------------------------------------------
    # Final sanity projection and return
    # ----------------------------------------------------------
    if best_seq is None:
        # fallback – uniform distribution
        best_seq = np.full(n, target_sum / n)
    best_seq = simplex_projection(best_seq, target_sum)
    final_score = compute_score(best_seq)
    final_max = linear_convolution(best_seq).max()
    print(
        f"Search finished – best max={final_max:.6f}, "
        f"score={final_score:.6f}, length={len(best_seq)}"
    )
    return best_seq.tolist()