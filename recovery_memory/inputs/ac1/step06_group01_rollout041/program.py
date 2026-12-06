"""
Hybrid optimizer for the peak self‑convolution problem.

The search proceeds through several stages:
1.  Load any previously‑found sequence and initialise a diverse set of
    analytic candidates (power‑law, cosine‑powers, edge‑exponential,
    double‑exponential mixtures, random draws).  The best of these is kept.
2.  A small Linear‑Programming (LP) refinement loop implements the classic
    alternating‑LP scheme from the literature:
        – given f, compute M = max(f*f);
        – maximise Σ b_j subject to (f*b)_k ≤ M for all k (simplex‑preserving);
        – scale b to the required ℓ¹‑norm and mix f←(1‑t)f+t·b.
    5–6 LP iterations typically lower the objective substantially.
3.  Projected gradient descent on a smooth log‑sum‑exp surrogate, and a
    sub‑gradient pass, further improve the solution while staying on the
    simplex {x≥0, Σx = √(2 n)}.
4.  An improved targeted simulated‑annealing phase moves mass from
    “convolution donors” (indices that contribute heavily to the current
    maximal entry) to “receivers” (indices whose product with the same shift
    is tiny).  Exact O(n) convolution updates keep the inner loop fast.
5.  A final cheap hill‑climber makes tiny mass transfers to polish the
    result.

All updates respect the simplex constraint via a fast projection.
The routine respects the supplied time budget (default 1000 s) and
stores the best sequence globally under the name ``height_sequence_1``.
"""

import math, random, time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------
# Simplex projection (Euclidean)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex {x≥0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    rho = np.nonzero(u - cssv / np.arange(1, n + 1) > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast convolution (full, length 2n‑1) via real FFT
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of seq with itself using real FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient for smooth max approximation
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using FFT."""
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

    L = 1
    while L < rev.size + w.size - 1:
        L <<= 1
    rev_f = np.fft.rfft(rev, n=L)
    w_f = np.fft.rfft(w, n=L)
    tmp = np.fft.irfft(rev_f * w_f, n=L)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected (momentum) gradient descent on the surrogate.
# ----------------------------------------------------------------------
def gradient_descent(init_seq: np.ndarray,
                    target_sum: float,
                    deadline: float,
                    max_iters: int = 200000,
                    beta_start: float = 2.0,
                    beta_end: float = 5000.0,
                    alpha0: float = 0.6,
                    mu: float = 0.98):
    """Projected gradient descent on a smooth approximation of max‑conv."""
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

        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)
        grad = surrogate_gradient(seq, beta, conv)

        direction = -grad
        direction -= direction.mean()               # stay on simplex direction
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        if it % 1000 == 0:
            eps = 0.0005 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient refinement on the exact max‑convolution.
# ----------------------------------------------------------------------
def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 12000,
                       alpha0: float = 0.4):
    """Sub‑gradient descent directly on max(convolution)."""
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
        L = 1
        while L < rev.size + w.size - 1:
            L <<= 1
        rev_f = np.fft.rfft(rev, n=L)
        w_f = np.fft.rfft(w, n=L)
        tmp = np.fft.irfft(rev_f * w_f, n=L)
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
# Improved targeted simulated annealing.
# ----------------------------------------------------------------------
def simulated_annealing_improved(seq: np.ndarray,
                                 target_sum: float,
                                 deadline: float) -> np.ndarray:
    """Mass‑transfer SA that moves mass away from indices dominating the current max."""
    n = seq.shape[0]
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
            print(f"[impsa] new best max={best_max:.8f}")

        # pick a shift where convolution is (almost) maximal
        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # donor selection – indices that contribute most to this maximal shift
        start_i = max(0, k - (n - 1))
        end_i = min(n - 1, k)
        idx_range = np.arange(start_i, end_i + 1, dtype=int)
        contrib = seq[idx_range] * seq[k - idx_range]
        total = contrib.sum()
        if total > 0:
            probs = contrib / total
            i = int(np.random.choice(idx_range, p=probs))
        else:
            i = random.randrange(n)

        # receiver selection – choose index with very small product for the same shift
        partner = k - np.arange(n)
        mask = (partner >= 0) & (partner < n)
        prod = np.zeros(n)
        prod[mask] = seq * seq[partner[mask]]
        thresh = np.percentile(prod, 20)          # bottom 20 %
        low_idxs = np.where(prod <= thresh)[0]
        low_idxs = low_idxs[low_idxs != i]
        if low_idxs.size > 0:
            j = int(random.choice(low_idxs))
        else:
            j = random.randrange(n)
            if j == i:
                j = (j + 1) % n

        if seq[i] <= 0.0:
            continue

        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0.0:
            continue

        # ----- exact O(n) convolution update -----
        new_conv = conv.copy()
        new_conv[i : i + n] -= 2.0 * delta * seq
        new_conv[j : j + n] += 2.0 * delta * seq
        ii = 2 * i
        if ii < new_conv.size:
            new_conv[ii] += delta * delta
        jj = 2 * j
        if jj < new_conv.size:
            new_conv[jj] += delta * delta
        ij = i + j
        if ij < new_conv.size:
            new_conv[ij] -= 2.0 * delta * delta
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
        if T < 1e-6:
            T = T0 * 0.2   # gentle reheating

    return best_seq


# ----------------------------------------------------------------------
# Simple hill‑climber (tiny mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
    """Fine‑grained hill climbing that shifts a tiny amount of mass."""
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
            print(f"[hc] new best max={best_max:.8f}")

    return best_seq


# ----------------------------------------------------------------------
# Helper to normalise a raw vector and update the global best.
# ----------------------------------------------------------------------
def update_best(cand_raw, target_sum, best_seq, best_val, label):
    cand = np.asarray(cand_raw, dtype=float)
    total = cand.sum()
    if total <= 0.0:
        return best_seq, best_val
    cand = cand * (target_sum / total)
    cur_max = linear_convolution(cand).max()
    if cur_max < best_val:
        best_val = cur_max
        best_seq = cand.copy()
        print(f"[{label}] new best max={best_val:.8f}")
    return best_seq, best_val


# ----------------------------------------------------------------------
# Linear‑programming refinement (alternating LP).
# ----------------------------------------------------------------------
def build_lp_structure(n: int):
    """Pre‑compute row/col index arrays for the convolution matrix."""
    rows = np.empty(n * n, dtype=np.int32)
    cols = np.empty(n * n, dtype=np.int32)
    pos = 0
    for i in range(n):
        rows[pos:pos + n] = np.arange(i, i + n, dtype=np.int32)
        cols[pos:pos + n] = i
        pos += n
    return rows, cols


def solve_lp(f: np.ndarray, M: float, rows, cols):
    """Solve   max Σ b_j   s.t. (f*b)_k ≤ M, b≥0   using scipy.linprog."""
    n = f.shape[0]
    # build sparse matrix A with data = f_i repeated n times
    data = np.repeat(f, n)
    A = csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    c = -np.ones(n)                           # maximise Σ b → minimise -Σ b
    b_ub = np.full(2 * n - 1, M)
    bounds = [(0, None)] * n
    res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'presolve': True})
    if res.success:
        return res.x
    else:
        print("[LP] linprog failed:", res.message)
        return None


# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget
    (default 1000 s) and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # safety margin

    # --------------------------------------------------------------
    # Problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, int(prev.size))
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)          # required ℓ¹‑norm

    best_seq = None
    best_val = float("inf")

    # --------------------------------------------------------------
    # Phase 0 – analytic families and previous best
    # --------------------------------------------------------------
    best_seq, best_val = update_best(
        np.full(n, target_sum / n), target_sum, best_seq, best_val, "uniform"
    )

    x = np.arange(n, dtype=float) + 0.5
    # power‑law families (Beta‑like)
    for a in np.linspace(0.2, 3.5, 12):
        for b in np.linspace(0.2, 3.5, 12):
            cand = (x ** a) * ((n + 0.5 - x) ** b)
            best_seq, best_val = update_best(cand, target_sum, best_seq,
                                             best_val, f"beta a={a:.2f} b={b:.2f}")

    # cosine‑powers
    for p in np.linspace(0.5, 3.0, 9):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                         best_val, f"cos^p p={p:.2f}")

    # edge‑exponential valleys
    dist = np.abs(np.arange(n) - (n - 1) / 2)
    max_dist = (n - 1) / 2
    for gamma in np.linspace(5e-4, 2e-3, 8):
        cand = np.exp(-gamma * (max_dist - dist))
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                         best_val, f"valley γ={gamma:.5f}")

    # double‑exponential mixtures (mass near both ends)
    for sigma in [0.02, 0.05, 0.08]:
        left = np.exp(-((np.arange(n) / n) ** 2) / (2 * sigma ** 2))
        right = np.exp(-(((n - 1 - np.arange(n)) / n) ** 2) / (2 * sigma ** 2))
        cand = left + right
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                         best_val, f"doubleexp σ={sigma:.3f}")

    # random trials
    for i in range(8):
        cand = np.random.rand(n)
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                         best_val, f"rand{i}")

    # incorporate any previously stored sequence
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        if prev.size != n:
            xs_old = np.linspace(0.0, 1.0, prev.size, endpoint=False)
            xs_new = np.linspace(0.0, 1.0, n, endpoint=False)
            cand = np.interp(xs_new, xs_old, prev)
        else:
            cand = prev
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                         best_val, "prev_best")
        best_seq, best_val = update_best(np.sort(cand)[::-1], target_sum,
                                         best_seq, best_val, "sorted_desc")

    # --------------------------------------------------------------
    # Phase 1 – alternating linear‑programming refinement
    # --------------------------------------------------------------
    rows, cols = build_lp_structure(n)          # reuse across LP solves
    f = best_seq.copy()
    lp_iters = 6
    for it in range(lp_iters):
        if time.time() >= deadline - 5.0:
            break
        conv_f = linear_convolution(f)
        M = conv_f.max()
        b = solve_lp(f, M, rows, cols)
        if b is None:
            break
        # Scale to the required ℓ¹‑norm and mix
        if b.sum() == 0:
            break
        b_scaled = b * (target_sum / b.sum())
        t = 0.2
        f = (1 - t) * f + t * b_scaled
        f = simplex_projection(f, target_sum)
        cur_max = linear_convolution(f).max()
        print(f"[LP] iter {it} max={cur_max:.8f}")
        if cur_max < best_val:
            best_val = cur_max
            best_seq = f.copy()

    # --------------------------------------------------------------
    # Phase 2 – projected gradient descent on smooth surrogate
    # --------------------------------------------------------------
    if time.time() < deadline:
        seq_gd, max_gd = gradient_descent(best_seq, target_sum, deadline,
                                          max_iters=150000,
                                          beta_start=2.0, beta_end=5000.0,
                                          alpha0=0.6, mu=0.98)
        best_seq, best_val = update_best(seq_gd, target_sum, best_seq,
                                         best_val, "gd")

    # --------------------------------------------------------------
    # Phase 3 – sub‑gradient refinement
    # --------------------------------------------------------------
    if time.time() < deadline:
        seq_sub, max_sub = subgradient_refine(best_seq, target_sum, deadline,
                                              max_iters=10000, alpha0=0.4)
        best_seq, best_val = update_best(seq_sub, target_sum, best_seq,
                                         best_val, "sub")

    # --------------------------------------------------------------
    # Phase 4 – improved simulated annealing
    # --------------------------------------------------------------
    if time.time() < deadline:
        best_seq = simplex_projection(best_seq, target_sum)
        jitter = 0.002 * target_sum / n * np.random.randn(n)
        sa_start = np.maximum(best_seq + jitter, 0.0)
        sa_start = simplex_projection(sa_start, target_sum)
        seq_sa = simulated_annealing_improved(sa_start, target_sum, deadline)
        best_seq, best_val = update_best(seq_sa, target_sum, best_seq,
                                         best_val, "impsa")

    # --------------------------------------------------------------
    # Phase 5 – cheap hill‑climber refinement
    # --------------------------------------------------------------
    if time.time() < deadline:
        best_seq = simplex_projection(best_seq, target_sum)
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        best_seq, best_val = update_best(seq_hc, target_sum, best_seq,
                                         best_val, "hc")

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    if best_seq is None:
        best_seq = np.full(n, target_sum / n)
    best_seq = simplex_projection(best_seq, target_sum)
    final_val = linear_convolution(best_seq).max()
    print(f"Search finished – best max={final_val:.8f}, length={len(best_seq)}")
    # make the result available to future runs
    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()