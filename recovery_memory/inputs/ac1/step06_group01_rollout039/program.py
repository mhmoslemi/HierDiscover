"""
Propose a step‑height sequence that minimizes the peak of the self‑convolution.

Algorithm
---------
0.  Initialise a simplex‑normalised sequence (sum = √(2·n)).  The length *n* is
    2500 unless a previously saved sequence is present.
1.  Populate a pool of analytic candidates (uniform, power‑law, cosine‑powers,
    exponential valleys, random gamma etc.) and keep the best.
2.  Run several long projected‑gradient phases on the smooth log‑sum‑exp
    surrogate of max(conv).  The gradient is computed by FFT; we use an Adam‑style
    momentum schedule and increase the smoothing parameter *β* up to 15000.
3.  Interleave a linear‑programming “boost”:  given the current vector *f* and its
    peak *M = max(f∗f)* we solve

        maximise   Σ b_j
        subject to  f ∗ b ≤ M ,   b ≥ 0 .

    The solution *b* has a larger ℓ₁‑norm while still respecting the peak.
    After scaling *b* to the required simplex sum we mix it with *f*
    (several mixing coefficients are tried) and keep the best mixture.
    This step is repeated while time permits (the LP uses SciPy’s HiGHS
    solver and a sparse Toeplitz matrix for the convolution constraints).
4.  A short simulated‑annealing pass moves mass away from indices that dominate
    the current peak, followed by a tiny‑step hill‑climber.
5.  The best sequence found is stored in the global variable
    ``height_sequence_1`` (for warm‑starts in later runs) and returned as a
    plain list.

All updates keep the vector on the simplex {x ≥ 0, Σx = √(2 n)}.
The routine respects the supplied time budget (default 1000 s) and prints
progress information.
"""

import math
import random
import time
import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Simplex projection (Euclidean)
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("target sum must be non‑negative")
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
# Full linear convolution via real FFT
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Linear convolution seq⋆seq (full, length 2·n‑1) using real FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient for smooth approximation of max(conv)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float,
                       conv: np.ndarray = None) -> np.ndarray:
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
# Projected (Adam‑style) gradient descent on the surrogate.
# ----------------------------------------------------------------------
def gradient_descent(init_seq: np.ndarray,
                    target_sum: float,
                    deadline: float,
                    max_iters: int = 300000,
                    beta_start: float = 2.0,
                    beta_end: float = 15000.0,
                    alpha0: float = 0.8,
                    beta1: float = 0.9,
                    beta2: float = 0.999,
                    eps: float = 1e-8) -> tuple[np.ndarray, float]:
    """Adam‑style projected gradient descent on the smooth max‑convolution."""
    n = init_seq.shape[0]
    seq = simplex_projection(init_seq, target_sum)

    m = np.zeros_like(seq)          # first moment
    v = np.zeros_like(seq)          # second moment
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

        # schedule smoothing parameter
        beta = beta_start + (beta_end - beta_start) * min(1.0, it / max_iters)

        grad = surrogate_gradient(seq, beta, conv)

        # Adam update
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)

        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)

        step = alpha0 * m_hat / (np.sqrt(v_hat) + eps)

        # descent step
        seq_new = seq - step
        seq_new = np.maximum(seq_new, 0.0)
        seq = simplex_projection(seq_new, target_sum)

        if it % 2000 == 0:
            # occasional jitter to avoid stagnation
            jitter = np.random.randn(n) * (0.0005 * target_sum / n)
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient refinement (exact max)
# ----------------------------------------------------------------------
def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 12000,
                       alpha0: float = 0.4) -> tuple[np.ndarray, float]:
    """Sub‑gradient descent directly on max(conv)."""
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
        seq = simplex_projection(seq_new, target_sum)

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Targeted simulated annealing (exact O(n) updates)
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray,
                        target_sum: float,
                        deadline: float) -> np.ndarray:
    """Mass‑transfer SA that moves mass away from indices dominating the max entry."""
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.5)   # initial temperature
    T = T0
    decay = 0.9997
    base_eps = target_sum / n * 0.03

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.8f}")

        # pick a position where conv is (almost) maximal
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

        # receiver uniformly, different from i
        j = random.randrange(n - 1)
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
        # linear part
        new_conv[i : i + n] -= 2.0 * delta * seq
        new_conv[j : j + n] += 2.0 * delta * seq
        # quadratic corrections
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
        if T < 1e-5:
            T = T0 * 0.1   # gentle reheating

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber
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
            print(f"[HC] new best max={best_max:.8f}")

    return best_seq


# ----------------------------------------------------------------------
# Helper to keep the global best
# ----------------------------------------------------------------------
def update_best(cand_raw, target_sum, best_seq, best_val, label):
    """Normalise cand_raw onto the simplex and keep it if it improves."""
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
# Linear‑programming boost (maximise ℓ₁‑norm under convolution bound)
# ----------------------------------------------------------------------
def solve_lp_max_sum(a: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve   maximise Σ b_j   s.t.   a ∗ b ≤ M,   b ≥ 0.
    Returns the optimal vector b, or None on failure.
    """
    n = a.shape[0]
    # Build the (2n‑1)×n Toeplitz convolution matrix for a∗b.
    rows = (np.arange(n, dtype=np.int32)[:, None] + np.arange(n, dtype=np.int32)).ravel()
    cols = np.repeat(np.arange(n, dtype=np.int32), n)
    data = np.repeat(a, n)
    A = sp.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))

    c = -np.ones(n)                      # minimise –Σb  ⇒  maximise Σb
    b_ub = np.full(2 * n - 1, M, dtype=float)
    bounds = [(0.0, None)] * n

    res = opt.linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})
    if res.success:
        return res.x
    else:
        print("[LP] solve failed:", res.message)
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
    target_sum = math.sqrt(2.0 * n)          # required ℓ₁‑norm

    best_seq = None
    best_val = float("inf")

    # --------------------------------------------------------------
    # Phase 0 – analytic families and random seeds
    # --------------------------------------------------------------
    best_seq, best_val = update_best(
        np.full(n, target_sum / n), target_sum, best_seq, best_val, "uniform"
    )

    # power‑law shapes
    x = np.arange(n, dtype=float) + 0.5
    for a in np.linspace(0.2, 3.5, 12):
        for b in np.linspace(0.2, 3.5, 12):
            cand = (x ** a) * ((n + 0.5 - x) ** b)
            best_seq, best_val = update_best(cand, target_sum, best_seq,
                                            best_val, f"beta a={a:.2f} b={b:.2f}")

    # exponential valleys – explore a wider γ range
    dist = np.abs(np.arange(n) - (n - 1) / 2)
    max_dist = (n - 1) / 2
    for gamma in np.linspace(5e-4, 0.01, 12):
        cand = np.exp(-gamma * (max_dist - dist))
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                        best_val, f"valley γ={gamma:.5f}")

    # cosine‑powers
    for p in np.linspace(0.5, 5.0, 11):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                        best_val, f"cos^p p={p:.2f}")

    # random gamma draws
    for shape in [0.2, 0.5, 1.0, 2.0, 5.0]:
        cand = np.random.gamma(shape, size=n)
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                        best_val, f"gamma a={shape}")

    # plain uniform random vectors
    for i in range(6):
        cand = np.random.rand(n)
        best_seq, best_val = update_best(cand, target_sum, best_seq,
                                        best_val, f"rand{i}")

    # incorporate previous run if available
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
    # Phase 1 – long projected‑gradient (Adam) phases
    # --------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 120.0:   # reserve time for LP, SA and HC
            break

        # Choose a starting point: either a jittered version of the current best
        # or a fresh random gamma sample.
        if best_seq is not None and random.random() < 0.4:
            start = best_seq + 0.03 * (target_sum / n) * np.random.randn(n)
        else:
            shape = random.choice([0.1, 0.3, 0.6, 1.0, 2.0])
            start = np.random.gamma(shape, size=n)

        slice_deadline = time.time() + min(80.0, remaining - 30.0)

        seq_gd, max_gd = gradient_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=300000,
            beta_start=2.0,
            beta_end=15000.0,
            alpha0=0.8,
        )
        best_seq, best_val = update_best(seq_gd, target_sum, best_seq,
                                        best_val, "gd")

        seq_sub, max_sub = subgradient_refine(
            seq_gd,
            target_sum,
            slice_deadline,
            max_iters=12000,
            alpha0=0.4,
        )
        best_seq, best_val = update_best(seq_sub, target_sum, best_seq,
                                        best_val, "sub")

    # --------------------------------------------------------------
    # Phase 2 – linear‑programming boost (repeat while time permits)
    # --------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 30.0:
            break

        conv_cur = linear_convolution(best_seq)
        M_cur = conv_cur.max()

        b_vec = solve_lp_max_sum(best_seq, M_cur)
        if b_vec is None:
            break

        sum_b = b_vec.sum()
        if sum_b <= 0:
            break

        # Scale to the simplex
        g = b_vec * (target_sum / sum_b)

        # Try a few mixing coefficients and keep the best mixture.
        best_mix_seq = best_seq
        best_mix_val = best_val
        for t in (0.5, 0.3, 0.1):
            cand = (1.0 - t) * best_seq + t * g
            cand = np.maximum(cand, 0.0)               # safeguard
            cand = simplex_projection(cand, target_sum)
            cur_max = linear_convolution(cand).max()
            if cur_max < best_mix_val:
                best_mix_val = cur_max
                best_mix_seq = cand

        best_seq, best_val = best_mix_seq, best_mix_val
        print(f"[LP] new best max={best_val:.8f}")

        # Optional short refinement after each LP step
        if time.time() + 5.0 < deadline:
            seq_ref, max_ref = subgradient_refine(
                best_seq, target_sum, time.time() + 5.0, max_iters=4000, alpha0=0.3
            )
            best_seq, best_val = update_best(seq_ref, target_sum,
                                            best_seq, best_val, "lp-ref")

    # --------------------------------------------------------------
    # Phase 3 – targeted simulated annealing
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 5.0:
        best_seq = simplex_projection(best_seq, target_sum)
        jitter = 0.002 * target_sum / n * np.random.randn(n)
        sa_start = np.maximum(best_seq + jitter, 0.0)
        sa_start = simplex_projection(sa_start, target_sum)

        seq_sa = simulated_annealing(sa_start, target_sum, deadline)
        best_seq, best_val = update_best(seq_sa, target_sum, best_seq,
                                        best_val, "sa")

    # --------------------------------------------------------------
    # Phase 4 – cheap hill‑climber refinement
    # --------------------------------------------------------------
    if best_seq is not None and time.time() < deadline - 2.0:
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

    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()