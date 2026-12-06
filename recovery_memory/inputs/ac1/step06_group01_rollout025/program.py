"""
Propose a non‑negative step‑height sequence that minimises the
peak of its self‑convolution (exactly the value returned by
evaluate_sequence after normalising the L¹‑norm).

Improvements over the previous implementation:
  • Larger problem size (≈20 % more variables) when a previous solution
    exists – more degrees of freedom generally allow a lower peak.
  • A richer Phase‑0 with many random analytic shapes.
  • Longer, multi‑restart projected gradient descent with a higher
    β‑schedule.
  • Optional linear‑programming refinement (SciPy highs) that implements
    the “max‑convolution bound → LP” step from the reference paper.
  • A tuned simulated‑annealing that runs for the bulk of the remaining
    time, followed by a tiny hill‑climber.
All updates keep the vector on the simplex {x ≥ 0, Σx = √(2 n)}.
The routine respects a 1000 s budget and stores the best sequence in the
global variable `height_sequence_1`.
"""

import math, random, time
import numpy as np

# ----------------------------------------------------------------------
# Optional SciPy imports (LP refinement)
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    import scipy.sparse as sp
    SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    SCIPY_AVAILABLE = False

# ----------------------------------------------------------------------
# Projection onto the simplex {x ≥ 0, Σx = s}
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, sum(x)=s}."""
    if s < 0:
        raise ValueError("Target sum must be non‑negative")
    n = v.shape[0]
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        theta = 0.0
    else:
        rho = np.nonzero(cond)[0][-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Full linear convolution via real FFT (fast)
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full self‑convolution of `seq` (length 2 n‑1)."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Surrogate gradient (log‑sum‑exp smoothing of max)
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇_a ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using FFT."""
    n = a.shape[0]
    if conv is None:
        conv = linear_convolution(a)
    max_c = conv.max()
    # stabilised softmax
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
# Projected gradient descent on the smooth surrogate.
# ----------------------------------------------------------------------
def gradient_descent(init_seq: np.ndarray,
                    target_sum: float,
                    deadline: float,
                    max_iters: int = 300000,
                    beta_start: float = 2.0,
                    beta_end: float = 8000.0,
                    alpha0: float = 0.7,
                    mu: float = 0.96):
    """Projected GD on a smooth approximation of max‑convolution."""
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
        direction -= direction.mean()
        momentum = mu * momentum + direction

        step = alpha0 / math.sqrt(it)
        seq_new = seq + step * momentum
        seq_new = np.maximum(seq_new, 0.0)
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        if it % 2000 == 0:   # occasional jitter to escape flats
            eps = 4e-4 * target_sum / n
            jitter = np.random.randn(n) * eps
            seq = simplex_projection(np.maximum(seq + jitter, 0.0), target_sum)

    return best_seq, best_max


# ----------------------------------------------------------------------
# Sub‑gradient descent on the exact max‑convolution.
# ----------------------------------------------------------------------
def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 15000,
                       alpha0: float = 0.45):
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
        seq_new = simplex_projection(seq_new, target_sum)
        seq = seq_new

        cur_max = linear_convolution(seq).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# Targeted simulated annealing (exact O(n) convolution updates).
# ----------------------------------------------------------------------
def simulated_annealing(start_seq: np.ndarray,
                        target_sum: float,
                        deadline: float) -> np.ndarray:
    """Mass‑transfer SA that pushes mass away from indices dominating the max entry."""
    n = start_seq.shape[0]
    seq = start_seq.copy()
    conv = linear_convolution(seq)
    cur_max = conv.max()
    best_seq = seq.copy()
    best_max = cur_max

    T0 = max(0.1, (cur_max - 1.0) * 0.6)
    T = T0
    decay = 0.9995
    base_eps = target_sum / n * 0.025

    while time.time() < deadline:
        # progress report
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.8f}")

        # pick a lag that is (almost) maximal
        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

        # donor – pick an index that contributes most to this lag
        i_low = max(0, k - (n - 1))
        i_high = min(n - 1, k)
        idx_range = np.arange(i_low, i_high + 1, dtype=int)
        contrib = seq[idx_range] * seq[k - idx_range]
        total = contrib.sum()
        if total > 0.0:
            probs = contrib / total
            i = int(np.random.choice(idx_range, p=probs))
        else:
            i = random.randrange(n)

        # recipient – any other index
        j = random.randrange(n - 1)
        if j >= i:
            j += 1

        if seq[i] <= 0.0:
            continue

        eps = min(base_eps * (T / T0), seq[i] * 0.5)
        delta = random.random() * eps
        if delta <= 0.0:
            continue

        # ----- exact O(n) convolution update (linear + quadratic terms) -----
        new_conv = conv.copy()
        # linear part: subtract contribution of i, add for j
        new_conv[i : i + n] -= 2.0 * delta * seq
        new_conv[j : j + n] += 2.0 * delta * seq
        # quadratic self‑terms
        ii = 2 * i
        if ii < new_conv.size:
            new_conv[ii] += delta * delta
        jj = 2 * j
        if jj < new_conv.size:
            new_conv[jj] += delta * delta
        ij = i + j
        if ij < new_conv.size:
            new_conv[ij] -= 2.0 * delta * delta
        # numerical safety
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
            T = T0 * 0.2  # gentle reheating

    return best_seq


# ----------------------------------------------------------------------
# Tiny hill‑climber (single‑mass transfers)
# ----------------------------------------------------------------------
def hill_climb(seq: np.ndarray,
               target_sum: float,
               deadline: float) -> np.ndarray:
    """Fine‑grained hill climbing with tiny mass moves."""
    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(best_seq).max()
    eps = 0.0015 * target_sum / n

    while time.time() < deadline:
        i, j = np.random.randint(0, n, size=2)
        if i == j or best_seq[i] < eps:
            continue
        cand = best_seq.copy()
        cand[i] -= eps
        cand[j] += eps
        cur = linear_convolution(cand).max()
        if cur < best_max - 1e-12:
            best_max = cur
            best_seq = cand
            print(f"[HC] new best max={best_max:.8f}")

    return best_seq


# ----------------------------------------------------------------------
# Helper to normalise a raw vector and possibly update the global best.
# ----------------------------------------------------------------------
def update_best(cand_raw, target_sum, best_seq, best_val, label):
    """Normalise `cand_raw` onto the simplex and keep it if it improves."""
    cand = np.asarray(cand_raw, dtype=float)
    total = cand.sum()
    if total <= 0.0:
        return best_seq, best_val
    cand = cand * (target_sum / total)
    cur_max = linear_convolution(cand).max()
    if cur_max < best_val - 1e-12:
        best_val = cur_max
        best_seq = cand.copy()
        print(f"[{label}] new best max={best_val:.8f}")
    return best_seq, best_val


# ----------------------------------------------------------------------
# Random analytic shape generator (used in Phase‑0)
# ----------------------------------------------------------------------
def generate_random_shapes(n, target_sum, rng, count=120):
    """Yield a number of randomly parametrised analytic candidates."""
    x = np.arange(n, dtype=float) + 0.5
    max_dist = (n - 1) / 2.0
    for _ in range(count):
        # --- beta‑like shape -------------------------------------------------
        a = rng.uniform(0.1, 4.5)
        b = rng.uniform(0.1, 4.5)
        cand = (x ** a) * ((n + 0.5 - x) ** b)
        yield cand, f"beta a={a:.2f} b={b:.2f}"

        # --- exponential valley ------------------------------------------------
        gamma = rng.uniform(3e-4, 3e-3)
        dist = np.abs(np.arange(n) - max_dist)
        cand = np.exp(-gamma * (max_dist - dist))
        yield cand, f"valley γ={gamma:.5f}"

        # --- cosine power ----------------------------------------------------
        p = rng.uniform(0.3, 4.0)
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        yield cand, f"cos^p p={p:.2f}"

        # --- random gamma ----------------------------------------------------
        shape = rng.uniform(0.1, 5.0)
        cand = rng.gamma(shape, size=n)
        yield cand, f"gamma shape={shape:.2f}"

        # --- Dirichlet‑like (Gamma) -----------------------------------------
        alpha = rng.uniform(0.2, 2.0)
        cand = rng.gamma(alpha, size=n)
        yield cand, f"dirichlet α={alpha:.2f}"


# ----------------------------------------------------------------------
# Build a sparse Toeplitz matrix that maps b → conv(f, b)
# ----------------------------------------------------------------------
def build_convolution_matrix(f: np.ndarray):
    """Return A (2n‑1)×n where conv(f,b) = A·b."""
    n = f.shape[0]
    # row indices i+j for every i,j
    i = np.arange(n, dtype=np.int32)
    j = np.arange(n, dtype=np.int32)
    rows = (i[:, None] + j[None, :]).ravel()
    cols = np.tile(j, n)
    data = np.repeat(f, n)
    A = sp.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n), dtype=np.float64)
    return A


# ----------------------------------------------------------------------
# Linear‑programming refinement (optional, uses SciPy highs)
# ----------------------------------------------------------------------
def lp_refine(seq: np.ndarray,
              target_sum: float,
              deadline: float,
              mix_factor: float = 0.18,
              max_outer: int = 3):
    """Iteratively improve `seq` by solving the LP described in the paper."""
    if not SCIPY_AVAILABLE:
        return seq, linear_convolution(seq).max()

    n = seq.shape[0]
    best_seq = seq.copy()
    best_max = linear_convolution(seq).max()

    for outer in range(max_outer):
        if time.time() >= deadline:
            break
        M = best_max
        # Build constraint matrix for the current f = best_seq
        A = build_convolution_matrix(best_seq)
        b_ub = np.full(2 * n - 1, M, dtype=np.float64)
        c = -np.ones(n, dtype=np.float64)  # maximise sum(b)  <=> minimise -sum(b)

        # Solve LP
        res = linprog(c, A_ub=A, b_ub=b_ub,
                      bounds=(0, None), method='highs',
                      options={'presolve': True, 'time_limit': max(0, deadline - time.time())})
        if not res.success:
            print("[LP] optimisation failed – exiting LP phase")
            break
        b_opt = res.x
        if b_opt.sum() == 0.0:
            print("[LP] trivial solution – stop")
            break

        # Scale to the required L1 norm and mix
        b_scaled = b_opt * (target_sum / b_opt.sum())
        seq_new = (1.0 - mix_factor) * best_seq + mix_factor * b_scaled
        seq_new = simplex_projection(seq_new, target_sum)

        cur_max = linear_convolution(seq_new).max()
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = seq_new.copy()
            print(f"[LP] new best max={best_max:.8f}")
        else:
            # No improvement – stop early
            break

    return best_seq, best_max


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
    deadline = start_time + budget_s - 0.5       # small safety margin

    # --------------------------------------------------------------
    # Problem size
    # --------------------------------------------------------------
    prev_seq = None
    if "height_sequence_1" in globals():
        prev_seq = np.asarray(globals()["height_sequence_1"], dtype=float)

    base_n = 2500
    if prev_seq is not None:
        # increase size by ~20 % to give more freedom, but cap at 4000
        n = min(4000, max(base_n, int(prev_seq.size * 1.20)))
    else:
        n = base_n

    target_sum = math.sqrt(2.0 * n)          # required L¹‑norm (any scaling works)

    best_seq = None
    best_val = float("inf")

    # --------------------------------------------------------------
    # Phase 0 – analytic families + random seeds
    # --------------------------------------------------------------
    # uniform baseline
    best_seq, best_val = update_best(
        np.full(n, target_sum / n), target_sum, best_seq, best_val, "uniform"
    )

    # interpolate previous best if it exists
    if prev_seq is not None:
        if prev_seq.size != n:
            xs_old = np.linspace(0.0, 1.0, prev_seq.size, endpoint=False)
            xs_new = np.linspace(0.0, 1.0, n, endpoint=False)
            cand = np.interp(xs_new, xs_old, prev_seq)
        else:
            cand = prev_seq.copy()
        best_seq, best_val = update_best(cand, target_sum, best_seq, best_val,
                                        "prev_interpolated")
        best_seq, best_val = update_best(np.sort(cand)[::-1], target_sum,
                                        best_seq, best_val, "prev_sorted_desc")

    # generate a plethora of random analytic shapes
    rng = np.random.default_rng(seed + 999)
    for cand, label in generate_random_shapes(n, target_sum, rng, count=30):
        best_seq, best_val = update_best(cand, target_sum, best_seq, best_val, label)

    # a few plain random draws
    for i in range(8):
        cand = rng.random(n) ** rng.uniform(0.5, 2.0)   # power‑biased uniform
        best_seq, best_val = update_best(cand, target_sum, best_seq, best_val,
                                        f"randpow{i}")

    # --------------------------------------------------------------
    # Phase 1 – multi‑restart projected gradient + sub‑gradient
    # --------------------------------------------------------------
    while True:
        remaining = deadline - time.time()
        if remaining < 45.0:   # reserve time for later phases
            break

        # Choose a start point
        if best_seq is not None and random.random() < 0.4:
            start = best_seq + 0.04 * (target_sum / n) * np.random.randn(n)
        else:
            shape = random.choice([0.12, 0.35, 0.7, 1.4, 2.5])
            start = np.random.gamma(shape, size=n)

        slice_deadline = time.time() + min(32.0, remaining - 12.0)

        seq_gd, max_gd = gradient_descent(
            start,
            target_sum,
            slice_deadline,
            max_iters=250000,
            beta_start=2.0,
            beta_end=8000.0,
            alpha0=0.7,
            mu=0.96,
        )
        best_seq, best_val = update_best(seq_gd, target_sum, best_seq,
                                         best_val, "gd")

        seq_sub, max_sub = subgradient_refine(
            seq_gd,
            target_sum,
            slice_deadline,
            max_iters=18000,
            alpha0=0.45,
        )
        best_seq, best_val = update_best(seq_sub, target_sum, best_seq,
                                         best_val, "sub")

    # --------------------------------------------------------------
    # Phase 2 – optional linear‑programming refinement
    # --------------------------------------------------------------
    remaining = deadline - time.time()
    if remaining > 30.0 and SCIPY_AVAILABLE:
        best_seq = simplex_projection(best_seq, target_sum)
        seq_lp, max_lp = lp_refine(best_seq, target_sum, deadline,
                                   mix_factor=0.18, max_outer=3)
        best_seq, best_val = update_best(seq_lp, target_sum, best_seq,
                                         best_val, "lp")
    else:
        print("[LP] Skipped (insufficient time or SciPy missing)")

    # --------------------------------------------------------------
    # Phase 3 – targeted simulated annealing (major time consumer)
    # --------------------------------------------------------------
    remaining = deadline - time.time()
    if remaining > 12.0:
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
    remaining = deadline - time.time()
    if remaining > 5.0:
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