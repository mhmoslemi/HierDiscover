"""
Hybrid optimiser for the peak self‑convolution problem.
Phase 0 – load / initialise a feasible sequence.
Phase 1 – iterative LP descent: maximise L¹‑norm of a vector g under
          conv(f,g) ≤ M, mix a fraction of the scaled g back into f.
Phase 2 – short projected gradient + sub‑gradient passes.
Phase 3 – targeted simulated annealing and a tiny hill‑climber.
All updates stay on the simplex Σx = √(2·n), x ≥ 0.
"""
import math, random, time
import numpy as np

# ----------------------------------------------------------------------
# 0. Helper utilities
# ----------------------------------------------------------------------
def simplex_projection(v: np.ndarray, s: float) -> np.ndarray:
    """Project v onto the simplex {x≥0, Σx = s}."""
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


def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of seq with itself using a real FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# 1. Projected (momentum) gradient descent on smooth max‑approximation
# ----------------------------------------------------------------------
def surrogate_gradient(a: np.ndarray, beta: float, conv: np.ndarray = None) -> np.ndarray:
    """∇ ( (1/β)·log Σ_i exp(β·(a*a)_i) ) using FFT."""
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


def gradient_descent(init_seq: np.ndarray,
                    target_sum: float,
                    deadline: float,
                    max_iters: int = 200000,
                    beta_start: float = 2.0,
                    beta_end: float = 8000.0,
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
        direction -= direction.mean()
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
# 2. Sub‑gradient descent on the exact max‑convolution
# ----------------------------------------------------------------------
def subgradient_refine(init_seq: np.ndarray,
                       target_sum: float,
                       deadline: float,
                       max_iters: int = 12000,
                       alpha0: float = 0.4):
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
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()

    return best_seq, best_max


# ----------------------------------------------------------------------
# 3. Targeted simulated annealing (exact O(n) convolution updates)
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

    T0 = max(0.1, (cur_max - 1.0) * 0.5)
    T = T0
    decay = 0.9997
    base_eps = target_sum / n * 0.03

    while time.time() < deadline:
        if cur_max < best_max:
            best_max = cur_max
            best_seq = seq.copy()
            print(f"[SA] new best max={best_max:.8f}")

        max_idxs = np.where(conv >= cur_max - 1e-12)[0]
        k = int(random.choice(max_idxs))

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
# 4. Tiny hill‑climber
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
# 5. LP descent (new phase)
# ----------------------------------------------------------------------
def lp_descent(f: np.ndarray,
               target_sum: float,
               deadline: float,
               max_outer: int = 12,
               mix_factors = (0.2, 0.4, 0.6, 0.8)):
    """Iteratively improve f by solving max ∑g  s.t. conv(f,g) ≤ max(conv(f,f))."""
    try:
        from scipy.optimize import linprog
    except Exception as e:
        print("[LP] scipy.optimize.linprog not available – skipping LP phase")
        return f, linear_convolution(f).max()

    n = f.shape[0]
    best_seq = f.copy()
    best_val = linear_convolution(f).max()
    lp_iter = 0

    while time.time() < deadline - 2.0 and lp_iter < max_outer:
        conv_f = linear_convolution(best_seq)
        M = conv_f.max()
        # Build constraint matrix A (size (2n‑1) × n) with A_{k,j}=f_{k-j} if valid
        m = 2 * n - 1
        A = np.zeros((m, n), dtype=np.float64)
        for j in range(n):
            A[j:j + n, j] = best_seq
        # Solve LP
        c = -np.ones(n)                      # maximise ∑g
        b_ub = np.full(m, M, dtype=np.float64)
        bounds = [(0, None)] * n
        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True, 'time_limit': int(deadline - time.time())})
        if not res.success:
            print(f"[LP] iteration {lp_iter} failed: {res.message}")
            break
        g = res.x
        sum_g = g.sum()
        if sum_g <= 0:
            break
        # Scale g to the correct L¹‑norm
        g_scaled = g * (target_sum / sum_g)

        improved = False
        # Try a few mixing fractions
        for t in mix_factors:
            cand = (1 - t) * best_seq + t * g_scaled
            cand = simplex_projection(cand, target_sum)
            cur = linear_convolution(cand).max()
            if cur < best_val - 1e-12:
                best_val = cur
                best_seq = cand.copy()
                improved = True
                print(f"[LP] iter {lp_iter} t={t:.2f} new best max={best_val:.8f}")

        # If mixing did not help, try the scaled g itself
        if not improved:
            cand = g_scaled
            cand = simplex_projection(cand, target_sum)
            cur = linear_convolution(cand).max()
            if cur < best_val - 1e-12:
                best_val = cur
                best_seq = cand.copy()
                improved = True
                print(f"[LP] iter {lp_iter} direct new best max={best_val:.8f}")

        if not improved:
            # No progress → stop LP phase
            print("[LP] No improvement this iteration – terminating LP phase")
            break

        lp_iter += 1

    print(f"[LP] finished after {lp_iter} iterations – best max={best_val:.8f}")
    return best_seq, best_val


# ----------------------------------------------------------------------
# 6. Small helper to keep the global best candidate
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
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence minimising the peak
    self‑convolution.  The routine respects the given time budget and
    returns the best sequence it discovers.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2   # safety margin

    # ------------------------------------------------------------------
    # Problem size
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n = max(2500, int(prev.size))
    else:
        n = 2500
    target_sum = math.sqrt(2.0 * n)          # required L¹‑norm

    # ------------------------------------------------------------------
    # Initialise f
    # ------------------------------------------------------------------
    if "height_sequence_1" in globals():
        f = np.asarray(globals()["height_sequence_1"], dtype=float)
        if f.shape[0] != n:
            xs_old = np.linspace(0.0, 1.0, f.shape[0], endpoint=False)
            xs_new = np.linspace(0.0, 1.0, n, endpoint=False)
            f = np.interp(xs_new, xs_old, f)
        f = simplex_projection(f, target_sum)
    else:
        f = np.full(n, target_sum / n)

    best_seq = f.copy()
    best_val = linear_convolution(best_seq).max()
    print(f"[init] length={n}, initial max={best_val:.8f}")

    # ------------------------------------------------------------------
    # Phase 0 – analytic seeds (reuse from the reference implementation)
    # ------------------------------------------------------------------
    # uniform
    best_seq, best_val = update_best(
        np.full(n, target_sum / n), target_sum, best_seq, best_val, "uniform"
    )

    # a few beta‑type power families
    x = np.arange(n, dtype=float) + 0.5
    for a in np.linspace(0.2, 3.5, 12):
        for b in np.linspace(0.2, 3.5, 12):
            cand = (x ** a) * ((n + 0.5 - x) ** b)
            best_seq, best_val = update_best(
                cand, target_sum, best_seq, best_val, f"beta a={a:.2f} b={b:.2f}"
            )

    # valley shapes
    dist = np.abs(np.arange(n) - (n - 1) / 2)
    max_dist = (n - 1) / 2
    for gamma in np.linspace(5e-4, 2e-3, 8):
        cand = np.exp(-gamma * (max_dist - dist))
        best_seq, best_val = update_best(
            cand, target_sum, best_seq, best_val, f"valley γ={gamma:.5f}"
        )

    # cosine powers
    for p in np.linspace(0.5, 3.0, 9):
        cand = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1.0) ** p
        best_seq, best_val = update_best(
            cand, target_sum, best_seq, best_val, f"cos^p p={p:.2f}"
        )

    # random gamma draws
    for shape in [0.2, 0.5, 1.0, 2.0, 5.0]:
        cand = np.random.gamma(shape, size=n)
        best_seq, best_val = update_best(
            cand, target_sum, best_seq, best_val, f"gamma a={shape}"
        )
    for i in range(6):
        cand = np.random.rand(n)
        best_seq, best_val = update_best(
            cand, target_sum, best_seq, best_val, f"rand{i}"
        )
    # ------------------------------------------------------------------
    # Phase 1 – LP descent (the novel component)
    # ------------------------------------------------------------------
    if time.time() < deadline - 30.0:
        best_seq, best_val = lp_descent(best_seq, target_sum, deadline)

    # ------------------------------------------------------------------
    # Phase 2 – short projected gradient + sub‑gradient polish
    # ------------------------------------------------------------------
    if time.time() < deadline - 20.0:
        slice_deadline = time.time() + min(25.0, deadline - time.time() - 5.0)
        seq_gd, max_gd = gradient_descent(
            best_seq,
            target_sum,
            slice_deadline,
            max_iters=150000,
            beta_start=2.0,
            beta_end=8000.0,
            alpha0=0.6,
            mu=0.98,
        )
        best_seq, best_val = update_best(seq_gd, target_sum, best_seq, best_val, "gd")

        seq_sub, max_sub = subgradient_refine(
            best_seq,
            target_sum,
            deadline,
            max_iters=12000,
            alpha0=0.4,
        )
        best_seq, best_val = update_best(seq_sub, target_sum, best_seq, best_val, "sub")

    # ------------------------------------------------------------------
    # Phase 3 – targeted simulated annealing
    # ------------------------------------------------------------------
    if time.time() < deadline - 5.0:
        best_seq = simplex_projection(best_seq, target_sum)
        jitter = 0.002 * target_sum / n * np.random.randn(n)
        sa_start = np.maximum(best_seq + jitter, 0.0)
        sa_start = simplex_projection(sa_start, target_sum)

        seq_sa = simulated_annealing(sa_start, target_sum, deadline)
        best_seq, best_val = update_best(seq_sa, target_sum, best_seq, best_val, "sa")

    # ------------------------------------------------------------------
    # Phase 4 – final hill‑climber
    # ------------------------------------------------------------------
    if time.time() < deadline - 2.0:
        best_seq = simplex_projection(best_seq, target_sum)
        seq_hc = hill_climb(best_seq, target_sum, deadline)
        best_seq, best_val = update_best(seq_hc, target_sum, best_seq, best_val, "hc")

    # ------------------------------------------------------------------
    # Final projection and return
    # ------------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum)
    final_val = linear_convolution(best_seq).max()
    print(f"Search finished – final best max={final_val:.8f}, length={len(best_seq)}")

    globals()["height_sequence_1"] = best_seq.tolist()
    return best_seq.tolist()