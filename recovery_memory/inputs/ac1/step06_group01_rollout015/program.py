"""
Propose a non‑negative step‑height sequence that minimises the peak
self‑convolution (i.e. the value returned by evaluate_sequence).

The algorithm proceeds in three stages:

1. **LP‑based shape optimisation** (small problem size).  Starting from
   a uniform distribution we repeatedly solve a linear programme that
   maximises the total mass while keeping the self‑convolution bounded
   by the current peak.  The solution is scaled back to the required
   ℓ¹‑norm and mixed with the current vector.  This quickly drives mass
   towards the edges and yields a very good “valley” shape.

2. **Fine tuning with projected (smooth) gradient descent, sub‑gradient
   descent and a targeted simulated‑annealing / hill‑climbing pass** on
   the full‑size problem (default length 2500).  All updates project the
   vector onto the simplex {x ≥ 0, Σx = √(2 n)}.

3. The best sequence found is stored in the global variable
   ``height_sequence_1`` and returned.

The routine respects the supplied time budget (default 1000 s) and never
exceeds it.
"""

import math, random, time
import numpy as np

# ----------------------------------------------------------------------
# Optional SciPy imports (for the LP phase)
# ----------------------------------------------------------------------
try:
    from scipy.optimize import linprog
    from scipy.linalg import toeplitz
except Exception:          # pragma: no cover
    linprog = None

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
    rho = np.nonzero(u - cssv / np.arange(1, n + 1) > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Fast self‑convolution via real FFT (full length 2n‑1)
# ----------------------------------------------------------------------
def linear_convolution(seq: np.ndarray) -> np.ndarray:
    """Full linear convolution of seq with itself using real FFT."""
    n = seq.shape[0]
    m = 2 * n
    fx = np.fft.rfft(seq, n=m)
    conv = np.fft.irfft(fx * fx, n=m)
    return conv[: 2 * n - 1]


# ----------------------------------------------------------------------
# Gradient of a smooth log‑sum‑exp surrogate for the max‑convolution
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
    # convolution rev * w via FFT
    L = 1
    while L < rev.size + w.size - 1:
        L <<= 1
    rev_f = np.fft.rfft(rev, n=L)
    w_f = np.fft.rfft(w, n=L)
    tmp = np.fft.irfft(rev_f * w_f, n=L)
    grad = 2.0 * tmp[n - 1 : n - 1 + n]
    return grad


# ----------------------------------------------------------------------
# Projected gradient descent on the smooth surrogate
# ----------------------------------------------------------------------
def gradient_descent(init_seq: np.ndarray,
                    target_sum: float,
                    deadline: float,
                    max_iters: int = 200000,
                    beta_start: float = 2.0,
                    beta_end: float = 5000.0,
                    alpha0: float = 0.6,
                    mu: float = 0.98):
    """Projected gradient descent on a smooth approximation of max‑convolution."""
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
# Sub‑gradient descent directly on the exact max‑convolution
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
# Targeted simulated‑annealing with fast O(n) convolution updates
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
# Tiny mass‑transfer hill climber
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
# LP‑based improvement on a *small* problem (optional)
# ----------------------------------------------------------------------
def lp_improve(f: np.ndarray,
               target_sum: float,
               deadline: float,
               max_iter: int = 30,
               mix_factor: float = 0.6):
    """
    Repeatedly solve   max Σ b_j   subject to   b ≥ 0, (f * b)_k ≤ M,
    where M = max(f*f).  The solution is scaled to the required ℓ¹‑norm
    and mixed with f.  Returns the best vector found.
    """
    if linprog is None:               # pragma: no cover
        return f, linear_convolution(f).max()

    n = f.shape[0]
    best_f = f.copy()
    best_val = linear_convolution(f).max()
    t = mix_factor

    for it in range(1, max_iter + 1):
        if time.time() >= deadline:
            break

        M = linear_convolution(f).max()
        # Build convolution matrix A (size (2n‑1) × n)
        c_vec = np.concatenate([f, np.zeros(n - 1)])
        r_vec = np.concatenate([np.array([f[0]]), np.zeros(n - 1)])
        A = toeplitz(c_vec, r_vec)

        # Linear programme: maximise Σ b_j  ⇔ minimise –Σ b_j
        lp_res = linprog(c=-np.ones(n),
                         A_ub=A,
                         b_ub=np.full(2 * n - 1, M),
                         bounds=[(0, None)] * n,
                         method='highs',
                         options={'presolve': True,
                                  'time_limit': max(1.0, deadline - time.time())})
        if not lp_res.success or lp_res.x is None:
            break

        b0 = lp_res.x
        sum_b0 = b0.sum()
        if sum_b0 <= 0:
            break
        # Scale to the required ℓ¹‑norm (scaling preserves the ≤ M constraints)
        b = b0 * (target_sum / sum_b0)

        # Convex mixture and projection (projection mainly for numerical noise)
        f = simplex_projection((1 - t) * f + t * b, target_sum)
        cur_val = linear_convolution(f).max()
        if cur_val < best_val:
            best_val = cur_val
            best_f = f.copy()
            print(f"[LP] iter {it} new best max={best_val:.8f}")

        t = max(0.1, t * 0.95)   # slowly reduce the mixing rate

    return best_f, best_val


# ----------------------------------------------------------------------
# Main optimisation entry point.
# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: float = 1000.0, **kwargs):
    """
    Search for a non‑negative step‑height sequence that minimises
    evaluate_sequence.  The routine respects the given time budget (default 1000 s)
    and returns the best sequence found.
    """
    np.random.seed(seed)
    random.seed(seed)

    start_time = time.time()
    deadline = start_time + budget_s - 0.2          # safety margin

    # --------------------------------------------------------------
    # Problem size
    # --------------------------------------------------------------
    if "height_sequence_1" in globals():
        prev = np.asarray(globals()["height_sequence_1"], dtype=float)
        n_large = max(2500, int(prev.size))
    else:
        n_large = 2500
    target_sum_large = math.sqrt(2.0 * n_large)

    # small problem for the LP phase
    n_small = min(800, max(200, n_large // 3))
    target_sum_small = math.sqrt(2.0 * n_small)

    # ------------------------------------------------------------------
    # Phase 0 – LP‑based shape construction (if SciPy is available)
    # ------------------------------------------------------------------
    f_small = np.full(n_small, target_sum_small / n_small)  # uniform start

    if linprog is not None:
        phase0_deadline = min(deadline - 200, time.time() + 180)
        if phase0_deadline > time.time():
            print("[Phase0] LP improvement (small problem) start")
            f_small, _ = lp_improve(f_small,
                                    target_sum_small,
                                    phase0_deadline,
                                    max_iter=30,
                                    mix_factor=0.6)
            print("[Phase0] LP phase completed")

    # Upsample to the full size
    xs_small = np.linspace(0.0, 1.0, n_small, endpoint=False)
    xs_large = np.linspace(0.0, 1.0, n_large, endpoint=False)
    f_large = np.interp(xs_large, xs_small, f_small)
    f_large = np.maximum(f_large, 0.0)
    f_large = simplex_projection(f_large, target_sum_large)

    best_seq = f_large.copy()
    best_val = linear_convolution(best_seq).max()
    print(f"[Init] initial max={best_val:.8f}")

    # --------------------------------------------------------------
    # Phase 1 – projected gradient descent + sub‑gradient refinement
    # --------------------------------------------------------------
    remaining = deadline - time.time()
    phase1_cut = min(remaining * 0.35, 250.0)   # give at most ~250 s
    phase1_deadline = time.time() + phase1_cut

    while time.time() < phase1_deadline:
        # Randomised start (sometimes jitter around the current best)
        if random.random() < 0.4:
            start = best_seq + 0.02 * (target_sum_large / n_large) * np.random.randn(n_large)
        else:
            start = np.random.gamma(0.3, size=n_large)
        start = np.maximum(start, 0.0)

        # Gradient descent on the smooth surrogate
        seq_gd, max_gd = gradient_descent(start,
                                          target_sum_large,
                                          phase1_deadline,
                                          max_iters=150000,
                                          beta_start=2.0,
                                          beta_end=6000.0,
                                          alpha0=0.7,
                                          mu=0.97)
        if max_gd < best_val:
            best_val = max_gd
            best_seq = seq_gd.copy()
            print(f"[GD] new best max={best_val:.8f}")

        # Sub‑gradient refinement
        seq_sub, max_sub = subgradient_refine(seq_gd,
                                              target_sum_large,
                                              phase1_deadline,
                                              max_iters=8000,
                                              alpha0=0.45)
        if max_sub < best_val:
            best_val = max_sub
            best_seq = seq_sub.copy()
            print(f"[SUB] new best max={best_val:.8f}")

    # --------------------------------------------------------------
    # Phase 2 – targeted simulated annealing
    # --------------------------------------------------------------
    if time.time() < deadline - 30:
        # small jitter before SA
        jitter = 0.005 * (target_sum_large / n_large) * np.random.randn(n_large)
        sa_start = simplex_projection(np.maximum(best_seq + jitter, 0.0), target_sum_large)
        seq_sa = simulated_annealing(sa_start, target_sum_large, deadline)
        max_sa = linear_convolution(seq_sa).max()
        if max_sa < best_val:
            best_val = max_sa
            best_seq = seq_sa.copy()
            print(f"[SA] new best max={best_val:.8f}")

    # --------------------------------------------------------------
    # Phase 3 – cheap hill‑climber
    # --------------------------------------------------------------
    if time.time() < deadline - 5:
        seq_hc = hill_climb(best_seq, target_sum_large, deadline)
        max_hc = linear_convolution(seq_hc).max()
        if max_hc < best_val:
            best_val = max_hc
            best_seq = seq_hc.copy()
            print(f"[HC] new best max={best_val:.8f}")

    # --------------------------------------------------------------
    # Final projection and return
    # --------------------------------------------------------------
    best_seq = simplex_projection(best_seq, target_sum_large)
    final_max = linear_convolution(best_seq).max()
    print(f"Search finished – best max={final_max:.8f}, length={len(best_seq)}")

    # make the result available for the next run
    globals()["height_sequence_1"] = best_seq.tolist()

    # optionally report the exact evaluate_sequence value (if available)
    try:
        val = evaluate_sequence(best_seq.tolist())
        print(f"evaluate_sequence gives {val:.8f}")
    except Exception:      # pragma: no cover
        pass

    return best_seq.tolist()