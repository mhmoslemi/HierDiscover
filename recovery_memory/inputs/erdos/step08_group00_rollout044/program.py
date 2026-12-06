import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σ x = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s}."""
    lo = -np.max(v) - 1.0
    hi =  np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) / 2.0
        x = np.clip(v - lam, 0.0, 1.0)
        if x.sum() > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) / 2.0, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2. FFT‑based full correlation  (length = len(a)+len(b)-1)
def _next_pow2(x: int) -> int:
    """Small utility – next power of two ≥ x."""
    return 1 << ((x - 1).bit_length())


def full_corr_fft(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Full correlation of a and b (zero‑padded) using FFT.
    Returns  c[k] = Σ_i a[i]·b[i+k]  for k = -(len(b)-1)…+(len(a)-1).
    """
    n = len(a)
    m = len(b)
    N = _next_pow2(n + m - 1)
    A = np.fft.rfft(a, N)
    B = np.fft.rfft(b[::-1], N)          # reverse b for correlation
    conv = np.fft.irfft(A * B, N)[: n + m - 1]
    return conv


# ----------------------------------------------------------------------
# 3. Mismatches m(ℓ) = Σ_i h_i·(1‑h_{i+ℓ})
def mismatches_fft(h: np.ndarray) -> np.ndarray:
    """Return the vector of mismatches for all integer shifts."""
    return full_corr_fft(h, 1.0 - h)


def compute_c5(h: np.ndarray) -> float:
    """Exact C₅ for the discretised step‑function (naïve O(n²) – used only at the end)."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(np.correlate(h, 1.0 - h, mode='full')) * dx


def compute_c5_fft(h: np.ndarray) -> float:
    """Fast C₅ using the FFT version of mismatches."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches_fft(h)) * dx


# ----------------------------------------------------------------------
# 4. Smooth‑max (log‑sum‑exp) optimiser
def smooth_max_optimize(
    h0: np.ndarray,
    target_sum: int,
    budget_sec: float,
    rng: np.random.RandomState,
    beta_list=None,
) -> (np.ndarray, float):
    """
    Gradient descent on the smooth approximation
          fβ(h) = (1/β)·log Σℓ exp(β·mℓ(h)),
    where mℓ are the mismatches.
    The gradient is
          ∇fβ = Σℓ wℓ·(1‑h_{·+ℓ}‑h_{·‑ℓ}),
    with wℓ ∝ exp(β·mℓ).
    """
    if beta_list is None:
        beta_list = [200.0, 500.0, 1_000.0, 2_000.0, 5_000.0, 10_000.0]

    n = h0.shape[0]
    dx = 2.0 / n
    cur_h = h0.copy()
    cur_m = mismatches_fft(cur_h)
    cur_val = np.max(cur_m) * dx
    best_h, best_val = cur_h.copy(), cur_val

    start = time.time()
    step = 0.05                     # initial (mass) step size

    # Main loop – progress through the list of β values.
    for beta in beta_list:
        while time.time() - start < budget_sec:
            # recompute mismatches (needed for weights)
            cur_m = mismatches_fft(cur_h)
            cur_val = np.max(cur_m) * dx

            # --- weights wℓ -------------------------------------------------
            # wℓ = exp(β·(mℓ‑max m))  (numerically stable)
            shift = cur_m - np.max(cur_m)              # ≤ 0
            exp_arg = beta * shift
            # avoid overflow/under‑flow
            exp_arg = np.clip(exp_arg, -800.0, 0.0)
            w = np.exp(exp_arg)
            w_sum = w.sum()
            if w_sum == 0.0:               # extreme under‑flow – fall back to a single hot shift
                w = np.zeros_like(w)
                w[np.argmax(cur_m)] = 1.0
                w_sum = 1.0
            w /= w_sum

            # --- gradient ---------------------------------------------------
            # grad = 1 - (w ⋆ h) - (w_rev ⋆ h)
            conv1 = full_corr_fft(w, cur_h)          # length = 3n‑2
            conv2 = full_corr_fft(w[::-1], cur_h)    # length = 3n‑2
            off = len(w) - 1                         # start index of the central n‑block
            grad = 1.0 - conv1[off:off + n] - conv2[off:off + n]

            # --- try a few step‑size scalings -------------------------------
            improved = False
            for fac in (1.0, 0.5, 0.25, 0.125):
                α = step * fac
                trial_h = proj_capsimplex(cur_h - α * grad, target_sum)
                trial_val = compute_c5_fft(trial_h)
                if trial_val < cur_val - 1e-12:
                    cur_h = trial_h
                    cur_val = trial_val
                    if trial_val < best_val:
                        best_h, best_val = trial_h.copy(), trial_val
                    step = min(step * 1.05, 0.5)   # gently increase step
                    improved = True
                    break
            if not improved:
                step *= 0.5                       # shrink step if no progress
                if step < 1e-6:                    # step too small → give up on this β
                    break
        # after exhausting the budget for this β we continue with the next one
        if time.time() - start >= budget_sec:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 5. The original (already‑provided) optimisation primitives
# ----------------------------------------------------------------------
def mismatches(h: np.ndarray) -> np.ndarray:
    """Legacy version – kept for compatibility."""
    return np.correlate(h, 1.0 - h, mode='full')


def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly move mass from the point with the largest positive gradient
    (for the worst shift) to the point with the most negative gradient.
    For the selected (src,dst) pair the analytically optimal transfer δ
    is evaluated exactly.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    pad_len = n                # length of zero padding on each side

    while time.time() - t0 < budget_sec:
        # ---- current mismatches and the worst shift -----------------
        m = mismatches(cur_h)                     # length 2·n‑1
        worst_idx = int(np.argmax(m))             # index in [0,2·n‑2]
        worst_shift = worst_idx - (n - 1)          # true integer ℓ∗

        # ---- sub‑gradient of the worst shift -----------------------
        if worst_shift >= 0:
            h_plus  = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])   # i+ℓ = i‑s
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])      # i‑ℓ = i+s
        grad = 1.0 - h_plus - h_minus                # shape (n,)

        # ---- candidate source / destination -------------------------
        src_mask = (grad > 1e-12) & (cur_h > 1e-12)
        dst_mask = (grad < -1e-12) & (cur_h < 1.0 - 1e-12)

        if not src_mask.any() or not dst_mask.any():
            break

        src_candidates = np.where(src_mask)[0]
        dst_candidates = np.where(dst_mask)[0]

        src = src_candidates[np.argmax(grad[src_candidates])]
        dst = dst_candidates[np.argmin(grad[dst_candidates])]

        max_transfer = min(cur_h[src], 1.0 - cur_h[dst])
        if max_transfer <= 0.0:
            break

        # ---- exact line‑search for (src,dst) -----------------------
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        src_vec = pad[src + 1 : src + 2 * n]       # h_{src+ℓ}
        dst_vec = pad[dst + 1 : dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]          # h_{src+ℓ}+h_{src‑ℓ}
        dst_sum = dst_vec + dst_vec[::-1]

        slope = src_sum - dst_sum                  # shape (2·n‑1,)

        b_star = m[worst_idx]                     # current worst value
        s_star = slope[worst_idx]                  # its slope (≤0)

        cand = [0.0, max_transfer]

        # points where another shift overtakes the current worst one
        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]           # negative numbers
            inter = numer / denom
            good = (inter > 0.0) & (inter < max_transfer)
            cand.extend(inter[good].tolist())

        cand = np.unique(np.array(cand))
        new_vals = np.max(m[None, :] + slope[None, :] * cand[:, None], axis=1)
        idx_best = np.argmin(new_vals)
        new_val = new_vals[idx_best]
        delta = cand[idx_best]

        # ---- apply the move if it improves -------------------------
        if new_val < cur_val - 1e-12:
            cur_h[src] -= delta
            cur_h[dst] += delta
            cur_val = new_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
        else:
            # fallback: try a few random two‑point transfers (cheap)
            for _ in range(5):
                i, j = rng.randint(n, size=2)
                if i == j:
                    continue
                max_tr = min(cur_h[i], 1.0 - cur_h[j])
                if max_tr <= 0.0:
                    continue
                d = rng.rand() * max_tr
                trial = cur_h.copy()
                trial[i] -= d
                trial[j] += d
                val = compute_c5(trial)
                if val < cur_val - 1e-12:
                    cur_h, cur_val = trial, val
                    if val < best_val:
                        best_h, best_val = trial.copy(), val
                    break

        # occasional re‑projection to keep exact feasibility
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Very simple random move hill‑climb, useful for diversification."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    t0 = time.time()
    step = 0.25

    while time.time() - t0 < budget_sec:
        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        max_transfer = min(step, cur_h[i], 1.0 - cur_h[j])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer
        trial = cur_h.copy()
        trial[i] -= delta
        trial[j] += delta
        if rng.rand() < 0.001:
            trial = proj_capsimplex(trial, target_sum)
        val = compute_c5(trial)
        if val < cur_val - 1e-12:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.4, step * 1.03)
        else:
            step *= 0.97
    return best_h, best_val


def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    """Return a {0,1}‑vector of length n with exactly target_sum ones."""
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              k_worst: int = 80) -> (np.ndarray, float):
    """
    Repeatedly solve a small LP that linearises the max‑overlap
    around the current point and moves many coordinates at once.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        # take the k_worst shifts with largest mismatch (or all)
        worst_idx = np.argsort(-m)[:k_worst]

        rows = []
        rhs = []
        for idx in worst_idx:
            shift = idx - (n - 1)          # ℓ  (can be negative)
            # build the gradient vector g_i = 1 - h[i+ℓ] - h[i-ℓ]
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                # i+ℓ part
                g[:n - shift] -= cur_h[shift:]
                # i‑ℓ part
                g[shift:]   -= cur_h[:n - shift]
            else:
                s = -shift
                # i+ℓ = i‑s
                g[s:]       -= cur_h[:n - s]
                # i‑ℓ = i+s
                g[:n - s]   -= cur_h[s:]
            # row = [g , -1]  (the variable t has coefficient -1)
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])   # because we need  g·δ - t ≤ -mℓ

        A_ub = np.vstack(rows)                     # shape (k_worst , n+1)
        b_ub = np.array(rhs, dtype=np.float64)

        # equality: Σ δ_i = 0
        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        # bounds for δ_i (stay inside [0,1]) and free bound for t
        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))                # t

        c = np.concatenate([np.zeros(n), np.array([1.0])])   # minimise t

        # solve the LP – ‘highs’ finishes fast for our sizes
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True})

        if not res.success:
            break

        delta = res.x[:n]
        new_h = cur_h + delta
        new_h = np.clip(new_h, 0.0, 1.0)
        new_h = proj_capsimplex(new_h, target_sum)
        new_val = compute_c5(new_h)

        if new_val < cur_val - 1e-12:
            cur_h, cur_val = new_h, new_val
            if new_val < best_val:
                best_h, best_val = new_h.copy(), new_val
        else:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Main optimiser – returns (h, C5, n)
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) beats the target
    bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ----------------------------------------------------------
    # 6.1 discretisation – a finer grid when we have enough time
    if budget_s > 400:
        n = 1200
    else:
        n = 800
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # ----------------------------------------------------------
    # 6.2 initialise from the supplied construction (if any)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 6.3 a quick gradient‑flow warm‑up (helps escape a very bad start)
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 20.0:
        warm = min(15.0, remaining * 0.1)
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 warm,
                                                 rng)
        best_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 6.4 major optimisation – smooth‑max descent
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 60.0:
        sm_time = remaining * 0.5
        best_h, _ = smooth_max_optimize(best_h,
                                        target_sum,
                                        sm_time,
                                        rng)
        best_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 6.5 linear‑programming refinement (use *all* shifts)
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 20.0:
        lp_time = remaining * 0.4
        best_h, best_c5 = lp_refine(best_h,
                                    best_c5,
                                    lp_time,
                                    rng,
                                    k_worst=2 * n - 1)   # all ℓ
        best_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 6.6 final deterministic gradient‑flow (fine tuning)
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 15.0:
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 remaining,
                                                 rng)
        best_c5 = compute_c5(best_h)

    # ----------------------------------------------------------
    # 6.7 final random polishing
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h,
                                             best_c5,
                                             remaining,
                                             rng)

    # ----------------------------------------------------------
    # 6.8 final feasibility clean‑up and exact evaluation
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n