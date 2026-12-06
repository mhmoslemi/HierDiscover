import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt

# --------------------------------------------------------------
# 1.  Projection onto the capped simplex {0≤x≤1, Σx = s}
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


# --------------------------------------------------------------
# 2.  Correlation and C₅ evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ]) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C₅ for the discretised step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# --------------------------------------------------------------
# 3.  Random binary feasible vector
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# --------------------------------------------------------------
# 4.  Smooth‑max (β·log‑sum‑exp) and its gradient
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


def smooth_max_grad(x: np.ndarray, beta: float) -> np.ndarray:
    """Gradient of the smooth‑max w.r.t. x (exact formula)."""
    n = x.shape[0]
    m = mismatches(x)                     # length 2·n‑1
    # soft‑max weights
    z = np.max(beta * m)
    w = np.exp(beta * m - z)
    w = w / w.sum()                       # shape (2·n‑1,)

    # convolution to obtain Σℓ wℓ h_{i‑ℓ} and Σℓ wℓ h_{i+ℓ}
    conv1 = np.convolve(x, w, mode='full')
    conv2 = np.convolve(x, w[::-1], mode='full')
    offset = len(w) - 1                    # 2·n‑2
    term1 = conv1[offset:offset + n]       # Σ wℓ h_{i‑ℓ}
    term2 = conv2[offset:offset + n]       # Σ wℓ h_{i+ℓ}
    grad = 1.0 - term1 - term2
    return grad


# --------------------------------------------------------------
# 5.  Projected gradient descent on the smooth‑max objective
def smooth_max_optimize(
        h: np.ndarray,
        cur_val: float,
        budget_sec: float,
        rng: np.random.RandomState) -> (np.ndarray, float):
    """Back‑tracking projected gradient descent on the smooth‑max."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    start = time.time()
    # a schedule of increasingly sharp β values
    betas = [30.0, 150.0, 800.0, 3000.0, 9000.0]

    for beta in betas:
        # give each β roughly the same amount of time
        beta_budget = budget_sec * 0.2
        while time.time() - start < budget_sec and time.time() - start < beta_budget:
            grad = smooth_max_grad(cur_h, beta)

            # simple back‑tracking line‑search
            step = 0.8
            for _ in range(12):
                trial = proj_capsimplex(cur_h - step * grad, target_sum)
                val = compute_c5(trial)
                if val < cur_val - 1e-12:
                    cur_h, cur_val = trial, val
                    if val < best_val:
                        best_h, best_val = trial.copy(), val
                    step *= 1.15        # try a slightly larger step next time
                    break
                else:
                    step *= 0.5
            else:                       # no improvement possible
                break

            # stop early if step becomes tiny
            if step < 1e-7:
                break

        # if we have already spent the whole budget, abort
        if time.time() - start >= budget_sec:
            break

    return best_h, best_val


# --------------------------------------------------------------
# 6.  Greedy gradient‑flow optimiser (exact line‑search on a source/destination pair)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    pad_len = n

    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        worst_idx = int(np.argmax(m))
        worst_shift = worst_idx - (n - 1)

        # gradient of the current worst shift
        if worst_shift >= 0:
            h_plus = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus = np.concatenate([np.zeros(s), cur_h[:n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus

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

        # exact line‑search for the pair (src,dst)
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        src_vec = pad[src + 1: src + 2 * n]
        dst_vec = pad[dst + 1: dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]
        dst_sum = dst_vec + dst_vec[::-1]

        slope = src_sum - dst_sum

        b_star = m[worst_idx]
        s_star = slope[worst_idx]            # ≤ 0
        cand = [0.0, max_transfer]

        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]     # negative
            inter = numer / denom
            good = (inter > 0.0) & (inter < max_transfer)
            cand.extend(inter[good].tolist())

        cand = np.unique(np.array(cand))
        new_vals = np.max(m[None, :] + slope[None, :] * cand[:, None], axis=1)
        idx_best = np.argmin(new_vals)
        new_val = new_vals[idx_best]
        delta = cand[idx_best]

        if new_val < cur_val - 1e-12:
            cur_h[src] -= delta
            cur_h[dst] += delta
            cur_val = new_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
        else:
            # cheap random two‑point try as a fallback
            for _ in range(5):
                i, j = rng.randint(n, size=2)
                if i == j:
                    continue
                mx = min(cur_h[i], 1.0 - cur_h[j])
                if mx <= 0.0:
                    continue
                d = rng.rand() * mx
                trial = cur_h.copy()
                trial[i] -= d
                trial[j] += d
                val = compute_c5(trial)
                if val < cur_val - 1e-12:
                    cur_h, cur_val = trial, val
                    if val < best_val:
                        best_h, best_val = trial.copy(), val
                    break

        # occasional re‑projection for numerical stability
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# --------------------------------------------------------------
# 7.  Simple random two‑point hill‑climb (fine polishing)
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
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


# --------------------------------------------------------------
# 8.  Linear‑programming refinement (local linearisation of the max)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              k_worst: int = 80) -> (np.ndarray, float):
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)
        worst_idx = np.argsort(-m)[:k_worst]

        rows = []
        rhs = []
        for idx in worst_idx:
            shift = idx - (n - 1)
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                g[:n - shift] -= cur_h[shift:]
                g[shift:] -= cur_h[:n - shift]
            else:
                s = -shift
                g[s:] -= cur_h[:n - s]
                g[:n - s] -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])

        A_ub = np.vstack(rows)
        b_ub = np.array(rhs, dtype=np.float64)

        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))

        c = np.concatenate([np.zeros(n), np.array([1.0])])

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


# --------------------------------------------------------------
# 9.  Helper – generate an m‑sequence (binary LFSR) of length 2ᵐ‑1
def generate_m_sequence(m: int, taps: list) -> np.ndarray:
    """Return a binary m‑sequence of length 2ᵐ‑1 (values 0 / 1)."""
    L = (1 << m) - 1
    state = (1 << m) - 1          # all‑one seed
    seq = np.empty(L, dtype=np.float64)
    for i in range(L):
        out = state & 1
        seq[i] = out
        fb = 0
        for t in taps:
            fb ^= (state >> (t - 1)) & 1
        state = (state >> 1) | (fb << (m - 1))
    return seq


# --------------------------------------------------------------
# 10. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) beats the target
    bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------
    # 10.1 discretisation (larger n gives more flexibility)
    if budget_s > 600:
        n = 1000
    elif budget_s > 300:
        n = 900
    else:
        n = 800
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # --------------------------------------------------
    # 10.2 initialise from the supplied construction (if any)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------
    # 10.3 deterministic alternative starts
    candidates = [best_h]

    # Thue–Morse (0/1) sequence
    thue = np.fromiter((bin(i).count('1') % 2 for i in range(n)), dtype=np.float64)
    thue = proj_capsimplex(thue, target_sum)
    candidates.append(thue)

    # m‑sequence (degree 10, taps for x⁽¹⁰⁾+x³+1)
    mseq = generate_m_sequence(10, [10, 3])
    if len(mseq) >= n:
        mseq = mseq[:n]
    else:
        repeats = (n + len(mseq) - 1) // len(mseq)
        mseq = np.tile(mseq, repeats)[:n]
    mseq = proj_capsimplex(mseq, target_sum)
    candidates.append(mseq)

    # a few random binary vectors
    for _ in range(5):
        candidates.append(random_binary_vector(n, target_sum, rng))

    # evaluate the raw candidates
    for h in candidates:
        val = compute_c5(h)
        if val < best_c5:
            best_h, best_c5 = h.copy(), val

    # --------------------------------------------------
    # 10.4 quick smooth‑max optimisation on each candidate
    elapsed = time.time() - start
    remaining = budget_s - elapsed
    if remaining > 30.0:
        phase_budget = remaining * 0.2
        per_candidate = phase_budget / max(1, len(candidates))
        for h in candidates:
            cur_val = compute_c5(h)
            h_opt, val_opt = smooth_max_optimize(h, cur_val, per_candidate, rng)
            if val_opt < best_c5:
                best_h, best_c5 = h_opt.copy(), val_opt

    elapsed = time.time() - start
    remaining = budget_s - elapsed

    # --------------------------------------------------
    # 10.5 extended gradient‑flow optimisation (most of the remaining time)
    if remaining > 60.0:
        flow_budget = remaining * 0.45
        best_h, best_c5 = gradient_flow_optimize(best_h, best_c5, flow_budget, rng)

    elapsed = time.time() - start
    remaining = budget_s - elapsed

    # --------------------------------------------------
    # 10.6 LP refinement with a larger set of worst shifts
    if remaining > 30.0:
        lp_budget = remaining * 0.4
        # use up to 200 worst shifts (more constraints → stronger move)
        best_h, best_c5 = lp_refine(best_h, best_c5, lp_budget, rng, k_worst=200)

    elapsed = time.time() - start
    remaining = budget_s - elapsed

    # --------------------------------------------------
    # 10.7 final fine‑grained random polishing
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h, best_c5, remaining, rng)

    # --------------------------------------------------
    # 10.8 final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # early stop if we have already crossed the target bound
    if final_c5 <= 0.38080:
        return best_h, final_c5, n

    # --------------------------------------------------
    return best_h, final_c5, n