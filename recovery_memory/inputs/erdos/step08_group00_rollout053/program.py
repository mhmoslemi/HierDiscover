import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 1. Projection on the capped simplex  {0≤x≤1, Σx = s}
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
# 2. Correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σi h[i]·(1‑h[i+ℓ])  for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discretised step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Smooth approximation of the max (used only for a very short warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates maxℓ mℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4. Greedy two‑point exchange (exact line‑search)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly move mass from a point with a large positive gradient
    (for the currently worst shift) to a point with a large negative gradient.
    For the chosen pair the analytically optimal transfer δ is evaluated exactly.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    pad_len = n                     # length of zero padding at each side

    while time.time() - t0 < budget_sec:
        # ----- current mismatches and the worst shift -----------------
        m = mismatches(cur_h)                     # length 2·n‑1
        worst_idx = int(np.argmax(m))             # index in [0,2·n‑2]
        worst_shift = worst_idx - (n - 1)          # true integer ℓ*

        # ----- sub‑gradient of the worst shift -----------------------
        if worst_shift >= 0:
            h_plus  = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])   # i+ℓ = i‑s
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])      # i‑ℓ = i+s
        grad = 1.0 - h_plus - h_minus                # shape (n,)

        # ----- candidate source / destination -------------------------
        src_mask = (grad > 1e-12) & (cur_h > 1e-12)
        dst_mask = (grad < -1e-12) & (cur_h < 1.0 - 1e-12)

        if not src_mask.any() or not dst_mask.any():
            break   # nothing can be moved – stop

        src_candidates = np.where(src_mask)[0]
        dst_candidates = np.where(dst_mask)[0]

        # try a few (up to 5) best source / destination pairs
        # (this gives a richer neighbourhood than the single pair used before)
        best_pair = None
        best_new_val = cur_val
        best_delta = 0.0

        # we examine the extreme source and destination, plus a few random ones
        src_list = np.concatenate((
                src_candidates[np.argsort(-grad[src_candidates])[:1]],
                rng.choice(src_candidates,
                           size=min(3, src_candidates.size),
                           replace=False)))
        dst_list = np.concatenate((
                dst_candidates[np.argsort( grad[dst_candidates])[:1]],
                rng.choice(dst_candidates,
                           size=min(3, dst_candidates.size),
                           replace=False)))
        src_list = np.unique(src_list)
        dst_list = np.unique(dst_list)

        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        for src in src_list:
            src_vec = pad[src + 1 : src + 2 * n]       # h_{src+ℓ}
            src_sum = src_vec + src_vec[::-1]          # h_{src+ℓ}+h_{src‑ℓ}
            for dst in dst_list:
                if src == dst:
                    continue
                max_transfer = min(cur_h[src], 1.0 - cur_h[dst])
                if max_transfer <= 0.0:
                    continue
                dst_vec = pad[dst + 1 : dst + 2 * n]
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

                if new_val < best_new_val - 1e-12:
                    best_new_val = new_val
                    best_pair = (src, dst, delta)

        # ----- apply the best move found (if any) --------------------
        if best_pair is not None:
            src, dst, delta = best_pair
            cur_h[src] -= delta
            cur_h[dst] += delta
            cur_val = best_new_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
        else:
            # fall‑back: a few cheap random two‑point transfers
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


# ----------------------------------------------------------------------
# 5. Very simple random move hill‑climb (fine polishing)
def generic_hill_climb(h: np.ndarray,
                       cur_val: float,
                       budget_sec: float,
                       rng: np.random.RandomState) -> (np.ndarray, float):
    """Random two‑point swaps with an adaptive step size."""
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


# ----------------------------------------------------------------------
# 6. Helper – create a random binary feasible vector
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    """Return a {0,1}‑vector of length n with exactly target_sum ones."""
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# ----------------------------------------------------------------------
# 7. Full linear‑programming refinement (uses *all* shifts)
def lp_refine_full(h: np.ndarray,
                   cur_val: float,
                   budget_sec: float,
                   rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Repeatedly solve a small LP that linearises the max‑overlap
    around the current point and moves many coordinates at once.
    All shifts are taken into account (2·n‑1 constraints).
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    t0 = time.time()
    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)                     # length 2·n‑1
        # Build the LP (one row per shift)
        rows = []
        rhs = []
        for idx in range(m.size):
            shift = idx - (n - 1)                 # ℓ
            g = np.ones(n, dtype=np.float64)
            if shift >= 0:
                # i+ℓ part
                g[:n - shift] -= cur_h[shift:]
                # i‑ℓ part
                g[shift:]     -= cur_h[:n - shift]
            else:
                s = -shift
                # i+ℓ = i‑s
                g[s:]         -= cur_h[:n - s]
                # i‑ℓ = i+s
                g[:n - s]     -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])                    # because we need  g·δ - t ≤ -mℓ
        A_ub = np.vstack(rows)                     # (2·n‑1) × (n+1)
        b_ub = np.array(rhs, dtype=np.float64)

        # equality: Σ δ_i = 0
        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        # bounds for δ_i (stay inside [0,1]) and free bound for t
        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))                # t

        c = np.concatenate([np.zeros(n), np.array([1.0])])   # minimise t

        # solve the LP – the problem is tiny, ‘highs’ finishes quickly
        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method='highs',
                          options={'presolve': True})

        if not res.success:
            break

        delta = res.x[:n]
        new_h = cur_h + delta
        # numeric clean‑up
        new_h = np.clip(new_h, 0.0, 1.0)
        new_h = proj_capsimplex(new_h, target_sum)
        new_val = compute_c5(new_h)

        if new_val < cur_val - 1e-12:
            cur_h, cur_val = new_h, new_val
            if new_val < best_val:
                best_h, best_val = new_h.copy(), new_val
        else:
            # No improvement – stop
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 8. Thue‑Morse binary sequence (balanced for powers of two)
def thue_morse_binary(n: int, rng: np.random.RandomState) -> np.ndarray:
    """Generate a balanced binary Thue‑Morse sequence of length n (cut‑off + projection)."""
    # find next power of two
    m = 1
    while m < n:
        m <<= 1
    seq = np.fromfunction(lambda i: np.unpackbits(i.astype(np.uint64).view(np.uint8))[0], (m,), dtype=np.uint64)
    # faster: compute parity of bit‑count
    seq = np.mod(np.unpackbits(np.arange(m, dtype=np.uint64).view(np.uint8)), 2).astype(np.float64)
    seq = seq[:n]
    # project onto the capped simplex to respect the exact sum constraint
    target = n // 2
    return proj_capsimplex(seq, target)


# ----------------------------------------------------------------------
# 9. Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) beats the target bound
    0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # ----------------------------------------------------------
    # 9.1 discretisation (larger n gives more freedom)
    n = 800 if budget_s > 200 else 500
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # ----------------------------------------------------------
    # 9.2 initialise from the supplied construction (if any)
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
    # 9.3 short SLSQP warm‑up (smooth max) – a quick boost
    slsqp_time = min(0.04 * budget_s, 30.0)
    if slsqp_time > 5.0:
        betas = [50.0, 300.0, 1500.0, 7000.0]
        for beta in betas:
            if time.time() - start > budget_s - slsqp_time:
                break
            def obj(x, b=beta):
                return smooth_max_obj(x, b)
            cons = ({'type': 'eq',
                     'fun': lambda x: np.sum(x) - target_sum},)
            bounds = [(0.0, 1.0)] * n
            opts = {'maxiter': 1200, 'ftol': 1e-12, 'disp': False}
            try:
                res = opt.minimize(obj, best_h, method='SLSQP',
                                   bounds=bounds, constraints=cons, options=opts)
            except Exception:
                continue
            if res.success:
                cand = proj_capsimplex(res.x, target_sum)
                cand_val = compute_c5(cand)
                if cand_val < best_c5:
                    best_h, best_c5 = cand, cand_val

    # ----------------------------------------------------------
    # 9.4 many short random restarts + cheap gradient‑flow polishing
    time_used = time.time() - start
    remaining = max(0.0, budget_s - time_used - 250.0)   # reserve time for long phases
    n_restarts = max(1, int(remaining // 30))           # roughly one restart per 30 s
    per_restart = remaining / n_restarts
    for _ in range(n_restarts):
        # a binary random start
        rnd = random_binary_vector(n, target_sum, rng)
        short_budget = min(0.8, per_restart * 0.4)      # keep it short
        rnd_opt, rnd_val = gradient_flow_optimize(rnd,
                                                  compute_c5(rnd),
                                                  short_budget,
                                                  rng)
        if rnd_val < best_c5:
            best_h, best_c5 = rnd_opt, rnd_val

    # also try a Thue‑Morse start (when n is a power of two we get a perfect balanced pattern)
    if n & (n - 1) == 0:  # power of two
        tm = thue_morse_binary(n, rng)
        tm_val = compute_c5(tm)
        if tm_val < best_c5:
            best_h, best_c5 = tm, tm_val
        # give it a quick polish as well
        tm_opt, tm_opt_val = gradient_flow_optimize(tm, tm_val,
                                                    min(1.0, 0.1 * budget_s),
                                                    rng)
        if tm_opt_val < best_c5:
            best_h, best_c5 = tm_opt, tm_opt_val

    # ----------------------------------------------------------
    # 9.5 main deterministic gradient‑flow (most of the remaining time)
    remaining = max(0.0, budget_s - (time.time() - start) - 120.0)
    if remaining > 30.0:
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 remaining * 0.65,
                                                 rng)

    # ----------------------------------------------------------
    # 9.6 full linear‑programming refinement (all shifts)
    remaining = max(0.0, budget_s - (time.time() - start) - 60.0)
    if remaining > 10.0:
        best_h, best_c5 = lp_refine_full(best_h,
                                         best_c5,
                                         remaining * 0.7,
                                         rng)

    # ----------------------------------------------------------
    # 9.7 final fine‑grained random polishing
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h,
                                             best_c5,
                                             remaining,
                                             rng)

    # ----------------------------------------------------------
    # 9.8 final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n