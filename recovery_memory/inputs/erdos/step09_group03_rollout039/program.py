import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt


# ----------------------------------------------------------------------
# 1. Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """ Euclidean projection of v onto {0≤x≤1, Σx = s}. """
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
# 2. Correlation / mismatch
def mismatches(h: np.ndarray) -> np.ndarray:
    """ m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])  for ℓ = –(n‑1)…+(n‑1). """
    return np.correlate(h, 1.0 - h, mode='full')


def compute_c5(h: np.ndarray) -> float:
    """ Exact C5 for the discretised step–function. """
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3. Simple random binary feasible vector
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    """ Return a {0,1}‑vector of length n with exactly target_sum ones. """
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v


# ----------------------------------------------------------------------
# 4. Two‑point exact line‑search (as in the reference)
def gradient_flow_optimize(h: np.ndarray,
                           cur_val: float,
                           budget_sec: float,
                           rng: np.random.RandomState) -> (np.ndarray, float):
    """Standard gradient‑flow optimiser (one source / one destination)."""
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

        # gradient of the worst shift
        if worst_shift >= 0:
            h_plus  = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])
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

        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])
        src_vec = pad[src + 1 : src + 2 * n]
        dst_vec = pad[dst + 1 : dst + 2 * n]

        src_sum = src_vec + src_vec[::-1]
        dst_sum = dst_vec + dst_vec[::-1]
        slope = src_sum - dst_sum

        b_star = m[worst_idx]
        s_star = slope[worst_idx]

        cand = [0.0, max_transfer]
        mask = (slope > s_star) & (m < b_star)
        if np.any(mask):
            numer = m[mask] - b_star
            denom = s_star - slope[mask]          # negative numbers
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
            # cheap random two‑point trial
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

        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 5. Multi‑candidate exact line‑search (new component)
def gradient_flow_multi_optimize(h: np.ndarray,
                                cur_val: float,
                                budget_sec: float,
                                rng: np.random.RandomState,
                                top_k: int = 5) -> (np.ndarray, float):
    """
    Same as `gradient_flow_optimize` but evaluates the best move among
    the `top_k` most promising sources and destinations.
    """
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

        # gradient of the worst shift
        if worst_shift >= 0:
            h_plus  = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[:n - worst_shift]])
        else:
            s = -worst_shift
            h_plus  = np.concatenate([np.zeros(s), cur_h[:n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus

        src_mask = (grad > 1e-12) & (cur_h > 1e-12)
        dst_mask = (grad < -1e-12) & (cur_h < 1.0 - 1e-12)

        if not src_mask.any() or not dst_mask.any():
            break

        src_idx = np.where(src_mask)[0]
        dst_idx = np.where(dst_mask)[0]

        # keep only the most promising candidates
        if src_idx.size > top_k:
            order = np.argsort(-grad[src_idx])[:top_k]
            src_idx = src_idx[order]
        if dst_idx.size > top_k:
            order = np.argsort(grad[dst_idx])[:top_k]   # most negative first
            dst_idx = dst_idx[order]

        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        best_local_val = cur_val
        best_src = best_dst = None
        best_delta = 0.0

        for src in src_idx:
            src_vec = pad[src + 1 : src + 2 * n]
            src_sum = src_vec + src_vec[::-1]
            for dst in dst_idx:
                if src == dst:
                    continue
                max_transfer = min(cur_h[src], 1.0 - cur_h[dst])
                if max_transfer <= 0.0:
                    continue
                dst_vec = pad[dst + 1 : dst + 2 * n]
                dst_sum = dst_vec + dst_vec[::-1]
                slope = src_sum - dst_sum

                b_star = m[worst_idx]
                s_star = slope[worst_idx]

                cand = [0.0, max_transfer]
                mask = (slope > s_star) & (m < b_star)
                if np.any(mask):
                    numer = m[mask] - b_star
                    denom = s_star - slope[mask]          # negative
                    inter = numer / denom
                    good = (inter > 0.0) & (inter < max_transfer)
                    cand.extend(inter[good].tolist())

                cand = np.unique(np.array(cand))
                new_vals = np.max(m[None, :] + slope[None, :] * cand[:, None], axis=1)
                idx_best = np.argmin(new_vals)
                new_val = new_vals[idx_best]
                delta = cand[idx_best]

                if new_val < best_local_val - 1e-12:
                    best_local_val = new_val
                    best_src, best_dst, best_delta = src, dst, delta

        if best_local_val < cur_val - 1e-12:
            # apply the best move found
            cur_h[best_src] -= best_delta
            cur_h[best_dst] += best_delta
            cur_val = best_local_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
            continue

        # no improving pair found – try a cheap random move
        improved = False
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
                improved = True
                break
        if not improved:
            # stagnation – add a tiny random perturbation to escape
            i, j = rng.randint(n, size=2)
            if i != j:
                max_tr = min(cur_h[i], 1.0 - cur_h[j])
                if max_tr > 0.0:
                    d = rng.rand() * max_tr * 0.05
                    cur_h[i] -= d
                    cur_h[j] += d
                    cur_h = proj_capsimplex(cur_h, target_sum)

        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 6. Linear‑programming refinement (larger worst‑set)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              k_worst: int = 150) -> (np.ndarray, float):
    """Repeatedly solve a small LP that linearises the max‑mismatch."""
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
                g[shift:]    -= cur_h[:n - shift]
            else:
                s = -shift
                g[s:]       -= cur_h[:n - s]
                g[:n - s]   -= cur_h[s:]
            rows.append(np.concatenate([g, np.array([-1.0])]))
            rhs.append(-m[idx])                     # g·δ - t ≤ -mℓ

        A_ub = np.vstack(rows)
        b_ub = np.array(rhs, dtype=np.float64)

        A_eq = np.concatenate([np.ones(n), np.array([0.0])])[np.newaxis, :]
        b_eq = np.array([0.0])

        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)]
        bounds.append((None, None))                # free t

        c = np.concatenate([np.zeros(n), np.array([1.0])])   # minimise t

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds, method='highs',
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
# 7. Very simple random hill‑climb (final polishing)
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


# ----------------------------------------------------------------------
# 8. Main driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) beats the target
    bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 8.1 discretisation – a slightly larger grid gives a finer search
    n = 1000 if budget_s > 500 else 800
    if n % 2 == 1:
        n += 1                     # ensure even (required for the sum = n/2)
    target_sum = n // 2
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 8.2 initialise
    try:
        init = np.asarray(initial_h_values, dtype=float)
    except NameError:
        init = np.zeros(0, dtype=float)

    if init.shape[0] != n:
        if init.size == 0:
            init = np.zeros(n, dtype=float)
        else:
            xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
            xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
            init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 8.3 a few cheap random binary restarts (diversify)
    elapsed = time.time() - start
    time_left = max(0.0, budget_s - elapsed - 200.0)   # keep ~200 s for the heavy phase
    n_restart = max(3, int(time_left // 30))
    per_restart = time_left / max(1, n_restart)

    for _ in range(n_restart):
        rnd = random_binary_vector(n, target_sum, rng)
        rnd_val = compute_c5(rnd)
        # short two‑point flow (≈1 s each)
        short_budget = min(1.0, per_restart * 0.3)
        rnd, rnd_val = gradient_flow_optimize(rnd, rnd_val, short_budget, rng)
        if rnd_val < best_c5:
            best_h, best_c5 = rnd, rnd_val

    # --------------------------------------------------------------
    # 8.4 main optimisation – long exact gradient flow (multi‑candidate)
    remaining = max(0.0, budget_s - (time.time() - start) - 120.0)   # reserve time for LP + final polish
    if remaining > 20.0:
        # 60 % of the remaining budget to the multi‑candidate flow
        flow_budget = remaining * 0.6
        best_h, best_c5 = gradient_flow_multi_optimize(best_h,
                                                       best_c5,
                                                       flow_budget,
                                                       rng,
                                                       top_k=7)

    # --------------------------------------------------------------
    # 8.5 large‑scale LP refinement (more worst shifts)
    remaining = max(0.0, budget_s - (time.time() - start) - 60.0)
    if remaining > 10.0:
        best_h, best_c5 = lp_refine(best_h, best_c5, remaining, rng, k_worst=150)

    # --------------------------------------------------------------
    # 8.6 final short hill‑climb
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 5.0:
        best_h, best_c5 = generic_hill_climb(best_h, best_c5, remaining, rng)

    # --------------------------------------------------------------
    # 8.7 clean‑up and return
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n