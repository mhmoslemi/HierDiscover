import time
import numpy as np
import scipy.special as sp
import scipy.optimize as opt

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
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
# 2.  Correlation and C5 evaluation (discrete version)
def mismatches(h: np.ndarray) -> np.ndarray:
    """m[ℓ] = Σ_i h_i·(1‑h_{i+ℓ}) for ℓ = –(n‑1)…+(n‑1)."""
    return np.correlate(h, 1.0 - h, mode='full')

def compute_c5(h: np.ndarray) -> float:
    """Exact C5 for the discretised step‑function."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx

# ----------------------------------------------------------------------
# 3.  Random binary vector with the correct weight
def random_binary_vector(n: int, target_sum: int, rng: np.random.RandomState) -> np.ndarray:
    v = np.zeros(n, dtype=np.float64)
    idx = rng.choice(n, size=target_sum, replace=False)
    v[idx] = 1.0
    return v

# ----------------------------------------------------------------------
# 4.  Gradient‑flow optimiser (identical to the supplied version)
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

        # sub‑gradient for the worst shift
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
            denom = s_star - slope[mask]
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
# 5.  Linear‑programming refinement (more aggressive)
def lp_refine(h: np.ndarray,
              cur_val: float,
              budget_sec: float,
              rng: np.random.RandomState,
              k_worst: int = 200) -> (np.ndarray, float):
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
                g[:n-shift] -= cur_h[shift:]
                g[shift:]   -= cur_h[:n-shift]
            else:
                s = -shift
                g[s:]       -= cur_h[:n-s]
                g[:n-s]     -= cur_h[s:]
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

# ----------------------------------------------------------------------
# 6.  Binary simulated‑annealing (full swaps, larger temperature)
def simulated_annealing_binary_optimize(h: np.ndarray,
                                        cur_val: float,
                                        budget_sec: float,
                                        rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Simulated annealing that swaps a full mass‑1 entry with a mass‑0 entry.
    The move is always a complete exchange (δ = 1).  Larger initial temperature
    and a linear cooling schedule give better exploration of the binary space.
    """
    n = h.shape[0]
    target_sum = n // 2
    cur_h = h.copy()
    cur_c5 = cur_val
    best_h = cur_h.copy()
    best_c5 = cur_c5

    t0 = time.time()
    # initial temperature: a few % of the objective scale
    T0 = max(0.01, cur_c5 * 0.04)    # ≈ 0.015 – 0.02 for the usual values
    while time.time() - t0 < budget_sec:
        elapsed = time.time() - t0
        frac = elapsed / budget_sec
        T = T0 * max(0.0, 1.0 - frac)          # linear cooling

        # pick a random 1‑position and a random 0‑position
        ones = np.where(cur_h > 0.5)[0]
        zeros = np.where(cur_h < 0.5)[0]
        if ones.size == 0 or zeros.size == 0:
            break
        i = rng.choice(ones)
        j = rng.choice(zeros)

        trial = cur_h.copy()
        trial[i] = 0.0
        trial[j] = 1.0
        trial_c5 = compute_c5(trial)
        dE = trial_c5 - cur_c5
        if dE < 0.0 or rng.rand() < np.exp(-dE / (T + 1e-15)):
            cur_h = trial
            cur_c5 = trial_c5
            if cur_c5 < best_c5:
                best_h, best_c5 = cur_h.copy(), cur_c5

        # occasional re‑projection (protects against accumulated round‑off)
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    # final clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    best_c5 = compute_c5(best_h)
    return best_h, best_c5

# ----------------------------------------------------------------------
# 7.  Pure binary swap hill‑climbing (deterministic improvement)
def binary_swap_hill_climb(h: np.ndarray,
                          cur_val: float,
                          budget_sec: float,
                          rng: np.random.RandomState) -> (np.ndarray, float):
    """
    Greedy hill‑climb on the binary space.
    A move swaps a 1 and a 0; if the swap reduces C5 it is kept.
    The search runs until the allotted time expires.
    """
    n = h.shape[0]
    cur_h = h.copy()
    cur_c5 = cur_val
    best_h = cur_h.copy()
    best_c5 = cur_c5
    t0 = time.time()

    # maintain the index lists to avoid repeated expensive scans
    ones = list(np.where(cur_h > 0.5)[0])
    zeros = list(np.where(cur_h < 0.5)[0])
    set_ones = set(ones)
    set_zeros = set(zeros)

    while time.time() - t0 < budget_sec:
        if not ones or not zeros:
            break
        i = rng.choice(ones)
        j = rng.choice(zeros)

        # try the swap
        trial = cur_h.copy()
        trial[i] = 0.0
        trial[j] = 1.0
        trial_c5 = compute_c5(trial)

        if trial_c5 < cur_c5 - 1e-12:
            # accept the improvement
            cur_h = trial
            cur_c5 = trial_c5
            # update the two lists / sets
            set_ones.remove(i)
            set_ones.add(j)
            set_zeros.remove(j)
            set_zeros.add(i)
            ones = list(set_ones)
            zeros = list(set_zeros)

            if cur_c5 < best_c5:
                best_h, best_c5 = cur_h.copy(), cur_c5

        # very occasional random perturbation to escape tiny plateaus
        if rng.rand() < 0.0005:
            i = rng.choice(ones)
            j = rng.choice(zeros)
            cur_h[i] = 0.0
            cur_h[j] = 1.0
            cur_c5 = compute_c5(cur_h)

    best_h = proj_capsimplex(best_h, n // 2)
    best_c5 = compute_c5(best_h)
    return best_h, best_c5

# ----------------------------------------------------------------------
# 8.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns (h_values, c5_bound, n_points) – a step function on [0,2]
    that obeys the Erdős constraints and (hopefully) improves the
    record bound 0.38080.
    """
    rng = np.random.RandomState(seed)
    start = time.time()

    # --------------------------------------------------------------
    # 8.1  Choose a discretisation size.
    #        A larger n gives a finer grid but also more work.
    #        For the full budget we use n=1000, otherwise n=600.
    if budget_s > 500:
        n = 1000
    else:
        n = 600
    if n % 2 == 1:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 8.2  Initialise from the supplied construction (interpolating if needed)
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    best_h = init.copy()
    best_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    # 8.3  Short random‑restart gradient‑flow phase (quick diversification)
    remaining = budget_s - (time.time() - start)
    if remaining > 50.0:
        n_restart = max(5, int(remaining // 30))
        per_restart = remaining / n_restart
        for _ in range(n_restart):
            rnd = random_binary_vector(n, target_sum, rng)
            # a very brief flow just to get a decent neighbourhood
            rnd, rnd_val = gradient_flow_optimize(rnd,
                                                  compute_c5(rnd),
                                                  min(0.4, per_restart * 0.15),
                                                  rng)
            if rnd_val < best_c5:
                best_h, best_c5 = rnd, rnd_val

    # --------------------------------------------------------------
    # 8.4  Main (long) gradient‑flow optimisation
    remaining = max(0.0, budget_s - (time.time() - start) - 300.0)
    if remaining > 80.0:
        best_h, best_c5 = gradient_flow_optimize(best_h,
                                                 best_c5,
                                                 remaining,
                                                 rng)

    # --------------------------------------------------------------
    # 8.5  Linear‑programming refinement with many worst shifts
    remaining = max(0.0, budget_s - (time.time() - start) - 180.0)
    if remaining > 30.0:
        best_h, best_c5 = lp_refine(best_h, best_c5, remaining, rng, k_worst=200)

    # --------------------------------------------------------------
    # 8.6  Binary simulated annealing (full swaps, higher temperature)
    remaining = max(0.0, budget_s - (time.time() - start) - 120.0)
    if remaining > 40.0:
        # we allow a couple of independent annealing runs
        n_anneal = max(1, int(remaining // 40))
        per_run = remaining / n_anneal
        for r in range(n_anneal):
            if r == 0:
                start_vec = best_h.copy()
            else:
                start_vec = random_binary_vector(n, target_sum, rng).astype(float)
            start_val = compute_c5(start_vec)
            cand_h, cand_val = simulated_annealing_binary_optimize(start_vec,
                                                                   start_val,
                                                                   per_run * 0.9,
                                                                   rng)
            if cand_val < best_c5:
                best_h, best_c5 = cand_h, cand_val

    # --------------------------------------------------------------
    # 8.7  Pure binary swap hill‑climbing (final polishing)
    remaining = max(0.0, budget_s - (time.time() - start))
    if remaining > 10.0:
        # ensure the vector is binary before entering the hill‑climb
        bin_h = np.zeros_like(best_h)
        top = np.argpartition(best_h, -target_sum)[-target_sum:]
        bin_h[top] = 1.0
        bin_h = proj_capsimplex(bin_h, target_sum)   # guarantees exact feasibility
        bin_val = compute_c5(bin_h)
        if bin_val < best_c5:
            best_h, best_c5 = bin_h, bin_val

        best_h, best_c5 = binary_swap_hill_climb(best_h,
                                                best_c5,
                                                remaining,
                                                rng)

    # --------------------------------------------------------------
    # 8.8  Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    # --------------------------------------------------------------
    return best_h, final_c5, n