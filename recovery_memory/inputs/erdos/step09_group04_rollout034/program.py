# ------------------------------------------------------------
#  Imports (the environment already provides `initial_h_values`
#  and `evaluate_erdos_solution`)
# ------------------------------------------------------------
import time
import numpy as np
import scipy.special as sp
import cvxpy as cp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s} (bisection on λ)."""
    lo = -np.max(v) - 1.0
    hi = np.max(v) + 1.0
    for _ in range(60):
        lam = (lo + hi) / 2.0
        x = np.clip(v - lam, 0.0, 1.0)
        cur = x.sum()
        if cur > s:
            lo = lam
        else:
            hi = lam
    return np.clip(v - (lo + hi) / 2.0, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2.  Correlation and C5 evaluation
def mismatches(h: np.ndarray) -> np.ndarray:
    """Full correlation vector m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C5 for the step‑function h."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Smooth approximation of the max (used for an SLSQP warm‑up)
def smooth_max_obj(x: np.ndarray, beta: float) -> float:
    """β·log‑sum‑exp (β>0) approximates max_ℓ m_ℓ."""
    m = mismatches(x)
    return sp.logsumexp(beta * m) / beta


# ----------------------------------------------------------------------
# 4.  Weighted shift sums (used by the smooth‑max GD)
def _weighted_shift_sums(h: np.ndarray, w: np.ndarray) -> (np.ndarray, np.ndarray):
    """
    For a weight vector w of length 2·n‑1 (indexed from –(n‑1) … +(n‑1))
    compute, for every i,
        s⁺_i = Σ_ℓ w[ℓ]·h[i+ℓ]      (zero outside the interval)
        s⁻_i = Σ_ℓ w[ℓ]·h[i‑ℓ] .
    Returned as two 1‑D arrays of length n.
    """
    n = h.shape[0]
    pad_len = n - 1
    pad = np.concatenate([np.zeros(pad_len), h, np.zeros(pad_len)])
    stride = pad.strides[0]
    shape = (n, 2 * n - 1)
    strides = (stride, stride)
    windows = np.lib.stride_tricks.as_strided(pad, shape=shape, strides=strides)
    s_plus = windows.dot(w)            # Σ_ℓ w[ℓ]·h[i+ℓ]
    s_minus = windows.dot(w[::-1])     # Σ_ℓ w[ℓ]·h[i‑ℓ]
    return s_plus, s_minus


# ----------------------------------------------------------------------
# 5.  Smooth‑max gradient descent
def smooth_gradient_descent(
    h0: np.ndarray,
    target_sum: int,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Gradient descent on the LSE approximation of the max.
    A schedule of increasing β is used; after each step we project onto
    the capped simplex.  The best vector seen during the run is returned.
    """
    t0 = time.time()
    n = h0.shape[0]
    h = h0.copy()
    best_h = h.copy()
    best_val = compute_c5(h)

    # β schedule – from a gentle smoothing to an almost exact max
    betas = [30.0, 100.0, 500.0, 2000.0, 8000.0,
             20000.0, 50000.0, 150000.0, 500000.0]
    step = 0.25                     # initial step size
    eps = 1e-14

    for beta in betas:
        # give each β a modest quota of iterations (adjusted to remaining time)
        while True:
            if time.time() - t0 > budget_sec:
                break
            m = mismatches(h)                # length 2·n‑1
            m_max = m.max()
            # log‑sum‑exp weights, stabilised around the current maximum
            w_raw = np.exp(beta * (m - m_max))
            w = w_raw / w_raw.sum()          # Σ w = 1

            # weighted sums of the forward / backward shifted copy of h
            s_plus, s_minus = _weighted_shift_sums(h, w)

            grad = 1.0 - s_plus - s_minus     # sub‑gradient of the smoothed max
            # gradient step + projection
            h_new = h - step * grad
            h_new = proj_capsimplex(h_new, target_sum)

            val = compute_c5(h_new)
            if val < best_val - eps:
                best_val = val
                best_h = h_new.copy()
                step = min(0.5, step * 1.03)   # be a little more aggressive
            else:
                step = max(0.005, step * 0.97)

            h = h_new

        if time.time() - t0 > budget_sec:
            break
    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Deterministic gradient hill‑climb (original, kept for final polish)
def improved_gradient_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
    top_k: int = 20,
) -> (np.ndarray, float):
    """
    Moves mass from a source with a positive gradient of the worst shift
    to a destination with a negative gradient.  For each (src,dst) pair the
    optimal transfer amount δ is computed analytically.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    step = 0.4                # maximal allowed transfer in one move
    eps = 1e-14
    t0 = time.time()
    pad_len = n                # padding length for convenient slicing

    while time.time() - t0 < budget_sec:
        # --------------------------------------------------------------
        # 1) current mismatch vector and worst shift
        m = mismatches(cur_h)                 # length 2n‑1
        worst_idx = int(np.argmax(m))
        worst_shift = worst_idx - (n - 1)     # ℓ* in [-(n‑1),(n‑1)]

        # --------------------------------------------------------------
        # 2) sub‑gradient of the worst shift (eq. (2) of the write‑up)
        if worst_shift >= 0:
            h_plus = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[: n - worst_shift]])
        else:
            s = -worst_shift
            h_plus = np.concatenate([np.zeros(s), cur_h[: n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus          # shape (n,)

        # --------------------------------------------------------------
        # 3) candidate source / target indices
        src_cand = np.where((grad > 1e-9) & (cur_h > 1e-12))[0]
        dst_cand = np.where((grad < -1e-9) & (cur_h < 1.0 - 1e-12))[0]

        if src_cand.size == 0 or dst_cand.size == 0:
            # fallback: random transfer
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
            val = compute_c5(trial)
            if val < cur_val - eps:
                cur_h, cur_val = trial, val
                if val < best_val:
                    best_h, best_val = trial.copy(), val
                step = min(0.5, step * 1.05)
            else:
                step *= 0.93
            continue

        # keep only the most extreme candidates (speed vs quality)
        src_sorted = src_cand[np.argsort(-grad[src_cand])]
        dst_sorted = dst_cand[np.argsort(grad[dst_cand])]
        src_top = src_sorted[:top_k]
        dst_top = dst_sorted[:top_k]

        # random diversification (optional)
        if src_cand.size > top_k and rng.rand() < 0.3:
            extra_src = rng.choice(src_cand, size=min(5, src_cand.size), replace=False)
            src_top = np.unique(np.concatenate([src_top, extra_src]))
        if dst_cand.size > top_k and rng.rand() < 0.3:
            extra_dst = rng.choice(dst_cand, size=min(5, dst_cand.size), replace=False)
            dst_top = np.unique(np.concatenate([dst_top, extra_dst]))

        # --------------------------------------------------------------
        # 4) padded version of the current vector – enables O(1) slice access
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        best_pair_val = cur_val
        best_pair_src = -1
        best_pair_dst = -1
        best_pair_delta = 0.0

        # --------------------------------------------------------------
        # 5) evaluate every candidate (src,dst) pair
        for src in src_top:
            src_vec = pad[src + 1 : src + 2 * n]           # h_{src+ℓ}
            src_sum = src_vec + src_vec[::-1]             # h_{src+ℓ}+h_{src‑ℓ}
            for dst in dst_top:
                if src == dst:
                    continue
                max_transfer = min(step, cur_h[src], 1.0 - cur_h[dst])
                if max_transfer <= 0.0:
                    continue
                dst_vec = pad[dst + 1 : dst + 2 * n]
                dst_sum = dst_vec + dst_vec[::-1]

                # slope of each shift when moving δ from src to dst
                slope = src_sum - dst_sum                # length 2n‑1

                # ------------------------------------------------------
                # optimal δ for this pair (piecewise‑linear max)
                b_star = m[worst_idx]                    # current worst value
                s_star = slope[worst_idx]                # its slope (≤0)

                cand = [0.0, max_transfer]               # always check the ends

                # intersections where another shift overtakes the current worst
                mask = (slope > s_star) & (m < b_star)
                if np.any(mask):
                    numer = m[mask] - b_star
                    denom = s_star - slope[mask]          # negative numbers
                    inter = numer / denom                 # positive intersection values
                    good = (inter > 0.0) & (inter < max_transfer)
                    if np.any(good):
                        cand.extend(inter[good].tolist())

                cand = np.unique(cand)
                # new maximum for each candidate δ
                new_vals = np.max(m[None, :] + slope[None, :] * cand[:, None], axis=1)
                idx_best = np.argmin(new_vals)
                new_val = new_vals[idx_best]
                delta = cand[idx_best]

                if new_val < best_pair_val - eps:
                    best_pair_val = new_val
                    best_pair_src = src
                    best_pair_dst = dst
                    best_pair_delta = delta

        # --------------------------------------------------------------
        # 6) apply the best improving pair (if any)
        if best_pair_val < cur_val - eps:
            cur_h[best_pair_src] -= best_pair_delta
            cur_h[best_pair_dst] += best_pair_delta
            cur_val = best_pair_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
            step = min(0.5, step * 1.07)   # be a little bolder after success
        else:
            step *= 0.90                 # shrink step if no improvement

        # occasional re‑projection to stay feasible
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 7.  Light generic hill‑climb (kept for the final polishing stage)
def generic_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """Random transfer of a small amount of mass between two coordinates."""
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    step = 0.25
    eps = 1e-14
    t0 = time.time()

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
        if val < cur_val - eps:
            cur_h, cur_val = trial, val
            if val < best_val:
                best_h, best_val = trial.copy(), val
            step = min(0.4, step * 1.03)
        else:
            step *= 0.97
    return best_h, best_val


# ----------------------------------------------------------------------
# 8.  Simulated‑annealing fine‑tuning (unchanged)
def simulated_annealing(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Simple SA: repeatedly move a small amount of mass from a source
    (where decreasing h reduces the worst shift) to a destination
    (where increasing h reduces the worst shift).  Worsening moves are
    accepted with a temperature that decays logarithmically.
    """
    n = h.shape[0]
    target_sum = n // 2
    cur_h = h.copy()
    cur_val = cur_val
    best_h = h.copy()
    best_val = cur_val

    # SA schedule
    T0 = 0.02                       # initial temperature
    T = T0
    decay = 0.9995                  # per‑iteration decay
    max_step = 0.5                  # maximal transfer in one move
    min_step = 0.005                # lower bound for the step size
    step = max_step
    eps = 1e-14
    t0 = time.time()
    it = 0

    while time.time() - t0 < budget_sec:
        # current worst shift and its gradient
        m = mismatches(cur_h)
        worst_idx = int(np.argmax(m))
        shift = worst_idx - (n - 1)

        # gradient of the worst shift
        if shift >= 0:
            h_plus = np.concatenate([cur_h[shift:], np.zeros(shift)])
            h_minus = np.concatenate([np.zeros(shift), cur_h[: n - shift]])
        else:
            s = -shift
            h_plus = np.concatenate([np.zeros(s), cur_h[: n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus      # shape (n,)

        # source = positive gradient (decreasing it would raise the max,
        # therefore we *remove* mass from a positive‑gradient point)
        src_cand = np.where((grad > 1e-9) & (cur_h > 1e-12))[0]
        # destination = negative gradient (increasing it would lower the max)
        dst_cand = np.where((grad < -1e-9) & (cur_h < 1.0 - 1e-12))[0]

        if src_cand.size == 0 or dst_cand.size == 0:
            src = rng.randint(n)
            dst = rng.randint(n)
            while dst == src:
                dst = rng.randint(n)
        else:
            ws = grad[src_cand]
            ws = ws / ws.sum()
            src = rng.choice(src_cand, p=ws)
            wd = -grad[dst_cand]
            wd = wd / wd.sum()
            dst = rng.choice(dst_cand, p=wd)

        max_transfer = min(step, cur_h[src], 1.0 - cur_h[dst])
        if max_transfer <= 0.0:
            continue
        delta = rng.rand() * max_transfer

        trial = cur_h.copy()
        trial[src] -= delta
        trial[dst] += delta
        if rng.rand() < 0.001:                # occasional re‑projection
            trial = proj_capsimplex(trial, target_sum)

        new_val = compute_c5(trial)
        dE = new_val - cur_val
        if dE < 0 or rng.rand() < np.exp(-dE / max(T, 1e-12)):
            cur_h, cur_val = trial, new_val
            if new_val < best_val:
                best_h, best_val = trial.copy(), new_val

        # schedule updates
        T *= decay
        it += 1
        if it % 1000 == 0:
            step = max(min_step, step * 0.98)

    return best_h, best_val


# ----------------------------------------------------------------------
# 9.  Binary rounding (new)
def binary_rounding(h: np.ndarray, target_sum: int) -> np.ndarray:
    """Return the nearest 0/1 vector with exactly target_sum ones."""
    n = h.shape[0]
    idx = np.argpartition(h, -target_sum)[-target_sum:]
    bh = np.zeros_like(h)
    bh[idx] = 1.0
    return bh


# ----------------------------------------------------------------------
# 10.  Small “shake‑and‑refine’’ helper (kept for completeness)
def shake_and_refine(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
    shake_amp: float = 0.05,
    inner_hc_budget: float = 5.0,
) -> (np.ndarray, float):
    """
    Repeatedly add a small Gaussian‑type perturbation, re‑project onto the
    feasible set and keep the best improvement (optionally polished with a
    short hill‑climb).  Useful for escaping shallow local minima.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    t0 = time.time()

    while time.time() - t0 < budget_sec:
        perturb = rng.rand(n) * shake_amp
        trial = best_h + perturb
        trial = np.clip(trial, 0.0, 1.0)
        trial = proj_capsimplex(trial, target_sum)

        val = compute_c5(trial)
        if inner_hc_budget > 0.0 and time.time() - t0 + 0.5 < budget_sec:
            trial, val = improved_gradient_hill_climb(
                trial, val, min(inner_hc_budget, budget_s - (time.time() - t0)),
                rng, top_k=80
            )
        if val < best_val - 1e-12:
            best_h, best_val = trial.copy(), val
    return best_h, best_val


# ----------------------------------------------------------------------
# 11.  (Optional) Linear‑programming warm‑start
#      The LP is *very* relaxed, but it often provides a good starting
#      shape for the subsequent non‑convex optimisation.
def lp_warm_start(n: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Solve a cheap linear relaxation that tries to maximise the overlap
    `∑ h_i h_{i+ℓ}` for every shift ℓ.  The solution is projected onto the
    capped simplex and returned as a feasible starting point.
    """
    target_sum = n // 2
    # ----- build pair list -------------------------------------------------
    pairs_i = []
    pairs_j = []
    shift_to_pair = [[] for _ in range(2 * n - 1)]      # index = ℓ + (n‑1)

    for i in range(n):
        for j in range(i + 1, n):
            idx = len(pairs_i)
            pairs_i.append(i)
            pairs_j.append(j)
            d = j - i
            shift_to_pair[d + (n - 1)].append(idx)          # positive shift
            shift_to_pair[-d + (n - 1)].append(idx)         # negative shift

    m = len(pairs_i)                         # number of off‑diagonal pairs
    # ----- CVXPY model ----------------------------------------------------
    h = cp.Variable(n)
    w = cp.Variable(m)
    t = cp.Variable()

    constraints = [
        t >= 0,
        cp.sum(h) == target_sum,
        h >= 0,
        h <= 1,
        w >= 0,
    ]

    # w ≤ h_i and w ≤ h_j   (upper McCormick bound)
    for idx, (i, j) in enumerate(zip(pairs_i, pairs_j)):
        constraints.append(w[idx] <= h[i])
        constraints.append(w[idx] <= h[j])

    # shift constraints  t + Σ_{i} w_{i,i+ℓ} ≥ Σ_{i} h_i   (overlap region)
    for shift_idx, w_idxs in enumerate(shift_to_pair):
        if not w_idxs:
            continue
        shift = shift_idx - (n - 1)
        if shift >= 0:
            h_slice = h[: n - shift]          # i = 0 … n‑shift‑1
        else:
            h_slice = h[-shift:]              # i = –shift … n‑1
        constraints.append(t + cp.sum(w[w_idxs]) >= cp.sum(h_slice))

    prob = cp.Problem(cp.Minimize(t), constraints)
    try:
        prob.solve(solver=cp.ECOS, max_iters=5000, abstol=1e-9, reltol=1e-9)
    except Exception:                           # fallback to a slower LP solver
        prob.solve(solver=cp.GLPK)

    if h.value is None:                         # something went wrong → random start
        return proj_capsimplex(rng.rand(n), target_sum)

    h_val = np.clip(np.asarray(h.value, dtype=float), 0.0, 1.0)
    h_val = proj_capsimplex(h_val, target_sum)
    return h_val


# ----------------------------------------------------------------------
# 12.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) which satisfies the
    Erdős minimum‑overlap constraints and (hopefully) improves the
    current record 0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 12.1 Discretisation – a moderately large grid (800 points)
    n = 800
    if n % 2 != 0:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 12.2 Warm start – try the supplied construction, otherwise LP
    init = np.asarray(initial_h_values, dtype=float)
    if init.shape[0] != n:
        # linear interpolation onto the new grid
        xs_old = np.linspace(0.0, 2.0, init.shape[0], endpoint=False) + dx / 2
        xs_new = np.linspace(0.0, 2.0, n, endpoint=False) + dx / 2
        init = np.interp(xs_new, xs_old, init)
    init = np.clip(init, 0.0, 1.0)
    init = proj_capsimplex(init, target_sum)

    # also compute a cheap LP based start (usually smoother)
    lp_start = lp_warm_start(n, rng)

    # choose the better of the two as the real start
    if compute_c5(lp_start) < compute_c5(init):
        cur_h = lp_start
    else:
        cur_h = init

    cur_val = compute_c5(cur_h)
    best_h = cur_h.copy()
    best_val = cur_val

    # --------------------------------------------------------------
    # 12.3 Very quick random‑start exploration (≈3 % of the budget)
    while time.time() - start_time < budget_s * 0.03:
        cand = proj_capsimplex(rng.rand(n), target_sum)
        cand_val = compute_c5(cand)
        if cand_val < best_val:
            best_h, best_val = cand, cand_val

    # --------------------------------------------------------------
    # 12.4 Smooth‑max gradient descent (large share of the budget)
    elapsed = time.time() - start_time
    gd_budget = max(0.0, budget_s - elapsed - 250.0)   # reserve ~250 s for later phases
    if gd_budget > 30.0:
        h_gd, val_gd = smooth_gradient_descent(best_h.copy(),
                                                target_sum,
                                                gd_budget,
                                                rng)
        if val_gd < best_val:
            best_h, best_val = h_gd, val_gd

    # --------------------------------------------------------------
    # 12.5 Deterministic gradient hill‑climb – a few long runs
    elapsed = time.time() - start_time
    hg_budget = max(0.0, budget_s - elapsed - 180.0)   # reserve ~180 s for SA & polishing
    if hg_budget > 30.0:
        # we allow a fairly large `top_k` because n is moderate
        h_hc, val_hc = improved_gradient_hill_climb(best_h.copy(),
                                                     best_val,
                                                     hg_budget,
                                                     rng,
                                                     top_k=200)
        if val_hc < best_val:
            best_h, best_val = h_hc, val_hc

    # --------------------------------------------------------------
    # 12.6 Simulated‑annealing fine‑tuning (use the remaining time)
    elapsed = time.time() - start_time
    sa_budget = max(0.0, budget_s - elapsed - 30.0)   # leave ~30 s for final polishing
    if sa_budget > 5.0:
        h_sa, val_sa = simulated_annealing(best_h.copy(),
                                            best_val,
                                            sa_budget,
                                            rng)
        if val_sa < best_val:
            best_h, best_val = h_sa, val_sa

    # --------------------------------------------------------------
    # 12.7 Binary‑rounding polishing (optional)
    bin_h = binary_rounding(best_h, target_sum)
    bin_val = compute_c5(bin_h)
    if bin_val < best_val:
        best_h, best_val = bin_h, bin_val

    # --------------------------------------------------------------
    # 12.8 Light generic hill‑climb (final few seconds)
    leftover = max(0.0, budget_s - (time.time() - start_time) - 1.0)
    if leftover > 2.0:
        best_h, best_val = generic_hill_climb(best_h, best_val, leftover, rng)

    # --------------------------------------------------------------
    # 12.9 Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n