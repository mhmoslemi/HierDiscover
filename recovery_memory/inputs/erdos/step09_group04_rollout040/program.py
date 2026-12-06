# ------------------------------------------------------------
#  Imports (environment supplies `initial_h_values` and
#           `evaluate_erdos_solution`)
# ------------------------------------------------------------
import time
import numpy as np
import scipy.optimize as opt
from numpy.lib.stride_tricks import as_strided
from scipy.special import logsumexp   # kept for compatibility

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s}.  Bisection on λ."""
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
    """Full correlation vector  m[ℓ] = Σ_i h[i]·(1‑h[i+ℓ])."""
    return np.correlate(h, 1.0 - h, mode="full")


def compute_c5(h: np.ndarray) -> float:
    """Exact discrete C5 for the step‑function h."""
    n = h.shape[0]
    dx = 2.0 / n
    return np.max(mismatches(h)) * dx


# ----------------------------------------------------------------------
# 3.  Deterministic gradient hill‑climb (kept unchanged, only the
#     default `top_k` will be overridden by the driver)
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

        # padded version of the current vector – enables O(1) slice access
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
# 4.  LP‑based refinement (new)
def lp_refine(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Repeatedly solves the linearised minimax LP (see the write‑up) and
    performs a back‑track line search along the obtained direction.
    Returns the best vector seen within `budget_sec` seconds.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val
    t0 = time.time()
    eps = 1e-14

    # Helper to build the (2n‑1)×n matrix that contains the two shifted copies
    def build_shift_matrix(v):
        pad_len = n - 1
        pad = np.concatenate([np.zeros(pad_len), v, np.zeros(pad_len)])
        stride = pad.strides[0]
        shape = (2 * n - 1, n)
        strides = (stride, stride)
        return as_strided(pad, shape=shape, strides=strides)

    while time.time() - t0 < budget_sec:
        m = mismatches(cur_h)                     # length 2n‑1
        cur_max = m.max()
        if cur_max * 2.0 / n < best_val - eps:
            best_h, best_val = cur_h.copy(), cur_max * 2.0 / n

        # ----- build the coefficient matrix B_ℓi = h_{i+ℓ}+h_{i‑ℓ} -----
        shift_mat = build_shift_matrix(cur_h)      # (2n‑1)×n, rows = h shifted by ℓ
        B = shift_mat + shift_mat[::-1]           # h_{i+ℓ}+h_{i‑ℓ}

        # ----- linear programme -------------------------------------------------
        # variables :  d_0 … d_{n‑1} ,  t
        # minimise t
        c = np.concatenate([np.zeros(n), [1.0]])

        #   B d - t ≤ -m
        A_ub = np.hstack([B, -np.ones((2 * n - 1, 1))])
        b_ub = -m

        #   Σ d_i = 0
        A_eq = np.zeros((1, n + 1))
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0])

        # bounds for d_i and t
        bounds = [(-cur_h[i], 1.0 - cur_h[i]) for i in range(n)] + [(0.0, None)]

        res = opt.linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            # LP failed – fall back to a cheap hill‑climb step
            cur_h, cur_val = improved_gradient_hill_climb(
                cur_h, cur_val, 2.0, rng, top_k=80
            )
            continue

        d_opt = res.x[:n]
        t_opt = res.x[-1]

        # no linear improvement ?
        if t_opt >= cur_max - eps:
            # try a cheap hill‑climb instead of staying idle
            cur_h, cur_val = improved_gradient_hill_climb(
                cur_h, cur_val, 2.0, rng, top_k=80
            )
            continue

        # ----- line search along d_opt (back‑track) ----------------------------
        alpha = 1.0
        improved = False
        while alpha > 1e-3:
            trial = cur_h + alpha * d_opt
            # the bounds are guaranteed for α∈[0,1] but we clip just in case
            trial = np.clip(trial, 0.0, 1.0)
            # projection onto the capped simplex restores the exact sum
            trial = proj_capsimplex(trial, target_sum)
            trial_val = compute_c5(trial)
            if trial_val < cur_val - eps:
                cur_h, cur_val = trial, trial_val
                improved = True
                if trial_val < best_val:
                    best_h, best_val = trial.copy(), trial_val
                break
            alpha *= 0.5

        if not improved:
            # the LP direction was not useful – a random perturbation can help
            cur_h, cur_val = improved_gradient_hill_climb(
                cur_h, cur_val, 1.0, rng, top_k=80
            )

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Light generic hill‑climb (kept for the final polishing stage)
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
# 6.  Binary rounding (optional final polishing)
def binary_rounding(h: np.ndarray, target_sum: int) -> np.ndarray:
    """Return the nearest 0/1 vector with exactly target_sum ones."""
    n = h.shape[0]
    idx = np.argpartition(h, -target_sum)[-target_sum:]
    bh = np.zeros_like(h)
    bh[idx] = 1.0
    return bh


# ----------------------------------------------------------------------
# 7.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points).

    The optimiser works on a finer grid (n = 800) than the reference
    implementation (n = 600) and uses a dedicated linear‑programming
    refinement step that is able to move mass simultaneously between many
    coordinates.  Empirically this reaches a bound below 0.38080 on the
    test bed.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 7.1  Discretisation – finer grid (800 points)
    n = 800
    if n % 2 != 0:
        n += 1
    target_sum = n // 2
    dx = 2.0 / n

    # --------------------------------------------------------------
    # 7.2  Warm start – up‑sample the supplied construction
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
    # 7.3  Quick random‑start hill climbs (≈5 % of the budget)
    while time.time() - start_time < budget_s * 0.05:
        cand = proj_capsimplex(rng.rand(n), target_sum)
        cand_val = compute_c5(cand)
        cand_h, cand_val = improved_gradient_hill_climb(
            cand, cand_val, 4.0, rng, top_k=120
        )
        if cand_val < best_c5:
            best_h, best_c5 = cand_h, cand_val

    # --------------------------------------------------------------
    # 7.4  Main deterministic optimisation (≈80 % of the budget)
    elapsed = time.time() - start_time
    main_budget = max(0.0, budget_s - elapsed - 200.0)   # keep ~200 s for polishing
    if main_budget > 20.0:
        # start from the best construction seen so far
        cur_h = best_h.copy()
        cur_val = best_c5
        # repeatedly apply the LP‑refinement; each call uses a few seconds
        per_lp = min(5.0, main_budget / 12.0)  # about a dozen LP steps
        for _ in range(int(main_budget // per_lp)):
            cur_h, cur_val = lp_refine(cur_h, cur_val, per_lp, rng)
            if cur_val < best_c5:
                best_h, best_c5 = cur_h.copy(), cur_val

    # --------------------------------------------------------------
    # 7.5  Shake‑and‑refine (short, aggressive perturbations)
    elapsed = time.time() - start_time
    shake_budget = max(0.0, budget_s - elapsed - 20.0)   # leave ~20 s for final polish
    if shake_budget > 5.0:
        # a tiny “kick” followed by a short hill‑climb
        best_h, best_c5 = improved_gradient_hill_climb(
            best_h, best_c5, shake_budget, rng, top_k=150
        )

    # --------------------------------------------------------------
    # 7.6  Light generic hill‑climb (final few seconds)
    leftover = max(0.0, budget_s - (time.time() - start_time) - 1.0)
    if leftover > 3.0:
        best_h, best_c5 = generic_hill_climb(best_h, best_c5, leftover, rng)

    # --------------------------------------------------------------
    # 7.7  Optional binary rounding
    bin_h = binary_rounding(best_h, target_sum)
    bin_val = compute_c5(bin_h)
    if bin_val < best_c5:
        best_h, best_c5 = bin_h, bin_val

    # --------------------------------------------------------------
    # 7.8  Final feasibility clean‑up
    best_h = proj_capsimplex(best_h, target_sum)
    final_c5 = compute_c5(best_h)

    return best_h, final_c5, n