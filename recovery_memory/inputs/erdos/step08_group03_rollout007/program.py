# --------------------------------------------------------------
#  Erdős minimum‑overlap C5 optimisation – LP + hill‑climb
# --------------------------------------------------------------

import time
import numpy as np
import scipy.optimize as opt
import scipy.special as sp

# ----------------------------------------------------------------------
# 1.  Projection onto the capped simplex {0 ≤ x ≤ 1, Σx = s}
def proj_capsimplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection of v onto {0≤x≤1, Σx=s}."""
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
# 3.  Gradient of each shift  (used by the LP)
def grad_matrix(h: np.ndarray) -> np.ndarray:
    """
    Return matrix G with shape (2n‑1, n) where
    G[ℓ,i] = ∂/∂h_i   Σ_j h_j·(1‑h_{j+ℓ}) = 1‑h_{i+ℓ}‑h_{i‑ℓ}
    (out‑of‑range indices are taken as 0).
    """
    n = h.shape[0]
    G = np.empty((2 * n - 1, n), dtype=np.float64)
    for shift in range(-(n - 1), n):           # ℓ ∈ [-(n‑1) .. n‑1]
        row = shift + (n - 1)                 # index in G
        if shift >= 0:
            h_plus = np.concatenate([h[shift:], np.zeros(shift)])
            h_minus = np.concatenate([np.zeros(shift), h[: n - shift]])
        else:
            s = -shift
            h_plus = np.concatenate([np.zeros(s), h[: n - s]])
            h_minus = np.concatenate([h[s:], np.zeros(s)])
        G[row, :] = 1.0 - h_plus - h_minus
    return G


# ----------------------------------------------------------------------
# 4.  Linear‑programming refinement
def lp_refine(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
) -> (np.ndarray, float):
    """
    Repeatedly solve a linear programme that seeks the best feasible
    infinitesimal move Δ of the current vector h.
    The LP is
        min   t
        s.t.  mℓ + (∇ℓh)·Δ ≤ t   for all ℓ
              ΣΔ = 0
              -h ≤ Δ ≤ 1‑h .
    The solution is applied (with a simple back‑tracking line search) as long
    as it yields a genuine improvement of the true discrete C5.
    """
    t0 = time.time()
    n = h.shape[0]
    best_h = h.copy()
    best_val = cur_val
    eps = 1e-12

    while time.time() - t0 < budget_sec:
        # current mismatch vector
        m = mismatches(best_h)
        cur_max = m.max()
        # gradient matrix
        G = grad_matrix(best_h)                     # (2n‑1, n)

        # ---- build the LP ------------------------------------------------
        # variables: Δ_0 … Δ_{n‑1}, t
        c = np.zeros(n + 1)
        c[-1] = 1.0                                 # minimise t

        # equality ΣΔ = 0
        A_eq = np.zeros((1, n + 1))
        A_eq[0, :n] = 1.0
        b_eq = np.array([0.0])

        # inequalities  G·Δ - t ≤ -m
        A_ub = np.hstack([G, -np.ones((2 * n - 1, 1))])
        b_ub = -m.astype(np.float64)

        # bounds for Δ_i and t
        bounds = [(-best_h[i], 1.0 - best_h[i]) for i in range(n)]
        bounds.append((None, None))                # t unrestricted

        # solve
        res = opt.linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={"presolve": True, "time_limit": max(1.0, budget_sec - (time.time() - t0))},
        )
        if not res.success:
            break

        Δ = res.x[:n]
        t_lin = res.x[-1]

        # no linear improvement → stop
        if t_lin >= cur_max - 1e-12:
            break

        # try the full step
        h_trial = best_h + Δ
        val_trial = compute_c5(h_trial)
        if val_trial < best_val - eps:
            best_h, best_val = h_trial, val_trial
            continue

        # otherwise back‑track (α·Δ)
        improved = False
        for factor in (0.5, 0.25, 0.1):
            h_trial = best_h + factor * Δ
            val_trial = compute_c5(h_trial)
            if val_trial < best_val - eps:
                best_h, best_val = h_trial, val_trial
                improved = True
                break
        if not improved:
            break

    return best_h, best_val


# ----------------------------------------------------------------------
# 5.  Deterministic gradient hill‑climb (pairwise mass transfer)
def improved_gradient_hill_climb(
    h: np.ndarray,
    cur_val: float,
    budget_sec: float,
    rng: np.random.RandomState,
    top_k: int = 80,
) -> (np.ndarray, float):
    """
    Pairwise mass‑transfer hill‑climb.  For each (src,dst) pair the
    analytically optimal transfer δ is computed (the max of a piecewise‑linear
    function).  The best improving move is performed.  The routine stops when
    the allocated time expires.
    """
    n = h.shape[0]
    target_sum = n // 2
    best_h = h.copy()
    best_val = cur_val
    cur_h = h.copy()
    cur_val = cur_val

    step = 0.45               # maximal allowed transfer in a single move
    eps = 1e-14
    t0 = time.time()
    pad_len = n               # zero padding on each side

    while time.time() - t0 < budget_sec:
        # --------------------------------------------------------------
        # (1) mismatch vector and the current worst shift
        m = mismatches(cur_h)                     # length 2n‑1
        worst_idx = int(np.argmax(m))
        worst_shift = worst_idx - (n - 1)         # ℓ* ∈ [-(n‑1),(n‑1)]

        # --------------------------------------------------------------
        # (2) sub‑gradient of the worst shift
        if worst_shift >= 0:
            h_plus = np.concatenate([cur_h[worst_shift:], np.zeros(worst_shift)])
            h_minus = np.concatenate([np.zeros(worst_shift), cur_h[: n - worst_shift]])
        else:
            s = -worst_shift
            h_plus = np.concatenate([np.zeros(s), cur_h[: n - s]])
            h_minus = np.concatenate([cur_h[s:], np.zeros(s)])
        grad = 1.0 - h_plus - h_minus          # shape (n,)

        # --------------------------------------------------------------
        # (3) source / destination candidates
        src_cand = np.where((grad > 1e-9) & (cur_h > 1e-12))[0]
        dst_cand = np.where((grad < -1e-9) & (cur_h < 1.0 - 1e-12))[0]

        if src_cand.size == 0 or dst_cand.size == 0:
            # random fallback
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
                step = min(0.5, step * 1.07)
            else:
                step *= 0.93
            continue

        # keep only the most extreme candidates
        src_sorted = src_cand[np.argsort(-grad[src_cand])]
        dst_sorted = dst_cand[np.argsort(grad[dst_cand])]
        src_top = src_sorted[:top_k]
        dst_top = dst_sorted[:top_k]

        # occasional extra random diversification
        if src_cand.size > top_k and rng.rand() < 0.25:
            extra_src = rng.choice(src_cand, size=min(5, src_cand.size), replace=False)
            src_top = np.unique(np.concatenate([src_top, extra_src]))
        if dst_cand.size > top_k and rng.rand() < 0.25:
            extra_dst = rng.choice(dst_cand, size=min(5, dst_cand.size), replace=False)
            dst_top = np.unique(np.concatenate([dst_top, extra_dst]))

        # --------------------------------------------------------------
        # (4) padded version of the current vector – enables O(1) slice access
        pad = np.concatenate([np.zeros(pad_len), cur_h, np.zeros(pad_len)])

        best_pair_val = cur_val
        best_pair_src = -1
        best_pair_dst = -1
        best_pair_delta = 0.0

        # --------------------------------------------------------------
        # (5) evaluate every candidate (src,dst) pair
        for src in src_top:
            src_vec = pad[src + 1 : src + 1 + 2 * n - 1]        # h_{src+ℓ}
            src_sum = src_vec + src_vec[::-1]                 # h_{src+ℓ}+h_{src‑ℓ}
            for dst in dst_top:
                if src == dst:
                    continue
                max_transfer = min(step, cur_h[src], 1.0 - cur_h[dst])
                if max_transfer <= 0.0:
                    continue
                dst_vec = pad[dst + 1 : dst + 1 + 2 * n - 1]
                dst_sum = dst_vec + dst_vec[::-1]

                # slope of each shift when moving δ from src to dst
                slope = src_sum - dst_sum                    # length 2n‑1

                # ------------------------------------------------------
                # optimal δ for this pair (piecewise‑linear max)
                b_star = m[worst_idx]                        # current worst value
                s_star = slope[worst_idx]                    # its slope (≤0)

                cand = [0.0, max_transfer]                   # always check the ends

                # intersections where another shift overtakes the current worst
                mask = (slope > s_star) & (m < b_star)
                if np.any(mask):
                    numer = m[mask] - b_star
                    denom = s_star - slope[mask]            # negative numbers
                    inter = numer / denom                    # positive intersections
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
        # (6) apply the best improving pair (if any)
        if best_pair_val < cur_val - eps:
            cur_h[best_pair_src] -= best_pair_delta
            cur_h[best_pair_dst] += best_pair_delta
            cur_val = best_pair_val
            if cur_val < best_val:
                best_h, best_val = cur_h.copy(), cur_val
            step = min(0.5, step * 1.07)   # be a little bolder after success
        else:
            step *= 0.90                 # shrink step if no improvement

        # occasional re‑projection to keep feasibility
        if rng.rand() < 0.001:
            cur_h = proj_capsimplex(cur_h, target_sum)

    return best_h, best_val


# ----------------------------------------------------------------------
# 6.  Light generic hill‑climb (pure random transfers)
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
# 7.  Construction utilities
def random_binary_start(n: int, rng: np.random.RandomState) -> np.ndarray:
    """Binary vector with exactly n/2 ones (shuffled)."""
    half = n // 2
    v = np.zeros(n)
    v[:half] = 1.0
    rng.shuffle(v)
    return v


def smooth_cosine_start(n: int) -> np.ndarray:
    """Smooth cosine start: h(x)=½(1+cos(π(x‑1))) sampled on the grid."""
    x = np.linspace(0.0, 2.0, n, endpoint=False)
    h = 0.5 * (1.0 + np.cos(np.pi * (x - 1.0)))
    target = n // 2
    return proj_capsimplex(h, target)


# ----------------------------------------------------------------------
# 8.  Main optimisation driver
def run(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Returns a triple (h_values, c5_bound, n_points) satisfying the
    Erdős minimum‑overlap constraints and (hopefully) beating the target
    0.38080.
    """
    rng = np.random.RandomState(seed)
    start_time = time.time()

    # --------------------------------------------------------------
    # 8.1 Choose a discretisation size – 600 points give a good trade‑off.
    n = 600
    target_sum = n // 2

    # --------------------------------------------------------------
    # 8.2 Initial vector (use the supplied one if it has the right size,
    #      otherwise fall back to a random binary start)
    try:
        init = np.asarray(initial_h_values, dtype=float)
        if init.shape[0] == n:
            h0 = init.copy()
        else:
            h0 = random_binary_start(n, rng)
    except Exception:
        h0 = random_binary_start(n, rng)

    h0 = proj_capsimplex(np.clip(h0, 0.0, 1.0), target_sum)
    cur_val = compute_c5(h0)

    # --------------------------------------------------------------
    # 8.3 Linear‑programming refinement (≈ 30 % of the total budget)
    elapsed = time.time() - start_time
    time_for_lp = max(5.0, min(budget_s - elapsed - 200.0, 300.0))
    if time_for_lp > 5.0:
        h0, cur_val = lp_refine(h0, cur_val, time_for_lp, rng)

    # --------------------------------------------------------------
    # 8.4 Deterministic gradient hill‑climb (bulk of the remaining time)
    elapsed = time.time() - start_time
    time_left = budget_s - elapsed - 50.0               # reserve some seconds
    if time_left > 5.0:
        h0, cur_val = improved_gradient_hill_climb(
            h0, cur_val, time_left, rng, top_k=120
        )

    # --------------------------------------------------------------
    # 8.5 Final light polishing with a random hill‑climb
    elapsed = time.time() - start_time
    time_left = budget_s - elapsed - 2.0
    if time_left > 2.0:
        h0, cur_val = generic_hill_climb(h0, cur_val, time_left, rng)

    # --------------------------------------------------------------
    # 8.6 Clean‑up – final projection (numerical drift may have accumulated)
    h0 = proj_capsimplex(h0, target_sum)
    final_c5 = compute_c5(h0)

    return h0, final_c5, n