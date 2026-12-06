"""
Hybrid local search for the step‑function bound.

The optimizer works on a vector a ≥ 0 normalised to
    sum(a) = sqrt(2·n)       (n = len(a))

The objective after normalisation is simply max(conv(a,a)).
The algorithm mixes three complementary move types

1.  Simulated‑annealing mass‑transfer (O(n) incremental convolution
    update).
2.  Projected gradient descent on the active convolution peak.
3.  Periodic active‑set linear‑programming step:
    given the current a and its peak M, maximise Σb
    subject to (a * b)_k ≤ M for a small set of “active’’ indices k.
    The optimiser returns a new candidate g which is rescaled to the
    required ℓ₁‑norm and accepted if it reduces the peak.

A simple restart‑on‑stagnation and a final deterministic hill‑climb
polish the best solution found before the time budget expires.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project onto the simplex {x ≥ 0, sum(x) = z} (Euclidean projection)."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # compensate for tiny numerical drift
    w *= z / (w.sum() + 1e-20)
    return w


# ----------------------------------------------------------------------
def _max_convolution(a: np.ndarray) -> np.ndarray:
    """
    Full self‑convolution a*a using an FFT of power‑of‑two size.
    Returns a 1‑D array of length 2*len(a)-1.
    """
    n = a.shape[0]
    size = 1 << ((2 * n - 2).bit_length())   # next power of two ≥ 2n‑1
    fa = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(fa * fa, n=size)[: 2 * n - 1]
    return conv


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                      budget_s: int = 1000,
                      **kwargs) -> list[float]:
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.

    The routine keeps the vector on the ℓ₁‑simplex, mixes
    simulated‑annealing transfers, projected‑gradient steps and
    an active‑set linear‑programming improvement that is executed
    periodically.  It respects the given time budget and returns the
    best sequence found as a plain Python list.
    """
    np.random.seed(seed)
    start_time = time.time()
    # keep a small safety margin for the final evaluation
    deadline = start_time + budget_s - 5.0

    # --------------------------------------------------------------
    #  Initialise length and starting vector
    base_seq = globals().get("height_sequence_1")
    if base_seq is not None:
        base_seq = np.asarray(base_seq, dtype=float)
        n0 = base_seq.size
    else:
        n0 = 1500

    # target size – a few thousand entries give a good trade‑off
    n_target = min(8000, max(2000, int(2.2 * n0)))

    if base_seq is not None:
        # linear interpolation to the new length
        x_old = np.arange(n0)
        x_new = np.linspace(0, n0 - 1, n_target)
        a = np.interp(x_new, x_old, base_seq)
    else:
        a = np.random.rand(n_target)

    target_sum = math.sqrt(2.0 * n_target)
    a = _project_to_simplex(a, target_sum)

    # --------------------------------------------------------------
    #  Initial state
    conv = _max_convolution(a)
    cur_max = float(conv.max())
    best_seq = a.copy()
    best_max = cur_max
    last_improve = 0

    # --------------------------------------------------------------
    #  Hyper‑parameters
    prob_grad = 0.2          # probability of a gradient step
    prob_lp   = 0.02         # probability of an LP improvement step
    t0 = 1.0
    tf = 1e-5
    max_no_improve = 300_000   # restart after this many stagnant iterations
    it = 0
    n = n_target

    # --------------------------------------------------------------
    while time.time() < deadline:
        it += 1

        # ----- temperature (exponential cooling) -----
        elapsed = time.time() - start_time
        ratio = elapsed / (deadline - start_time)
        T = t0 * (tf / t0) ** ratio

        move_type = np.random.rand()

        # ----------------------------------------------------
        #  1) Active‑set linear programming improvement
        # ----------------------------------------------------
        if move_type < prob_lp:
            # choose a small set of indices where the convolution is large
            K = 50
            K = min(K, conv.size)
            active_idx = np.argpartition(-conv, K)[:K]

            M = cur_max
            # build a dense constraint matrix A_ub @ b ≤ M
            A_ub = np.zeros((len(active_idx), n), dtype=float)
            for row, k in enumerate(active_idx):
                i_start = max(0, k - (n - 1))
                i_end   = min(k, n - 1)
                # a[i] multiplies b[k-i]
                # fill the row
                idx_i = np.arange(i_start, i_end + 1, dtype=int)
                idx_j = k - idx_i
                A_ub[row, idx_j] = a[idx_i]

            b_ub = np.full(len(active_idx), M, dtype=float)

            # maximise Σb  ↔ minimise –Σb
            c_obj = -np.ones(n, dtype=float)
            bounds = [(0, None)] * n
            # the HiGHS solver from SciPy is fast for small dense LPs
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub,
                          bounds=bounds, method='highs',
                          options={'presolve': True, 'time_limit': 8})

            if res.success:
                b_opt = res.x
                sum_b = b_opt.sum()
                if sum_b > 1e-12:
                    scale = target_sum / sum_b
                    g = b_opt * scale
                    conv_g = _max_convolution(g)
                    max_g = float(conv_g.max())
                    # accept the LP candidate (Metropolis criterion)
                    if max_g < cur_max or np.random.rand() < math.exp((cur_max - max_g) / (T + 1e-20)):
                        a = g
                        conv = conv_g
                        cur_max = max_g
                        if cur_max < best_max - 1e-12:
                            best_max = cur_max
                            best_seq = a.copy()
                            last_improve = it
                        continue   # go to next iteration

        # ----------------------------------------------------
        #  2) Projected gradient step (sub‑gradient of the max entry)
        # ----------------------------------------------------
        elif move_type < prob_lp + prob_grad:
            k_max = int(np.argmax(conv))
            # gradient of (a*a)_k_max w.r.t. a
            grad = np.zeros_like(a)
            lo = max(0, k_max - (n - 1))
            hi = min(n - 1, k_max)
            idx = np.arange(lo, hi + 1, dtype=int)
            grad[idx] = 2.0 * a[k_max - idx]

            step = T * 0.6
            a_cand = a - step * grad
            a_cand = np.maximum(a_cand, 0.0)
            a_cand = _project_to_simplex(a_cand, target_sum)

            conv_cand = _max_convolution(a_cand)
            new_max = float(conv_cand.max())
            if new_max < cur_max or np.random.rand() < math.exp((cur_max - new_max) / (T + 1e-20)):
                a = a_cand
                conv = conv_cand
                cur_max = new_max

        # ----------------------------------------------------
        #  3) Simple SA mass transfer (incremental convolution update)
        # ----------------------------------------------------
        else:
            i, j = np.random.choice(n, 2, replace=False)
            if a[i] <= 0.0:
                continue
            max_transfer = a[i] * min(0.5, T)
            if max_transfer <= 0.0:
                continue
            delta = np.random.rand() * max_transfer

            # incremental update of the full convolution
            conv_cand = conv.copy()
            conv_cand[i:i + n] -= 2.0 * delta * a
            conv_cand[j:j + n] += 2.0 * delta * a
            conv_cand[2 * i] += delta * delta
            conv_cand[2 * j] += delta * delta
            conv_cand[i + j] -= 2.0 * delta * delta

            new_max = float(conv_cand.max())
            if new_max < cur_max or np.random.rand() < math.exp((cur_max - new_max) / (T + 1e-20)):
                a[i] -= delta
                a[j] += delta
                conv = conv_cand
                cur_max = new_max

        # ----------------------------------------------------
        #  Record best solution
        # ----------------------------------------------------
        if cur_max < best_max - 1e-12:
            best_max = cur_max
            best_seq = a.copy()
            last_improve = it

        # ----------------------------------------------------
        #  Stagnation handling (restart around the best point)
        # ----------------------------------------------------
        if it - last_improve > max_no_improve:
            a = best_seq.copy()
            a += np.random.randn(n) * (target_sum * 0.001)
            a = np.maximum(a, 0.0)
            a = _project_to_simplex(a, target_sum)
            conv = _max_convolution(a)
            cur_max = float(conv.max())
            last_improve = it
            print(f"[{it:07d}] RESTART – cur_max={cur_max:.6f}")

        # ----------------------------------------------------
        #  Light progress reporting
        # ----------------------------------------------------
        if it % 200_000 == 0:
            elapsed = time.time() - start_time
            print(f"[{it:07d}] elapsed={elapsed:.1f}s cur_max={cur_max:.6f} best_max={best_max:.6f}")

    # ------------------------------------------------------------------
    #  Final deterministic hill‑climb (tiny transfers)
    # ------------------------------------------------------------------
    a = best_seq.copy()
    conv = _max_convolution(a)
    cur_max = float(conv.max())
    for _ in range(10_000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01
        if eps <= 0.0:
            continue
        conv_cand = conv.copy()
        conv_cand[i:i + n] -= 2.0 * eps * a
        conv_cand[j:j + n] += 2.0 * eps * a
        conv_cand[2 * i] += eps * eps
        conv_cand[2 * j] += eps * eps
        conv_cand[i + j] -= 2.0 * eps * eps
        new_max = float(conv_cand.max())
        if new_max < cur_max:
            a[i] -= eps
            a[j] += eps
            conv = conv_cand
            cur_max = new_max

    total_time = time.time() - start_time
    final_score = evaluate_sequence(a.tolist())
    print(f"[DONE] total_time={total_time:.1f}s best_max={cur_max:.6f} final_score={final_score:.6f}")

    # return a plain Python list as required by the driver
    return a.tolist()