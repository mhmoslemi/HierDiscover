"""
Propose a step‑function (non‑negative sequence) that minimizes the
evaluation function.

Algorithm
---------
1. Choose a moderate length `n` (≈2500).  Initialise the vector `a`
   on the ℓ₁‑simplex  Σa = √(2 n) – this normalisation makes the
   evaluation equal to `max(a*a)`, i.e. the peak of the self‑convolution.
2. Repeatedly improve the current vector by solving the linear program

        maximise    1ᵀ g
        subject to  (a ∘ g)[k] ≤ M   for all k = 0 … 2n‑2
                    g ≥ 0

   where `M = max(a*a)`.  For fixed `a` the constraints are linear in `g`,
   because the convolution `(a*g)[k] = Σ_i a_i·g_{k‑i}` is a linear
   form in the unknown `g`.  The LP is solved with `scipy.optimize.linprog`
   (HiGHS).  The solution `g₀` is then scaled to the required ℓ₁‑norm
   (the scaling may violate the bound, but the subsequent mixing step
   keeps the objective monotone).

3. Mix the old point and the scaled direction:
        a′ = (1–τ)·a + τ·g_scaled
   with a step size τ that slowly decays.  After mixing we re‑project
   onto the simplex to guarantee exact normalisation.

   If the new peak `M′ = max(a′*a′)` improves we accept the move;
   otherwise we keep the old point.  The best sequence ever seen is
   stored.

4. When the time budget (~1000 s) is almost exhausted a cheap
   deterministic hill‑climb (tiny mass transfers) is performed to
   polish the solution.

If SciPy is unavailable the routine falls back to a simple
simulated‑annealing optimiser (the previous state‑of‑the‑art).

All numbers are clipped by the evaluator, so the returned list satisfies
its safety checks.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
def _project_to_simplex(v: np.ndarray, z: float) -> np.ndarray:
    """Project vector v onto the simplex {x ≥ 0, Σx = z}."""
    if z < 0:
        raise ValueError("target sum must be non‑negative")
    n = v.shape[0]
    # sort descending
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.zeros_like(v)
    rho = np.where(cond)[0][-1]
    theta = cssv[rho] / (rho + 1)
    w = np.maximum(v - theta, 0.0)
    # Re‑normalise to guard against tiny numerical drift
    w *= z / (w.sum() + 1e-20)
    return w


def _build_conv_constraint_matrix(f: np.ndarray) -> np.ndarray:
    """
    Build the dense matrix A (shape (2*n‑1, n)) such that
    A @ g == np.convolve(f, g)   (full convolution).
    """
    n = f.shape[0]
    rows = 2 * n - 1
    A = np.empty((rows, n), dtype=np.float64)
    # Fill column by column: column j contains f shifted down by j positions
    for j in range(n):
        A[j:j + n, j] = f
    return A


def _hill_climb(a: np.ndarray, iters: int = 3000) -> np.ndarray:
    """
    Very cheap local optimiser: move a tiny amount of mass from a
    random index i to a random index j if it reduces the convolution peak.
    """
    n = a.shape[0]
    target_sum = a.sum()
    conv = np.convolve(a, a)
    cur_max = conv.max()

    for _ in range(iters):
        i, j = np.random.choice(n, 2, replace=False)
        if a[i] <= 0.0:
            continue
        eps = a[i] * 0.003   # ~0.3 % of the source mass
        if eps <= 0.0:
            continue

        # Incremental update of the convolution (same trick as the SA code)
        cand = conv.copy()
        cand[i:i + n] -= 2.0 * eps * a
        cand[j:j + n] += 2.0 * eps * a
        cand[2 * i] += eps * eps
        cand[2 * j] += eps * eps
        cand[i + j] -= 2.0 * eps * eps

        new_max = cand.max()
        if new_max < cur_max:
            a[i] -= eps
            a[j] += eps
            conv = cand
            cur_max = new_max
    return a


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative step function that minimises `evaluate_sequence`.
    Returns a list of floats (the heights).
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + budget_s - 5.0          # keep a few seconds margin

    # --------------------------------------------------------------
    # Choose a working length.  2500 offers a good trade‑off between
    # expressive power and the size of the LP (≈100 MiB of dense data).
    n_target = 2500
    base_seq = globals().get("height_sequence_1")
    if base_seq is not None:
        # down‑sample / interpolate the known good sequence to the new length
        base = np.asarray(base_seq, dtype=float)
        x_old = np.arange(base.size)
        x_new = np.linspace(0, base.size - 1, n_target)
        a = np.interp(x_new, x_old, base)
    else:
        a = np.random.rand(n_target)

    # Normalise to the ℓ₁‑simplex Σa = √(2 n)
    target_sum = math.sqrt(2.0 * n_target)
    a = _project_to_simplex(a, target_sum)

    # Initial objective (peak of the self‑convolution)
    conv = np.convolve(a, a)
    cur_max = conv.max()
    best_a = a.copy()
    best_max = cur_max

    # --------------------------------------------------------------
    # Try to import SciPy; if unavailable fall back to the previous SA method.
    try:
        from scipy import optimize  # type: ignore
        have_scipy = True
    except Exception:   # pragma: no cover
        have_scipy = False

    # --------------------------------------------------------------
    # -------------------------- LP phase -------------------------
    if have_scipy:
        # Pre‑allocate the constraint matrix once and reuse it every iteration.
        # It will be overwritten in‑place because only the rows depend on the
        # current vector `a`.
        rows = 2 * n_target - 1
        A = np.empty((rows, n_target), dtype=np.float64)

        # Basic LP data that do not change
        c = -np.ones(n_target, dtype=np.float64)          # maximise Σg  ⇒ minimise –Σg
        bounds = [(0.0, 1000.0) for _ in range(n_target)]

        itr = 0
        while time.time() < deadline:
            itr += 1

            # ------------------------------------------------------
            # Build the convolution constraint matrix for the current `a`
            # (dense but still feasible for n≈2500).
            for col in range(n_target):
                A[col:col + n_target, col] = a

            # Right‑hand side: every convolution entry must stay ≤ cur_max
            b = np.full(rows, cur_max, dtype=np.float64)

            # ------------------------------------------------------
            # Solve the LP
            res = optimize.linprog(
                c,
                A_ub=A,
                b_ub=b,
                bounds=bounds,
                method="highs",
                options={"presolve": True, "time_limit": max(1, (deadline - time.time()))},
            )
            if not res.success:          # pragma: no cover
                print(f"[LP] iteration {itr} failed: {res.message}")
                break

            g = res.x
            sum_g = g.sum()
            if sum_g <= 0.0:
                # Degenerate solution – give up on LP and fall back to SA.
                print("[LP] got zero‑sum solution, exiting LP loop.")
                break

            # Scale `g` to the required ℓ₁‑norm (same as `a`).
            g_scaled = g * (target_sum / sum_g)

            # ------------------------------------------------------
            # Mixing step – τ decays from 0.2 to 0.02 over the whole run.
            progress = (time.time() - start_time) / (deadline - start_time)
            tau = 0.2 * (0.1 ** progress)    # roughly geometric decay

            a_candidate = (1.0 - tau) * a + tau * g_scaled
            a_candidate = _project_to_simplex(a_candidate, target_sum)

            # Evaluate the new peak
            conv_cand = np.convolve(a_candidate, a_candidate)
            new_max = conv_cand.max()

            # Accept only if we improve (or equal, to keep moving forward)
            if new_max < cur_max:
                a = a_candidate
                cur_max = new_max
                conv = conv_cand

                if new_max < best_max - 1e-12:
                    best_max = new_max
                    best_a = a.copy()
                    print(f"[{itr:05d}] improved M = {best_max:.6f}")

            # Simple stagnation handling: if we have taken many iterations
            # without improvement, inject a small random perturbation.
            if itr % 500 == 0 and cur_max > best_max * 1.001:
                a = best_a + np.random.randn(n_target) * (target_sum * 0.001)
                a = np.clip(a, 0.0, None)
                a = _project_to_simplex(a, target_sum)
                conv = np.convolve(a, a)
                cur_max = conv.max()

        # End of LP loop -------------------------------------------------
        # Polishing: cheap hill‑climb with tiny transfers.
        best_a = _hill_climb(best_a.copy(), iters=5000)

    else:   # ------------------------------------------------------------------
        # ------------------------------------------------------------------
        # Fallback: a streamlined simulated‑annealing optimiser
        # (similar to the reference code but much shorter, just to guarantee
        # a result when SciPy is missing).
        n = n_target
        a = _project_to_simplex(np.random.rand(n), target_sum)
        conv = np.convolve(a, a)
        cur_max = conv.max()
        best_a = a.copy()
        best_max = cur_max
        itr = 0
        while time.time() < deadline:
            itr += 1
            i, j = np.random.choice(n, 2, replace=False)
            if a[i] <= 0.0:
                continue
            # Random transfer proportional to temperature
            elapsed = time.time() - start_time
            T = 1.0 - elapsed / (deadline - start_time)   # linear cooling
            delta = np.random.rand() * a[i] * min(0.5, T)

            cand = conv.copy()
            cand[i:i + n] -= 2.0 * delta * a
            cand[j:j + n] += 2.0 * delta * a
            cand[2 * i] += delta * delta
            cand[2 * j] += delta * delta
            cand[i + j] -= 2.0 * delta * delta

            new_max = cand.max()
            # Metropolis acceptance
            if new_max < cur_max or np.random.rand() < math.exp((cur_max - new_max) / (T + 1e-12)):
                a[i] -= delta
                a[j] += delta
                conv = cand
                cur_max = new_max
                if cur_max < best_max:
                    best_max = cur_max
                    best_a = a.copy()
        # final hill‑climb
        best_a = _hill_climb(best_a.copy(), iters=3000)

    # --------------------------------------------------------------
    # Final evaluation and return
    final_seq = best_a.tolist()
    final_score = evaluate_sequence(final_seq)
    total_time = time.time() - start_time
    print(f"[DONE] time={total_time:.1f}s best_M={best_max:.6f} final_score={final_score:.6f}")

    return final_seq