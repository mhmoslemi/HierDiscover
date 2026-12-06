"""
Propose a candidate step‑function using a multi‑peak gradient descent with
momentum, occasional random mass transfers, periodic linear‑programming mixing,
and a short hill‑climbing refinement.

The algorithm works on the simplex {a ≥ 0, Σ a = √(2 n)}.  On this
constraint the evaluation function reduces to max(convolution(a,a)), so the
objective is simply to minimise the peak of the self‑convolution.

Key ideas
---------
* **Active‑set gradient** – instead of using only the single maximal entry,
  all indices whose convolution value is within a tiny tolerance of the
  maximum are taken as active.  The (sub‑)gradient is the sum of the
  corresponding shift‑vectors, computed efficiently via `np.correlate`.
* **Momentum** – a Nesterov‑style momentum term accelerates progress in flat
  regions.
* **Random mass‑transfer moves** – with a small probability a random fraction
  of mass is moved from one coordinate to another; this helps escape shallow
  plateaux.
* **LP mixing** – every `lp_interval` iterations a linear programme
  (HiGHS) is solved:
      maximise Σ g_j
      s.t.   f * g ≤ M   (convolution with the current f)
             g ≥ 0
  The solution g is rescaled to the simplex and mixed with the current
  vector.  This provides a large, directed improvement step.
* **Restart & refinement** – after a long period without improvement the
  iterate is re‑initialised, and after the time budget a cheap hill‑climbing
  phase tries tiny transfers to shave off the last bit.

The routine respects the 1000 s budget, prints periodic progress and returns
the best sequence found as a plain Python list.
"""

import time
import math
import numpy as np
from scipy.optimize import linprog
from scipy import sparse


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
    # Enforce exact sum (numerical safety)
    w *= z / (w.sum() + 1e-20)
    return w


def _active_gradient(a: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """
    Compute the (sub‑)gradient of max(b) using all entries within `tol`
    of the maximum.  Uses correlation for O(n²) work.
    """
    max_b = b.max()
    active = np.isclose(b, max_b, atol=tol, rtol=0.0)
    if not np.any(active):
        # fall back to the single maximal index
        active = np.zeros_like(b, dtype=bool)
        active[np.argmax(b)] = True
    mask = np.asarray(active, dtype=float)      # shape (2n‑1,)
    # gradient_i = 2 * Σ_j a_j * mask[i+j]  for i = 0..n‑1
    grad = 2.0 * np.correlate(mask, a, mode='valid')
    return grad


def _solve_lp_mix(f: np.ndarray, M: float) -> np.ndarray | None:
    """
    Solve the linear programme described in the statement:
        maximise Σ g_j
        s.t.   (f * g)_k ≤ M   for all k
               g_j ≥ 0
    Returns the optimal g (unscaled) or None if the solver fails.
    """
    n = f.size
    rows = []
    cols = []
    data = []
    # Build the (2n‑1) × n constraint matrix A where
    #   (A g)_k = Σ_j f_{k‑j} * g_j   (only terms with 0≤k‑j<n survive)
    for k in range(2 * n - 1):
        lo = max(0, k - (n - 1))
        hi = min(n - 1, k)
        for j in range(lo, hi + 1):
            rows.append(k)
            cols.append(j)
            data.append(f[k - j])
    A = sparse.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    b_ub = np.full(2 * n - 1, M, dtype=float)

    # maximise Σ g  → minimise -Σ g
    c = -np.ones(n, dtype=float)

    res = linprog(c,
                  A_ub=A,
                  b_ub=b_ub,
                  bounds=[(0, None)] * n,
                  method='highs',
                  options={'presolve': True, 'time_limit': 30.0})  # 30 s per LP max
    if res.success:
        return res.x
    return None


def propose_candidate(seed: int = 12345, budget_s: int = 1000, **kwargs):
    """
    Search for a non‑negative sequence that minimises `evaluate_sequence`.
    Returns the best sequence found within the allotted time.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + budget_s - 5.0          # small safety margin

    # ------------------------------------------------------------------
    # Problem size
    if 'height_sequence_1' in globals():
        base_seq = np.asarray(height_sequence_1, dtype=float)
        n = base_seq.size
    else:
        n = 2000
        base_seq = None

    target_l1 = math.sqrt(2.0 * n)            # the normalisation used by evaluate_sequence

    # ------------------------------------------------------------------
    # Initial point (simplex)
    if base_seq is not None and np.random.rand() < 0.5:
        a = base_seq.copy()
        s = a.sum()
        if s == 0:
            a = np.full(n, target_l1 / n)
        else:
            a = a * (target_l1 / s)
    else:
        # random point on the simplex
        rand = np.random.rand(n)
        a = _project_to_simplex(rand, target_l1)

    a = np.maximum(a, 0.0)

    # best-so‑far bookkeeping
    b = np.convolve(a, a)
    best_score = float(b.max())
    best_seq = a.copy()
    print(f"[INIT] n={n}, initial max‑conv={best_score:.6f}")

    # ------------------------------------------------------------------
    # Hyper‑parameters
    iteration = 0
    no_improve = 0
    beta = 0.85                 # momentum coefficient
    step_factor = 0.8           # base step scaling
    decay = 2e-4                # step decay
    prob_random = 0.10          # probability of a random mass move
    restart_thr = 2500          # iterations without improvement → restart
    lp_interval = 8000          # how often to call the LP mixing step
    lp_mix_factor = 0.5         # convex‑combination weight when mixing with LP solution
    tol_active = 1e-12          # tolerance for active‑set detection
    temperature_start = 0.02    # simulated‑annealing temperature (for occasional uphill)
    temperature_decay = 1e-5

    # ------------------------------------------------------------------
    while time.time() < deadline:
        iteration += 1

        # ------------------------------------------------------------------
        # Compute convolution and active‑set gradient
        b = np.convolve(a, a)
        max_b = b.max()
        grad = _active_gradient(a, b, tol=tol_active)

        # Momentum update
        eta = step_factor / (1.0 + iteration * decay)
        # (negative gradient direction)
        v = beta * getattr(propose_candidate, "_momentum", np.zeros_like(a)) - eta * grad
        propose_candidate._momentum = v          # store momentum for next iteration

        # Candidate after gradient + momentum
        cand = a + v
        cand = _project_to_simplex(cand, target_l1)

        # ------------------------------------------------------------------
        # Random exploratory mass transfer
        if np.random.rand() < prob_random:
            i, j = np.random.choice(n, 2, replace=False)
            # transfer a random fraction (up to 20 %) of the source mass
            frac = np.random.rand() * 0.2
            delta = frac * a[i]
            cand[i] -= delta
            cand[j] += delta
            cand = np.maximum(cand, 0.0)
            cand = _project_to_simplex(cand, target_l1)

        # ------------------------------------------------------------------
        # Evaluate candidate (the score is just max_b because Σa == target_l1)
        b_cand = np.convolve(cand, cand)
        cur_score = float(b_cand.max())

        # Simulated‑annealing acceptance of slight uphill moves
        if cur_score < best_score - 1e-9:
            best_score = cur_score
            best_seq = cand.copy()
            a = cand
            no_improve = 0
            propose_candidate._momentum = np.zeros_like(a)   # reset momentum after improvement
        else:
            # accept worse with small probability to escape
            temp = max(temperature_start * math.exp(-temperature_decay * iteration), 1e-8)
            accept_prob = math.exp(-(cur_score - best_score) / temp)
            if np.random.rand() < accept_prob:
                a = cand           # keep the uphill move
                no_improve = 0
                # keep momentum (do not reset)
            else:
                # reject – stay at previous a
                no_improve += 1

        # ------------------------------------------------------------------
        # Periodic LP mixing (global improvement step)
        if iteration % lp_interval == 0:
            # Solve LP for the current iterate
            g0 = _solve_lp_mix(a, max_b)
            if g0 is not None:
                sum_g = g0.sum()
                if sum_g > 0:
                    g = g0 * (target_l1 / sum_g)          # rescale to the simplex
                    # convex combination
                    a = (1.0 - lp_mix_factor) * a + lp_mix_factor * g
                    a = _project_to_simplex(a, target_l1)
                    # reset momentum after a large jump
                    propose_candidate._momentum = np.zeros_like(a)
                    # re‑evaluate after mixing
                    b = np.convolve(a, a)
                    max_b = float(b.max())
                    if max_b < best_score - 1e-9:
                        best_score = max_b
                        best_seq = a.copy()
                        no_improve = 0
                        print(f"[{iteration:06d}]  LP‑mix improved score to {best_score:.6f}")

        # ------------------------------------------------------------------
        # Restart if stuck
        if no_improve >= restart_thr:
            rand = np.random.rand(n)
            a = _project_to_simplex(rand, target_l1)
            propose_candidate._momentum = np.zeros_like(a)
            no_improve = 0
            print(f"[{iteration:06d}]  RESTART (stagnation)")

        # ------------------------------------------------------------------
        # Light progress output
        if iteration % 2000 == 0:
            elapsed = time.time() - start
            print(f"[{iteration:06d}]  elapsed={elapsed:.1f}s, best max‑conv={best_score:.6f}")

        # Stop early if we beat the target bound
        if best_score < 1.503:
            print(f"[{iteration:06d}]  Achieved target bound {best_score:.6f}")
            break

    # ------------------------------------------------------------------
    # Final hill‑climbing refinement (very cheap)
    a = best_seq.copy()
    for _ in range(5000):
        i, j = np.random.choice(n, 2, replace=False)
        eps = a[i] * 0.01
        if eps == 0:
            continue
        a_candidate = a.copy()
        a_candidate[i] -= eps
        a_candidate[j] += eps
        # projection not needed (ℓ1‑norm unchanged, non‑negativity holds)
        b_cand = np.convolve(a_candidate, a_candidate)
        cand_score = float(b_cand.max())
        if cand_score < best_score - 1e-12:
            a = a_candidate
            best_score = cand_score
            best_seq = a_candidate.copy()

    total = time.time() - start
    print(f"[DONE] iterations={iteration}, time={total:.1f}s, best max‑conv={best_score:.6f}")

    # Return plain Python list
    return best_seq.tolist()