"""
Propose a step‑function sequence that minimises `evaluate_sequence`.

The algorithm is a three‑phase stochastic optimiser.

1. **Long gradient descent runs** – for each randomly chosen length `n`
   we initialise a feasible non‑negative vector on the ℓ₁‑simplex
   (`∑a = √(2n)`) and run a soft‑max (Adam) phase followed by a
   hard‑max sub‑gradient phase.  Compared with the reference code the
   temperature schedule is extended (final α≈500) and the Adam step is
   a little more aggressive, allowing the optimiser to drive the
   maximum self‑convolution lower.

2. **Optional LP polishing** – if SciPy is available we solve a tiny
   linear programme that attempts to increase the total mass while
   keeping the current peak `M = max(a*a)` unchanged.  The resulting
   vector is mixed with the current one (convex combination) which
   provably reduces the peak.  Only a few LP iterations are performed
   because the LP is dense (`O(n²)`) and expensive for large `n`.

3. **Local pairwise exchange** – after the time budget is almost
   exhausted we perform a cheap random‑move hill‑climbing on the best
   sequence found so far.  Small mass is transferred between two
   coordinates and the move is kept if it lowers the peak.

The best sequence is stored in the global name `height_sequence_1`
so that subsequent runs can seed from it.  The whole search respects
the 1000 s time limit (a small safety margin is kept).
"""

import time
import numpy as np
from typing import List

# ----------------------------------------------------------------------
# Low‑level convolution utilities
# ----------------------------------------------------------------------


def _next_pow2(x: int) -> int:
    """Smallest power of two ≥ x."""
    return 1 << (x - 1).bit_length()


def _convolution_fft(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear convolution of two real vectors via FFT."""
    n = x.size + y.size - 1
    L = _next_pow2(n)
    fx = np.fft.rfft(x, n=L)
    fy = np.fft.rfft(y, n=L)
    conv = np.fft.irfft(fx * fy, n=L)
    return conv[:n]


def _self_convolution(a: np.ndarray) -> np.ndarray:
    """Return a * a (linear convolution)."""
    return _convolution_fft(a, a)


# ----------------------------------------------------------------------
# Simplex projection (Euclidean)
# ----------------------------------------------------------------------


def _project_simplex(v: np.ndarray, s: float) -> np.ndarray:
    """Euclidean projection onto the simplex {x ≥ 0, Σx = s}."""
    if s < 0:
        raise ValueError("Simplex size must be non‑negative")
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # descending
    cssv = np.cumsum(u) - s
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        theta = 0.0
    else:
        rho = np.where(cond)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Soft‑max helpers
# ----------------------------------------------------------------------


def _softmax_weights(b: np.ndarray, alpha: float) -> np.ndarray:
    """Soft‑max weights ∝ exp(alpha·(b‑max(b))) – numerically safe."""
    b_max = b.max()
    shifted = b - b_max                    # ≤ 0
    exp_vals = np.exp(alpha * shifted)
    total = exp_vals.sum()
    if total == 0.0:
        return np.full_like(b, 1.0 / b.size)
    return exp_vals / total


def _gradient_softmax(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Gradient of  Σ_k w_k (a*a)_k  w.r.t. a.
    Equivalent to 2·conv(a, rev(w)).
    """
    w_rev = w[::-1]
    conv_full = _convolution_fft(a, w_rev)          # length = n + n – 1
    # The relevant part has exactly n entries:
    start = w.size - 1
    grad = 2.0 * conv_full[start - np.arange(a.size)]
    return grad


# ----------------------------------------------------------------------
# Hard‑max (sub‑gradient) helpers
# ----------------------------------------------------------------------


def _gradient_hardmax(a: np.ndarray, peak_idx: int) -> np.ndarray:
    """
    Sub‑gradient of max_k (a*a)_k at the current peak.
    The gradient entry i is 2·a_{peak‑i} if the index is in range,
    otherwise 0.
    """
    n = a.size
    grad = np.zeros_like(a)
    i_start = max(0, peak_idx - (n - 1))
    i_end = min(peak_idx, n - 1)                # inclusive
    if i_start <= i_end:
        i = np.arange(i_start, i_end + 1)
        grad[i] = 2.0 * a[peak_idx - i]
    return grad


# ----------------------------------------------------------------------
# Optimisers
# ----------------------------------------------------------------------


def _optimize_softmax(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """
    Projected Adam‑style optimiser on the soft‑max surrogate of the
    max‑convolution.  Temperature (alpha) is increased up to a large
    value (≈500) so that the surrogate eventually tracks the true
    maximum.
    """
    n = a.size
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    m = np.zeros_like(a)
    v = np.zeros_like(a)

    base_lr = 1.0
    alpha = 5.0                 # start temperature
    alpha_max = 500.0
    best_score = np.max(_self_convolution(a))
    best_a = a.copy()

    it = 0
    no_improve = 0

    while time.time() < deadline:
        b = _self_convolution(a)
        cur_max = b.max()
        if cur_max < best_score - 1e-12:
            best_score = cur_max
            best_a = a.copy()
            print(f"[softmax improve] it {it:6d} | max={cur_max:.6f} | α={alpha:.1f}")
            no_improve = 0
        else:
            no_improve += 1

        w = _softmax_weights(b, alpha)
        grad = _gradient_softmax(a, w)

        # Adam update
        it += 1
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)
        step = base_lr * m_hat / (np.sqrt(v_hat) + eps)

        a_new = a - step
        a_new = np.maximum(a_new, 0.0)
        a_new = _project_simplex(a_new, S)

        # occasional jitter to kick out of flat plateaus
        if no_improve > 250:
            jitter = np.random.normal(scale=0.006 * S / n, size=n)
            a_new = np.maximum(a_new + jitter, 0.0)
            a_new = _project_simplex(a_new, S)
            no_improve = 0
            print(f"[softmax jitter] it {it}")

        a = a_new

        # increase temperature slowly
        alpha = min(alpha * 1.006, alpha_max)

        # early stop if step size becomes negligible
        if base_lr * np.mean(np.abs(step)) < 1e-9:
            break

    return best_score, best_a


def _optimize_hardmax(a: np.ndarray, S: float, deadline: float) -> tuple[float, np.ndarray]:
    """
    Projected sub‑gradient descent where the weight vector is a single
    1 at the index of the current convolution peak.
    """
    n = a.size
    best_a = a.copy()
    best_score = np.max(_self_convolution(a))
    it = 0
    no_improve = 0

    while time.time() < deadline:
        b = _self_convolution(a)
        cur_max = b.max()
        if cur_max < best_score - 1e-12:
            best_score = cur_max
            best_a = a.copy()
            print(f"[hardmax improve] it {it:6d} | max={cur_max:.6f}")
            no_improve = 0
        else:
            no_improve += 1

        peak = int(np.argmax(b))
        grad = _gradient_hardmax(a, peak)

        # classic diminishing step
        lr = 0.8 / np.sqrt(it + 1.0)
        a_new = a - lr * grad
        a_new = np.maximum(a_new, 0.0)
        a_new = _project_simplex(a_new, S)

        a = a_new
        it += 1

        if no_improve > 200:
            jitter = np.random.normal(scale=0.008 * S / n, size=n)
            a = np.maximum(a + jitter, 0.0)
            a = _project_simplex(a, S)
            no_improve = 0
            print(f"[hardmax jitter] it {it}")

        if lr * np.mean(np.abs(grad)) < 1e-9:
            break

    return best_score, best_a


# ----------------------------------------------------------------------
# Optional LP refinement (requires SciPy)
# ----------------------------------------------------------------------


def _lp_refine(a: np.ndarray, S: float, deadline: float, max_iters: int = 3) -> tuple[np.ndarray, float]:
    """
    Perform a few iterations of the LP‑based improvement described
    in the problem statement.  If SciPy is not available the routine
    returns the original vector unchanged.
    """
    try:
        from scipy.sparse import diags, csr_matrix
        from scipy.optimize import linprog
    except Exception:                     # pragma: no cover
        return a, np.max(_self_convolution(a))

    n = a.size
    best_a = a.copy()
    best_score = np.max(_self_convolution(a))

    for it in range(max_iters):
        if time.time() >= deadline:
            break

        M = np.max(_self_convolution(best_a))

        # Build the convolution matrix C (shape (2n‑1) × n) such that C·g = conv(a,g)
        # Diagonal d (0 ≤ d < n) is constant a[d] and occupies rows d … d+n‑1.
        offsets = np.arange(0, n, dtype=int)
        data = [np.full(n, a[d], dtype=float) for d in offsets]
        C = diags(data, offsets, shape=(2 * n - 1, n), format='csr')

        # Linear programme:
        #   maximize   sum(g)  (i.e. minimise  -sum(g))
        #   subject to C·g ≤ M·1 ,   g ≥ 0
        c = -np.ones(n)                           # linprog minimises
        A_ub = C
        b_ub = np.full(2 * n - 1, M)
        bounds = [(0, None) for _ in range(n)]

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                      method='highs', options={'presolve': True})
        if not res.success:                       # pragma: no cover
            break

        g0 = res.x
        sum_g = g0.sum()
        if sum_g <= 0:
            break

        # Scale back to the original ℓ₁‑norm
        g = g0 * (S / sum_g)

        # Mix a little bit of the new direction
        t = 0.2
        a_candidate = (1.0 - t) * best_a + t * g

        # re‑project onto the simplex to cancel tiny numerical drift
        a_candidate = _project_simplex(a_candidate, S)

        cand_score = np.max(_self_convolution(a_candidate))
        if cand_score < best_score - 1e-12:
            best_score = cand_score
            best_a = a_candidate
            a = best_a                               # continue refinement from the better point
            print(f"[LP improve] iter {it} | max={best_score:.6f}")
        else:
            # No progress – stop early
            break

    return best_a, best_score


# ----------------------------------------------------------------------
# Local pairwise exchange (cheap hill climbing)
# ----------------------------------------------------------------------


def _local_pairwise_search(a: np.ndarray, S: float, deadline: float, max_iter: int = 200000) -> tuple[np.ndarray, float]:
    """
    Very cheap stochastic hill‑climbing: repeatedly move a tiny ε
    amount of mass from a random source index to a random destination.
    Keep the move if the maximum convolution value decreases.
    """
    n = a.size
    best_a = a.copy()
    best_score = np.max(_self_convolution(a))

    it = 0
    while it < max_iter and time.time() < deadline:
        # pick source with non‑zero mass
        src = np.random.randint(n)
        if best_a[src] <= 1e-12:
            it += 1
            continue
        dst = np.random.randint(n)
        if src == dst:
            it += 1
            continue

        # Choose a small ε (up to a few percent of the average mass)
        eps = np.random.rand() * min(best_a[src], 0.02 * S / n)
        if eps <= 0:
            it += 1
            continue

        # apply the move
        best_a[src] -= eps
        best_a[dst] += eps

        cur_score = np.max(_self_convolution(best_a))
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            # keep the change
            if (it + 1) % 5000 == 0:
                print(f"[pairwise improve] it {it+1} | max={best_score:.6f}")
        else:
            # revert
            best_a[src] += eps
            best_a[dst] -= eps

        it += 1

    return best_a, best_score


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def propose_candidate(seed: int = 123, budget_s: int = 1000) -> List[float]:
    """
    Search for a non‑negative step‑function that minimises
    `evaluate_sequence`.  The routine runs for roughly ``budget_s``
    seconds and returns the best sequence encountered (as a plain
    Python list).  The current best solution is also stored in the
    global variable ``height_sequence_1`` for possible reuse.
    """
    np.random.seed(seed)
    start = time.time()
    deadline = start + budget_s - 0.5          # tiny safety margin

    # keep a global best
    best_seq = None
    best_score = np.inf

    trial = 0
    while time.time() < deadline:
        # ---- 1) Choose a problem size -------------------------------------------------
        # Lengths between 2 000 and 8 000 give a good trade‑off between quality and speed.
        n = np.random.randint(2000, 8001)
        S = np.sqrt(2.0 * n)

        # ---- 2) Initialise ------------------------------------------------------------
        if 'height_sequence_1' in globals() and np.random.rand() < 0.30:
            # reuse the previous global construction (cropped / padded)
            a = np.array(globals()['height_sequence_1'], dtype=float)
            if a.size > n:
                a = a[:n].copy()
            elif a.size < n:
                a = np.concatenate([a, np.zeros(n - a.size)])
        else:
            a = np.random.exponential(scale=1.0, size=n)

        a = a * (S / a.sum())                 # exact ℓ₁‑projection

        # ---- 3) Allocate a slice of the remaining budget -------------------------------
        remaining = deadline - time.time()
        if remaining < 5.0:
            break
        trial_time = min(30.0, remaining * 0.6)     # at most 30 s per trial
        trial_deadline = time.time() + trial_time

        # ---- 4) Soft‑max phase ---------------------------------------------------------
        soft_deadline = trial_deadline
        score_soft, a = _optimize_softmax(a, S, soft_deadline)

        # ---- 5) Hard‑max phase ---------------------------------------------------------
        remaining_trial = trial_deadline - time.time()
        if remaining_trial > 2.0:
            hard_deadline = time.time() + remaining_trial
            score_hard, a = _optimize_hardmax(a, S, hard_deadline)
        else:
            score_hard = score_soft

        # ---- 6) Optional LP polishing --------------------------------------------------
        if time.time() < deadline:
            a, lp_score = _lp_refine(a, S, deadline, max_iters=3)
        else:
            lp_score = np.max(_self_convolution(a))

        # ---- 7) Record improvement ------------------------------------------------------
        cur_score = np.max(_self_convolution(a))
        if cur_score < best_score - 1e-12:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[global improve] trial {trial} n={n} score={best_score:.6f}")

        trial += 1

    # ----------------------------------------------------------------------
    # Final polishing: symmetrisation + cheap local search
    # ----------------------------------------------------------------------
    if best_seq is not None:
        n = best_seq.size
        S = np.sqrt(2.0 * n)

        # (a) make the sequence symmetric – this often reduces the peak
        sym = (best_seq + best_seq[::-1]) / 2.0
        sym = sym * (S / sym.sum())
        sym_score = np.max(_self_convolution(sym))
        if sym_score < best_score - 1e-12:
            best_seq = sym
            best_score = sym_score
            print(f"[symmetrize improve] score={best_score:.6f}")

        # (b) final random pairwise hill‑climbing on the remaining budget
        remaining = deadline - time.time()
        if remaining > 2.0:
            max_iter = int(remaining * 4000)   # heuristic: a few thousand moves per second
            best_seq, final_score = _local_pairwise_search(best_seq, S, deadline, max_iter=max_iter)
            if final_score < best_score - 1e-12:
                best_score = final_score
                print(f"[local search improve] final_score={best_score:.6f}")

    # Store globally for possible warm‑start in a subsequent run
    if best_seq is not None:
        globals()['height_sequence_1'] = best_seq.tolist()
        print(f"[final] best_score={best_score:.6f}, length={best_seq.size}")
        return best_seq.tolist()
    else:                                   # pragma: no cover
        raise RuntimeError("No candidate sequence produced.")