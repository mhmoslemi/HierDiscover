"""
Hybrid optimizer for the non‑negative step‑function problem.

The objective (scale‑invariant) is 2·n·max(conv(a,a)) with the simplex
constraint sum(a)=1, a_i≥0.  The algorithm combines three ideas:

1. Projected (momentum) sub‑gradient descent on the simplex to reduce the
   maximal convolution entry.
2. Periodic linear‑programming “mix‑in” steps: for the current vector f,
   solve   max Σ b_i   s.t.   f * b ≤ M  and  b≥0,
   where M = max(conv(f,f)).  The resulting b is scaled back to the simplex
   and mixed into f (small step size).  This is the LP update described in
   the problem statement and helps jump out of local minima.
3. Random perturbations when progress stalls.

Fast convolutions are computed by FFT; the simplex projection uses the
standard Euclidean projection algorithm.  The routine explores several
lengths and random restarts within the given time budget (default 1000 s)
and returns the best sequence found.
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Simplex projection (Euclidean) -------------------------------------------------
def _simplex_projection(v):
    """Project vector v onto the probability simplex {x≥0, sum x = 1}."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # descending sort
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    rho = np.where(u - cssv / ind > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w

# ----------------------------------------------------------------------
# Fast full convolution of a real vector with itself (FFT) --------------------
def _conv_self(a):
    """Return full convolution a * a using real FFT (length 2*len(a)-1)."""
    n = a.shape[0]
    size = 2 * n - 1
    # rfft pads with zeros up to `size`
    A = np.fft.rfft(a, n=size)
    conv = np.fft.irfft(A * A, n=size)
    return conv

# ----------------------------------------------------------------------
# Compute the objective value (without the safety‑checks of evaluate_sequence)
def _objective(a):
    """2·n·max(conv(a,a)) for a already on the simplex."""
    n = a.shape[0]
    conv = _conv_self(a)
    return 2.0 * n * np.max(conv)

# ----------------------------------------------------------------------
# Solve the linear program:
#   max Σ b_i  s.t.  f * b ≤ M   (element‑wise) , b ≥ 0
def _lp_max_sum_under_conv(f, M):
    """Return the vector b solving the LP, or the zero vector if infeasible."""
    n = f.shape[0]
    # Build matrix A where (A @ b)_k = Σ_i f_i * b_{k-i}
    # This is a Toeplitz‑like structure: column j contributes f shifted by j
    rows = 2 * n - 1
    A = np.zeros((rows, n), dtype=float)
    for j in range(n):
        A[j:j + n, j] = f
    b_ub = np.full(rows, M, dtype=float)
    c = -np.ones(n, dtype=float)               # maximize Σ b_i  → minimize -Σ b_i
    res = linprog(c, A_ub=A, b_ub=b_ub,
                  bounds=(0, None), method='highs')
    if res.success:
        return res.x
    else:
        return np.zeros_like(f)

# ----------------------------------------------------------------------
# Optional parametric families (fallback search)
def _generate_sequence(shape, n, param):
    """Create a deterministic shape‑based sequence and normalize it."""
    if shape == 'exponential':
        a = np.exp(-param * np.arange(n))
    elif shape == 'linear':
        a = (np.arange(1, n + 1) ** param).astype(float)
    elif shape == 'quadratic':
        x = np.arange(n)
        a = (x * (n - 1 - x) + 1) ** param   # +1 to avoid all zeros when param > 0
    else:                                      # uniform fallback
        a = np.ones(n, dtype=float)
    a = np.clip(a, 0, None)
    s = a.sum()
    if s == 0:
        a = np.full(n, 1.0 / n, dtype=float)
    else:
        a /= s
    return a

# ----------------------------------------------------------------------
# Core optimisation for a fixed length (hybrid of gradient + LP)
def _optimise_length_hybrid(n, deadline, start_vec=None):
    """
    Hybrid optimisation for a given length `n`.

    Parameters
    ----------
    n : int
        Length of the sequence.
    deadline : float
        Unix timestamp at which the routine must stop.
    start_vec : np.ndarray or None
        Optional starting point (already normalized).  If None a random
        Dirichlet point is used.

    Returns
    -------
    best_seq : np.ndarray
        The best sequence found (sum = 1).
    best_score : float
        Corresponding objective value.
    """
    # hyper‑parameters (tuned for speed / quality)
    max_iters = 120000                 # generous upper bound
    eta0 = 0.6                         # initial step size
    lp_interval = 1500                 # how often to run the LP step
    mix_factor = 0.13                  # convex combination weight for LP output
    stagnation_patience = 600          # iterations allowed without improvement
    perturb_strength = 0.025           # random kick amplitude

    # initialise a
    if start_vec is not None:
        a = np.asarray(start_vec, dtype=float).copy()
        a = np.maximum(a, 0.0)
        if a.sum() == 0:
            a = np.full(n, 1.0 / n, dtype=float)
        else:
            a = a / a.sum()
    else:
        a = np.random.rand(n)
        a = a / a.sum()

    best_seq = a.copy()
    best_score = _objective(a)

    # momentum buffer
    momentum = np.zeros_like(a)

    no_improve = 0
    it = 0

    while time.time() < deadline and it < max_iters:
        # --------------------------------------------------------------
        # 1) current convolution, locate worst index
        # --------------------------------------------------------------
        conv_a = _conv_self(a)
        M = np.max(conv_a)
        k = int(np.argmax(conv_a))

        # --------------------------------------------------------------
        # 2) sub‑gradient of the maximal entry (as described in the prompt)
        # --------------------------------------------------------------
        idx = np.arange(n)
        j = k - idx
        mask = (j >= 0) & (j < n)
        g = np.zeros_like(a)
        g[mask] = 2.0 * a[j[mask]]

        # --------------------------------------------------------------
        # 3) momentum + diminishing step size, then project onto simplex
        # --------------------------------------------------------------
        beta = 0.9
        momentum = beta * momentum + (1.0 - beta) * g
        eta = eta0 / np.sqrt(it + 1.0)
        a_new = a - eta * momentum
        a_new = _simplex_projection(a_new)

        # --------------------------------------------------------------
        # 4) evaluate and possibly update the global best
        # --------------------------------------------------------------
        cur_score = _objective(a_new)
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a_new.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_new

        # --------------------------------------------------------------
        # 5) periodic LP mixing step
        # --------------------------------------------------------------
        if it % lp_interval == 0 and it > 0:
            # solve LP: max Σ b_i  s.t.  conv(f,b) ≤ M , b ≥ 0
            b = _lp_max_sum_under_conv(a, M)
            sum_b = b.sum()
            if sum_b > 0:                     # non‑trivial solution found
                b = b / sum_b                  # bring back to simplex
                a = (1.0 - mix_factor) * a + mix_factor * b
                a = _simplex_projection(a)     # keep exact feasibility

        # --------------------------------------------------------------
        # 6) random perturbation if we are stuck
        # --------------------------------------------------------------
        if no_improve >= stagnation_patience:
            delta = perturb_strength * (np.random.rand(n) - 0.5)
            a = a + delta
            a = _simplex_projection(a)
            no_improve = 0
            # recompute its score (might be improvement)
            cur_score = _objective(a)
            if cur_score < best_score:
                best_score = cur_score
                best_seq = a.copy()

        # --------------------------------------------------------------
        # 7) occasional progress printout
        # --------------------------------------------------------------
        if it % 2500 == 0:
            print(f"[n={n}] iter={it:5d} best={best_score:.6f} cur={cur_score:.6f}")

        it += 1

    return best_seq, best_score

# ----------------------------------------------------------------------
# Main entry point required by the platform
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a non‑negative step‑function with low evaluation score.

    The routine tries several lengths, runs a hybrid optimiser with a few
    random restarts, explores simple parametric families as a fallback,
    and finally returns the best sequence found before the time budget
    expires.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # small safety margin

    overall_best_seq = None
    overall_best_score = float('inf')

    # ------------------------------------------------------------------
    # 1. Lengths to explore – start small (cheap) and increase.
    # ------------------------------------------------------------------
    lengths = [200, 400, 600, 800, 1000]

    # If a previous construction is available, keep it for possible warm‑start.
    previous = globals().get('height_sequence_1', None)

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length {n} ===")

        # number of independent restarts (adjusted to remaining time)
        remaining = deadline - time.time()
        # aim for about 2‑3 restarts per length when time permits
        max_restarts = 3
        for r in range(max_restarts):
            if time.time() >= deadline:
                break

            # use previous solution if it matches the current length
            start_vec = None
            if previous is not None and len(previous) == n:
                start_vec = np.array(previous, dtype=float)

            print(f"  Restart {r + 1}/{max_restarts}")
            seq, score = _optimise_length_hybrid(n, deadline, start_vec=start_vec)
            print(f"    best score this run: {score:.6f}")

            if score < overall_best_score:
                overall_best_score = score
                overall_best_seq = seq.copy()
                print(f"    >>> New overall best: {overall_best_score:.6f}")

            # early exit if we already beat the target
            if overall_best_score < 1.503:
                break
        if overall_best_score < 1.503:
            break

    # ------------------------------------------------------------------
    # 2. If still not good enough, scan a few simple parametric families.
    # ------------------------------------------------------------------
    if overall_best_score >= 1.53 and time.time() < deadline - 5:
        print("\n--- Exploring parametric families ---")
        param_shapes = ['exponential', 'linear', 'quadratic']
        # try a couple of lengths that are cheap to evaluate
        for n in [300, 500]:
            if time.time() >= deadline:
                break
            for shape in param_shapes:
                for param in np.linspace(0.1, 0.9, 9):
                    if time.time() >= deadline:
                        break
                    a = _generate_sequence(shape, n, param)
                    score = _objective(a)
                    if score < overall_best_score:
                        overall_best_score = score
                        overall_best_seq = a.copy()
                        print(f"    new best (shape={shape}, p={param:.2f}, n={n}) → {score:.6f}")

    # ------------------------------------------------------------------
    # 3. Final refinement of the current best (if time permits)
    # ------------------------------------------------------------------
    if overall_best_seq is not None and time.time() < deadline - 30:
        n = len(overall_best_seq)
        print(f"\n--- Final refinement on length {n} ---")
        seq, score = _optimise_length_hybrid(n, deadline,
                                            start_vec=overall_best_seq)
        if score < overall_best_score:
            overall_best_score = score
            overall_best_seq = seq.copy()
            print(f"    refined best score: {overall_best_score:.6f}")

    # ------------------------------------------------------------------
    # 4. Fallback to uniform distribution if nothing was found
    # ------------------------------------------------------------------
    if overall_best_seq is None:
        n = 200
        overall_best_seq = np.full(n, 1.0 / n, dtype=float)
        overall_best_score = _objective(overall_best_seq)

    print(f"\nOverall best score: {overall_best_score:.6f} (length {len(overall_best_seq)})")
    # Return plain Python list as required by the evaluator
    return overall_best_seq.tolist()