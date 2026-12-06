"""
LP‑augmented iterative optimisation of a step function.

The algorithm alternates between:
  * Solving a linear program that maximises the ℓ1‑norm of a new
    candidate sequence g under the current worst autocorrelation bound M
    (i.e. ‖f * g‖∞ ≤ M);
  * Mixing the current sequence f with the normalised candidate g,
    optionally line‑searching the mixing weight t to lower the new
    maximal convolution.

After a few LP steps we switch to a cheap projected sub‑gradient
descent to fine‑tune the solution.  The whole search respects the global
deadline (≈1000 s) and tries several lengths (200, 500, 1000, 2000);
the best sequence found is returned.
"""
import time
import numpy as np
from scipy.optimize import linprog
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Helper: Euclidean projection onto the probability simplex
# ----------------------------------------------------------------------
def simplex_projection(v):
    """Project vector v onto the simplex {x | x_i ≥ 0, sum x_i = 1}."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    # sort in descending order
    u = np.sort(v)[::-1]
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
# Convolution utilities
# ----------------------------------------------------------------------
def max_convolution(a):
    """Return the maximum entry of a * a (full convolution)."""
    return np.max(np.convolve(a, a))


def build_conv_matrix(f):
    """
    Build a sparse matrix A such that (A @ g) == np.convolve(f, g).

    For a length‑n vector f, A has shape (2n‑1, n) and each row k
    contains f_j in column j whenever 0 ≤ k‑j < n, i.e. the coefficient
    of g_j in (f*g)_k.
    """
    n = f.shape[0]
    rows = np.empty(n * n, dtype=int)
    cols = np.empty(n * n, dtype=int)
    data = np.empty(n * n, dtype=float)
    idx = 0
    for j in range(n):
        rows[idx:idx + n] = np.arange(j, j + n)
        cols[idx:idx + n] = j
        data[idx:idx + n] = f[j]
        idx += n
    A = sp.csr_matrix((data, (rows, cols)), shape=(2 * n - 1, n))
    return A


# ----------------------------------------------------------------------
# Sub‑gradient refinement (cheap local search)
# ----------------------------------------------------------------------
def refine_subgradient(start_seq, deadline, max_iters=20000):
    """Projected sub‑gradient descent starting from ``start_seq``."""
    a = np.array(start_seq, dtype=float)
    n = a.shape[0]
    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())
    eta0 = 0.5
    stagnation_patience = 200
    no_improve = 0
    it = 0
    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        # gradient of the maximal convolution term
        g = np.zeros_like(a)
        i_low = max(0, k - (n - 1))
        i_high = min(k, n - 1)
        idx = np.arange(i_low, i_high + 1)
        g[idx] = 2.0 * a[k - idx]

        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * g
        a_next = simplex_projection(a_next)

        cur_score = evaluate_sequence(a_next.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_next
        if no_improve >= stagnation_patience:
            delta = 0.02 * (np.random.rand(n) - 0.5)
            a = simplex_projection(a + delta)
            no_improve = 0

        it += 1
        if it % 2000 == 0:
            print(f"    [subgrad] it={it:5d} best_score={best_score:.6f}")

    return best_seq, best_score


# ----------------------------------------------------------------------
# Main optimisation for a fixed length using LP + sub‑gradient
# ----------------------------------------------------------------------
def optimise_length_lp(n, deadline, init_seq=None):
    """
    Optimize a step‑function of length ``n``.
    Returns (best_sequence, best_score).
    """
    # initialise
    if init_seq is not None and len(init_seq) == n:
        a = np.array(init_seq, dtype=float)
        a = simplex_projection(a)
    else:
        a = np.random.rand(n)
        a = a / a.sum()

    best_seq = a.copy()
    best_score = evaluate_sequence(a.tolist())

    # LP phase
    max_lp_iters = 50
    lp_iter = 0
    while time.time() < deadline and lp_iter < max_lp_iters:
        M = max_convolution(a)
        A = build_conv_matrix(a)                     # (2n‑1) × n
        b = np.full(A.shape[0], M, dtype=float)
        c = -np.ones(n, dtype=float)                 # maximise sum(g)

        res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method='highs')
        if not res.success:
            print(f"[n={n}] LP iteration {lp_iter} failed: {res.message}")
            break
        g = res.x
        sum_g = g.sum()
        if sum_g <= 1e-12:
            print(f"[n={n}] LP produced zero sum at iter {lp_iter}")
            break
        g_norm = g / sum_g

        # simple line‑search over mixing weight t
        t_candidates = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
        best_M = M
        best_a = a
        for t in t_candidates:
            a_candidate = (1.0 - t) * a + t * g_norm
            a_candidate = simplex_projection(a_candidate)
            M_candidate = max_convolution(a_candidate)
            if M_candidate < best_M:
                best_M = M_candidate
                best_a = a_candidate

        a = best_a
        cur_score = evaluate_sequence(a.tolist())
        if cur_score < best_score:
            best_score = cur_score
            best_seq = a.copy()
            print(f"[n={n}] LP iter {lp_iter} improved score to {best_score:.6f}")

        lp_iter += 1

        # early stop when we are close to the theoretical lower bound
        lower_M = 1.0 / (2 * n - 1)
        if best_M <= lower_M * 1.05:
            print(f"[n={n}] LP reached near‑optimal M ≈ {best_M:.6e}")
            break

    # Sub‑gradient refinement
    remaining = deadline - time.time()
    if remaining > 5.0:
        sub_iters = int(min(20000, remaining / 0.0002))
        print(f"[n={n}] Switching to sub‑gradient for up to {sub_iters} iters")
        seq2, score2 = refine_subgradient(a, deadline, max_iters=sub_iters)
        if score2 < best_score:
            best_score = score2
            best_seq = seq2.copy()

    return best_seq.tolist(), best_score


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a step‑function (non‑negative list) with a low evaluation
    score.  The routine tries a few lengths and applies an LP‑based
    iterative scheme followed by a short projected sub‑gradient refinement.
    The best sequence found within the time budget is returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.5   # safety margin

    # use a previously discovered construction if available
    known = globals().get('height_sequence_1')
    overall_best_seq = None
    overall_best_score = float('inf')
    if known is not None:
        try:
            known_seq = [float(x) for x in known]
            known_score = evaluate_sequence(known_seq)
            print(f"[init] known sequence score = {known_score:.6f}")
            overall_best_seq = known_seq
            overall_best_score = known_score
        except Exception as e:
            print(f"[init] failed to evaluate known sequence: {e}")

    lengths = [200, 500, 1000, 2000]

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"=== Optimising length {n} ===")
        init_seq = None
        if overall_best_seq is not None and len(overall_best_seq) == n:
            init_seq = overall_best_seq
        seq, score = optimise_length_lp(n, deadline, init_seq=init_seq)
        print(f"Finished length {n}: best score = {score:.6f}")
        if score < overall_best_score:
            overall_best_score = score
            overall_best_seq = seq
        if overall_best_score < 1.503:
            print("Target achieved – exiting early.")
            break

    # fallback – uniform distribution if nothing succeeded
    if overall_best_seq is None:
        n = 200
        overall_best_seq = np.full(n, 1.0 / n).tolist()
        overall_best_score = evaluate_sequence(overall_best_seq)

    print(f"Overall best score: {overall_best_score:.6f} (length {len(overall_best_seq)})")
    return overall_best_seq