"""
Candidate generator using a momentum‑based projected sub‑gradient descent
followed by a small linear‑programming “slack‑squeeze’’ phase.

* Sub‑gradient stage – minimise  max_k (a★a)_k  on the simplex.
  Gradient of the active index k is  g_i = 2·a_{k‑i} (when defined).
  An exponential‑moving‑average (momentum) and a simple random kick
  help to escape plateaus.

* LP stage – given the current point f (∑f_i=1, f_i≥0) and M = max(f★f),
  solve a linear programme
        maximise   Σ b_i
        subject to  f★b ≤ M   (element‑wise),   b_i ≥ 0 .
  The solution b can be scaled back to the simplex (g = b/Σb) and mixed
  with f: f←(1‑t)f + t·g.  Because Σb>1 for a non‑uniform f, the scaling
  factor is <1, therefore conv(f,g) becomes strictly smaller than M,
  guaranteeing a non‑increase of the maximal auto‑convolution.
  Repeating this step quickly drives the score down.

The routine explores several problem sizes, performs a few random
restarts for each length, refines the best local candidate with the LP
procedure and returns the overall best sequence found before the
time budget expires (≈1000 s).
"""

import time
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------
# Euclidean projection onto the probability simplex {x≥0, Σx=1}
# ----------------------------------------------------------------------
def _simplex_projection(v):
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    u = np.sort(v)[::-1]                     # sorted descending
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    rho_arr = u - cssv / ind
    rho = np.where(rho_arr > 0)[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


# ----------------------------------------------------------------------
# Projected sub‑gradient descent (with momentum) on the simplex
# ----------------------------------------------------------------------
def _optimize_subgradient(n, deadline, init_seq=None):
    """
    Runs a sub‑gradient descent for a fixed length ``n``.
    Returns (best_sequence, best_score).  Stops when the global deadline
    is reached or after a hard iteration limit.
    """
    max_iters = 40000
    eta0 = 0.8
    stagnation_patience = 400
    perturb_strength = 0.015
    momentum = 0.9

    if init_seq is not None:
        a = np.array(init_seq, dtype=float)
        a = a / a.sum()
    else:
        a = np.random.rand(n)
        a = a / a.sum()

    cur_score = evaluate_sequence(a.tolist())
    best_seq = a.copy()
    best_score = cur_score

    velocity = np.zeros_like(a)
    no_improve = 0
    it = 0

    while time.time() < deadline and it < max_iters:
        conv = np.convolve(a, a)
        k = int(np.argmax(conv))

        # sub‑gradient of the active convolution term
        g = np.zeros_like(a)
        i_start = max(0, k - (n - 1))
        i_end = min(k, n - 1)
        inds = np.arange(i_start, i_end + 1, dtype=int)
        g[inds] = 2.0 * a[k - inds]

        # momentum update
        velocity = momentum * velocity + (1.0 - momentum) * g

        # diminishing step size
        eta = eta0 / np.sqrt(it + 1.0)
        a_next = a - eta * velocity
        a_next = _simplex_projection(a_next)

        score = evaluate_sequence(a_next.tolist())

        if score < best_score:
            best_score = score
            best_seq = a_next.copy()
            no_improve = 0
        else:
            no_improve += 1

        a = a_next
        cur_score = score

        # random kick when stuck
        if no_improve >= stagnation_patience:
            delta = perturb_strength * (np.random.rand(n) - 0.5)
            a = a + delta
            a = _simplex_projection(a)
            cur_score = evaluate_sequence(a.tolist())
            no_improve = 0

        if it % 5000 == 0:
            print(f"[subgrad] n={n} it={it:5d} best={best_score:.6f} cur={cur_score:.6f}")
        it += 1

    return best_seq, best_score


# ----------------------------------------------------------------------
# LP‑based refinement: maximise Σb subject to f★b ≤ M
# ----------------------------------------------------------------------
def _lp_improve(f, deadline, t_init=0.2, max_iters=30):
    """
    Starting from a feasible point f (∑f=1, f≥0) repeatedly solves the
    LP “maximise Σb_j  s.t.  f★b ≤ M”.  The optimiser rescales the solution
    to the simplex, mixes it with the current point and repeats.
    """
    n = len(f)
    a = np.array(f, dtype=float)
    best_score = evaluate_sequence(a.tolist())
    t = t_init
    it = 0

    while time.time() < deadline and it < max_iters:
        M = np.max(np.convolve(a, a))

        rows = 2 * n - 1
        A = np.zeros((rows, n), dtype=float)
        # each column j is a shifted copy of a
        for j in range(n):
            A[j:j + n, j] = a

        c = -np.ones(n, dtype=float)                 # maximise Σb  ⇔ minimise −Σb
        b_ub = np.full(rows, M, dtype=float)
        bounds = [(0, None)] * n

        res = linprog(c, A_ub=A, b_ub=b_ub, bounds=bounds, method='highs')
        if not res.success:
            print(f"[LP] iteration {it} – linprog failed, aborting LP phase.")
            break

        b = res.x
        sum_b = b.sum()
        if sum_b <= 0:
            break

        g = b / sum_b                # scale back to the simplex
        a_new = (1.0 - t) * a + t * g
        new_score = evaluate_sequence(a_new.tolist())

        if new_score < best_score - 1e-12:
            a = a_new
            best_score = new_score
        else:
            t *= 0.5
            if t < 1e-5:
                break

        it += 1
        if it % 5 == 0:
            print(f"[LP] n={n} it={it:2d} best={best_score:.6f} t={t:.6f}")

    return a


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Searches for a step‑function (non‑negative list) with a low evaluation
    score.  For a handful of lengths we run a few random restarts of
    momentum‑based projected sub‑gradient descent, followed by a short
    LP‑based refinement.  The best sequence found before the deadline is
    returned.
    """
    np.random.seed(seed)
    start_time = time.time()
    deadline = start_time + float(budget_s) - 0.3   # safety margin

    # Attempt to reuse a previously discovered construction if available.
    init_from_global = None
    try:
        init_from_global = list(height_sequence_1)          # type: ignore
        init_from_global = np.array(init_from_global, dtype=float)
        if init_from_global.sum() > 0:
            init_from_global = init_from_global / init_from_global.sum()
        else:
            init_from_global = None
    except Exception:
        init_from_global = None

    # Problem sizes to explore – smaller sizes keep the LP cheap.
    lengths = [200, 400, 600, 800, 1000]

    overall_best_seq = None
    overall_best_score = float("inf")

    for n in lengths:
        if time.time() >= deadline:
            break
        print(f"\n=== Optimising length {n} ===")

        # --------------------------------------------------- sub‑gradient stage
        best_seq_n = None
        best_score_n = float("inf")
        restarts = 3
        for r in range(restarts):
            if time.time() >= deadline:
                break
            init_seq = None
            if init_from_global is not None and len(init_from_global) == n:
                init_seq = init_from_global.copy()
                print(f"  Restart {r+1}/{restarts} – using global seed")
            else:
                print(f"  Restart {r+1}/{restarts} – random start")
            seq, score = _optimize_subgradient(n, deadline, init_seq=init_seq)
            if score < best_score_n:
                best_score_n = score
                best_seq_n = seq.copy()
                print(f"    New local best {best_score_n:.6f}")

        # --------------------------------------------------- LP refinement
        if best_seq_n is not None and time.time() < deadline:
            print(f"  Starting LP refinement (length {n})")
            seq_lp = _lp_improve(best_seq_n, deadline, t_init=0.2, max_iters=25)
            score_lp = evaluate_sequence(seq_lp.tolist())
            if score_lp < best_score_n:
                best_seq_n = seq_lp
                best_score_n = score_lp
                print(f"    LP improved score to {best_score_n:.6f}")

        # --------------------------------------------------- update global best
        if best_score_n < overall_best_score:
            overall_best_score = best_score_n
            overall_best_seq = best_seq_n.copy()
            print(f"*** New overall best {overall_best_score:.6f} (length {n}) ***")

        # early exit if target already reached
        if overall_best_score < 1.503:
            print("Target reached – stopping early.")
            break

    # fallback (should never be needed)
    if overall_best_seq is None:
        n = 200
        overall_best_seq = np.full(n, 1.0 / n)
        overall_best_score = evaluate_sequence(overall_best_seq.tolist())
        print(f"Fallback uniform sequence score {overall_best_score:.6f}")

    print(f"\nFinal best score: {overall_best_score:.6f} (length {len(overall_best_seq)})")
    return overall_best_seq.tolist()