"""
Propose a step‑function (list of non‑negative heights) with a low
evaluate_sequence() value.

Algorithm
---------
* Initialise a candidate with a randomised power‑law shape that satisfies
  Σ a_i = √(2 n) (the normalisation used by evaluate_sequence).
* Run a multi‑restart optimiser inside the given time budget.
* Each inner optimisation consists of two alternating phases
  – **Exponential‑gradient (mirror‑descent) phase**:
        * Compute the full self‑convolution a*a (FFT‑based).
        * Identify an “active set’’ of indices whose convolution value is
          within a small fraction of the current maximum.
        * The sub‑gradient of the L∞‑objective is 2 · corr(active, a);
          we update a_i ← a_i·exp(−η·g_i) (η decreasing).
  – **Linear‑programming phase (once every few thousand iterations)**:
        * Using the same active set, solve a small LP:
              maximise Σ b_j   subject to   b_j ≥ 0,
                                         (a * b)_k ≤ M   for every active k,
          where M is the current maximal convolution value.
          The constraints are linear because a is fixed.
        * Scale the LP solution to the required total sum and mix it into a:
              a ← (1‑τ)·a + τ·g,   τ chosen from a short trial list.
* After each update renormalise to keep Σ a_i = √(2 n) and clip to
  the allowed range [0, 1000].
* Keep the best sequence seen across all restarts and return it as a
  plain Python list.

The combination of a global active‑set gradient step and occasional LP
updates pushes the maximal self‑convolution (which equals the value
returned by evaluate_sequence when normalised) lower than the plain
gradient descent approach, aiming to breach the 1.503 target.
"""

import time
import math
import numpy as np

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _full_convolution(a: np.ndarray) -> np.ndarray:
    """Linear convolution a*a (full length 2*n‑1) using FFT."""
    n = a.shape[0]
    nfft = 1 << ((2 * n - 1).bit_length())  # next power of two
    A = np.fft.rfft(a, n=nfft)
    conv = np.fft.irfft(A * A, n=nfft)[: 2 * n - 1]
    return conv


def _valid_correlation(w: np.ndarray, a: np.ndarray) -> np.ndarray:
    """
    Linear correlation of binary mask w (length m=2*n‑1) with a (length n).
    Returns a vector g of length n where
        g_i = Σ_k w_{i+k} * a_k ,  i = 0 … n‑1 .
    Implemented via FFT.
    """
    n = a.shape[0]
    m = w.shape[0]                     # normally m = 2*n-1
    nfft = 1 << ((m + n - 1).bit_length())
    W = np.fft.rfft(w, nfft)
    A_rev = np.fft.rfft(a[::-1], nfft)   # reversed a
    conv_full = np.fft.irfft(W * A_rev, nfft)
    start = n - 1                         # first index where a fully overlaps w
    return conv_full[start:start + n]


def _initial_powerlaw(n: int, target_sum: float, rng: np.random.Generator) -> np.ndarray:
    """
    Return a non‑negative vector of length n with Σ = target_sum.
    Shape: a_i ∝ (i+1+β)^‑γ with randomised γ≈0.5 and shift β∈[0,5].
    """
    gamma = 0.5 + (rng.random() - 0.5) * 0.2   # γ ∈ [0.4,0.6]
    beta = rng.random() * 5.0                # β ∈ [0,5]
    i = np.arange(1, n + 1, dtype=float)
    a = (i + beta) ** (-gamma)
    a = np.clip(a, 0.0, None)
    a *= target_sum / a.sum()
    return a


def _build_active_constraint_matrix(f: np.ndarray, active_idx: np.ndarray) -> np.ndarray:
    """
    Build a (len(active_idx) × n) sparse matrix A such that
        (A @ b)_k = (f * b)_{active_idx[k]} .
    Only entries where the convolution is defined are stored.
    Returns a scipy.sparse CSR matrix.
    """
    from scipy.sparse import csr_matrix

    n = f.shape[0]
    rows = []
    cols = []
    data = []

    # For each active convolution location k, we collect the contributions
    # from those b_j where j = k - i and i runs over valid indices of f.
    for row, k in enumerate(active_idx):
        i_start = max(0, k - (n - 1))
        i_end = min(n - 1, k)
        # i runs from i_start … i_end inclusive
        length = i_end - i_start + 1
        rows.extend([row] * length)
        cols.extend([k - i for i in range(i_start, i_end + 1)])
        data.extend(f[i_start:i_end + 1])

    return csr_matrix((data, (rows, cols)), shape=(len(active_idx), n))


# ----------------------------------------------------------------------
# Main entry point required by the platform
# ----------------------------------------------------------------------


def propose_candidate(budget_s: float = 1000, seed: int = 0, **kwargs):
    """
    Search for a non‑negative step‑function that minimises evaluate_sequence().
    The routine respects the supplied time budget (seconds) and returns
    the best sequence found as a plain Python list.
    """
    import math
    import numpy as np
    import time

    # Try to import the LP solver – if unavailable we fall back to pure GD.
    try:
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix
        _lp_available = True
    except Exception:
        _lp_available = False
        print("[info] SciPy linear programming not available – LP phases disabled.")

    # ----- 1. Problem size -------------------------------------------------
    # Use the length of a previously found construction if present.
    height_seq_global = globals().get("height_sequence_1")
    if isinstance(height_seq_global, (list, tuple, np.ndarray)):
        n = len(height_seq_global)
        start_from_global = True
    else:
        n = 4000               # safe default when nothing is given
        start_from_global = False

    target_sum = math.sqrt(2.0 * n)   # Σ a_i = √(2 n)

    # ----- 2. Bookkeeping --------------------------------------------------
    best_seq = None
    best_score = float("inf")        # lower is better (equals max conv)

    rng = np.random.default_rng(seed)

    deadline = time.time() + budget_s - 2.0   # 2‑second safety margin
    restart_counter = 0

    # ----- 3. Main optimisation loop (restarts) ----------------------------
    while time.time() < deadline:
        restart_counter += 1

        # ---- a) Initial candidate -----------------------------------------
        if restart_counter == 1 and start_from_global:
            a = np.array(height_seq_global, dtype=float)
            # Rescale to the required total sum
            a = a * (target_sum / a.sum())
        else:
            a = _initial_powerlaw(n, target_sum, rng)

        # ---- b) Local best tracking ----------------------------------------
        local_best_seq = a.copy()
        conv = _full_convolution(a)
        local_best_score = conv.max()

        # ---- c) Parameters for this restart --------------------------------
        iteration = 0
        eta_initial = 0.6
        tau_candidates = (0.2, 0.4, 0.6, 0.8)   # mixing factors for LP updates
        lp_every = 3000                       # try an LP step every this many iters
        max_active_lp = 300                   # limit active rows for LP (speed)

        # Run‑time limit for the current restart (leaving time for others)
        restart_deadline = time.time() + min(180.0, deadline - time.time())

        while time.time() < restart_deadline:
            # ---- i) Full self‑convolution and current max -------------------
            conv = _full_convolution(a)
            max_val = conv.max()

            # ---- ii) Update local & global bests ---------------------------
            if max_val < local_best_score:
                local_best_score = max_val
                local_best_seq = a.copy()
                print(f"[restart {restart_counter:02d} iter {iteration:07d}] "
                      f"local best = {local_best_score:.6f}")

            if max_val < best_score:
                best_score = max_val
                best_seq = a.copy()
                print(f"[global] new best = {best_score:.6f} "
                      f"(restart {restart_counter}, iter {iteration})")

            # ---- iii) Occasionally perform an LP improvement -----------------
            if _lp_available and (iteration % lp_every == 0) and (iteration > 0):
                # Active constraints: values within a small relative tolerance
                eps_lp = max_val * 0.02
                active_idx = np.where(conv >= max_val - eps_lp)[0]
                # Randomly prune if too many active rows
                if len(active_idx) > max_active_lp:
                    rng.shuffle(active_idx)
                    active_idx = np.sort(active_idx[:max_active_lp])

                if len(active_idx) > 0:
                    # Build the (tiny) LP matrix A_ub @ b <= M
                    A_ub = _build_active_constraint_matrix(a, active_idx)
                    b_ub = np.full(len(active_idx), max_val)
                    c = -np.ones(n)                 # maximise sum(b) <=> minimise -sum(b)
                    bounds = [(0, None)] * n
                    try:
                        res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                                      bounds=bounds, method='highs')
                        if res.success:
                            b = res.x
                            s = b.sum()
                            if s > 0:
                                # Scale to correct total sum
                                g = b * (target_sum / s)

                                # Try a few mixing factors τ and keep the best improvement
                                improved = False
                                for tau in tau_candidates:
                                    cand = (1 - tau) * a + tau * g
                                    cand = np.clip(cand, 0.0, None)
                                    cand = cand * (target_sum / cand.sum())
                                    cand_max = _full_convolution(cand).max()
                                    if cand_max < max_val - 1e-9:
                                        a = cand
                                        max_val = cand_max
                                        improved = True
                                        break
                                if improved:
                                    # Skip the regular gradient step this iteration
                                    iteration += 1
                                    continue
                    except Exception as exc_lp:
                        # In case something goes wrong, silently ignore and continue.
                        pass

            # ---- iv) Gradient step on the L∞ objective ----------------------
            # Determine active set for sub‑gradient (same tolerance as LP)
            eps_grad = max_val * 0.02
            active_mask = conv >= (max_val - eps_grad)
            w = active_mask.astype(float)          # binary indicator vector
            grad = 2.0 * _valid_correlation(w, a)   # sub‑gradient

            # Exponential‑gradient update (mirror descent)
            eta = eta_initial / (1.0 + iteration * 0.0003)   # slowly decreasing
            a = a * np.exp(-eta * grad)

            # Renormalise to keep Σ a_i = √(2 n) and enforce non‑negativity
            a = np.clip(a, 0.0, None)
            s = a.sum()
            if s == 0:
                a = np.full_like(a, target_sum / n)
            else:
                a = a * (target_sum / s)

            # ---- v) Small random jitter every few hundred iterations --------
            if iteration % 500 == 0 and iteration > 0:
                a += rng.standard_normal(n) * target_sum * 1e-6
                a = np.clip(a, 0.0, None)
                a = a * (target_sum / a.sum())

            iteration += 1

        # End of this restart: compare the local best with the global best.
        if local_best_score < best_score:
            best_score = local_best_score
            best_seq = local_best_seq.copy()
            print(f"[global after restart] new best = {best_score:.6f}")

    # ----------------------------------------------------------------------
    # 4. Return the best sequence (as a plain Python list)
    # ----------------------------------------------------------------------
    if best_seq is None:
        # Fallback – uniform distribution (should never happen)
        best_seq = np.full(n, target_sum / n)

    print(f"[done] total restarts = {restart_counter}, best max‑conv = {best_score:.6f}")
    return best_seq.tolist()