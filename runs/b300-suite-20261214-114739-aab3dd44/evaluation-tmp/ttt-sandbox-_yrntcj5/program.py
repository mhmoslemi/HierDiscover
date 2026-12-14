# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def _build_sylvester_hadamard(limit):
    """Construct a Sylvester Hadamard matrix of size at least `limit`."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

# Pre‑compute a 32×32 Sylvester Hadamard matrix for sub‑matrix sampling
_FULL_HAD_32 = _build_sylvester_hadamard(32)

def _legendre_matrix(p):
    """Return the Legendre‑symbol matrix of order p (prime)."""
    residues = {(i * i) % p for i in range(1, p)}
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _random_equivalent(mat):
    """Apply independent random row/column sign flips and a random permutation."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    new = (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)
    perm_r = np.random.permutation(n)
    perm_c = np.random.permutation(n)
    new = new[perm_r][:, perm_c]
    return new

def _sub_hadamard(m):
    """Extract a random m×m submatrix from the 32×32 Sylvester matrix."""
    rows = random.sample(range(_FULL_HAD_32.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_32.shape[0]), m)
    return _FULL_HAD_32[np.ix_(rows, cols)].astype(np.int8)

def _steepest_ascent(mat, max_iters=None, recompute_interval=200, tol=1e-14):
    """
    Greedy optimisation: repeatedly flip the single entry that yields the
    largest multiplicative increase in the absolute determinant.
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 80
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    steps = 0
    while True:
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        mat[i, j] = -a_ij

        alpha = -2.0 * a_ij
        col_i = invA[:, i].copy()
        row_j = invA[j, :].copy()
        denom = f
        if abs(denom) < 1e-14:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))
        else:
            invA = invA - (alpha * np.outer(col_i, row_j)) / denom

        steps += 1
        if steps % recompute_interval == 0:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))

        if max_iters is not None and steps >= max_iters:
            break

    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def _pair_flip_opt(mat, cur_det, trials=1200):
    """
    Random double‑flip hill‑climbing: try a number of random pairs of flips,
    keep the best improvement.
    """
    n = mat.shape[0]
    best_mat = mat
    best_det = cur_det
    for _ in range(trials):
        i1, j1 = random.randrange(n), random.randrange(n)
        i2, j2 = random.randrange(n), random.randrange(n)
        if i1 == i2 and j1 == j2:
            continue
        cand = best_mat.copy()
        cand[i1, j1] = -cand[i1, j1]
        cand[i2, j2] = -cand[i2, j2]
        try:
            det_val = abs(float(np.linalg.det(cand.astype(float))))
        except Exception:
            det_val = 0.0
        if det_val > best_det:
            best_det = det_val
            best_mat = cand
    return best_mat, best_det

def _escape_and_optimize(mat, attempts=5, flips_per_attempt=6):
    """
    Apply a few random perturbations (flipping a handful of entries) and
    re‑optimise each perturbed matrix with steepest ascent.
    """
    best = mat.copy()
    best_det = abs(float(np.linalg.det(mat.astype(float))))
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for __ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = _steepest_ascent(pert)
        pert, val = _pair_flip_opt(pert, val, trials=500)
        if val > best_det:
            best, best_det = pert, val
    return best, best_det

def _deep_optimize(mat, total_time_budget):
    """
    Perform a thorough local search on `mat` using a mixture of
    steepest ascent, escape moves and extensive double‑flip polishing.
    The routine respects `total_time_budget` seconds.
    """
    start = time.time()
    # Heavy steepest‑ascent pass
    mat, _ = _steepest_ascent(mat, max_iters=mat.shape[0] * mat.shape[0] * 200)

    # Escape‑and‑optimise cycles (time‑bounded)
    escape_calls = 0
    max_escape_calls = 8
    while time.time() - start < total_time_budget * 0.6 and escape_calls < max_escape_calls:
        mat, _ = _escape_and_optimize(mat, attempts=6, flips_per_attempt=7)
        escape_calls += 1

    # Aggressive pair‑flip polishing
    mat, _ = _pair_flip_opt(mat,
                            abs(float(np.linalg.det(mat.astype(float)))),
                            trials=4000)

    # Final steepest‑ascent refinement
    mat, _ = _steepest_ascent(mat, max_iters=mat.shape[0] * mat.shape[0] * 300)

    # Final exhaustive double‑flip search (still time‑aware)
    elapsed = time.time() - start
    remaining = total_time_budget - elapsed
    if remaining > 2.0:
        final_trials = int(min(8000, remaining * 180))  # heuristic: ~180 trials per second
        mat, _ = _pair_flip_opt(mat,
                                abs(float(np.linalg.det(mat.astype(float)))),
                                trials=final_trials)

    return mat

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 that (heuristically) maximises
    the absolute determinant. The implementation mixes deterministic constructions
    (Legendre symbols, Sylvester sub‑matrices) with intensive multi‑stage local search.
    """
    # --- Deterministic seeds -------------------------------------------------
    base_legendre = _legendre_matrix(n).astype(np.int8)          # diagonal –1
    base_legendre_plus = base_legendre.copy()
    np.fill_diagonal(base_legendre_plus, 1)                     # diagonal +1

    # Quick optimisation of the two Legendre seeds (cheap budget)
    cheap_max = n * n * 30
    cur_mat1, cur_det1 = _steepest_ascent(base_legendre.copy(), max_iters=cheap_max)
    cur_mat2, cur_det2 = _steepest_ascent(base_legendre_plus.copy(), max_iters=cheap_max)

    if cur_det1 >= cur_det2:
        best_mat, best_det = cur_mat1, cur_det1
    else:
        best_mat, best_det = cur_mat2, cur_det2

    # --- Random seed phase --------------------------------------------------
    for _ in range(30):
        rnd = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        rnd_opt, val = _steepest_ascent(rnd, max_iters=cheap_max)
        if val > best_det:
            best_mat, best_det = rnd_opt, val

    # --- Main cheap exploration ---------------------------------------------
    start_time = time.time()
    total_budget = 460.0                     # seconds allocated for the whole search
    cheap_budget = total_budget * 0.78       # ~78 % for cheap exploration

    while time.time() - start_time < cheap_budget:
        r = random.random()
        if r < 0.18:
            # Purely random matrix
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.36:
            # Random sub‑Hadamard from the 32×32 Sylvester matrix
            cand = _sub_hadamard(n)
        elif r < 0.54:
            # Legendre matrix with random row/column sign flips
            cand = _random_equivalent(_legendre_matrix(n))
        elif r < 0.72:
            # Slight perturbation of the current best
            cand = best_mat.copy()
            flip_frac = random.uniform(0.05, 0.13)   # flip 5‑13 % of entries
            num_flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), num_flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                cand[i, j] = -cand[i, j]
        else:
            # Random row/col sign flips applied to the Legendre matrix
            cand = _random_equivalent(_legendre_matrix(n))

        # Cheap local optimisation
        cand, det_val = _steepest_ascent(cand, max_iters=cheap_max // 2)
        # Light double‑flip polishing
        cand, det_val = _pair_flip_opt(cand, det_val, trials=800)

        if det_val > best_det:
            best_det = det_val
            best_mat = cand.copy()

    # --- Deep optimisation of the best candidate -----------------------------
    elapsed = time.time() - start_time
    remaining_budget = max(0.0, total_budget - elapsed)
    if remaining_budget > 5.0:
        best_mat = _deep_optimize(best_mat, total_time_budget=remaining_budget)

    # Ensure final matrix uses int8 entries
    return best_mat.astype(np.int8)
# EVOLVE-BLOCK-END


# Fixed API for evaluator
def run_code():
    """
    Run the Hadamard matrix constructor for n=29.
    
    Returns:
        Tuple of (matrix,) where matrix is an (29, 29) array with entries ±1
    """
    matrix = construct_hadamard_matrix(n=29)
    return (matrix,)


if __name__ == "__main__":
    matrix = run_code()[0]
    print(f"Constructed Hadamard matrix of size {matrix.shape[0]}x{matrix.shape[1]}")
    # Calculate determinant for verification
    det_val = np.linalg.det(matrix.astype(float))
    print(f"Determinant: {abs(det_val):.2e}")
