# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def _sylvester_hadamard(limit):
    """Return the smallest Sylvester Hadamard matrix with size >= limit."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

# Pre‑compute a 64×64 Sylvester matrix for richer sub‑matrix sampling.
_FULL_HAD_64 = _sylvester_hadamard(64)

def _legendre_matrix(p):
    """Legendre‑symbol matrix of order p (prime). Diagonal entries are –1."""
    residues = {(i * i) % p for i in range(1, p)}
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _random_equivalent(mat):
    """Apply independent random row/column sign flips (|det| unchanged)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _sub_hadamard(m):
    """Extract a random m×m submatrix from the 64×64 Sylvester matrix."""
    rows = random.sample(range(_FULL_HAD_64.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_64.shape[0]), m)
    return _FULL_HAD_64[np.ix_(rows, cols)].astype(np.int8)

def _determinant_abs(mat):
    """Absolute determinant of a ±1 matrix, evaluated in double precision."""
    try:
        return abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        return 0.0

def _steepest_ascent(mat, max_iters=None, max_time=None):
    """
    Greedy optimisation: repeatedly flip the single entry that gives the
    largest multiplicative increase in the absolute determinant.
    Returns the refined matrix and its absolute determinant.
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 80
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    recompute_interval = 100     # Refresh the inverse periodically for stability.
    steps = 0
    tol = 1e-14
    start = time.time()

    while True:
        if max_time is not None and (time.time() - start) >= max_time:
            break

        # Multiplicative factor when entry (i,j) is flipped.
        factor = 1.0 - 2.0 * mat * invA.T          # (n,n) array
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        # Perform the flip.
        mat[i, j] = -a_ij

        # Sherman‑Morrison update for the inverse.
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
            invA -= (alpha * np.outer(col_i, row_j)) / denom

        steps += 1
        if steps % recompute_interval == 0:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))

        if steps >= max_iters:
            break

    det_val = _determinant_abs(mat)
    return mat, det_val

def _pair_flip_opt(mat, cur_det, trials=800):
    """
    Randomly flip two entries and keep the best improvement.
    Returns the best matrix found and its absolute determinant.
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
        det_val = _determinant_abs(cand)
        if det_val > best_det:
            best_det = det_val
            best_mat = cand
    return best_mat, best_det

def _escape_and_optimize(mat, attempts=4, flips_per_attempt=5):
    """
    Apply a few random perturbations (flipping a handful of entries) and
    re‑optimise each perturbed matrix with steepest ascent.
    Returns the best matrix encountered.
    """
    best = mat.copy()
    best_det = _determinant_abs(mat)
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for __ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = _steepest_ascent(pert, max_iters=n * n * 60)
        pert, val = _pair_flip_opt(pert, val, trials=500)
        if val > best_det:
            best, best_det = pert, val
    return best, best_det

def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n matrix with entries ±1 that (approximately)
    maximises the absolute determinant.
    """
    # ---- Deterministic seeds -------------------------------------------------
    base_legendre = _legendre_matrix(n).astype(np.int8)
    legendre_plus = base_legendre.copy()
    np.fill_diagonal(legendre_plus, 1)

    # ---- Timing --------------------------------------------------------------
    start_time = time.time()
    time_budget = 470.0   # reserve a few seconds for final polishing

    # ---- Helper to keep track of the current best -----------------------------
    best_mat = None
    best_det = -1.0

    def _maybe_update(candidate, det_val):
        nonlocal best_mat, best_det
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ---- Initial exploration (diverse seeds) ---------------------------------
    # 1) Optimise deterministic Legendre seeds.
    for seed in (base_legendre, legendre_plus):
        cand, val = _steepest_ascent(seed.copy(), max_iters=n * n * 80)
        cand, val = _pair_flip_opt(cand, val, trials=1000)
        _maybe_update(cand, val)

    # 2) Random equivalents of the Legendre matrices.
    for _ in range(25):
        cand = _random_equivalent(base_legendre)
        cand, val = _steepest_ascent(cand, max_iters=n * n * 80)
        cand, val = _pair_flip_opt(cand, val, trials=800)
        _maybe_update(cand, val)

    for _ in range(15):
        cand = _random_equivalent(legendre_plus)
        cand, val = _steepest_ascent(cand, max_iters=n * n * 80)
        cand, val = _pair_flip_opt(cand, val, trials=800)
        _maybe_update(cand, val)

    # 3) Pure random matrices.
    for _ in range(30):
        cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        cand, val = _steepest_ascent(cand, max_iters=n * n * 80)
        cand, val = _pair_flip_opt(cand, val, trials=800)
        _maybe_update(cand, val)

    # 4) Random sub‑Hadamard blocks taken from the 64×64 Sylvester matrix.
    for _ in range(30):
        cand = _sub_hadamard(n)
        cand, val = _steepest_ascent(cand, max_iters=n * n * 80)
        cand, val = _pair_flip_opt(cand, val, trials=800)
        _maybe_update(cand, val)

    # Fallback in the extremely unlikely event that no seed succeeded.
    if best_mat is None:
        best_mat, best_det = _steepest_ascent(np.random.choice([-1, 1], size=(n, n)).astype(np.int8),
                                              max_iters=n * n * 80)

    # ---- Main time‑bounded search ---------------------------------------------
    while time.time() - start_time < time_budget:
        # Randomly pick a generation strategy.
        r = random.random()
        if r < 0.15:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.30:
            cand = _sub_hadamard(n)
        elif r < 0.45:
            cand = _random_equivalent(base_legendre)
        elif r < 0.60:
            cand = _random_equivalent(legendre_plus)
        elif r < 0.75:
            # Gentle perturbation of the current best.
            cand = best_mat.copy()
            flip_frac = random.uniform(0.04, 0.10)
            num_flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), num_flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                cand[i, j] = -cand[i, j]
        else:
            # Slightly jittered Legendre matrix (fresh signs).
            cand = _random_equivalent(_legendre_matrix(n))

        # Local greedy optimisation (moderate budget).
        cand, val = _steepest_ascent(cand, max_iters=n * n * 70)

        # Occasionally perform a more adventurous escape‑and‑re‑optimise step.
        if random.random() < 0.25:
            cand, val = _escape_and_optimize(cand, attempts=2, flips_per_attempt=4)

        # Double‑flip polishing.
        cand, val = _pair_flip_opt(cand, val, trials=1200)

        _maybe_update(cand, val)

    # ---- Final intensive polishing --------------------------------------------
    # A longer steepest‑ascent pass on the best candidate found.
    best_mat, _ = _steepest_ascent(best_mat, max_iters=n * n * 200)

    # Exhaustive‑ish double‑flip search for the final push.
    best_mat, _ = _pair_flip_opt(
        best_mat,
        _determinant_abs(best_mat),
        trials=3500,
    )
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
