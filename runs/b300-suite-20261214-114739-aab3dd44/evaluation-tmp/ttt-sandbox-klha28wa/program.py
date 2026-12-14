# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def _build_sylvester_hadamard(limit):
    """Build a Sylvester Hadamard matrix of order >= limit (size power of two)."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

# Pre‑computed Sylvester Hadamard of size 32 (next power of two > 29)
_FULL_HAD_32 = _build_sylvester_hadamard(32)

def _legendre_matrix(p):
    """Create the Legendre symbol matrix of prime order p."""
    residues = {(i * i) % p for i in range(1, p)}  # quadratic residues modulo p (excluding 0)
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _random_equivalent(mat):
    """Randomly flip signs of rows and columns (preserves |det|)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _random_perm_equivalent(mat):
    """Randomly permute rows and columns then flip signs (preserves |det|)."""
    n = mat.shape[0]
    perm_rows = np.random.permutation(n)
    perm_cols = np.random.permutation(n)
    mat_perm = mat[perm_rows][:, perm_cols]
    # then random signs
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat_perm * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _sub_hadamard(m):
    """Extract random m×m sub‑matrix from the pre‑computed Sylvester Hadamard."""
    rows = random.sample(range(_FULL_HAD_32.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_32.shape[0]), m)
    return _FULL_HAD_32[np.ix_(rows, cols)].astype(np.int8)

def _steepest_ascent(mat, max_iters=None, recompute_interval=100, tol=1e-12):
    """
    Greedy optimisation: repeatedly flip the single entry that yields the
    largest multiplicative increase in the absolute determinant.
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 80
    # Compute inverse (float)
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    steps = 0
    while steps < max_iters:
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        # Flip entry
        mat[i, j] = -a_ij

        # Sherman‑Morrison update of the inverse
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

    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def _pair_flip_opt(mat, cur_det, trials=3000):
    """
    Randomly try a number of double‑flips and keep the best improvement.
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

def _escape_and_optimize(mat, attempts=6, flips_per_attempt=8):
    """
    Apply a few random perturbations (flipping a handful of entries) and
    re‑optimise each perturbed matrix with steepest ascent, followed by a
    pair‑flip polishing.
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
        pert, val = _steepest_ascent(pert, max_iters=n * n * 60)
        pert, val = _pair_flip_opt(pert, val, trials=1500)
        if val > best_det:
            best, best_det = pert, val
    return best, best_det

def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n ±1 matrix with a large determinant.
    The search blends deterministic seeds (Legendre, Sylvester sub‑matrix) with
    aggressive local optimisation and periodic escape‑steps.
    """
    # ---- Deterministic seeds -------------------------------------------------
    legendre = _legendre_matrix(n).astype(np.int8)
    legendre_plus = legendre.copy()
    np.fill_diagonal(legendre_plus, 1)

    # Optimise the two Legendre seeds using steepest ascent
    cur_mat1, cur_det1 = _steepest_ascent(legendre.copy())
    cur_mat2, cur_det2 = _steepest_ascent(legendre_plus.copy())

    best_mat, best_det = (cur_mat1, cur_det1) if cur_det1 >= cur_det2 else (cur_mat2, cur_det2)

    # ---- Random seeds --------------------------------------------------------
    for _ in range(20):
        rnd = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        rnd_opt, val = _steepest_ascent(rnd)
        if val > best_det:
            best_mat, best_det = rnd_opt.copy(), val

    # ---- Main time‑bounded search --------------------------------------------
    start_time = time.time()
    # Reserve a safe margin for final polishing
    time_budget = 470.0  # seconds

    while time.time() - start_time < time_budget:
        # Choose a construction strategy
        r = random.random()
        if r < 0.18:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.35:
            cand = _sub_hadamard(n)
        elif r < 0.52:
            cand = _random_equivalent(_legendre_matrix(n))
        elif r < 0.69:
            # Perturb the current best with moderate fraction of flips
            cand = best_mat.copy()
            flip_frac = random.uniform(0.04, 0.10)
            num_flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), num_flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                cand[i, j] = -cand[i, j]
        elif r < 0.86:
            # Apply random row/col sign flips and permutation to Legendre
            cand = _random_perm_equivalent(_legendre_matrix(n))
        else:
            # Small random perturbation of best with row/col flips
            cand = _random_equivalent(best_mat)

        # Local optimisation
        cand, det_val = _steepest_ascent(cand, max_iters=n * n * 70)

        # Escape and re‑optimise
        cand, det_val = _escape_and_optimize(cand, attempts=4, flips_per_attempt=6)

        # Pair‑flip polishing
        cand, det_val = _pair_flip_opt(cand, det_val, trials=3000)

        if det_val > best_det:
            best_mat, best_det = cand.copy(), det_val

    # ---- Final intensive polishing -------------------------------------------
    # Deep steepest ascent
    best_mat, _ = _steepest_ascent(best_mat, max_iters=n * n * 250)

    # Exhaustive pair‑flip search
    best_mat, _ = _pair_flip_opt(
        best_mat,
        abs(float(np.linalg.det(best_mat.astype(float)))),
        trials=5000,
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
