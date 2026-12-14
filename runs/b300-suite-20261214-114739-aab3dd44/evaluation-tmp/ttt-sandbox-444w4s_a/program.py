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

# Pre‑compute 32×32 Sylvester matrix for sub‑matrix sampling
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
    """Apply independent random row/column sign flips (preserves |det|)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _sub_hadamard(m):
    """Extract a random m×m submatrix from the pre‑computed 32×32 Sylvester matrix."""
    rows = random.sample(range(_FULL_HAD_32.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_32.shape[0]), m)
    return _FULL_HAD_32[np.ix_(rows, cols)].astype(np.int8)

def _steepest_ascent(mat, max_iters=None):
    """
    Greedy optimisation: repeatedly flip the single entry that yields the
    largest multiplicative increase in the absolute determinant.
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 80
    # Inverse of the current matrix (float)
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    recompute_interval = 200
    steps = 0
    tol = 1e-14

    while steps < max_iters:
        # factor by which determinant would change if entry (i,j) were flipped
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        # Flip the entry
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

    # Final determinant computation (fresh)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def _pair_flip_opt(mat, cur_det, trials=800):
    """
    Randomly test double flips and keep the best improvement.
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

def _orthogonal_seed(n):
    """Generate a ±1 matrix from the sign pattern of a random orthogonal matrix."""
    A = np.random.randn(n, n)
    Q, _ = np.linalg.qr(A)
    return np.where(Q >= 0, 1, -1).astype(np.int8)

def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n ±1 matrix with a large determinant.
    Combines deterministic seeds (Legendre, Sylvester sub‑matrices) with
    aggressive local optimisation and time‑bounded stochastic search.
    """
    start_time = time.time()
    # Overall time budget (seconds) — small safety margin.
    time_budget = 470.0

    # -------------------- Deterministic seeds --------------------
    leg = _legendre_matrix(n).astype(np.int8)
    leg_plus = leg.copy()
    np.fill_diagonal(leg_plus, 1)

    seeds = [leg, leg_plus]

    # Sylvester sub‑matrix seed
    try:
        seeds.append(_sub_hadamard(n))
    except Exception:
        pass

    # Random orthogonal‑sign seeds
    for _ in range(2):
        seeds.append(_orthogonal_seed(n))

    # Purely random seeds
    for _ in range(3):
        seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(np.int8))

    # Randomly signed Legendre matrices
    for _ in range(2):
        seeds.append(_random_equivalent(_legendre_matrix(n)))

    best_mat = None
    best_det = -1.0

    def _evaluate(mat):
        """Update the global best matrix if `mat` has a larger determinant."""
        nonlocal best_mat, best_det
        det_val = abs(float(np.linalg.det(mat.astype(float))))
        if det_val > best_det:
            best_det = det_val
            best_mat = mat.copy()
        return det_val

    # Process each seed with a short local optimisation
    for seed in seeds:
        mat = seed.copy()
        mat, _ = _steepest_ascent(mat, max_iters=n * n * 80)
        mat, _ = _pair_flip_opt(mat, abs(float(np.linalg.det(mat.astype(float)))), trials=1200)
        _evaluate(mat)

    # -------------------- Main stochastic search --------------------
    while time.time() - start_time < time_budget:
        # Choose a generation strategy
        r = random.random()
        if r < 0.35:
            # Perturb the current best solution
            if best_mat is None:
                cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
            else:
                cand = best_mat.copy()
                # Flip a modest fraction of entries
                flip_frac = random.uniform(0.02, 0.09)   # 2‑9 %
                num_flips = max(1, int(flip_frac * n * n))
                idxs = random.sample(range(n * n), num_flips)
                for idx in idxs:
                    i = idx // n
                    j = idx % n
                    cand[i, j] = -cand[i, j]
        elif r < 0.55:
            # Completely random matrix
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.75:
            # Random sub‑matrix of the Sylvester 32×32
            cand = _sub_hadamard(n)
        else:
            # Randomly signed Legendre matrix
            cand = _random_equivalent(_legendre_matrix(n))

        # Local optimisation
        cand, _ = _steepest_ascent(cand, max_iters=n * n * 60)
        cand, _ = _pair_flip_opt(cand, abs(float(np.linalg.det(cand.astype(float)))), trials=800)

        _evaluate(cand)

    # -------------------- Final polishing --------------------
    if best_mat is None:
        # Should never happen, but return a trivial matrix if it does.
        return np.ones((n, n), dtype=np.int8)

    best_mat, _ = _steepest_ascent(best_mat, max_iters=n * n * 200)
    best_mat, _ = _pair_flip_opt(
        best_mat,
        abs(float(np.linalg.det(best_mat.astype(float)))),
        trials=5000,
    )

    # One final greedy pass to ensure no single‑flip improvement remains
    while True:
        try:
            invA = np.linalg.inv(best_mat.astype(float))
        except np.linalg.LinAlgError:
            invA = np.linalg.pinv(best_mat.astype(float))
        factor = 1.0 - 2.0 * best_mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= 1e-14:
            break
        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        best_mat[i, j] = -best_mat[i, j]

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
