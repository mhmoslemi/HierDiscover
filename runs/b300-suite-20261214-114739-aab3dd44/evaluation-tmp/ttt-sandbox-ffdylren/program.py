# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def sylvester_hadamard(k):
    """Generate Sylvester Hadamard matrix of order at least k (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < k:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester matrices for quick sub‑matrix extraction.
_HAD_32 = sylvester_hadamard(32)
_HAD_64 = sylvester_hadamard(64)

def legendre_matrix(p):
    """Paley (Legendre) matrix of prime order p (p ≡ 1 (mod 4)). Diagonal = –1."""
    qr = {(i * i) % p for i in range(1, p)}
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            M[i, j] = 1 if diff in qr else -1
    return M

def normalize_first_row_col(mat):
    """Flip rows/columns so that the first row and column consist of +1."""
    n = mat.shape[0]
    for j in range(n):
        if mat[0, j] == -1:
            mat[:, j] = -mat[:, j]
    for i in range(n):
        if mat[i, 0] == -1:
            mat[i, :] = -mat[i, :]
    return mat

def random_candidate(n):
    """Fully random ±1 matrix with first row and column normalised to +1."""
    mat = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
    return normalize_first_row_col(mat)

def random_row_col_flips(mat, flips=1):
    """Flip whole rows or columns; does not change |det|."""
    n = mat.shape[0]
    for _ in range(flips):
        if random.random() < 0.5:
            i = random.randrange(n)
            mat[i, :] = -mat[i, :]
        else:
            j = random.randrange(n)
            mat[:, j] = -mat[:, j]
    return mat

def sub_hadamard(m, source=None):
    """Random m×m sub‑matrix taken from a pre‑computed Sylvester Hadamard."""
    if source is None:
        source = _HAD_64 if m > 32 else _HAD_32
    rows = random.sample(range(source.shape[0]), m)
    cols = random.sample(range(source.shape[0]), m)
    return source[np.ix_(rows, cols)].astype(np.int8)

def steepest_ascent(mat, max_iters=None, time_limit=None):
    """Greedy hill‑climbing by repeatedly flipping the entry that yields the biggest |det| gain."""
    n = mat.shape[0]
    A = mat.astype(np.float64)
    try:
        invA = np.linalg.inv(A)
        cur_det = float(np.linalg.det(A))
    except np.linalg.LinAlgError:
        cur_det = float(np.linalg.det(A))
        return mat, abs(cur_det)

    if max_iters is None:
        max_iters = n * n * 500     # generous upper bound
    tol = 1e-12
    start = time.time()
    for _ in range(max_iters):
        if time_limit is not None and time.time() - start > time_limit:
            break

        # factor = det after flipping (i,j) divided by current det
        factor = 1.0 - 2.0 * mat * invA.T          # shape (n,n)
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        # Apply the flip.
        mat[i, j] = -a_ij
        cur_det *= f

        # Update the inverse via Sherman‑Morrison.
        delta = -2.0 * a_ij
        denom = 1.0 + delta * invA[j, i]          # = factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(np.float64))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    return mat, final_det

def escape_and_optimize(mat, attempts=5, flips_per_attempt=2, rowcol_flips=1):
    """Perform a few random perturbations and re‑optimise; keep the best result."""
    best = mat
    best_val = abs(float(np.linalg.det(best.astype(np.float64))))
    for _ in range(attempts):
        pert = best.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(mat.shape[0])
            j = random.randrange(mat.shape[1])
            pert[i, j] = -pert[i, j]
        pert = random_row_col_flips(pert, rowcol_flips)
        pert, val = steepest_ascent(pert)
        if val > best_val:
            best_val = val
            best = pert
    return best, best_val

def construct_hadamard_matrix(n=29):
    """Construct a ±1 matrix of order n (default 29) with a large absolute determinant."""
    # -------------------------------------------------------------
    # Deterministic high‑quality seed: best principal sub‑matrix of
    # a Sylvester Hadamard of order 32 (exhaustively searched).
    # -------------------------------------------------------------
    size = _HAD_32.shape[0]
    drop = size - n
    best_principal = None
    best_val = -1.0
    from itertools import combinations
    indices = list(range(size))
    for drop_idxs in combinations(indices, drop):
        keep = [i for i in indices if i not in drop_idxs]
        sub = _HAD_32[np.ix_(keep, keep)]
        val = abs(float(np.linalg.det(sub.astype(np.float64))))
        if val > best_val:
            best_val = val
            best_principal = sub.copy()
    if best_principal is not None:
        best_principal = normalize_first_row_col(best_principal)

    # -------------------------------------------------------------
    # Assemble a diverse pool of initial seeds.
    # -------------------------------------------------------------
    seeds = []

    # Legendre matrix (prime 29, p ≡ 1 (mod 4))
    try:
        seeds.append(normalize_first_row_col(legendre_matrix(n).copy()))
    except Exception:
        pass

    # Random sub‑matrices from the large Sylvester matrices
    seeds.append(normalize_first_row_col(sub_hadamard(n, source=_HAD_64)))
    seeds.append(normalize_first_row_col(sub_hadamard(n, source=_HAD_32)))

    # Purely random matrix
    seeds.append(random_candidate(n))

    # Deterministic best principal sub‑matrix from the 32‑order Hadamard
    if best_principal is not None:
        seeds.append(best_principal)

    best_mat = None
    best_val = -1.0

    # -------------------------------------------------------------
    # Hill‑climb each seed.
    # -------------------------------------------------------------
    for seed in seeds:
        mat, val = steepest_ascent(seed.copy())
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # -------------------------------------------------------------
    # Time‑limited multi‑restart search.
    # -------------------------------------------------------------
    start_time = time.time()
    time_budget = 485.0   # seconds (keep a small safety margin)

    n2 = n * n
    while time.time() - start_time < time_budget:
        r = random.random()
        if r < 0.25:
            # Completely new random candidate
            cand = random_candidate(n)
        elif r < 0.5:
            # Sub‑matrix from the 64‑order Sylvester
            cand = normalize_first_row_col(sub_hadamard(n, source=_HAD_64))
        elif r < 0.65:
            # Small perturbation of the incumbent best
            cand = best_mat.copy()
            fraction = random.uniform(0.03, 0.10)   # flip 3‑10 % of entries
            flips = max(1, int(fraction * n2))
            for _ in range(flips):
                idx = random.randrange(n2)
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        elif r < 0.80:
            # Legendre seed (if available)
            try:
                cand = normalize_first_row_col(legendre_matrix(n).copy())
            except Exception:
                cand = random_candidate(n)
        else:
            # Escape move based on the current best matrix
            cand, _ = escape_and_optimize(best_mat.copy(),
                                          attempts=2,
                                          flips_per_attempt=3,
                                          rowcol_flips=1)

        # Local optimisation.
        cand_opt, cand_val = steepest_ascent(cand.copy())

        # Occasionally run a deeper escape.
        if random.random() < 0.10:
            cand_opt, cand_val = escape_and_optimize(cand_opt.copy(),
                                                     attempts=2,
                                                     flips_per_attempt=3,
                                                     rowcol_flips=1)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand_opt.copy()

    # Final normalisation (canonical sign pattern).
    best_mat = normalize_first_row_col(best_mat)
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
