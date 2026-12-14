# EVOLVE-BLOCK-START
import numpy as np
import random
import itertools
import time

# ----------------------------------------------------------------------
# Utility: generate Sylvester Hadamard matrices (powers of two)
# ----------------------------------------------------------------------
def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit` (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑compute two Sylvester matrices for quick extraction.
_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

# ----------------------------------------------------------------------
# Legendre (Paley) matrix for a prime p ≡ 1 (mod 4)
# ----------------------------------------------------------------------
def legendre_matrix(p):
    """Paley (Legendre) matrix of size p (prime, p ≡ 1 (mod 4)).
       Diagonal entries are -1."""
    qr = {(i * i) % p for i in range(1, p)}      # quadratic residues, 0 excluded
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            M[i, j] = 1 if diff in qr else -1
    return M

# ----------------------------------------------------------------------
# Random sub‑matrix extraction from a pre‑computed Sylvester matrix
# ----------------------------------------------------------------------
def sub_hadamard(m):
    """Random m×m sub‑matrix taken from a pre‑computed Sylvester Hadamard."""
    source = _FULL_HADAMARD_64 if m > 32 else _FULL_HADAMARD_32
    rows = random.sample(range(source.shape[0]), m)
    cols = random.sample(range(source.shape[0]), m)
    return source[np.ix_(rows, cols)].astype(np.int8)

# ----------------------------------------------------------------------
# Normalise matrix so that the first row and first column are all +1
# ----------------------------------------------------------------------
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

# ----------------------------------------------------------------------
# Random fully‑random ±1 matrix (canonical first row/col)
# ----------------------------------------------------------------------
def random_candidate(n):
    """Fully random ±1 matrix with first row/col normalised to +1."""
    mat = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
    return normalize_first_row_col(mat)

# ----------------------------------------------------------------------
# Flip whole rows or columns (does not change |det|)
# ----------------------------------------------------------------------
def random_row_col_flips(mat, flips=1):
    n = mat.shape[0]
    for _ in range(flips):
        if random.random() < 0.5:
            i = random.randrange(n)
            mat[i, :] = -mat[i, :]
        else:
            j = random.randrange(n)
            mat[:, j] = -mat[:, j]
    return mat

# ----------------------------------------------------------------------
# Greedy hill‑climbing: iteratively flip the single entry that yields the
# largest multiplicative improvement in absolute determinant.
# ----------------------------------------------------------------------
def steepest_ascent(mat):
    """Greedy hill‑climbing by repeatedly flipping the entry that yields the biggest |det| gain."""
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)

    try:
        invA = np.linalg.inv(A)
        cur_det = float(np.linalg.det(A))
    except np.linalg.LinAlgError:
        cur_det = float(np.linalg.det(A))
        # If singular, just return the current matrix (rare)
        return mat, abs(cur_det)

    max_iters = n * n * 100
    tol = 1e-12

    for _ in range(max_iters):
        # factor[i,j] = det(A')/det(A) for flipping entry (i,j)
        factor = 1.0 - 2.0 * mat * invA.T          # (n, n) float64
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

        # Update the inverse via Sherman‑Morrison formula.
        delta = -2.0 * a_ij
        denom = 1.0 + delta * invA[j, i]          # = factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(np.float64))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    return mat, final_det

# ----------------------------------------------------------------------
# Escape + re‑optimise: perturb a matrix a few times then hill‑climb again.
# ----------------------------------------------------------------------
def escape_and_optimize(mat, attempts=5, flips_per_attempt=2, rowcol_flips=1):
    """Perform a few random perturbations and re‑optimise; keep the best result."""
    best = mat
    best_val = abs(float(np.linalg.det(best.astype(np.float64))))
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert = random_row_col_flips(pert, rowcol_flips)
        pert, val = steepest_ascent(pert)
        if val > best_val:
            best_val = val
            best = pert
    return best, best_val

# ----------------------------------------------------------------------
# Exhaustive search for the best principal sub‑matrix of a small Hadamard.
# Used for the 32×32 matrix where the drop size (3) is modest.
# ----------------------------------------------------------------------
def principal_submatrix_best(H, target_n):
    """Return the principal sub‑matrix of size `target_n` from H with the largest |det|."""
    size = H.shape[0]
    drop = size - target_n
    if drop < 0:
        raise ValueError("target_n larger than source matrix")
    best_val = -1.0
    best_sub = None
    indices = list(range(size))
    # Enumerate all ways to drop `drop` rows/cols (they are the same set)
    for drop_idxs in itertools.combinations(indices, drop):
        keep = [i for i in indices if i not in drop_idxs]
        sub = H[np.ix_(keep, keep)]
        sign, logdet = np.linalg.slogdet(sub.astype(np.float64))
        if sign == 0:
            continue
        val = np.exp(logdet)
        if val > best_val:
            best_val = val
            best_sub = sub.copy()
    return best_sub

# ----------------------------------------------------------------------
# Greedy construction of a high‑quality principal sub‑matrix from a large
# Sylvester matrix (here size 64). We iteratively drop the row/col whose
# removal yields the largest determinant after the drop.
# ----------------------------------------------------------------------
def greedy_principal_submatrix(H, target_n):
    """Greedy removal of rows/cols from a Hadamard matrix to obtain a good principal sub‑matrix."""
    idxs = list(range(H.shape[0]))
    while len(idxs) > target_n:
        best_det = -1.0
        best_remove = None
        # Evaluate the effect of removing each remaining index
        for idx in idxs:
            keep = [i for i in idxs if i != idx]
            sub = H[np.ix_(keep, keep)].astype(np.float64)
            sign, logdet = np.linalg.slogdet(sub)
            if sign == 0:
                continue
            det_val = np.exp(logdet)
            if det_val > best_det:
                best_det = det_val
                best_remove = idx
        # Fallback: if all candidates singular (unlikely) drop a random index
        if best_remove is None:
            best_remove = random.choice(idxs)
        idxs.remove(best_remove)
    return H[np.ix_(idxs, idxs)].astype(np.int8)

# ----------------------------------------------------------------------
# Main constructor – combines several seeds and performs time‑limited
# multi‑restart optimisation.
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Construct a ±1 matrix of order n (default 29) with a large absolute determinant."""
    # -------------------------------------------------------------
    # Deterministic high‑quality seeds: best principal sub‑matrices.
    # -------------------------------------------------------------
    best_principal_32 = None
    try:
        best_principal_32 = principal_submatrix_best(_FULL_HADAMARD_32, n)
        if best_principal_32 is not None:
            best_principal_32 = normalize_first_row_col(best_principal_32)
    except Exception:
        pass

    best_principal_64 = None
    try:
        best_principal_64 = greedy_principal_submatrix(_FULL_HADAMARD_64, n)
        best_principal_64 = normalize_first_row_col(best_principal_64)
    except Exception:
        pass

    # -------------------------------------------------------------
    # Assemble a diverse pool of initial seeds.
    # -------------------------------------------------------------
    seeds = []
    if best_principal_32 is not None:
        seeds.append(best_principal_32)
    if best_principal_64 is not None:
        seeds.append(best_principal_64)

    try:
        seeds.append(normalize_first_row_col(legendre_matrix(n).copy()))
    except Exception:
        pass

    seeds.append(normalize_first_row_col(sub_hadamard(n)))
    seeds.append(random_candidate(n))
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(np.int8))

    # -------------------------------------------------------------
    # Local optimisation of each seed.
    # -------------------------------------------------------------
    best_mat = None
    best_val = -1.0
    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat

    # -------------------------------------------------------------
    # Time‑limited multi‑restart search for further improvements.
    # -------------------------------------------------------------
    start_time = time.time()
    time_budget = 470.0   # seconds (leaves a safety margin)

    # Probabilities for different perturbation strategies.
    prob_random = 0.15
    prob_sub = 0.15
    prob_perturb = 0.30
    prob_legendre = 0.10
    prob_escape = 0.30

    n2 = n * n
    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = random_candidate(n)
        elif r < prob_random + prob_sub:
            cand = normalize_first_row_col(sub_hadamard(n))
        elif r < prob_random + prob_sub + prob_perturb:
            cand = best_mat.copy()
            # Flip a moderate fraction of entries (4‑10 %)
            fraction = random.uniform(0.04, 0.10)
            flips = max(1, int(fraction * n2))
            for _ in range(flips):
                idx = random.randrange(n2)
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        elif r < prob_random + prob_sub + prob_perturb + prob_legendre:
            try:
                cand = normalize_first_row_col(legendre_matrix(n).copy())
            except Exception:
                cand = random_candidate(n)
        else:
            # Escape move based on the incumbent best.
            cand, _ = escape_and_optimize(best_mat.copy(),
                                          attempts=2,
                                          flips_per_attempt=3,
                                          rowcol_flips=1)

        # Local optimisation.
        cand_opt, cand_val = steepest_ascent(cand)

        # Occasionally run a deeper escape from the new candidate.
        if random.random() < 0.12:
            cand_opt, cand_val = escape_and_optimize(cand_opt,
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
