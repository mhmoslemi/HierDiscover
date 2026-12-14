# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import itertools

# ----------------------------------------------------------------------
# Utility: Sylvester Hadamard construction (powers of two)
# ----------------------------------------------------------------------
def _sylvester_hadamard(limit: int) -> np.ndarray:
    """Generate a Sylvester Hadamard matrix of size at least `limit`
    (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester matrices (32, 64, 128) for fast sub‑matrix extraction.
_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)
_FULL_HADAMARD_128 = _sylvester_hadamard(128)

# ----------------------------------------------------------------------
# Normalisation: first row and column to all +1 (sign‑equivalence)
# ----------------------------------------------------------------------
def normalize_first_row_col(mat: np.ndarray) -> np.ndarray:
    """Flip whole rows / columns so that the first row and column are all +1."""
    n = mat.shape[0]
    # Fix first row
    for j in range(n):
        if mat[0, j] == -1:
            mat[:, j] = -mat[:, j]
    # Fix first column
    for i in range(n):
        if mat[i, 0] == -1:
            mat[i, :] = -mat[i, :]
    return mat

# ----------------------------------------------------------------------
# Primer: Paley (Legendre) matrix for a prime p ≡ 1 (mod 4)
# ----------------------------------------------------------------------
def legendre_matrix(p: int) -> np.ndarray:
    """Paley (Legendre) matrix of size p, with diagonal = –1."""
    qr = {(i * i) % p for i in range(1, p)}        # quadratic residues modulo p
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            M[i, j] = 1 if diff in qr else -1
    return M

# ----------------------------------------------------------------------
# Random Sylvester sub‑matrix
# ----------------------------------------------------------------------
def sub_hadamard(m: int) -> np.ndarray:
    """Return a random m×m ±1 sub‑matrix taken from a large Sylvester matrix."""
    # Prefer the largest pre‑computed matrix for more diversity.
    source = _FULL_HADAMARD_128 if m > 32 else _FULL_HADAMARD_32
    rows = random.sample(range(source.shape[0]), m)
    cols = random.sample(range(source.shape[0]), m)
    return source[np.ix_(rows, cols)].astype(np.int8)

# ----------------------------------------------------------------------
# Fully random ±1 matrix (first row/col normalised)
# ----------------------------------------------------------------------
def random_candidate(n: int) -> np.ndarray:
    mat = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
    return normalize_first_row_col(mat)

# ----------------------------------------------------------------------
# Random whole‑row / whole‑column flips (do not affect |det|)
# ----------------------------------------------------------------------
def random_row_col_flips(mat: np.ndarray, flips: int = 1) -> np.ndarray:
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
# Greedy hill‑climbing (steepest ascent) using Sherman‑Morrison
# ----------------------------------------------------------------------
def steepest_ascent(mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Iteratively flip the entry that gives the largest absolute‑determinant gain."""
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)

    # Try to obtain the inverse; if singular we fallback to a single‑step evaluation.
    try:
        invA = np.linalg.inv(A)
        cur_det = float(np.linalg.det(A))
    except np.linalg.LinAlgError:
        cur_det = float(np.linalg.det(A))
        return mat, abs(cur_det)

    max_iters = n * n * 100          # generous upper bound
    tol = 1e-12

    for _ in range(max_iters):
        # factor = det(A')/det(A) for flipping each entry
        factor = 1.0 - 2.0 * mat * invA.T          # shape (n, n)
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

        # Sherman‑Morrison rank‑one update for the inverse.
        delta = -2.0 * a_ij
        denom = 1.0 + delta * invA[j, i]           # = factor[i, j]
        if abs(denom) < 1e-14:                     # numerical safeguard
            invA = np.linalg.inv(mat.astype(np.float64))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    return mat, final_det

# ----------------------------------------------------------------------
# Escape‑move: perturb a matrix a few times then re‑optimise
# ----------------------------------------------------------------------
def escape_and_optimize(mat: np.ndarray,
                       attempts: int = 5,
                       flips_per_attempt: int = 2,
                       rowcol_flips: int = 1) -> tuple[np.ndarray, float]:
    """Apply a handful of random entry flips (plus optional row/col flips)
    and re‑run steepest ascent; keep the best result."""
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

# ----------------------------------------------------------------------
# Exhaustive search for the best principal sub‑matrix of a small Hadamard
# ----------------------------------------------------------------------
def principal_submatrix_best(H: np.ndarray, target_n: int) -> np.ndarray | None:
    """Return the principal sub‑matrix of size `target_n` with the largest |det|."""
    size = H.shape[0]
    drop = size - target_n
    if drop < 0:
        raise ValueError("target_n larger than source matrix")
    best_val = -1.0
    best_sub = None
    indices = list(range(size))
    for drop_idxs in itertools.combinations(indices, drop):
        keep = [i for i in indices if i not in drop_idxs]
        sub = H[np.ix_(keep, keep)]
        sign, logdet = np.linalg.slogdet(sub.astype(np.float64))
        if sign == 0:
            continue
        val = np.exp(logdet)                     # |det|
        if val > best_val:
            best_val = val
            best_sub = sub.copy()
    return best_sub

# ----------------------------------------------------------------------
# Random sampling of sub‑matrices from a large Sylvester matrix
# ----------------------------------------------------------------------
def best_random_submatrix(source: np.ndarray,
                          n: int,
                          trials: int = 2000) -> np.ndarray | None:
    """Sample `trials` random n×n sub‑matrices from `source`,
    keep the one with the largest absolute determinant."""
    best_val = -1.0
    best_sub = None
    src_sz = source.shape[0]
    for _ in range(trials):
        rows = random.sample(range(src_sz), n)
        cols = random.sample(range(src_sz), n)
        sub = source[np.ix_(rows, cols)].astype(np.int8)
        sub = normalize_first_row_col(sub)
        sign, logdet = np.linalg.slogdet(sub.astype(np.float64))
        if sign == 0:
            continue
        val = np.exp(logdet)
        if val > best_val:
            best_val = val
            best_sub = sub.copy()
    return best_sub

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n: int = 29) -> np.ndarray:
    """Construct a ±1 matrix of order `n` (default 29) with a large |det|."""
    # ---------- Deterministic high‑quality seeds ----------
    # 1) Best principal sub‑matrix from a Sylvester Hadamard of order 32.
    best_principal = principal_submatrix_best(_FULL_HADAMARD_32, n)
    if best_principal is not None:
        best_principal = normalize_first_row_col(best_principal)

    # 2) Best random sub‑matrix from a larger Sylvester (order 128).
    best_random_128 = best_random_submatrix(_FULL_HADAMARD_128, n, trials=2500)

    # ---------- Assemble diverse pool of seeds ----------
    seeds = []

    # Legendre (Paley) matrix, if construction succeeded.
    try:
        seeds.append(normalize_first_row_col(legendre_matrix(n).copy()))
    except Exception:
        pass

    if best_principal is not None:
        seeds.append(best_principal)

    if best_random_128 is not None:
        seeds.append(best_random_128)

    seeds.append(normalize_first_row_col(sub_hadamard(n)))
    seeds.append(random_candidate(n))
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(np.int8))

    # ---------- Initial local optimisation of seeds ----------
    best_mat = None
    best_val = -1.0
    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat

    # ---------- Time‑limited multi‑restart search ----------
    start_time = time.time()
    time_budget = 470.0          # seconds (leaves a safety margin)

    # Probabilities for generating the next candidate.
    prob_random    = 0.18
    prob_sub       = 0.18
    prob_perturb   = 0.32
    prob_legendre  = 0.16
    prob_escape    = 0.16

    n2 = n * n
    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = random_candidate(n)
        elif r < prob_random + prob_sub:
            cand = normalize_first_row_col(sub_hadamard(n))
        elif r < prob_random + prob_sub + prob_perturb:
            # Perturb the current best.
            cand = best_mat.copy()
            fraction = random.uniform(0.04, 0.12)          # flip 4‑12 % of entries
            flips = max(1, int(fraction * n2))
            for _ in range(flips):
                i = random.randrange(n)
                j = random.randrange(n)
                cand[i, j] = -cand[i, j]
        elif r < prob_random + prob_sub + prob_perturb + prob_legendre:
            # Try Legendre again (in case it was not in the initial seed set).
            try:
                cand = normalize_first_row_col(legendre_matrix(n).copy())
            except Exception:
                cand = random_candidate(n)
        else:
            # Escape move based on incumbent best.
            cand = escape_and_optimize(best_mat.copy(),
                                       attempts=2,
                                       flips_per_attempt=3,
                                       rowcol_flips=1)[0]

        # Local optimisation.
        cand_opt, cand_val = steepest_ascent(cand)

        # Occasionally launch a deeper escape from the newly‑optimised candidate.
        if random.random() < 0.12:
            cand_opt, cand_val = escape_and_optimize(cand_opt,
                                                     attempts=2,
                                                     flips_per_attempt=3,
                                                     rowcol_flips=1)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand_opt.copy()
            # Keep the canonical sign pattern.
            best_mat = normalize_first_row_col(best_mat)

    # Final normalisation (canonical sign pattern) and return.
    best_mat = normalize_first_row_col(best_mat).astype(np.int8)
    return best_mat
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
