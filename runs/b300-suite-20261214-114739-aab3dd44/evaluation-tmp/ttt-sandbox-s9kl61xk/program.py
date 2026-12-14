# EVOLVE-BLOCK-START
import numpy as np
import random
import itertools
import time

# ----------------------------------------------------------------------
# Utility functions for Hadamard-like constructions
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

# Pre‑computed Sylvester Hadamard matrices (used for sub‑matrix extraction)
_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

def legendre_matrix(p):
    """Paley (Legendre) matrix of size p (prime, p ≡ 1 (mod 4)). Diagonal = –1."""
    qr = {(i * i) % p for i in range(1, p)}
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            M[i, j] = 1 if diff in qr else -1
    return M

def sub_hadamard(m):
    """Random m×m sub‑matrix taken from a pre‑computed Sylvester Hadamard."""
    source = _FULL_HADAMARD_64 if m > 32 else _FULL_HADAMARD_32
    rows = random.sample(range(source.shape[0]), m)
    cols = random.sample(range(source.shape[0]), m)
    return source[np.ix_(rows, cols)].astype(np.int8)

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
    """Flip a whole row or a whole column (does not change |det|)."""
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
# Local optimisation (steepest ascent)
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
        # Singular start – just evaluate the current determinant
        cur_det = float(np.linalg.det(A))
        return mat, abs(cur_det)

    max_iters = n * n * 100
    tol = 1e-12

    for _ in range(max_iters):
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

        # Update the inverse via Sherman‑Morrison.
        delta = -2.0 * a_ij
        denom = 1.0 + delta * invA[j, i]          # = factor[i, j]
        if abs(denom) < 1e-14:
            # Fallback to full inversion if the Sherman‑Morrison update would be unstable.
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

# ----------------------------------------------------------------------
# Principal sub‑matrix extraction from a larger Hadamard matrix
# ----------------------------------------------------------------------
def principal_submatrix_best(H, target_n):
    """Return the principal sub‑matrix of size `target_n` from H with the largest |det|."""
    size = H.shape[0]
    drop = size - target_n
    if drop < 0:
        raise ValueError("target_n larger than source matrix")
    best_logdet = -np.inf
    best_sub = None
    indices = list(range(size))
    for drop_idxs in itertools.combinations(indices, drop):
        keep = [i for i in indices if i not in drop_idxs]
        sub = H[np.ix_(keep, keep)]
        sign, logdet = np.linalg.slogdet(sub.astype(np.float64))
        if sign == 0:
            continue
        if logdet > best_logdet:
            best_logdet = logdet
            best_sub = sub.copy()
    return best_sub

def best_random_submatrix(source, target_n, trials=2000):
    """Sample many random sub‑matrices and keep the one with the largest |det| (via log‑det)."""
    best_logdet = -np.inf
    best_sub = None
    size = source.shape[0]
    for _ in range(trials):
        rows = random.sample(range(size), target_n)
        cols = random.sample(range(size), target_n)
        sub = source[np.ix_(rows, cols)].astype(np.int8)
        sign, logdet = np.linalg.slogdet(sub.astype(np.float64))
        if sign == 0:
            continue
        if logdet > best_logdet:
            best_logdet = logdet
            best_sub = sub.copy()
    return best_sub

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Construct a ±1 matrix of order n (default 29) with a large absolute determinant."""
    # ----- Deterministic high‑quality seed: best principal sub‑matrix of a Sylvester Hadamard of order 32 -----
    best_principal = principal_submatrix_best(_FULL_HADAMARD_32, n)
    if best_principal is not None:
        best_principal = normalize_first_row_col(best_principal)

    # ----- Heuristic seed: best random sub‑matrix from the larger Sylvester (order 64) -----
    best_random_64 = best_random_submatrix(_FULL_HADAMARD_64, n, trials=3000)
    if best_random_64 is not None:
        best_random_64 = normalize_first_row_col(best_random_64)

    # ----- Assemble a diverse pool of initial seeds -----
    seeds = []

    # 1. Paley (Legendre) construction, if it works for the given order
    try:
        seeds.append(normalize_first_row_col(legendre_matrix(n).copy()))
    except Exception:
        pass

    # 2. Random sub‑matrix from a Sylvester Hadamard
    seeds.append(normalize_first_row_col(sub_hadamard(n)))

    # 3. Fully random candidate (first row/col fixed to +1)
    seeds.append(random_candidate(n))

    # 4. Purely random ±1 matrix (no normalisation – hill‑climber will handle it)
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(np.int8))

    # 5. Best principal sub‑matrix from the 32‑order Sylvester
    if best_principal is not None:
        seeds.append(best_principal)

    # 6. Heuristic best random sub‑matrix from the 64‑order Sylvester
    if best_random_64 is not None:
        seeds.append(best_random_64)

    best_mat = None
    best_val = -1.0

    # ----- Hill‑climb each seed -----
    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat

    # ----- Time‑limited multi‑restart stochastic search -----
    start_time = time.time()
    time_budget = 490.0   # seconds (leaves safe margin before the 500 s limit)

    # Probabilities for the candidate generation scheme
    prob_random   = 0.15
    prob_sub      = 0.15
    prob_perturb  = 0.30
    prob_legendre = 0.10
    prob_escape   = 0.30

    n2 = n * n

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = random_candidate(n)
        elif r < prob_random + prob_sub:
            cand = normalize_first_row_col(sub_hadamard(n))
        elif r < prob_random + prob_sub + prob_perturb:
            # Perturb the current incumbent by flipping a modest fraction of entries
            cand = best_mat.copy()
            fraction = random.uniform(0.05, 0.15)   # flip 5‑15 % of entries
            flips = max(1, int(fraction * n2))
            for _ in range(flips):
                idx = random.randrange(n2)
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
            cand = random_row_col_flips(cand, flips=1)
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

        # Local optimisation of the candidate.
        cand_opt, cand_val = steepest_ascent(cand)

        # Occasionally perform a deeper escape on the locally optimised matrix.
        if random.random() < 0.12:
            cand_opt, cand_val = escape_and_optimize(cand_opt,
                                                     attempts=2,
                                                     flips_per_attempt=3,
                                                     rowcol_flips=1)

        # Keep the best matrix seen so far.
        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand_opt.copy()

    # Final local optimisation (in case the timer cut off in the middle of a run)
    best_mat, best_val = steepest_ascent(best_mat)

    # Final canonical sign pattern (first row & column = +1)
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
