# EVOLVE-BLOCK-START
import numpy as np
import random
import itertools
import time

def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit` (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester Hadamard matrices for quick sub‑matrix extraction.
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
        return mat, abs(cur_det)

    max_iters = n * n * 100
    tol = 1e-12

    for _ in range(max_iters):
        factor = 1.0 - 2.0 * mat * invA.T          # (n, n)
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

def principal_submatrix_best(H, target_n):
    """Return the principal sub‑matrix of size `target_n` from H with the largest |det|."""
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
        val = np.exp(logdet)
        if val > best_val:
            best_val = val
            best_sub = sub.copy()
    return best_sub

def greedy_submatrix(H, target_n):
    """Return a submatrix of H of size target_n obtained by greedy removal of rows/cols
    based on maximizing the absolute value of the remaining determinant."""
    idx = list(range(H.shape[0]))
    M = H.astype(np.float64)
    while len(idx) > target_n:
        try:
            invM = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            # If singular, remove a random row/col as a fallback.
            i = random.randrange(len(idx))
            del idx[i]
            M = np.delete(np.delete(M, i, axis=0), i, axis=1)
            continue
        diag_abs = np.abs(np.diag(invM))
        i = int(np.argmax(diag_abs))
        del idx[i]
        M = np.delete(np.delete(M, i, axis=0), i, axis=1)
    sub = H[np.ix_(idx, idx)]
    return sub

def construct_hadamard_matrix(n=29):
    """Construct a ±1 matrix of order n (default 29) with a large absolute determinant."""
    # -------------------------------------------------------------
    # Deterministic high‑quality seed: best principal sub‑matrix of a Sylvester Hadamard of order 32.
    # -------------------------------------------------------------
    best_principal = principal_submatrix_best(_FULL_HADAMARD_32, n)
    if best_principal is not None:
        best_principal = normalize_first_row_col(best_principal)

    # -------------------------------------------------------------
    # Greedy sub‑matrix from a larger Sylvester Hadamard (order 64).
    # -------------------------------------------------------------
    best_greedy = greedy_submatrix(_FULL_HADAMARD_64, n)
    best_greedy = normalize_first_row_col(best_greedy)

    # -------------------------------------------------------------
    # Assemble a diverse pool of initial seeds.
    # -------------------------------------------------------------
    seeds = []

    try:
        seeds.append(normalize_first_row_col(legendre_matrix(n).copy()))
    except Exception:
        pass

    seeds.append(normalize_first_row_col(sub_hadamard(n)))
    seeds.append(random_candidate(n))
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(np.int8))
    if best_principal is not None:
        seeds.append(best_principal)
    seeds.append(best_greedy)

    best_mat = None
    best_val = -1.0

    # -------------------------------------------------------------
    # Hill‑climb each seed.
    # -------------------------------------------------------------
    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat

    # -------------------------------------------------------------
    # Time‑limited multi‑restart search.
    # -------------------------------------------------------------
    start_time = time.time()
    time_budget = 480.0   # seconds (leaves margin before the 500 s limit)

    prob_random = 0.15
    prob_sub = 0.15
    prob_greedy = 0.10
    prob_perturb = 0.30
    prob_legendre = 0.10
    prob_escape = 0.20

    n2 = n * n
    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = random_candidate(n)
        elif r < prob_random + prob_sub:
            cand = normalize_first_row_col(sub_hadamard(n))
        elif r < prob_random + prob_sub + prob_greedy:
            cand = normalize_first_row_col(greedy_submatrix(_FULL_HADAMARD_64, n))
        elif r < prob_random + prob_sub + prob_greedy + prob_perturb:
            cand = best_mat.copy()
            fraction = random.uniform(0.03, 0.10)   # flip 3‑10 % of entries
            flips = max(1, int(fraction * n2))
            for _ in range(flips):
                idx = random.randrange(n2)
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        elif r < prob_random + prob_sub + prob_greedy + prob_perturb + prob_legendre:
            try:
                cand = normalize_first_row_col(legendre_matrix(n).copy())
            except Exception:
                cand = random_candidate(n)
        else:
            # Escape move based on the incumbent best.
            cand = escape_and_optimize(best_mat.copy(),
                                       attempts=2,
                                       flips_per_attempt=3,
                                       rowcol_flips=1)[0]

        # Local optimisation.
        cand_opt, cand_val = steepest_ascent(cand)

        # Occasionally run a deeper escape.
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
