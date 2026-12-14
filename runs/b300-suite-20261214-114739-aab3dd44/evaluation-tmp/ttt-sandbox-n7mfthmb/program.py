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
        # factor[i,j] = new_det / cur_det if entry (i,j) flipped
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

def random_principal_submatrix_best(H, target_n, tries=2000):
    """Random search for a principal sub‑matrix of size `target_n` with large |det|."""
    size = H.shape[0]
    best_val = -1.0
    best_sub = None
    for _ in range(tries):
        idx = random.sample(range(size), target_n)
        sub = H[np.ix_(idx, idx)].astype(np.int8)
        sign, logdet = np.linalg.slogdet(sub.astype(np.float64))
        if sign == 0:
            continue
        val = np.exp(logdet)
        if val > best_val:
            best_val = val
            best_sub = sub.copy()
    return best_sub

def random_general_submatrix_best(H, target_n, tries=2000):
    """Random search for a (row, column) sub‑matrix of size `target_n` with large |det|."""
    size = H.shape[0]
    best_val = -1.0
    best_sub = None
    for _ in range(tries):
        rows = random.sample(range(size), target_n)
        cols = random.sample(range(size), target_n)
        sub = H[np.ix_(rows, cols)].astype(np.int8)
        sign, logdet = np.linalg.slogdet(sub.astype(np.float64))
        if sign == 0:
            continue
        val = np.exp(logdet)
        if val > best_val:
            best_val = val
            best_sub = sub.copy()
    return best_sub

def simulated_annealing(mat, steps=5000, initial_temp=1.0, final_temp=1e-4):
    """Simple SA using the exact determinant factor for a single entry flip."""
    n = mat.shape[0]
    A = mat.astype(np.float64)
    try:
        invA = np.linalg.inv(A)
        log_det = np.log(abs(np.linalg.det(A)))
    except np.linalg.LinAlgError:
        # Singular start – give up on SA for this matrix
        return mat, abs(np.linalg.det(A))
    best_mat = mat.copy()
    best_log_det = log_det

    for step in range(steps):
        T = initial_temp * ((final_temp / initial_temp) ** (step / steps))
        i = random.randrange(n)
        j = random.randrange(n)
        a_ij = mat[i, j]
        delta = -2.0 * a_ij
        inv_elem = invA[j, i]
        f = 1.0 + delta * inv_elem          # factor for determinant change
        if abs(f) < 1e-14:
            continue  # essentially zero factor – skip
        log_f = np.log(abs(f))

        accept = False
        if log_f >= 0:
            accept = True
        else:
            if random.random() < np.exp(log_f / max(T, 1e-12)):
                accept = True

        if accept:
            # Apply flip
            mat[i, j] = -a_ij
            # Update inverse using Sherman‑Morrison
            denom = f
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])
            log_det += log_f
            if log_det > best_log_det:
                best_log_det = log_det
                best_mat = mat.copy()
    return best_mat, np.exp(best_log_det)

def construct_hadamard_matrix(n=29):
    """Construct a ±1 matrix of order n (default 29) with a large absolute determinant."""
    # -------------------------------------------------------------
    # Deterministic high‑quality seed: best principal sub‑matrix of a Sylvester Hadamard of order 32.
    # -------------------------------------------------------------
    best_principal = principal_submatrix_best(_FULL_HADAMARD_32, n)
    if best_principal is not None:
        best_principal = normalize_first_row_col(best_principal)

    # -------------------------------------------------------------
    # Extra seeds from random principal / general sub‑matrices of the larger Sylvester (64).
    # -------------------------------------------------------------
    seed_principal_64 = random_principal_submatrix_best(_FULL_HADAMARD_64, n, tries=1500)
    if seed_principal_64 is not None:
        seed_principal_64 = normalize_first_row_col(seed_principal_64)

    seed_general_64 = random_general_submatrix_best(_FULL_HADAMARD_64, n, tries=1500)
    if seed_general_64 is not None:
        seed_general_64 = normalize_first_row_col(seed_general_64)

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
    if seed_principal_64 is not None:
        seeds.append(seed_principal_64)
    if seed_general_64 is not None:
        seeds.append(seed_general_64)

    best_mat = None
    best_val = -1.0

    # -------------------------------------------------------------
    # Hill‑climb each seed, optionally pre‑annealing.
    # -------------------------------------------------------------
    for seed in seeds:
        # a brief annealing walk can help escape shallow local minima
        annealed, _ = simulated_annealing(seed.copy(), steps=2000)
        mat, val = steepest_ascent(annealed)
        if val > best_val:
            best_val = val
            best_mat = mat

    # -------------------------------------------------------------
    # Time‑limited multi‑restart stochastic search.
    # -------------------------------------------------------------
    start_time = time.time()
    time_budget = 480.0   # seconds (leaves margin before the 500 s limit)

    # Probabilities for different candidate generation strategies
    prob_random = 0.15
    prob_sub = 0.15
    prob_perturb = 0.25
    prob_legendre = 0.10
    prob_escape = 0.20
    prob_anneal = 0.15

    n2 = n * n
    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = random_candidate(n)
        elif r < prob_random + prob_sub:
            cand = normalize_first_row_col(sub_hadamard(n))
        elif r < prob_random + prob_sub + prob_perturb:
            # perturb the current incumbent
            cand = best_mat.copy()
            fraction = random.uniform(0.03, 0.10)   # flip 3‑10 % of entries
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
        elif r < prob_random + prob_sub + prob_perturb + prob_legendre + prob_escape:
            cand = escape_and_optimize(best_mat.copy(),
                                       attempts=2,
                                       flips_per_attempt=3,
                                       rowcol_flips=1)[0]
        else:
            # SA‑based perturbation of incumbent
            cand, _ = simulated_annealing(best_mat.copy(), steps=1500)

        # Local optimisation via steepest ascent
        cand_opt, cand_val = steepest_ascent(cand)

        # Occasionally run a deeper escape to diversify search
        if random.random() < 0.10:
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
