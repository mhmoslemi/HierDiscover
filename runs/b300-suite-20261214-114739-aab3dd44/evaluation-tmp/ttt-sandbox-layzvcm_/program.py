# EVOLVE-BLOCK-START
import numpy as np
import random
import itertools
import time

# ----------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------
def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit`
    (the next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester matrices for quick sub‑matrix extraction.
_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

def legendre_matrix(p):
    """Paley (Legendre) matrix of prime order p (p ≡ 1 (mod 4)).
    Diagonal entries are –1."""
    qr = {(i * i) % p for i in range(1, p)}  # quadratic residues, excluding 0
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            M[i, j] = 1 if diff in qr else -1
    return M

def normalize_first_row_col(mat):
    """Flip whole rows / columns so that the first row and column are all +1."""
    n = mat.shape[0]
    # First row
    for j in range(n):
        if mat[0, j] == -1:
            mat[:, j] = -mat[:, j]
    # First column
    for i in range(n):
        if mat[i, 0] == -1:
            mat[i, :] = -mat[i, :]
    return mat

def random_candidate(n):
    """Random ±1 matrix with the first row & column forced to +1."""
    mat = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
    return normalize_first_row_col(mat)

def sub_hadamard(m):
    """Random m×m sub‑matrix taken from a pre‑computed Sylvester Hadamard."""
    source = _FULL_HADAMARD_64 if m > 32 else _FULL_HADAMARD_32
    rows = random.sample(range(source.shape[0]), m)
    cols = random.sample(range(source.shape[0]), m)
    return source[np.ix_(rows, cols)].astype(np.int8)

def principal_submatrix_best(H, target_n):
    """Return the principal sub‑matrix of size `target_n` from H having the largest |det|."""
    size = H.shape[0]
    drop = size - target_n
    if drop < 0:
        raise ValueError("target_n larger than source matrix")
    best_logdet = -np.inf
    best_sub = None
    indices = list(range(size))
    for drop_idxs in itertools.combinations(indices, drop):
        keep = [i for i in indices if i not in drop_idxs]
        sub = H[np.ix_(keep, keep)].astype(np.int8)
        sign, logdet = np.linalg.slogdet(sub.astype(np.float64))
        if sign == 0:
            continue
        if logdet > best_logdet:
            best_logdet = logdet
            best_sub = sub.copy()
    return best_sub

# ----------------------------------------------------------------------
# Local optimisation (greedy hill‑climbing)
# ----------------------------------------------------------------------
def steepest_ascent(mat):
    """Greedy hill‑climbing by repeatedly flipping the entry that yields the biggest |det| gain."""
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(A)

    max_iters = n * n * 200
    tol = 1e-12

    for _ in range(max_iters):
        # Determinant change factor for each possible flip.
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
        A[i, j] = -a_ij
        delta = -2.0 * a_ij
        denom = f
        if abs(denom) < 1e-14:
            # Re‑compute inverse from scratch if the Sherman‑Morrison update would be unstable.
            invA = np.linalg.inv(A)
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    return mat, final_det

# ----------------------------------------------------------------------
# Stochastic refinement (simulated annealing)
# ----------------------------------------------------------------------
def simulated_annealing(start_mat, time_budget):
    """Stochastic search that flips single entries guided by a temperature schedule."""
    start = time.time()
    n = start_mat.shape[0]
    mat = start_mat.copy()
    A = mat.astype(np.float64)

    invA = np.linalg.inv(A)
    cur_logdet = np.log(abs(np.linalg.det(A)))

    init_temp = 0.5            # temperature in the log‑det domain
    recompute_interval = 2000
    steps_since_recomp = 0

    while True:
        elapsed = time.time() - start
        if elapsed >= time_budget:
            break
        # Linear cooling.
        progress = elapsed / time_budget
        temp = max(1e-6, init_temp * (1.0 - progress))

        i = random.randrange(n)
        j = random.randrange(n)
        a = mat[i, j]
        delta = -2.0 * a
        f = 1.0 + delta * invA[j, i]          # determinant change factor
        if abs(f) < 1e-12:
            # Practically annihilates the determinant – skip.
            continue
        new_logdet = cur_logdet + np.log(abs(f))

        # Acceptance test.
        accept = False
        if new_logdet > cur_logdet:
            accept = True
        else:
            prob = np.exp((new_logdet - cur_logdet) / temp)
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip.
            mat[i, j] = -a
            A[i, j] = -a
            denom = f
            if abs(denom) < 1e-12:
                invA = np.linalg.inv(A)
            else:
                invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])
            cur_logdet = new_logdet
            steps_since_recomp += 1
            if steps_since_recomp >= recompute_interval:
                invA = np.linalg.inv(A)
                steps_since_recomp = 0

    return mat

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Construct a ±1 matrix of order n (default 29) with a large absolute determinant."""
    start_time = time.time()

    # -------------------- Seed generation --------------------
    seeds = []

    # Paley (Legendre) construction – works for prime n ≡ 1 (mod 4).
    try:
        seeds.append(normalize_first_row_col(legendre_matrix(n).copy()))
    except Exception:
        pass

    # Best principal sub‑matrix from a Sylvester Hadamard of order 32.
    best_principal = principal_submatrix_best(_FULL_HADAMARD_32, n)
    if best_principal is not None:
        seeds.append(normalize_first_row_col(best_principal))

    # Random sub‑matrix taken from a larger Sylvester Hadamard.
    seeds.append(normalize_first_row_col(sub_hadamard(n)))

    # Random candidate with first row/col normalised.
    seeds.append(random_candidate(n))

    # Completely random matrix (normalisation performed later if needed).
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(np.int8))

    # -------------------- Greedy optimisation of each seed --------------------
    best_mat = None
    best_val = -1.0
    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat

    # -------------------- Simulated annealing refinement --------------------
    total_budget = 470.0          # seconds (comfortably below the 500 s limit)
    elapsed = time.time() - start_time
    remaining = total_budget - elapsed - 5.0   # keep a small safety margin
    if remaining > 0 and best_mat is not None:
        best_mat = simulated_annealing(best_mat, remaining)
        # One final deterministic hill‑climb to settle on a local optimum.
        best_mat, best_val = steepest_ascent(best_mat)

    # -------------------- Final normalisation --------------------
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
