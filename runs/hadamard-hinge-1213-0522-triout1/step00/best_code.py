# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def _quadratic_residue_start(size: int) -> np.ndarray:
    """
    Build a circulant ±1 matrix using the set of non‑zero quadratic residues
    modulo ``size``.  The diagonal is forced to +1.
    """
    residues = {(i * i) % size for i in range(1, size)}
    residues.discard(0)                     # we prefer a +1 diagonal
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
    return mat


def _bareiss_det(mat):
    """
    Exact integer determinant using the Bareiss (fraction‑free Gaussian)
    elimination.  ``mat`` may be a NumPy array or a list‑of‑lists.
    """
    # Deep copy as list‑of‑lists of Python ints
    A = [list(row) for row in mat]
    n = len(A)
    if n == 0:
        return 1
    denom = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            # Find a non‑zero pivot and swap rows
            pivot = None
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    pivot = i
                    break
            if pivot is None:
                return 0
            A[k], A[pivot] = A[pivot], A[k]
        piv = A[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * piv - A[i][k] * A[k][j]) // denom
        denom = piv
    return A[-1][-1]


def _greedy_optimize(A_int):
    """
    Greedy hill‑climbing: repeatedly flip the entry that yields the largest
    increase in absolute determinant, using the exact cofactor update
    (Δdet = –2·a·C_ij).  The matrix is kept as floating point during the
    search for speed, and rounded back to integers at the end.
    """
    A = A_int.astype(float)
    det = np.linalg.det(A)
    if not np.isfinite(det) or abs(det) < 1e-12:
        return A_int, det

    n = A.shape[0]
    while True:
        sign = np.sign(det)
        if sign == 0:
            break

        inv = np.linalg.inv(A)               # O(n³) but tiny for n=29
        Cof = (det * inv).T                  # cofactor matrix C_ij
        delta = -2.0 * A * Cof                # change in determinant per flip

        improve = delta * sign > 0            # flips that increase |det|
        if not np.any(improve):
            break

        # pick the best improvement
        imp_vals = delta * sign
        imp_vals[~improve] = -np.inf
        idx = np.argmax(imp_vals)
        i, j = divmod(idx, n)

        # apply the flip
        A[i, j] = -A[i, j]

        # recompute determinant for the next iteration
        det = np.linalg.det(A)

    # Round any floating‑point artefacts back to exactly –1 / +1
    return np.rint(A).astype(int), det


def construct_hadamard_matrix(n: int = 29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    For n=29 a structured quadratic‑residue seed is combined with a fast
    greedy co‑factor optimiser and many short random restarts.
    """
    if n != 29:
        # For other sizes just return a random matrix.
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    base = _quadratic_residue_start(n)

    best_abs = -1
    best_mat = None

    start_time = time.time()
    TIME_LIMIT = 460            # seconds – leaves head‑room for the wrapper
    rng = random.Random()

    while time.time() - start_time < TIME_LIMIT:
        # --------------------------------------------------------------
        # Choose a starting matrix: 30 % of the time a completely random
        # matrix, otherwise a lightly perturbed version of the QR seed.
        # --------------------------------------------------------------
        if rng.random() < 0.3:
            A0 = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            A0 = base.copy()
            for _ in range(rng.randint(0, 15)):
                i = rng.randrange(n)
                j = rng.randrange(n)
                A0[i, j] = -A0[i, j]

        # Greedy local optimisation
        A_opt, det_float = _greedy_optimize(A0)

        # Quick floating‑point cut‑off
        if abs(det_float) <= best_abs:
            continue

        # Exact integer determinant for a reliable comparison
        det_int = _bareiss_det(A_opt.tolist())
        abs_det_int = abs(det_int)

        if abs_det_int > best_abs:
            best_abs = abs_det_int
            best_mat = A_opt.copy()

    # Fallback – should never happen, but be safe.
    if best_mat is None:
        best_mat = base

    # One final greedy pass on the best candidate (may give a tiny boost)
    refined, _ = _greedy_optimize(best_mat.copy())
    refined_det = _bareiss_det(refined.tolist())
    if abs(refined_det) > best_abs:
        best_mat = refined

    return best_mat.astype(int)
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
