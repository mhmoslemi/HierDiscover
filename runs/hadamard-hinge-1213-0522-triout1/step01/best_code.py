# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def _quadratic_residue_start(size: int) -> np.ndarray:
    """
    Build a circulant ±1 matrix using the set of non‑zero quadratic residues
    modulo ``size``. The diagonal is forced to +1.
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

def _circulant_seed(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate a random circulant ±1 matrix. The first element is fixed to +1
    to break the global sign symmetry.
    """
    row = rng.choice([-1, 1], size=size)
    row[0] = 1
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        mat[i] = np.roll(row, i)
    return mat

def _bareiss_det(mat):
    """
    Exact integer determinant using the Bareiss (fraction‑free Gaussian) elimination.
    ``mat`` may be a NumPy array or a list‑of‑lists; entries are treated as Python ints.
    """
    A = [list(map(int, row)) for row in mat]
    n = len(A)
    if n == 0:
        return 1
    denom = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            # find a non‑zero pivot and swap rows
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
    Greedy hill‑climbing based on the cofactor matrix.
    Returns a tuple (matrix, det_float) where matrix is of type int with entries ±1.
    """
    A = A_int.astype(float)
    det = np.linalg.det(A)

    # Bail out early if the matrix is singular or numerically unstable.
    if not np.isfinite(det) or abs(det) < 1e-12:
        return A_int, det

    n = A.shape[0]
    while True:
        sign = np.sign(det)
        if sign == 0:
            break
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            break
        Cof = (det * inv).T                     # cofactor matrix
        delta = -2.0 * A * Cof                  # Δdet for flipping each entry
        improve = delta * sign > 0              # flips that increase |det|
        if not np.any(improve):
            break
        # choose the flip with maximal improvement
        imp_vals = delta * sign
        imp_vals[~improve] = -np.inf
        idx = np.argmax(imp_vals)
        i, j = divmod(idx, n)
        A[i, j] = -A[i, j]                     # perform the flip
        det = np.linalg.det(A)                  # recompute determinant

    # Round back to exact ±1 integers
    return np.rint(A).astype(int), det

def _greedy_optimize_with_shakes(A_int, rng, n, num_shakes=3, max_flip=5):
    """
    Perform greedy optimisation, then apply a few random shakes (small
    random flips) followed by another greedy pass. Returns the best matrix
    encountered and its floating‑point determinant.
    """
    best_mat, best_det = _greedy_optimize(A_int)
    best_abs = abs(best_det)

    for _ in range(num_shakes):
        A_shake = best_mat.copy()
        for _ in range(rng.randint(1, max_flip)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            A_shake[i, j] = -A_shake[i, j]
        A_opt, det_opt = _greedy_optimize(A_shake)
        if abs(det_opt) > best_abs:
            best_mat, best_det = A_opt, det_opt
            best_abs = abs(det_opt)

    return best_mat, best_det

def construct_hadamard_matrix(n: int = 29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    Optimised for n=29 (prime ≡ 1 (mod 4)), but works for other sizes as well.
    """
    if n != 29:
        # For other dimensions simply return a random ±1 matrix.
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # Random generators
    py_rng = random.Random()
    np_rng = np.random.default_rng()

    # Structured seeds
    base_qr = _quadratic_residue_start(n)

    best_abs = -1
    best_mat = None

    start_time = time.time()
    TIME_LIMIT = 470.0      # seconds – leaves head‑room for the wrapper

    while time.time() - start_time < TIME_LIMIT:
        # ------------------------------------------------------------
        # Choose a starting matrix.
        # ------------------------------------------------------------
        r = py_rng.random()
        if best_mat is None:
            # Early phase – use the QR seed or a completely random matrix.
            if r < 0.6:
                A0 = base_qr.copy()
            else:
                A0 = np_rng.choice([-1, 1], size=(n, n)).astype(int)
        else:
            # After a promising candidate is found we diversify the sources.
            if r < 0.2:
                # Fresh random matrix.
                A0 = np_rng.choice([-1, 1], size=(n, n)).astype(int)
            elif r < 0.4:
                # Random circulant seed.
                A0 = _circulant_seed(n, np_rng)
            elif r < 0.7:
                # Lightly perturbed quadratic‑residue seed.
                A0 = base_qr.copy()
                for _ in range(py_rng.randint(0, 12)):
                    i = py_rng.randrange(n)
                    j = py_rng.randrange(n)
                    A0[i, j] = -A0[i, j]
            else:
                # Mutation of the current best matrix.
                A0 = best_mat.copy()
                flips = py_rng.randint(1, 20)
                for _ in range(flips):
                    i = py_rng.randrange(n)
                    j = py_rng.randrange(n)
                    A0[i, j] = -A0[i, j]

        # Ensure the start matrix is not singular (greedy would bail out otherwise).
        det0 = np.linalg.det(A0.astype(float))
        if not np.isfinite(det0) or abs(det0) < 1e-6:
            continue

        # ------------------------------------------------------------
        # Local optimisation (greedy + a few shaking steps).
        # ------------------------------------------------------------
        A_opt, det_float = _greedy_optimize_with_shakes(A0, py_rng, n)

        # Quick floating‑point filter – skip if we cannot beat the current best.
        if abs(det_float) <= best_abs:
            continue

        # ------------------------------------------------------------
        # Exact integer determinant for a reliable comparison.
        # ------------------------------------------------------------
        det_int = _bareiss_det(A_opt.tolist())
        abs_det_int = abs(det_int)

        if abs_det_int > best_abs:
            best_abs = abs_det_int
            best_mat = A_opt.copy()

    # --------------------------------------------------------------------
    # Fallback: should never happen, but be safe.
    # --------------------------------------------------------------------
    if best_mat is None:
        best_mat = base_qr.copy()

    # Final refinement: one more greedy pass on the best candidate.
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
