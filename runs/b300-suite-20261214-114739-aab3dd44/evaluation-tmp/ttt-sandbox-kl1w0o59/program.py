# EVOLVE-BLOCK-START
"""Greedy/cofactor‑based local search for a ±1 matrix with a large determinant (n=29)."""

import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming for a large absolute determinant.
    For n=29 a greedy cofactor‑based local search is employed.
    Returns a NumPy array of dtype int with values -1 or +1.
    """
    # Simple fallback for sizes other than 29
    if n != 29:
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # -----------------------------------------------------------------
    # Helper: quadratic‑residue matrix (structured starting point)
    # -----------------------------------------------------------------
    def quadratic_residue_matrix(size):
        residues = {pow(i, 2, size) for i in range(1, size)}  # non‑zero squares mod size
        idx = np.arange(size)
        mat = np.empty((size, size), dtype=float)
        res_list = list(residues)
        for i in range(size):
            diff = (i - idx) % size
            mat[i, :] = np.where(np.isin(diff, res_list), 1.0, -1.0)
        return mat

    # -----------------------------------------------------------------
    # Helper: obtain a random invertible matrix (structured first, then random)
    # -----------------------------------------------------------------
    def get_initial_matrix():
        M = quadratic_residue_matrix(n)
        try:
            np.linalg.inv(M)
            return M
        except np.linalg.LinAlgError:
            for _ in range(20):
                M = np.random.choice([-1.0, 1.0], size=(n, n))
                try:
                    np.linalg.inv(M)
                    return M
                except np.linalg.LinAlgError:
                    continue
            # As a last resort return the quadratic‑residue matrix even if singular
            return M

    # -----------------------------------------------------------------
    # Search parameters
    # -----------------------------------------------------------------
    start_time = time.time()
    max_time = 495.0                      # seconds (a safety margin before 500 s)
    eps = 1e-12                           # tolerance for “no improvement”
    stagnation_limit = 500                # iterations without improvement before full restart

    # -----------------------------------------------------------------
    # Initialise the current matrix and bookkeeping variables
    # -----------------------------------------------------------------
    M = get_initial_matrix()
    sign, cur_logdet = np.linalg.slogdet(M)
    cur_logdet = cur_logdet if sign != 0 else -np.inf

    best_mat = M.copy()
    best_logdet = cur_logdet

    stagnation_steps = 0

    # -----------------------------------------------------------------
    # Main local‑search loop
    # -----------------------------------------------------------------
    while time.time() - start_time < max_time:
        # Compute the matrix inverse; if singular, restart from a fresh matrix
        try:
            invM = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            M = get_initial_matrix()
            sign, cur_logdet = np.linalg.slogdet(M)
            cur_logdet = cur_logdet if sign != 0 else -np.inf
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best_mat = M.copy()
            stagnation_steps = 0
            continue

        # For each entry (i,j) with value x, flipping it changes the determinant by
        # factor |1 - 2*x*invM[j,i]|.  Compute this improvement factor for all entries.
        factor = np.abs(1.0 - 2.0 * M * invM.T)          # shape (n, n)

        max_factor = factor.max()
        if max_factor <= 1.0 + eps:
            # No single‑flip improvement available → apply a small random "kick"
            stagnation_steps += 1
            if stagnation_steps > stagnation_limit:
                # Too many non‑improving steps – restart completely
                M = get_initial_matrix()
                sign, cur_logdet = np.linalg.slogdet(M)
                cur_logdet = cur_logdet if sign != 0 else -np.inf
                if cur_logdet > best_logdet:
                    best_logdet = cur_logdet
                    best_mat = M.copy()
                stagnation_steps = 0
                continue

            # Perform 1‑3 random flips to escape the plateau
            for _ in range(random.randint(1, 3)):
                i = random.randrange(n)
                j = random.randrange(n)
                M[i, j] = -M[i, j]

            sign, cur_logdet = np.linalg.slogdet(M)
            cur_logdet = cur_logdet if sign != 0 else -np.inf
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best_mat = M.copy()
            continue

        # Reset stagnation counter because we found an improving move
        stagnation_steps = 0

        # Apply the best improving flip
        i, j = np.unravel_index(np.argmax(factor), factor.shape)
        M[i, j] = -M[i, j]

        # Update current log‑determinant and record the best matrix if applicable
        sign, cur_logdet = np.linalg.slogdet(M)
        cur_logdet = cur_logdet if sign != 0 else -np.inf
        if cur_logdet > best_logdet:
            best_logdet = cur_logdet
            best_mat = M.copy()

    # Return the best integer ±1 matrix found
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
