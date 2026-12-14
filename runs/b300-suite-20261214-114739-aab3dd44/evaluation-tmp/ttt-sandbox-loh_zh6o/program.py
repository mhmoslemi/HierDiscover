# EVOLVE-BLOCK-START
"""Improved greedy optimization for ±1 matrix of order 29 with large determinant."""

import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """Construct an n×n matrix with entries ±1 aiming for a large |det|.

    For n=29 we start from a quadratic‑residue matrix and then perform
    greedy hill‑climbing based on exact cofactor updates.
    Random restarts are used within the allowed time budget.
    Returns a NumPy array of dtype int with values -1 or +1.
    """
    # ---- Helper: quadratic‑residue seed matrix ----
    def quadratic_residue_matrix(size):
        # Legendre‑symbol based construction (diagonal = -1)
        residues = {pow(i, 2, size) for i in range(1, size)}
        mat = np.empty((size, size), dtype=float)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1.0 if diff in residues else -1.0
        return mat

    # ---- Greedy improvement using cofactor information ----
    def greedy_optimize(mat):
        # mat is a float array with entries ±1
        while True:
            try:
                inv = np.linalg.inv(mat)
            except np.linalg.LinAlgError:
                break  # singular – cannot improve further

            # Factor = |1 - 2 * a_ij * (adj(M))_{ij} / det|
            # Using inv.T because adj(M) = det * inv.T
            factor = np.abs(1.0 - 2.0 * mat * inv.T)

            i, j = np.unravel_index(np.argmax(factor), factor.shape)
            max_factor = factor[i, j]

            # Accept the flip only if it strictly increases |det|
            if max_factor > 1.0 + 1e-12:
                mat[i, j] = -mat[i, j]
                continue
            else:
                break
        return mat

    # ---- Main search with a time budget ----
    best_mat = None
    best_log = -np.inf
    start_time = time.time()
    time_budget = 470.0   # seconds, leaving a safety margin

    # Deterministic start from the quadratic‑residue matrix
    init = quadratic_residue_matrix(n)
    opt = greedy_optimize(init.copy())
    det_val = np.linalg.det(opt)
    if det_val != 0.0:
        best_log = np.log(abs(det_val))
        best_mat = opt.copy()

    # Random‑restart loop
    while time.time() - start_time < time_budget:
        # Random ±1 matrix as starting point
        mat = np.random.choice([-1.0, 1.0], size=(n, n))
        # Quick check: ignore clearly singular starts
        if abs(np.linalg.det(mat)) < 1e-12:
            continue
        opt = greedy_optimize(mat)
        det_val = np.linalg.det(opt)
        if det_val == 0.0:
            continue
        log_abs = np.log(abs(det_val))
        if log_abs > best_log:
            best_log = log_abs
            best_mat = opt.copy()

    # Fallback (should never be needed)
    if best_mat is None:
        best_mat = np.random.choice([-1, 1], size=(n, n))

    # Return integer matrix with entries -1 or +1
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
