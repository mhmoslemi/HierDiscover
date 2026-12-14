# EVOLVE-BLOCK-START
"""Optimised construction of a ±1 matrix of order n=29.
The algorithm starts from a quadratic‑residue seed, performs a greedy
cofactor‑based local optimisation, and then repeatedly applies
time‑limited random restarts with additional greedy refinement.
"""

import numpy as np
import random
import time

def det_bareiss(A):
    """Exact integer determinant via the Bareiss (fraction‑free) algorithm."""
    M = [list(map(int, row)) for row in A]   # deep copy as list of int lists
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure a non‑zero pivot by swapping rows if necessary
        if M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    break
            else:
                return 0
        piv = M[k][k]
        prev_piv = M[k - 1][k - 1] if k > 0 else 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_piv
        # Zero out the column below the pivot to keep numbers small
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

def quadratic_residue_start(size):
    """Quadratic‑residue construction for a prime size (gives a structured ±1 matrix)."""
    residues = {(i * i) % size for i in range(size)}
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def greedy_optimize(mat, rng, max_steps=3000):
    """Greedy hill‑climbing using the cofactor matrix.
    Repeatedly flips the entry whose sign change yields the largest increase in |det|.
    """
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        # Rescue near‑singular cases with a random flip
        if abs(det) < 1e-12:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue
        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue

        # Cofactor matrix: C[i,j] = ∂det/∂a_ij = (adj A)_{ji}
        cofactor = (invA * det).T

        # Determinant change if (i,j) is flipped: Δ = -2 * a_ij * C_ij
        delta = -2 * mat * cofactor
        new_abs = np.abs(det + delta)

        cur_abs = abs(det)
        max_idx = np.argmax(new_abs)
        max_val = new_abs.flat[max_idx]

        if max_val > cur_abs * (1.0 + 1e-12):
            i, j = divmod(max_idx, n)
            mat[i, j] *= -1
        else:
            break
    return mat

def construct_hadamard_matrix(n=29):
    """Heuristic construction of an n×n ±1 matrix with a large absolute determinant."""
    rng = random.Random()
    start_time = time.time()
    time_limit = 470.0   # leave a safety margin for the wrapper

    # Phase 1 – structured start followed by deep greedy optimisation
    current = quadratic_residue_start(n)
    current = greedy_optimize(current, rng, max_steps=5000)

    best_mat = current.copy()
    best_det = abs(det_bareiss(best_mat.tolist()))

    # Phase 2 – time‑limited multi‑restart search
    while time.time() - start_time < time_limit - 2.0:
        # Occasionally explore from a fresh random matrix
        if rng.random() < 0.18:
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            mat = best_mat.copy()

        # Apply a modest random perturbation (1‑5 sign flips)
        for _ in range(rng.randint(1, 5)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1

        # Greedy refinement of the perturbed matrix
        mat = greedy_optimize(mat, rng, max_steps=4000)

        # Exact evaluation of the determinant
        det_val = abs(det_bareiss(mat.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = mat.copy()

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
