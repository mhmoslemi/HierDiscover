# EVOLVE-BLOCK-START
"""Optimise ±1 matrix of order n=29 for maximal determinant.

Implements an iterated local search combining a structured quadratic‑residue
initialisation, greedy single‑flip improvement using cofactor information, and
random perturbations with aggressive restarts.  The search runs for the full
available time budget (≈ 490 s) and stores the best integer‑determinant matrix
found.
"""

import numpy as np
import random
import time
import math

def det_bareiss(A):
    """Exact integer determinant via the Bareiss fraction‑free algorithm."""
    # Convert to mutable list of lists of ints
    M = [list(row) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure a non‑zero pivot; if zero, swap with a lower row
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
                # Exact integer arithmetic
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_piv
        # Zero column entries beneath pivot – keep numbers small
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

def quadratic_residue_start(size):
    """Construct a ±1 matrix whose (i‑j) pattern follows quadratic residues."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def greedy_optimize(mat, rng, max_steps=2000):
    """Perform a greedy hill‑climb: flip the entry with maximal increase in |det|.

    Uses the cofactor matrix derived from the matrix inverse to evaluate the
    exact change in determinant caused by a sign flip.
    """
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        # Quick singularity test – fallback to random flip if needed
        det = np.linalg.det(A)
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
        # Cofactor matrix C where C[i, j] = det * (A^{-1})[j, i]
        cofactor = (invA * det).T
        # Effect of flipping entry (i, j): new_det = det - 2 * a_ij * C_ij
        delta = -2.0 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)
        # If no improvement is possible, terminate the greedy phase
        if np.all(new_det_abs <= cur_abs * (1.0 + 1e-12)):
            break
        # Choose the flip giving the greatest absolute determinant
        idx = np.argmax(new_det_abs)
        i, j = divmod(idx, n)
        mat[i, j] *= -1
    return mat

def construct_hadamard_matrix(n=29):
    """Return an n×n matrix with entries ±1 that (heuristically) maximises |det|."""
    rng = random.Random()
    # 1️⃣ Structured start using quadratic residues
    current = quadratic_residue_start(n)

    # 2️⃣ Greedy refinement of the structured start
    current = greedy_optimize(current, rng, max_steps=5000)

    best_mat = current.copy()
    best_det = abs(det_bareiss(best_mat.tolist()))

    # 3️⃣ Iterated local search with random perturbations
    # Allocate almost the whole time budget (≈ 490 s) for the search.
    time_limit = 490.0
    deadline = time.time() + time_limit

    # Working matrix may temporarily be worse than the best found.
    working_mat = best_mat.copy()
    working_det = best_det

    while time.time() < deadline:
        # Decide whether to restart from the global best or continue from working state
        if rng.random() < 0.15:
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            mat = working_mat.copy()

        # Apply a modest random perturbation (1–5 sign flips)
        for _ in range(rng.randint(1, 5)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1

        # Greedy local optimisation
        mat = greedy_optimize(mat, rng, max_steps=4000)

        # Exact integer determinant
        det_val = abs(det_bareiss(mat.tolist()))

        # If we improve on the global best, record it
        if det_val > best_det:
            best_det = det_val
            best_mat = mat.copy()
            # Reset the working matrix to the new best – encourages exploitation
            working_mat = best_mat.copy()
            working_det = best_det
            continue  # skip the replacement logic below

        # Otherwise possibly replace the working matrix with the global best
        # to avoid drifting too far from good regions
        if rng.random() < 0.3:
            working_mat = best_mat.copy()
            working_det = best_det
        else:
            working_mat = mat
            working_det = det_val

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
