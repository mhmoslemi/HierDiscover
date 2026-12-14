# EVOLVE-BLOCK-START
"""Optimised search for a ±1 matrix of order 29 with large determinant.

Approach
---------
1. Initialise with a circulant matrix built from quadratic residues (a known
   good pattern for odd orders).
2. Normalise the matrix so that the first row and column are all +1.
   This leaves the absolute determinant unchanged while reducing the search
   space to the inner (n‑1)×(n‑1) sub‑matrix.
3. Greedy hill‑climbing on the inner sub‑matrix using the exact effect of a
   sign flip computed from the co‑factor matrix (derived from the matrix inverse).
4. Repeatedly restart from the best solution found so far, applying a small
   random perturbation followed by another greedy refinement.
5. Run the whole process for ~490 s (leaving a safety margin for the wrapper).

The implementation uses an exact integer Bareiss determinant for final
evaluation, while the greedy phase works with floating‑point determinants for
speed.
"""

import numpy as np
import random
import time

def det_bareiss(A):
    """Exact integer determinant via the Bareiss fraction‑free algorithm."""
    # Work on a copy of the integer matrix as a list of lists (Python ints)
    M = [list(row) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Pivot selection – swap rows if the pivot is zero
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
        # Zero out the column below the pivot – keeps numbers small
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

def quadratic_residue_start(size):
    """Circulant matrix defined by quadratic residues modulo `size`."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _normalise_first_row_and_col(mat):
    """Flip columns then rows so that the first row and column become all +1."""
    # Column normalisation – make first row all +1
    for j in range(mat.shape[1]):
        if mat[0, j] == -1:
            mat[:, j] *= -1
    # Row normalisation – make first column all +1
    for i in range(mat.shape[0]):
        if mat[i, 0] == -1:
            mat[i, :] *= -1
    return mat

def greedy_optimize(mat, rng, max_steps=3000, eps=1e-12):
    """Greedy hill‑climbing on the inner (n‑1)×(n‑1) sub‑matrix.

    At each step flips the entry that yields the largest increase in |det|.
    """
    n = mat.shape[0]
    inner = n - 1
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        # Handle (near) singular matrices
        if abs(det) < eps:
            i = rng.randrange(1, n)
            j = rng.randrange(1, n)
            mat[i, j] *= -1
            continue
        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            i = rng.randrange(1, n)
            j = rng.randrange(1, n)
            mat[i, j] *= -1
            continue

        # Cofactor matrix C where C[i, j] = cofactor of entry (i, j)
        cofactor = (invA * det).T          # shape (n, n)
        delta = -2.0 * mat * cofactor      # change in determinant if we flip (i, j)

        # Consider only inner entries (i>0, j>0)
        delta_inner = delta[1:, 1:]
        cur_abs = abs(det)
        new_abs = np.abs(det + delta_inner)

        # No improving inner flip?
        if np.all(new_abs <= cur_abs * (1.0 + 1e-15)):
            break

        # Flip the entry giving the biggest improvement
        idx = np.argmax(new_abs)
        i = (idx // inner) + 1
        j = (idx % inner) + 1
        mat[i, j] *= -1
    return mat

def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises the absolute determinant."""
    rng = random.Random()
    # 1️⃣ Structured start based on quadratic residues
    current = quadratic_residue_start(n)
    current = _normalise_first_row_and_col(current)

    # 2️⃣ Greedy refinement of the structured start
    current = greedy_optimize(current, rng, max_steps=3000)

    best_mat = current.copy()
    best_det = abs(det_bareiss(best_mat.tolist()))

    # 3️⃣ Time‑limited multi‑restart search
    total_time_limit = 490.0   # seconds (leave a safety margin for the wrapper)
    deadline = time.time() + total_time_limit

    while time.time() < deadline:
        # Choose whether to start from the best matrix or a fresh random one
        if rng.random() < 0.20:
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
            mat = _normalise_first_row_and_col(mat)
        else:
            mat = best_mat.copy()

        # Random perturbation of the inner sub‑matrix (2‑6 flips)
        for _ in range(rng.randint(2, 6)):
            i = rng.randrange(1, n)
            j = rng.randrange(1, n)
            mat[i, j] *= -1

        # Greedy hill‑climb from the perturbed matrix
        mat = greedy_optimize(mat, rng, max_steps=3000)

        # Exact determinant for comparison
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
