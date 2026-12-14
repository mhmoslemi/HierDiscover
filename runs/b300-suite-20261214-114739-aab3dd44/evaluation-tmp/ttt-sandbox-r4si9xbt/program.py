# EVOLVE-BLOCK-START
"""
Construct a ±1 matrix of order n (here n=29) with a large determinant.

The algorithm:
1. Build an initial matrix using quadratic residues (a known good structure).
2. Normalize the matrix so that the first row and column are all +1.
   This eliminates the trivial sign symmetries (flipping rows/columns) and
   reduces the search space to the (n‑1)×(n‑1) “core”.
3. Apply a greedy local search on core entries.  For a candidate flip the
   exact change in the determinant is Δ = –2·a_{ij}·C_{ij} where C is the
   cofactor matrix.  The cofactor matrix is obtained cheaply from the
   float inverse (C = det·A^{-1}).  The candidate with the largest increase
   of |det| is applied, and the new determinant is verified with an exact
   Bareiss computation.  The process stops when no single flip improves
   |det|.
4. A time‑limited multi‑restart loop repeatedly perturbs the best matrix
   (randomly flips a few core entries) and runs the greedy refinement again.
   The best matrix found before the deadline is returned.

The code only uses the standard library and NumPy; all heavy integer
arithmetic is delegated to the Bareiss routine which is exact and fast for
29×29 matrices.
"""

import numpy as np
import random
import time


def det_bareiss(A):
    """Exact integer determinant using the Bareiss fraction‑free algorithm."""
    # Work on a copy of the matrix as a list of lists of Python ints
    M = [list(row) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Pivot selection – swap with a non‑zero entry if necessary
        if M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    break
            else:  # singular
                return 0
        piv = M[k][k]
        prev_piv = M[k - 1][k - 1] if k > 0 else 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_piv
        # Zero out the column below the pivot – helps keep numbers small
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]


def quadratic_residue_start(size):
    """Create a structured start matrix using quadratic residues modulo size."""
    residues = set((i * i) % size for i in range(size))
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat


def normalize(mat):
    """Force the first row and first column to be all +1 by flipping rows/cols."""
    n = mat.shape[0]
    # Column flips to make first row +1
    for j in range(n):
        if mat[0, j] == -1:
            mat[:, j] *= -1
    # Row flips (except the first) to make first column +1
    for i in range(1, n):
        if mat[i, 0] == -1:
            mat[i, :] *= -1
    return mat


def greedy_optimize(mat, rng, max_steps=2000):
    """
    Greedy hill‑climbing on the core (i>0, j>0).  The function returns the
    improved matrix together with its exact determinant (absolute value).
    """
    n = mat.shape[0]
    core_slice = slice(1, n)                # rows/cols excluding the first
    cur_det = abs(det_bareiss(mat.tolist()))  # exact determinant
    for step in range(max_steps):
        # Float determinant and inverse – cheap way to get cofactors
        A = mat.astype(float)
        try:
            det_f = np.linalg.det(A)
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            # Singular (unlikely), perform a random core flip and continue
            i = rng.randint(1, n - 1)
            j = rng.randint(1, n - 1)
            mat[i, j] *= -1
            cur_det = abs(det_bareiss(mat.tolist()))
            continue

        if abs(det_f) < 1e-12:
            # Near‑singular – random perturbation
            i = rng.randint(1, n - 1)
            j = rng.randint(1, n - 1)
            mat[i, j] *= -1
            cur_det = abs(det_bareiss(mat.tolist()))
            continue

        # Cofactor matrix C = det * inv(A)^T
        cofactor = (invA * det_f).T

        # Potential change for flipping each core entry
        core_mat = mat[core_slice, core_slice]
        core_cof = cofactor[core_slice, core_slice]
        delta = -2.0 * core_mat * core_cof
        new_det_f_abs = np.abs(det_f + delta)

        # Find the best improving flip
        best_idx_flat = np.argmax(new_det_f_abs)
        best_i_core, best_j_core = divmod(best_idx_flat, n - 1)
        i = best_i_core + 1
        j = best_j_core + 1
        best_new_abs = new_det_f_abs.flat[best_idx_flat]
        cur_abs = abs(det_f)

        # No improvement?
        if best_new_abs <= cur_abs * (1.0 + 1e-12):
            break

        # Apply the candidate flip and check exact determinant
        mat[i, j] *= -1
        new_det = abs(det_bareiss(mat.tolist()))
        if new_det > cur_det:
            cur_det = new_det
            # keep the change and continue
            continue
        else:
            # Revert; the float estimate was misleading – stop search
            mat[i, j] *= -1
            break
    return mat, cur_det


def construct_hadamard_matrix(n=29):
    """
    Return an n×n matrix with entries ±1 that heuristically maximises |det|.
    The routine follows the scheme described in the module doc‑string.
    """
    rng = random.Random()  # independent RNG for reproducibility
    # 1️⃣ Structured start
    mat = quadratic_residue_start(n)
    mat = normalize(mat)

    # 2️⃣ Greedy refinement of the initial guess
    mat, best_det = greedy_optimize(mat, rng, max_steps=2500)

    best_mat = mat.copy()

    # 3️⃣ Time‑limited multi‑restart search
    time_limit = 470.0                     # seconds (leaving headroom for wrapper)
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # Occasionally start from a fresh random core matrix
        if rng.random() < 0.18:
            core = np.random.choice([-1, 1], size=(n - 1, n - 1))
            mat = np.ones((n, n), dtype=int)
            mat[1:, 1:] = core
        else:
            # Otherwise perturb the current best solution
            mat = best_mat.copy()
            # Apply a small random perturbation: flip 1–4 core entries
            flips = rng.randint(1, 4)
            for _ in range(flips):
                i = rng.randint(1, n - 1)
                j = rng.randint(1, n - 1)
                mat[i, j] *= -1

        # Greedy refinement
        mat, cur_det = greedy_optimize(mat, rng, max_steps=2500)

        # Keep the best overall matrix
        if cur_det > best_det:
            best_det = cur_det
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
