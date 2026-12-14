# EVOLVE-BLOCK-START
"""Hadamard matrix optimizer for n=29.

This implementation builds on a structured quadratic‑residue start,
applies a greedy local search using cofactor information, and then
performs a time‑limited multi‑restart search with diverse random
perturbations (row/column sign flips and random entry flips).  The goal
is to find a ±1 matrix with a larger absolute determinant than the baseline
approach.
"""

import numpy as np
import random
import time


def det_bareiss(A):
    """Exact integer determinant via the Bareiss algorithm (fraction‑free Gaussian elimination)."""
    # Work on a deep copy of the integer matrix
    M = [list(row) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure a non‑zero pivot; swap rows if necessary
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
                # The division is exact (integer)
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_piv
        # Zero out the column below the pivot (helps keep numbers small)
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


def greedy_optimize(mat, rng, max_steps=2000):
    """Greedy local search that repeatedly flips the entry giving the largest increase
    in absolute determinant.

    Uses the cofactor matrix (obtained from the matrix inverse) to evaluate the effect
    of a sign flip without recomputing the whole determinant.
    """
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)                # float copy for linear‑algebra ops
        det = np.linalg.det(A)
        # If the matrix is (near) singular, perform a random flip and continue
        if abs(det) < 1e-12:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue
        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            # Singular or ill‑conditioned – make a random perturbation
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue

        # Cofactor matrix C where C[i, j] = cofactor of entry (i, j)
        cofactor = (invA * det).T

        # Effect of flipping entry (i, j): new_det = det - 2 * a_ij * C_ij
        delta = -2.0 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)

        # If no single flip improves the magnitude, stop
        if np.all(new_det_abs <= cur_abs * (1.0 + 1e-12)):
            break

        # Flip the entry that yields the largest absolute determinant
        idx = np.argmax(new_det_abs)
        i, j = divmod(idx, n)
        mat[i, j] *= -1
    return mat


def construct_hadamard_matrix(n=29):
    """Return an n×n matrix with entries ±1 that heuristically maximises |det|."""
    rng = random.Random()   # independent RNG for deterministic behaviour per run

    # 1️⃣ Structured start based on quadratic residues
    current = quadratic_residue_start(n)

    # 2️⃣ Greedy refinement of the structured start
    current = greedy_optimize(current, rng, max_steps=4000)

    best_mat = current.copy()
    best_det = abs(det_bareiss(best_mat.tolist()))

    # 3️⃣ Time‑limited multi‑restart search with diverse perturbations
    time_limit = 470.0                # seconds (leaving margin for the wrapper)
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # Occasionally start from a fresh random matrix to increase diversity
        if rng.random() < 0.20:
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            mat = best_mat.copy()

        # ----- Perturbation phase -------------------------------------------------
        # Random row sign flip (does not change |det| but changes the landscape)
        if rng.random() < 0.20:
            i = rng.randrange(n)
            mat[i, :] *= -1

        # Random column sign flip
        if rng.random() < 0.20:
            j = rng.randrange(n)
            mat[:, j] *= -1

        # Random individual element flips (1‑5 entries)
        for _ in range(rng.randint(1, 5)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
        # -------------------------------------------------------------------------

        # 4️⃣ Greedy refinement of the perturbed matrix
        mat = greedy_optimize(mat, rng, max_steps=4000)

        # 5️⃣ Exact determinant evaluation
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
