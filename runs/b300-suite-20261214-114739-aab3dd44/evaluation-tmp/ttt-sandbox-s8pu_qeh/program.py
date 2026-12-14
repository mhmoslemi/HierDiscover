# EVOLVE-BLOCK-START
"""Improved heuristic for constructing a high‑determinant ±1 matrix of order 29.

The algorithm starts from a quadratic‑residue matrix, performs a greedy
local search that flips the entry giving the biggest increase in |det|, and
then engages in many time‑limited random restarts with larger perturbations.
Exact integer determinants are computed only when a candidate looks promising,
keeping the overall runtime well within the 500 s limit.
"""

import numpy as np
import random
import time


def det_bareiss_int(mat):
    """Exact integer determinant via the Bareiss algorithm (fraction‑free)."""
    # Deep copy to avoid mutating the input
    M = [list(row) for row in mat]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Find a non‑zero pivot (swap rows if necessary)
        if M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    break
            else:
                return 0
        piv = M[k][k]
        prev = M[k - 1][k - 1] if k > 0 else 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
        # Zero out the column below the pivot (optional, keeps numbers small)
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]


def quadratic_residue_matrix(n):
    """Structured start matrix: entry (i,j)=1 iff (i‑j) is a quadratic residue mod n."""
    residues = { (i * i) % n for i in range(n) }
    mat = np.empty((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            mat[i, j] = 1 if diff in residues else -1
    return mat


def greedy_local_search(mat, rng, max_iters=5000):
    """Greedy hill‑climbing: at each step flip the sign that maximises |det|."""
    n = mat.shape[0]
    for _ in range(max_iters):
        A = mat.astype(float)
        det = np.linalg.det(A)
        # If singular (unlikely), perform a random flip and continue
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
        # Cofactor matrix C (C[i,j] = cofactor of a_ij)
        cofactor = (invA * det).T
        # Effect on determinant of flipping entry (i,j): Δ = -2 * a_ij * C_ij
        delta = -2.0 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)

        # Stop if no single flip can improve the absolute determinant
        if np.all(new_det_abs <= cur_abs * (1.0 + 1e-12)):
            break

        # Flip the entry that yields the largest absolute determinant
        idx = np.argmax(new_det_abs)
        i, j = divmod(idx, n)
        mat[i, j] *= -1
    return mat


def construct_hadamard_matrix(n=29):
    """Return an n×n matrix with entries ±1 that (heuristically) maximises |det|."""
    rng = random.Random(0)                     # deterministic RNG for reproducibility
    np.random.seed(0)                          # deterministic numpy RNG as well

    # --- Stage 1: structured start + greedy refinement ---
    current = quadratic_residue_matrix(n)
    current = greedy_local_search(current, rng, max_iters=2000)

    best_mat = current.copy()
    best_det_int = abs(det_bareiss_int(best_mat.tolist()))
    best_det_float = float(best_det_int)       # quick‑comparison reference

    # --- Stage 2: extensive random restarts within time budget ---
    time_limit = 490.0                         # seconds (leaves margin for wrapper)
    deadline = time.time() + time_limit

    restart_probability = 0.35                 # chance to start from a fresh random matrix
    while time.time() < deadline:
        # Choose a starting point
        if rng.random() < restart_probability:
            # Fresh random ±1 matrix
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            # Perturb the current best solution
            mat = best_mat.copy()

        # Apply a moderate random perturbation (3–8 sign flips)
        for _ in range(rng.randint(3, 8)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1

        # Greedy local optimisation
        mat = greedy_local_search(mat, rng, max_iters=3000)

        # Quick float determinant check to avoid costly exact evaluation
        det_float = abs(np.linalg.det(mat.astype(float)))
        if det_float > best_det_float * 1.0001:        # promising candidate?
            det_int = abs(det_bareiss_int(mat.tolist()))
            if det_int > best_det_int:
                best_det_int = det_int
                best_det_float = float(det_int)
                best_mat = mat.copy()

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
