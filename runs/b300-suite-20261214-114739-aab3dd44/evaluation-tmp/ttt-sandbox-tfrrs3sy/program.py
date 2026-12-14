# EVOLVE-BLOCK-START
"""
Improved heuristic to construct a ±1 matrix of order n (e.g. n=29)
with a large absolute determinant.

The algorithm starts from a structured quadratic‑residue matrix,
applies a greedy cofactor‑based local search, and repeatedly
performs time‑limited random restarts with occasional shake‑up
perturbations.  Greedy steps are performed until no single
sign‑flip can increase |det|, then a random shake of several
entries is applied and the greedy phase resumes.  The best
matrix found (according to an exact Bareiss determinant) is
returned.
"""

import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Exact integer determinant using the Bareiss algorithm (fraction‑free LU)
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact determinant of an integer matrix A (list of lists or np.ndarray) via Bareiss."""
    M = [list(map(int, row)) for row in A]   # deep copy, ensure Python ints
    n = len(M)
    if n == 0:
        return 1
    prev = 1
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
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                # The division is exact by the Bareiss property
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
            M[i][k] = 0
        prev = piv
    return M[-1][-1]

# ----------------------------------------------------------------------
# Structured start matrix based on quadratic residues modulo n
# ----------------------------------------------------------------------
def quadratic_residue_start(size):
    """Construct a circulant ±1 matrix where entry (i,j) is +1 iff (i‑j) mod size is a quadratic residue."""
    residues = {(i * i) % size for i in range(size)}
    mat = np.empty((size, size), dtype=int)
    arange = np.arange(size)
    for i in range(size):
        diff = (i - arange) % size
        mat[i] = np.where(np.isin(diff, list(residues)), 1, -1)
    return mat

# ----------------------------------------------------------------------
# Greedy improvement using the cofactor matrix (det * inv(A).T)
# ----------------------------------------------------------------------
def greedy_optimize(mat, rng, max_steps=5000, eps=1e-12):
    """Greedy local search: repeatedly flip the entry that gives the largest increase in |det|."""
    n = mat.shape[0]
    for step in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        if abs(det) < eps:
            # Near singular – perform a random flip to escape
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue
        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            # Singular – random move
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue

        # Cofactor matrix C where C[i, j] = ∂det/∂a_ij = det * (invA)^T_ij
        cofactor = (invA * det).T

        # Determinant change if sign at (i,j) is flipped:
        # new_det = det - 2 * a_ij * C_ij
        delta = -2.0 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)

        # If no single flip yields improvement, stop.
        if np.all(new_det_abs <= cur_abs * (1.0 + 1e-12)):
            break

        # Flip the entry giving the biggest absolute determinant.
        idx = np.argmax(new_det_abs)
        i, j = divmod(idx, n)
        mat[i, j] *= -1
    return mat

# ----------------------------------------------------------------------
# Main constructor: time‑limited multi‑restart search with occasional shake‑ups
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    rng = random.Random()
    # 1️⃣ Structured start
    current = quadratic_residue_start(n)

    # 2️⃣ Greedy polish of the structured start
    current = greedy_optimize(current, rng, max_steps=4000)

    best_mat = current.copy()
    best_det = abs(det_bareiss(best_mat.tolist()))

    # 3️⃣ Search loop – runs until hard deadline (≈ 470 s)
    time_limit = 470.0                # seconds (reserve headroom for the wrapper)
    deadline = time.time() + time_limit

    prob_random_restart = 0.2         # occasionally start from a fresh random matrix
    max_shake_flips = 5               # size of random perturbation when greedy stalls

    while time.time() < deadline:
        # ---------- Choose starting point ----------
        if rng.random() < prob_random_restart or best_mat is None:
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            mat = best_mat.copy()

        # ---------- Random shake ----------
        num_shake = rng.randint(1, max_shake_flips)
        for _ in range(num_shake):
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1

        # ---------- Greedy refinement ----------
        mat = greedy_optimize(mat, rng, max_steps=4000)

        # ---------- Exact evaluation ----------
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
