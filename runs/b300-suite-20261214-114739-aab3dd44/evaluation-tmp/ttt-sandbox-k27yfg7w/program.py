# EVOLVE-BLOCK-START
"""
Optimized construction of a ±1 matrix for n = 29 using a multi‑restart
greedy search with an elite pool. The algorithm starts from a quadratic‑residue
matrix, performs aggressive local optimisation, and repeatedly perturbs the
best candidates while staying within a 470 s time budget.
"""

import numpy as np
import random
import time

def det_bareiss(A):
    """Exact integer determinant via the Bareiss (fraction‑free) algorithm."""
    M = [list(row) for row in A]   # deep copy as list of lists
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure non‑zero pivot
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
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

def quadratic_residue_start(size):
    """Structured initial matrix based on quadratic residues modulo size."""
    residues = set((i * i) % size for i in range(size))
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def random_start(size):
    """Unstructured random ±1 matrix."""
    return np.random.choice([-1, 1], size=(size, size))

def greedy_optimize(mat, rng, max_steps=4000):
    """
    Greedy local improvement: repeatedly flip the entry that gives the biggest
    increase in absolute determinant, using the cofactor matrix derived from
    the current inverse. Stops when no single flip improves the magnitude.
    """
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        # Singular matrix – perform a random flip and continue
        if abs(det) < 1e-12:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue
        # Inverse needed for cofactor evaluation
        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue

        # Cofactor matrix C where C[i,j] = det * (A^{-1})_{j,i}
        cofactor = (invA * det).T
        # Effect of flipping entry (i,j): delta = -2 * a_ij * C_ij
        delta = -2.0 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)

        # If no improvement possible, terminate
        if np.all(new_det_abs <= cur_abs * (1.0 + 1e-12)):
            break

        # Flip the entry that yields the largest absolute determinant
        idx = np.argmax(new_det_abs)
        i, j = divmod(idx, n)
        mat[i, j] *= -1
    return mat

def construct_hadamard_matrix(n=29):
    """
    Heuristic search for a high‑determinant ±1 matrix of size n.
    Strategy:
        * Start from a quadratic‑residue matrix and greedily improve it.
        * Maintain a small elite pool of the best matrices found.
        * Repeatedly perturb elite members, re‑greedy‑optimize, and retain
          improvements until the time budget expires.
    """
    rng = random.Random()          # deterministic RNG per run
    time_limit = 470.0             # seconds (leaving a margin for wrapper)
    deadline = time.time() + time_limit

    # ----- Initial elite member -----
    current = quadratic_residue_start(n)
    current = greedy_optimize(current, rng, max_steps=4000)
    best_mat = current.copy()
    best_det = abs(det_bareiss(best_mat.tolist()))
    elite = [(best_det, best_mat.copy())]   # list of (determinant, matrix)

    # ----- Main multi‑restart loop -----
    while time.time() < deadline:
        # Choose a base matrix: fresh random with prob 0.2, else weighted elite
        if rng.random() < 0.2:
            base = random_start(n)
        else:
            # Weighted random selection based on determinant magnitude
            total_weight = sum(det for det, _ in elite)
            pick = rng.random() * total_weight
            cumulative = 0.0
            for det_val, mat in elite:
                cumulative += det_val
                if pick <= cumulative:
                    base = mat.copy()
                    break
            else:
                base = elite[0][1].copy()

        # Apply a small random perturbation (1‑8 sign flips)
        flips = rng.randint(1, 8)
        for _ in range(flips):
            i = rng.randrange(n)
            j = rng.randrange(n)
            base[i, j] *= -1

        # Greedy refinement of the perturbed matrix
        base = greedy_optimize(base, rng, max_steps=4000)

        # Exact determinant evaluation
        det_val = abs(det_bareiss(base.tolist()))

        # Update global best
        if det_val > best_det:
            best_det = det_val
            best_mat = base.copy()

        # Maintain elite pool (max size 5)
        if det_val > min(d for d, _ in elite):
            elite.append((det_val, base.copy()))
            elite.sort(key=lambda x: x[0], reverse=True)
            elite = elite[:5]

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
