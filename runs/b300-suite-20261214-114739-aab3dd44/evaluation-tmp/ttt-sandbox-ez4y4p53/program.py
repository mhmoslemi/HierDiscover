# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def det_bareiss(A):
    """Exact integer determinant using the Bareiss fraction‑free algorithm."""
    # Convert to mutable list of lists of ints
    M = [list(row) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure a non‑zero pivot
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
                # Bareiss keeps all intermediate results integral
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
        # Zero out column below pivot – keeps numbers small
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

def quadratic_residue_start(size):
    """Paley‑type construction using quadratic residues modulo a prime."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def greedy_optimize(mat, rng, max_steps=2000):
    """
    Steepest‑ascent hill climbing.
    At each step we flip the entry whose sign change yields the largest
    increase in the absolute determinant (computed via the cofactor matrix).
    """
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        # Guard against singular or non‑finite situations
        if not np.isfinite(det) or abs(det) < 1e-12:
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
        # Cofactor matrix C where C[i, j] = cofactor of entry (i, j)
        cofactor = (det * invA).T
        # Effect on determinant when flipping a_ij:
        delta = -2.0 * mat * cofactor          # shape (n,n)
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)

        # If no single flip improves magnitude, we are at a local optimum
        if np.all(new_det_abs <= cur_abs * (1.0 + 1e-12)):
            break

        # Flip the entry giving the greatest absolute determinant
        idx = np.argmax(new_det_abs)
        i, j = divmod(idx, n)
        mat[i, j] *= -1
    return mat

def construct_hadamard_matrix(n=29):
    """Return a ±1 matrix of order n that (heuristically) maximises |det|."""
    # Deterministic RNG – the whole search is repeatable
    rng = random.Random(0)
    np.random.seed(0)

    # 1️⃣ Structured start based on quadratic residues (Paley construction)
    current = quadratic_residue_start(n)

    # 2️⃣ Strong local optimisation from the structured start
    current = greedy_optimize(current, rng, max_steps=4000)

    best_mat = current.copy()
    best_det = abs(det_bareiss(best_mat.tolist()))

    # 3️⃣ Time‑limited multi‑restart stochastic search
    time_limit = 470.0                     # seconds – leaves margin for the wrapper
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # Occasionally start from a completely random matrix to increase diversity
        if rng.random() < 0.2:
            mat = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            # Otherwise stay close to the best solution discovered so far
            mat = best_mat.copy()
            # Randomly perturb a few entries (1‑5 flips) to escape local minima
            for _ in range(rng.randint(1, 5)):
                i = rng.randrange(n)
                j = rng.randrange(n)
                mat[i, j] *= -1

        # 4️⃣ Local greedy refinement of the perturbed matrix
        mat = greedy_optimize(mat, rng, max_steps=3000)

        # 5️⃣ Exact evaluation of the determinant (integer arithmetic)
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
