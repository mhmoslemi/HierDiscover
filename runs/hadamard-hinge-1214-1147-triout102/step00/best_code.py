# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) with a maximised determinant.
    Starts from a Legendre‑symbol based matrix and performs greedy local search
    with occasional random perturbations to escape plateaus.
    """
    size = n

    # ----- Initial matrix: Legendre (quadratic‑residue) construction -----
    # For a prime order p≡1 (mod 4) the set of quadratic residues gives a good
    # starter.  We place +1 on the diagonal (diff = 0 is not a residue).
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)                     # ensure 0 is not treated as a residue
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # ----- Helper: log‑absolute determinant (stable, fast) ----------------
    def logabs_det(m):
        """Return log(|det(m)|) using LAPACK; -inf if singular."""
        sign, logabs = np.linalg.slogdet(m.astype(float))
        return -float('inf') if sign == 0 else logabs

    # Keep the best matrix seen so far
    best_mat = mat.copy()
    best_log = logabs_det(best_mat)

    # Current working matrix
    cur_mat = mat.copy()
    cur_log = best_log

    # Time budget (a bit below the 500 s hard limit)
    start_time = time.time()
    TIME_BUDGET = 470.0   # seconds

    # ----- Greedy local‑search loop with random perturbations -------------
    while time.time() - start_time < TIME_BUDGET:
        # One full pass over all entries in random order
        improved = False
        indices = [(i, j) for i in range(size) for j in range(size)]
        random.shuffle(indices)

        for i, j in indices:
            # Flip a single element
            cur_mat[i, j] = -cur_mat[i, j]
            new_log = logabs_det(cur_mat)

            if new_log > cur_log:
                # Accept the improvement
                cur_log = new_log
                improved = True
                if new_log > best_log:
                    best_log = new_log
                    best_mat = cur_mat.copy()
            else:
                # Revert the flip
                cur_mat[i, j] = -cur_mat[i, j]

        if not improved:
            # No single‑flip improvement → apply a small random perturbation
            # (flipping a few entries) and continue searching.
            for _ in range(10):
                ii = random.randrange(size)
                jj = random.randrange(size)
                cur_mat[ii, jj] = -cur_mat[ii, jj]
            cur_log = logabs_det(cur_mat)

    # Return the best matrix discovered (entries are ±1 as Python ints)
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
