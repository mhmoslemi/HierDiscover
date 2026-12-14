# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) whose absolute determinant is
    as large as possible within the time budget.  The algorithm uses a
    simulated‑annealing / greedy hybrid while fixing the first row and column
    to all +1 (this does not change the absolute determinant).
    """
    size = n

    # ----- Initial matrix: quadratic‑residue (Legendre) construction -----
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # ----- Normalize: first row and first column become all +1 -----
    for i in range(size):
        if mat[i, 0] == -1:
            mat[i, :] = -mat[i, :]
    for j in range(size):
        if mat[0, j] == -1:
            mat[:, j] = -mat[:, j]

    # Separate integer and float representations (float for fast determinant)
    cur_int = mat.copy()
    cur_float = cur_int.astype(float)

    # Helper: log‑absolute determinant (returns -inf if singular)
    def logabs_det(m):
        sign, ldet = np.linalg.slogdet(m)
        return -np.inf if sign == 0 else ldet

    # Initialise best state
    best_int = cur_int.copy()
    best_float = cur_float.copy()
    best_log = logabs_det(best_float)
    cur_log = best_log

    # Indices inside the (size‑1)×(size‑1) interior (first row/col are fixed)
    interior_indices = [(i, j) for i in range(1, size) for j in range(1, size)]

    # Time budget (leave a margin for the wrapper)
    start_time = time.time()
    TIME_BUDGET = 470.0  # seconds

    # Simulated‑annealing parameters
    T0 = 1.0       # start temperature (in log‑det units)
    Tf = 1e-5      # final temperature

    # Main optimisation loop
    while time.time() - start_time < TIME_BUDGET:
        elapsed = time.time() - start_time
        progress = elapsed / TIME_BUDGET
        # Exponential cooling schedule
        T = T0 * (Tf / T0) ** progress

        # -----------------------------------------------------------------
        # Propose a move: single flip (90 %) or double flip (10 %)
        # -----------------------------------------------------------------
        if random.random() < 0.9:
            # --- single flip ---
            i, j = random.randrange(1, size), random.randrange(1, size)
            cur_int[i, j] = -cur_int[i, j]
            cur_float[i, j] = -cur_float[i, j]

            new_log = logabs_det(cur_float)
            delta = new_log - cur_log

            # Metropolis acceptance
            if delta > 0 or random.random() < math.exp(delta / max(T, 1e-12)):
                cur_log = new_log
                if new_log > best_log:
                    best_log = new_log
                    best_int = cur_int.copy()
                    best_float = cur_float.copy()
            else:
                # revert
                cur_int[i, j] = -cur_int[i, j]
                cur_float[i, j] = -cur_float[i, j]
        else:
            # --- double flip (two interior entries) ---
            i1, j1 = random.randrange(1, size), random.randrange(1, size)
            i2, j2 = random.randrange(1, size), random.randrange(1, size)

            cur_int[i1, j1] = -cur_int[i1, j1]
            cur_float[i1, j1] = -cur_float[i1, j1]
            cur_int[i2, j2] = -cur_int[i2, j2]
            cur_float[i2, j2] = -cur_float[i2, j2]

            new_log = logabs_det(cur_float)
            delta = new_log - cur_log

            if delta > 0 or random.random() < math.exp(delta / max(T, 1e-12)):
                cur_log = new_log
                if new_log > best_log:
                    best_log = new_log
                    best_int = cur_int.copy()
                    best_float = cur_float.copy()
            else:
                # revert both flips
                cur_int[i1, j1] = -cur_int[i1, j1]
                cur_float[i1, j1] = -cur_float[i1, j1]
                cur_int[i2, j2] = -cur_int[i2, j2]
                cur_float[i2, j2] = -cur_float[i2, j2]

        # -----------------------------------------------------------------
        # Periodic greedy sweep (every ~2 s) to harvest any obvious improvements
        # -----------------------------------------------------------------
        if int(elapsed) % 2 == 0:
            random.shuffle(interior_indices)
            for i, j in interior_indices:
                # Try flipping this entry
                cur_int[i, j] = -cur_int[i, j]
                cur_float[i, j] = -cur_float[i, j]
                new_log = logabs_det(cur_float)

                if new_log > cur_log:
                    cur_log = new_log
                    if new_log > best_log:
                        best_log = new_log
                        best_int = cur_int.copy()
                        best_float = cur_float.copy()
                else:
                    # revert if no improvement
                    cur_int[i, j] = -cur_int[i, j]
                    cur_float[i, j] = -cur_float[i, j]

    # Return the best matrix discovered (entries are ±1 as ints)
    return best_int.astype(int)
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
