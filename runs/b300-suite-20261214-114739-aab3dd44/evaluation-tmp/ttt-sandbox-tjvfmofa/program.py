# EVOLVE-BLOCK-START
import numpy as np
import random
import math
import time

def construct_hadamard_matrix(n=29):
    """
    Heuristic search for an n×n matrix with entries ±1 that maximises the
    absolute determinant. Uses simulated annealing combined with occasional
    multi‑entry flips and restart strategy. The first row and column are
    normalised to +1, which reduces the search space without loss of optimality.
    """
    # -------------------------------------------------------------------------
    # Helper functions
    # -------------------------------------------------------------------------
    def normalize(mat):
        """Force first row and column to all +1 by sign‑flipping rows/columns."""
        for i in range(1, n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        for j in range(1, n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        # Ensure the (0,0) entry is +1
        if mat[0, 0] == -1:
            mat[:, :] = -mat[:, :]
        return mat

    def quadratic_residue_matrix(size):
        """Paley‑type construction using quadratic residues modulo a prime."""
        residues = set((i * i) % size for i in range(1, size))
        mat = np.empty((size, size), dtype=np.int8)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    def logdet(mat):
        """Return log‑absolute‑determinant (float)."""
        sign, logabs = np.linalg.slogdet(mat.astype(float))
        return logabs if sign != 0 else -1e300

    # -------------------------------------------------------------------------
    # Parameters
    # -------------------------------------------------------------------------
    TIME_LIMIT = 480.0                 # seconds – safe under the 500 s cap
    start_time = time.time()

    T0 = 1.0                           # initial temperature (scale for log‑det)
    P_TWO_FLIP = 0.08                  # probability of a double‑flip move
    STAGNATION_LIMIT = 50000          # iterations without accepted move before restart

    # -------------------------------------------------------------------------
    # Initialise matrix
    # -------------------------------------------------------------------------
    def init_matrix():
        """Generate a starting matrix (structured or random) and normalise it."""
        if random.random() < 0.6:
            m = quadratic_residue_matrix(n)
        else:
            m = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        return normalize(m)

    current = init_matrix()
    cur_log = logdet(current)

    best_mat = current.copy()
    best_log = cur_log
    stagnation = 0

    # -------------------------------------------------------------------------
    # Main annealing loop
    # -------------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_LIMIT:
            break

        fraction = elapsed / TIME_LIMIT
        T = T0 * (1.0 - fraction)
        if T < 1e-12:
            T = 1e-12

        # Decide move type: single‑flip or double‑flip
        if random.random() < P_TWO_FLIP:
            # Double‑flip: pick two distinct interior positions
            i1 = random.randrange(1, n)
            j1 = random.randrange(1, n)
            i2 = random.randrange(1, n)
            j2 = random.randrange(1, n)
            while i2 == i1 and j2 == j1:
                i2 = random.randrange(1, n)
                j2 = random.randrange(1, n)

            # Apply flips
            current[i1, j1] = -current[i1, j1]
            current[i2, j2] = -current[i2, j2]

            new_log = logdet(current)

            # Metropolis acceptance
            accept = False
            if new_log >= cur_log:
                accept = True
            else:
                prob = math.exp((new_log - cur_log) / T)
                if random.random() < prob:
                    accept = True

            if accept:
                cur_log = new_log
                stagnation = 0
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = current.copy()
            else:
                # Revert the flips
                current[i1, j1] = -current[i1, j1]
                current[i2, j2] = -current[i2, j2]
                stagnation += 1
        else:
            # Single‑flip move
            i = random.randrange(1, n)
            j = random.randrange(1, n)

            current[i, j] = -current[i, j]
            new_log = logdet(current)

            accept = False
            if new_log >= cur_log:
                accept = True
            else:
                prob = math.exp((new_log - cur_log) / T)
                if random.random() < prob:
                    accept = True

            if accept:
                cur_log = new_log
                stagnation = 0
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = current.copy()
            else:
                current[i, j] = -current[i, j]      # revert
                stagnation += 1

        # Restart if stagnant for too long
        if stagnation >= STAGNATION_LIMIT:
            current = init_matrix()
            cur_log = logdet(current)
            stagnation = 0

    # Final normalisation (safety)
    best_mat = normalize(best_mat)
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
