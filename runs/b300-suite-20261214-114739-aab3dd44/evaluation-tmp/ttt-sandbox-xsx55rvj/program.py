# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant using
    simulated‑annealing combined with row/column sign flips, swaps and occasional
    double‑entry flips.  The algorithm runs for roughly 470 s (leaving a margin
    for the wrapper) and returns the best matrix encountered.
    """
    # -------------------------------------------------------------------------
    # Helper utilities
    # -------------------------------------------------------------------------
    def normalize(mat):
        """Force the first row and first column to be all +1 by sign‑flipping rows/columns."""
        for i in range(1, n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        for j in range(1, n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        if mat[0, 0] == -1:
            mat[:, :] = -mat
        return mat

    def det_log(mat):
        """Return the natural logarithm of the absolute determinant (stable)."""
        sign, logdet = np.linalg.slogdet(mat.astype(float))
        if sign == 0:
            # Zero determinant – treat as extremely bad
            return -1e300
        return logdet

    def quadratic_residue_matrix(size):
        """Paley‑type construction based on quadratic residues modulo a prime."""
        residues = { (i * i) % size for i in range(1, size) }
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    def random_matrix():
        """Generate a completely random ±1 matrix."""
        return np.random.choice([-1, 1], size=(n, n))

    def init_matrix():
        """Create an initial matrix (structured or random) and normalise it."""
        if random.random() < 0.6:
            m = quadratic_residue_matrix(n)
        else:
            m = random_matrix()
        return normalize(m)

    # -------------------------------------------------------------------------
    # Simulated‑annealing parameters
    # -------------------------------------------------------------------------
    TIME_LIMIT = 470.0                     # seconds (margin for wrapper)
    start_time = time.time()

    T_MAX = 2.0                            # initial temperature (log‑det units)
    T_MIN = 0.01                           # final temperature
    ROWCOL_FLIP_PROB = 0.005               # prob. of a row/col sign‑flip move
    SWAP_PROB = 0.002                      # prob. of a row/col swap move
    DOUBLE_FLIP_PROB = 0.001               # prob. of flipping two entries at once
    STAGNATION_LIMIT = 40000               # steps without improvement before restart

    # -------------------------------------------------------------------------
    # Initialise the state
    # -------------------------------------------------------------------------
    current = init_matrix()
    cur_log = det_log(current)

    best_mat = current.copy()
    best_log = cur_log

    stagnation = 0

    # -------------------------------------------------------------------------
    # Main optimisation loop
    # -------------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_LIMIT:
            break

        # Linear temperature schedule
        fraction = elapsed / TIME_LIMIT
        T = T_MAX - (T_MAX - T_MIN) * fraction

        move_type = random.random()
        if move_type < ROWCOL_FLIP_PROB:
            # Flip a whole non‑first row and the corresponding column.
            i = random.randrange(1, n)
            current[i, :] = -current[i, :]          # row sign flip
            current[:, i] = -current[:, i]          # column sign flip
            # No determinant recomputation needed (|det| unchanged).
            continue
        elif move_type < ROWCOL_FLIP_PROB + SWAP_PROB:
            # Swap two rows (excluding the first) and two columns.
            i, k = random.sample(range(1, n), 2)
            current[[i, k], :] = current[[k, i], :]
            j, l = random.sample(range(1, n), 2)
            current[:, [j, l]] = current[:, [l, j]]
            # Swaps do not affect |det|, so we skip evaluation.
            continue

        # -----------------------------------------------------------------
        # Flip a single interior entry, or occasionally two entries.
        # -----------------------------------------------------------------
        if random.random() < DOUBLE_FLIP_PROB:
            # Double flip
            i1, j1 = random.randrange(1, n), random.randrange(1, n)
            i2, j2 = random.randrange(1, n), random.randrange(1, n)
            # Ensure the two positions differ
            while i2 == i1 and j2 == j1:
                i2, j2 = random.randrange(1, n), random.randrange(1, n)
            current[i1, j1] = -current[i1, j1]
            current[i2, j2] = -current[i2, j2]

            new_log = det_log(current)

            if new_log >= cur_log:
                accept = True
            else:
                prob = math.exp((new_log - cur_log) / max(T, 1e-12))
                accept = random.random() < prob

            if accept:
                cur_log = new_log
                stagnation = 0
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = current.copy()
            else:
                # Revert both flips
                current[i1, j1] = -current[i1, j1]
                current[i2, j2] = -current[i2, j2]
                stagnation += 1
        else:
            # Single flip
            i = random.randrange(1, n)
            j = random.randrange(1, n)
            current[i, j] = -current[i, j]

            new_log = det_log(current)

            if new_log >= cur_log:
                accept = True
            else:
                prob = math.exp((new_log - cur_log) / max(T, 1e-12))
                accept = random.random() < prob

            if accept:
                cur_log = new_log
                stagnation = 0
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = current.copy()
            else:
                # Revert the flip
                current[i, j] = -current[i, j]
                stagnation += 1

        # -----------------------------------------------------------------
        # Restart if we have been stuck for a while
        # -----------------------------------------------------------------
        if stagnation >= STAGNATION_LIMIT:
            current = init_matrix()
            cur_log = det_log(current)
            stagnation = 0

    # -------------------------------------------------------------------------
    # Final normalisation (for consistency across runs)
    # -------------------------------------------------------------------------
    best_mat = normalize(best_mat)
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
