# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Simulated‑annealing search that works with a rank‑1 update of the matrix
    inverse.  Only interior entries (i>0, j>0) are flipped; the first row and
    column are kept at +1 without loss of optimality.
    """
    # -------------------------------------------------------------------------
    # Helper utilities
    # -------------------------------------------------------------------------
    def normalize(mat):
        """Force first row and first column to all +1 by sign‑flipping rows/cols."""
        for i in range(1, n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        for j in range(1, n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        if mat[0, 0] == -1:
            mat[:, :] = -mat[:, :]
        return mat

    def quadratic_residue_matrix(size):
        """Paley‑type construction using quadratic residues modulo a prime."""
        residues = set((i * i) % size for i in range(1, size))
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    # -------------------------------------------------------------------------
    # Initialisation routine – returns a non‑singular matrix, its inverse and
    # the log‑absolute‑determinant.
    # -------------------------------------------------------------------------
    def init_matrix():
        while True:
            # Blend a structured start with a completely random one.
            if random.random() < 0.7:
                m = quadratic_residue_matrix(n)
            else:
                m = np.random.choice([-1, 1], size=(n, n))
            m = normalize(m)

            # Ensure the matrix is invertible.
            sign, logdet = np.linalg.slogdet(m.astype(float))
            if sign == 0:
                continue
            try:
                inv = np.linalg.inv(m.astype(float))
            except np.linalg.LinAlgError:
                continue
            return m, inv, logdet

    # -------------------------------------------------------------------------
    # Search parameters
    # -------------------------------------------------------------------------
    TIME_LIMIT = 495.0                # seconds (margin below the 500 s cap)
    start_time = time.time()
    T0 = 1.0                           # initial temperature for log‑det scale
    RESTART_LIMIT = 20000              # iterations without improvement before restart
    RECOMPUTE_INTERVAL = 5000          # recompute inverse periodically to curb drift

    # -------------------------------------------------------------------------
    # Initialise current state
    # -------------------------------------------------------------------------
    current, inv, cur_log = init_matrix()
    best_mat = current.copy()
    best_inv = inv.copy()
    best_log = cur_log

    stagnation = 0
    total_iters = 0

    # -------------------------------------------------------------------------
    # Main simulated‑annealing loop
    # -------------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_LIMIT:
            break

        # Linear cooling schedule
        fraction = elapsed / TIME_LIMIT
        T = max(0.001, T0 * (1.0 - fraction))

        # Random interior entry (i>0, j>0)
        i = random.randint(1, n - 1)
        j = random.randint(1, n - 1)
        old_val = current[i, j]                # ±1

        # Rank‑1 update factor using the current inverse.
        factor = 1.0 - 2.0 * old_val * inv[j, i]
        if abs(factor) < 1e-12:                # would make matrix singular – reject
            continue

        new_log = cur_log + math.log(abs(factor))

        # Metropolis acceptance on log‑determinant
        accept = False
        if new_log >= cur_log:
            accept = True
        else:
            prob = math.exp((new_log - cur_log) / T)
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip
            current[i, j] = -old_val

            # Sherman‑Morrison update of the inverse
            col = inv[:, i] * (-2.0 * old_val)      # (n,)
            row = inv[j, :]                         # (n,)
            outer = np.outer(col, row)              # (n, n)
            inv = inv - outer / factor

            cur_log = new_log
            stagnation = 0

            # Track best solution
            if cur_log > best_log:
                best_log = cur_log
                best_mat = current.copy()
                best_inv = inv.copy()
        else:
            stagnation += 1

        total_iters += 1

        # Periodically recompute the inverse from scratch to avoid numerical drift.
        if total_iters % RECOMPUTE_INTERVAL == 0:
            try:
                inv = np.linalg.inv(current.astype(float))
                _, cur_log = np.linalg.slogdet(current.astype(float))
            except np.linalg.LinAlgError:
                # In the unlikely event the matrix became singular, restart.
                current, inv, cur_log = init_matrix()
                stagnation = 0
                continue

        # Restart if we have been stuck too long.
        if stagnation >= RESTART_LIMIT:
            current, inv, cur_log = init_matrix()
            stagnation = 0

    # -------------------------------------------------------------------------
    # Return the best matrix found (ensure normalisation for safety)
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
