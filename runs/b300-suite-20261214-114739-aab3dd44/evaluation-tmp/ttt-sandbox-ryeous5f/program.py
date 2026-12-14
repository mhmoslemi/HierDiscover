# EVOLVE-BLOCK-START
import numpy as np
import random
import math
import time

def construct_hadamard_matrix(n=29):
    """
    Heuristic search for an n×n ±1 matrix with maximized absolute determinant.
    Uses simulated annealing with occasional row/column sign‑flips and a final
    greedy hill‑climbing phase.  The matrix is normalised at the end so that
    the first row and column contain only +1.
    """
    # -------------------------------------------------------------------------
    # Helper functions
    # -------------------------------------------------------------------------
    def normalize(mat):
        """Force first row and first column to be +1 by flipping rows/columns."""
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
        residues = { (i * i) % size for i in range(1, size) }
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    def random_matrix():
        """Uniform random ±1 matrix."""
        return np.random.choice([-1, 1], size=(n, n))

    def init_matrix():
        """Generate a promising starting matrix."""
        r = random.random()
        if r < 0.5:
            m = quadratic_residue_matrix(n)
        elif r < 0.8:
            m = random_matrix()
        else:
            # Quadratic‑residue matrix with a few random row/column flips
            m = quadratic_residue_matrix(n)
            flips = random.randint(0, n)
            for _ in range(flips):
                i = random.randrange(1, n)
                m[i, :] = -m[i, :]
                m[:, i] = -m[:, i]
        return m

    # -------------------------------------------------------------------------
    # Parameters
    # -------------------------------------------------------------------------
    TIME_LIMIT = 495.0                # seconds (safety margin)
    start_time = time.time()

    T0 = 2.0                          # initial temperature for log‑det
    ROWCOL_FLIP_PROB = 0.005          # probability of a global row/col sign‑flip move
    STAGNATION_LIMIT = 5000          # iterations without improvement before a restart

    # -------------------------------------------------------------------------
    # Initialise
    # -------------------------------------------------------------------------
    current = init_matrix()
    cur_sign, cur_log = np.linalg.slogdet(current)
    cur_log = cur_log if cur_sign != 0 else -1e300

    best_mat = current.copy()
    best_log = cur_log

    stagnation = 0

    # -------------------------------------------------------------------------
    # Simulated annealing
    # -------------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_LIMIT:
            break

        fraction = elapsed / TIME_LIMIT
        # Quadratic cooling schedule – stays hotter longer than linear cooling
        T = T0 * (1.0 - fraction**2)

        # Global row/column sign‑flip move (determinant magnitude unchanged)
        if random.random() < ROWCOL_FLIP_PROB:
            i = random.randrange(1, n)
            current[i, :] = -current[i, :]
            current[:, i] = -current[:, i]
            continue

        # Flip a single interior entry
        i = random.randrange(1, n)
        j = random.randrange(1, n)
        current[i, j] = -current[i, j]

        new_sign, new_log = np.linalg.slogdet(current)
        new_log = new_log if new_sign != 0 else -1e300

        # Metropolis acceptance criterion on log‑det
        accept = False
        if new_log >= cur_log:
            accept = True
        else:
            prob = math.exp((new_log - cur_log) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            cur_log = new_log
            stagnation = 0
            if cur_log > best_log:
                best_log = cur_log
                best_mat = current.copy()
        else:
            # revert the flip
            current[i, j] = -current[i, j]
            stagnation += 1

        # Restart if stuck for a while
        if stagnation >= STAGNATION_LIMIT:
            if random.random() < 0.3:
                # fresh start
                current = init_matrix()
            else:
                # perturb the best matrix found so far
                current = best_mat.copy()
                for _ in range(random.randint(1, 10)):
                    ii = random.randrange(1, n)
                    jj = random.randrange(1, n)
                    current[ii, jj] = -current[ii, jj]
            cur_sign, cur_log = np.linalg.slogdet(current)
            cur_log = cur_log if cur_sign != 0 else -1e300
            stagnation = 0

    # -------------------------------------------------------------------------
    # Greedy local improvement (hill climbing) using any remaining time
    # -------------------------------------------------------------------------
    while time.time() - start_time < TIME_LIMIT - 0.05:
        improved = False
        # Scan interior entries in random order
        indices = [(i, j) for i in range(1, n) for j in range(1, n)]
        random.shuffle(indices)
        for (i, j) in indices:
            best_mat[i, j] = -best_mat[i, j]
            sign, logdet = np.linalg.slogdet(best_mat)
            logdet = logdet if sign != 0 else -1e300
            if logdet > best_log:
                best_log = logdet
                improved = True
                # keep the change and start a new scan
                break
            else:
                # revert
                best_mat[i, j] = -best_mat[i, j]
        if not improved:
            break   # no single‑flip improvement possible

    # -------------------------------------------------------------------------
    # Final normalisation (first row/column set to +1)
    # -------------------------------------------------------------------------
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
