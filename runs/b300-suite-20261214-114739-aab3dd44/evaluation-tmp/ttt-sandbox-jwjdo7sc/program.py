# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Heuristic search for an n×n ±1 matrix with a large absolute determinant.
    Uses simulated annealing with a richer set of moves (single entry flips,
    row/column sign flips, row/column permutations) and a final greedy
    improvement phase. The first row and column are kept +1 by normalising
    after each restart – this reduces the search space without affecting the
    determinant magnitude.
    """
    # -------------------------------------------------------------------------
    # Helper utilities
    # -------------------------------------------------------------------------
    def normalize(mat):
        """Force first row and first column to be all +1 by sign‑flipping rows/columns."""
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
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    def log_abs_det(mat):
        """Return natural log of |det(mat)|, with a heavy penalty for singular matrices."""
        sign, logdet = np.linalg.slogdet(mat.astype(float))
        if sign == 0:
            return -1e300
        return logdet

    # -------------------------------------------------------------------------
    # Timing and parameters
    # -------------------------------------------------------------------------
    start_time = time.time()
    TIME_LIMIT = 495.0                     # safety margin below the 500 s cap

    # Simulated‑annealing schedule
    T0 = 2.0                                # initial temperature (log‑det units)
    ROWCOL_FLIP_PROB = 0.001                # probability of a determinant‑preserving row/col flip
    PERMUTE_PROB = 0.001                    # probability of swapping two rows/cols
    STAGNATION_LIMIT = 8000                # iterations without improvement before a restart

    # -------------------------------------------------------------------------
    # Initialisation: generate a few seeds and keep the best
    # -------------------------------------------------------------------------
    seeds = []

    # 5 random seeds
    for _ in range(5):
        seeds.append(normalize(np.random.choice([-1, 1], size=(n, n))))

    # 5 quadratic‑residue seeds (structured)
    for _ in range(5):
        seeds.append(normalize(quadratic_residue_matrix(n)))

    best_mat = None
    best_log = -1e300
    for s in seeds:
        ld = log_abs_det(s)
        if ld > best_log:
            best_log = ld
            best_mat = s.copy()

    # Current state starts from the best seed
    current = best_mat.copy()
    cur_log = best_log
    stagnation = 0

    # -------------------------------------------------------------------------
    # Main simulated‑annealing loop
    # -------------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_LIMIT:
            break

        fraction = elapsed / TIME_LIMIT
        # Linear cooling, never reaching exactly zero
        T = T0 * (1.0 - fraction)
        if T < 1e-6:
            T = 1e-6

        # -----------------------------------------------------------------
        # Choose a move
        # -----------------------------------------------------------------
        rnd = random.random()
        if rnd < ROWCOL_FLIP_PROB:
            # Flip a whole row i and the corresponding column i (i > 0)
            i = random.randrange(1, n)
            current[i, :] = -current[i, :]
            current[:, i] = -current[:, i]
            # |det| unchanged → no need to recompute log‑det
            continue
        elif rnd < ROWCOL_FLIP_PROB + PERMUTE_PROB:
            # Swap two interior rows and the corresponding columns
            i, j = random.sample(range(1, n), 2)
            # swap rows
            current[[i, j], :] = current[[j, i], :]
            # swap columns
            current[:, [i, j]] = current[:, [j, i]]
            # |det| unchanged (two sign flips)
            continue
        else:
            # Flip a single interior entry (i>0, j>0)
            i = random.randrange(1, n)
            j = random.randrange(1, n)
            current[i, j] = -current[i, j]

            new_log = log_abs_det(current)

            diff = new_log - cur_log
            accept = False
            if diff >= 0:
                accept = True
            else:
                # Metropolis criterion on log‑det
                prob = math.exp(diff / T) if T > 0 else 0.0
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

        # -----------------------------------------------------------------
        # Restart if stuck for a while
        # -----------------------------------------------------------------
        if stagnation >= STAGNATION_LIMIT:
            # Perturb the current best a little to escape local optimum
            current = best_mat.copy()
            for _ in range(12):
                ii = random.randrange(1, n)
                jj = random.randrange(1, n)
                current[ii, jj] = -current[ii, jj]
            cur_log = log_abs_det(current)
            stagnation = 0

    # -------------------------------------------------------------------------
    # Greedy refinement: try to improve by single flips until saturation
    # -------------------------------------------------------------------------
    current = best_mat.copy()
    cur_log = best_log
    improved = True
    while improved:
        improved = False
        indices = [(i, j) for i in range(1, n) for j in range(1, n)]
        random.shuffle(indices)
        for i, j in indices:
            current[i, j] = -current[i, j]
            new_log = log_abs_det(current)
            if new_log > cur_log:
                cur_log = new_log
                improved = True
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = current.copy()
            else:
                current[i, j] = -current[i, j]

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
