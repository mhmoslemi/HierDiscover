# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def _logabs_det(m):
    """Return log(|det(m)|) using np.linalg.slogdet; -inf if singular."""
    sign, logabs = np.linalg.slogdet(m.astype(float))
    return -float('inf') if sign == 0 else logabs

def construct_hadamard_matrix(n=29):
    """Construct a ±1 matrix of size n (default 29) with a maximised determinant."""
    size = n

    # ----- Initial matrix: Legendre‑symbol based construction -----
    residues = set(pow(i, 2, size) for i in range(1, size))
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # Keep the best matrix found so far
    best_mat = mat.copy()
    best_log = _logabs_det(best_mat)

    cur_mat = mat.copy()
    cur_log = best_log

    start_time = time.time()
    TIME_BUDGET = 460.0                # total seconds we may spend
    GREEDY_TIME = 200.0                # seconds dedicated to greedy hill‑climbing

    # -----------------------------------------------------------------
    # Greedy hill‑climbing phase – try single flips and keep any improvement
    # -----------------------------------------------------------------
    while time.time() - start_time < GREEDY_TIME:
        improved = False
        # visit all positions in a random order
        indices = [(i, j) for i in range(size) for j in range(size)]
        random.shuffle(indices)

        for i, j in indices:
            cur_mat[i, j] = -cur_mat[i, j]          # flip
            new_log = _logabs_det(cur_mat)

            if new_log > cur_log:
                # keep the improvement
                cur_log = new_log
                improved = True
                if new_log > best_log:
                    best_log = new_log
                    best_mat = cur_mat.copy()
            else:
                # revert the flip
                cur_mat[i, j] = -cur_mat[i, j]

            # stop early if we are out of the greedy budget
            if time.time() - start_time >= GREEDY_TIME:
                break

        # If a full sweep produced no improvement, disturb the matrix a little
        if not improved:
            # flip a few random entries to try to escape a plateau
            for _ in range(max(1, size // 10)):
                ii = random.randrange(size)
                jj = random.randrange(size)
                cur_mat[ii, jj] = -cur_mat[ii, jj]
            cur_log = _logabs_det(cur_mat)

    # -------------------------------------------------------------
    # Simulated‑annealing phase – stochastic exploration of the landscape
    # -------------------------------------------------------------
    # Start the annealing from the best matrix discovered so far
    cur_mat = best_mat.copy()
    cur_log = best_log

    SA_START = time.time()
    total_sa_time = TIME_BUDGET - GREEDY_TIME
    if total_sa_time < 0:
        total_sa_time = 0.0

    while time.time() - start_time < TIME_BUDGET:
        elapsed_sa = time.time() - SA_START
        frac = elapsed_sa / total_sa_time if total_sa_time > 0 else 1.0
        # Temperature decreases linearly from 0.5 to 0.001
        T = 0.5 * (1.0 - frac) + 0.001 * frac

        # Propose a single‑entry flip
        i = random.randrange(size)
        j = random.randrange(size)
        cur_mat[i, j] = -cur_mat[i, j]
        new_log = _logabs_det(cur_mat)

        # Accept if better, otherwise accept with Metropolis probability
        if new_log > cur_log or random.random() < math.exp((new_log - cur_log) / T):
            cur_log = new_log
            if new_log > best_log:
                best_log = new_log
                best_mat = cur_mat.copy()
        else:
            # revert the flip
            cur_mat[i, j] = -cur_mat[i, j]

        # Occasionally perform a larger random perturbation to escape deep minima
        if random.random() < 0.001:
            flips = random.randint(1, 5)
            for _ in range(flips):
                ii = random.randrange(size)
                jj = random.randrange(size)
                cur_mat[ii, jj] = -cur_mat[ii, jj]
            cur_log = _logabs_det(cur_mat)
            if cur_log > best_log:
                best_log = cur_log
                best_mat = cur_mat.copy()

    # ------------------------------
    # Final greedy polishing pass(es)
    # ------------------------------
    cur_mat = best_mat.copy()
    cur_log = best_log
    for _ in range(5):
        improved = False
        indices = [(i, j) for i in range(size) for j in range(size)]
        random.shuffle(indices)
        for i, j in indices:
            cur_mat[i, j] = -cur_mat[i, j]
            new_log = _logabs_det(cur_mat)
            if new_log > cur_log:
                cur_log = new_log
                improved = True
                if new_log > best_log:
                    best_log = new_log
                    best_mat = cur_mat.copy()
            else:
                cur_mat[i, j] = -cur_mat[i, j]
        if not improved:
            break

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
