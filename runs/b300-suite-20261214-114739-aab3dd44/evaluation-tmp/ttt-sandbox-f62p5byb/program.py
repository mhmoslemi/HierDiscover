# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) with a maximised determinant.
    Uses simulated annealing combined with greedy local search, starting from a
    Legendre‑symbol based matrix.
    """
    size = n

    # ----- Initial matrix: Legendre (quadratic‑residue) construction -----
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)                     # ensure 0 is not a residue
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # Helper: log‑absolute determinant (stable, fast)
    def logabs_det(m):
        """Return log(|det(m)|) using LAPACK; -inf if singular."""
        sign, logabs = np.linalg.slogdet(m.astype(float))
        return -float('inf') if sign == 0 else logabs

    # Current and best solutions
    cur_mat = mat.copy()
    cur_log = logabs_det(cur_mat)
    best_mat = cur_mat.copy()
    best_log = cur_log

    # Time budget (leave a safety margin below the 500 s hard limit)
    start_time = time.time()
    TIME_BUDGET = 470.0   # seconds

    # Simulated annealing parameters
    T0 = 0.5               # initial temperature
    iter_count = 0
    greedy_interval = 5000  # perform greedy sweep every N SA steps

    # Helper to update global best (requires nonlocal)
    def update_best(log_val, matrix):
        nonlocal best_mat, best_log
        if log_val > best_log:
            best_log = log_val
            best_mat = matrix.copy()

    # Greedy sweep: repeatedly flip any single entry that improves the determinant
    def greedy_sweep(m, cur_log_val):
        improved = True
        while improved and (time.time() - start_time) < TIME_BUDGET:
            improved = False
            # Random order of entries improves chance of escaping plateaus
            indices = [(i, j) for i in range(size) for j in range(size)]
            random.shuffle(indices)
            for (i, j) in indices:
                m[i, j] = -m[i, j]
                new_log = logabs_det(m)
                if new_log > cur_log_val:
                    cur_log_val = new_log
                    improved = True
                    update_best(new_log, m)
                else:
                    m[i, j] = -m[i, j]   # revert
        return m, cur_log_val

    # ---------- Main simulated‑annealing loop ----------
    while (time.time() - start_time) < TIME_BUDGET:
        iter_count += 1
        elapsed = time.time() - start_time
        # Linear temperature schedule (cooling)
        T = max(1e-4, T0 * (1.0 - elapsed / TIME_BUDGET))

        # Occasionally try a multi‑flip move to jump out of plateaus
        if random.random() < 0.02:   # 2 % chance
            k = random.randint(2, 5)   # number of entries to flip
            flips = [(random.randrange(size), random.randrange(size)) for _ in range(k)]
            for (i, j) in flips:
                cur_mat[i, j] = -cur_mat[i, j]
            new_log = logabs_det(cur_mat)
            delta = new_log - cur_log
            accept = (delta > 0) or (T > 0 and random.random() < math.exp(delta / T))
            if accept:
                cur_log = new_log
                update_best(new_log, cur_mat)
            else:
                for (i, j) in flips:            # revert
                    cur_mat[i, j] = -cur_mat[i, j]
        else:
            # Single‑flip move (the core SA step)
            i = random.randrange(size)
            j = random.randrange(size)
            cur_mat[i, j] = -cur_mat[i, j]
            new_log = logabs_det(cur_mat)
            delta = new_log - cur_log
            accept = (delta > 0) or (T > 0 and random.random() < math.exp(delta / T))
            if accept:
                cur_log = new_log
                update_best(new_log, cur_mat)
            else:
                cur_mat[i, j] = -cur_mat[i, j]   # revert

        # Periodically run a greedy refinement sweep
        if iter_count % greedy_interval == 0:
            cur_mat, cur_log = greedy_sweep(cur_mat, cur_log)
            # Small random perturbation after greedy sweep to keep exploration alive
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
