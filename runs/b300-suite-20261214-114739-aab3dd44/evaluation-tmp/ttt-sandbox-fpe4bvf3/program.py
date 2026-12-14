# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) aiming to maximize its determinant.
    Uses a combination of Legendre‑based initialization, random restarts,
    greedy local search and occasional perturbations of the current best.
    """
    size = n

    # ----- Helper: log‑absolute determinant (stable, fast) ----------------
    def logabs_det(m):
        """Return log(|det(m)|); -inf if singular."""
        sign, logabs = np.linalg.slogdet(m.astype(float))
        return -np.inf if sign == 0 else logabs

    # ----- Initial matrix: Legendre (quadratic‑residue) construction -----
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)
    leg_mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                leg_mat[i, j] = 1
            else:
                diff = (i - j) % size
                leg_mat[i, j] = 1 if diff in residues else -1

    # Global best
    best_mat = leg_mat.copy()
    best_log = logabs_det(best_mat)

    # Pre‑compute list of all indices for fast shuffling
    all_indices = [(i, j) for i in range(size) for j in range(size)]

    # ----- Main stochastic search ----------------------------------------
    start_time = time.time()
    TIME_BUDGET = 470.0   # seconds, a comfortable margin before the hard limit

    while time.time() - start_time < TIME_BUDGET:
        # Choose a starting point:
        #   25 % probability – perturb the current best,
        #   35 % probability – start from the Legendre construction,
        #   remaining – start from a fresh random matrix.
        r = random.random()
        if r < 0.25 and best_mat is not None:
            cur_mat = best_mat.copy()
            # Apply a modest random perturbation (1–5 flips)
            for _ in range(random.randint(1, 5)):
                i, j = random.choice(all_indices)
                cur_mat[i, j] = -cur_mat[i, j]
        elif r < 0.60:
            cur_mat = leg_mat.copy()
        else:
            # Random ±1 matrix
            cur_mat = np.random.choice([-1, 1], size=(size, size)).astype(int)

        cur_log = logabs_det(cur_mat)
        # If the start is singular, skip this iteration
        if cur_log == -np.inf:
            continue

        # ----- Greedy local improvement ------------------------------------
        improved = True
        # Limit the number of full passes to keep the budget predictable
        passes = 0
        while improved and (time.time() - start_time < TIME_BUDGET):
            improved = False
            random.shuffle(all_indices)

            for i, j in all_indices:
                # Try flipping a single element
                cur_mat[i, j] = -cur_mat[i, j]
                new_log = logabs_det(cur_mat)

                if new_log > cur_log:
                    # Accept improving flip
                    cur_log = new_log
                    improved = True
                else:
                    # Revert non‑improving flip
                    cur_mat[i, j] = -cur_mat[i, j]

                # Early exit if we run out of time
                if time.time() - start_time >= TIME_BUDGET:
                    break

            passes += 1
            # Occasionally (after a few passes) try a small random shake
            # to escape shallow plateaux even if we still find improvements.
            if not improved and passes < 5:
                for _ in range(3):
                    i, j = random.choice(all_indices)
                    cur_mat[i, j] = -cur_mat[i, j]
                cur_log = logabs_det(cur_mat)
                # If the shake produced a better matrix we continue the loop
                if cur_log > best_log:
                    improved = True

        # Update global best if this run yielded a better matrix
        if cur_log > best_log:
            best_log = cur_log
            best_mat = cur_mat.copy()

    # At the end, return the best matrix discovered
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
