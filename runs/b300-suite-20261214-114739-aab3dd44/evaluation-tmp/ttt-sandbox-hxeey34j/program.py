# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) with a maximised determinant.
    Starts from a Legendre‑symbol matrix and improves it using simulated annealing
    with fast rank‑1 determinant updates (Sherman‑Morrison).
    """
    size = n

    # ----- Initial matrix: Legendre (quadratic‑residue) construction -----
    residues = set(pow(i, 2, size) for i in range(1, size))
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # Ensure the start matrix is nonsingular (otherwise try random matrices)
    while True:
        sign, logabs = np.linalg.slogdet(mat.astype(float))
        if sign != 0:
            cur_log = logabs
            cur_inv = np.linalg.inv(mat.astype(float))
            break
        # fallback: random ±1 matrix (very unlikely to be singular repeatedly)
        mat = np.random.choice([-1, 1], size=(size, size)).astype(int)

    # Keep the best matrix seen
    best_mat = mat.copy()
    best_log = cur_log

    # ----- Simulated annealing parameters -----
    start_time = time.time()
    TIME_BUDGET = 470.0          # seconds – leaves a safety margin for the wrapper
    T0 = 0.5                     # initial temperature for Metropolis acceptance
    recompute_interval = 5000   # recompute inverse from scratch periodically
    iteration = 0
    steps_without_imp = 0

    # ----- Main optimisation loop -----
    while time.time() - start_time < TIME_BUDGET:
        iteration += 1

        # Pick a random entry to consider flipping
        i = random.randrange(size)
        j = random.randrange(size)
        delta = -2 * mat[i, j]               # change needed to flip sign

        # Sherman‑Morrison factor for the rank‑1 update (M' = M + delta*e_i e_j^T)
        inv_ji = cur_inv[j, i]
        factor = 1.0 + delta * inv_ji
        if factor == 0.0:
            continue   # would make the matrix singular – reject immediately

        new_log = cur_log + math.log(abs(factor))

        # Linear cooling schedule
        elapsed = time.time() - start_time
        T = T0 * max(0.001, 1.0 - elapsed / TIME_BUDGET)

        # Metropolis acceptance rule
        accept = False
        if new_log > cur_log + 1e-12:
            accept = True
        else:
            prob = math.exp((new_log - cur_log) / T)
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip
            mat[i, j] = -mat[i, j]
            cur_log = new_log

            # Update the inverse using Sherman‑Morrison
            col_i = cur_inv[:, i].copy()
            row_j = cur_inv[j, :].copy()
            cur_inv -= (delta / factor) * np.outer(col_i, row_j)

            # Record improvement
            if cur_log > best_log + 1e-12:
                best_log = cur_log
                best_mat = mat.copy()
                steps_without_imp = 0
            else:
                steps_without_imp += 1
        else:
            steps_without_imp += 1

        # Periodically recompute inverse from scratch to curb numerical drift
        if iteration % recompute_interval == 0:
            cur_mat_float = mat.astype(float)
            sign, logabs = np.linalg.slogdet(cur_mat_float)
            if sign != 0:
                cur_log = logabs
                try:
                    cur_inv = np.linalg.inv(cur_mat_float)
                except np.linalg.LinAlgError:
                    cur_inv = np.linalg.pinv(cur_mat_float)

        # If we have been stagnating for a long time, perturb the best solution
        if steps_without_imp > 200_000:
            # Start from the best matrix and flip a few entries at random
            mat = best_mat.copy()
            for _ in range(5):
                ii = random.randrange(size)
                jj = random.randrange(size)
                mat[ii, jj] = -mat[ii, jj]
            cur_mat_float = mat.astype(float)
            sign, logabs = np.linalg.slogdet(cur_mat_float)
            if sign != 0:
                cur_log = logabs
                try:
                    cur_inv = np.linalg.inv(cur_mat_float)
                except np.linalg.LinAlgError:
                    cur_inv = np.linalg.pinv(cur_mat_float)
                steps_without_imp = 0
            # If the perturbation accidentally yields a singular matrix we simply keep searching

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
