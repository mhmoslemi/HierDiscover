# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) with a maximised determinant.
    Starts from a Legendre‑symbol (quadratic‑residue) matrix and then performs
    a simulated‑annealing search.  Fast determinant updates are obtained via the
    matrix‑determinant lemma and Sherman‑Morrison rank‑1 updates of the inverse.
    """
    size = n

    # ----- Initial matrix: Legendre (quadratic‑residue) construction -----
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)                     # ensure 0 is not treated as a residue
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # ----- Initialise determinant information -----
    cur_mat = mat.copy()
    cur_float = cur_mat.astype(float)
    cur_sign, cur_logabs = np.linalg.slogdet(cur_float)

    # If the starter happens to be singular, perturb it a little
    if cur_sign == 0:
        for _ in range(size * size):
            ii = random.randrange(size)
            jj = random.randrange(size)
            cur_mat[ii, jj] = -cur_mat[ii, jj]
            cur_float = cur_mat.astype(float)
            cur_sign, cur_logabs = np.linalg.slogdet(cur_float)
            if cur_sign != 0:
                break

    # Inverse of the current matrix – needed for cheap determinant updates
    cur_inv = np.linalg.inv(cur_float)

    best_mat = cur_mat.copy()
    best_logabs = cur_logabs
    best_sign = cur_sign

    # ----- Simulated‑annealing search ------------------------------------
    start_time = time.time()
    TIME_BUDGET = 470.0               # seconds; a bit below the hard limit

    T0 = 5.0                          # initial temperature
    T_min = 5e-4                      # final temperature (non‑zero to avoid div‑by‑zero)
    RECOMP_FREQ = 2000               # recompute inverse & exact logdet periodically
    updates_since_recomp = 0

    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_BUDGET:
            break

        # Linear cooling schedule
        T = T0 * (1.0 - elapsed / TIME_BUDGET)
        if T < T_min:
            T = T_min

        # Propose flipping a random entry
        i = random.randrange(size)
        j = random.randrange(size)
        old_val = cur_mat[i, j]
        delta = -2 * old_val           # change in the entry (±2)

        # Determinant update via matrix‑determinant lemma
        inv_ji = cur_inv[j, i]
        factor = 1.0 + delta * inv_ji   # det factor = 1 + delta * (A^{-1})_{j,i}

        # Reject moves that would make the matrix singular (or numerically unstable)
        if abs(factor) < 1e-12:
            continue

        new_logabs = cur_logabs + math.log(abs(factor))

        # Metropolis acceptance test
        accept = False
        if new_logabs > cur_logabs:
            accept = True
        else:
            prob = math.exp((new_logabs - cur_logabs) / T)
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip
            cur_mat[i, j] = -old_val

            # Update inverse using Sherman‑Morrison
            col_i = cur_inv[:, i].copy()
            row_j = cur_inv[j, :].copy()
            cur_inv -= (delta / factor) * np.outer(col_i, row_j)

            # Update determinant information
            cur_logabs = new_logabs
            cur_sign = cur_sign * (1 if factor > 0 else -1)

            updates_since_recomp += 1

            # Record the best matrix seen so far
            if cur_logabs > best_logabs:
                best_logabs = cur_logabs
                best_mat = cur_mat.copy()
                best_sign = cur_sign

            # Periodically recompute everything from scratch to avoid drift
            if updates_since_recomp >= RECOMP_FREQ:
                cur_float = cur_mat.astype(float)
                cur_sign, cur_logabs = np.linalg.slogdet(cur_float)
                cur_inv = np.linalg.inv(cur_float)
                updates_since_recomp = 0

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
